"""Reliable DFNet evaluation — NO subsampling.

Uses ALL available traces for each dataset. Compares:
  1. Undefended (all 10 runs, ~99/URL)
  2. WTF-PAD 10% Defended (all 10 runs, ~100/URL)
  3. WTF-PAD 75% + Burst Defended (available runs, ~10/URL/run)
  4. Post-processing strategies on undefended traces (Constant, Adaptive, Burst @ 10%)

All datasets are filtered to COMMON URLs so we compare the same websites.
NO strict per-URL subsampling — uses all traces, letting DFNet converge properly.

Stores all results in a single structured JSON for decision-making.
Generates publication-quality figures.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report)
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 20

RESULTS_DIR = "results/comparative"
FIGURES_DIR = "results/comparative/figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def discover_files(traces_dir):
    undefended, defended, wtfpad75 = [], [], []
    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        path = os.path.join(traces_dir, f)
        if f.startswith('wtfpad75-run'):
            wtfpad75.append(path)
        elif 'undefended' in f:
            undefended.append(path)
        elif f == 'monitored-traces.hdf' or (f.startswith('defended') and 'undefended' not in f):
            defended.append(path)
    return undefended, defended, wtfpad75


def load_traces_with_timestamps(file_list, label):
    all_sizes, all_timestamps, all_urls = [], [], []
    for fpath in file_list:
        if not os.path.exists(fpath):
            continue
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            has_ts = 'timestamps' in f
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                sizes = np.array(f['sizes'][i], dtype=np.float32)
                ts = np.array(f['timestamps'][i], dtype=np.float64) if has_ts else np.zeros(len(sizes))
                all_sizes.append(sizes)
                all_timestamps.append(ts)
                all_urls.append(url)
        print(f"  {os.path.basename(fpath)}: {len(labels_raw)} traces")
    counts = Counter(all_urls)
    print(f"  Total {label}: {len(all_sizes)} traces, {len(counts)} URLs")
    print(f"  Per-URL: min={min(counts.values())}, max={max(counts.values())}, "
          f"mean={np.mean(list(counts.values())):.1f}")
    return all_sizes, all_timestamps, all_urls


def remove_control_packets(sizes_list, timestamps_list, urls, min_pkt=175):
    fs, ft, fu = [], [], []
    for s, t, u in zip(sizes_list, timestamps_list, urls):
        mask = np.abs(s) >= min_pkt
        filtered_s = s[mask]
        if len(filtered_s) == 0:
            continue
        if not (np.any(filtered_s > 0) and np.any(filtered_s < 0)):
            continue
        fs.append(filtered_s)
        ft.append(t[mask] if len(t) == len(s) else t[:len(filtered_s)])
        fu.append(u)
    print(f"  Control packets: {len(sizes_list)} -> {len(fs)} traces")
    return fs, ft, fu


def filter_to_common_urls(*datasets, min_count=20):
    """Keep only URLs present in ALL datasets with at least min_count traces each.

    Args:
        *datasets: tuples of (sizes, timestamps, urls, label)
        min_count: minimum traces per URL in each dataset
    Returns:
        list of filtered (sizes, timestamps, urls) tuples + common_urls list
    """
    # Find URLs meeting min_count in ALL datasets
    all_counts = []
    for sizes, ts, urls, label in datasets:
        all_counts.append(Counter(urls))

    # Intersection of all URL sets, each meeting min_count
    common = None
    for counts in all_counts:
        qualified = {u for u, c in counts.items() if c >= min_count}
        common = qualified if common is None else common & qualified
    common = sorted(common)

    def _filter(sizes, ts, urls, valid_set):
        fs, ft, fu = [], [], []
        for s, t, u in zip(sizes, ts, urls):
            if u in valid_set:
                fs.append(s)
                ft.append(t)
                fu.append(u)
        return fs, ft, fu

    valid = set(common)
    result = []
    print(f"  Common URLs with >= {min_count} traces in all {len(datasets)} datasets: {len(common)}")
    for sizes, ts, urls, label in datasets:
        fs, ft, fu = _filter(sizes, ts, urls, valid)
        result.append((fs, ft, fu))
        print(f"  {label}: {len(fs)} traces")

    return *result, common


# ---------------------------------------------------------------------------
# Padding strategies (for post-processing comparison)
# ---------------------------------------------------------------------------

class ConstantPadding:
    def __init__(self, overhead_pct, max_pkt=1500):
        self.overhead_pct = overhead_pct
        self.max_pkt = max_pkt
    def apply(self, sizes, timestamps, rng):
        if len(sizes) == 0:
            return sizes.astype(np.float32), timestamps
        abs_s = np.abs(sizes)
        signs = np.sign(sizes)
        target = int(np.ceil(np.sum(abs_s) * (1 + self.overhead_pct / 100) / len(sizes)))
        target = min(target, self.max_pkt)
        return (np.maximum(abs_s, target) * signs).astype(np.float32), timestamps


class AdaptivePadding:
    BINS = np.array([64, 128, 256, 512, 1024, 1500], dtype=np.int32)
    def __init__(self, overhead_pct, max_pkt=1500):
        self.overhead_pct = overhead_pct
        self.max_pkt = max_pkt
    def apply(self, sizes, timestamps, rng):
        if len(sizes) == 0:
            return sizes.astype(np.float32), timestamps
        abs_s = np.abs(sizes)
        signs = np.sign(sizes)
        budget = float(np.sum(abs_s)) * self.overhead_pct / 100
        idx = np.clip(np.searchsorted(self.BINS, abs_s), 0, len(self.BINS) - 1)
        quantized = self.BINS[idx].astype(np.float32)
        q_cost = float(np.sum(quantized)) - float(np.sum(abs_s))
        n_dummy = int(max(0, budget - q_cost) / self.max_pkt)
        real = (quantized * signs).astype(np.float32)
        if n_dummy > 0:
            ds = np.full(n_dummy, self.max_pkt, dtype=np.float32) * rng.choice([-1, 1], n_dummy).astype(np.float32)
            dt = np.sort(rng.uniform(timestamps[0], max(timestamps[-1], timestamps[0] + 0.001), n_dummy))
            all_s = np.concatenate([real, ds])
            all_t = np.concatenate([timestamps, dt])
            order = np.argsort(all_t, kind='stable')
            return all_s[order], all_t[order]
        return real, timestamps


class BurstPadding:
    def __init__(self, overhead_pct, max_pkt=1500):
        self.overhead_pct = overhead_pct
        self.max_pkt = max_pkt
    def apply(self, sizes, timestamps, rng):
        if len(sizes) == 0:
            return sizes.astype(np.float32), timestamps
        abs_s = np.abs(sizes)
        signs = np.sign(sizes)
        budget = float(np.sum(abs_s)) * self.overhead_pct / 100
        padded = abs_s.copy()
        # Detect bursts
        bursts = []
        i, n = 0, len(timestamps)
        while i < n:
            j = i
            while j < n and timestamps[j] < timestamps[i] + 0.1:
                j += 1
            if j - i >= 5:
                bursts.append((i, j))
                i = j
            else:
                i += 1
        # Pad bursts (60% budget)
        if bursts:
            cost = sum(np.sum(self.max_pkt - abs_s[s:e]) for s, e in bursts)
            if cost > 0:
                scale = min(1.0, budget * 0.6 / cost)
                for s, e in bursts:
                    padded[s:e] = np.minimum(abs_s[s:e] + (self.max_pkt - abs_s[s:e]) * scale, self.max_pkt)
        real = (padded * signs).astype(np.float32)
        # Inject dummies (40% budget)
        n_dummy = int(budget * 0.4 / self.max_pkt)
        if n_dummy > 0:
            ds = np.full(n_dummy, self.max_pkt, dtype=np.float32) * rng.choice([-1, 1], n_dummy).astype(np.float32)
            if bursts:
                bounds = np.array([timestamps[s] for s, e in bursts] + [timestamps[min(e-1, n-1)] for s, e in bursts])
                base = rng.choice(bounds, n_dummy, replace=True)
                dt = np.clip(base + rng.uniform(-0.05, 0.05, n_dummy), timestamps[0], timestamps[-1])
            else:
                dt = np.sort(rng.uniform(timestamps[0], max(timestamps[-1], timestamps[0] + 0.001), n_dummy))
            all_s = np.concatenate([real, ds])
            all_t = np.concatenate([timestamps, dt])
            order = np.argsort(all_t, kind='stable')
            return all_s[order], all_t[order]
        return real, timestamps


def apply_strategy(sizes_list, timestamps_list, strategy_cls, overhead):
    strategy = strategy_cls(overhead)
    result = []
    for i, (s, t) in enumerate(zip(sizes_list, timestamps_list)):
        rng = np.random.RandomState(i * 1000 + int(overhead))
        ps, _ = strategy.apply(s, t, rng)
        result.append(ps)
    return result


# ---------------------------------------------------------------------------
# DFNet
# ---------------------------------------------------------------------------

def build_dfnet(input_shape, n_classes):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Conv1D, MaxPooling1D, BatchNormalization,
                                          Activation, Flatten, Dense, Dropout, ELU)
    from tensorflow.keras.initializers import GlorotUniform
    model = Sequential([
        Conv1D(32, 16, padding='same', input_shape=input_shape),
        BatchNormalization(), ELU(alpha=1.0),
        Conv1D(32, 16, padding='same'), BatchNormalization(), ELU(alpha=1.0),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Conv1D(64, 16, padding='same'), BatchNormalization(), Activation('relu'),
        Conv1D(64, 16, padding='same'), BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Conv1D(128, 16, padding='same'), BatchNormalization(), Activation('relu'),
        Conv1D(128, 16, padding='same'), BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Conv1D(256, 16, padding='same'), BatchNormalization(), Activation('relu'),
        Conv1D(256, 16, padding='same'), BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Flatten(),
        Dense(512, kernel_initializer=GlorotUniform(seed=0)),
        BatchNormalization(), Activation('relu'), Dropout(0.7),
        Dense(512, kernel_initializer=GlorotUniform(seed=0)),
        BatchNormalization(), Activation('relu'), Dropout(0.5),
        Dense(n_classes, kernel_initializer=GlorotUniform(seed=0)),
        Activation('softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def evaluate_dfnet(raw_traces, y, n_classes, label=""):
    """5-fold CV. Returns metrics dict + per-class predictions."""
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    X = np.zeros((len(raw_traces), FIXED_LENGTH), dtype=np.float32)
    for i, t in enumerate(raw_traces):
        ln = min(len(t), FIXED_LENGTH)
        X[i, :ln] = t[:ln]
    X = X.reshape((len(raw_traces), FIXED_LENGTH, 1))

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    all_yt, all_yp = [], []
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        y_train_cat = to_categorical(y_train, n_classes)

        tf.random.set_seed(SEED + fold)
        model = build_dfnet(X_train.shape[1:], n_classes)
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                  validation_split=0.2, callbacks=[es], verbose=0)

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0)

        fold_metrics['accuracy'].append(acc)
        fold_metrics['precision'].append(prec)
        fold_metrics['recall'].append(rec)
        fold_metrics['f1'].append(f1)
        all_yt.extend(y_test.tolist())
        all_yp.extend(y_pred.tolist())

        print(f"    [{label}] Fold {fold+1}: Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")
        del model
        tf.keras.backend.clear_session()

    return fold_metrics, all_yt, all_yp


def metrics_summary(m):
    return {
        "accuracy": float(np.mean(m['accuracy'])),
        "accuracy_std": float(np.std(m['accuracy'])),
        "precision": float(np.mean(m['precision'])),
        "recall": float(np.mean(m['recall'])),
        "f1": float(np.mean(m['f1'])),
        "fold_accuracies": [float(a) for a in m['accuracy']],
        "fold_f1s": [float(f) for f in m['f1']],
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_figures(results, figures_dir):
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif',
                         'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 300})

    # --- Figure 1: All strategies bar chart ---
    fig, ax = plt.subplots(figsize=(12, 6))
    names = list(results.keys())
    accs = [results[n]['accuracy'] * 100 for n in names]
    stds = [results[n]['accuracy_std'] * 100 for n in names]

    colors = []
    for n in names:
        if 'No Defense' in n:
            colors.append('#e74c3c')
        elif '75%' in n:
            colors.append('#27ae60')
        elif 'WTF-PAD' in n:
            colors.append('#2ecc71')
        elif 'Constant' in n:
            colors.append('#f39c12')
        elif 'Adaptive' in n:
            colors.append('#e67e22')
        elif 'Burst' in n:
            colors.append('#d35400')
        else:
            colors.append('#3498db')

    bars = ax.bar(range(len(names)), accs, yerr=stds, capsize=5,
                  color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)

    for bar, acc, std in zip(bars, accs, stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.3,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=10)
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=14)
    ax.set_title('DFNet Accuracy Under Different Defense Strategies\n(All available traces, no subsampling)',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(88, 101)
    baseline = results.get('No Defense (Undefended)', {}).get('accuracy', 0) * 100
    if baseline > 0:
        ax.axhline(y=baseline, color='red', linestyle='--', alpha=0.4, linewidth=1)

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_reliable_all_strategies.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 2: Reduction chart ---
    fig, ax = plt.subplots(figsize=(10, 6))
    defense_names = [n for n in names if 'No Defense' not in n]
    reductions = []
    for n in defense_names:
        r = results[n]
        red = r.get('reduction_from_baseline_pct', 0)
        reductions.append(red)

    d_colors = [colors[names.index(n)] for n in defense_names]
    bars = ax.barh(range(len(defense_names)), reductions, color=d_colors, alpha=0.85,
                   edgecolor='black', linewidth=0.5, height=0.6)

    for bar, red in zip(bars, reductions):
        x_pos = bar.get_width() + 0.1 if bar.get_width() >= 0 else bar.get_width() - 0.5
        ax.text(x_pos, bar.get_y() + bar.get_height()/2.,
                f'{red:.1f}%', ha='left' if red >= 0 else 'right',
                va='center', fontsize=11, fontweight='bold')

    ax.set_yticks(range(len(defense_names)))
    ax.set_yticklabels(defense_names, fontsize=11)
    ax.set_xlabel('Accuracy Reduction from Baseline (%)', fontsize=13)
    ax.set_title('Defense Effectiveness Against DFNet\n(Higher = better defense)',
                 fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.invert_yaxis()

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_reliable_reduction.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 3: Live defenses comparison ---
    live_keys = [n for n in names if 'No Defense' in n or 'WTF-PAD' in n or '75%' in n]
    live_colors_map = {'No Defense (Undefended)': '#e74c3c',
                       'WTF-PAD Defended (Live)': '#2ecc71',
                       'WTF-PAD 75%+Burst (Live)': '#27ae60'}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: accuracy bars
    live_accs = [results[k]['accuracy'] * 100 for k in live_keys]
    live_stds = [results[k]['accuracy_std'] * 100 for k in live_keys]
    live_cols = [live_colors_map.get(k, '#3498db') for k in live_keys]
    live_labels = []
    for k in live_keys:
        n_tr = results[k].get('n_traces', 0)
        n_r = results[k].get('n_runs', 0)
        live_labels.append(f"{k}\n({n_r} runs, {n_tr} traces)")

    bars = ax1.bar(range(len(live_keys)), live_accs, yerr=live_stds,
                   color=live_cols, capsize=8, alpha=0.85,
                   edgecolor='black', linewidth=0.5, width=0.5)
    for bar, acc in zip(bars, live_accs):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(len(live_keys)))
    ax1.set_xticklabels(live_labels, fontsize=9)
    ax1.set_ylabel('DFNet Accuracy (%)', fontsize=13)
    ax1.set_title('Attack Accuracy: Undefended vs Live Defenses', fontsize=13, fontweight='bold')
    ax1.set_ylim(max(0, min(live_accs) - 15), 101)

    # Right: metrics comparison
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metric_keys = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(metrics_names))
    w = 0.8 / len(live_keys)
    for i, k in enumerate(live_keys):
        vals = [results[k].get(mk, 0) * 100 for mk in metric_keys]
        short = k.split('(')[0].strip()
        ax2.bar(x + (i - len(live_keys)/2 + 0.5) * w, vals, w,
                label=short, color=live_cols[i], alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_names, fontsize=11)
    ax2.set_ylabel('Score (%)', fontsize=13)
    ax2.set_title('All Metrics Comparison', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.set_ylim(max(0, min(live_accs) - 15), 101)

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_reliable_undef_vs_defended.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("RELIABLE DFNet EVALUATION — Full Data, No Subsampling")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}\n")

    # --- Load all data ---
    undef_files, def_files, wtfpad75_files = discover_files(TRACES_DIR)
    has_wtfpad75 = len(wtfpad75_files) > 0
    print(f"Found {len(undef_files)} undefended, {len(def_files)} defended (10%), "
          f"{len(wtfpad75_files)} WTF-PAD 75% files\n")

    print("Loading undefended traces:")
    u_sizes, u_ts, u_urls = load_traces_with_timestamps(undef_files, "undefended")

    print("\nLoading WTF-PAD 10% defended traces:")
    d_sizes, d_ts, d_urls = load_traces_with_timestamps(def_files, "defended-10%")

    if has_wtfpad75:
        print("\nLoading WTF-PAD 75%+burst defended traces:")
        w75_sizes, w75_ts, w75_urls = load_traces_with_timestamps(wtfpad75_files, "wtfpad75")

    # --- Remove control packets ---
    print("\nRemoving control packets...")
    u_sizes, u_ts, u_urls = remove_control_packets(u_sizes, u_ts, u_urls, MIN_PACKET_SIZE)
    d_sizes, d_ts, d_urls = remove_control_packets(d_sizes, d_ts, d_urls, MIN_PACKET_SIZE)
    if has_wtfpad75:
        w75_sizes, w75_ts, w75_urls = remove_control_packets(w75_sizes, w75_ts, w75_urls, MIN_PACKET_SIZE)

    # --- Filter to common URLs ---
    print("\nFiltering to common URLs...")
    if has_wtfpad75:
        (u_sizes, u_ts, u_urls), (d_sizes, d_ts, d_urls), \
            (w75_sizes, w75_ts, w75_urls), common_urls = filter_to_common_urls(
            (u_sizes, u_ts, u_urls, "Undefended"),
            (d_sizes, d_ts, d_urls, "WTF-PAD 10%"),
            (w75_sizes, w75_ts, w75_urls, "WTF-PAD 75%+Burst"),
            min_count=MIN_TRACES_PER_URL)
    else:
        (u_sizes, u_ts, u_urls), (d_sizes, d_ts, d_urls), common_urls = filter_to_common_urls(
            (u_sizes, u_ts, u_urls, "Undefended"),
            (d_sizes, d_ts, d_urls, "WTF-PAD 10%"),
            min_count=MIN_TRACES_PER_URL)

    # --- Label encoding ---
    le = LabelEncoder()
    le.fit(common_urls)
    n_classes = len(le.classes_)

    y_undef = le.transform(u_urls)
    y_def = le.transform(d_urls)
    if has_wtfpad75:
        y_w75 = le.transform(w75_urls)

    u_counts = Counter(u_urls)
    d_counts = Counter(d_urls)
    print(f"\nFinal datasets:")
    print(f"  Undefended:    {len(u_sizes)} traces, {n_classes} classes, "
          f"~{len(u_sizes)//n_classes}/class (range: {min(u_counts.values())}-{max(u_counts.values())})")
    print(f"  WTF-PAD 10%:   {len(d_sizes)} traces, {n_classes} classes, "
          f"~{len(d_sizes)//n_classes}/class (range: {min(d_counts.values())}-{max(d_counts.values())})")
    if has_wtfpad75:
        w75_counts = Counter(w75_urls)
        print(f"  WTF-PAD 75%:   {len(w75_sizes)} traces, {n_classes} classes, "
              f"~{len(w75_sizes)//n_classes}/class (range: {min(w75_counts.values())}-{max(w75_counts.values())})")

    all_results = {}

    # ======================================================================
    # 1. UNDEFENDED BASELINE
    # ======================================================================
    print(f"\n{'='*70}")
    print("1. No Defense (Undefended) — ALL traces")
    print(f"{'='*70}")
    undef_metrics, undef_yt, undef_yp = evaluate_dfnet(u_sizes, y_undef, n_classes, "Undefended")
    undef_summary = metrics_summary(undef_metrics)
    print(f"\n  => Accuracy: {undef_summary['accuracy']:.4f} +/- {undef_summary['accuracy_std']:.4f}")

    all_results['No Defense (Undefended)'] = {
        **undef_summary,
        "dataset": "undefended",
        "n_traces": len(u_sizes),
        "n_classes": n_classes,
        "traces_per_class_avg": len(u_sizes) // n_classes,
        "n_runs": len(undef_files),
        "reduction_from_baseline_pct": 0.0,
    }

    baseline_acc = undef_summary['accuracy']

    # ======================================================================
    # 2. WTF-PAD DEFENDED — ALL traces
    # ======================================================================
    print(f"\n{'='*70}")
    print("2. WTF-PAD Defended (Live) — ALL traces")
    print(f"{'='*70}")
    def_metrics, def_yt, def_yp = evaluate_dfnet(d_sizes, y_def, n_classes, "WTF-PAD")
    def_summary = metrics_summary(def_metrics)
    reduction = (baseline_acc - def_summary['accuracy']) / baseline_acc * 100
    print(f"\n  => Accuracy: {def_summary['accuracy']:.4f} +/- {def_summary['accuracy_std']:.4f}")
    print(f"  => Reduction: {reduction:.1f}%")

    # Statistical significance
    _, p_value = stats.ttest_ind(undef_metrics['accuracy'], def_metrics['accuracy'])

    all_results['WTF-PAD Defended (Live)'] = {
        **def_summary,
        "dataset": "defended",
        "n_traces": len(d_sizes),
        "n_classes": n_classes,
        "traces_per_class_avg": len(d_sizes) // n_classes,
        "n_runs": len(def_files),
        "reduction_from_baseline_pct": float(reduction),
        "p_value_vs_baseline": float(p_value),
        "defense": {"name": "WTF-PAD", "type": "live_transport_layer",
                     "max_overhead_pct": 10, "histogram_ms": [10, 25, 50, 100]},
    }

    # ======================================================================
    # 3. WTF-PAD 75% + BURST DEFENDED — ALL traces
    # ======================================================================
    if has_wtfpad75:
        print(f"\n{'='*70}")
        print("3. WTF-PAD 75% + Burst Defended (Live) — ALL traces")
        print(f"{'='*70}")
        w75_metrics, w75_yt, w75_yp = evaluate_dfnet(w75_sizes, y_w75, n_classes, "WTF-PAD 75%")
        w75_summary = metrics_summary(w75_metrics)
        w75_reduction = (baseline_acc - w75_summary['accuracy']) / baseline_acc * 100
        print(f"\n  => Accuracy: {w75_summary['accuracy']:.4f} +/- {w75_summary['accuracy_std']:.4f}")
        print(f"  => Reduction: {w75_reduction:.1f}%")

        _, w75_p = stats.ttest_ind(undef_metrics['accuracy'], w75_metrics['accuracy'])

        all_results['WTF-PAD 75%+Burst (Live)'] = {
            **w75_summary,
            "dataset": "wtfpad75",
            "n_traces": len(w75_sizes),
            "n_classes": n_classes,
            "traces_per_class_avg": len(w75_sizes) // n_classes,
            "n_runs": len(wtfpad75_files),
            "reduction_from_baseline_pct": float(w75_reduction),
            "p_value_vs_baseline": float(w75_p),
            "defense": {"name": "WTF-PAD 75% + Burst", "type": "live_transport_layer",
                         "max_overhead_pct": 75, "histogram_ms": [5, 10, 25, 50],
                         "initial_burst": 50, "idle_burst": 10},
        }

    # ======================================================================
    # 4. POST-PROCESSING STRATEGIES @ 10%
    # ======================================================================
    strategies = [
        ("Constant Padding (10%)", ConstantPadding),
        ("Adaptive Padding (10%)", AdaptivePadding),
        ("Burst Padding (10%)", BurstPadding),
    ]

    for strat_name, strat_cls in strategies:
        print(f"\n{'='*70}")
        print(f"4. {strat_name} — applied to undefended traces")
        print(f"{'='*70}")

        padded = apply_strategy(u_sizes, u_ts, strat_cls, 10.0)

        # Stats
        orig_bytes = sum(np.sum(np.abs(s)) for s in u_sizes)
        pad_bytes = sum(np.sum(np.abs(s)) for s in padded)
        actual_overhead = (pad_bytes - orig_bytes) / orig_bytes * 100
        orig_pkts = sum(len(s) for s in u_sizes)
        pad_pkts = sum(len(s) for s in padded)
        print(f"  Overhead: {actual_overhead:.1f}%, Dummy packets: {pad_pkts - orig_pkts}")

        strat_metrics, _, _ = evaluate_dfnet(padded, y_undef, n_classes, strat_name)
        strat_summary = metrics_summary(strat_metrics)
        strat_reduction = (baseline_acc - strat_summary['accuracy']) / baseline_acc * 100
        _, sp = stats.ttest_ind(undef_metrics['accuracy'], strat_metrics['accuracy'])

        print(f"\n  => Accuracy: {strat_summary['accuracy']:.4f} +/- {strat_summary['accuracy_std']:.4f}")
        print(f"  => Reduction: {strat_reduction:.1f}%")

        all_results[strat_name] = {
            **strat_summary,
            "dataset": "undefended + post-processing",
            "n_traces": len(padded),
            "n_classes": n_classes,
            "actual_overhead_pct": float(actual_overhead),
            "dummy_packets": int(pad_pkts - orig_pkts),
            "reduction_from_baseline_pct": float(strat_reduction),
            "p_value_vs_baseline": float(sp),
            "defense": {"name": strat_name.split(" (")[0], "type": "post_processing",
                         "overhead_pct": 10},
        }

    # ======================================================================
    # SUMMARY TABLE
    # ======================================================================
    print(f"\n\n{'='*70}")
    print("SUMMARY TABLE — Reliable Results (Full Data, No Subsampling)")
    print(f"{'='*70}")
    print(f"Common websites: {n_classes}")
    print(f"Undefended:     {len(u_sizes)} traces ({len(undef_files)} runs, "
          f"~{len(u_sizes)//n_classes}/class)")
    print(f"WTF-PAD 10%:    {len(d_sizes)} traces ({len(def_files)} runs, "
          f"~{len(d_sizes)//n_classes}/class)")
    if has_wtfpad75:
        print(f"WTF-PAD 75%:    {len(w75_sizes)} traces ({len(wtfpad75_files)} runs, "
              f"~{len(w75_sizes)//n_classes}/class)")
    print(f"Evaluation: {N_SPLITS}-fold stratified CV\n")

    header = f"{'Defense':<28} {'Traces':>7} {'Accuracy':>16} {'F1':>8} {'Reduction':>10} {'p-value':>10}"
    print(header)
    print("-" * len(header))
    for name, r in all_results.items():
        red = f"{r['reduction_from_baseline_pct']:.1f}%" if r['reduction_from_baseline_pct'] != 0 else "-"
        pv = f"{r.get('p_value_vs_baseline', 1):.4f}" if 'p_value_vs_baseline' in r else "-"
        sig = " *" if r.get('p_value_vs_baseline', 1) < 0.05 else "  "
        print(f"{name:<28} {r['n_traces']:>7} "
              f"{r['accuracy']*100:.1f}%+/-{r['accuracy_std']*100:.1f}% "
              f"{r['f1']:.4f} {red:>10} {pv:>8}{sig}")

    print(f"\n* = statistically significant (p < 0.05)")

    # ======================================================================
    # SAVE JSON
    # ======================================================================
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "description": "Reliable DFNet evaluation using ALL available traces (no subsampling)",
        "methodology": {
            "model": "DFNet (Sirinam et al., 2018)",
            "input": f"{FIXED_LENGTH}-length packet size sequences",
            "evaluation": f"{N_SPLITS}-fold stratified cross-validation",
            "preprocessing": f"Control packet removal (|size| >= {MIN_PACKET_SIZE} bytes)",
            "subsampling": "NONE — all available traces used",
        },
        "datasets": {
            "undefended": {
                "n_runs": len(undef_files),
                "n_traces": len(u_sizes),
                "n_classes": n_classes,
                "traces_per_class_avg": len(u_sizes) // n_classes,
                "traces_per_class_range": [int(min(u_counts.values())), int(max(u_counts.values()))],
            },
            "defended_10pct": {
                "n_runs": len(def_files),
                "n_traces": len(d_sizes),
                "n_classes": n_classes,
                "traces_per_class_avg": len(d_sizes) // n_classes,
                "traces_per_class_range": [int(min(d_counts.values())), int(max(d_counts.values()))],
            },
            **({"defended_75pct_burst": {
                "n_runs": len(wtfpad75_files),
                "n_traces": len(w75_sizes),
                "n_classes": n_classes,
                "traces_per_class_avg": len(w75_sizes) // n_classes,
                "traces_per_class_range": [int(min(w75_counts.values())), int(max(w75_counts.values()))],
            }} if has_wtfpad75 else {}),
        },
        "results": all_results,
    }

    json_path = os.path.join(RESULTS_DIR, "reliable-results.json")
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    # ======================================================================
    # FIGURES
    # ======================================================================
    print("\nGenerating figures...")
    generate_figures(all_results, FIGURES_DIR)
    print("\nDone.")
