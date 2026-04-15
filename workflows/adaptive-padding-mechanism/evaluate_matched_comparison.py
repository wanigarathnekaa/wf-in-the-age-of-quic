"""Matched comparison: Undefended vs WTF-PAD Defended at each trace level.

For a FAIR comparison, both datasets are subsampled to the same URLs
and same trace count per URL at each threshold. This isolates the defense
effect from data-size effects.

Generates JSON results + publication-quality figures.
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support)
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175

THRESHOLDS = [20, 30, 40, 50]

RESULTS_DIR = "results/comparative"
FIGURES_DIR = "results/comparative/figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def discover_files(traces_dir):
    undefended, defended = [], []
    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        path = os.path.join(traces_dir, f)
        if 'undefended' in f:
            undefended.append(path)
        elif f == 'monitored-traces.hdf' or (f.startswith('defended') and 'undefended' not in f):
            defended.append(path)
    return undefended, defended


def load_traces(file_list, label):
    all_traces, all_urls = [], []
    for fpath in file_list:
        if not os.path.exists(fpath):
            continue
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                trace = np.array(f['sizes'][i], dtype=np.float32)
                all_traces.append(trace)
                all_urls.append(url)
        print(f"  Loaded {len(labels_raw)} from {os.path.basename(fpath)}")
    print(f"  Total {label}: {len(all_traces)} traces, {len(set(all_urls))} URLs")
    return all_traces, all_urls


def remove_control_packets(traces, urls, min_pkt=175):
    ft, fu = [], []
    for t, u in zip(traces, urls):
        mask = np.abs(t) >= min_pkt
        filtered = t[mask]
        if len(filtered) == 0 or not (np.any(filtered > 0) and np.any(filtered < 0)):
            continue
        ft.append(filtered)
        fu.append(u)
    print(f"  Control packets removed: {len(traces)} -> {len(ft)} traces")
    return ft, fu


def matched_subsample(traces_a, urls_a, traces_b, urls_b, max_per_url, seed=SEED):
    """Subsample both datasets to the same URLs and same count per URL."""
    rng = np.random.RandomState(seed)

    # Find common URLs with enough traces in BOTH datasets
    counts_a = Counter(urls_a)
    counts_b = Counter(urls_b)
    common_urls = sorted([u for u in set(counts_a) & set(counts_b)
                          if counts_a[u] >= max_per_url and counts_b[u] >= max_per_url])

    if len(common_urls) < 5:
        return None, None, None, None, 0

    # Build index maps
    idx_a = {u: [] for u in common_urls}
    idx_b = {u: [] for u in common_urls}
    for i, u in enumerate(urls_a):
        if u in idx_a:
            idx_a[u].append(i)
    for i, u in enumerate(urls_b):
        if u in idx_b:
            idx_b[u].append(i)

    # Subsample
    sa_traces, sa_urls = [], []
    sb_traces, sb_urls = [], []
    for u in common_urls:
        ai = list(idx_a[u])
        bi = list(idx_b[u])
        rng.shuffle(ai)
        rng.shuffle(bi)
        for i in ai[:max_per_url]:
            sa_traces.append(traces_a[i])
            sa_urls.append(urls_a[i])
        for i in bi[:max_per_url]:
            sb_traces.append(traces_b[i])
            sb_urls.append(urls_b[i])

    return sa_traces, sa_urls, sb_traces, sb_urls, len(common_urls)


def build_dfnet(input_shape, n_classes):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Conv1D, MaxPooling1D, BatchNormalization,
                                          Activation, Flatten, Dense, Dropout, ELU)
    from tensorflow.keras.initializers import GlorotUniform
    return Sequential([
        Conv1D(32, 16, padding='same', input_shape=input_shape),
        BatchNormalization(), ELU(alpha=1.0),
        Conv1D(32, 16, padding='same'),
        BatchNormalization(), ELU(alpha=1.0),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Conv1D(64, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        Conv1D(64, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Conv1D(128, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        Conv1D(128, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Conv1D(256, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        Conv1D(256, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        Flatten(),
        Dense(512, kernel_initializer=GlorotUniform(seed=0)),
        BatchNormalization(), Activation('relu'), Dropout(0.7),
        Dense(512, kernel_initializer=GlorotUniform(seed=0)),
        BatchNormalization(), Activation('relu'), Dropout(0.5),
        Dense(n_classes, kernel_initializer=GlorotUniform(seed=0)),
        Activation('softmax'),
    ])


def evaluate_dfnet(raw_traces, y, n_classes, label=""):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    X = np.zeros((len(raw_traces), FIXED_LENGTH), dtype=np.float32)
    for i, t in enumerate(raw_traces):
        ln = min(len(t), FIXED_LENGTH)
        X[i, :ln] = t[:ln]
    X = X.reshape((len(raw_traces), FIXED_LENGTH, 1))

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        y_train_cat = to_categorical(y_train, n_classes)

        tf.random.set_seed(SEED + fold)
        model = build_dfnet(X_train.shape[1:], n_classes)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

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
        print(f"    [{label}] Fold {fold+1}: Acc={acc:.4f}  F1={f1:.4f}")

        del model
        tf.keras.backend.clear_session()

    return fold_metrics


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------

def generate_figures(results, figures_dir):
    """Generate publication-quality comparison figures."""
    thresholds = sorted(results.keys())
    undef_accs = [results[t]['undefended']['accuracy'] * 100 for t in thresholds]
    def_accs = [results[t]['defended']['accuracy'] * 100 for t in thresholds]
    undef_stds = [results[t]['undefended']['accuracy_std'] * 100 for t in thresholds]
    def_stds = [results[t]['defended']['accuracy_std'] * 100 for t in thresholds]
    reductions = [results[t]['reduction_pct'] for t in thresholds]

    # Style
    plt.rcParams.update({
        'font.size': 12, 'font.family': 'serif',
        'axes.grid': True, 'grid.alpha': 0.3,
        'figure.dpi': 300,
    })

    # ----- Figure 1: Grouped bar chart -----
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(thresholds))
    width = 0.35

    bars1 = ax.bar(x - width/2, undef_accs, width, yerr=undef_stds,
                   label='Undefended', color='#e74c3c', capsize=4, alpha=0.85)
    bars2 = ax.bar(x + width/2, def_accs, width, yerr=def_stds,
                   label='WTF-PAD Defended', color='#2ecc71', capsize=4, alpha=0.85)

    ax.set_xlabel('Traces per URL', fontsize=14)
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=14)
    ax.set_title('DFNet Attack Accuracy: Undefended vs WTF-PAD Defended', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(thresholds, fontsize=12)
    ax.legend(fontsize=12, loc='upper left')
    ax.set_ylim(0, 105)

    # Add value labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 2,
                f'{h:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 2,
                f'{h:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    path1 = os.path.join(figures_dir, 'fig_matched_bar_comparison.png')
    plt.savefig(path1, dpi=300, bbox_inches='tight')
    plt.savefig(path1.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path1}")

    # ----- Figure 2: Line plot with error bands -----
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(thresholds, undef_accs, 'o-', color='#e74c3c', linewidth=2.5,
            markersize=10, label='Undefended', zorder=5)
    ax.fill_between(thresholds,
                    [a - s for a, s in zip(undef_accs, undef_stds)],
                    [a + s for a, s in zip(undef_accs, undef_stds)],
                    color='#e74c3c', alpha=0.15)

    ax.plot(thresholds, def_accs, 's-', color='#2ecc71', linewidth=2.5,
            markersize=10, label='WTF-PAD Defended', zorder=5)
    ax.fill_between(thresholds,
                    [a - s for a, s in zip(def_accs, def_stds)],
                    [a + s for a, s in zip(def_accs, def_stds)],
                    color='#2ecc71', alpha=0.15)

    # Annotate the gap
    for i, t in enumerate(thresholds):
        gap = undef_accs[i] - def_accs[i]
        mid_y = (undef_accs[i] + def_accs[i]) / 2
        ax.annotate(f'{gap:.1f}pp', xy=(t, mid_y),
                    fontsize=9, ha='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax.set_xlabel('Traces per URL', fontsize=14)
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=14)
    ax.set_title('DFNet Accuracy Scaling: Undefended vs WTF-PAD Defended', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_ylim(0, 105)
    ax.set_xticks(thresholds)

    plt.tight_layout()
    path2 = os.path.join(figures_dir, 'fig_matched_line_comparison.png')
    plt.savefig(path2, dpi=300, bbox_inches='tight')
    plt.savefig(path2.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path2}")

    # ----- Figure 3: Accuracy reduction bar chart -----
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#3498db' if r > 0 else '#95a5a6' for r in reductions]
    bars = ax.bar(thresholds, reductions, width=6, color=colors, alpha=0.85,
                  edgecolor='black', linewidth=0.5)

    for bar, r in zip(bars, reductions):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'{r:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xlabel('Traces per URL', fontsize=14)
    ax.set_ylabel('Accuracy Reduction (%)', fontsize=14)
    ax.set_title('WTF-PAD Defense Effectiveness at Different Data Levels', fontsize=15, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xticks(thresholds)

    plt.tight_layout()
    path3 = os.path.join(figures_dir, 'fig_accuracy_reduction.png')
    plt.savefig(path3, dpi=300, bbox_inches='tight')
    plt.savefig(path3.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path3}")

    # ----- Figure 4: Combined defense comparison (if full data available) -----
    fig, ax = plt.subplots(figsize=(10, 6))

    strategies = ['No Defense', 'Constant\n(10%)', 'Adaptive\n(10%)', 'Burst\n(10%)', 'WTF-PAD\n(live 10%)']
    # Use results from padding-strategy-results.json and defended evaluation
    strat_accs = [98.55, 98.60, 98.47, 98.28, 95.36]
    strat_colors = ['#e74c3c', '#f39c12', '#e67e22', '#d35400', '#2ecc71']

    bars = ax.bar(strategies, strat_accs, color=strat_colors, alpha=0.85,
                  edgecolor='black', linewidth=0.5, width=0.6)

    for bar, acc in zip(bars, strat_accs):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('DFNet Accuracy (%)', fontsize=14)
    ax.set_title('DFNet Accuracy Under Different Defense Strategies (10% Overhead)',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(90, 100)
    ax.axhline(y=98.55, color='red', linestyle='--', alpha=0.5, label='Baseline')

    plt.tight_layout()
    path4 = os.path.join(figures_dir, 'fig_all_strategies_comparison.png')
    plt.savefig(path4, dpi=300, bbox_inches='tight')
    plt.savefig(path4.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path4}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    np.random.seed(SEED)

    print("=" * 70)
    print("MATCHED COMPARISON: Undefended vs WTF-PAD Defended")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Thresholds: {THRESHOLDS} traces/URL\n")

    # Load both datasets
    undef_files, def_files = discover_files(TRACES_DIR)
    print(f"Found {len(undef_files)} undefended, {len(def_files)} defended files\n")

    print("Loading undefended traces:")
    undef_traces, undef_urls = load_traces(undef_files, "undefended")
    print("\nRemoving control packets (undefended)...")
    undef_traces, undef_urls = remove_control_packets(undef_traces, undef_urls, MIN_PACKET_SIZE)

    print("\nLoading defended (WTF-PAD) traces:")
    def_traces, def_urls = load_traces(def_files, "defended")
    print("\nRemoving control packets (defended)...")
    def_traces, def_urls = remove_control_packets(def_traces, def_urls, MIN_PACKET_SIZE)

    # Run matched comparison at each threshold
    all_results = {}

    for threshold in THRESHOLDS:
        print(f"\n{'='*70}")
        print(f"THRESHOLD: {threshold} traces/URL (matched)")
        print(f"{'='*70}")

        # Matched subsample
        su_traces, su_urls, sd_traces, sd_urls, n_urls = matched_subsample(
            undef_traces, undef_urls, def_traces, def_urls, threshold)

        if n_urls < 5:
            print(f"  SKIPPING: Only {n_urls} common URLs with >= {threshold} traces")
            continue

        # Encode with same label encoder
        le = LabelEncoder()
        all_urls_combined = sorted(set(su_urls))
        le.fit(all_urls_combined)
        n_classes = len(le.classes_)
        y_undef = le.transform(su_urls)
        y_def = le.transform(sd_urls)

        print(f"  Matched: {n_urls} URLs, {len(su_urls)} traces each, {n_classes} classes")

        # Evaluate undefended
        print(f"\n  --- Undefended ---")
        undef_metrics = evaluate_dfnet(su_traces, y_undef, n_classes,
                                        label=f"Undef-{threshold}")
        u_acc = np.mean(undef_metrics['accuracy'])
        u_std = np.std(undef_metrics['accuracy'])
        u_f1 = np.mean(undef_metrics['f1'])
        print(f"  Undefended: {u_acc:.4f} +/- {u_std:.4f}")

        # Evaluate defended
        print(f"\n  --- WTF-PAD Defended ---")
        def_metrics = evaluate_dfnet(sd_traces, y_def, n_classes,
                                      label=f"Def-{threshold}")
        d_acc = np.mean(def_metrics['accuracy'])
        d_std = np.std(def_metrics['accuracy'])
        d_f1 = np.mean(def_metrics['f1'])
        print(f"  Defended: {d_acc:.4f} +/- {d_std:.4f}")

        reduction = (u_acc - d_acc) / u_acc * 100 if u_acc > 0 else 0
        abs_drop = (u_acc - d_acc) * 100

        print(f"\n  ** Reduction: {reduction:.1f}% ({abs_drop:.1f} percentage points) **")

        all_results[threshold] = {
            "threshold": threshold,
            "n_classes": n_classes,
            "n_urls": n_urls,
            "traces_per_class": threshold,
            "total_traces_each": len(su_urls),
            "undefended": {
                "accuracy": float(u_acc),
                "accuracy_std": float(u_std),
                "precision": float(np.mean(undef_metrics['precision'])),
                "recall": float(np.mean(undef_metrics['recall'])),
                "f1": float(u_f1),
                "fold_accuracies": [float(a) for a in undef_metrics['accuracy']],
            },
            "defended": {
                "accuracy": float(d_acc),
                "accuracy_std": float(d_std),
                "precision": float(np.mean(def_metrics['precision'])),
                "recall": float(np.mean(def_metrics['recall'])),
                "f1": float(d_f1),
                "fold_accuracies": [float(a) for a in def_metrics['accuracy']],
            },
            "reduction_pct": float(reduction),
            "absolute_drop_pp": float(abs_drop),
        }

    # --- Summary Table ---
    print(f"\n\n{'='*70}")
    print("SUMMARY: Matched Comparison — Undefended vs WTF-PAD Defended")
    print(f"{'='*70}")
    header = f"{'Traces/URL':>12} {'Classes':>8} {'Undefended':>16} {'Defended':>16} {'Reduction':>12} {'Drop (pp)':>10}"
    print(header)
    print("-" * len(header))
    for t in sorted(all_results.keys()):
        r = all_results[t]
        u = r['undefended']
        d = r['defended']
        print(f"{t:>12} {r['n_classes']:>8} "
              f"{u['accuracy']*100:.1f}%+/-{u['accuracy_std']*100:.1f}% "
              f"{d['accuracy']*100:.1f}%+/-{d['accuracy_std']*100:.1f}% "
              f"{r['reduction_pct']:>+10.1f}% {r['absolute_drop_pp']:>+8.1f}pp")

    # Also add full-data results for context
    print(f"\n  Full data (for context):")
    print(f"  Undefended (10 runs, ~99/URL): 98.55%")
    print(f"  Defended   (5 runs,  ~50/URL): 95.36%  -> 3.2% reduction")

    # --- Save JSON ---
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "description": "Matched comparison of DFNet accuracy on undefended vs WTF-PAD defended QUIC traces at different data levels",
        "config": {
            "thresholds": THRESHOLDS,
            "n_splits": N_SPLITS,
            "seed": SEED,
            "fixed_length": FIXED_LENGTH,
            "min_packet_size": MIN_PACKET_SIZE,
            "defense": {
                "name": "WTF-PAD",
                "max_overhead_pct": 10,
                "histogram_ms": [10, 25, 50, 100],
            },
        },
        "matched_results": {str(k): v for k, v in all_results.items()},
        "full_data_results": {
            "undefended": {"accuracy": 0.9855, "traces_per_url": 99, "n_runs": 10},
            "defended": {"accuracy": 0.9536, "traces_per_url": 50, "n_runs": 5},
            "reduction_pct": 3.2,
        },
    }

    json_path = os.path.join(RESULTS_DIR, "matched-comparison-results.json")
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    # --- Generate Figures ---
    if all_results:
        print("\nGenerating figures...")
        generate_figures(all_results, FIGURES_DIR)
        print("Done.")
