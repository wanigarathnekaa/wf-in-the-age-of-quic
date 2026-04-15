"""Cross-Defense DFNet Evaluation.

Tests classifier transferability across different WTF-PAD configurations.
Demonstrates that changing the padding strategy breaks classifier generalization.

Scenarios:
  Same-condition (baseline):
    1. Train Undefended    -> Test Undefended     (attack baseline)
    2. Train Improved120   -> Test Improved120     (defense effectiveness)
    3. Train WTF-PAD75     -> Test WTF-PAD75       (prior defense)

  Cross-condition (transferability):
    4. Train Improved120   -> Test WTF-PAD75       (cross-defense)
    5. Train WTF-PAD75     -> Test Improved120     (cross-defense)
    6. Train Undefended    -> Test Improved120     (undefended model vs defense)
    7. Train Undefended    -> Test WTF-PAD75       (undefended model vs defense)

Usage:
    python evaluate_cross_defense.py [--traces-dir DIR]
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces/saved"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 8

RESULTS_DIR = "results/cross-defense"
FIGURES_DIR = "results/cross-defense/figures"

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_condition(traces_dir, prefix, label):
    """Load all HDF runs for a condition (e.g., prefix='improved120-run')."""
    all_sizes, all_urls = [], []
    files = sorted([f for f in os.listdir(traces_dir)
                    if f.startswith(prefix) and f.endswith('.hdf')])
    for fn in files:
        fpath = os.path.join(traces_dir, fn)
        try:
            with h5py.File(fpath, 'r') as f:
                labels_raw = f['labels'][:]
                for i in range(len(labels_raw)):
                    url = labels_raw[i][0].decode()
                    sizes = np.array(f['sizes'][i], dtype=np.float32)
                    all_sizes.append(sizes)
                    all_urls.append(url)
            print(f"  {fn}: {len(labels_raw)} traces")
        except Exception as e:
            print(f"  WARNING: {fn} failed: {e}")
    counts = Counter(all_urls)
    print(f"  Total {label}: {len(all_sizes)} traces, {len(counts)} URLs, {len(files)} runs")
    return all_sizes, all_urls, len(files)


def remove_control_packets(sizes_list, urls, min_pkt=175):
    """Remove small control packets (ACKs, etc.) that don't carry payload."""
    fs, fu = [], []
    for s, u in zip(sizes_list, urls):
        mask = np.abs(s) >= min_pkt
        filtered = s[mask]
        if len(filtered) == 0 or not (np.any(filtered > 0) and np.any(filtered < 0)):
            continue
        fs.append(filtered)
        fu.append(u)
    print(f"  After filtering: {len(sizes_list)} -> {len(fs)} traces")
    return fs, fu


def prepare_X(raw_traces):
    """Convert variable-length traces to fixed-length DFNet input."""
    X = np.zeros((len(raw_traces), FIXED_LENGTH), dtype=np.float32)
    for i, t in enumerate(raw_traces):
        ln = min(len(t), FIXED_LENGTH)
        X[i, :ln] = t[:ln]
    return X.reshape((len(raw_traces), FIXED_LENGTH, 1))


# ---------------------------------------------------------------------------
# DFNet model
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


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------

def evaluate_same_condition(X, y, n_classes, label=""):
    """Standard 5-fold CV: train and test on the same condition."""
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.model_selection import StratifiedKFold

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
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

        print(f"    [{label}] Fold {fold+1}: Acc={acc:.4f} P={prec:.4f} R={rec:.4f} F1={f1:.4f}",
              flush=True)
        del model
        tf.keras.backend.clear_session()

    return fold_metrics


def evaluate_cross_condition(X_train, y_train, X_test, y_test, n_classes, label=""):
    """Train on one condition, test on another. Repeated N_SPLITS times for stability."""
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}

    for fold in range(N_SPLITS):
        tf.random.set_seed(SEED + fold)
        # Shuffle training data differently each fold
        perm = np.random.RandomState(SEED + fold).permutation(len(X_train))
        X_tr = X_train[perm]
        y_tr = y_train[perm]
        y_tr_cat = to_categorical(y_tr, n_classes)

        model = build_dfnet(X_tr.shape[1:], n_classes)
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(X_tr, y_tr_cat, epochs=30, batch_size=32,
                  validation_split=0.2, callbacks=[es], verbose=0)

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0)

        fold_metrics['accuracy'].append(acc)
        fold_metrics['precision'].append(prec)
        fold_metrics['recall'].append(rec)
        fold_metrics['f1'].append(f1)

        print(f"    [{label}] Run {fold+1}: Acc={acc:.4f} P={prec:.4f} R={rec:.4f} F1={f1:.4f}",
              flush=True)
        del model
        tf.keras.backend.clear_session()

    return fold_metrics


def metrics_summary(m):
    return {
        "accuracy": float(np.mean(m['accuracy'])),
        "accuracy_std": float(np.std(m['accuracy'])),
        "precision": float(np.mean(m['precision'])),
        "recall": float(np.mean(m['recall'])),
        "f1": float(np.mean(m['f1'])),
        "fold_accuracies": [float(a) for a in m['accuracy']],
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_figures(all_results, n_classes, figures_dir):
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 300})

    # Separate same-condition and cross-condition results
    same = {k: v for k, v in all_results.items() if 'Train' not in k}
    cross = {k: v for k, v in all_results.items() if 'Train' in k}

    # --- Figure 1: Same-condition bar chart ---
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(same.keys())
    accs = [same[n]['accuracy'] * 100 for n in names]
    stds = [same[n]['accuracy_std'] * 100 for n in names]

    colors = ['#e74c3c', '#2ecc71', '#3498db']
    bars = ax.bar(range(len(names)), accs, yerr=stds, capsize=8,
                  color=colors[:len(names)], alpha=0.85, edgecolor='black',
                  linewidth=0.5, width=0.5)
    for bar, acc, std in zip(bars, accs, stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.5,
                f'{acc:.1f}%', ha='center', fontsize=12, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=13)
    ax.set_title(f'Same-Condition Evaluation ({n_classes} classes, {N_SPLITS}-fold CV)',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(max(0, min(accs) - 15), 101)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'fig_same_condition.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(figures_dir, 'fig_same_condition.pdf'), bbox_inches='tight')
    plt.close()

    # --- Figure 2: Cross-condition heatmap ---
    if cross:
        conditions = ['Undefended', 'WTF-PAD 75%', 'Improved 120%']
        matrix = np.full((len(conditions), len(conditions)), np.nan)

        # Fill diagonal with same-condition results
        name_map = {
            'Undefended': 0, 'WTF-PAD 75%': 1, 'Improved 120%': 2
        }
        for name, idx in name_map.items():
            if name in same:
                matrix[idx, idx] = same[name]['accuracy'] * 100

        # Fill off-diagonal with cross-condition results
        cross_map = {
            'Train Improved120 -> Test WTF-PAD75': (2, 1),
            'Train WTF-PAD75 -> Test Improved120': (1, 2),
            'Train Undefended -> Test Improved120': (0, 2),
            'Train Undefended -> Test WTF-PAD75': (0, 1),
        }
        for name, (r, c) in cross_map.items():
            if name in cross:
                matrix[r, c] = cross[name]['accuracy'] * 100

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap='RdYlGn_r', vmin=0, vmax=100, aspect='auto')

        ax.set_xticks(range(len(conditions)))
        ax.set_yticks(range(len(conditions)))
        ax.set_xticklabels(conditions, fontsize=11)
        ax.set_yticklabels(conditions, fontsize=11)
        ax.set_xlabel('Test Condition', fontsize=13, fontweight='bold')
        ax.set_ylabel('Train Condition', fontsize=13, fontweight='bold')
        ax.set_title(f'Cross-Defense Transferability ({n_classes} classes)\n'
                     f'DFNet Accuracy (%) — Lower off-diagonal = better defense',
                     fontsize=13, fontweight='bold')

        for i in range(len(conditions)):
            for j in range(len(conditions)):
                if not np.isnan(matrix[i, j]):
                    color = 'white' if matrix[i, j] > 60 else 'black'
                    ax.text(j, i, f'{matrix[i,j]:.1f}%', ha='center', va='center',
                            fontsize=14, fontweight='bold', color=color)

        plt.colorbar(im, label='Accuracy (%)')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'fig_cross_defense_heatmap.png'),
                    dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(figures_dir, 'fig_cross_defense_heatmap.pdf'),
                    bbox_inches='tight')
        plt.close()

    # --- Figure 3: Combined bar chart ---
    fig, ax = plt.subplots(figsize=(14, 6))
    all_names = list(all_results.keys())
    all_accs = [all_results[n]['accuracy'] * 100 for n in all_names]
    all_stds = [all_results[n]['accuracy_std'] * 100 for n in all_names]

    bar_colors = []
    for n in all_names:
        if 'Train' in n:
            bar_colors.append('#9b59b6')  # Purple for cross-condition
        elif 'Undefended' in n:
            bar_colors.append('#e74c3c')
        elif '75' in n:
            bar_colors.append('#2ecc71')
        else:
            bar_colors.append('#3498db')

    bars = ax.bar(range(len(all_names)), all_accs, yerr=all_stds, capsize=5,
                  color=bar_colors, alpha=0.85, edgecolor='black', linewidth=0.5)
    for bar, acc, std in zip(bars, all_accs, all_stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.3,
                f'{acc:.1f}%', ha='center', fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(all_names)))
    ax.set_xticklabels(all_names, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=13)
    ax.set_title(f'Same-Condition vs Cross-Defense Evaluation ({n_classes} classes)',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='Undefended'),
        Patch(facecolor='#2ecc71', label='WTF-PAD 75% (deterministic)'),
        Patch(facecolor='#3498db', label='Improved 120% (randomized)'),
        Patch(facecolor='#9b59b6', label='Cross-defense'),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'fig_all_scenarios.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(figures_dir, 'fig_all_scenarios.pdf'), bbox_inches='tight')
    plt.close()

    print(f"  Figures saved to {figures_dir}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-defense DFNet evaluation")
    parser.add_argument('--traces-dir', default=TRACES_DIR,
                        help='Directory containing saved HDF trace files')
    args = parser.parse_args()

    traces_dir = args.traces_dir
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("CROSS-DEFENSE DFNET EVALUATION", flush=True)
    print("=" * 70, flush=True)
    print(f"Timestamp: {datetime.now().isoformat()}", flush=True)
    print(f"Traces dir: {traces_dir}\n", flush=True)

    # --- Load all conditions ---
    print("Loading Undefended traces:", flush=True)
    u_sizes, u_urls, u_runs = load_condition(traces_dir, 'undefended-run', 'undefended')
    u_sizes, u_urls = remove_control_packets(u_sizes, u_urls, MIN_PACKET_SIZE)

    print("\nLoading WTF-PAD 75% traces:", flush=True)
    w_sizes, w_urls, w_runs = load_condition(traces_dir, 'wtfpad75-run', 'wtfpad75')
    w_sizes, w_urls = remove_control_packets(w_sizes, w_urls, MIN_PACKET_SIZE)

    print("\nLoading Improved 120% traces:", flush=True)
    i_sizes, i_urls, i_runs = load_condition(traces_dir, 'improved120-run', 'improved120')
    i_sizes, i_urls = remove_control_packets(i_sizes, i_urls, MIN_PACKET_SIZE)

    # --- Find common URLs with sufficient traces in ALL conditions ---
    print("\nFinding common URLs...", flush=True)
    u_counts = Counter(u_urls)
    w_counts = Counter(w_urls)
    i_counts = Counter(i_urls)

    common_urls = sorted(
        {url for url, c in u_counts.items() if c >= MIN_TRACES_PER_URL}
        & {url for url, c in w_counts.items() if c >= MIN_TRACES_PER_URL}
        & {url for url, c in i_counts.items() if c >= MIN_TRACES_PER_URL}
    )
    n_classes = len(common_urls)
    valid = set(common_urls)
    print(f"  Common URLs (>= {MIN_TRACES_PER_URL} traces each): {n_classes}")

    if n_classes < 5:
        print("ERROR: Too few common URLs for evaluation.", flush=True)
        sys.exit(1)

    # --- Filter and encode ---
    le = LabelEncoder()
    le.fit(common_urls)

    def filter_and_encode(sizes, urls):
        f_sizes = [s for s, u in zip(sizes, urls) if u in valid]
        f_urls = [u for u in urls if u in valid]
        y = le.transform(f_urls)
        return f_sizes, y

    u_filt, u_y = filter_and_encode(u_sizes, u_urls)
    w_filt, w_y = filter_and_encode(w_sizes, w_urls)
    i_filt, i_y = filter_and_encode(i_sizes, i_urls)

    print(f"  Undefended: {len(u_filt)} traces")
    print(f"  WTF-PAD 75%: {len(w_filt)} traces")
    print(f"  Improved 120%: {len(i_filt)} traces")

    # --- Prepare feature matrices ---
    X_undef = prepare_X(u_filt)
    X_wtf75 = prepare_X(w_filt)
    X_imp120 = prepare_X(i_filt)

    # =====================================================================
    # SAME-CONDITION EVALUATIONS (5-fold CV)
    # =====================================================================
    all_results = {}

    print(f"\n{'='*70}", flush=True)
    print("SAME-CONDITION: Undefended", flush=True)
    print(f"{'='*70}", flush=True)
    m = evaluate_same_condition(X_undef, u_y, n_classes, "Undefended")
    all_results['Undefended'] = metrics_summary(m)
    all_results['Undefended']['n_traces'] = len(u_filt)
    all_results['Undefended']['n_runs'] = u_runs

    print(f"\n{'='*70}", flush=True)
    print("SAME-CONDITION: WTF-PAD 75%", flush=True)
    print(f"{'='*70}", flush=True)
    m = evaluate_same_condition(X_wtf75, w_y, n_classes, "WTF-PAD 75%")
    all_results['WTF-PAD 75%'] = metrics_summary(m)
    all_results['WTF-PAD 75%']['n_traces'] = len(w_filt)
    all_results['WTF-PAD 75%']['n_runs'] = w_runs

    print(f"\n{'='*70}", flush=True)
    print("SAME-CONDITION: Improved 120%", flush=True)
    print(f"{'='*70}", flush=True)
    m = evaluate_same_condition(X_imp120, i_y, n_classes, "Improved 120%")
    all_results['Improved 120%'] = metrics_summary(m)
    all_results['Improved 120%']['n_traces'] = len(i_filt)
    all_results['Improved 120%']['n_runs'] = i_runs

    # =====================================================================
    # CROSS-CONDITION EVALUATIONS
    # =====================================================================

    cross_scenarios = [
        ("Train Improved120 -> Test WTF-PAD75", X_imp120, i_y, X_wtf75, w_y),
        ("Train WTF-PAD75 -> Test Improved120", X_wtf75, w_y, X_imp120, i_y),
        ("Train Undefended -> Test Improved120", X_undef, u_y, X_imp120, i_y),
        ("Train Undefended -> Test WTF-PAD75", X_undef, u_y, X_wtf75, w_y),
    ]

    for name, X_tr, y_tr, X_te, y_te in cross_scenarios:
        print(f"\n{'='*70}", flush=True)
        print(f"CROSS-CONDITION: {name}", flush=True)
        print(f"  Train: {len(X_tr)} traces, Test: {len(X_te)} traces", flush=True)
        print(f"{'='*70}", flush=True)
        m = evaluate_cross_condition(X_tr, y_tr, X_te, y_te, n_classes, name)
        all_results[name] = metrics_summary(m)
        all_results[name]['n_train'] = len(X_tr)
        all_results[name]['n_test'] = len(X_te)

    # =====================================================================
    # Statistical tests
    # =====================================================================
    baseline_accs = all_results['Undefended']['fold_accuracies']
    for name, result in all_results.items():
        if name == 'Undefended':
            result['reduction_pct'] = 0.0
            result['p_value'] = 1.0
            continue
        _, p_val = stats.ttest_ind(baseline_accs, result['fold_accuracies'])
        reduction = (all_results['Undefended']['accuracy'] - result['accuracy']) / \
                    all_results['Undefended']['accuracy'] * 100
        result['reduction_pct'] = float(reduction)
        result['p_value'] = float(p_val)

    # =====================================================================
    # Summary
    # =====================================================================
    print(f"\n\n{'='*70}", flush=True)
    print(f"CROSS-DEFENSE EVALUATION SUMMARY ({n_classes} classes)", flush=True)
    print(f"{'='*70}", flush=True)

    header = f"{'Scenario':<42} {'Traces':>7} {'Accuracy':>16} {'F1':>8} {'Reduction':>10} {'p-value':>10}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    print("\n  SAME-CONDITION (train & test on same defense):")
    for name in ['Undefended', 'WTF-PAD 75%', 'Improved 120%']:
        r = all_results[name]
        red = f"{r['reduction_pct']:.2f}%" if r['reduction_pct'] != 0 else "-"
        pv = f"{r.get('p_value', 1):.4f}" if r.get('p_value', 1) < 1 else "-"
        sig = " *" if r.get('p_value', 1) < 0.05 else ""
        print(f"  {name:<40} {r['n_traces']:>7} "
              f"{r['accuracy']*100:.1f}%+/-{r['accuracy_std']*100:.1f}% "
              f"{r['f1']:.4f} {red:>10} {pv:>8}{sig}", flush=True)

    print("\n  CROSS-CONDITION (train on one, test on another):")
    for name in cross_scenarios:
        n = name[0]
        r = all_results[n]
        red = f"{r['reduction_pct']:.2f}%"
        pv = f"{r.get('p_value', 1):.4f}"
        sig = " *" if r.get('p_value', 1) < 0.05 else ""
        print(f"  {n:<40} {r.get('n_test', 0):>7} "
              f"{r['accuracy']*100:.1f}%+/-{r['accuracy_std']*100:.1f}% "
              f"{r['f1']:.4f} {red:>10} {pv:>8}{sig}", flush=True)

    # --- Save results ---
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "description": f"Cross-defense DFNet evaluation ({n_classes} classes)",
        "methodology": {
            "model": "DFNet (Sirinam et al., 2018)",
            "input": f"{FIXED_LENGTH}-length signed packet size sequences",
            "same_condition": f"{N_SPLITS}-fold stratified cross-validation",
            "cross_condition": f"{N_SPLITS} training runs with different random seeds",
            "preprocessing": f"Control packet removal (|size| >= {MIN_PACKET_SIZE} bytes)",
        },
        "conditions": {
            "undefended": {"runs": u_runs, "traces": len(u_filt)},
            "wtfpad75": {"runs": w_runs, "traces": len(w_filt),
                         "config": "deterministic, 75% overhead, histogram [10,25,50,100]ms"},
            "improved120": {"runs": i_runs, "traces": len(i_filt),
                            "config": "randomized, 120% overhead, histogram [5,10,15,25]ms"},
        },
        "n_classes": n_classes,
        "common_urls": common_urls,
        "results": all_results,
    }

    json_path = os.path.join(RESULTS_DIR, "cross-defense-results.json")
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {json_path}", flush=True)

    # --- Generate figures ---
    print("\nGenerating figures...", flush=True)
    generate_figures(all_results, n_classes, FIGURES_DIR)

    print("\nDone.", flush=True)
