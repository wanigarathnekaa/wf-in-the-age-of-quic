"""Closed-world DFNet evaluation with expanded URL set (100+ classes).

Compares defense effectiveness at larger scale. Tests whether increasing
the number of monitored classes changes the defense's impact.

Evaluates:
  1. Undefended baseline
  2. WTF-PAD 10% (live transport-layer)
  3. WTF-PAD 75%+Burst (live transport-layer)

All datasets filtered to common URLs with >= MIN_TRACES_PER_URL traces.

Usage:
    python evaluate_expanded_closed.py [--traces-dir DIR]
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 10  # Lower threshold for expanded set

RESULTS_DIR = "results/expanded-closed"
FIGURES_DIR = "results/expanded-closed/figures"

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data loading (reused from evaluate_reliable.py)
# ---------------------------------------------------------------------------

def load_traces(file_list, label):
    all_sizes, all_urls = [], []
    for fpath in file_list:
        if not os.path.exists(fpath):
            print(f"  WARNING: {fpath} not found, skipping")
            continue
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                sizes = np.array(f['sizes'][i], dtype=np.float32)
                all_sizes.append(sizes)
                all_urls.append(url)
        print(f"  {os.path.basename(fpath)}: {len(labels_raw)} traces")
    counts = Counter(all_urls)
    print(f"  Total {label}: {len(all_sizes)} traces, {len(counts)} URLs")
    return all_sizes, all_urls


def remove_control_packets(sizes_list, urls, min_pkt=175):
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


def discover_condition_files(traces_dir):
    """Discover trace files for each condition."""
    undef, def10, w75 = [], [], []
    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        if 'unmonitored' in f.lower():
            continue  # Skip unmonitored for closed-world
        path = os.path.join(traces_dir, f)
        if f.startswith('wtfpad75-run') or f.startswith('expanded-wtfpad75'):
            w75.append(path)
        elif f.startswith('expanded-wtfpad10'):
            def10.append(path)
        elif 'undefended' in f or f.startswith('expanded-undef'):
            undef.append(path)
        elif f == 'monitored-traces.hdf':
            undef.append(path)
        elif f.startswith('defended') and 'undefended' not in f:
            def10.append(path)
    return undef, def10, w75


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
    """5-fold CV evaluation. Returns metrics dict and per-class predictions."""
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

        print(f"    [{label}] Fold {fold+1}: Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}",
              flush=True)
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

def generate_figures(all_results, n_classes, figures_dir):
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif',
                         'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 300})

    # --- Figure 1: Bar chart comparison ---
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(all_results.keys())
    accs = [all_results[n]['accuracy'] * 100 for n in names]
    stds = [all_results[n]['accuracy_std'] * 100 for n in names]

    color_map = {
        'Undefended': '#e74c3c',
        'WTF-PAD 10%': '#2ecc71',
        'WTF-PAD 75%+Burst': '#27ae60',
    }
    colors = [color_map.get(n, '#3498db') for n in names]

    bars = ax.bar(range(len(names)), accs, yerr=stds, capsize=8,
                  color=colors, alpha=0.85, edgecolor='black', linewidth=0.5, width=0.5)

    for bar, acc, std in zip(bars, accs, stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.5,
                f'{acc:.1f}%', ha='center', fontsize=13, fontweight='bold')

    ax.set_xticks(range(len(names)))
    n_traces = [all_results[n].get('n_traces', 0) for n in names]
    n_runs = [all_results[n].get('n_runs', 0) for n in names]
    xlabels = [f"{n}\n({nr} runs, {nt} traces)" for n, nr, nt in zip(names, n_runs, n_traces)]
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=14)
    ax.set_title(f'Expanded Closed-World Evaluation ({n_classes} classes)\n'
                 f'{N_SPLITS}-fold stratified CV, no subsampling',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(max(0, min(accs) - 15), 101)

    baseline = accs[0]
    ax.axhline(y=baseline, color='red', linestyle='--', alpha=0.3)

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_expanded_closed_comparison.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 2: Reduction chart ---
    fig, ax = plt.subplots(figsize=(10, 5))
    defense_names = [n for n in names if n != 'Undefended']
    reductions = [all_results[n].get('reduction_pct', 0) for n in defense_names]
    p_values = [all_results[n].get('p_value', 1) for n in defense_names]
    d_colors = [color_map.get(n, '#3498db') for n in defense_names]

    bars = ax.barh(range(len(defense_names)), reductions, color=d_colors,
                   alpha=0.85, edgecolor='black', linewidth=0.5, height=0.5)

    for bar, red, pv in zip(bars, reductions, p_values):
        sig = " *" if pv < 0.05 else ""
        x_pos = bar.get_width() + 0.1 if bar.get_width() >= 0 else bar.get_width() - 0.5
        ax.text(x_pos, bar.get_y() + bar.get_height()/2.,
                f'{red:.2f}% (p={pv:.4f}){sig}',
                ha='left' if red >= 0 else 'right', va='center',
                fontsize=11, fontweight='bold')

    ax.set_yticks(range(len(defense_names)))
    ax.set_yticklabels(defense_names, fontsize=12)
    ax.set_xlabel('Accuracy Reduction from Baseline (%)', fontsize=13)
    ax.set_title(f'Defense Effectiveness: Expanded Set ({n_classes} classes)\n'
                 f'(Higher = better defense)',
                 fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.invert_yaxis()

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_expanded_closed_reduction.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 3: Class scaling comparison (if prior 47-class results exist) ---
    prior_results_path = os.path.join("results/comparative", "reliable-results.json")
    if os.path.exists(prior_results_path):
        try:
            with open(prior_results_path) as pf:
                prior = json.load(pf)
            prior_results = prior.get('results', {})

            fig, ax = plt.subplots(figsize=(10, 6))
            prior_n = prior.get('datasets', {}).get('undefended', {}).get('n_classes', 47)

            conditions_compare = ['Undefended', 'WTF-PAD 10%', 'WTF-PAD 75%+Burst']
            prior_keys = {
                'Undefended': 'No Defense (Undefended)',
                'WTF-PAD 10%': 'WTF-PAD Defended (Live)',
                'WTF-PAD 75%+Burst': 'WTF-PAD 75%+Burst (Live)',
            }

            x = np.arange(len(conditions_compare))
            width = 0.35

            prior_accs, expanded_accs = [], []
            for cond in conditions_compare:
                pk = prior_keys.get(cond, cond)
                if pk in prior_results:
                    prior_accs.append(prior_results[pk]['accuracy'] * 100)
                else:
                    prior_accs.append(0)
                if cond in all_results:
                    expanded_accs.append(all_results[cond]['accuracy'] * 100)
                else:
                    expanded_accs.append(0)

            ax.bar(x - width/2, prior_accs, width, label=f'{prior_n} classes (prior)',
                   color='#3498db', alpha=0.85, edgecolor='black', linewidth=0.5)
            ax.bar(x + width/2, expanded_accs, width, label=f'{n_classes} classes (expanded)',
                   color='#e67e22', alpha=0.85, edgecolor='black', linewidth=0.5)

            ax.set_xticks(x)
            ax.set_xticklabels(conditions_compare, fontsize=11)
            ax.set_ylabel('DFNet Accuracy (%)', fontsize=13)
            ax.set_title('Effect of Class Count on Attack Accuracy\n'
                         f'{prior_n} vs {n_classes} monitored classes',
                         fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.set_ylim(max(0, min(prior_accs + expanded_accs) - 15), 101)

            plt.tight_layout()
            p = os.path.join(figures_dir, 'fig_class_scaling_comparison.png')
            plt.savefig(p, dpi=300, bbox_inches='tight')
            plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
            plt.close()
            print(f"  Saved: {p}")
        except Exception as e:
            print(f"  Could not generate scaling comparison: {e}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Expanded closed-world WF evaluation")
    parser.add_argument('--traces-dir', default=TRACES_DIR,
                        help='Directory containing trace HDF files')
    args = parser.parse_args()

    traces_dir = args.traces_dir

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("EXPANDED CLOSED-WORLD EVALUATION (100+ classes)", flush=True)
    print("=" * 70, flush=True)
    print(f"Timestamp: {datetime.now().isoformat()}", flush=True)
    print(f"Traces dir: {traces_dir}\n", flush=True)

    # --- Discover files ---
    undef_files, def10_files, w75_files = discover_condition_files(traces_dir)
    print(f"Found: {len(undef_files)} undefended, {len(def10_files)} WTF-PAD 10%, "
          f"{len(w75_files)} WTF-PAD 75% files\n", flush=True)

    if not undef_files:
        print("ERROR: No undefended trace files found.", flush=True)
        sys.exit(1)

    # --- Load all conditions ---
    datasets = {}

    print("Loading undefended traces:", flush=True)
    u_sizes, u_urls = load_traces(undef_files, "undefended")
    u_sizes, u_urls = remove_control_packets(u_sizes, u_urls, MIN_PACKET_SIZE)
    datasets['Undefended'] = (u_sizes, u_urls, len(undef_files))

    if def10_files:
        print("\nLoading WTF-PAD 10% traces:", flush=True)
        d_sizes, d_urls = load_traces(def10_files, "wtfpad10")
        d_sizes, d_urls = remove_control_packets(d_sizes, d_urls, MIN_PACKET_SIZE)
        datasets['WTF-PAD 10%'] = (d_sizes, d_urls, len(def10_files))

    if w75_files:
        print("\nLoading WTF-PAD 75%+Burst traces:", flush=True)
        w_sizes, w_urls = load_traces(w75_files, "wtfpad75")
        w_sizes, w_urls = remove_control_packets(w_sizes, w_urls, MIN_PACKET_SIZE)
        datasets['WTF-PAD 75%+Burst'] = (w_sizes, w_urls, len(w75_files))

    # --- Find common URLs across all conditions ---
    print("\nFinding common URLs across all conditions...", flush=True)
    all_url_counts = {}
    for name, (sizes, urls, _) in datasets.items():
        all_url_counts[name] = Counter(urls)

    common = None
    for name, counts in all_url_counts.items():
        qualified = {u for u, c in counts.items() if c >= MIN_TRACES_PER_URL}
        common = qualified if common is None else common & qualified
    common = sorted(common)
    valid = set(common)

    n_classes = len(common)
    print(f"  Common URLs (>= {MIN_TRACES_PER_URL} traces in all conditions): {n_classes}")

    # --- Filter and encode ---
    le = LabelEncoder()
    le.fit(common)

    filtered_datasets = {}
    for name, (sizes, urls, n_runs) in datasets.items():
        f_sizes = [s for s, u in zip(sizes, urls) if u in valid]
        f_urls = [u for u in urls if u in valid]
        y = le.transform(f_urls)
        filtered_datasets[name] = (f_sizes, y, n_runs)
        c = Counter(f_urls)
        print(f"  {name}: {len(f_sizes)} traces, ~{len(f_sizes)//n_classes}/class "
              f"(range: {min(c.values())}-{max(c.values())})")

    # --- Evaluate ---
    all_results = {}
    baseline_acc = None

    for name, (sizes, y, n_runs) in filtered_datasets.items():
        print(f"\n{'='*70}", flush=True)
        print(f"Evaluating: {name} ({len(sizes)} traces, {n_classes} classes)", flush=True)
        print(f"{'='*70}", flush=True)

        metrics, yt, yp = evaluate_dfnet(sizes, y, n_classes, name)
        summary = metrics_summary(metrics)

        result = {
            **summary,
            "n_traces": len(sizes),
            "n_classes": n_classes,
            "n_runs": n_runs,
            "traces_per_class_avg": len(sizes) // n_classes,
        }

        if baseline_acc is None:
            baseline_acc = summary['accuracy']
            result['reduction_pct'] = 0.0
        else:
            reduction = (baseline_acc - summary['accuracy']) / baseline_acc * 100
            _, p_val = stats.ttest_ind(
                filtered_datasets['Undefended'][1],  # This is wrong - need fold accs
                metrics['accuracy']  # But this is fold accuracies
            )
            # Use fold accuracies for t-test
            base_fold_accs = all_results['Undefended']['fold_accuracies']
            _, p_val = stats.ttest_ind(base_fold_accs, metrics['accuracy'])
            result['reduction_pct'] = float(reduction)
            result['p_value'] = float(p_val)

        all_results[name] = result

        print(f"\n  => Accuracy: {summary['accuracy']:.4f} +/- {summary['accuracy_std']:.4f}")
        if 'reduction_pct' in result and result['reduction_pct'] != 0:
            print(f"  => Reduction: {result['reduction_pct']:.2f}% "
                  f"(p={result.get('p_value', 1):.4f})")

    # --- Summary ---
    print(f"\n\n{'='*70}", flush=True)
    print(f"EXPANDED CLOSED-WORLD SUMMARY ({n_classes} classes)", flush=True)
    print(f"{'='*70}", flush=True)
    header = f"{'Defense':<24} {'Traces':>7} {'Accuracy':>16} {'F1':>8} {'Reduction':>10} {'p-value':>10}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, r in all_results.items():
        red = f"{r['reduction_pct']:.2f}%" if r['reduction_pct'] != 0 else "-"
        pv = f"{r.get('p_value', 1):.4f}" if 'p_value' in r else "-"
        sig = " *" if r.get('p_value', 1) < 0.05 else "  "
        print(f"{name:<24} {r['n_traces']:>7} "
              f"{r['accuracy']*100:.1f}%+/-{r['accuracy_std']*100:.1f}% "
              f"{r['f1']:.4f} {red:>10} {pv:>8}{sig}", flush=True)

    # --- Save ---
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "description": f"Expanded closed-world DFNet evaluation ({n_classes} classes)",
        "methodology": {
            "model": "DFNet (Sirinam et al., 2018)",
            "input": f"{FIXED_LENGTH}-length packet size sequences",
            "evaluation": f"{N_SPLITS}-fold stratified cross-validation",
            "preprocessing": f"Control packet removal (|size| >= {MIN_PACKET_SIZE} bytes)",
            "subsampling": "NONE — all available traces used",
        },
        "n_classes": n_classes,
        "results": all_results,
    }

    json_path = os.path.join(RESULTS_DIR, "expanded-closed-results.json")
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {json_path}", flush=True)

    # --- Figures ---
    print("\nGenerating figures...", flush=True)
    generate_figures(all_results, n_classes, FIGURES_DIR)

    print("\nDone.", flush=True)
