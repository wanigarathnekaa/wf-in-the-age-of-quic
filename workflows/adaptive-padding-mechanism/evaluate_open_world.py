"""Open-world evaluation of WF defenses using DFNet.

Trains DFNet on monitored-only data with stratified k-fold CV, then tests on
both monitored (test fold) and ALL unmonitored traces. Uses confidence-threshold
rejection to classify samples as monitored or unmonitored.

Computes: TPR, FPR, ROC-AUC, Precision-Recall AUC, EER, and confidence
distributions. Generates publication-quality figures.

Follows the open-world setup of Sirinam et al. (2018):
  - 100 monitored sites x 100 traces (k-fold CV)
  - Remaining verified sites x 1-2 traces (unmonitored background)

Usage:
    python evaluate_open_world.py [--traces-dir DIR] [--unmonitored-file FILE]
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
from scipy.interpolate import interp1d
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_curve, auc, precision_recall_curve,
                             average_precision_score)
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 10  # Lower threshold since we have more classes now

RESULTS_DIR = "results/open-world"
FIGURES_DIR = "results/open-world/figures"

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_traces(file_list, label):
    """Load traces from a list of HDF5 files."""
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
    """Remove small control packets; discard traces with no data packets."""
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


def discover_files(traces_dir, prefix_patterns):
    """Discover trace files matching given prefix patterns."""
    files = []
    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        for pattern in prefix_patterns:
            if pattern in f:
                files.append(os.path.join(traces_dir, f))
                break
    return files


def prepare_features(raw_traces, fixed_length=FIXED_LENGTH):
    """Convert variable-length traces to fixed-length feature vectors."""
    X = np.zeros((len(raw_traces), fixed_length), dtype=np.float32)
    for i, t in enumerate(raw_traces):
        ln = min(len(t), fixed_length)
        X[i, :ln] = t[:ln]
    return X.reshape((len(raw_traces), fixed_length, 1))


# ---------------------------------------------------------------------------
# DFNet
# ---------------------------------------------------------------------------

def build_dfnet(input_shape, n_classes):
    """Build the DFNet architecture (Sirinam et al., 2018)."""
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
# Open-world evaluation
# ---------------------------------------------------------------------------

def evaluate_open_world(mon_traces, unmon_traces, y_mon, n_classes, label=""):
    """Open-world evaluation with threshold-based rejection.

    Trains DFNet on monitored data (k-fold CV on monitored set), then
    tests on: monitored test fold + ALL unmonitored traces.

    For each test sample, extracts:
      - y_pred_class = argmax(softmax)
      - y_pred_confidence = max(softmax)

    Sweeps thresholds to compute TPR, FPR, and derives ROC-AUC and EER.

    Returns:
        dict with per-fold results, aggregated ROC data, and threshold metrics.
    """
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    X_mon = prepare_features(mon_traces)
    X_unmon = prepare_features(unmon_traces)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # Collect per-fold results
    fold_results = []
    all_mon_confidences = []
    all_unmon_confidences = []
    all_mon_correct = []  # Whether the monitored prediction was correct

    thresholds = np.linspace(0.0, 1.0, 201)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_mon, y_mon)):
        print(f"\n  [{label}] Fold {fold+1}/{N_SPLITS}", flush=True)

        X_train, X_test_mon = X_mon[train_idx], X_mon[test_idx]
        y_train, y_test_mon = y_mon[train_idx], y_mon[test_idx]
        y_train_cat = to_categorical(y_train, n_classes)

        tf.random.set_seed(SEED + fold)
        model = build_dfnet(X_train.shape[1:], n_classes)
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                  validation_split=0.2, callbacks=[es], verbose=0)

        # Predict on monitored test set
        mon_probs = model.predict(X_test_mon, verbose=0)
        mon_pred_classes = np.argmax(mon_probs, axis=1)
        mon_confidences = np.max(mon_probs, axis=1)
        mon_correct = (mon_pred_classes == y_test_mon)

        # Predict on unmonitored set
        unmon_probs = model.predict(X_unmon, verbose=0)
        unmon_confidences = np.max(unmon_probs, axis=1)

        # Closed-world accuracy on monitored test set
        cw_acc = accuracy_score(y_test_mon, mon_pred_classes)

        all_mon_confidences.append(mon_confidences)
        all_unmon_confidences.append(unmon_confidences)
        all_mon_correct.append(mon_correct)

        # Compute TPR/FPR at each threshold for this fold
        tprs, fprs = [], []
        for thr in thresholds:
            # TPR: fraction of monitored test samples classified as monitored
            # (confidence >= threshold)
            tp = np.sum(mon_confidences >= thr)
            tpr = tp / len(mon_confidences) if len(mon_confidences) > 0 else 0

            # FPR: fraction of unmonitored samples classified as monitored
            fp = np.sum(unmon_confidences >= thr)
            fpr = fp / len(unmon_confidences) if len(unmon_confidences) > 0 else 0

            tprs.append(tpr)
            fprs.append(fpr)

        fold_results.append({
            'fold': fold + 1,
            'cw_accuracy': float(cw_acc),
            'n_mon_test': len(y_test_mon),
            'n_unmon': len(unmon_confidences),
            'tprs': tprs,
            'fprs': fprs,
            'mon_conf_mean': float(np.mean(mon_confidences)),
            'unmon_conf_mean': float(np.mean(unmon_confidences)),
        })

        print(f"    CW Acc: {cw_acc:.4f} | "
              f"Mon conf: {np.mean(mon_confidences):.3f} +/- {np.std(mon_confidences):.3f} | "
              f"Unmon conf: {np.mean(unmon_confidences):.3f} +/- {np.std(unmon_confidences):.3f}",
              flush=True)

        del model
        tf.keras.backend.clear_session()

    # Aggregate across folds
    mean_tprs = np.mean([fr['tprs'] for fr in fold_results], axis=0)
    mean_fprs = np.mean([fr['fprs'] for fr in fold_results], axis=0)
    std_tprs = np.std([fr['tprs'] for fr in fold_results], axis=0)
    std_fprs = np.std([fr['fprs'] for fr in fold_results], axis=0)

    # Compute ROC-AUC from the mean TPR/FPR curve
    # Sort by FPR for proper AUC computation
    sorted_idx = np.argsort(mean_fprs)
    sorted_fpr = mean_fprs[sorted_idx]
    sorted_tpr = mean_tprs[sorted_idx]
    roc_auc = float(np.trapz(sorted_tpr, sorted_fpr))

    # Find EER (Equal Error Rate): where FNR = FPR, i.e., (1-TPR) = FPR
    fnr = 1 - mean_tprs
    eer_idx = np.argmin(np.abs(fnr - mean_fprs))
    eer = float((fnr[eer_idx] + mean_fprs[eer_idx]) / 2)
    eer_threshold = float(thresholds[eer_idx])

    # Metrics at standard thresholds
    threshold_metrics = {}
    for thr in [0.5, 0.7, 0.9]:
        idx = np.argmin(np.abs(thresholds - thr))
        threshold_metrics[f"thr_{thr}"] = {
            'threshold': float(thr),
            'tpr': float(mean_tprs[idx]),
            'fpr': float(mean_fprs[idx]),
            'tpr_std': float(std_tprs[idx]),
            'fpr_std': float(std_fprs[idx]),
        }

    # Confidence statistics
    all_mon_conf = np.concatenate(all_mon_confidences)
    all_unmon_conf = np.concatenate(all_unmon_confidences)
    all_correct = np.concatenate(all_mon_correct)

    return {
        'label': label,
        'n_classes': n_classes,
        'n_mon_traces': len(mon_traces),
        'n_unmon_traces': len(unmon_traces),
        'closed_world_accuracy': float(np.mean([fr['cw_accuracy'] for fr in fold_results])),
        'closed_world_accuracy_std': float(np.std([fr['cw_accuracy'] for fr in fold_results])),
        'roc_auc': roc_auc,
        'eer': eer,
        'eer_threshold': eer_threshold,
        'threshold_metrics': threshold_metrics,
        'fold_results': fold_results,
        'thresholds': thresholds.tolist(),
        'mean_tprs': mean_tprs.tolist(),
        'mean_fprs': mean_fprs.tolist(),
        'std_tprs': std_tprs.tolist(),
        'std_fprs': std_fprs.tolist(),
        'confidence_stats': {
            'monitored': {
                'mean': float(np.mean(all_mon_conf)),
                'std': float(np.std(all_mon_conf)),
                'median': float(np.median(all_mon_conf)),
                'correct_mean': float(np.mean(all_mon_conf[all_correct])) if np.any(all_correct) else 0,
                'incorrect_mean': float(np.mean(all_mon_conf[~all_correct])) if np.any(~all_correct) else 0,
            },
            'unmonitored': {
                'mean': float(np.mean(all_unmon_conf)),
                'std': float(np.std(all_unmon_conf)),
                'median': float(np.median(all_unmon_conf)),
            },
        },
        # Store raw confidences for figure generation
        '_mon_confidences': all_mon_conf,
        '_unmon_confidences': all_unmon_conf,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_figures(conditions, figures_dir):
    """Generate publication-quality open-world figures."""
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif',
                         'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 300})

    colors = {
        'Undefended': '#e74c3c',
        'WTF-PAD 10%': '#2ecc71',
        'WTF-PAD 75%+Burst': '#27ae60',
    }

    # --- Figure 1: ROC Curves (all conditions overlaid) ---
    fig, ax = plt.subplots(figsize=(8, 8))
    for name, result in conditions.items():
        color = colors.get(name, '#3498db')
        fprs = np.array(result['mean_fprs'])
        tprs = np.array(result['mean_tprs'])
        std_tprs_arr = np.array(result['std_tprs'])

        # Sort by FPR for clean plotting
        sorted_idx = np.argsort(fprs)
        fprs_s = fprs[sorted_idx]
        tprs_s = tprs[sorted_idx]
        std_s = std_tprs_arr[sorted_idx]

        ax.plot(fprs_s, tprs_s, color=color, linewidth=2,
                label=f"{name} (AUC={result['roc_auc']:.3f}, EER={result['eer']:.3f})")
        ax.fill_between(fprs_s, tprs_s - std_s, np.minimum(tprs_s + std_s, 1.0),
                        color=color, alpha=0.15)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=14)
    ax.set_ylabel('True Positive Rate (TPR)', fontsize=14)
    ax.set_title('Open-World ROC Curves\n(Monitored vs Unmonitored Traffic)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect('equal')
    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_open_world_roc.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 2: Confidence Score Distributions ---
    n_conditions = len(conditions)
    fig, axes = plt.subplots(1, n_conditions, figsize=(6 * n_conditions, 5), squeeze=False)

    for idx, (name, result) in enumerate(conditions.items()):
        ax = axes[0][idx]
        mon_conf = result['_mon_confidences']
        unmon_conf = result['_unmon_confidences']

        bins = np.linspace(0, 1, 51)
        ax.hist(mon_conf, bins=bins, alpha=0.6, color='#2196F3', label='Monitored',
                density=True, edgecolor='white', linewidth=0.5)
        ax.hist(unmon_conf, bins=bins, alpha=0.6, color='#FF5722', label='Unmonitored',
                density=True, edgecolor='white', linewidth=0.5)

        ax.axvline(x=result['eer_threshold'], color='black', linestyle='--',
                   alpha=0.7, label=f'EER threshold ({result["eer_threshold"]:.2f})')
        ax.set_xlabel('Max Softmax Confidence', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'{name}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)

    plt.suptitle('Confidence Score Distributions: Monitored vs Unmonitored',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_open_world_confidence_dist.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 3: TPR vs FPR at Standard Thresholds (grouped bar chart) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    threshold_labels = ['0.5', '0.7', '0.9']
    x = np.arange(len(threshold_labels))
    width = 0.8 / len(conditions)

    for i, (name, result) in enumerate(conditions.items()):
        color = colors.get(name, '#3498db')
        tprs_at_thr = [result['threshold_metrics'][f'thr_{t}']['tpr'] * 100
                       for t in [0.5, 0.7, 0.9]]
        fprs_at_thr = [result['threshold_metrics'][f'thr_{t}']['fpr'] * 100
                       for t in [0.5, 0.7, 0.9]]

        offset = (i - len(conditions)/2 + 0.5) * width
        ax1.bar(x + offset, tprs_at_thr, width, label=name, color=color, alpha=0.85)
        ax2.bar(x + offset, fprs_at_thr, width, label=name, color=color, alpha=0.85)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f'T={t}' for t in threshold_labels])
    ax1.set_ylabel('TPR (%)', fontsize=13)
    ax1.set_title('True Positive Rate at Thresholds', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.set_ylim(0, 105)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f'T={t}' for t in threshold_labels])
    ax2.set_ylabel('FPR (%)', fontsize=13)
    ax2.set_title('False Positive Rate at Thresholds', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)

    plt.suptitle('Open-World Detection Performance at Standard Thresholds',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_open_world_threshold_metrics.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 4: Defense effect on FPR at fixed TPR levels ---
    fig, ax = plt.subplots(figsize=(10, 6))
    tpr_targets = [0.5, 0.7, 0.8, 0.9, 0.95]

    for name, result in conditions.items():
        color = colors.get(name, '#3498db')
        tprs = np.array(result['mean_tprs'])
        fprs = np.array(result['mean_fprs'])

        # For each target TPR, find the FPR
        fprs_at_target = []
        for target_tpr in tpr_targets:
            # Find threshold where TPR is closest to target
            idx = np.argmin(np.abs(tprs - target_tpr))
            fprs_at_target.append(fprs[idx] * 100)

        ax.plot([t * 100 for t in tpr_targets], fprs_at_target, 'o-',
                color=color, linewidth=2, markersize=8, label=name)

    ax.set_xlabel('Target TPR (%)', fontsize=13)
    ax.set_ylabel('FPR (%)', fontsize=13)
    ax.set_title('FPR at Fixed TPR Levels\n(Lower FPR = harder for attacker)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_open_world_fpr_at_tpr.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open-world WF evaluation")
    parser.add_argument('--traces-dir', default=TRACES_DIR,
                        help='Directory containing trace HDF files')
    parser.add_argument('--unmonitored-file', default=None,
                        help='Explicit path to unmonitored traces HDF file')
    args = parser.parse_args()

    traces_dir = args.traces_dir

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("OPEN-WORLD EVALUATION: DFNet with Threshold-Based Rejection", flush=True)
    print("=" * 70, flush=True)
    print(f"Timestamp: {datetime.now().isoformat()}", flush=True)
    print(f"Traces dir: {traces_dir}\n", flush=True)

    # --- Discover files ---
    # Monitored trace files for each condition
    undef_files, def10_files, w75_files = [], [], []
    unmon_files = []

    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        path = os.path.join(traces_dir, f)
        if 'unmonitored' in f.lower():
            unmon_files.append(path)
        elif f.startswith('wtfpad75-run') or f.startswith('expanded-wtfpad75'):
            w75_files.append(path)
        elif f.startswith('expanded-wtfpad10'):
            def10_files.append(path)
        elif 'undefended' in f or f.startswith('expanded-undef'):
            undef_files.append(path)
        elif f == 'monitored-traces.hdf':
            undef_files.append(path)
        elif f.startswith('defended') and 'undefended' not in f:
            def10_files.append(path)

    # Allow explicit unmonitored file
    if args.unmonitored_file:
        unmon_files = [args.unmonitored_file]

    print(f"Found: {len(undef_files)} undefended, {len(def10_files)} WTF-PAD 10%, "
          f"{len(w75_files)} WTF-PAD 75%, {len(unmon_files)} unmonitored files\n", flush=True)

    if not unmon_files:
        print("ERROR: No unmonitored trace files found.", flush=True)
        print("  Expected files matching '*unmonitored*.hdf' in:", traces_dir, flush=True)
        print("  Or use --unmonitored-file to specify explicitly.", flush=True)
        sys.exit(1)

    # --- Load unmonitored traces (shared across all conditions) ---
    print("Loading unmonitored traces:", flush=True)
    unmon_sizes, unmon_urls = load_traces(unmon_files, "unmonitored")
    unmon_sizes, unmon_urls = remove_control_packets(unmon_sizes, unmon_urls, MIN_PACKET_SIZE)

    n_unmon_urls = len(set(unmon_urls))
    print(f"  Unmonitored: {len(unmon_sizes)} traces from {n_unmon_urls} unique URLs\n", flush=True)

    # --- Evaluate each condition ---
    conditions_to_eval = []
    if undef_files:
        conditions_to_eval.append(("Undefended", undef_files))
    if def10_files:
        conditions_to_eval.append(("WTF-PAD 10%", def10_files))
    if w75_files:
        conditions_to_eval.append(("WTF-PAD 75%+Burst", w75_files))

    all_results = {}

    for cond_name, cond_files in conditions_to_eval:
        print(f"\n{'='*70}", flush=True)
        print(f"Evaluating: {cond_name}", flush=True)
        print(f"{'='*70}", flush=True)

        # Load monitored traces
        print(f"Loading {cond_name} monitored traces:", flush=True)
        mon_sizes, mon_urls = load_traces(cond_files, cond_name)
        mon_sizes, mon_urls = remove_control_packets(mon_sizes, mon_urls, MIN_PACKET_SIZE)

        # Filter to URLs with enough traces
        url_counts = Counter(mon_urls)
        valid_urls = sorted([u for u, c in url_counts.items() if c >= MIN_TRACES_PER_URL])

        # Remove any overlap between monitored and unmonitored URLs
        unmon_url_set = set(unmon_urls)
        valid_urls = [u for u in valid_urls if u not in unmon_url_set]

        valid_set = set(valid_urls)
        mon_sizes_f = [s for s, u in zip(mon_sizes, mon_urls) if u in valid_set]
        mon_urls_f = [u for u in mon_urls if u in valid_set]

        # Encode labels
        le = LabelEncoder()
        le.fit(valid_urls)
        n_classes = len(le.classes_)
        y_mon = le.transform(mon_urls_f)

        mc = Counter(mon_urls_f)
        print(f"\n  Monitored: {len(mon_sizes_f)} traces, {n_classes} classes", flush=True)
        print(f"  Per-class: min={min(mc.values())}, max={max(mc.values())}, "
              f"mean={np.mean(list(mc.values())):.1f}", flush=True)
        print(f"  Unmonitored: {len(unmon_sizes)} traces, {n_unmon_urls} URLs", flush=True)

        # Run evaluation
        result = evaluate_open_world(mon_sizes_f, unmon_sizes, y_mon, n_classes, label=cond_name)
        all_results[cond_name] = result

        # Print summary
        print(f"\n  {'='*50}", flush=True)
        print(f"  {cond_name} Open-World Results:", flush=True)
        print(f"  {'='*50}", flush=True)
        print(f"  Closed-world accuracy: {result['closed_world_accuracy']:.4f} "
              f"+/- {result['closed_world_accuracy_std']:.4f}", flush=True)
        print(f"  ROC-AUC: {result['roc_auc']:.4f}", flush=True)
        print(f"  EER: {result['eer']:.4f} (threshold={result['eer_threshold']:.3f})", flush=True)
        print(f"  Confidence — Mon: {result['confidence_stats']['monitored']['mean']:.3f} "
              f"+/- {result['confidence_stats']['monitored']['std']:.3f}", flush=True)
        print(f"  Confidence — Unmon: {result['confidence_stats']['unmonitored']['mean']:.3f} "
              f"+/- {result['confidence_stats']['unmonitored']['std']:.3f}", flush=True)
        for thr_key in ['thr_0.5', 'thr_0.7', 'thr_0.9']:
            tm = result['threshold_metrics'][thr_key]
            print(f"  At T={tm['threshold']}: TPR={tm['tpr']:.3f}, FPR={tm['fpr']:.3f}", flush=True)

    # --- Summary Table ---
    print(f"\n\n{'='*70}", flush=True)
    print("OPEN-WORLD SUMMARY TABLE", flush=True)
    print(f"{'='*70}", flush=True)
    header = (f"{'Condition':<22} {'CW Acc':>10} {'ROC-AUC':>9} {'EER':>8} "
              f"{'TPR@0.9':>8} {'FPR@0.9':>8} {'Mon Conf':>10} {'Unm Conf':>10}")
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, r in all_results.items():
        thr09 = r['threshold_metrics']['thr_0.9']
        print(f"{name:<22} "
              f"{r['closed_world_accuracy']*100:>8.1f}% "
              f"{r['roc_auc']:>9.4f} "
              f"{r['eer']:>8.4f} "
              f"{thr09['tpr']*100:>7.1f}% "
              f"{thr09['fpr']*100:>7.1f}% "
              f"{r['confidence_stats']['monitored']['mean']:>10.3f} "
              f"{r['confidence_stats']['unmonitored']['mean']:>10.3f}",
              flush=True)

    # --- Statistical comparison ---
    if len(all_results) >= 2:
        names = list(all_results.keys())
        baseline = all_results[names[0]]
        print(f"\nStatistical comparison vs {names[0]}:", flush=True)
        for name in names[1:]:
            r = all_results[name]
            # Compare ROC-AUCs
            auc_diff = r['roc_auc'] - baseline['roc_auc']
            eer_diff = r['eer'] - baseline['eer']
            # Compare fold accuracies
            base_accs = [fr['cw_accuracy'] for fr in baseline['fold_results']]
            def_accs = [fr['cw_accuracy'] for fr in r['fold_results']]
            _, p_val = stats.ttest_ind(base_accs, def_accs)
            sig = " ***" if p_val < 0.001 else " **" if p_val < 0.01 else " *" if p_val < 0.05 else ""
            print(f"  {name}: AUC diff={auc_diff:+.4f}, EER diff={eer_diff:+.4f}, "
                  f"CW acc p={p_val:.4f}{sig}", flush=True)

    # --- Save JSON ---
    # Remove numpy arrays before JSON serialization
    json_results = {}
    for name, r in all_results.items():
        jr = {k: v for k, v in r.items() if not k.startswith('_')}
        json_results[name] = jr

    json_out = {
        "timestamp": datetime.now().isoformat(),
        "description": "Open-world DFNet evaluation with threshold-based rejection",
        "methodology": {
            "model": "DFNet (Sirinam et al., 2018)",
            "input": f"{FIXED_LENGTH}-length packet size sequences",
            "evaluation": f"{N_SPLITS}-fold stratified CV on monitored, all unmonitored in test",
            "preprocessing": f"Control packet removal (|size| >= {MIN_PACKET_SIZE} bytes)",
            "open_world": "Confidence threshold sweep (0.0 to 1.0, 201 steps)",
        },
        "datasets": {
            "unmonitored": {
                "n_traces": len(unmon_sizes),
                "n_urls": n_unmon_urls,
            },
        },
        "results": json_results,
    }

    json_path = os.path.join(RESULTS_DIR, "open-world-results.json")
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {json_path}", flush=True)

    # --- Generate figures ---
    if all_results:
        print("\nGenerating figures...", flush=True)
        generate_figures(all_results, FIGURES_DIR)

    print("\nDone.", flush=True)
