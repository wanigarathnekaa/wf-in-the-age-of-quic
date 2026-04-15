"""Evaluate DFNet at multiple traces-per-URL thresholds.

Runs DFNet 5-fold CV at different dataset sizes (e.g. 20, 30, 40, 50, 60,
70, 80, 90 traces/URL) to show how accuracy scales with data volume.
Supports both undefended and defended datasets.

Usage:
    python evaluate_dfnet_multi_threshold.py --mode undefended
    python evaluate_dfnet_multi_threshold.py --mode defended
    python evaluate_dfnet_multi_threshold.py --mode both
"""

import os
import sys
import json
import argparse
import numpy as np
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

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)


def discover_files(traces_dir):
    """Auto-detect undefended and defended HDF5 files."""
    undefended = []
    defended = []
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
    """Load and merge traces from multiple HDF5 files."""
    all_traces = []
    all_urls = []
    for fpath in file_list:
        if not os.path.exists(fpath):
            print(f"  WARNING: {fpath} not found, skipping")
            continue
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            sizes = f['sizes']
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                trace = np.array(sizes[i], dtype=np.float32)
                all_traces.append(trace)
                all_urls.append(url)
        print(f"  Loaded {len(labels_raw)} traces from {os.path.basename(fpath)}")
    print(f"  Total {label}: {len(all_traces)} traces, {len(set(all_urls))} URLs")
    return all_traces, all_urls


def remove_control_packets(traces, urls, min_packet_size=175):
    """Remove QUIC control packets (|size| < threshold)."""
    filtered_traces = []
    filtered_urls = []
    for trace, url in zip(traces, urls):
        mask = np.abs(trace) >= min_packet_size
        filtered = trace[mask]
        if len(filtered) == 0:
            continue
        if not (np.any(filtered > 0) and np.any(filtered < 0)):
            continue
        filtered_traces.append(filtered)
        filtered_urls.append(url)
    removed = len(traces) - len(filtered_traces)
    print(f"  Control packets removed: {len(traces)} -> {len(filtered_traces)} traces ({removed} dropped)")
    return filtered_traces, filtered_urls


def subsample_traces(traces, urls, max_per_url, min_per_url, seed=SEED):
    """Subsample to exactly max_per_url traces per URL.
    Only keep URLs with at least min_per_url traces."""
    rng = np.random.RandomState(seed)
    url_indices = {}
    for i, url in enumerate(urls):
        url_indices.setdefault(url, []).append(i)

    sampled_traces = []
    sampled_urls = []
    kept_urls = 0

    for url in sorted(url_indices.keys()):
        indices = url_indices[url]
        if len(indices) < min_per_url:
            continue
        kept_urls += 1
        rng.shuffle(indices)
        selected = indices[:max_per_url]
        for idx in sorted(selected):
            sampled_traces.append(traces[idx])
            sampled_urls.append(urls[idx])

    return sampled_traces, sampled_urls, kept_urls


def build_dfnet(input_shape, n_classes):
    """Build DFNet model (Sirinam et al., 2018)."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Conv1D, MaxPooling1D, BatchNormalization,
                                          Activation, Flatten, Dense, Dropout, ELU)
    from tensorflow.keras.initializers import GlorotUniform

    model = Sequential([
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
    model.compile(optimizer='adam', loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def evaluate_dfnet_cv(raw_traces, y, n_classes, label=""):
    """Run 5-fold CV with DFNet. Returns metrics dict."""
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

        es = EarlyStopping(monitor='val_loss', patience=5,
                           restore_best_weights=True)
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

        print(f"    [{label}] Fold {fold+1}: Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

        del model
        tf.keras.backend.clear_session()

    return fold_metrics


def run_threshold_evaluation(traces, urls, thresholds, dataset_label):
    """Evaluate DFNet at multiple traces-per-URL thresholds."""
    results = {}

    for threshold in thresholds:
        print(f"\n{'='*70}")
        print(f"THRESHOLD: {threshold} traces/URL — {dataset_label}")
        print(f"{'='*70}")

        # Subsample
        sub_traces, sub_urls, n_urls = subsample_traces(
            traces, urls, max_per_url=threshold, min_per_url=threshold)

        if n_urls < 10:
            print(f"  SKIPPING: Only {n_urls} URLs have >= {threshold} traces (need >= 10)")
            continue

        le = LabelEncoder()
        le.fit(sorted(set(sub_urls)))
        n_classes = len(le.classes_)
        y = le.transform(sub_urls)
        traces_per_class = len(sub_urls) // n_classes

        print(f"  Dataset: {len(sub_urls)} traces, {n_classes} classes, "
              f"~{traces_per_class} traces/class")

        # Evaluate
        metrics = evaluate_dfnet_cv(sub_traces, y, n_classes,
                                     label=f"{dataset_label}-{threshold}")

        acc_mean = np.mean(metrics['accuracy'])
        acc_std = np.std(metrics['accuracy'])
        f1_mean = np.mean(metrics['f1'])

        print(f"\n  RESULT: Accuracy={acc_mean:.4f} +/- {acc_std:.4f}, F1={f1_mean:.4f}")
        print(f"  Folds: {[f'{a:.4f}' for a in metrics['accuracy']]}")

        results[threshold] = {
            "threshold": threshold,
            "n_classes": n_classes,
            "traces_per_class": traces_per_class,
            "total_traces": len(sub_urls),
            "accuracy": float(acc_mean),
            "accuracy_std": float(acc_std),
            "precision": float(np.mean(metrics['precision'])),
            "recall": float(np.mean(metrics['recall'])),
            "f1": float(f1_mean),
            "fold_accuracies": [float(a) for a in metrics['accuracy']],
            "fold_f1s": [float(f) for f in metrics['f1']],
        }

    return results


def print_summary_table(results, label):
    """Print a summary table of all threshold results."""
    print(f"\n\n{'='*70}")
    print(f"SUMMARY: {label} — DFNet Accuracy vs Dataset Size")
    print(f"{'='*70}")
    header = f"{'Traces/URL':>12} {'Classes':>8} {'Total':>8} {'Accuracy':>14} {'F1':>10}"
    print(header)
    print("-" * len(header))
    for t in sorted(results.keys()):
        r = results[t]
        print(f"{t:>12} {r['n_classes']:>8} {r['total_traces']:>8} "
              f"{r['accuracy']:.4f}+/-{r['accuracy_std']:.4f} {r['f1']:.4f}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["undefended", "defended", "both"],
                        default="both", help="Which dataset(s) to evaluate")
    parser.add_argument("--thresholds", type=str, default="20,30,40,50,60,70,80,90",
                        help="Comma-separated list of traces/URL thresholds")
    args = parser.parse_args()

    thresholds = [int(t) for t in args.thresholds.split(",")]
    np.random.seed(SEED)

    print("=" * 70)
    print("DFNet MULTI-THRESHOLD EVALUATION")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Thresholds: {thresholds}")
    print(f"Mode: {args.mode}\n")

    undef_files, def_files = discover_files(TRACES_DIR)
    print(f"Discovered: {len(undef_files)} undefended, {len(def_files)} defended files\n")

    all_results = {}

    # --- Undefended ---
    if args.mode in ("undefended", "both"):
        print("Loading undefended traces:")
        undef_traces, undef_urls = load_traces(undef_files, "undefended")
        print("Removing control packets...")
        undef_traces, undef_urls = remove_control_packets(undef_traces, undef_urls, MIN_PACKET_SIZE)

        undef_results = run_threshold_evaluation(undef_traces, undef_urls, thresholds, "Undefended")
        print_summary_table(undef_results, "Undefended")
        all_results["undefended"] = undef_results

    # --- Defended ---
    if args.mode in ("defended", "both"):
        print("\n\nLoading defended (WTF-PAD) traces:")
        def_traces, def_urls = load_traces(def_files, "defended")
        print("Removing control packets...")
        def_traces, def_urls = remove_control_packets(def_traces, def_urls, MIN_PACKET_SIZE)

        def_results = run_threshold_evaluation(def_traces, def_urls, thresholds, "Defended")
        print_summary_table(def_results, "Defended (WTF-PAD)")
        all_results["defended"] = def_results

    # --- Comparison ---
    if args.mode == "both" and "undefended" in all_results and "defended" in all_results:
        print(f"\n\n{'='*70}")
        print("COMPARISON: Undefended vs WTF-PAD Defended")
        print(f"{'='*70}")
        header = f"{'Traces/URL':>12} {'Undef Acc':>12} {'Def Acc':>12} {'Reduction':>12}"
        print(header)
        print("-" * len(header))
        common_thresholds = sorted(set(all_results["undefended"].keys()) &
                                    set(all_results["defended"].keys()))
        for t in common_thresholds:
            u = all_results["undefended"][t]["accuracy"]
            d = all_results["defended"][t]["accuracy"]
            red = (u - d) / u * 100 if u > 0 else 0
            print(f"{t:>12} {u:>11.4f} {d:>11.4f} {red:>+10.1f}%")

    # --- Save ---
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "thresholds": thresholds,
            "n_splits": N_SPLITS,
            "seed": SEED,
            "fixed_length": FIXED_LENGTH,
            "min_packet_size": MIN_PACKET_SIZE,
        },
        "results": {},
    }
    for dataset_name, dataset_results in all_results.items():
        json_out["results"][dataset_name] = {}
        for t, r in dataset_results.items():
            json_out["results"][dataset_name][str(t)] = r

    out_path = os.path.join(RESULTS_DIR, "dfnet-multi-threshold-results.json")
    with open(out_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {out_path}")
