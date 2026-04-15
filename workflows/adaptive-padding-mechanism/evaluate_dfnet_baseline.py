"""Evaluate DFNet (Deep Fingerprinting) on undefended traces only.

Establishes the DFNet baseline accuracy with the full undefended dataset
(~88 traces/URL from 9 collection runs) while defended traces are still
being collected on the server.
"""

import os
import sys
import json
import numpy as np
from collections import Counter
from datetime import datetime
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
MIN_TRACES_PER_URL = 20  # Minimum traces to include a URL

np.random.seed(SEED)

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Auto-detect all undefended run files
UNDEFENDED_FILES = [os.path.join(TRACES_DIR, "undefended-traces.hdf")]
for run_num in range(2, 20):
    for pattern in [f"undefended-traces-run{run_num}.hdf",
                    f"undefended-run{run_num}.hdf"]:
        fpath = os.path.join(TRACES_DIR, pattern)
        if os.path.exists(fpath):
            UNDEFENDED_FILES.append(fpath)


def load_and_merge_traces(file_list, label):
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

    print(f"  Total {label}: {len(all_traces)} traces, {len(set(all_urls))} unique URLs")
    url_counts = Counter(all_urls)
    print(f"  Traces per URL: min={min(url_counts.values())}, "
          f"max={max(url_counts.values())}, "
          f"mean={np.mean(list(url_counts.values())):.1f}")
    return all_traces, all_urls


def remove_control_packets(traces, urls, min_packet_size=175, label=""):
    """Remove QUIC control packets (|size| < threshold) from traces."""
    n_original = len(traces)
    total_packets_before = sum(len(t) for t in traces)

    filtered_traces = []
    filtered_urls = []
    n_empty = 0
    n_missing_dir = 0

    for trace, url in zip(traces, urls):
        mask = np.abs(trace) >= min_packet_size
        filtered = trace[mask]

        if len(filtered) == 0:
            n_empty += 1
            continue
        if not (np.any(filtered > 0) and np.any(filtered < 0)):
            n_missing_dir += 1
            continue

        filtered_traces.append(filtered)
        filtered_urls.append(url)

    total_packets_after = sum(len(t) for t in filtered_traces)
    n_removed = n_original - len(filtered_traces)

    print(f"  Control packet removal ({label}, threshold={min_packet_size} bytes):")
    print(f"    Traces: {n_original} -> {len(filtered_traces)} "
          f"(removed {n_removed}: {n_empty} empty, {n_missing_dir} missing direction)")
    print(f"    Packets: {total_packets_before} -> {total_packets_after} "
          f"(removed {total_packets_before - total_packets_after}, "
          f"{(total_packets_before - total_packets_after) / max(total_packets_before, 1) * 100:.1f}%)")
    return filtered_traces, filtered_urls


def filter_urls_by_count(traces, urls, min_count):
    """Keep only URLs with at least min_count traces."""
    url_counts = Counter(urls)
    valid_urls = {u for u, c in url_counts.items() if c >= min_count}
    removed_urls = {u for u, c in url_counts.items() if c < min_count}

    filtered_traces = []
    filtered_urls = []
    for t, u in zip(traces, urls):
        if u in valid_urls:
            filtered_traces.append(t)
            filtered_urls.append(u)

    if removed_urls:
        print(f"  Removed {len(removed_urls)} URLs with < {min_count} traces: "
              f"{sorted(removed_urls)[:5]}{'...' if len(removed_urls) > 5 else ''}")
    print(f"  Kept {len(valid_urls)} URLs, {len(filtered_traces)} traces")
    return filtered_traces, filtered_urls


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


def evaluate_dfnet(raw_traces, y, n_classes):
    """Run 5-fold CV with DFNet."""
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    # Prepare fixed-length input
    X = np.zeros((len(raw_traces), FIXED_LENGTH), dtype=np.float32)
    for i, t in enumerate(raw_traces):
        ln = min(len(t), FIXED_LENGTH)
        X[i, :ln] = t[:ln]
    X = X.reshape((len(raw_traces), FIXED_LENGTH, 1))

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    all_y_true, all_y_pred = [], []
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"\n  Fold {fold+1}/{N_SPLITS}:")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        y_train_cat = to_categorical(y_train, n_classes)

        tf.random.set_seed(SEED + fold)
        model = build_dfnet(X_train.shape[1:], n_classes)

        es = EarlyStopping(monitor='val_loss', patience=5,
                           restore_best_weights=True)
        history = model.fit(X_train, y_train_cat, epochs=30, batch_size=32,
                            validation_split=0.2, callbacks=[es], verbose=1)

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0)

        fold_metrics['accuracy'].append(acc)
        fold_metrics['precision'].append(prec)
        fold_metrics['recall'].append(rec)
        fold_metrics['f1'].append(f1)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        best_epoch = len(history.history['loss']) - es.patience if es.stopped_epoch > 0 else len(history.history['loss'])
        print(f"    Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  "
              f"(stopped at epoch {len(history.history['loss'])})")

        del model
        tf.keras.backend.clear_session()

    return fold_metrics, all_y_true, all_y_pred


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("DFNet BASELINE EVALUATION — Undefended Traces")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Files: {len(UNDEFENDED_FILES)} run files detected\n")

    # Load traces
    print("Loading undefended traces:")
    traces, urls = load_and_merge_traces(UNDEFENDED_FILES, "undefended")

    # Remove control packets
    print("\nRemoving control packets (|size| < 175 bytes)...")
    traces, urls = remove_control_packets(traces, urls, min_packet_size=MIN_PACKET_SIZE, label="undefended")

    # Filter URLs with too few traces
    print(f"\nFiltering URLs with < {MIN_TRACES_PER_URL} traces...")
    traces, urls = filter_urls_by_count(traces, urls, MIN_TRACES_PER_URL)

    # Encode labels
    le = LabelEncoder()
    le.fit(sorted(set(urls)))
    n_classes = len(le.classes_)
    y = le.transform(urls)

    url_counts = Counter(urls)
    traces_per_class = len(urls) // n_classes
    print(f"\nDataset: {len(urls)} traces, {n_classes} classes, "
          f"~{traces_per_class} traces/class")
    print(f"Per-URL counts: min={min(url_counts.values())}, "
          f"max={max(url_counts.values())}, "
          f"mean={np.mean(list(url_counts.values())):.1f}")
    print(f"Random chance: {1/n_classes*100:.1f}%\n")

    # Run DFNet evaluation
    print("=" * 70)
    print("Running DFNet 5-fold cross-validation...")
    print("=" * 70)
    metrics, y_true, y_pred = evaluate_dfnet(traces, y, n_classes)

    # Summary
    acc_mean = np.mean(metrics['accuracy'])
    acc_std = np.std(metrics['accuracy'])
    f1_mean = np.mean(metrics['f1'])
    prec_mean = np.mean(metrics['precision'])
    rec_mean = np.mean(metrics['recall'])

    print(f"\n{'='*70}")
    print("DFNet BASELINE RESULTS")
    print(f"{'='*70}")
    print(f"Dataset: {n_classes} websites, ~{traces_per_class} traces/site")
    print(f"Preprocessing: Control packet removal (|size| >= {MIN_PACKET_SIZE})")
    print(f"Input: {FIXED_LENGTH}-length packet size sequences")
    print(f"Evaluation: {N_SPLITS}-fold stratified cross-validation\n")
    print(f"  Accuracy:  {acc_mean:.4f} +/- {acc_std:.4f}")
    print(f"  Precision: {prec_mean:.4f}")
    print(f"  Recall:    {rec_mean:.4f}")
    print(f"  F1-Score:  {f1_mean:.4f}")
    print(f"\n  Fold accuracies: {[f'{a:.4f}' for a in metrics['accuracy']]}")

    # Per-class report
    target_names = [le.inverse_transform([i])[0].replace("https://", "")
                    for i in range(n_classes)]
    print(f"\n{'='*70}")
    print("PER-CLASS REPORT")
    print(f"{'='*70}")
    print(classification_report(y_true, y_pred, target_names=target_names,
                                zero_division=0))

    # Compare with previous result
    print(f"\n{'='*70}")
    print("COMPARISON WITH PREVIOUS EVALUATION")
    print(f"{'='*70}")
    prev_acc = 0.6379  # DFNet with ~20 traces/URL
    print(f"  Previous (20 traces/URL):   {prev_acc:.4f}")
    print(f"  Current  (~{traces_per_class} traces/URL): {acc_mean:.4f}")
    print(f"  Improvement:                {(acc_mean - prev_acc)*100:+.1f} percentage points")

    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "type": "dfnet_baseline_undefended",
        "config": {
            "n_classes": n_classes,
            "traces_per_class": traces_per_class,
            "total_traces": len(urls),
            "n_splits": N_SPLITS,
            "seed": SEED,
            "fixed_length": FIXED_LENGTH,
            "files": [os.path.basename(f) for f in UNDEFENDED_FILES
                      if os.path.exists(f)],
        },
        "preprocessing": {
            "control_packet_removal": True,
            "min_packet_size": MIN_PACKET_SIZE,
        },
        "results": {
            "accuracy": float(acc_mean),
            "accuracy_std": float(acc_std),
            "precision": float(prec_mean),
            "recall": float(rec_mean),
            "f1": float(f1_mean),
            "fold_accuracies": [float(a) for a in metrics['accuracy']],
            "fold_f1s": [float(f) for f in metrics['f1']],
        },
        "per_url_counts": {u: c for u, c in sorted(url_counts.items())},
    }

    out_path = os.path.join(RESULTS_DIR, "dfnet-baseline-results.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_path}")
