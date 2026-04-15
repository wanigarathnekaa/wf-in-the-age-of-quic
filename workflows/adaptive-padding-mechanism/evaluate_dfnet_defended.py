"""Evaluate DFNet on WTF-PAD defended traces.

Runs DFNet 5-fold CV on traces collected through the WTF-PAD enabled proxy
to measure the live defense's effectiveness against Deep Fingerprinting.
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

TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 20

np.random.seed(SEED)

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Auto-detect defended files
DEFENDED_FILES = [os.path.join(TRACES_DIR, "monitored-traces.hdf")]
for run_num in range(2, 20):
    for pattern in [f"defended-traces-run{run_num}.hdf",
                    f"defended-run{run_num}.hdf"]:
        fpath = os.path.join(TRACES_DIR, pattern)
        if os.path.exists(fpath):
            DEFENDED_FILES.append(fpath)


def load_and_merge_traces(file_list, label):
    all_traces, all_urls = [], []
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
    print(f"  Per-URL: min={min(url_counts.values())}, max={max(url_counts.values())}, "
          f"mean={np.mean(list(url_counts.values())):.1f}")
    return all_traces, all_urls


def remove_control_packets(traces, urls, min_packet_size=175, label=""):
    n_original = len(traces)
    filtered_traces, filtered_urls = [], []
    for trace, url in zip(traces, urls):
        mask = np.abs(trace) >= min_packet_size
        filtered = trace[mask]
        if len(filtered) == 0:
            continue
        if not (np.any(filtered > 0) and np.any(filtered < 0)):
            continue
        filtered_traces.append(filtered)
        filtered_urls.append(url)
    print(f"  Control packet removal ({label}): {n_original} -> {len(filtered_traces)} traces")
    return filtered_traces, filtered_urls


def filter_urls_by_count(traces, urls, min_count):
    url_counts = Counter(urls)
    valid = {u for u, c in url_counts.items() if c >= min_count}
    ft, fu = [], []
    for t, u in zip(traces, urls):
        if u in valid:
            ft.append(t)
            fu.append(u)
    removed = len(url_counts) - len(valid)
    if removed:
        print(f"  Removed {removed} URLs with < {min_count} traces")
    print(f"  Kept {len(valid)} URLs, {len(ft)} traces")
    return ft, fu


def build_dfnet(input_shape, n_classes):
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
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def evaluate_dfnet(raw_traces, y, n_classes):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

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
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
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

        print(f"    Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")
        del model
        tf.keras.backend.clear_session()

    return fold_metrics, all_y_true, all_y_pred


if __name__ == "__main__":
    print("=" * 70)
    print("DFNet EVALUATION — WTF-PAD DEFENDED TRACES")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Files: {len(DEFENDED_FILES)} defended run files detected\n")

    # Load
    print("Loading defended (WTF-PAD) traces:")
    traces, urls = load_and_merge_traces(DEFENDED_FILES, "defended")

    # Remove control packets
    print("\nRemoving control packets (|size| < 175 bytes)...")
    traces, urls = remove_control_packets(traces, urls, MIN_PACKET_SIZE, "defended")

    # Filter
    print(f"\nFiltering URLs with < {MIN_TRACES_PER_URL} traces...")
    traces, urls = filter_urls_by_count(traces, urls, MIN_TRACES_PER_URL)

    # Encode
    le = LabelEncoder()
    le.fit(sorted(set(urls)))
    n_classes = len(le.classes_)
    y = le.transform(urls)
    url_counts = Counter(urls)
    tpc = len(urls) // n_classes

    print(f"\nDataset: {len(urls)} traces, {n_classes} classes, ~{tpc} traces/class")
    print(f"Per-URL: min={min(url_counts.values())}, max={max(url_counts.values())}, "
          f"mean={np.mean(list(url_counts.values())):.1f}")
    print(f"Random chance: {1/n_classes*100:.1f}%\n")

    # Evaluate
    print("=" * 70)
    print("Running DFNet 5-fold cross-validation on DEFENDED traces...")
    print("=" * 70)
    metrics, y_true, y_pred = evaluate_dfnet(traces, y, n_classes)

    acc_mean = np.mean(metrics['accuracy'])
    acc_std = np.std(metrics['accuracy'])

    # Summary
    print(f"\n{'='*70}")
    print("DFNet DEFENDED RESULTS")
    print(f"{'='*70}")
    print(f"Dataset: {n_classes} websites, ~{tpc} traces/site")
    print(f"Defense: WTF-PAD (10% max overhead, histogram=[10,25,50,100]ms)")
    print(f"Preprocessing: Control packet removal (|size| >= {MIN_PACKET_SIZE})")
    print(f"Evaluation: {N_SPLITS}-fold stratified CV\n")
    print(f"  Accuracy:  {acc_mean:.4f} +/- {acc_std:.4f}")
    print(f"  Precision: {np.mean(metrics['precision']):.4f}")
    print(f"  Recall:    {np.mean(metrics['recall']):.4f}")
    print(f"  F1-Score:  {np.mean(metrics['f1']):.4f}")
    print(f"\n  Fold accuracies: {[f'{a:.4f}' for a in metrics['accuracy']]}")

    # Comparison with undefended baseline
    undef_acc = 0.9792  # From 10-run baseline evaluation
    print(f"\n{'='*70}")
    print("COMPARISON WITH UNDEFENDED BASELINE")
    print(f"{'='*70}")
    print(f"  Undefended (10 runs, ~99/URL): {undef_acc:.4f}")
    print(f"  WTF-PAD Defended (5 runs, ~{tpc}/URL): {acc_mean:.4f}")
    print(f"  Accuracy reduction: {(undef_acc - acc_mean)/undef_acc*100:.1f}%")
    print(f"  Absolute drop: {(undef_acc - acc_mean)*100:.1f} percentage points")

    # Comparison with padding strategies
    print(f"\n{'='*70}")
    print("COMPARISON WITH POST-PROCESSING DEFENSES (10% overhead)")
    print(f"{'='*70}")
    strategies = {
        "No Defense": 0.9855,
        "Constant Padding": 0.9860,
        "Adaptive Padding": 0.9847,
        "Burst Padding": 0.9828,
        "WTF-PAD (live)": acc_mean,
    }
    header = f"{'Defense':<25} {'Accuracy':>10} {'Reduction':>12}"
    print(header)
    print("-" * len(header))
    baseline = strategies["No Defense"]
    for name, acc in strategies.items():
        red = (baseline - acc) / baseline * 100 if name != "No Defense" else 0
        red_str = f"{red:.1f}%" if red != 0 else "-"
        print(f"{name:<25} {acc:>9.4f} {red_str:>12}")

    # Per-class report
    target_names = [le.inverse_transform([i])[0].replace("https://", "")
                    for i in range(n_classes)]
    print(f"\n{'='*70}")
    print("PER-CLASS REPORT (WTF-PAD Defended)")
    print(f"{'='*70}")
    print(classification_report(y_true, y_pred, target_names=target_names,
                                zero_division=0))

    # Save
    results = {
        "timestamp": datetime.now().isoformat(),
        "type": "dfnet_defended_wtfpad",
        "config": {
            "n_classes": n_classes,
            "traces_per_class": tpc,
            "total_traces": len(urls),
            "n_splits": N_SPLITS,
            "seed": SEED,
            "files": [os.path.basename(f) for f in DEFENDED_FILES if os.path.exists(f)],
        },
        "defense": {
            "name": "WTF-PAD",
            "type": "live_transport_layer",
            "max_overhead_pct": 10,
            "histogram_ms": [10, 25, 50, 100],
        },
        "results": {
            "accuracy": float(acc_mean),
            "accuracy_std": float(acc_std),
            "precision": float(np.mean(metrics['precision'])),
            "recall": float(np.mean(metrics['recall'])),
            "f1": float(np.mean(metrics['f1'])),
            "fold_accuracies": [float(a) for a in metrics['accuracy']],
        },
        "comparison": {
            "undefended_accuracy": undef_acc,
            "reduction_pct": float((undef_acc - acc_mean) / undef_acc * 100),
        },
    }

    out_path = os.path.join(RESULTS_DIR, "dfnet-defended-results.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_path}")
