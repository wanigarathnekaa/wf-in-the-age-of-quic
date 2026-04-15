"""Merge multiple trace collection runs and run comprehensive WF evaluation.

Merges HDF5 trace files from multiple collection runs, then evaluates
multiple classifiers on the combined datasets.
"""

import os
import sys
import json
import numpy as np
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"

# Undefended traces (no WTF-PAD) — auto-detect all runs
UNDEFENDED_FILES = [os.path.join(TRACES_DIR, "undefended-traces.hdf")]  # Run 1
for run_num in range(2, 20):
    for pattern in [f"undefended-traces-run{run_num}.hdf",
                    f"undefended-run{run_num}.hdf"]:
        fpath = os.path.join(TRACES_DIR, pattern)
        if os.path.exists(fpath):
            UNDEFENDED_FILES.append(fpath)

# Defended traces (WTF-PAD on) — auto-detect all runs
DEFENDED_FILES = [os.path.join(TRACES_DIR, "monitored-traces.hdf")]  # Run 1
for run_num in range(2, 20):
    for pattern in [f"defended-traces-run{run_num}.hdf",
                    f"defended-run{run_num}.hdf"]:
        fpath = os.path.join(TRACES_DIR, pattern)
        if os.path.exists(fpath):
            DEFENDED_FILES.append(fpath)

FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
np.random.seed(SEED)

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)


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
    """Remove QUIC control packets (|size| < threshold) from traces.

    Mirrors the logic in removing-control-packets/scripts/remove-small-packets.
    After filtering, removes invalid traces (0 packets or missing a direction).
    """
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
    print(f"    Traces: {n_original} → {len(filtered_traces)} "
          f"(removed {n_removed}: {n_empty} empty, {n_missing_dir} missing direction)")
    print(f"    Packets: {total_packets_before} → {total_packets_after} "
          f"(removed {total_packets_before - total_packets_after}, "
          f"{(total_packets_before - total_packets_after) / max(total_packets_before, 1) * 100:.1f}%)")
    if total_packets_after > 0 and len(filtered_traces) > 0:
        avg_removed = (total_packets_before - total_packets_after) / n_original
        print(f"    Avg packets removed per trace: {avg_removed:.1f}")

    # Check if any URLs were lost entirely
    lost_urls = set(urls) - set(filtered_urls)
    if lost_urls:
        print(f"    WARNING: {len(lost_urls)} URLs lost entirely: {lost_urls}")

    return filtered_traces, filtered_urls


def extract_features(raw_traces):
    """Extract 141-dim hand-crafted WF features."""
    features = []
    for trace in raw_traces:
        if len(trace) == 0:
            trace = np.array([0.0])
        f = []
        outgoing = trace[trace > 0]
        incoming = trace[trace < 0]

        # Packet counts (4)
        f.append(len(trace))
        f.append(len(outgoing))
        f.append(len(incoming))
        f.append(len(outgoing) / max(len(trace), 1))

        # Byte totals (4)
        f.append(np.sum(np.abs(trace)))
        out_bytes = np.sum(outgoing) if len(outgoing) > 0 else 0
        in_bytes = np.sum(np.abs(incoming)) if len(incoming) > 0 else 0
        f.append(out_bytes)
        f.append(in_bytes)
        f.append(out_bytes / max(in_bytes, 1))

        # Statistical features (9)
        f.append(np.mean(np.abs(trace)))
        f.append(np.std(np.abs(trace)))
        f.append(np.median(np.abs(trace)))
        f.append(np.max(np.abs(trace)))
        f.append(np.min(np.abs(trace)))
        f.extend([np.mean(outgoing), np.std(outgoing)] if len(outgoing) > 0 else [0, 0])
        f.extend([np.mean(np.abs(incoming)), np.std(np.abs(incoming))] if len(incoming) > 0 else [0, 0])

        # Cumulative features (60)
        n_cumul = 20
        for arr in [trace, outgoing, np.abs(incoming) if len(incoming) > 0 else np.array([0])]:
            cumsum = np.cumsum(arr)
            if len(cumsum) > 1:
                indices = np.linspace(0, len(cumsum) - 1, n_cumul, dtype=int)
                f.extend(cumsum[indices].tolist())
            else:
                f.extend([cumsum[0]] * n_cumul)

        # Burst features (14)
        if len(trace) > 1:
            directions = np.sign(trace)
            changes = np.where(np.diff(directions) != 0)[0]
            burst_lengths = np.diff(np.concatenate([[0], changes + 1, [len(trace)]]))
            f.append(len(burst_lengths))
            f.append(np.mean(burst_lengths))
            f.append(np.max(burst_lengths))
            f.append(np.std(burst_lengths))
            bl = list(burst_lengths[:10])
            bl.extend([0] * (10 - len(bl)))
            f.extend(bl)
        else:
            f.extend([1, 1, 1, 0] + [1] + [0] * 9)

        # Histogram (20)
        hist, _ = np.histogram(np.abs(trace), bins=20, range=(0, 1500))
        f.extend(hist.tolist())

        # First N packets (30)
        first_n = 30
        padded = np.zeros(first_n, dtype=np.float32)
        length = min(len(trace), first_n)
        padded[:length] = trace[:length]
        f.extend(padded.tolist())

        features.append(f)
    return np.array(features, dtype=np.float32)


def balance_datasets(traces_a, urls_a, traces_b, urls_b):
    """Balance to same URLs and same count per URL."""
    common_urls = set(urls_a) & set(urls_b)
    rng = np.random.RandomState(SEED)

    bal_a_idx, bal_b_idx = [], []
    for url in sorted(common_urls):
        a_idx = [i for i, u in enumerate(urls_a) if u == url]
        b_idx = [i for i, u in enumerate(urls_b) if u == url]
        rng.shuffle(a_idx)
        rng.shuffle(b_idx)
        n_keep = min(len(a_idx), len(b_idx))
        bal_a_idx.extend(a_idx[:n_keep])
        bal_b_idx.extend(b_idx[:n_keep])

    bal_a_idx.sort()
    bal_b_idx.sort()
    return (
        [traces_a[i] for i in bal_a_idx],
        [urls_a[i] for i in bal_a_idx],
        [traces_b[i] for i in bal_b_idx],
        [urls_b[i] for i in bal_b_idx],
    )


def evaluate_classifier(X, y, clf_factory, n_classes):
    """Run 5-fold stratified CV."""
    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    all_y_true, all_y_pred = [], []
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = clf_factory()
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0)

        fold_metrics['accuracy'].append(acc)
        fold_metrics['precision'].append(prec)
        fold_metrics['recall'].append(rec)
        fold_metrics['f1'].append(f1)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(f"    Fold {fold+1}: Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

    return fold_metrics, all_y_true, all_y_pred


def evaluate_dfnet(raw_traces, y, n_classes):
    """Run 5-fold CV with DFNet."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Conv1D, MaxPooling1D, BatchNormalization,
                                          Activation, Flatten, Dense, Dropout, ELU)
    from tensorflow.keras.initializers import GlorotUniform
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
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        y_train_cat = to_categorical(y_train, n_classes)

        tf.random.set_seed(SEED + fold)
        model = Sequential([
            Conv1D(32, 16, padding='same', input_shape=X_train.shape[1:]),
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
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(f"    Fold {fold+1}: Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

        del model
        tf.keras.backend.clear_session()

    return fold_metrics, all_y_true, all_y_pred


# ===========================================================================
# Main
# ===========================================================================
print("=" * 70)
print("COMPREHENSIVE WF EVALUATION: Undefended vs WTF-PAD Defended")
print("=" * 70)
print(f"Timestamp: {datetime.now().isoformat()}\n")

# ---------------------------------------------------------------------------
# Load and merge datasets
# ---------------------------------------------------------------------------
print("Loading undefended traces:")
undef_traces, undef_urls = load_and_merge_traces(UNDEFENDED_FILES, "undefended")

print("\nLoading defended (WTF-PAD) traces:")
def_traces, def_urls = load_and_merge_traces(DEFENDED_FILES, "defended")

# ---------------------------------------------------------------------------
# Remove control packets (QUIC ACKs, handshakes, connection management)
# ---------------------------------------------------------------------------
print("\nRemoving control packets (|size| < 175 bytes)...")
undef_traces, undef_urls = remove_control_packets(
    undef_traces, undef_urls, min_packet_size=175, label="undefended")
def_traces, def_urls = remove_control_packets(
    def_traces, def_urls, min_packet_size=175, label="defended")

# ---------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------
print("\nBalancing datasets...")
undef_traces, undef_urls, def_traces, def_urls = balance_datasets(
    undef_traces, undef_urls, def_traces, def_urls)

le = LabelEncoder()
le.fit(sorted(set(undef_urls)))
n_classes = len(le.classes_)
y_undef = le.transform(undef_urls)
y_def = le.transform(def_urls)

traces_per_class = len(undef_urls) // n_classes
print(f"Balanced: {len(undef_urls)} traces each, {n_classes} classes, "
      f"~{traces_per_class} traces/class")
print(f"Random chance: {1/n_classes*100:.1f}%\n")

# ---------------------------------------------------------------------------
# Extract features
# ---------------------------------------------------------------------------
print("Extracting features...")
X_feat_undef = extract_features(undef_traces)
X_feat_def = extract_features(def_traces)
print(f"Feature vector: {X_feat_undef.shape[1]} dimensions\n")

# ---------------------------------------------------------------------------
# Evaluate classifiers
# ---------------------------------------------------------------------------
classifiers = {
    "k-NN (k=3, cosine)": lambda: KNeighborsClassifier(n_neighbors=3, metric='cosine'),
    "k-NN (k=5, cosine)": lambda: KNeighborsClassifier(n_neighbors=5, metric='cosine'),
    "Random Forest (200)": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=SEED, n_jobs=-1),
    "SVM (RBF, C=10)": lambda: SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED),
}

all_results = {}

for clf_name, clf_factory in classifiers.items():
    print(f"{'='*70}")
    print(f"CLASSIFIER: {clf_name}")
    print(f"{'='*70}")
    print(f"  Undefended:")
    undef_m, undef_yt, undef_yp = evaluate_classifier(
        X_feat_undef, y_undef, clf_factory, n_classes)
    print(f"  WTF-PAD Defended:")
    def_m, def_yt, def_yp = evaluate_classifier(
        X_feat_def, y_def, clf_factory, n_classes)
    all_results[clf_name] = {
        "undefended": undef_m, "defended": def_m,
        "undef_yt": undef_yt, "undef_yp": undef_yp,
        "def_yt": def_yt, "def_yp": def_yp,
    }

# DFNet
print(f"\n{'='*70}")
print(f"CLASSIFIER: DFNet (CNN)")
print(f"{'='*70}")
print(f"  Undefended:")
undef_dfnet, undef_yt_df, undef_yp_df = evaluate_dfnet(undef_traces, y_undef, n_classes)
print(f"  WTF-PAD Defended:")
def_dfnet, def_yt_df, def_yp_df = evaluate_dfnet(def_traces, y_def, n_classes)
all_results["DFNet (CNN)"] = {
    "undefended": undef_dfnet, "defended": def_dfnet,
    "undef_yt": undef_yt_df, "undef_yp": undef_yp_df,
    "def_yt": def_yt_df, "def_yp": def_yp_df,
}

# ---------------------------------------------------------------------------
# Summary Table
# ---------------------------------------------------------------------------
print(f"\n\n{'='*70}")
print(f"SUMMARY TABLE: Attack Accuracy — Undefended vs WTF-PAD Defended")
print(f"{'='*70}")
print(f"Dataset: {n_classes} websites, ~{traces_per_class} traces/site")
print(f"Defense: WTF-PAD (10% max overhead, histogram=[10,25,50,100]ms)")
print(f"Evaluation: {N_SPLITS}-fold stratified cross-validation")
print(f"Random chance: {1/n_classes*100:.1f}%\n")

header = f"{'Classifier':<22} {'Undefended':>16} {'WTF-PAD':>16} {'Δ Accuracy':>12} {'p-value':>10}"
print(header)
print("-" * len(header))

for clf_name in all_results:
    u = all_results[clf_name]["undefended"]
    d = all_results[clf_name]["defended"]
    u_acc, u_std = np.mean(u['accuracy']), np.std(u['accuracy'])
    d_acc, d_std = np.mean(d['accuracy']), np.std(d['accuracy'])
    reduction = (u_acc - d_acc) / u_acc * 100 if u_acc > 0 else 0
    _, p_val = stats.ttest_rel(u['accuracy'], d['accuracy'])
    sig = " *" if p_val < 0.05 else "  "
    print(f"{clf_name:<22} {u_acc:.3f}±{u_std:.3f}   "
          f"{d_acc:.3f}±{d_std:.3f}   {reduction:>+7.1f}%  {p_val:>8.4f}{sig}")

print(f"\n* = statistically significant at α=0.05 (paired t-test)")

# ---------------------------------------------------------------------------
# Detailed per-metric table
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print("DETAILED METRICS")
print(f"{'='*70}")

for clf_name in all_results:
    u = all_results[clf_name]["undefended"]
    d = all_results[clf_name]["defended"]
    print(f"\n{clf_name}:")
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        u_m = np.mean(u[metric])
        d_m = np.mean(d[metric])
        delta = u_m - d_m
        print(f"  {metric.capitalize():<12} Undef: {u_m:.4f}  Def: {d_m:.4f}  Δ: {delta:+.4f}")

# ---------------------------------------------------------------------------
# Per-class report for best classifier
# ---------------------------------------------------------------------------
best_clf = max(all_results, key=lambda c: np.mean(all_results[c]["undefended"]["accuracy"]))
target_names = [le.inverse_transform([i])[0].replace("https://", "") for i in range(n_classes)]

print(f"\n{'='*70}")
print(f"PER-CLASS REPORT — {best_clf} (Undefended)")
print(f"{'='*70}")
print(classification_report(
    all_results[best_clf]["undef_yt"],
    all_results[best_clf]["undef_yp"],
    target_names=target_names, zero_division=0))

print(f"\n{'='*70}")
print(f"PER-CLASS REPORT — {best_clf} (WTF-PAD Defended)")
print(f"{'='*70}")
print(classification_report(
    all_results[best_clf]["def_yt"],
    all_results[best_clf]["def_yp"],
    target_names=target_names, zero_division=0))

# ---------------------------------------------------------------------------
# Final Summary
# ---------------------------------------------------------------------------
best_u = np.mean(all_results[best_clf]["undefended"]["accuracy"])
best_d = np.mean(all_results[best_clf]["defended"]["accuracy"])
_, best_p = stats.ttest_rel(
    all_results[best_clf]["undefended"]["accuracy"],
    all_results[best_clf]["defended"]["accuracy"])

print(f"\n{'='*70}")
print("CONCLUSION")
print(f"{'='*70}")
print(f"Best attacker: {best_clf}")
print(f"  Undefended accuracy: {best_u*100:.1f}%")
print(f"  WTF-PAD defended:    {best_d*100:.1f}%")
print(f"  Reduction:           {(best_u-best_d)/best_u*100:.1f}%")
print(f"  p-value:             {best_p:.6f}")
print()
if best_d > 0.90:
    print("WTF-PAD at 10% overhead is INEFFECTIVE against website fingerprinting.")
    print("The attacker maintains >90% accuracy despite the defense.")
    print("This motivates the need for higher-overhead adaptive padding mechanisms.")
elif best_d > 0.70:
    print("WTF-PAD provides PARTIAL protection but remains vulnerable.")
elif best_d > 0.50:
    print("WTF-PAD provides MODERATE protection.")
else:
    print("WTF-PAD is EFFECTIVE at defending against WF attacks.")

# ---------------------------------------------------------------------------
# Save JSON
# ---------------------------------------------------------------------------
json_out = {
    "timestamp": datetime.now().isoformat(),
    "config": {
        "n_classes": n_classes,
        "traces_per_class": traces_per_class,
        "total_undefended": len(undef_urls),
        "total_defended": len(def_urls),
        "n_splits": N_SPLITS,
        "seed": SEED,
        "undefended_files": [os.path.basename(f) for f in UNDEFENDED_FILES],
        "defended_files": [os.path.basename(f) for f in DEFENDED_FILES],
    },
    "preprocessing": {
        "control_packet_removal": True,
        "min_packet_size": 175,
        "description": "Removed packets with |size| < 175 bytes (QUIC ACKs, handshakes)",
    },
    "defense": {"name": "WTF-PAD", "max_overhead_pct": 10,
                "histogram_ms": [10, 25, 50, 100]},
    "results": {},
}

for clf_name in all_results:
    u = all_results[clf_name]["undefended"]
    d = all_results[clf_name]["defended"]
    _, p = stats.ttest_rel(u['accuracy'], d['accuracy'])
    json_out["results"][clf_name] = {
        "undefended_accuracy": float(np.mean(u['accuracy'])),
        "undefended_accuracy_std": float(np.std(u['accuracy'])),
        "defended_accuracy": float(np.mean(d['accuracy'])),
        "defended_accuracy_std": float(np.std(d['accuracy'])),
        "accuracy_reduction_pct": float((np.mean(u['accuracy']) - np.mean(d['accuracy'])) /
                                        np.mean(u['accuracy']) * 100),
        "p_value": float(p),
        "undefended_f1": float(np.mean(u['f1'])),
        "defended_f1": float(np.mean(d['f1'])),
        "fold_accuracies_undefended": [float(a) for a in u['accuracy']],
        "fold_accuracies_defended": [float(a) for a in d['accuracy']],
    }

out_path = os.path.join(RESULTS_DIR, "comprehensive-results.json")
with open(out_path, 'w') as f:
    json.dump(json_out, f, indent=2)
print(f"\nResults saved to: {out_path}")
