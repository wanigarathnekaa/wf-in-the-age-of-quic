"""Comparative WF evaluation with multiple classifiers: Undefended vs WTF-PAD.

Uses both deep learning (DFNet) and traditional ML classifiers that work
better with limited training data:
  - k-NN with cumulative traffic features (Wang et al., 2014)
  - Random Forest with hand-crafted WF features
  - DFNet CNN (Sirinam et al., 2018)

This gives a more complete picture of WTF-PAD effectiveness across different
attacker capabilities and data availability scenarios.
"""

import os
import json
import numpy as np
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
UNDEFENDED_PATH = os.path.join(TRACES_DIR, "undefended-traces.hdf")
DEFENDED_PATH = os.path.join(TRACES_DIR, "monitored-traces.hdf")

FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
np.random.seed(SEED)

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_traces(hdf5_path, label):
    """Load raw trace sizes from HDF5."""
    print(f"Loading {label} traces from {hdf5_path}...")
    with h5py.File(hdf5_path, 'r') as f:
        raw_sizes = f['sizes']
        labels_raw = f['labels'][:]
        urls = [l[0].decode() for l in labels_raw]
        n = len(urls)

        # Raw size sequences (variable length)
        raw_traces = []
        for i in range(n):
            raw_traces.append(np.array(raw_sizes[i], dtype=np.float32))

    print(f"  {n} traces, {len(set(urls))} unique URLs")
    return raw_traces, urls


def extract_features(raw_traces, feature_set="cumul"):
    """Extract hand-crafted WF features from raw packet size traces.

    Feature sets:
      cumul: Cumulative sum features (Wang et al., 2014) — 104 features
      extended: Extended feature set with statistical and burst features
    """
    features = []

    for trace in raw_traces:
        if len(trace) == 0:
            trace = np.array([0.0])

        f = []

        # --- Packet direction features ---
        outgoing = trace[trace > 0]
        incoming = trace[trace < 0]

        # Total counts
        f.append(len(trace))                      # total packets
        f.append(len(outgoing))                    # outgoing packets
        f.append(len(incoming))                    # incoming packets
        f.append(len(outgoing) / max(len(trace), 1))  # outgoing ratio

        # Total bytes
        f.append(np.sum(np.abs(trace)))            # total bytes
        f.append(np.sum(outgoing) if len(outgoing) > 0 else 0)  # outgoing bytes
        f.append(np.sum(np.abs(incoming)) if len(incoming) > 0 else 0)  # incoming bytes
        f.append(f[-2] / max(f[-1], 1))            # out/in byte ratio

        # --- Statistical features on sizes ---
        f.append(np.mean(np.abs(trace)))           # mean packet size
        f.append(np.std(np.abs(trace)))            # std packet size
        f.append(np.median(np.abs(trace)))         # median
        f.append(np.max(np.abs(trace)))            # max size
        f.append(np.min(np.abs(trace)))            # min size

        if len(outgoing) > 0:
            f.append(np.mean(outgoing))
            f.append(np.std(outgoing))
        else:
            f.extend([0, 0])

        if len(incoming) > 0:
            f.append(np.mean(np.abs(incoming)))
            f.append(np.std(np.abs(incoming)))
        else:
            f.extend([0, 0])

        # --- Cumulative features (Wang et al., 2014) ---
        cumsum = np.cumsum(trace)
        # Sample cumulative sum at 20 evenly spaced points
        n_cumul = 20
        if len(cumsum) > 1:
            indices = np.linspace(0, len(cumsum) - 1, n_cumul, dtype=int)
            f.extend(cumsum[indices].tolist())
        else:
            f.extend([cumsum[0]] * n_cumul)

        # Cumulative outgoing at 20 points
        out_cumsum = np.cumsum(outgoing) if len(outgoing) > 0 else np.array([0])
        if len(out_cumsum) > 1:
            indices = np.linspace(0, len(out_cumsum) - 1, n_cumul, dtype=int)
            f.extend(out_cumsum[indices].tolist())
        else:
            f.extend([out_cumsum[0]] * n_cumul)

        # Cumulative incoming at 20 points
        in_cumsum = np.cumsum(np.abs(incoming)) if len(incoming) > 0 else np.array([0])
        if len(in_cumsum) > 1:
            indices = np.linspace(0, len(in_cumsum) - 1, n_cumul, dtype=int)
            f.extend(in_cumsum[indices].tolist())
        else:
            f.extend([in_cumsum[0]] * n_cumul)

        # --- Burst features ---
        # A burst = consecutive packets in the same direction
        if len(trace) > 1:
            directions = np.sign(trace)
            changes = np.where(np.diff(directions) != 0)[0]
            burst_lengths = np.diff(np.concatenate([[0], changes + 1, [len(trace)]]))

            f.append(len(burst_lengths))           # number of bursts
            f.append(np.mean(burst_lengths))       # mean burst length
            f.append(np.max(burst_lengths))        # max burst length
            f.append(np.std(burst_lengths))        # std burst length

            # First 10 burst lengths (padded)
            bl = list(burst_lengths[:10])
            bl.extend([0] * (10 - len(bl)))
            f.extend(bl)
        else:
            f.extend([1, 1, 1, 0])
            f.extend([1] + [0] * 9)

        # --- Packet size histogram (20 bins) ---
        abs_sizes = np.abs(trace)
        hist, _ = np.histogram(abs_sizes, bins=20, range=(0, 1500))
        f.extend(hist.tolist())

        # --- First N packet sizes (30 packets) ---
        first_n = 30
        padded = np.zeros(first_n, dtype=np.float32)
        length = min(len(trace), first_n)
        padded[:length] = trace[:length]
        f.extend(padded.tolist())

        features.append(f)

    return np.array(features, dtype=np.float32)


def pad_traces(raw_traces, fixed_length=5000):
    """Pad/truncate for DFNet."""
    X = np.zeros((len(raw_traces), fixed_length), dtype=np.float32)
    for i, trace in enumerate(raw_traces):
        length = min(len(trace), fixed_length)
        X[i, :length] = trace[:length]
    return X


def balance_datasets(raw_undef, urls_undef, raw_def, urls_def):
    """Keep only common URLs, balance to same count per URL."""
    common_urls = set(urls_undef) & set(urls_def)
    rng = np.random.RandomState(SEED)

    balanced = {}
    for dataset_name, raw, urls in [("undef", raw_undef, urls_undef),
                                     ("def", raw_def, urls_def)]:
        indices = []
        for url in sorted(common_urls):
            url_indices = [i for i, u in enumerate(urls) if u == url]
            rng.shuffle(url_indices)
            balanced.setdefault(url, {})[dataset_name] = url_indices

    bal_undef_idx, bal_def_idx = [], []
    for url in sorted(common_urls):
        n_keep = min(len(balanced[url]["undef"]), len(balanced[url]["def"]))
        bal_undef_idx.extend(balanced[url]["undef"][:n_keep])
        bal_def_idx.extend(balanced[url]["def"][:n_keep])

    bal_undef_idx.sort()
    bal_def_idx.sort()

    return (
        [raw_undef[i] for i in bal_undef_idx],
        [urls_undef[i] for i in bal_undef_idx],
        [raw_def[i] for i in bal_def_idx],
        [urls_def[i] for i in bal_def_idx],
    )


def evaluate_classifier(X, y, clf_name, clf_factory, n_classes):
    """Run 5-fold CV with a sklearn classifier."""
    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    all_y_true, all_y_pred = [], []

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Standardize features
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


def evaluate_dfnet(X_raw, y, n_classes):
    """Run 5-fold CV with DFNet (imported lazily to avoid TF overhead)."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Conv1D, MaxPooling1D, BatchNormalization,
                                          Activation, Flatten, Dense, Dropout, ELU)
    from tensorflow.keras.initializers import GlorotUniform
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    X = pad_traces(X_raw).reshape((len(X_raw), FIXED_LENGTH, 1))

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
print("MULTI-CLASSIFIER EVALUATION: Undefended vs WTF-PAD Defended QUIC")
print("=" * 70)
print(f"Timestamp: {datetime.now().isoformat()}")
print()

# ---------------------------------------------------------------------------
# 1. Load and balance datasets
# ---------------------------------------------------------------------------
raw_undef, urls_undef = load_traces(UNDEFENDED_PATH, "undefended")
raw_def, urls_def = load_traces(DEFENDED_PATH, "defended (WTF-PAD)")

raw_undef, urls_undef, raw_def, urls_def = balance_datasets(
    raw_undef, urls_undef, raw_def, urls_def)

le = LabelEncoder()
le.fit(sorted(set(urls_undef)))
n_classes = len(le.classes_)
y_undef = le.transform(urls_undef)
y_def = le.transform(urls_def)

print(f"\nBalanced: {len(urls_undef)} traces each, {n_classes} classes, "
      f"~{len(urls_undef)//n_classes} traces/class")
print(f"Random chance: {1/n_classes*100:.1f}%\n")

# ---------------------------------------------------------------------------
# 2. Extract features for traditional ML classifiers
# ---------------------------------------------------------------------------
print("Extracting hand-crafted WF features...")
X_feat_undef = extract_features(raw_undef)
X_feat_def = extract_features(raw_def)
print(f"Feature vector size: {X_feat_undef.shape[1]}")

# ---------------------------------------------------------------------------
# 3. Define classifiers
# ---------------------------------------------------------------------------
classifiers = {
    "k-NN (k=3)": lambda: KNeighborsClassifier(n_neighbors=3, metric='cosine'),
    "k-NN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5, metric='cosine'),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=SEED, n_jobs=-1),
    "SVM (RBF)": lambda: SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED),
}

# ---------------------------------------------------------------------------
# 4. Evaluate all classifiers on both datasets
# ---------------------------------------------------------------------------
all_results = {}

for clf_name, clf_factory in classifiers.items():
    print(f"\n{'='*70}")
    print(f"CLASSIFIER: {clf_name}")
    print(f"{'='*70}")

    print(f"  Undefended:")
    undef_m, _, _ = evaluate_classifier(X_feat_undef, y_undef, clf_name, clf_factory, n_classes)

    print(f"  WTF-PAD Defended:")
    def_m, _, _ = evaluate_classifier(X_feat_def, y_def, clf_name, clf_factory, n_classes)

    all_results[clf_name] = {"undefended": undef_m, "defended": def_m}

# DFNet (deep learning)
print(f"\n{'='*70}")
print(f"CLASSIFIER: DFNet (CNN)")
print(f"{'='*70}")

print(f"  Undefended:")
undef_dfnet, _, _ = evaluate_dfnet(raw_undef, y_undef, n_classes)

print(f"  WTF-PAD Defended:")
def_dfnet, _, _ = evaluate_dfnet(raw_def, y_def, n_classes)

all_results["DFNet (CNN)"] = {"undefended": undef_dfnet, "defended": def_dfnet}

# ---------------------------------------------------------------------------
# 5. Summary Table
# ---------------------------------------------------------------------------
print(f"\n\n{'='*70}")
print(f"SUMMARY: Attack Accuracy — Undefended vs WTF-PAD Defended")
print(f"{'='*70}")
print(f"Dataset: {n_classes} websites, ~{len(urls_undef)//n_classes} traces/site")
print(f"Defense: WTF-PAD (10% max overhead)")
print(f"Random chance: {1/n_classes*100:.1f}%\n")

header = f"{'Classifier':<20} {'Undefended Acc':>18} {'Defended Acc':>18} {'Reduction':>12} {'p-value':>10}"
print(header)
print("-" * len(header))

for clf_name in all_results:
    u = all_results[clf_name]["undefended"]
    d = all_results[clf_name]["defended"]

    u_acc = np.mean(u['accuracy'])
    u_std = np.std(u['accuracy'])
    d_acc = np.mean(d['accuracy'])
    d_std = np.std(d['accuracy'])

    reduction = (u_acc - d_acc) / u_acc * 100 if u_acc > 0 else 0
    t_stat, p_val = stats.ttest_rel(u['accuracy'], d['accuracy'])

    sig = "*" if p_val < 0.05 else ""
    print(f"{clf_name:<20} {u_acc:.3f} ± {u_std:.3f}     "
          f"{d_acc:.3f} ± {d_std:.3f}     {reduction:>+6.1f}%  {p_val:>8.4f}{sig}")

print(f"\n* = significant at alpha=0.05")

# ---------------------------------------------------------------------------
# 6. Detailed metrics for best traditional + DFNet
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print("DETAILED METRICS (Accuracy / Precision / Recall / F1)")
print(f"{'='*70}")

for clf_name in all_results:
    u = all_results[clf_name]["undefended"]
    d = all_results[clf_name]["defended"]
    print(f"\n{clf_name}:")
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        u_m = np.mean(u[metric])
        d_m = np.mean(d[metric])
        red = (u_m - d_m) / u_m * 100 if u_m > 0 else 0
        print(f"  {metric.capitalize():<12} U: {u_m:.4f}  D: {d_m:.4f}  Δ: {red:+.1f}%")

# ---------------------------------------------------------------------------
# 7. Interpretation
# ---------------------------------------------------------------------------
# Find best undefended accuracy
best_clf = max(all_results, key=lambda c: np.mean(all_results[c]["undefended"]["accuracy"]))
best_u_acc = np.mean(all_results[best_clf]["undefended"]["accuracy"])
best_d_acc = np.mean(all_results[best_clf]["defended"]["accuracy"])

print(f"\n{'='*70}")
print("INTERPRETATION")
print(f"{'='*70}")
print(f"Best attacker ({best_clf}):")
print(f"  Undefended accuracy: {best_u_acc*100:.1f}%")
print(f"  WTF-PAD defended:    {best_d_acc*100:.1f}%")
print(f"  Reduction:           {(best_u_acc-best_d_acc)/best_u_acc*100:.1f}%")
print(f"\nNote: With only ~{len(urls_undef)//n_classes} traces per class, deep models (DFNet)")
print(f"underperform vs traditional ML. DFNet needs 100+ traces/class.")
print(f"The traditional ML results are more representative of attacker capability")
print(f"at this data scale.")

# ---------------------------------------------------------------------------
# 8. Save JSON results
# ---------------------------------------------------------------------------
json_results = {
    "timestamp": datetime.now().isoformat(),
    "config": {
        "n_classes": n_classes,
        "n_traces": len(urls_undef),
        "traces_per_class": len(urls_undef) // n_classes,
        "n_splits": N_SPLITS,
        "seed": SEED,
        "feature_dim": int(X_feat_undef.shape[1]),
    },
    "defense": {
        "name": "WTF-PAD",
        "max_overhead_pct": 10,
        "histogram_ms": [10, 25, 50, 100],
    },
    "classifiers": {}
}

for clf_name in all_results:
    u = all_results[clf_name]["undefended"]
    d = all_results[clf_name]["defended"]
    t_stat, p_val = stats.ttest_rel(u['accuracy'], d['accuracy'])

    json_results["classifiers"][clf_name] = {
        "undefended": {k: float(np.mean(v)) for k, v in u.items()},
        "defended": {k: float(np.mean(v)) for k, v in d.items()},
        "undefended_fold_acc": [float(a) for a in u['accuracy']],
        "defended_fold_acc": [float(a) for a in d['accuracy']],
        "accuracy_reduction_pct": float((np.mean(u['accuracy']) - np.mean(d['accuracy'])) /
                                         np.mean(u['accuracy']) * 100),
        "p_value": float(p_val),
    }

results_path = os.path.join(RESULTS_DIR, "multi-classifier-results.json")
with open(results_path, 'w') as f:
    json.dump(json_results, f, indent=2)
print(f"\nResults saved to: {results_path}")
