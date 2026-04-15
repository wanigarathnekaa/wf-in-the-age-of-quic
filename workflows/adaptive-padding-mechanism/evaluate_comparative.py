"""Comparative DFNet evaluation: Undefended vs WTF-PAD defended QUIC traces.

Methodology:
  - Both datasets collected under identical conditions (same URLs, same VPN,
    same browser, same Docker setup) — only difference is the QUIC proxy:
      * Undefended: quic-proxy with EnableWTFPad=false
      * Defended:   quic-proxy with EnableWTFPad=true (10% max overhead,
                    histogram=[10ms, 25ms, 50ms, 100ms])
  - DFNet (Sirinam et al., 2018) used as the WF attack classifier
  - 5-fold stratified cross-validation on each dataset independently
  - Same architecture, hyperparameters, and random seed for both
  - Only URLs present in BOTH datasets are used (matched comparison)
  - Balanced to same number of traces per URL across both datasets

Output:
  - Accuracy, Precision, Recall, F1 for both conditions
  - Accuracy reduction from WTF-PAD defense
  - Per-class classification reports
  - Statistical comparison (paired t-test on fold accuracies)
"""

import os
import json
import numpy as np
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
import h5py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv1D, MaxPooling1D, BatchNormalization,
                                      Activation, Flatten, Dense, Dropout, ELU)
from tensorflow.keras.initializers import GlorotUniform
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
UNDEFENDED_PATH = os.path.join(TRACES_DIR, "undefended-traces.hdf")
DEFENDED_PATH = os.path.join(TRACES_DIR, "monitored-traces.hdf")

FIXED_LENGTH = 5000       # Pad/truncate traces to this length
N_SPLITS = 5              # 5-fold stratified cross-validation
EPOCHS = 30
BATCH_SIZE = 32
SEED = 79

np.random.seed(SEED)
tf.random.set_seed(SEED)

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_dfnet(input_shape, n_classes):
    """DFNet architecture from Sirinam et al. 2018."""
    model = Sequential([
        # Block 1
        Conv1D(32, 16, padding='same', input_shape=input_shape),
        BatchNormalization(), ELU(alpha=1.0),
        Conv1D(32, 16, padding='same'),
        BatchNormalization(), ELU(alpha=1.0),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        # Block 2
        Conv1D(64, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        Conv1D(64, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        # Block 3
        Conv1D(128, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        Conv1D(128, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        # Block 4
        Conv1D(256, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        Conv1D(256, 16, padding='same'),
        BatchNormalization(), Activation('relu'),
        MaxPooling1D(8, strides=4, padding='same'), Dropout(0.2),
        # FC layers
        Flatten(),
        Dense(512, kernel_initializer=GlorotUniform(seed=0)),
        BatchNormalization(), Activation('relu'), Dropout(0.7),
        Dense(512, kernel_initializer=GlorotUniform(seed=0)),
        BatchNormalization(), Activation('relu'), Dropout(0.5),
        # Output
        Dense(n_classes, kernel_initializer=GlorotUniform(seed=0)),
        Activation('softmax'),
    ])
    return model


def load_traces(hdf5_path, label):
    """Load traces from HDF5 file, return (X_raw, urls) arrays."""
    print(f"Loading {label} traces from {hdf5_path}...")
    with h5py.File(hdf5_path, 'r') as f:
        raw_sizes = f['sizes']
        labels_raw = f['labels'][:]
        urls = [l[0].decode() for l in labels_raw]
        n = len(urls)

        X = np.zeros((n, FIXED_LENGTH), dtype=np.float32)
        trace_lengths = []
        for i in range(n):
            s = np.array(raw_sizes[i], dtype=np.float32)
            length = min(len(s), FIXED_LENGTH)
            X[i, :length] = s[:length]
            trace_lengths.append(len(s))

    print(f"  {n} traces, {len(set(urls))} unique URLs")
    print(f"  Trace lengths: min={min(trace_lengths)}, max={max(trace_lengths)}, "
          f"mean={np.mean(trace_lengths):.0f}, median={np.median(trace_lengths):.0f}")
    return X, urls, trace_lengths


def balance_datasets(X_undef, urls_undef, X_def, urls_def):
    """Keep only common URLs and balance to same count per URL."""
    common_urls = set(urls_undef) & set(urls_def)
    print(f"\nCommon URLs: {len(common_urls)}")

    # Count per URL in each dataset
    undef_counts = Counter(urls_undef)
    def_counts = Counter(urls_def)

    # For each common URL, take min(undef_count, def_count) traces
    balanced_undef_idx = []
    balanced_def_idx = []

    rng = np.random.RandomState(SEED)

    for url in sorted(common_urls):
        undef_indices = [i for i, u in enumerate(urls_undef) if u == url]
        def_indices = [i for i, u in enumerate(urls_def) if u == url]

        n_keep = min(len(undef_indices), len(def_indices))

        # Randomly sample n_keep from each
        rng.shuffle(undef_indices)
        rng.shuffle(def_indices)
        balanced_undef_idx.extend(undef_indices[:n_keep])
        balanced_def_idx.extend(def_indices[:n_keep])

    balanced_undef_idx = sorted(balanced_undef_idx)
    balanced_def_idx = sorted(balanced_def_idx)

    X_undef_bal = X_undef[balanced_undef_idx]
    urls_undef_bal = [urls_undef[i] for i in balanced_undef_idx]
    X_def_bal = X_def[balanced_def_idx]
    urls_def_bal = [urls_def[i] for i in balanced_def_idx]

    print(f"Balanced: {len(urls_undef_bal)} undefended, {len(urls_def_bal)} defended traces")
    print(f"Traces per URL: {min(Counter(urls_undef_bal).values())}-{max(Counter(urls_undef_bal).values())}")

    return X_undef_bal, urls_undef_bal, X_def_bal, urls_def_bal


def evaluate_dataset(X, y, n_classes, dataset_label):
    """Run 5-fold CV with DFNet on a single dataset. Returns per-fold metrics."""
    X_3d = X.reshape((X.shape[0], FIXED_LENGTH, 1))

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    all_y_true = []
    all_y_pred = []

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_3d, y)):
        print(f"  Fold {fold+1}/{N_SPLITS}...", end=" ", flush=True)

        X_train, X_test = X_3d[train_idx], X_3d[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        y_train_cat = to_categorical(y_train, n_classes)

        # Fresh model each fold
        tf.random.set_seed(SEED + fold)
        model = build_dfnet(X_train.shape[1:], n_classes)
        model.compile(optimizer='adam', loss='categorical_crossentropy',
                      metrics=['accuracy'])

        es = EarlyStopping(monitor='val_loss', patience=5,
                           restore_best_weights=True)
        model.fit(X_train, y_train_cat,
                  epochs=EPOCHS, batch_size=BATCH_SIZE,
                  validation_split=0.2, callbacks=[es], verbose=0)

        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0)

        fold_metrics['accuracy'].append(acc)
        fold_metrics['precision'].append(prec)
        fold_metrics['recall'].append(rec)
        fold_metrics['f1'].append(f1)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(f"Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

        del model
        tf.keras.backend.clear_session()

    return fold_metrics, all_y_true, all_y_pred


# ===========================================================================
# Main
# ===========================================================================
print("=" * 70)
print("COMPARATIVE EVALUATION: DFNet on Undefended vs WTF-PAD Defended QUIC")
print("=" * 70)
print(f"Timestamp: {datetime.now().isoformat()}")
print(f"Config: FIXED_LENGTH={FIXED_LENGTH}, N_SPLITS={N_SPLITS}, "
      f"EPOCHS={EPOCHS}, BATCH_SIZE={BATCH_SIZE}, SEED={SEED}")
print()

# ---------------------------------------------------------------------------
# 1. Load datasets
# ---------------------------------------------------------------------------
X_undef, urls_undef, lengths_undef = load_traces(UNDEFENDED_PATH, "undefended")
X_def, urls_def, lengths_def = load_traces(DEFENDED_PATH, "defended (WTF-PAD)")

# ---------------------------------------------------------------------------
# 2. Balance datasets (same URLs, same count per URL)
# ---------------------------------------------------------------------------
X_undef, urls_undef, X_def, urls_def = balance_datasets(
    X_undef, urls_undef, X_def, urls_def)

# Use a shared label encoder so class indices are consistent
le = LabelEncoder()
all_urls = sorted(set(urls_undef))
le.fit(all_urls)
n_classes = len(le.classes_)

y_undef = le.transform(urls_undef)
y_def = le.transform(urls_def)

print(f"\nClasses: {n_classes}")
print(f"Class distribution: {dict(Counter(y_undef))}")

# ---------------------------------------------------------------------------
# 3. Evaluate DFNet on UNDEFENDED traces
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print(f"EVALUATING: DFNet on UNDEFENDED (baseline) traces")
print(f"{'='*70}")
undef_metrics, undef_y_true, undef_y_pred = evaluate_dataset(
    X_undef, y_undef, n_classes, "Undefended")

# ---------------------------------------------------------------------------
# 4. Evaluate DFNet on DEFENDED (WTF-PAD) traces
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print(f"EVALUATING: DFNet on WTF-PAD DEFENDED traces")
print(f"{'='*70}")
def_metrics, def_y_true, def_y_pred = evaluate_dataset(
    X_def, y_def, n_classes, "Defended")

# ---------------------------------------------------------------------------
# 5. Comparative Results
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print(f"COMPARATIVE RESULTS: Undefended vs WTF-PAD Defended")
print(f"{'='*70}")

header = f"{'Metric':<12} {'Undefended':>20} {'WTF-PAD Defended':>20} {'Reduction':>12}"
print(header)
print("-" * len(header))

for metric in ['accuracy', 'precision', 'recall', 'f1']:
    u_mean = np.mean(undef_metrics[metric])
    u_std = np.std(undef_metrics[metric])
    d_mean = np.mean(def_metrics[metric])
    d_std = np.std(def_metrics[metric])
    reduction = (u_mean - d_mean) / u_mean * 100 if u_mean > 0 else 0

    print(f"{metric.capitalize():<12} {u_mean:.4f} +/- {u_std:.4f}  "
          f"{d_mean:.4f} +/- {d_std:.4f}  {reduction:>+8.1f}%")

# Statistical significance (paired t-test on fold accuracies)
t_stat, p_value = stats.ttest_rel(undef_metrics['accuracy'],
                                   def_metrics['accuracy'])
print(f"\nPaired t-test on fold accuracies:")
print(f"  t-statistic: {t_stat:.4f}")
print(f"  p-value:     {p_value:.6f}")
print(f"  Significant at alpha=0.05: {'Yes' if p_value < 0.05 else 'No'}")

# Per-fold breakdown
print(f"\nPer-fold accuracies:")
print(f"  Undefended: {[f'{a:.4f}' for a in undef_metrics['accuracy']]}")
print(f"  Defended:   {[f'{a:.4f}' for a in def_metrics['accuracy']]}")

# ---------------------------------------------------------------------------
# 6. Per-class reports
# ---------------------------------------------------------------------------
target_names = [le.inverse_transform([i])[0].replace("https://", "")
                for i in range(n_classes)]

print(f"\n{'='*70}")
print("PER-CLASS REPORT: Undefended (all folds combined)")
print(f"{'='*70}")
print(classification_report(undef_y_true, undef_y_pred,
                            target_names=target_names, zero_division=0))

print(f"\n{'='*70}")
print("PER-CLASS REPORT: WTF-PAD Defended (all folds combined)")
print(f"{'='*70}")
print(classification_report(def_y_true, def_y_pred,
                            target_names=target_names, zero_division=0))

# ---------------------------------------------------------------------------
# 7. Summary and interpretation
# ---------------------------------------------------------------------------
u_acc = np.mean(undef_metrics['accuracy'])
d_acc = np.mean(def_metrics['accuracy'])
reduction_pct = (u_acc - d_acc) / u_acc * 100 if u_acc > 0 else 0

print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
print(f"Dataset: {n_classes} websites, ~{len(urls_undef)//n_classes} traces per site")
print(f"Attack model: DFNet (Sirinam et al., 2018)")
print(f"Defense: WTF-PAD (10% max overhead, histogram=[10ms, 25ms, 50ms, 100ms])")
print(f"")
print(f"DFNet accuracy on UNDEFENDED traces: {u_acc*100:.1f}% (+/- {np.std(undef_metrics['accuracy'])*100:.1f}%)")
print(f"DFNet accuracy on WTF-PAD traces:    {d_acc*100:.1f}% (+/- {np.std(def_metrics['accuracy'])*100:.1f}%)")
print(f"Accuracy reduction from WTF-PAD:     {reduction_pct:.1f}%")
print(f"Statistical significance (p-value):  {p_value:.6f}")

if d_acc > 0.90:
    print(f"\nConclusion: WTF-PAD is INEFFECTIVE — attacker still achieves >{d_acc*100:.0f}% accuracy")
elif d_acc > 0.70:
    print(f"\nConclusion: WTF-PAD provides PARTIAL protection — accuracy reduced but still substantial")
elif d_acc > 0.50:
    print(f"\nConclusion: WTF-PAD provides MODERATE protection — accuracy significantly reduced")
else:
    print(f"\nConclusion: WTF-PAD is EFFECTIVE — attacker accuracy near random chance ({1/n_classes*100:.1f}%)")

# ---------------------------------------------------------------------------
# 8. Save results to JSON
# ---------------------------------------------------------------------------
results = {
    "timestamp": datetime.now().isoformat(),
    "config": {
        "fixed_length": FIXED_LENGTH,
        "n_splits": N_SPLITS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "n_classes": n_classes,
        "n_traces_undefended": len(urls_undef),
        "n_traces_defended": len(urls_def),
        "traces_per_class": len(urls_undef) // n_classes,
    },
    "defense": {
        "name": "WTF-PAD",
        "max_overhead_pct": 10,
        "histogram_ms": [10, 25, 50, 100],
    },
    "undefended": {
        "accuracy_mean": float(np.mean(undef_metrics['accuracy'])),
        "accuracy_std": float(np.std(undef_metrics['accuracy'])),
        "precision_mean": float(np.mean(undef_metrics['precision'])),
        "recall_mean": float(np.mean(undef_metrics['recall'])),
        "f1_mean": float(np.mean(undef_metrics['f1'])),
        "fold_accuracies": [float(a) for a in undef_metrics['accuracy']],
    },
    "defended": {
        "accuracy_mean": float(np.mean(def_metrics['accuracy'])),
        "accuracy_std": float(np.std(def_metrics['accuracy'])),
        "precision_mean": float(np.mean(def_metrics['precision'])),
        "recall_mean": float(np.mean(def_metrics['recall'])),
        "f1_mean": float(np.mean(def_metrics['f1'])),
        "fold_accuracies": [float(a) for a in def_metrics['accuracy']],
    },
    "comparison": {
        "accuracy_reduction_pct": float(reduction_pct),
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant_at_005": bool(p_value < 0.05),
    }
}

results_path = os.path.join(RESULTS_DIR, "comparative-results.json")
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to: {results_path}")
