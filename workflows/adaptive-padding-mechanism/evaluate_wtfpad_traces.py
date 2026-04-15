"""Evaluate DFNet accuracy on WTF-PAD defended QUIC traces.

These traces were captured through a WTF-PAD-enabled QUIC proxy
(10% max overhead, histogram=[10ms, 25ms, 50ms, 100ms]).
The adversary (DF model) tries to classify which website generated
each trace despite the WTF-PAD defense.

If accuracy is high (>90%): WTF-PAD alone is insufficient.
If accuracy is low (<70%): WTF-PAD is effective.
"""

import sys
import os

# Add parent path for model import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'DEEP_FINGERPRINTING'))

import h5py
import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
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
HDF5_PATH = "../fetch-any-quic/results/traces/monitored-traces.hdf"
FIXED_LENGTH = 5000       # Pad/truncate traces to this length
N_SPLITS = 5              # 5-fold cross-validation (small dataset)
EPOCHS = 30
BATCH_SIZE = 32           # Smaller batch for small dataset
SEED = 79

np.random.seed(SEED)
tf.random.set_seed(SEED)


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


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading WTF-PAD defended traces...")
with h5py.File(HDF5_PATH, 'r') as f:
    raw_sizes = f['sizes']
    labels_raw = f['labels'][:]

    # Extract URL as class label
    urls = [l[0].decode() for l in labels_raw]

    # Pad/truncate to fixed length
    X = np.zeros((len(urls), FIXED_LENGTH), dtype=np.float32)
    for i in range(len(urls)):
        s = np.array(raw_sizes[i], dtype=np.float32)
        length = min(len(s), FIXED_LENGTH)
        X[i, :length] = s[:length]

# Encode URL labels to integer classes
le = LabelEncoder()
y = le.fit_transform(urls)
n_classes = len(le.classes_)

X = X.reshape((X.shape[0], FIXED_LENGTH, 1))

print(f"Dataset: {X.shape[0]} traces, {n_classes} classes")
print(f"Traces per class: min={min(Counter(y).values())}, max={max(Counter(y).values())}")
print(f"Input shape: {X.shape[1:]}")

# ---------------------------------------------------------------------------
# Cross-validated evaluation
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"Running {N_SPLITS}-fold cross-validation with DFNet")
print(f"{'='*60}")

fold_accuracies = []
fold_precisions = []
fold_recalls = []
fold_f1s = []
all_y_true = []
all_y_pred = []

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    print(f"\n--- Fold {fold+1}/{N_SPLITS} ---")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    y_train_cat = to_categorical(y_train, n_classes)
    y_test_cat = to_categorical(y_test, n_classes)

    # Build fresh model each fold
    model = build_dfnet(X_train.shape[1:], n_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train with early stopping
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(
        X_train, y_train_cat,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_split=0.2,
        callbacks=[es],
        verbose=0
    )

    # Evaluate
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)

    fold_accuracies.append(acc)
    fold_precisions.append(prec)
    fold_recalls.append(rec)
    fold_f1s.append(f1)
    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro Precision: {prec:.4f}")
    print(f"  Macro Recall: {rec:.4f}")
    print(f"  Macro F1: {f1:.4f}")

    # Clean up
    del model
    tf.keras.backend.clear_session()

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"RESULTS: DFNet vs WTF-PAD Defense ({N_SPLITS}-fold CV)")
print(f"{'='*60}")
print(f"Accuracy:  {np.mean(fold_accuracies):.4f} +/- {np.std(fold_accuracies):.4f}")
print(f"Precision: {np.mean(fold_precisions):.4f} +/- {np.std(fold_precisions):.4f}")
print(f"Recall:    {np.mean(fold_recalls):.4f} +/- {np.std(fold_recalls):.4f}")
print(f"F1 Score:  {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")

print(f"\nPer-fold accuracies: {[f'{a:.4f}' for a in fold_accuracies]}")

# Baseline comparison context
print(f"\n--- Context ---")
print(f"Typical DFNet accuracy on UNDEFENDED QUIC traces: >95%")
print(f"DFNet accuracy on WTF-PAD defended traces: {np.mean(fold_accuracies)*100:.1f}%")
reduction = (0.95 - np.mean(fold_accuracies)) / 0.95 * 100
if reduction > 0:
    print(f"Accuracy reduction from WTF-PAD: ~{reduction:.1f}%")
else:
    print(f"WTF-PAD did not reduce accuracy below typical baseline")

# Per-class report on all folds combined
print(f"\n--- Per-class Classification Report (all folds) ---")
target_names = [le.inverse_transform([i])[0].replace("https://", "") for i in range(n_classes)]
print(classification_report(all_y_true, all_y_pred, target_names=target_names, zero_division=0))
