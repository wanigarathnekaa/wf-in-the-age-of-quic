"""Focused evaluation: Undefended vs WTF-PAD 75%+Burst only.

Quick comparison — skips WTF-PAD 10% and post-processing strategies.
Those results are already available from the previous reliable evaluation.
"""

import os, sys, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import h5py

# Config
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 20

RESULTS_DIR = "results/comparative"
FIGURES_DIR = "results/comparative/figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
np.random.seed(SEED)


def load_traces(file_list, label):
    all_sizes, all_urls = [], []
    for fpath in file_list:
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                sizes = np.array(f['sizes'][i], dtype=np.float32)
                all_sizes.append(sizes)
                all_urls.append(url)
        print(f"  {os.path.basename(fpath)}: {len(labels_raw)} traces", flush=True)
    counts = Counter(all_urls)
    print(f"  Total {label}: {len(all_sizes)} traces, {len(counts)} URLs", flush=True)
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
    print(f"  After filtering: {len(sizes_list)} -> {len(fs)} traces", flush=True)
    return fs, fu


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

        print(f"  [{label}] Fold {fold+1}: Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}", flush=True)
        del model
        tf.keras.backend.clear_session()

    return fold_metrics


# ===========================================================================
if __name__ == "__main__":
    print("=" * 70, flush=True)
    print("FOCUSED EVALUATION: Undefended vs WTF-PAD 75%+Burst", flush=True)
    print("=" * 70, flush=True)
    print(f"Timestamp: {datetime.now().isoformat()}\n", flush=True)

    # Discover files
    undef_files, w75_files = [], []
    for f in sorted(os.listdir(TRACES_DIR)):
        if not f.endswith('.hdf'):
            continue
        path = os.path.join(TRACES_DIR, f)
        if f.startswith('wtfpad75-run'):
            w75_files.append(path)
        elif 'undefended' in f:
            undef_files.append(path)

    print(f"Found {len(undef_files)} undefended, {len(w75_files)} WTF-PAD 75% files\n", flush=True)

    # Load
    print("Loading undefended:", flush=True)
    u_sizes, u_urls = load_traces(undef_files, "undefended")
    print("\nLoading WTF-PAD 75%+Burst:", flush=True)
    w_sizes, w_urls = load_traces(w75_files, "wtfpad75")

    # Remove control packets
    print("\nRemoving control packets...", flush=True)
    u_sizes, u_urls = remove_control_packets(u_sizes, u_urls, MIN_PACKET_SIZE)
    w_sizes, w_urls = remove_control_packets(w_sizes, w_urls, MIN_PACKET_SIZE)

    # Common URLs
    u_counts, w_counts = Counter(u_urls), Counter(w_urls)
    common = sorted([u for u in set(u_counts) & set(w_counts)
                     if u_counts[u] >= MIN_TRACES_PER_URL and w_counts[u] >= MIN_TRACES_PER_URL])
    valid = set(common)

    u_sizes = [s for s, u in zip(u_sizes, u_urls) if u in valid]
    u_urls_f = [u for u in u_urls if u in valid]
    w_sizes = [s for s, u in zip(w_sizes, w_urls) if u in valid]
    w_urls_f = [u for u in w_urls if u in valid]

    le = LabelEncoder()
    le.fit(common)
    n_classes = len(le.classes_)
    y_u = le.transform(u_urls_f)
    y_w = le.transform(w_urls_f)

    uc = Counter(u_urls_f)
    wc = Counter(w_urls_f)
    print(f"\nCommon URLs: {n_classes}", flush=True)
    print(f"Undefended:     {len(u_sizes)} traces, ~{len(u_sizes)//n_classes}/class "
          f"(range: {min(uc.values())}-{max(uc.values())})", flush=True)
    print(f"WTF-PAD 75%:    {len(w_sizes)} traces, ~{len(w_sizes)//n_classes}/class "
          f"(range: {min(wc.values())}-{max(wc.values())})", flush=True)

    # Evaluate undefended
    print(f"\n{'='*70}", flush=True)
    print("1. Undefended Baseline", flush=True)
    print(f"{'='*70}", flush=True)
    u_metrics = evaluate_dfnet(u_sizes, y_u, n_classes, "Undefended")
    u_acc = np.mean(u_metrics['accuracy'])
    u_std = np.std(u_metrics['accuracy'])
    print(f"\n  => Accuracy: {u_acc:.4f} +/- {u_std:.4f}", flush=True)

    # Evaluate WTF-PAD 75%
    print(f"\n{'='*70}", flush=True)
    print("2. WTF-PAD 75% + Burst Defended", flush=True)
    print(f"{'='*70}", flush=True)
    w_metrics = evaluate_dfnet(w_sizes, y_w, n_classes, "WTF-PAD 75%")
    w_acc = np.mean(w_metrics['accuracy'])
    w_std = np.std(w_metrics['accuracy'])
    reduction = (u_acc - w_acc) / u_acc * 100
    _, p_value = stats.ttest_ind(u_metrics['accuracy'], w_metrics['accuracy'])
    print(f"\n  => Accuracy: {w_acc:.4f} +/- {w_std:.4f}", flush=True)
    print(f"  => Reduction: {reduction:.1f}%  (p = {p_value:.4f})", flush=True)

    # Summary
    print(f"\n\n{'='*70}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'Condition':<25} {'Accuracy':>16} {'Reduction':>10} {'p-value':>10}", flush=True)
    print("-" * 65, flush=True)
    print(f"{'Undefended':<25} {u_acc*100:5.1f}% +/- {u_std*100:4.1f}% {'—':>10} {'—':>10}", flush=True)
    sig = " ***" if p_value < 0.001 else " **" if p_value < 0.01 else " *" if p_value < 0.05 else ""
    print(f"{'WTF-PAD 75%+Burst':<25} {w_acc*100:5.1f}% +/- {w_std*100:4.1f}% "
          f"{reduction:9.1f}% {p_value:9.4f}{sig}", flush=True)

    # Save JSON
    results = {
        "timestamp": datetime.now().isoformat(),
        "description": "Focused evaluation: Undefended vs WTF-PAD 75%+Burst",
        "n_classes": n_classes,
        "undefended": {
            "n_runs": len(undef_files), "n_traces": len(u_sizes),
            "accuracy": float(u_acc), "accuracy_std": float(u_std),
            "precision": float(np.mean(u_metrics['precision'])),
            "recall": float(np.mean(u_metrics['recall'])),
            "f1": float(np.mean(u_metrics['f1'])),
            "fold_accuracies": [float(a) for a in u_metrics['accuracy']],
        },
        "wtfpad75_burst": {
            "n_runs": len(w75_files), "n_traces": len(w_sizes),
            "accuracy": float(w_acc), "accuracy_std": float(w_std),
            "precision": float(np.mean(w_metrics['precision'])),
            "recall": float(np.mean(w_metrics['recall'])),
            "f1": float(np.mean(w_metrics['f1'])),
            "fold_accuracies": [float(a) for a in w_metrics['accuracy']],
            "reduction_pct": float(reduction),
            "p_value": float(p_value),
            "defense": {"max_overhead_pct": 75, "histogram_ms": [5, 10, 25, 50],
                         "initial_burst": 50, "idle_burst": 10},
        },
    }

    json_path = os.path.join(RESULTS_DIR, "wtfpad75-results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {json_path}", flush=True)

    # Quick figure
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([f'Undefended\n({len(undef_files)} runs)', f'WTF-PAD 75%+Burst\n({len(w75_files)} runs)'],
                  [u_acc*100, w_acc*100], yerr=[u_std*100, w_std*100],
                  color=['#e74c3c', '#27ae60'], capsize=8, alpha=0.85,
                  edgecolor='black', linewidth=0.5, width=0.5)
    for bar, acc in zip(bars, [u_acc*100, w_acc*100]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1.5,
                f'{acc:.1f}%', ha='center', fontsize=14, fontweight='bold')
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=14)
    ax.set_title(f'WTF-PAD 75%+Burst Defense Effect\n'
                 f'Reduction: {reduction:.1f}% (p={p_value:.4f})',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(max(0, w_acc*100 - 20), 101)
    ax.axhline(y=u_acc*100, color='red', linestyle='--', alpha=0.3)
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, 'fig_wtfpad75_comparison.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {p}", flush=True)
    print("\nDone.", flush=True)
