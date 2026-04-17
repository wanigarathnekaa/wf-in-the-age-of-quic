"""Evaluate DFNet against different padding strategies applied to undefended traces.

Applies Constant, Adaptive, and Burst padding (from apply-adaptive-padding)
to the undefended traces at the same overhead level as WTF-PAD (10%), then
evaluates DFNet on each to show which feature dimensions matter most.

Usage:
    python evaluate_padding_strategies.py
    python evaluate_padding_strategies.py --overheads 5,10,20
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

# Add scripts dir so we can import padding strategies
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'scripts'))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 20

RESULTS_DIR = "results/comparative"
os.makedirs(RESULTS_DIR, exist_ok=True)


def discover_undefended_files(traces_dir):
    """Auto-detect undefended HDF5 files."""
    files = []
    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        if 'undefended' in f:
            files.append(os.path.join(traces_dir, f))
    return files


def load_traces_with_timestamps(file_list):
    """Load traces with both sizes and timestamps."""
    all_sizes = []
    all_timestamps = []
    all_urls = []
    for fpath in file_list:
        if not os.path.exists(fpath):
            continue
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                sizes = np.array(f['sizes'][i], dtype=np.float32)
                timestamps = np.array(f['timestamps'][i], dtype=np.float64)
                all_sizes.append(sizes)
                all_timestamps.append(timestamps)
                all_urls.append(url)
        print(f"  Loaded {len(labels_raw)} traces from {os.path.basename(fpath)}")
    print(f"  Total: {len(all_sizes)} traces, {len(set(all_urls))} URLs")
    return all_sizes, all_timestamps, all_urls


def remove_control_packets_with_timestamps(sizes_list, timestamps_list, urls,
                                            min_packet_size=175):
    """Remove control packets, keeping sizes and timestamps in sync."""
    filtered_sizes = []
    filtered_timestamps = []
    filtered_urls = []
    for sizes, timestamps, url in zip(sizes_list, timestamps_list, urls):
        mask = np.abs(sizes) >= min_packet_size
        fs = sizes[mask]
        ft = timestamps[mask] if len(timestamps) == len(sizes) else timestamps
        if len(fs) == 0:
            continue
        if not (np.any(fs > 0) and np.any(fs < 0)):
            continue
        filtered_sizes.append(fs)
        filtered_timestamps.append(ft[:len(fs)])  # Keep in sync
        filtered_urls.append(url)
    removed = len(sizes_list) - len(filtered_sizes)
    print(f"  Control packets removed: {len(sizes_list)} -> {len(filtered_sizes)} traces")
    return filtered_sizes, filtered_timestamps, filtered_urls


def filter_by_count(sizes_list, timestamps_list, urls, min_count):
    """Keep only URLs with at least min_count traces."""
    url_counts = Counter(urls)
    valid = {u for u, c in url_counts.items() if c >= min_count}
    fs, ft, fu = [], [], []
    for s, t, u in zip(sizes_list, timestamps_list, urls):
        if u in valid:
            fs.append(s)
            ft.append(t)
            fu.append(u)
    print(f"  Filtered to URLs with >= {min_count} traces: {len(valid)} URLs, {len(fs)} traces")
    return fs, ft, fu


# ---------------------------------------------------------------------------
# Padding Strategies (inline to avoid import issues)
# ---------------------------------------------------------------------------

class ConstantPadding:
    """Pad all packets to uniform size."""
    def __init__(self, overhead_pct, max_pkt=1500):
        self.overhead_pct = overhead_pct
        self.max_pkt = max_pkt

    def apply(self, sizes, timestamps, rng):
        if len(sizes) == 0:
            return sizes.astype(np.int32), timestamps
        abs_sizes = np.abs(sizes)
        signs = np.sign(sizes)
        original_volume = np.sum(abs_sizes)
        target_volume = original_volume * (1 + self.overhead_pct / 100)
        target_size = int(np.ceil(target_volume / len(sizes)))
        target_size = min(target_size, self.max_pkt)
        padded = np.maximum(abs_sizes, target_size).astype(np.int32)
        return (padded * signs).astype(np.float32), timestamps


class AdaptivePadding:
    """Size quantization (power-of-2) + dummy packet injection."""
    BOUNDARIES = np.array([64, 128, 256, 512, 1024, 1500], dtype=np.int32)

    def __init__(self, overhead_pct, max_pkt=1500):
        self.overhead_pct = overhead_pct
        self.max_pkt = max_pkt

    def apply(self, sizes, timestamps, rng):
        if len(sizes) == 0:
            return sizes.astype(np.int32), timestamps
        abs_sizes = np.abs(sizes)
        signs = np.sign(sizes)
        original_volume = float(np.sum(abs_sizes))
        total_budget = original_volume * self.overhead_pct / 100.0

        # Phase 1: quantize
        indices = np.searchsorted(self.BOUNDARIES, abs_sizes)
        indices = np.clip(indices, 0, len(self.BOUNDARIES) - 1)
        quantized = self.BOUNDARIES[indices].astype(np.float32)
        quantize_cost = float(np.sum(quantized)) - original_volume

        # Phase 2: inject dummies
        remaining = max(0.0, total_budget - quantize_cost)
        n_dummy = int(remaining / self.max_pkt)
        real_sizes = (quantized * signs).astype(np.float32)

        if n_dummy > 0:
            dummy_sizes = np.full(n_dummy, self.max_pkt, dtype=np.float32)
            dummy_dirs = rng.choice(np.array([-1, 1], dtype=np.float32), size=n_dummy)
            t_start, t_end = timestamps[0], timestamps[-1]
            if t_end > t_start:
                dummy_times = np.sort(rng.uniform(t_start, t_end, n_dummy))
            else:
                dummy_times = np.full(n_dummy, t_start)
            all_sizes = np.concatenate([real_sizes, dummy_sizes * dummy_dirs])
            all_times = np.concatenate([timestamps, dummy_times])
            order = np.argsort(all_times, kind='stable')
            return all_sizes[order], all_times[order]

        return real_sizes, timestamps


class BurstPadding:
    """Burst-aware padding with targeted dummy injection."""
    def __init__(self, overhead_pct, max_pkt=1500, burst_window_ms=100,
                 burst_threshold=5):
        self.overhead_pct = overhead_pct
        self.max_pkt = max_pkt
        self.burst_window_ms = burst_window_ms
        self.burst_threshold = burst_threshold

    def _detect_bursts(self, timestamps):
        bursts = []
        i, n = 0, len(timestamps)
        window_s = self.burst_window_ms / 1000.0
        while i < n:
            j = i
            while j < n and timestamps[j] < timestamps[i] + window_s:
                j += 1
            if j - i >= self.burst_threshold:
                bursts.append((i, j))
                i = j
            else:
                i += 1
        return bursts

    def apply(self, sizes, timestamps, rng):
        if len(sizes) == 0:
            return sizes.astype(np.int32), timestamps
        abs_sizes = np.abs(sizes)
        signs = np.sign(sizes)
        original_volume = float(np.sum(abs_sizes))
        total_budget = original_volume * self.overhead_pct / 100.0
        padded = abs_sizes.copy()

        bursts = self._detect_bursts(timestamps)

        # Phase 1: pad burst packets (60% budget)
        burst_budget = total_budget * 0.6
        if bursts:
            full_cost = sum(np.sum(self.max_pkt - abs_sizes[s:e]) for s, e in bursts)
            if full_cost > 0:
                scale = min(1.0, burst_budget / full_cost)
                for s, e in bursts:
                    target = abs_sizes[s:e] + (self.max_pkt - abs_sizes[s:e]) * scale
                    padded[s:e] = np.minimum(target, self.max_pkt)

        real_sizes = (padded * signs).astype(np.float32)

        # Phase 2: inject dummies near bursts (40% budget)
        dummy_budget = total_budget * 0.4
        n_dummy = int(dummy_budget / self.max_pkt)

        if n_dummy > 0 and bursts:
            dummy_sizes = np.full(n_dummy, self.max_pkt, dtype=np.float32)
            dummy_dirs = rng.choice(np.array([-1, 1], dtype=np.float32), size=n_dummy)
            boundary_times = []
            for s, e in bursts:
                boundary_times.append(timestamps[s])
                boundary_times.append(timestamps[min(e - 1, len(timestamps) - 1)])
            boundary_times = np.array(boundary_times)
            base = rng.choice(boundary_times, size=n_dummy, replace=True)
            jitter = rng.uniform(-0.05, 0.05, size=n_dummy)
            dummy_times = np.clip(base + jitter, timestamps[0], timestamps[-1])
            all_sizes = np.concatenate([real_sizes, dummy_sizes * dummy_dirs])
            all_times = np.concatenate([timestamps, dummy_times])
            order = np.argsort(all_times, kind='stable')
            return all_sizes[order], all_times[order]
        elif n_dummy > 0:
            # No bursts — scatter dummies uniformly
            dummy_sizes = np.full(n_dummy, self.max_pkt, dtype=np.float32)
            dummy_dirs = rng.choice(np.array([-1, 1], dtype=np.float32), size=n_dummy)
            t_start, t_end = timestamps[0], timestamps[-1]
            dummy_times = np.sort(rng.uniform(t_start, t_end, n_dummy)) if t_end > t_start else np.full(n_dummy, t_start)
            all_sizes = np.concatenate([real_sizes, dummy_sizes * dummy_dirs])
            all_times = np.concatenate([timestamps, dummy_times])
            order = np.argsort(all_times, kind='stable')
            return all_sizes[order], all_times[order]

        return real_sizes, timestamps


STRATEGIES = {
    "Constant": ConstantPadding,
    "Adaptive": AdaptivePadding,
    "Burst": BurstPadding,
}


def apply_padding_to_dataset(sizes_list, timestamps_list, strategy_cls,
                              overhead_pct):
    """Apply a padding strategy to all traces."""
    padded_sizes = []
    strategy = strategy_cls(overhead_pct)
    for i, (sizes, timestamps) in enumerate(zip(sizes_list, timestamps_list)):
        rng = np.random.RandomState(seed=i * 1000 + int(overhead_pct))
        ps, _ = strategy.apply(sizes, timestamps, rng)
        padded_sizes.append(ps)
    return padded_sizes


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


def evaluate_dfnet(raw_traces, y, n_classes, label=""):
    """Run 5-fold CV with DFNet."""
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


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overheads", type=str, default="10",
                        help="Comma-separated overhead percentages (default: 10)")
    args = parser.parse_args()

    overheads = [float(o) for o in args.overheads.split(",")]
    np.random.seed(SEED)

    print("=" * 70)
    print("PADDING STRATEGY EVALUATION — DFNet")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Strategies: No Defense, Constant, Adaptive, Burst")
    print(f"Overhead levels: {overheads}%")
    print()

    # Load undefended traces
    undef_files = discover_undefended_files(TRACES_DIR)
    print(f"Loading {len(undef_files)} undefended trace files:")
    sizes_raw, timestamps_raw, urls_raw = load_traces_with_timestamps(undef_files)

    # Remove control packets
    print("\nRemoving control packets...")
    sizes_raw, timestamps_raw, urls_raw = remove_control_packets_with_timestamps(
        sizes_raw, timestamps_raw, urls_raw, MIN_PACKET_SIZE)

    # Filter URLs
    print(f"Filtering URLs with >= {MIN_TRACES_PER_URL} traces...")
    sizes_raw, timestamps_raw, urls_raw = filter_by_count(
        sizes_raw, timestamps_raw, urls_raw, MIN_TRACES_PER_URL)

    # Encode labels
    le = LabelEncoder()
    le.fit(sorted(set(urls_raw)))
    n_classes = len(le.classes_)
    y = le.transform(urls_raw)
    print(f"\nDataset: {len(urls_raw)} traces, {n_classes} classes, "
          f"~{len(urls_raw)//n_classes} traces/class\n")

    all_results = {}

    # --- Baseline: No defense ---
    print("=" * 70)
    print("STRATEGY: No Defense (Baseline)")
    print("=" * 70)
    baseline_metrics = evaluate_dfnet(sizes_raw, y, n_classes, label="NoDefense")
    baseline_acc = np.mean(baseline_metrics['accuracy'])
    baseline_std = np.std(baseline_metrics['accuracy'])
    print(f"\n  Accuracy: {baseline_acc:.4f} +/- {baseline_std:.4f}")
    print(f"  F1: {np.mean(baseline_metrics['f1']):.4f}")

    all_results["No Defense"] = {
        "overhead_pct": 0,
        "accuracy": float(baseline_acc),
        "accuracy_std": float(baseline_std),
        "precision": float(np.mean(baseline_metrics['precision'])),
        "recall": float(np.mean(baseline_metrics['recall'])),
        "f1": float(np.mean(baseline_metrics['f1'])),
        "fold_accuracies": [float(a) for a in baseline_metrics['accuracy']],
    }

    # --- Apply each padding strategy at each overhead level ---
    for overhead in overheads:
        for strategy_name, strategy_cls in STRATEGIES.items():
            print(f"\n{'='*70}")
            print(f"STRATEGY: {strategy_name} Padding @ {overhead}% overhead")
            print(f"{'='*70}")

            # Apply padding
            print(f"  Applying {strategy_name} padding...")
            padded_sizes = apply_padding_to_dataset(
                sizes_raw, timestamps_raw, strategy_cls, overhead)

            # Stats
            orig_packets = sum(len(s) for s in sizes_raw)
            padded_packets = sum(len(s) for s in padded_sizes)
            orig_bytes = sum(np.sum(np.abs(s)) for s in sizes_raw)
            padded_bytes = sum(np.sum(np.abs(s)) for s in padded_sizes)
            actual_overhead = (padded_bytes - orig_bytes) / orig_bytes * 100

            print(f"  Packets: {orig_packets} -> {padded_packets} "
                  f"({padded_packets - orig_packets:+d} dummies)")
            print(f"  Bytes: {orig_bytes:.0f} -> {padded_bytes:.0f} "
                  f"(actual overhead: {actual_overhead:.1f}%)")

            # Evaluate
            metrics = evaluate_dfnet(padded_sizes, y, n_classes,
                                      label=f"{strategy_name}-{overhead}%")
            acc = np.mean(metrics['accuracy'])
            acc_std = np.std(metrics['accuracy'])
            reduction = (baseline_acc - acc) / baseline_acc * 100

            print(f"\n  Accuracy: {acc:.4f} +/- {acc_std:.4f}")
            print(f"  F1: {np.mean(metrics['f1']):.4f}")
            print(f"  Reduction from baseline: {reduction:.1f}%")

            key = f"{strategy_name} @ {overhead}%"
            all_results[key] = {
                "strategy": strategy_name,
                "overhead_pct": overhead,
                "actual_overhead_pct": float(actual_overhead),
                "dummy_packets_added": int(padded_packets - orig_packets),
                "accuracy": float(acc),
                "accuracy_std": float(acc_std),
                "precision": float(np.mean(metrics['precision'])),
                "recall": float(np.mean(metrics['recall'])),
                "f1": float(np.mean(metrics['f1'])),
                "fold_accuracies": [float(a) for a in metrics['accuracy']],
                "reduction_from_baseline_pct": float(reduction),
            }

    # --- Summary ---
    print(f"\n\n{'='*70}")
    print("SUMMARY: DFNet Accuracy Under Different Padding Strategies")
    print(f"{'='*70}")
    print(f"Dataset: {n_classes} websites, ~{len(urls_raw)//n_classes} traces/site")
    print(f"Evaluation: {N_SPLITS}-fold stratified CV\n")

    header = f"{'Strategy':<28} {'Overhead':>10} {'Accuracy':>14} {'F1':>8} {'Reduction':>12}"
    print(header)
    print("-" * len(header))
    for name, r in all_results.items():
        oh = f"{r['overhead_pct']:.0f}%" if r['overhead_pct'] > 0 else "0%"
        red = f"{r.get('reduction_from_baseline_pct', 0):.1f}%" if r.get('reduction_from_baseline_pct', 0) != 0 else "-"
        print(f"{name:<28} {oh:>10} {r['accuracy']:.4f}+/-{r['accuracy_std']:.4f} "
              f"{r['f1']:.4f} {red:>12}")

    # --- Save ---
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "n_classes": n_classes,
            "total_traces": len(urls_raw),
            "traces_per_class": len(urls_raw) // n_classes,
            "n_splits": N_SPLITS,
            "seed": SEED,
            "min_packet_size": MIN_PACKET_SIZE,
            "overheads": overheads,
        },
        "results": all_results,
    }

    out_path = os.path.join(RESULTS_DIR, "padding-strategy-results.json")
    with open(out_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {out_path}")
