"""Adversarial constraint evaluation — How many traces does an attacker need?

Simulates adversaries with different data budgets:
  - Weak adversary:     10-20 training traces per website
  - Moderate adversary: 30-40 training traces per website
  - Strong adversary:   60-80 training traces per website

For each budget, the adversary trains DFNet on exactly N traces per site
and attempts to classify UNSEEN test traces. This answers:
  "Given N training traces, how accurately can an adversary fingerprint
   undefended vs WTF-PAD defended QUIC traffic?"

Multiple random train/test splits for stability. NO cross-validation —
this mimics real adversarial conditions.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support)
import h5py

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRACES_DIR = "../fetch-any-quic/results/traces"
FIXED_LENGTH = 5000
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 20
N_REPETITIONS = 5  # Multiple random splits for stability

RESULTS_DIR = "results/comparative"
FIGURES_DIR = "results/comparative/figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Data loading (reused from evaluate_reliable.py)
# ---------------------------------------------------------------------------

def discover_files(traces_dir):
    undefended, defended, wtfpad75 = [], [], []
    for f in sorted(os.listdir(traces_dir)):
        if not f.endswith('.hdf'):
            continue
        path = os.path.join(traces_dir, f)
        if f.startswith('wtfpad75-run'):
            wtfpad75.append(path)
        elif 'undefended' in f:
            undefended.append(path)
        elif f == 'monitored-traces.hdf' or (f.startswith('defended') and 'undefended' not in f):
            defended.append(path)
    return undefended, defended, wtfpad75


def load_traces(file_list, label):
    all_sizes, all_urls = [], []
    for fpath in file_list:
        if not os.path.exists(fpath):
            continue
        with h5py.File(fpath, 'r') as f:
            labels_raw = f['labels'][:]
            for i in range(len(labels_raw)):
                url = labels_raw[i][0].decode()
                sizes = np.array(f['sizes'][i], dtype=np.float32)
                all_sizes.append(sizes)
                all_urls.append(url)
        print(f"  {os.path.basename(fpath)}: {len(labels_raw)} traces")
    print(f"  Total {label}: {len(all_sizes)} traces, {len(set(all_urls))} URLs")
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
    print(f"  Control packets: {len(sizes_list)} -> {len(fs)} traces")
    return fs, fu


def filter_to_common(*datasets, min_count=20):
    """Keep URLs present in ALL datasets with >= min_count traces in each.

    Args:
        *datasets: tuples of (sizes, urls, label)
        min_count: minimum traces per URL
    Returns:
        list of filtered (sizes, urls) tuples + common_urls list
    """
    all_counts = [Counter(urls) for sizes, urls, label in datasets]

    common = None
    for counts in all_counts:
        qualified = {u for u, c in counts.items() if c >= min_count}
        common = qualified if common is None else common & qualified
    common = sorted(common)
    valid = set(common)

    result = []
    print(f"  Common URLs with >= {min_count} traces in all {len(datasets)} datasets: {len(common)}")
    for sizes, urls, label in datasets:
        fs, fu = zip(*[(s, u) for s, u in zip(sizes, urls) if u in valid]) if sizes else ([], [])
        fs, fu = list(fs), list(fu)
        result.append((fs, fu))
        print(f"  {label}: {len(fs)} traces")

    return *result, common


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


def train_and_evaluate(train_traces, train_labels, test_traces, test_labels,
                       n_classes, seed, label=""):
    """Train DFNet on train set, evaluate on test set. Single run."""
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping

    # Prepare fixed-length input
    def prepare_X(traces):
        X = np.zeros((len(traces), FIXED_LENGTH), dtype=np.float32)
        for i, t in enumerate(traces):
            ln = min(len(t), FIXED_LENGTH)
            X[i, :ln] = t[:ln]
        return X.reshape((len(traces), FIXED_LENGTH, 1))

    X_train = prepare_X(train_traces)
    X_test = prepare_X(test_traces)
    y_train_cat = to_categorical(train_labels, n_classes)

    tf.random.set_seed(seed)
    model = build_dfnet(X_train.shape[1:], n_classes)

    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train_cat, epochs=30, batch_size=32,
              validation_split=0.15, callbacks=[es], verbose=0)

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(test_labels, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        test_labels, y_pred, average='macro', zero_division=0)

    print(f"    [{label}] Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  "
          f"(train={len(train_traces)}, test={len(test_traces)})")

    del model
    tf.keras.backend.clear_session()
    return acc, prec, rec, f1


def adversarial_eval(sizes, urls, n_train_per_url, le, n_classes, dataset_label):
    """Run adversarial evaluation with given training budget.

    Samples exactly n_train_per_url traces per URL for training,
    uses ALL remaining traces for testing.
    Repeats N_REPETITIONS times with different random seeds.
    """
    # Build per-URL index
    url_indices = {}
    for i, u in enumerate(urls):
        url_indices.setdefault(u, []).append(i)

    # Check which URLs have enough traces
    valid_urls = [u for u in url_indices if len(url_indices[u]) >= n_train_per_url + 5]
    excluded = len(url_indices) - len(valid_urls)
    if len(valid_urls) < 10:
        print(f"  SKIP: Only {len(valid_urls)} URLs have >= {n_train_per_url}+5 traces")
        return None
    print(f"  Using {len(valid_urls)}/{len(url_indices)} URLs "
          f"(excluded {excluded} with < {n_train_per_url}+5 traces)")

    # Re-encode labels for only the valid URLs at this budget
    # (avoids having unused output neurons that waste model capacity)
    budget_le = LabelEncoder()
    budget_le.fit(sorted(valid_urls))
    budget_n_classes = len(budget_le.classes_)

    results = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}

    for rep in range(N_REPETITIONS):
        rng = np.random.RandomState(SEED + rep * 100)

        train_traces, train_labels = [], []
        test_traces, test_labels = [], []

        for url in sorted(valid_urls):
            indices = list(url_indices[url])
            rng.shuffle(indices)

            train_idx = indices[:n_train_per_url]
            test_idx = indices[n_train_per_url:]

            label_id = budget_le.transform([url])[0]
            for i in train_idx:
                train_traces.append(sizes[i])
                train_labels.append(label_id)
            for i in test_idx:
                test_traces.append(sizes[i])
                test_labels.append(label_id)

        train_labels = np.array(train_labels)
        test_labels = np.array(test_labels)

        # Shuffle training data — critical! Without this, validation_split
        # takes the last 15% which would only contain the last few classes
        # (since we iterate URLs in sorted order above), causing EarlyStopping
        # to make bad decisions and produce wildly inconsistent results.
        shuffle_idx = rng.permutation(len(train_labels))
        train_traces = [train_traces[i] for i in shuffle_idx]
        train_labels = train_labels[shuffle_idx]

        acc, prec, rec, f1 = train_and_evaluate(
            train_traces, train_labels, test_traces, test_labels,
            budget_n_classes, SEED + rep,
            label=f"{dataset_label}-{n_train_per_url}t-rep{rep+1}")

        results['accuracy'].append(acc)
        results['precision'].append(prec)
        results['recall'].append(rec)
        results['f1'].append(f1)

    return {
        'accuracy': float(np.mean(results['accuracy'])),
        'accuracy_std': float(np.std(results['accuracy'])),
        'precision': float(np.mean(results['precision'])),
        'recall': float(np.mean(results['recall'])),
        'f1': float(np.mean(results['f1'])),
        'n_urls': len(valid_urls),
        'n_train': n_train_per_url * len(valid_urls),
        'n_test_avg': int(np.mean([len(url_indices[u]) - n_train_per_url for u in valid_urls])) * len(valid_urls),
        'repetition_accuracies': [float(a) for a in results['accuracy']],
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_figures(all_dataset_results, budgets, figures_dir):
    """Generate adversarial evaluation figures.

    all_dataset_results: dict of {label: {budget: result_dict}}
    """
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif',
                         'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 300})

    colors = {'Undefended': '#e74c3c', 'WTF-PAD 10%': '#2ecc71', 'WTF-PAD 75%+Burst': '#27ae60'}
    markers = {'Undefended': 'o', 'WTF-PAD 10%': 's', 'WTF-PAD 75%+Burst': 'D'}

    # --- Figure 1: Adversary accuracy vs training budget (all conditions) ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, results in all_dataset_results.items():
        bs = sorted(results.keys())
        accs = [results[b]['accuracy'] * 100 for b in bs]
        stds = [results[b]['accuracy_std'] * 100 for b in bs]
        ax.errorbar(bs, accs, yerr=stds,
                    fmt=f'{markers.get(label, "o")}-',
                    color=colors.get(label, '#3498db'),
                    linewidth=2.5, markersize=10, capsize=5,
                    label=label, zorder=5)

    ax.set_xlabel('Adversary Training Budget (traces per website)', fontsize=14)
    ax.set_ylabel('DFNet Classification Accuracy (%)', fontsize=14)
    ax.set_title('Adversary Capability vs Training Data Budget\nAcross Defense Configurations',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_ylim(0, 105)
    ax.axhline(y=100/47, color='gray', linestyle=':', alpha=0.5)

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_adversary_budget.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # --- Figure 2: Defense effectiveness at each budget ---
    undef_results = all_dataset_results.get('Undefended', {})
    defense_labels = [l for l in all_dataset_results if l != 'Undefended']

    if undef_results and defense_labels:
        # Find budgets common to undefended and at least one defense
        all_common = sorted(set(undef_results.keys()))

        fig, ax = plt.subplots(figsize=(10, 6))
        n_defenses = len(defense_labels)
        bar_width = 6 / (n_defenses + 0.5)

        for idx, def_label in enumerate(defense_labels):
            def_res = all_dataset_results[def_label]
            common_bs = sorted([b for b in all_common if b in def_res])
            abs_drops = [undef_results[b]['accuracy'] * 100 - def_res[b]['accuracy'] * 100
                         for b in common_bs]

            offset = (idx - (n_defenses - 1) / 2) * bar_width
            bars = ax.bar([b + offset for b in common_bs], abs_drops, width=bar_width,
                          color=colors.get(def_label, '#3498db'), alpha=0.85,
                          edgecolor='black', linewidth=0.5, label=def_label)

            for bar, drop in zip(bars, abs_drops):
                ax.text(bar.get_x() + bar.get_width()/2.,
                        max(drop + 0.5, 0.5),
                        f'{drop:.1f}pp',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xlabel('Adversary Training Budget (traces per website)', fontsize=14)
        ax.set_ylabel('Accuracy Drop (percentage points)', fontsize=14)
        ax.set_title('Defense Effectiveness by Adversary Strength\n(Accuracy drop vs undefended baseline)',
                     fontsize=14, fontweight='bold')
        ax.axhline(y=0, color='black', linewidth=0.8)
        ax.legend(fontsize=11)

        plt.tight_layout()
        p = os.path.join(figures_dir, 'fig_adversary_defense_effect.png')
        plt.savefig(p, dpi=300, bbox_inches='tight')
        plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()
        print(f"  Saved: {p}")

    # --- Figure 3: Combined overview ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for label, results in all_dataset_results.items():
        bs = sorted(results.keys())
        accs = [results[b]['accuracy'] * 100 for b in bs]
        stds = [results[b]['accuracy_std'] * 100 for b in bs]
        ax1.errorbar(bs, accs, yerr=stds,
                     fmt=f'{markers.get(label, "o")}-',
                     color=colors.get(label, '#3498db'),
                     linewidth=2.5, markersize=8, capsize=4,
                     label=label)

    ax1.set_xlabel('Training traces per website', fontsize=13)
    ax1.set_ylabel('DFNet Accuracy (%)', fontsize=13)
    ax1.set_title('Adversary Accuracy', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.set_ylim(0, 105)

    # Right: grouped bar chart at common budgets
    if undef_results and defense_labels:
        # Use budgets where all datasets have data
        all_labels = list(all_dataset_results.keys())
        common_bs = sorted(set.intersection(*[set(all_dataset_results[l].keys()) for l in all_labels]))

        if common_bs:
            x = np.arange(len(common_bs))
            n = len(all_labels)
            w = 0.8 / n
            for i, label in enumerate(all_labels):
                vals = [all_dataset_results[label][b]['accuracy'] * 100 for b in common_bs]
                ax2.bar(x + (i - n/2 + 0.5) * w, vals, w,
                        label=label, color=colors.get(label, '#3498db'), alpha=0.85)

            ax2.set_xticks(x)
            ax2.set_xticklabels([str(b) for b in common_bs])
            ax2.set_xlabel('Training traces per website', fontsize=13)
            ax2.set_ylabel('DFNet Accuracy (%)', fontsize=13)
            ax2.set_title('Side-by-Side Comparison', fontsize=13, fontweight='bold')
            ax2.legend(fontsize=10)
            ax2.set_ylim(0, 105)

    plt.tight_layout()
    p = os.path.join(figures_dir, 'fig_adversary_overview.png')
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.savefig(p.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    np.random.seed(SEED)

    print("=" * 70)
    print("ADVERSARIAL CONSTRAINT EVALUATION")
    print("How many traces does an attacker need to fingerprint QUIC traffic?")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Repetitions per budget: {N_REPETITIONS}\n")

    # Load data
    undef_files, def_files, wtfpad75_files = discover_files(TRACES_DIR)
    has_wtfpad75 = len(wtfpad75_files) > 0
    print(f"Found {len(undef_files)} undefended, {len(def_files)} defended (10%), "
          f"{len(wtfpad75_files)} WTF-PAD 75% files\n")

    print("Loading undefended:")
    u_sizes, u_urls = load_traces(undef_files, "undefended")
    print("\nRemoving control packets...")
    u_sizes, u_urls = remove_control_packets(u_sizes, u_urls, MIN_PACKET_SIZE)

    print("\nLoading WTF-PAD 10% defended:")
    d_sizes, d_urls = load_traces(def_files, "defended-10%")
    print("\nRemoving control packets...")
    d_sizes, d_urls = remove_control_packets(d_sizes, d_urls, MIN_PACKET_SIZE)

    if has_wtfpad75:
        print("\nLoading WTF-PAD 75%+burst defended:")
        w75_sizes, w75_urls = load_traces(wtfpad75_files, "wtfpad75")
        print("\nRemoving control packets...")
        w75_sizes, w75_urls = remove_control_packets(w75_sizes, w75_urls, MIN_PACKET_SIZE)

    # Filter to common URLs
    print("\nFiltering to common URLs...")
    if has_wtfpad75:
        (u_sizes, u_urls), (d_sizes, d_urls), (w75_sizes, w75_urls), common_urls = \
            filter_to_common(
                (u_sizes, u_urls, "Undefended"),
                (d_sizes, d_urls, "WTF-PAD 10%"),
                (w75_sizes, w75_urls, "WTF-PAD 75%+Burst"),
                min_count=MIN_TRACES_PER_URL)
    else:
        (u_sizes, u_urls), (d_sizes, d_urls), common_urls = \
            filter_to_common(
                (u_sizes, u_urls, "Undefended"),
                (d_sizes, d_urls, "WTF-PAD 10%"),
                min_count=MIN_TRACES_PER_URL)

    le = LabelEncoder()
    le.fit(common_urls)
    n_classes = len(le.classes_)

    # Print dataset stats
    datasets_info = [("Undefended", u_sizes, u_urls), ("WTF-PAD 10%", d_sizes, d_urls)]
    if has_wtfpad75:
        datasets_info.append(("WTF-PAD 75%+Burst", w75_sizes, w75_urls))

    print(f"\nCommon URLs: {n_classes}")
    for label, sizes, urls in datasets_info:
        counts = Counter(urls)
        print(f"{label:20s}: {len(sizes)} traces "
              f"(per-URL: {min(counts.values())}-{max(counts.values())}, "
              f"mean={np.mean(list(counts.values())):.0f})")

    # Define budgets for each condition
    undef_budgets = [10, 20, 30, 40, 60, 80]
    def10_budgets = [10, 20, 30, 40, 60]
    w75_budgets = [10, 20, 30, 40] if has_wtfpad75 else []

    all_budgets = sorted(set(undef_budgets + def10_budgets + w75_budgets))

    # --- Evaluate all conditions ---
    eval_configs = [
        ("Undefended", u_sizes, u_urls, undef_budgets),
        ("WTF-PAD 10%", d_sizes, d_urls, def10_budgets),
    ]
    if has_wtfpad75:
        eval_configs.append(("WTF-PAD 75%+Burst", w75_sizes, w75_urls, w75_budgets))

    all_dataset_results = {}
    for ds_label, sizes, urls, budgets in eval_configs:
        ds_results = {}
        for budget in budgets:
            print(f"\n{'='*70}")
            print(f"ADVERSARY BUDGET: {budget} traces/URL — {ds_label}")
            print(f"{'='*70}")
            result = adversarial_eval(sizes, urls, budget, le, n_classes, ds_label)
            if result:
                ds_results[budget] = result
                print(f"  => Accuracy: {result['accuracy']*100:.1f}% +/- {result['accuracy_std']*100:.1f}%")
        all_dataset_results[ds_label] = ds_results

    # --- Summary ---
    print(f"\n\n{'='*70}")
    print("SUMMARY: Adversary Capability Under Different Constraints")
    print(f"{'='*70}")
    print(f"Websites: {n_classes} | Repetitions: {N_REPETITIONS}\n")

    # Print header with all conditions
    cond_labels = list(all_dataset_results.keys())
    header = f"{'Budget':>8}"
    for cl in cond_labels:
        header += f" {cl:>20s}"
    print(header)
    print("-" * len(header))

    for b in all_budgets:
        row = f"{b:>8}"
        for cl in cond_labels:
            r = all_dataset_results[cl].get(b)
            if r:
                row += f" {r['accuracy']*100:5.1f}%+/-{r['accuracy_std']*100:4.1f}%"
            else:
                row += f" {'—':>20s}"
        print(row)

    # Defense effect comparison
    undef_results = all_dataset_results.get('Undefended', {})
    print(f"\nDefense Effect (accuracy drop from undefended):")
    for def_label in cond_labels[1:]:
        def_res = all_dataset_results[def_label]
        common = sorted([b for b in undef_results if b in def_res])
        for b in common:
            u_acc = undef_results[b]['accuracy']
            d_acc = def_res[b]['accuracy']
            drop = (u_acc - d_acc) * 100
            print(f"  Budget {b:>3}, {def_label}: {drop:+.1f}pp")

    # --- Save JSON ---
    json_out = {
        "timestamp": datetime.now().isoformat(),
        "description": "Adversarial constraint evaluation: DFNet accuracy at different training budgets",
        "methodology": {
            "approach": "Fixed training budget per URL, remaining traces as test set",
            "model": "DFNet (Sirinam et al., 2018)",
            "repetitions": N_REPETITIONS,
            "note": "NO cross-validation. Simulates real adversary who collects N training traces per site.",
        },
        "datasets": {
            "n_classes": n_classes,
            "undefended_total": len(u_sizes),
            "defended_10pct_total": len(d_sizes),
            **({"defended_75pct_total": len(w75_sizes)} if has_wtfpad75 else {}),
        },
    }

    for ds_label, ds_results in all_dataset_results.items():
        key = ds_label.lower().replace(' ', '_').replace('%', 'pct').replace('+', '_')
        json_out[f"{key}_results"] = {str(k): v for k, v in ds_results.items()}

    # Comparison tables
    for def_label in cond_labels[1:]:
        def_res = all_dataset_results[def_label]
        comp_key = f"comparison_vs_{def_label.lower().replace(' ', '_').replace('%', 'pct').replace('+', '_')}"
        json_out[comp_key] = {}
        for b in all_budgets:
            if b in undef_results and b in def_res:
                u_acc = undef_results[b]['accuracy']
                d_acc = def_res[b]['accuracy']
                json_out[comp_key][str(b)] = {
                    "undefended_accuracy": float(u_acc),
                    "defended_accuracy": float(d_acc),
                    "absolute_drop_pp": float((u_acc - d_acc) * 100),
                    "relative_reduction_pct": float((u_acc - d_acc) / u_acc * 100) if u_acc > 0 else 0,
                }

    json_path = os.path.join(RESULTS_DIR, "adversarial-results.json")
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    # --- Figures ---
    print("\nGenerating figures...")
    generate_figures(all_dataset_results, all_budgets, FIGURES_DIR)
    print("\nDone.")
