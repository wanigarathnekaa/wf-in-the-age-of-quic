"""Phase 1 Evaluation: eth0 Undefended vs wg0 V8 Improved 120% (PyTorch DFNet).

Same-condition and cross-condition evaluation.

Scenarios:
  1. Train Undefended    -> Test Undefended     (attack baseline)
  2. Train V8 Improved   -> Test V8 Improved    (defense effectiveness)
  3. Train Undefended    -> Test V8 Improved    (naive attacker vs defense)
  4. Train V8 Improved   -> Test Undefended     (defense model vs clean traffic)

Usage:
    python evaluate_phase1.py [--traces-dir DIR]
"""
import os, sys, json, argparse, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

TRACES_DIR = '../fetch-any-quic/results/traces/saved'
FIXED_LENGTH = 5000
N_SPLITS = 5
SEED = 79
MIN_PACKET_SIZE = 175
MIN_TRACES_PER_URL = 10
EPOCHS = 30
BATCH_SIZE = 32
PATIENCE = 5
RESULTS_DIR = 'results/phase1-local'
FIGURES_DIR = 'results/phase1-local/figures'

np.random.seed(SEED)
torch.manual_seed(SEED)

_force = os.environ.get('PHASE1_DEVICE', '').lower()
if _force in ('cpu', 'mps', 'cuda'):
    DEVICE = torch.device(_force)
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')  # MPS disabled: BatchNorm/Conv1d collapse on this DFNet
print(f'[device] using {DEVICE}', flush=True)
EVAL_BATCH = 128


class DFNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 16, padding='same'), nn.BatchNorm1d(32), nn.ELU(),
            nn.Conv1d(32, 32, 16, padding='same'), nn.BatchNorm1d(32), nn.ELU(),
            nn.MaxPool1d(8, stride=4, padding=4), nn.Dropout(0.2),
            nn.Conv1d(32, 64, 16, padding='same'), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 16, padding='same'), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(8, stride=4, padding=4), nn.Dropout(0.2),
            nn.Conv1d(64, 128, 16, padding='same'), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 16, padding='same'), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(8, stride=4, padding=4), nn.Dropout(0.2),
            nn.Conv1d(128, 256, 16, padding='same'), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 16, padding='same'), nn.BatchNorm1d(256), nn.ReLU(),
            nn.MaxPool1d(8, stride=4, padding=4), nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.LazyLinear(512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.7),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def load_condition(traces_dir, prefix, label):
    all_sizes, all_urls = [], []
    files = sorted([f for f in os.listdir(traces_dir) if f.startswith(prefix) and f.endswith('.hdf')])
    for fn in files:
        try:
            with h5py.File(os.path.join(traces_dir, fn), 'r') as f:
                labels = f['labels'][:]
                for i in range(len(labels)):
                    sizes = np.array(f['sizes'][i], dtype=np.float32)
                    mask = np.abs(sizes) >= MIN_PACKET_SIZE
                    filtered = sizes[mask]
                    if len(filtered) > 0 and np.any(filtered > 0) and np.any(filtered < 0):
                        all_sizes.append(filtered)
                        all_urls.append(labels[i][0].decode())
            print(f'  {fn}: loaded')
        except Exception as e:
            print(f'  {fn}: SKIP ({e})')
    counts = Counter(all_urls)
    print(f'  {label}: {len(all_sizes)} traces, {len(counts)} URLs, {len(files)} runs')
    return all_sizes, all_urls, len(files)


def prepare_X(raw_traces):
    X = np.zeros((len(raw_traces), 1, FIXED_LENGTH), dtype=np.float32)
    for i, t in enumerate(raw_traces):
        ln = min(len(t), FIXED_LENGTH)
        X[i, 0, :ln] = t[:ln]
    return X


def train_model(X_train, y_train, X_val, y_val, n_classes, fold):
    torch.manual_seed(SEED + fold)
    model = DFNet(n_classes)
    with torch.no_grad():
        model(torch.zeros(2, 1, FIXED_LENGTH))
    model = model.to(DEVICE)

    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()
    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.LongTensor(y_val)

    best_val_loss = float('inf')
    best_state = None
    patience_ctr = 0

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in train_dl:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            losses = []
            for s in range(0, len(X_val_t), EVAL_BATCH):
                xb = X_val_t[s:s+EVAL_BATCH].to(DEVICE)
                yb = y_val_t[s:s+EVAL_BATCH].to(DEVICE)
                losses.append(criterion(model(xb), yb).item() * len(xb))
            val_loss = sum(losses) / len(X_val_t)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    if best_state:
        model.load_state_dict(best_state)
        model = model.to(DEVICE)
    return model


def evaluate_model(model, X_test, y_test):
    model.eval()
    X_test_t = torch.FloatTensor(X_test)
    preds = []
    with torch.no_grad():
        for s in range(0, len(X_test_t), EVAL_BATCH):
            xb = X_test_t[s:s+EVAL_BATCH].to(DEVICE)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    return acc, prec, rec, f1


def same_condition_cv(X, y, n_classes, label):
    print(f'\n{"="*60}')
    print(f'SAME-CONDITION: {label} ({len(X)} traces, {n_classes} classes)')
    print(f'{"="*60}')
    fold_accs, fold_f1s = [], []
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        n_val = int(len(train_idx) * 0.2)
        val_idx, tr_idx = train_idx[:n_val], train_idx[n_val:]
        model = train_model(X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], n_classes, fold)
        acc, prec, rec, f1 = evaluate_model(model, X[test_idx], y[test_idx])
        fold_accs.append(acc)
        fold_f1s.append(f1)
        print(f'  Fold {fold+1}: Acc={acc:.4f} P={prec:.4f} R={rec:.4f} F1={f1:.4f}', flush=True)
        del model

    return {'accuracy': fold_accs, 'precision': [], 'recall': [], 'f1': fold_f1s}


def cross_condition_eval(X_train_all, y_train_all, X_test, y_test, n_classes, label):
    print(f'\n{"="*60}')
    print(f'CROSS: {label} (train={len(X_train_all)}, test={len(X_test)})')
    print(f'{"="*60}')
    fold_accs, fold_f1s = [], []

    for fold in range(N_SPLITS):
        perm = np.random.RandomState(SEED + fold).permutation(len(X_train_all))
        X_tr = X_train_all[perm]
        y_tr = y_train_all[perm]
        n_val = int(len(X_tr) * 0.2)
        model = train_model(X_tr[n_val:], y_tr[n_val:], X_tr[:n_val], y_tr[:n_val], n_classes, fold)
        acc, prec, rec, f1 = evaluate_model(model, X_test, y_test)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        print(f'  Run {fold+1}: Acc={acc:.4f} P={prec:.4f} R={rec:.4f} F1={f1:.4f}', flush=True)
        del model

    return {'accuracy': fold_accs, 'precision': [], 'recall': [], 'f1': fold_f1s}


def metrics_summary(m):
    return {
        'accuracy': float(np.mean(m['accuracy'])),
        'accuracy_std': float(np.std(m['accuracy'])),
        'f1': float(np.mean(m['f1'])),
        'fold_accuracies': [float(a) for a in m['accuracy']],
    }


def generate_figures(results, n_classes, figures_dir):
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 300})

    # Bar chart - all scenarios
    fig, ax = plt.subplots(figsize=(12, 6))
    names = list(results.keys())
    accs = [results[n]['accuracy'] * 100 for n in names]
    stds = [results[n]['accuracy_std'] * 100 for n in names]
    colors = []
    for n in names:
        if 'Train' in n:
            colors.append('#9b59b6')
        elif 'Undefended' in n:
            colors.append('#e74c3c')
        else:
            colors.append('#3498db')

    bars = ax.bar(range(len(names)), accs, yerr=stds, capsize=6,
                  color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
    for bar, acc, std in zip(bars, accs, stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.5,
                f'{acc:.1f}%', ha='center', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9, rotation=20, ha='right')
    ax.set_ylabel('DFNet Accuracy (%)', fontsize=13)
    ax.set_title(f'WTF-PAD Defense Evaluation ({n_classes} classes)\n'
                 f'Improved 120% (randomized, v8) vs Undefended',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)

    from matplotlib.patches import Patch
    legend = [Patch(facecolor='#e74c3c', label='Undefended'),
              Patch(facecolor='#3498db', label='V8 Improved 120%'),
              Patch(facecolor='#9b59b6', label='Cross-condition')]
    ax.legend(handles=legend, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'fig_phase1_all.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(figures_dir, 'fig_phase1_all.pdf'), bbox_inches='tight')
    plt.close()

    # Heatmap
    conditions = ['Undefended', 'V8 Improved 120%']
    matrix = np.full((2, 2), np.nan)
    name_map = {'Undefended': 0, 'V8 Improved 120%': 1}
    cross_map = {
        'Train Undefended -> Test V8 Improved': (0, 1),
        'Train V8 Improved -> Test Undefended': (1, 0),
    }
    for n, idx in name_map.items():
        if n in results:
            matrix[idx, idx] = results[n]['accuracy'] * 100
    for n, (r, c) in cross_map.items():
        if n in results:
            matrix[r, c] = results[n]['accuracy'] * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap='RdYlGn_r', vmin=0, vmax=100)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(conditions, fontsize=11)
    ax.set_yticklabels(conditions, fontsize=11)
    ax.set_xlabel('Test', fontsize=13, fontweight='bold')
    ax.set_ylabel('Train', fontsize=13, fontweight='bold')
    ax.set_title(f'Cross-Defense Accuracy ({n_classes} classes)', fontsize=13, fontweight='bold')
    for i in range(2):
        for j in range(2):
            if not np.isnan(matrix[i, j]):
                color = 'white' if matrix[i, j] > 50 else 'black'
                ax.text(j, i, f'{matrix[i,j]:.1f}%', ha='center', va='center',
                        fontsize=16, fontweight='bold', color=color)
    plt.colorbar(im, label='Accuracy (%)')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'fig_phase1_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(figures_dir, 'fig_phase1_heatmap.pdf'), bbox_inches='tight')
    plt.close()
    print(f'  Figures saved to {figures_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--traces-dir', default=TRACES_DIR)
    args = parser.parse_args()
    traces_dir = args.traces_dir

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print('='*60)
    print('PHASE 1: Undefended (eth0) vs V8 Improved 120% (wg0)')
    print('='*60)
    print(f'Timestamp: {datetime.now().isoformat()}')
    print(f'Traces dir: {traces_dir}\n')

    # Load conditions
    print('Loading Undefended (eth0):')
    u_sizes, u_urls, u_runs = load_condition(traces_dir, 'undefended-run', 'undefended')

    print('\nLoading V8 Improved 120% (wg0):')
    i_sizes, i_urls, i_runs = load_condition(traces_dir, 'v8-improved120-run', 'v8-improved120')

    # Common URLs
    u_counts, i_counts = Counter(u_urls), Counter(i_urls)
    common_urls = sorted(
        {u for u, c in u_counts.items() if c >= MIN_TRACES_PER_URL}
        & {u for u, c in i_counts.items() if c >= MIN_TRACES_PER_URL}
    )
    n_classes = len(common_urls)
    valid = set(common_urls)
    print(f'\nCommon URLs (>= {MIN_TRACES_PER_URL} traces): {n_classes}')

    if n_classes < 5:
        print('ERROR: Too few common URLs'); sys.exit(1)

    le = LabelEncoder()
    le.fit(common_urls)

    def filt(sizes, urls):
        fs = [s for s, u in zip(sizes, urls) if u in valid]
        fu = [u for u in urls if u in valid]
        return fs, le.transform(fu)

    u_filt, u_y = filt(u_sizes, u_urls)
    i_filt, i_y = filt(i_sizes, i_urls)
    print(f'  Undefended: {len(u_filt)} traces')
    print(f'  V8 Improved: {len(i_filt)} traces')

    X_undef = prepare_X(u_filt)
    X_imp = prepare_X(i_filt)

    results = {}

    # Same-condition
    m = same_condition_cv(X_undef, u_y, n_classes, 'Undefended')
    results['Undefended'] = metrics_summary(m)
    results['Undefended']['n_traces'] = len(u_filt)

    m = same_condition_cv(X_imp, i_y, n_classes, 'V8 Improved 120%')
    results['V8 Improved 120%'] = metrics_summary(m)
    results['V8 Improved 120%']['n_traces'] = len(i_filt)

    # Cross-condition
    m = cross_condition_eval(X_undef, u_y, X_imp, i_y, n_classes, 'Train Undefended -> Test V8 Improved')
    results['Train Undefended -> Test V8 Improved'] = metrics_summary(m)

    m = cross_condition_eval(X_imp, i_y, X_undef, u_y, n_classes, 'Train V8 Improved -> Test Undefended')
    results['Train V8 Improved -> Test Undefended'] = metrics_summary(m)

    # Stats
    base_accs = results['Undefended']['fold_accuracies']
    for name, r in results.items():
        if name == 'Undefended':
            r['reduction_pct'] = 0.0; r['p_value'] = 1.0; continue
        _, pv = stats.ttest_ind(base_accs, r['fold_accuracies'])
        red = (results['Undefended']['accuracy'] - r['accuracy']) / results['Undefended']['accuracy'] * 100
        r['reduction_pct'] = float(red)
        r['p_value'] = float(pv)

    # Summary
    print(f'\n\n{"="*60}')
    print(f'PHASE 1 RESULTS ({n_classes} classes)')
    print(f'{"="*60}')
    for name, r in results.items():
        red = f"{r['reduction_pct']:.1f}%" if r['reduction_pct'] != 0 else '-'
        pv = f"p={r.get('p_value',1):.4f}" if r.get('p_value',1) < 1 else '-'
        sig = ' ***' if r.get('p_value',1) < 0.001 else ' **' if r.get('p_value',1) < 0.01 else ' *' if r.get('p_value',1) < 0.05 else ''
        print(f'  {name:<40} {r["accuracy"]*100:.1f}% +/- {r["accuracy_std"]*100:.1f}%  reduction={red} {pv}{sig}')

    # Save
    out = {
        'timestamp': datetime.now().isoformat(),
        'n_classes': n_classes,
        'common_urls': common_urls,
        'results': results,
    }
    with open(os.path.join(RESULTS_DIR, 'phase1-results.json'), 'w') as f:
        json.dump(out, f, indent=2)

    generate_figures(results, n_classes, FIGURES_DIR)
    print('\nDone.')
