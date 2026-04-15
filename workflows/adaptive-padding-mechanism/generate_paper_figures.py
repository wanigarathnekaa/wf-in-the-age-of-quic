"""Generate publication-quality figures for WTF-PAD defense evaluation.

Produces figures suitable for inclusion in a research paper:
  1. Grouped bar chart: Undefended vs WTF-PAD accuracy per classifier
  2. Multi-metric comparison (Accuracy, Precision, Recall, F1)
  3. Per-fold accuracy box plots
  4. DFNet learning curve comparison
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Style: IEEE / academic paper style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

OUTPUT_DIR = "results/comparative/figures"
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------
with open("results/comparative/comprehensive-results.json") as f:
    data = json.load(f)

results = data["results"]
n_classes = data["config"]["n_classes"]
traces_per_class = data["config"]["traces_per_class"]

# Classifier display names (shorter for plots)
clf_names = {
    "k-NN (k=3, cosine)": "k-NN\n(k=3)",
    "k-NN (k=5, cosine)": "k-NN\n(k=5)",
    "Random Forest (200)": "Random\nForest",
    "SVM (RBF, C=10)": "SVM\n(RBF)",
    "DFNet (CNN)": "DFNet\n(CNN)",
}

classifiers = list(results.keys())
display_names = [clf_names[c] for c in classifiers]

# Colors
COLOR_UNDEF = '#2196F3'   # Blue
COLOR_DEF = '#FF5722'     # Red-orange
COLOR_CHANCE = '#9E9E9E'  # Grey

# =========================================================================
# Figure 1: Grouped Bar Chart — Attack Accuracy Comparison
# =========================================================================
fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(classifiers))
width = 0.35

undef_acc = [results[c]["undefended_accuracy"] * 100 for c in classifiers]
undef_std = [results[c]["undefended_accuracy_std"] * 100 for c in classifiers]
def_acc = [results[c]["defended_accuracy"] * 100 for c in classifiers]
def_std = [results[c]["defended_accuracy_std"] * 100 for c in classifiers]

bars1 = ax.bar(x - width/2, undef_acc, width, yerr=undef_std,
               label='Undefended', color=COLOR_UNDEF, edgecolor='white',
               capsize=4, error_kw={'linewidth': 1.2})
bars2 = ax.bar(x + width/2, def_acc, width, yerr=def_std,
               label='WTF-PAD (10% overhead)', color=COLOR_DEF,
               edgecolor='white', capsize=4, error_kw={'linewidth': 1.2})

# Random chance line
ax.axhline(y=100/n_classes, color=COLOR_CHANCE, linestyle=':', linewidth=1.5,
           label=f'Random chance ({100/n_classes:.1f}%)')

# Add significance stars
p_values = [results[c]["p_value"] for c in classifiers]
for i, p in enumerate(p_values):
    max_h = max(undef_acc[i] + undef_std[i], def_acc[i] + def_std[i])
    if p < 0.01:
        ax.text(x[i], max_h + 2, '**', ha='center', va='bottom',
                fontsize=14, fontweight='bold')
    elif p < 0.05:
        ax.text(x[i], max_h + 2, '*', ha='center', va='bottom',
                fontsize=14, fontweight='bold')
    else:
        ax.text(x[i], max_h + 2, 'n.s.', ha='center', va='bottom',
                fontsize=8, color='grey')

# Add accuracy labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        if h > 15:
            ax.text(bar.get_x() + bar.get_width()/2., h - 5,
                    f'{h:.1f}%', ha='center', va='top',
                    fontsize=8, fontweight='bold', color='white')

ax.set_ylabel('Classification Accuracy (%)')
ax.set_title('Website Fingerprinting Attack Accuracy:\nUndefended vs WTF-PAD Defended QUIC Traces')
ax.set_xticks(x)
ax.set_xticklabels(display_names)
ax.set_ylim(0, 115)
ax.legend(loc='upper left', framealpha=0.9)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig1_accuracy_comparison.png"))
fig.savefig(os.path.join(OUTPUT_DIR, "fig1_accuracy_comparison.pdf"))
print(f"Saved: fig1_accuracy_comparison.png/pdf")
plt.close(fig)


# =========================================================================
# Figure 2: Multi-Metric Radar/Heatmap — All Metrics for All Classifiers
# =========================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

metrics_keys = ['accuracy', 'f1']
metrics_labels = ['Accuracy', 'F1 Score']
conditions = ['undefended', 'defended']
condition_labels = ['Undefended', 'WTF-PAD Defended']
condition_colors = [COLOR_UNDEF, COLOR_DEF]

for ax_idx, (metric_key, metric_label) in enumerate(zip(metrics_keys, metrics_labels)):
    ax = axes[ax_idx]
    x = np.arange(len(classifiers))
    width = 0.35

    for ci, (cond, clabel, ccolor) in enumerate(zip(conditions, condition_labels, condition_colors)):
        key = f"{cond}_{metric_key}"
        vals = [results[c][key] * 100 for c in classifiers]
        offset = -width/2 + ci * width
        ax.bar(x + offset, vals, width, label=clabel if ax_idx == 0 else "",
               color=ccolor, edgecolor='white', alpha=0.85)

        for i, v in enumerate(vals):
            if v > 15:
                ax.text(x[i] + offset, v - 4, f'{v:.1f}', ha='center',
                        va='top', fontsize=7, fontweight='bold', color='white')

    ax.axhline(y=100/n_classes, color=COLOR_CHANCE, linestyle=':', linewidth=1)
    ax.set_title(metric_label, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=9)
    ax.set_ylim(0, 110)

axes[0].set_ylabel('Score (%)')
axes[0].legend(loc='upper left', framealpha=0.9)

fig.suptitle('WF Attack Performance Metrics: Undefended vs WTF-PAD Defense',
             fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig2_metrics_comparison.png"))
fig.savefig(os.path.join(OUTPUT_DIR, "fig2_metrics_comparison.pdf"))
print(f"Saved: fig2_metrics_comparison.png/pdf")
plt.close(fig)


# =========================================================================
# Figure 3: Box Plot — Per-Fold Accuracy Distribution
# =========================================================================
fig, ax = plt.subplots(figsize=(9, 5))

positions = []
box_data = []
colors = []
labels_done = {'undef': False, 'def': False}

for i, clf in enumerate(classifiers):
    undef_folds = [a * 100 for a in results[clf]["fold_accuracies_undefended"]]
    def_folds = [a * 100 for a in results[clf]["fold_accuracies_defended"]]

    pos_u = i * 3
    pos_d = i * 3 + 1

    bp1 = ax.boxplot([undef_folds], positions=[pos_u], widths=0.7,
                     patch_artist=True, showmeans=True,
                     meanprops=dict(marker='D', markerfacecolor='white',
                                    markeredgecolor=COLOR_UNDEF, markersize=5),
                     medianprops=dict(color='black', linewidth=1.5))
    bp1['boxes'][0].set_facecolor(COLOR_UNDEF)
    bp1['boxes'][0].set_alpha(0.7)

    bp2 = ax.boxplot([def_folds], positions=[pos_d], widths=0.7,
                     patch_artist=True, showmeans=True,
                     meanprops=dict(marker='D', markerfacecolor='white',
                                    markeredgecolor=COLOR_DEF, markersize=5),
                     medianprops=dict(color='black', linewidth=1.5))
    bp2['boxes'][0].set_facecolor(COLOR_DEF)
    bp2['boxes'][0].set_alpha(0.7)

    # p-value annotation
    p = results[clf]["p_value"]
    mid = (pos_u + pos_d) / 2
    top = max(max(undef_folds), max(def_folds)) + 2
    sig_text = '**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.')
    ax.text(mid, top, sig_text, ha='center', va='bottom',
            fontsize=10 if sig_text != 'n.s.' else 8,
            fontweight='bold' if sig_text != 'n.s.' else 'normal',
            color='black' if sig_text != 'n.s.' else 'grey')

# Custom legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=COLOR_UNDEF, alpha=0.7, label='Undefended'),
    Patch(facecolor=COLOR_DEF, alpha=0.7, label='WTF-PAD Defended'),
]
ax.legend(handles=legend_elements, loc='lower left', framealpha=0.9)

tick_positions = [i * 3 + 0.5 for i in range(len(classifiers))]
ax.set_xticks(tick_positions)
ax.set_xticklabels(display_names, fontsize=9)
ax.set_ylabel('Classification Accuracy (%)')
ax.set_title('Per-Fold Accuracy Distribution: 5-Fold Cross-Validation')
ax.axhline(y=100/n_classes, color=COLOR_CHANCE, linestyle=':', linewidth=1,
           label=f'Random chance ({100/n_classes:.1f}%)')
ax.set_ylim(0, 115)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig3_boxplot_folds.png"))
fig.savefig(os.path.join(OUTPUT_DIR, "fig3_boxplot_folds.pdf"))
print(f"Saved: fig3_boxplot_folds.png/pdf")
plt.close(fig)


# =========================================================================
# Figure 4: Accuracy Reduction Bar Chart (Δ% from undefended)
# =========================================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

reductions = [results[c]["accuracy_reduction_pct"] for c in classifiers]
p_vals = [results[c]["p_value"] for c in classifiers]
bar_colors = ['#4CAF50' if r > 0 else '#F44336' for r in reductions]

bars = ax.barh(range(len(classifiers)), reductions, color=bar_colors,
               edgecolor='white', height=0.6, alpha=0.85)

ax.set_yticks(range(len(classifiers)))
ax.set_yticklabels([clf_names[c].replace('\n', ' ') for c in classifiers])
ax.set_xlabel('Accuracy Reduction from WTF-PAD (%)')
ax.set_title('WTF-PAD Defense Effectiveness:\nAccuracy Reduction by Classifier')
ax.axvline(x=0, color='black', linewidth=0.8)

# Add p-value annotations
for i, (r, p) in enumerate(zip(reductions, p_vals)):
    sig = '**' if p < 0.01 else ('*' if p < 0.05 else '')
    offset = 1.5 if r >= 0 else -1.5
    ha = 'left' if r >= 0 else 'right'
    ax.text(r + offset, i, f'{r:+.1f}% (p={p:.3f}){sig}',
            va='center', ha=ha, fontsize=9)

# Color legend
ax.text(0.98, 0.02, 'Green = Defense effective\nRed = Defense ineffective',
        transform=ax.transAxes, fontsize=8, va='bottom', ha='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig4_accuracy_reduction.png"))
fig.savefig(os.path.join(OUTPUT_DIR, "fig4_accuracy_reduction.pdf"))
print(f"Saved: fig4_accuracy_reduction.png/pdf")
plt.close(fig)


# =========================================================================
# Figure 5: Summary Table as Figure (for paper inclusion)
# =========================================================================
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis('off')

table_data = []
for c in classifiers:
    r = results[c]
    u_acc = f"{r['undefended_accuracy']*100:.1f} ± {r['undefended_accuracy_std']*100:.1f}"
    d_acc = f"{r['defended_accuracy']*100:.1f} ± {r['defended_accuracy_std']*100:.1f}"
    delta = f"{r['accuracy_reduction_pct']:+.1f}%"
    p = r['p_value']
    sig = '**' if p < 0.01 else ('*' if p < 0.05 else '')
    p_str = f"{p:.4f}{sig}"
    u_f1 = f"{r['undefended_f1']*100:.1f}"
    d_f1 = f"{r['defended_f1']*100:.1f}"
    table_data.append([clf_names[c].replace('\n', ' '), u_acc, d_acc,
                       delta, p_str, u_f1, d_f1])

col_labels = ['Classifier', 'Undefended\nAccuracy (%)',
              'WTF-PAD\nAccuracy (%)', 'Δ Accuracy', 'p-value',
              'Undef.\nF1 (%)', 'WTF-PAD\nF1 (%)']

table = ax.table(cellText=table_data, colLabels=col_labels,
                 loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.8)

# Style header
for j in range(len(col_labels)):
    table[0, j].set_facecolor('#37474F')
    table[0, j].set_text_props(color='white', fontweight='bold')

# Alternate row colors
for i in range(1, len(table_data) + 1):
    for j in range(len(col_labels)):
        if i % 2 == 0:
            table[i, j].set_facecolor('#ECEFF1')
        else:
            table[i, j].set_facecolor('#FAFAFA')

ax.set_title('Table: WF Attack Performance — Undefended vs WTF-PAD Defense\n'
             f'(48 websites, ~{traces_per_class} traces/site, 5-fold CV)',
             fontweight='bold', pad=20)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig5_results_table.png"))
fig.savefig(os.path.join(OUTPUT_DIR, "fig5_results_table.pdf"))
print(f"Saved: fig5_results_table.png/pdf")
plt.close(fig)


# =========================================================================
# Figure 6: DFNet Focus — Fold-level comparison with error analysis
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Left: DFNet per-fold comparison
dfnet = results["DFNet (CNN)"]
folds = np.arange(1, 6)
ax1.plot(folds, [a*100 for a in dfnet["fold_accuracies_undefended"]],
         'o-', color=COLOR_UNDEF, linewidth=2, markersize=8,
         label='Undefended', markeredgecolor='white')
ax1.plot(folds, [a*100 for a in dfnet["fold_accuracies_defended"]],
         's-', color=COLOR_DEF, linewidth=2, markersize=8,
         label='WTF-PAD Defended', markeredgecolor='white')
ax1.axhline(y=100/n_classes, color=COLOR_CHANCE, linestyle=':',
            linewidth=1, label=f'Random chance ({100/n_classes:.1f}%)')
ax1.fill_between(folds,
                 [a*100 for a in dfnet["fold_accuracies_undefended"]],
                 [a*100 for a in dfnet["fold_accuracies_defended"]],
                 alpha=0.15, color='purple')
ax1.set_xlabel('Fold')
ax1.set_ylabel('Accuracy (%)')
ax1.set_title('DFNet: Per-Fold Accuracy')
ax1.set_xticks(folds)
ax1.set_ylim(0, 85)
ax1.legend(fontsize=9)

# Right: All classifiers — undefended vs defended scatter
ax2.set_aspect('equal')
for i, c in enumerate(classifiers):
    u = results[c]["undefended_accuracy"] * 100
    d = results[c]["defended_accuracy"] * 100
    marker = ['o', '^', 's', 'D', 'P'][i]
    ax2.scatter(u, d, s=120, marker=marker, zorder=5,
                label=clf_names[c].replace('\n', ' '),
                edgecolors='black', linewidths=0.5)

# Diagonal line (no change)
ax2.plot([0, 105], [0, 105], 'k--', linewidth=0.8, alpha=0.5,
         label='No effect line')
ax2.set_xlabel('Undefended Accuracy (%)')
ax2.set_ylabel('WTF-PAD Defended Accuracy (%)')
ax2.set_title('Defense Impact: Undefended vs Defended')
ax2.set_xlim(20, 105)
ax2.set_ylim(20, 105)
ax2.legend(fontsize=8, loc='upper left')

# Annotate regions
ax2.fill_between([20, 105], [20, 20], [20, 105], alpha=0.05,
                 color='green', label='_')
ax2.text(95, 30, 'Defense\neffective', fontsize=8, ha='center',
         color='green', alpha=0.6)
ax2.text(30, 95, 'Defense\nineffective', fontsize=8, ha='center',
         color='red', alpha=0.6)

fig.suptitle('Deep Fingerprinting Analysis', fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fig6_dfnet_analysis.png"))
fig.savefig(os.path.join(OUTPUT_DIR, "fig6_dfnet_analysis.pdf"))
print(f"Saved: fig6_dfnet_analysis.png/pdf")
plt.close(fig)

print(f"\nAll figures saved to: {OUTPUT_DIR}/")
print("Formats: PNG (300 DPI) + PDF (vector)")
