# Adaptive Padding Mechanism — Workflow

Evaluates adaptive padding defences against DFNet website fingerprinting on
QUIC. This is the primary workflow for the thesis extension of Smith~et al.
(PETS 2021).

## Headline Results

DFNet (PyTorch 1D-CNN, 5-fold stratified CV) on 10 collection runs per
condition, 44--47 monitored QUIC sites.

| Configuration | Overhead | Accuracy | Reduction | $p$ | Result file |
|---|:-:|:-:|:-:|:-:|---|
| Undefended | 0% | 98.46% | — | — | `results/comparative/reliable-results.json` |
| WTF-PAD 10% (Live) | 10% | 98.29% | 0.3 pp | 0.703 | `results/comparative/reliable-results.json` |
| WTF-PAD 75%+Burst (Live) | 75% | 99.11% | $-$0.4 pp | 0.262 | `results/comparative/reliable-results.json` |
| **Bounded WTF-PAD** | **120%** | **91.9%** | **6.0 pp** | **0.003** | `results/phase1-simulated120/phase1-results.json` |
| **Unbounded WTF-PAD** (upper bound) | ~4k–10k% | **63.6%** | **34.2 pp** | **0.004** | `results/phase1/phase1-results.json` |

Cross-condition: DFNet trained on undefended traffic achieves 2.7% on
unbounded traces and $\sim$5% on bounded 120% traces (random chance $\approx$
2.27% for 44 classes). The defence moves the feature distribution rather
than adds noise on top of it.

See [`../../docs/phase1-evaluation-results-final.md`](../../docs/phase1-evaluation-results-final.md)
for the full per-fold breakdown.

## Directory Layout

```
adaptive-padding-mechanism/
├── README.md                              ← this file
├── STATUS.md                              ← current project status (university update)
├── REPRODUCE.md                           ← step-by-step reproduction guide
├── Snakefile                              ← simulated-strategy pipeline
├── config/
│   └── config.yaml                        ← strategies, overheads, classifier
├── scripts/                               ← Snakemake rule wrappers
│   ├── apply-adaptive-padding             ← constant / adaptive / burst strategies
│   ├── extract-features                   ← DFNet 5000-dim feature extractor
│   ├── aggregate-results                  ← per-class P/R/F1 aggregation
│   ├── generate-defense-report            ← summary report
│   └── split-traces                       ← stratified CV split generator
├── evaluations/                           ← top-level evaluation entry points
│   ├── phase1_unbounded.py                ← 4-scenario DFNet eval on unbounded WTF-PAD
│   ├── phase1_simulated120.py             ← 4-scenario eval on bounded 120% traces
│   ├── phase1_sampled10.py                ← constrained-adversary (10% packet sampling)
│   ├── reliable.py                        ← comprehensive same-condition eval (all 6 defences)
│   ├── adversarial.py                     ← attacker training-budget curve
│   ├── open_world.py                      ← open-world evaluation (monitored vs. background)
│   ├── cross_defense.py                   ← defence-transfer between conditions
│   ├── comparative_ml.py                  ← DFNet vs. k-NN / RF / SVM
│   ├── comparative.py                     ← early foundation study (TF DFNet)
│   ├── padding_strategies.py              ← feature-dimension ablation of the simulated strategies
│   ├── matched_comparison.py              ← fair subsampling across conditions
│   └── expanded_closed.py                 ← scaled evaluation (100+ classes)
├── simulation/                            ← offline simulators and data-prep utilities
│   ├── simulate_bounded_overhead.py       ← post-hoc subsampling to enforce a target overhead
│   ├── simulate_scheduler.py              ← offline WTF-PAD scheduler (v1)
│   ├── simulate_scheduler_v2.py           ← offline WTF-PAD scheduler (v2, histogram-accurate)
│   ├── overhead_analysis.py               ← on-wire overhead measurement
│   └── make_constrained_traces.py         ← packet-sampling adversary trace generator
├── figures/                               ← publication figure generation
│   ├── generate_paper_figures.py          ← IEEE-style bar charts, box plots, learning curves
│   └── generate_results_summary.py        ← master results aggregator -> PNG/PDF + RESULTS_SUMMARY.md
├── notebooks/
│   ├── padding-comparison-prcurve.ipynb   ← PR-curve figures
│   └── padding-overhead-analysis.ipynb    ← overhead-accuracy trade-off
└── results/                               ← outputs (mostly gitignored; small JSONs committed)
    ├── phase1/                            ← unbounded WTF-PAD 4-scenario results
    ├── phase1-simulated120/               ← bounded 120% WTF-PAD 4-scenario results
    ├── phase1-sampled10/                  ← constrained-adversary results
    ├── comparative/                       ← reliable / adversarial / cross-defence results
    └── overhead/                          ← bandwidth overhead JSON summaries
```

## Two Ways to Reproduce

### A) Simulated Strategies — via Snakemake

The Snakemake pipeline applies the three simulated padding strategies
(constant, adaptive, burst) at five overhead levels (5\%, 10\%, 25\%, 50\%,
100\%) to an undefended trace set and evaluates DFNet 10 times per
configuration.

```bash
cd workflows/adaptive-padding-mechanism
snakemake --cores 8
```

Pipeline outputs:
- `results/{strategy}/predictions-{overhead}-{rep}.csv` — per-repetition
  predictions (3 strategies $\times$ 5 overheads $\times$ 10 repetitions).
- `results/{strategy}/aggregated-{overhead}.json` — aggregated metrics.
- `results/plots/padding-vs-accuracy-pr.pgf` — PR curves.
- `results/plots/padding-overhead-analysis.pgf` — trade-off curve.
- `results/reports/defense-effectiveness-summary.md` — summary.

### B) Live WTF-PAD Evaluations — direct Python

Live defences (10\%, 75\%+Burst, bounded 120\%, unbounded) are evaluated
directly against collected trace sets. Each script runs the full 4-scenario
matrix (undefended-same, defended-same, cross-undef→def, cross-def→undef)
with 5-fold stratified CV.

```bash
# Unbounded WTF-PAD (97.8% -> 63.6%, p=0.004)
python evaluations/phase1_unbounded.py \
    --traces-dir ../fetch-any-quic/results/traces/saved

# Bounded 120% WTF-PAD (97.8% -> 91.9%, p=0.003)
# Step 1: subsample unbounded traces to enforce 120% overhead
python simulation/simulate_bounded_overhead.py \
    --traces-dir ../fetch-any-quic/results/traces/saved \
    --defended-prefix v8-improved120-run \
    --undefended-prefix undefended-run \
    --target-overhead 1.2 \
    --out-dir ../fetch-any-quic/results/traces/saved \
    --out-prefix v8-simulated120-run
# Step 2: evaluate
python evaluations/phase1_simulated120.py \
    --traces-dir ../fetch-any-quic/results/traces/saved

# Comprehensive low-overhead comparison (6 defences at 10%–75%)
python evaluations/reliable.py
```

## Evaluation Scenarios

Every live defence is evaluated in four scenarios:

| # | Train | Test | Question |
|---|---|---|---|
| 1 | Undefended | Undefended | Attack baseline |
| 2 | Defended | Defended | Defence effectiveness when attacker trains on it |
| 3 | Undefended | Defended | Naive attacker with no defence knowledge |
| 4 | Defended | Undefended | Do defence-learned features generalise? |

All use PyTorch DFNet, 5-fold stratified CV, seed 79, paired $t$-tests
against the baseline for significance.

## Configuration

`config/config.yaml` controls the Snakemake pipeline:

```yaml
padding_strategies: [constant, adaptive, burst]
padding_overheads: [5, 10, 25, 50, 100]
classifiers: [dfnet]
n_gpus: {dfnet: 1}
n_threads: {dfnet: 2}
n_repetitions: 10
```

Live WTF-PAD parameters are set through environment variables on the proxy
(see `../fetch-any-quic/docker/client/proxy-app/main.go`):

```
WTFPAD_ENABLED=1
WTFPAD_HISTOGRAM=5,10,15,25        # inter-packet delay bins (ms)
WTFPAD_RANDOMIZED=1                 # random sampling + jitter
WTFPAD_OVERHEAD=1.2                 # ratio cap (when used)
WTFPAD_MAX_PADDING_BYTES=588000     # absolute byte cap (bounded regime)
WTFPAD_INITIAL_BURST=8              # post-handshake burst packets
WTFPAD_BURST_ON_IDLE=4              # burst packets on idle timeout
```

## Output Layout

| Path | What's in it |
|---|---|
| `results/phase1/phase1-results.json` | 4-scenario unbounded metrics |
| `results/phase1-simulated120/phase1-results.json` | 4-scenario bounded 120% metrics |
| `results/comparative/reliable-results.json` | 6-defence same-condition comparison |
| `results/comparative/adversarial-results.json` | Training-budget curve |
| `results/overhead/*.json` | Per-condition bandwidth overhead measurements |
| `results/{strategy}/aggregated-*.json` | Snakemake per-overhead per-strategy metrics |
| `results/plots/*.pgf`, `results/comparative/figures/*.pdf` | Figures |

Small JSONs are committed (see `.gitignore` negation rules); bulk trace and
prediction CSV files are not.

## See Also

- [`../../README.md`](../../README.md) — repo overview.
- [`../../docs/`](../../docs/) — evaluation reports and bug-investigation write-ups.
- [`../../CHANGES_SUMMARY.md`](../../CHANGES_SUMMARY.md) — full diff vs. upstream PETS 2021.
- [`STATUS.md`](STATUS.md) — current project status.
- [`REPRODUCE.md`](REPRODUCE.md) — detailed reproduction runbook.
