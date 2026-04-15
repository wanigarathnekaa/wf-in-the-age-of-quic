# Adaptive Padding Mechanism — Workflow

Evaluates adaptive padding defences against DFNet website fingerprinting on
QUIC. This is the primary workflow for the thesis extension.

## Purpose

Measure how much an adaptive padding defence reduces the classification
accuracy of the DeepFingerprinting (DFNet) classifier on QUIC traffic, and
at what bandwidth cost. Five defence configurations are evaluated:

| Configuration | Type | Overhead | DFNet Accuracy |
|---|---|:-:|:-:|
| Undefended | — | 0% | 97.8% |
| Constant padding | Simulated | 10% | ~98.4% |
| Adaptive padding | Simulated | 10% | ~98.5% |
| Burst padding | Simulated | 10% | ~98.0% |
| **Bounded WTF-PAD** | **Live** | **~120%** | **91.9%** |
| **Unbounded WTF-PAD** | **Live** | ~4,000–10,000% | **63.6%** |

Full per-fold breakdown in
[`../../docs/phase1-evaluation-results-final.md`](../../docs/phase1-evaluation-results-final.md).

## Pipeline

```
select_traces
    ↓
apply_padding (constant / adaptive / burst)       live WTF-PAD collection
    ↓                                              (on server, see fetch-any-quic)
extract_padded_features                                ↓
    ↓                                              simulate_bounded_overhead (subsampling)
split_traces                                           ↓
    ↓                                            evaluate_phase1_simulated120
evaluate-classifier (DFNet, 5-fold CV)                 ↓
    ↓                                            results/phase1-simulated120/
aggregate-results
    ↓
generate-defense-report
    ↓
results/plots/
```

Snakemake orchestrates 10 rules generating ~184 total jobs.

## Directory Layout

```
adaptive-padding-mechanism/
├── README.md                              ← this file
├── Snakefile                              ← pipeline definition
├── config/
│   └── config.yaml                        ← strategies, overheads, classifier
├── scripts/
│   ├── apply-adaptive-padding             ← Strategy pattern: constant/adaptive/burst
│   ├── extract-features                   ← DFNet 5000-dim feature extractor
│   ├── aggregate-results                  ← per-class P/R/F1 aggregation
│   └── generate-defense-report            ← summary report
├── notebooks/
│   ├── padding-comparison-prcurve.ipynb   ← PR curve figures
│   └── padding-overhead-analysis.ipynb    ← overhead-accuracy trade-off
│
├── evaluate_phase1.py                     ← 4-scenario DFNet eval (unbounded)
├── evaluate_phase1_simulated120.py        ← same, for simulated bounded traces
├── evaluate_phase1_sampled10.py           ← constrained-adversary (10% sampling)
├── simulate_bounded_overhead.py           ← post-hoc subsampling to 120%
├── overhead_analysis.py                   ← on-wire overhead measurement
├── simulate_scheduler.py                  ← offline WTF-PAD scheduler simulator
├── simulate_scheduler_v2.py               ← v2 of offline simulator
├── make_constrained_traces.py             ← produce 10% sampled trace sets
└── results/
    ├── phase1/                            ← unbounded authoritative results
    ├── phase1-simulated120/               ← bounded 120% (simulated) results
    ├── phase1-sampled10/                  ← constrained-adversary results
    └── overhead/                          ← bandwidth analysis output
```

## Key Python Scripts

| Script | Purpose |
|---|---|
| `evaluate_phase1.py` | 4-scenario DFNet 5-fold CV: undefended-same, defended-same, cross-undef→def, cross-def→undef. Produces the authoritative unbounded WTF-PAD result. |
| `evaluate_phase1_simulated120.py` | Same four scenarios on the simulated bounded 120% dataset. Produces the deployable operating point. |
| `evaluate_phase1_sampled10.py` | Constrained-adversary variant — 10% packet sampling before classification. |
| `simulate_bounded_overhead.py` | Subsamples unbounded trace files to enforce a target overhead (default 120%) by removing MTU-sized outgoing packets in reverse chronological order. |
| `simulate_scheduler.py` / `_v2.py` | Offline simulators of the WTF-PAD scheduler — used to validate the algorithm predicts the right overhead distribution before touching the live proxy. |
| `overhead_analysis.py` | Measures on-wire bandwidth overhead of defended trace sets relative to per-URL undefended baselines. |
| `make_constrained_traces.py` | Produces a 10% packet-sampled copy of a trace set with deterministic per-trace seeding. |

## Configuration

`config/config.yaml` controls:

```yaml
padding_strategies: [constant, adaptive, burst]
padding_overheads: [5, 10, 25, 50, 100]
classifiers: [dfnet]
n_gpus: {dfnet: 1}
n_threads: {dfnet: 2}
n_repetitions: 10
```

Live WTF-PAD parameters are set through environment variables on the proxy
side (see `../fetch-any-quic/docker/client/proxy-app/main.go`):

```
WTFPAD_ENABLED=1
WTFPAD_HISTOGRAM=5,10,15,25        # inter-packet delay bins (ms)
WTFPAD_RANDOMIZED=1                 # random sampling + jitter
WTFPAD_OVERHEAD=1.2                 # ratio cap (when used)
WTFPAD_MAX_PADDING_BYTES=588000     # absolute byte cap (bounded regime)
WTFPAD_INITIAL_BURST=8              # post-handshake burst packets
WTFPAD_BURST_ON_IDLE=4              # burst packets on idle timeout
```

## Running the Workflow

### Full Snakemake pipeline (simulated strategies):

```bash
cd workflows/adaptive-padding-mechanism
snakemake --cores 8
```

### Dry run to check the DAG:

```bash
snakemake -n
```

### Specific target:

```bash
snakemake padding_pr_curve
```

### Phase 1 DFNet evaluation (unbounded):

```bash
cd workflows/adaptive-padding-mechanism
source venv/bin/activate
python3 evaluate_phase1.py --traces-dir ../fetch-any-quic/results/traces/saved
```

### Phase 1 DFNet evaluation (bounded 120%):

```bash
python3 simulate_bounded_overhead.py \
    --traces-dir ../fetch-any-quic/results/traces/saved \
    --defended-prefix v8-improved120-run \
    --undefended-prefix undefended-run \
    --target-overhead 1.2 \
    --out-dir ../fetch-any-quic/results/traces/saved \
    --out-prefix v8-simulated120-run

python3 evaluate_phase1_simulated120.py \
    --traces-dir ../fetch-any-quic/results/traces/saved
```

## Four-Scenario Evaluation

Every live defence (bounded and unbounded) is evaluated in the same four
scenarios:

| # | Train | Test | Question answered |
|---|---|---|---|
| 1 | Undefended | Undefended | What is the attack baseline? |
| 2 | Defended | Defended | How effective is the defence when the attacker trains on it? |
| 3 | Undefended | Defended | Can a naive attacker classify defended traffic? |
| 4 | Defended | Undefended | Do defence-learned features generalise to clean traffic? |

All use 5-fold stratified cross-validation with a global seed of 79.

## Output

Results are written under `results/`:

- `results/phase1/phase1-results.json` — per-fold metrics for unbounded
- `results/phase1-simulated120/phase1-results.json` — per-fold metrics for bounded 120%
- `results/phase1/figures/` — PR-curve, bar-chart, and box-plot PDFs
- `results/plots/padding-vs-accuracy-pr.pgf` — comparison PR curve
- `results/plots/padding-overhead-analysis.pgf` — overhead–accuracy curve

## Integration

- **Input:** HDF5 traces from `../fetch-any-quic/results/traces/saved/`
- **Shared utilities:** `../common/scripts/evaluate-classifier`
- **Cross-workflow comparisons:** results are directly comparable with
  `../removing-control-packets/`

## See Also

- Repository-level [`../../README.md`](../../README.md) — project overview.
- [`../../docs/`](../../docs/) — analysis reports, bug investigations, evaluation plans.
- [`../../CHANGES_SUMMARY.md`](../../CHANGES_SUMMARY.md) — all changes vs. upstream PETS 2021.
