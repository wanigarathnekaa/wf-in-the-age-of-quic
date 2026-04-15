# Adaptive Padding Defences for Website Fingerprinting on QUIC

This repository contains the code, workflows, and analysis for an undergraduate
dissertation that extends the PETS 2021 work of Smith et al.,
*["Website Fingerprinting in the Age of QUIC"](#upstream-credits)*, with a
**live transport-layer WTF-PAD defence** implemented in a custom `quic-go`
fork and evaluated against the DeepFingerprinting (DFNet) classifier.

To the best of our knowledge, this is the **first implementation and
evaluation of a live WTF-PAD defence at the QUIC transport layer** against a
deep-learning website fingerprinting attack.

---

## Key Results

DFNet 5-fold stratified cross-validation on 44 monitored QUIC websites (3,160
undefended + 4,419 defended traces):

| Configuration | Overhead | DFNet Accuracy | Reduction | $p$-value |
|---|:-:|:-:|:-:|:-:|
| **Undefended baseline** | 0% | **97.8% ± 0.2%** | — | — |
| **Bounded WTF-PAD** | ~120% | **91.9% ± 1.8%** | −6.0 pp | 0.003 ** |
| **Unbounded WTF-PAD** (upper bound) | ~4,000–10,000% | **63.6% ± 17.4%** | −34.2 pp | 0.0043 ** |
| Simulated 10% post-processing (constant / adaptive / burst) | 10% | ≥97.9% | <0.5 pp | n.s. |

**Cross-condition:** a DFNet model trained on undefended traffic achieves
2.7% (unbounded) / ~5% (bounded) on defended traces — indistinguishable
from random chance for 44 classes. The live defence fundamentally transforms
the feature distribution, not just adds noise.

See [`docs/phase1-evaluation-results-final.md`](docs/phase1-evaluation-results-final.md)
for the full per-fold breakdown and
[`docs/defense-configuration-comparison.md`](docs/defense-configuration-comparison.md)
for the configuration matrix.

---

## Repository Structure

```
wf-in-the-age-of-quic/
├── README.md                              <- this file
├── CHANGES_SUMMARY.md                     <- summary of all changes vs. upstream
├── docs/                                  <- analysis reports & bug investigations
│   ├── phase1-evaluation-results-final.md
│   ├── defense-configuration-comparison.md
│   ├── wtfpad-cap-violation-bug-report.md
│   └── ...
├── configs/                               <- matplotlib / style configs
├── requirements.txt
└── workflows/
    ├── adaptive-padding-mechanism/        <- NEW: defence evaluation pipeline
    │   ├── Snakefile
    │   ├── evaluate_phase1.py
    │   ├── evaluate_phase1_simulated120.py
    │   ├── simulate_bounded_overhead.py
    │   ├── overhead_analysis.py
    │   └── README.md
    ├── fetch-any-quic/                    <- MODIFIED: trace collection
    │   └── docker/client/
    │       ├── proxy-app/main.go           <- env-var-driven WTF-PAD config
    │       └── quic-go-custom/             <- custom scheduler (server-side)
    ├── identify-quic-sites/               <- domain scanning (upstream + fixes)
    ├── removing-control-packets/          <- upstream
    ├── generalisability-analysis/         <- upstream
    ├── single-and-mixed-analyses/         <- upstream
    ├── distinguish-protocol/              <- upstream
    └── common/                            <- shared classifiers & utilities
```

---

## The Thesis Contribution

### 1. Live WTF-PAD at the QUIC Transport Layer

A histogram-driven adaptive padding scheduler runs inside a custom
`quic-go` fork (on the server at
`workflows/fetch-any-quic/docker/client/quic-go-custom/connection.go`). Two
operating regimes share the same scheduler:

- **Unbounded** — histogram-driven padding, post-handshake initial burst, and
  burst-on-idle injection all fire without any cap. Establishes the privacy
  upper bound at the cost of extreme overhead.
- **Bounded (120% cap)** — the same scheduler with byte-accurate cap
  enforcement: on every prospective dummy emission, the scheduler compares
  cumulative padding bytes against a configured ceiling relative to real
  payload bytes and suppresses the dummy if the cap would be exceeded.

Both regimes are driven by `WTFPAD_*` environment variables read by the proxy
at startup (see [`workflows/fetch-any-quic/docker/client/proxy-app/main.go`](workflows/fetch-any-quic/docker/client/proxy-app/main.go)).

### 2. Four-Scenario DFNet Evaluation

The `adaptive-padding-mechanism` workflow runs each defence in four scenarios:

| # | Train On | Test On | Measures |
|---|---|---|---|
| 1 | Undefended | Undefended | Attack baseline |
| 2 | Defended | Defended | Defence effectiveness (attacker knows the defence) |
| 3 | Undefended | Defended | Naive attacker (no knowledge of defence) |
| 4 | Defended | Undefended | Cross-condition generalisation |

All using 5-fold stratified CV, deterministic seeding, and paired $t$-tests
against the baseline for statistical significance.

### 3. Simulated Post-Processing Comparisons

Three simulated padding strategies (constant, adaptive, burst) are applied as
post-processing to the undefended traces at 10% overhead, providing baselines
that isolate the effect of each padding dimension (sizes / dummies / burst
regions) without the confounding effect of real timing modification.

---

## Defence Configurations Evaluated

| Config | Proxy binary | Overhead | Histogram | Scheduling | Cap | Notes |
|---|---|:-:|---|---|:-:|---|
| **Undefended** | `quic-proxy-nopad` | 0% | — | — | — | Baseline |
| Simulated 10% (constant / adaptive / burst) | n/a | 10% | — | — | — | Post-processing on undefended traces |
| **Unbounded WTF-PAD** | `quic-proxy-v8-fix3` | ~4,000–10,000% | `[5,10,15,25] ms` | Randomised + jitter | None | Privacy upper bound |
| **Bounded WTF-PAD (120%)** | `quic-proxy-v12-abscap` (live) / subsampled | ~120% | `[5,10,15,25] ms` | Randomised + jitter | Byte-accurate | Deployable point |

Full details in [`docs/defense-configuration-comparison.md`](docs/defense-configuration-comparison.md).

---

## How to Reproduce

### Prerequisites

- Bash, Python 3.7+, Snakemake ≥ 6.0
- Docker ≥ 20, WireGuard (kernel module)
- Go 1.23 (for rebuilding the custom `quic-go` fork + proxy)
- PyTorch (CPU is fine for DFNet on the 44-class dataset)

See [`requirements.txt`](requirements.txt) for Python dependencies.

### Running the Adaptive Padding Evaluation

```bash
cd workflows/adaptive-padding-mechanism
snakemake --cores 4
```

See the workflow's [`README.md`](workflows/adaptive-padding-mechanism/README.md)
for detailed invocation, script descriptions, and output locations.

### Collecting New Traces

The WTF-PAD-enabled traces are collected through Docker containers driving
a Selenium-automated Chromium, tunnelled via WireGuard to a gateway in
Singapore. Collection scripts under `workflows/fetch-any-quic/collect-*.sh`
automate multi-run capture on the server. See
[`docs/defense-configuration-comparison.md`](docs/defense-configuration-comparison.md)
for the `WTFPAD_*` environment variables the proxy recognises.

---

## Server Infrastructure

Experiments were run on `cloudnet-s09` (Debian x86_64) with the following
layout:

- **Code:** `~/wf-in-the-age-of-quic/` (this repo, synced)
- **Traces:** `~/wf-in-the-age-of-quic/workflows/fetch-any-quic/results/traces/saved/`
- **Results:** `~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/results/`
- **Gateway:** WireGuard tunnel to `152.42.247.71` (DigitalOcean, Singapore)

---

## Technology Stack

| Component | Technology |
|---|---|
| Workflow orchestration | Snakemake ≥ 6.0 |
| Classifier | DFNet (PyTorch, 1D-CNN, 5M params) |
| Trace storage | HDF5 (h5py) |
| QUIC transport | `quic-go` v0.42.0 (custom fork with WTF-PAD) |
| Browser automation | Chromium 83 + Selenium WebDriver |
| Container runtime | Docker ≥ 20 |
| VPN | WireGuard (kernel) |
| Numerical | NumPy, scikit-learn |
| Visualisation | Matplotlib |

---

## Licence

The code and associated data are released under an MIT licence; see
[`LICENCE`](LICENCE).

---

## Upstream Credits

This repository is a fork of the code accompanying:

> J. P. Smith, P. Mittal, and A. Perrig.
> **Website Fingerprinting in the Age of QUIC.**
> *Proceedings on Privacy Enhancing Technologies* 2021(2), pp. 48–69.

The original README, data availability statements, paper-to-workflow mapping,
and reproducibility instructions for the upstream PETS 2021 results are
preserved as an appendix below.

<details>
<summary><strong>Click to expand: Upstream PETS 2021 README</strong></summary>

### Data Availability (Upstream)

- [**quic-wf-core.tgz (831 MB)**](https://doi.org/10.3929/ethz-b-000456101):
  - Domains used for scanning and scan results (CSV with headers).
  - Open-world dataset (HDF5) with class/protocol/VPN-location labels, signed
    size arrays and timestamps, packets below 175 bytes removed.
- [**quic-wf-raw.tar (28 GB)**](https://doi.org/10.3929/ethz-b-000456101):
  - Raw fetch QUIC and TCP traces plus metadata (JSON stream of objects:
    `url, final_url, status, protocol, packets, http_trace`).

> A QUIC trace refers to a WireGuard tunnel trace containing a mixture of
> QUIC and TCP packets for a web page requested over QUIC.

### Mapping of Paper Sections to Workflows (Upstream)

| Paper Section | Workflows |
|---|---|
| 4. Combined QUIC-TCP Dataset | `identify-quic-sites` / `fetch-any-quic` |
| 6. From TCP to QUIC | `generalisability-analysis` / `single-and-mixed-analyses` |
| 7. Joint Classification of QUIC and TCP | `single-and-mixed-analyses` / `distinguish-protocol` |
| 8. Remove Control Packets | `removing-control-packets` |

See the `notebooks/` directory inside each workflow for figure/table generators.

</details>
