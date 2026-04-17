# Reproducing the Results

This runbook walks from a clean clone to regenerated figures. If you only
want to check the reported numbers against committed JSON, jump to
[§7 Diffing Your Results](#7-diffing-your-results).

---

## 1. Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10+ | 3.12 tested on the author's server |
| Snakemake | ≥6.0 | `pip install snakemake` |
| PyTorch | ≥2.0 | CPU is fine for DFNet on 44 classes |
| h5py | ≥3.0 | HDF5 trace I/O |
| Docker | ≥20 | Only for re-running live trace collection |
| Go | 1.23 | Only for rebuilding the custom `quic-go` fork |
| Disk | ~8 GB | Traces + intermediate results |

Install the Python deps:
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Clone and Layout

```bash
git clone <repo-url> wf-in-the-age-of-quic
cd wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism
```

Expected layout:
```
workflows/adaptive-padding-mechanism/
├── evaluations/      # top-level evaluation scripts (entry points)
├── simulation/       # offline simulators and data-prep
├── figures/          # figure generation
├── scripts/          # Snakemake rule wrappers
├── notebooks/        # Jupyter
├── config/
└── results/          # outputs land here
```

---

## 3. Get the Data

The evaluations need HDF5 trace files under
`../fetch-any-quic/results/traces/saved/`. Two options:

**A) Pre-released dataset (once uploaded):** download from Zenodo (DOI TBD),
extract into `../fetch-any-quic/results/traces/saved/`.

**B) Collect fresh traces:** see
[`../fetch-any-quic/README.md`](../fetch-any-quic/README.md) — needs Docker,
WireGuard, and the custom `quic-go` proxy. A 10-run collection takes
~12 hours.

Expected trace files:
```
undefended-run{1..10}.hdf           # baseline
v8-improved120-run{1..10}.hdf       # unbounded WTF-PAD
v8-simulated120-run{1..10}.hdf      # bounded 120% (derived; see step 5B)
wtfpad10-run{1..10}.hdf             # WTF-PAD 10% live
wtfpad75burst-run{1..10}.hdf        # WTF-PAD 75%+Burst live
```

---

## 4. Quick Path — Headline Numbers

The four main-table results (undefended, WTF-PAD 10%, 75%+Burst, bounded
120%, unbounded) come out of three script invocations.

```bash
# 1. Unbounded WTF-PAD: 97.8% -> 63.6%, p = 0.004
python evaluations/phase1_unbounded.py \
    --traces-dir ../fetch-any-quic/results/traces/saved

# 2. Bounded 120% WTF-PAD: 97.8% -> 91.9%, p = 0.003
# Step 2a: derive bounded dataset by subsampling unbounded traces
python simulation/simulate_bounded_overhead.py \
    --traces-dir ../fetch-any-quic/results/traces/saved \
    --defended-prefix v8-improved120-run \
    --undefended-prefix undefended-run \
    --target-overhead 1.2 \
    --out-dir ../fetch-any-quic/results/traces/saved \
    --out-prefix v8-simulated120-run
# Step 2b: evaluate
python evaluations/phase1_simulated120.py \
    --traces-dir ../fetch-any-quic/results/traces/saved

# 3. Low-overhead defences (including WTF-PAD 10% and 75%+Burst)
python evaluations/reliable.py
```

JSON results land in:
- `results/phase1/phase1-results.json`
- `results/phase1-simulated120/phase1-results.json`
- `results/comparative/reliable-results.json`

---

## 5. Full Path — Simulated Strategies

The Snakemake pipeline reproduces the three simulated post-processing
strategies (constant, adaptive, burst) at five overhead levels (5, 10, 25,
50, 100\%) with 10 repetitions each — a total of 150 DFNet training runs.

```bash
snakemake --cores 8
```

On 8 cores this runs overnight. Outputs go to `results/{strategy}/` and
`results/plots/`.

Dry-run first if you want to see what would run:
```bash
snakemake --dry-run
```

---

## 6. Regenerate Figures

Once the evaluations and (optionally) the Snakemake pipeline have finished:

```bash
python figures/generate_paper_figures.py
python figures/generate_results_summary.py
```

Outputs:
- `results/comparative/figures/*.pdf` — paper-ready PDFs
- `results/comparative/figures/*.png` — screen-ready PNGs
- `results/RESULTS_SUMMARY.md` — aggregated text report

---

## 7. Diffing Your Results

Small JSON summaries are committed so you can check your numbers without
a full re-run. After you run the scripts in §4, compare:

```bash
diff <(jq -S . results/phase1/phase1-results.json) \
     <(git show HEAD:workflows/adaptive-padding-mechanism/results/phase1/phase1-results.json | jq -S .)
```

Expected match: same-condition accuracy within ±1 percentage point (DFNet
training has floating-point non-determinism; exact match is rare). If a
number differs by more than ~2 pp, something is off — check the data, then
the seed.

---

## 8. Expected Runtimes

| Stage | Hardware | Runtime |
|---|---|---|
| `phase1_unbounded.py` | CPU 8c (cloudnet-s09) | ~18 hours |
| `phase1_simulated120.py` | CPU 8c | ~15 hours |
| `reliable.py` | CPU 8c | ~10 hours |
| Snakemake (full simulated pipeline) | CPU 8c | ~20 hours |
| Figure regeneration | CPU | ~2 minutes |
| `simulate_bounded_overhead.py` | CPU | ~2 minutes |

GPU cuts the DFNet training runtimes by roughly 4–6×.

---

## 9. Minimal Smoke Test

If you want to check the pipeline parses without running a full evaluation:

```bash
# Snakemake DAG check
snakemake --dry-run

# Evaluation CLI check (should print help text)
python evaluations/phase1_unbounded.py --help

# Import check
python -c "import h5py, numpy, torch, sklearn; print('deps OK')"
```

---

## 10. When Something Breaks

- **`No such file: undefended-run1.hdf`** — traces not downloaded; see §3.
- **`CUDA out of memory`** — DFNet batch size is 128; drop to 64 in
  `evaluations/phase1_unbounded.py` if needed.
- **`Snakemake complains about missing rule input`** — wipe `.snakemake/`
  and retry; stale DAG state.
- **Numbers off by >2 pp from reference** — check `seed = 79` is being
  honoured and your trace file mix matches
  (`undefended-run*` needs 10 runs, not 7 or 8).

---

## See Also

- [`README.md`](README.md) — workflow overview and directory layout.
- [`STATUS.md`](STATUS.md) — current project status.
- [`../../CHANGES_SUMMARY.md`](../../CHANGES_SUMMARY.md) — all source changes vs. upstream PETS 2021.
