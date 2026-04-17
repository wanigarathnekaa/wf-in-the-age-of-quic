# Project Status

*Last updated: 2026-04-17*

Research project: **Adaptive Padding Defences for Website Fingerprinting
on QUIC** — undergraduate dissertation extending Smith et al. (PETS 2021).

---

## Headline Result

DFNet (state-of-the-art deep-learning WF classifier) on 44 monitored QUIC
sites, 5-fold stratified CV:

| Configuration | Overhead | Accuracy | Reduction | $p$-value |
|---|:-:|:-:|:-:|:-:|
| Undefended (baseline) | 0% | 98.46% ± 0.24% | — | — |
| WTF-PAD 10% (Live) | 10% | 98.29% ± 0.33% | 0.3 pp | 0.703 (n.s.) |
| WTF-PAD 75%+Burst (Live) | 75% | 99.11% ± 0.30% | $-$0.4 pp | 0.262 (n.s.) |
| Bounded WTF-PAD (120% cap) | ~120% | **91.9% ± 1.8%** | 6.0 pp | **0.003** ** |
| Unbounded WTF-PAD (upper bound) | ~4k–10k% | **63.6% ± 17.4%** | 34.2 pp | **0.004** ** |

**Key finding:** the privacy–overhead curve on QUIC is flat below ~75% and
steeply non-linear above it. The first 75 pp of overhead buy no measurable
defence; a bounded 120% cap is the first deployable operating point with
statistically significant reduction; the uncapped regime establishes the
upper bound at prohibitive cost.

**Cross-condition:** a DFNet trained on undefended traces drops to 2.7%
(unbounded) and ~5% (bounded) on defended traffic — indistinguishable from
random for 44 classes. The defence moves the feature distribution rather
than adds noise.

---

## Work Completed

### Experimental
- [x] 10-run undefended trace collection (4,770 traces, 44 classes)
- [x] 10-run unbounded WTF-PAD collection (4,419 traces)
- [x] 10-run WTF-PAD 10% live collection (4,786 traces)
- [x] 10-run WTF-PAD 75%+Burst live collection (4,856 traces)
- [x] Bounded 120% dataset derivation (post-hoc subsampling, +120.4% mean overhead)
- [x] DFNet evaluation of all five configurations (5-fold stratified CV)
- [x] Cross-condition scenarios (3 of 4 per regime complete; 1 scenario still running)
- [x] Simulated post-processing strategies (constant, adaptive, burst) at 10%
- [x] Adversarial training-budget curve (10–80 traces/URL)
- [x] Overhead measurement and analysis

### Engineering
- [x] Custom `quic-go` fork with WTF-PAD scheduler in `connection.go` and cap enforcement
- [x] Packet packer overflow fix (2-byte MTU violation that silently zeroed padding output)
- [x] Env-var-driven proxy configuration (`buildWTFPadConfig()`)
- [x] Post-hoc subsampling script for the bounded 120% simulation
- [x] End-to-end Snakemake pipeline for the simulated strategies

### Writing
- [x] Thesis (88 pages, compiled, structurally complete)
- [x] IEEE paper draft (8 pages, compiled, 4 operating points covered)
- [x] Analysis reports under [`../../docs/`](../../docs/) (6 documents):
  bug investigations, cross-defence evaluation plan, defence configuration
  comparison, per-phase result summaries

### Repository
- [x] Directory restructure: `evaluations/`, `simulation/`, `figures/` subdirs
- [x] Stale scripts removed (6 superseded evaluations + legacy merger)
- [x] Analysis reports consolidated into `docs/`
- [x] `.gitignore` updated to exclude bulk results while preserving JSON summaries

---

## Work In Progress

### Data collection (parallel, server-side)
- Live v12 bounded-120% collection: **7/22 batches done** on run 1 (~23%);
  projected completion over the next week. Produces traces for a live (as
  opposed to post-hoc subsampled) bounded configuration.
- Scenario 4 of the bounded-120% cross-condition evaluation: **3/5 runs
  complete**; backfill on completion.

### Classifier generalisation
- Var-CNN cross-classifier evaluation against both bounded and unbounded
  trace sets — the single biggest lever remaining before submission, since
  it addresses the principal reviewer concern ("only one classifier").
  Planned next; runs on same hardware, uses same feature vector format.

---

## Planned (Pre-Submission)

Estimated two to three weeks of work on top of the already-done items:

1. Finish v12 live collection; verify bounded results agree with simulation
   within 1–2 percentage points.
2. Run Var-CNN on bounded and unbounded trace sets. Even a single-pass
   result is enough to disarm the single-classifier reviewer complaint.
3. Finish the one outstanding cross-condition scenario.
4. Short intermediate-overhead sweep (50\%, 200\%) to fill out the shape of
   the privacy-overhead curve between the two currently tested points (120\%
   and unbounded).
5. Package datasets for release (Zenodo DOI).
6. arXiv preprint.
7. PETS submission.

---

## Artefacts

| Artefact | Location | Size |
|---|---|:-:|
| Thesis PDF | `../../../../../DissertationThesis.../Thesis 2/main.pdf` | 88 pp |
| IEEE paper PDF | `../../../../IEEE-Paper/main.pdf` | 8 pp |
| Evaluation code | `evaluations/`, `simulation/`, `figures/` | ~9 k LOC |
| Reference JSON results | `results/*/*.json` | <50 KB total |
| Analysis reports | `../../docs/` | 6 documents |
| Change log vs. upstream | `../../CHANGES_SUMMARY.md` | — |
| Server-side proxy source | `../fetch-any-quic/docker/client/quic-go-custom/` (+ `proxy-app/main.go`) | — |

---

## Risks and Mitigations

| Risk | Current state | Mitigation |
|---|---|---|
| Bounded result derived via subsampling, not live collection | Acknowledged in thesis §5.4 and paper §IV.D | v12 live collection running in parallel; will cross-validate |
| Single classifier (DFNet only) | Known gap | Var-CNN pass scheduled before arXiv |
| Closed-world 44 classes | Narrow | Keep as scope limit; open-world listed in future work |
| Live v12 collection doesn't agree with simulation | Not yet measured | Compare on first completed run; if divergent, treat live numbers as definitive |

---

## Blocking Items

None. The submission narrative holds with the current numbers; remaining
work strengthens it but doesn't invalidate anything already written.
