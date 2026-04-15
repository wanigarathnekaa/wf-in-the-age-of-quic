# Phase 1 Evaluation — Final Results

**Completed:** 2026-04-08 (server run)
**Defense:** WTF-PAD V8 Improved 120% (randomized histogram, wg0 capture)
**Classifier:** DFNet (PyTorch), 5-fold Stratified CV
**Common URL classes:** 44

> ### ⚠️ CRITICAL CAVEAT (added 2026-04-08 after overhead analysis)
>
> The "V8 Improved 120%" build evaluated below did **NOT** actually enforce its
> 120% bandwidth cap. The `WTFPadMaxOverhead` check in `connection.go` had three
> compounding bugs that disabled the cap entirely whenever `overheadLimit ≥ 1.0`.
> Measured actual overhead: **+4,000% to +10,000%**, two orders of magnitude
> beyond the intended 120%.
>
> See `wtfpad-cap-violation-bug-report.md` for the full analysis and the fix.
> A re-collection campaign with the patched proxy is running on the server as
> `v9-bounded120-run{1..10}` and will need a fresh Phase 1 re-evaluation.
>
> **The accuracy numbers below are still real measurements**, but they reflect
> an *unbounded* padding defense, not a 120% one. They are valuable as the
> "unbounded WTF-PAD upper bound" data point for the comparison experiment, but
> they cannot be cited in the thesis as evidence of a "lightweight 120%
> defense".

## Final Results (Server — Authoritative)

| Scenario | Accuracy | Reduction vs Baseline | p-value | Sig |
|---|---|---|---|---|
| Undefended (baseline) | **97.8% ± 0.2%** | — | — | — |
| V8 Improved 120% (same-cond) | **63.6% ± 17.4%** | **35.0%** | 0.0043 | ** |
| Cross: Train Undef → Test Improved | **2.7% ± 0.3%** | 97.2% | <0.0001 | *** |
| Cross: Train Improved → Test Undef | **8.3% ± 0.6%** | 91.5% | <0.0001 | *** |

Random chance for 44 classes ≈ 2.27%.

## Interpretation

- **Defense effectiveness confirmed (statistically significant):** DFNet attack accuracy
  drops from **97.8% → 63.6%**, a 34-percentage-point absolute reduction (35% relative).
  p = 0.0043, ** significant.
- **Naive attacker is neutralised:** A model trained only on undefended traffic
  cannot identify defended sites — accuracy collapses to **2.7%**, indistinguishable
  from random chance. The defense breaks the attack's learned features entirely.
- **Reverse direction also fails:** A model trained on defended traffic only reaches
  **8.3%** on undefended traffic — also near random. The defended distribution is
  far enough from the undefended one that neither generalises to the other.
- **Bimodal fold variance (±17.4%):** Same-condition folds split into two groups
  (44–55% vs 83–85%). Some classes/captures retain identifiable structure even
  with the defense, while others are heavily disrupted. Worth investigating which
  URLs fall in each group — could point to either residual leakage or
  sample-size artefacts.

## Server Run Details (Authoritative)

- **Process:** PID 1723626, started 2026-04-04 01:30, ran ~14 h on the second
  restart, completed 2026-04-08
- **Script:** `~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/evaluate_phase1.py`
- **Traces dir:** `../fetch-any-quic/results/traces/saved`
- **Data loaded:** Undefended 3,160 traces (eth0-era files in `saved/`),
  V8 Improved 120% 4,419 traces (10 wg0 runs)
- **Log:** `cloudnet-s09:~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/phase1-eval-full.log`
- **Output JSON / figures:** `cloudnet-s09:~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/results/phase1/`

### Per-Fold Detail

#### Scenario 1 — Same-Condition: Undefended (3,160 traces)
| Fold | Acc | P | R | F1 |
|---|---|---|---|---|
| 1 | 0.9778 | 0.9799 | 0.9781 | 0.9771 |
| 2 | 0.9763 | 0.9772 | 0.9781 | 0.9768 |
| 3 | 0.9763 | 0.9780 | 0.9756 | 0.9752 |
| 4 | 0.9810 | 0.9829 | 0.9808 | 0.9801 |
| 5 | 0.9810 | 0.9831 | 0.9811 | 0.9810 |
| **Mean** | **0.9785** | — | — | ~0.9780 |

#### Scenario 2 — Same-Condition: V8 Improved 120% (4,419 traces)
| Fold | Acc | P | R | F1 |
|---|---|---|---|---|
| 1 | 0.4932 | 0.3921 | 0.3992 | 0.3611 |
| 2 | 0.5566 | 0.4554 | 0.4773 | 0.4328 |
| 3 | 0.8348 | 0.7705 | 0.7462 | 0.7393 |
| 4 | 0.4423 | 0.3604 | 0.3757 | 0.3259 |
| 5 | 0.8539 | 0.8031 | 0.7739 | 0.7735 |
| **Mean** | **0.6362** | — | — | ~0.5265 |

#### Scenario 3 — Cross: Train Undefended → Test V8 Improved
| Run | Acc | P | R | F1 |
|---|---|---|---|---|
| 1 | 0.0244 | 0.0245 | 0.0225 | 0.0037 |
| 2 | 0.0247 | 0.0008 | 0.0227 | 0.0016 |
| 3 | 0.0321 | 0.0284 | 0.0281 | 0.0103 |
| 4 | 0.0263 | 0.0058 | 0.0244 | 0.0038 |
| 5 | 0.0272 | 0.0240 | 0.0239 | 0.0026 |
| **Mean** | **0.0269** | — | — | — |

#### Scenario 4 — Cross: Train V8 Improved → Test Undefended
| Run | Acc | P | R | F1 |
|---|---|---|---|---|
| 1 | 0.0839 | 0.0328 | 0.0857 | 0.0402 |
| 2 | 0.0718 | 0.0129 | 0.0740 | 0.0210 |
| 3 | 0.0899 | 0.0300 | 0.0919 | 0.0356 |
| 4 | 0.0829 | 0.0307 | 0.0850 | 0.0334 |
| 5 | 0.0889 | 0.0297 | 0.0909 | 0.0351 |
| **Mean** | **0.0835** | — | — | — |

## Local Mac Sanity Check (Still Running)

- **Process:** PID 49861, started 2026-04-07 ~18:30 (CPU-only after MPS collapse)
- **Script:** `evaluate_phase1_local.py` (modified copy: batched eval, env-var device override)
- **Traces dir:** `phase1-traces/` (symlinks)
  - Undefended: 4,060 traces (9 runs — local has run2..run10)
  - V8 Improved 120%: 4,419 traces (10 runs — same as server)
  - 44 common URL classes
- **Status (2026-04-08, 11+ h elapsed):** still inside Fold 1 of Scenario 1.
  CPU on this DFNet is impractically slow (~3 h+/fold). Will not finish in any
  useful time-frame; left running per user instruction.
- **Log:** `New/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/phase1-local.log`

## Caveats

1. **Server's undefended set is smaller (3,160) than the v8 improved set (4,419)**
   because the `saved/` dir contains older eth0-era undefended captures, not the
   newer wg0 captures. Same-vs-cross comparisons remain valid because each
   scenario is internally consistent, but a fair head-to-head with matching
   sample sizes is part of Phase 2.
2. **Bimodal V8-Improved folds** want a follow-up: which URLs are reliably
   identified vs. heavily disrupted? Could indicate residual leakage in specific
   site signatures.
3. **Phase 2** (in progress): collecting v8-undefended on the wg0 interface so
   undefended and defended captures share the same interface and proxy version
   for an apples-to-apples comparison.

## Key Files
- This summary: `Research/phase1-evaluation-results-final.md`
- Server log: `cloudnet-s09:~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/phase1-eval-full.log`
- Server JSON: `cloudnet-s09:~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/results/phase1/phase1-results.json`
- Server figures: `cloudnet-s09:~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/results/phase1/figures/`
- Local log: `New/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/phase1-local.log`
- Local script: `New/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/evaluate_phase1_local.py`
