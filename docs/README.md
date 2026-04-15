# Documentation

Analysis reports, bug investigations, and evaluation plans for the adaptive padding
defence extension of *Website Fingerprinting in the Age of QUIC*.

## Evaluation Reports

| File | Description |
|---|---|
| [`phase1-evaluation-results.md`](./phase1-evaluation-results.md) | Initial Phase 1 DFNet evaluation (5 runs, early results). |
| [`phase1-evaluation-results-final.md`](./phase1-evaluation-results-final.md) | Final Phase 1 server run (10 runs) — **authoritative unbounded result: 97.8% → 63.6% (p = 0.0043)**. Includes per-fold breakdown, cross-condition scenarios, and caveats on the cap bug. |

## Defence Configuration & Planning

| File | Description |
|---|---|
| [`defense-configuration-comparison.md`](./defense-configuration-comparison.md) | Side-by-side comparison of the four evaluated WTF-PAD proxy configurations (undefended, defended 10%, WTF-PAD 75%, improved 120%) with parameter tables and proxy binary lineage. |
| [`cross-defense-evaluation-plan.md`](./cross-defense-evaluation-plan.md) | Cross-condition evaluation design: same-condition vs. cross-defence scenarios, scoring methodology. |

## Bug Reports & Fixes

| File | Description |
|---|---|
| [`wtfpad-padding-issue-analysis.md`](./wtfpad-padding-issue-analysis.md) | Root-cause investigation of why WTF-PAD padding wasn't visible on the wire (eth0 vs. wg0 capture interface + timer-wake bug). |
| [`wtfpad-cap-violation-bug-report.md`](./wtfpad-cap-violation-bug-report.md) | Detailed analysis of the overhead cap violation (measured +4,000% to +10,000% instead of the intended +120%). Documents the three compounding bugs in `connection.go` that disabled the cap and the byte-accurate fix. |

## Related Documents

- [`../CHANGES_SUMMARY.md`](../CHANGES_SUMMARY.md) — Summary of all code changes from the upstream PETS 2021 baseline.
- [`../workflows/adaptive-padding-mechanism/README.md`](../workflows/adaptive-padding-mechanism/README.md) — Workflow-level README for the adaptive padding evaluation pipeline.
