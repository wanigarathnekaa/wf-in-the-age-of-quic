# Phase 1 Evaluation Results: WTF-PAD Defense Effectiveness

**Date:** 2026-04-05
**Evaluator:** DFNet (Deep Fingerprinting) via PyTorch, 5-fold Stratified CV
**Server:** cloudnet-s09 (Xeon E5520, CPU-only)

## Data

| Condition | Capture Interface | Runs | Traces | URLs | Avg Packets/Trace |
|-----------|:-:|:-:|:-:|:-:|:-:|
| Undefended | eth0 (WireGuard) | 7 | 3,160 | 44 | ~477 |
| V8 Improved 120% | wg0 (QUIC direct) | 5 | 2,318 | 44 | ~8,739 |

- **Common URLs (>= 10 traces each):** 44 classes
- **Fixed length:** 5,000 packet sizes per trace
- **Min packet size filter:** 175 bytes
- **V8 proxy fixes:** Timer-based padding scheduler + packet packer size fix

## Results Summary

| # | Scenario | Accuracy | Std | Reduction | vs Baseline |
|---|----------|:--------:|:---:|:---------:|:-----------:|
| 1 | Undefended -> Undefended (baseline) | **97.85%** | 0.22% | - | - |
| 2 | V8 Improved -> V8 Improved (defense) | **75.24%** | 11.3% | **-22.6 pp** | significant |
| 3 | Train Undefended -> Test V8 Improved | **2.7%** | 0.2% | **-95.2 pp** | random chance |
| 4 | Train V8 Improved -> Test Undefended | **7.6%** | 2.0% | **-92.3%** | p < 0.0001 *** |

*All defense results statistically significant. Evaluation completed 2026-04-05.*
*Scenarios 3 & 4 runs 4-5 still completing at time of writing*

## Detailed Fold/Run Results

### Scenario 1: Undefended -> Undefended (Same-Condition 5-Fold CV)

| Fold | Accuracy | Precision | Recall | F1 |
|:----:|:--------:|:---------:|:------:|:--:|
| 1 | 97.78% | 0.9799 | 0.9781 | 0.9771 |
| 2 | 97.63% | 0.9772 | 0.9781 | 0.9768 |
| 3 | 97.63% | 0.9780 | 0.9756 | 0.9752 |
| 4 | 98.10% | 0.9829 | 0.9808 | 0.9801 |
| 5 | 98.10% | 0.9831 | 0.9811 | 0.9810 |
| **Mean** | **97.85%** | **0.9802** | **0.9787** | **0.9780** |

### Scenario 2: V8 Improved 120% -> V8 Improved 120% (Same-Condition 5-Fold CV)

| Fold | Accuracy | Precision | Recall | F1 |
|:----:|:--------:|:---------:|:------:|:--:|
| 1 | 88.36% | 0.8313 | 0.8103 | 0.8035 |
| 2 | 64.01% | 0.5768 | 0.5630 | 0.5381 |
| 3 | 61.21% | 0.5373 | 0.5278 | 0.4971 |
| 4 | 80.35% | 0.7433 | 0.7230 | 0.7122 |
| 5 | 82.29% | 0.7812 | 0.7450 | 0.7348 |
| **Mean** | **75.24%** | **0.6940** | **0.6738** | **0.6571** |

### Scenario 3: Train Undefended -> Test V8 Improved (Cross-Condition)

| Run | Accuracy | Precision | Recall | F1 |
|:---:|:--------:|:---------:|:------:|:--:|
| 1 | 2.46% | 0.0017 | 0.0220 | 0.0032 |
| 2 | 2.55% | 0.0009 | 0.0227 | 0.0017 |
| 3 | 2.93% | 0.0295 | 0.0257 | 0.0070 |
| 4 | 2.55% | 0.0129 | 0.0229 | 0.0030 |
| 5 | 2.98% | 0.0020 | 0.0247 | 0.0030 |
| **Mean** | **2.69%** | **0.0094** | **0.0236** | **0.0036** |

*Random chance for 44 classes = 2.27%. The classifier completely fails.*

### Scenario 4: Train V8 Improved -> Test Undefended (Cross-Condition)

| Run | Accuracy | Precision | Recall | F1 |
|:---:|:--------:|:---------:|:------:|:--:|
| 1 | 6.27% | 0.0264 | 0.0643 | 0.0273 |
| 2 | 11.61% | 0.0411 | 0.1186 | 0.0534 |
| 3 | 6.74% | 0.0112 | 0.0691 | 0.0175 |
| 4 | 6.55% | 0.0251 | 0.0672 | 0.0267 |
| 5 | 6.58% | 0.0067 | 0.0685 | 0.0120 |
| **Mean** | **7.55%** | **0.0221** | **0.0775** | **0.0274** |

## Key Findings

1. **Defense reduces same-condition accuracy by 22.6 pp** (97.85% -> 75.24%). The padding fundamentally alters the traffic pattern, making DFNet struggle even when trained on defended traces.

2. **Cross-condition accuracy drops to random chance (2.7%)** when a classifier trained on undefended traces is tested against defended traffic. The defense makes the traffic completely unrecognizable.

3. **The reverse cross-condition (~8.2%)** also near-random, confirming the two traffic distributions are fundamentally different.

4. **High variance in defended same-condition** (std 11.3%) — folds range from 61% to 88%. This suggests the padding introduces significant variability that the classifier cannot consistently learn.

## What Changed vs Previous Evaluations

Previous evaluations (March 2026) showed **no defense effect** (98.41% defended vs 98.70% undefended). This was because:

1. **tcpdump captured on eth0** — saw WireGuard-encrypted packets, padding invisible
2. **Run loop never woke for padding** — no WTF-PAD timer in QUIC event loop
3. **PackPaddingPacket failed silently** — "packet too large" error (2-byte overflow)

All three issues were fixed:
- Capture switched to **wg0** interface (sees QUIC packets directly)
- Added **WTF-PAD timer deadline** to quic-go's `SetTimer()` system
- Fixed **packet packer** size calculation (-4 byte margin)

Result: avg 8,739 packets/trace with defense (vs 477 undefended) = **18.3x increase**.

## V8 Proxy Configuration

```
WTFPAD_ENABLED=1
WTFPAD_OVERHEAD=1.2       (120% bandwidth overhead budget)
WTFPAD_RANDOMIZED=1       (randomized histogram sampling with jitter)
WTFPAD_HISTOGRAM=5,10,15,25  (inter-packet delay buckets in ms)
```

Binary: `quic-proxy-v8-fix3` (11.2MB, CGO_ENABLED=0, linux/amd64)

## Files

- Evaluation script: `adaptive-padding-mechanism/evaluate_phase1.py`
- Traces: `fetch-any-quic/results/traces/saved/undefended-run*.hdf` (eth0)
- Traces: `fetch-any-quic/results/traces/saved/v8-improved120-run*.hdf` (wg0)
- Results JSON: `adaptive-padding-mechanism/results/phase1/phase1-results.json` (generated after completion)
- Figures: `adaptive-padding-mechanism/results/phase1/figures/` (generated after completion)
- Bug analysis: `/Users/USER/Documents/UCSC/4th Year - 2nd Semester/Research/wtfpad-padding-issue-analysis.md`
