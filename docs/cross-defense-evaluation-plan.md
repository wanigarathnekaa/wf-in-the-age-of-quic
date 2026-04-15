# Cross-Defense Evaluation Plan

## Overview

This evaluation tests two dimensions of defense effectiveness:
1. **Same-condition**: How well does the defense reduce accuracy when the attacker knows the defense?
2. **Cross-condition**: How well does a classifier trained on one defense transfer to another?

## Data Available

| Condition | Prefix | Runs | ~Traces/Run | Config |
|-----------|--------|:----:|:-----------:|--------|
| Undefended | `undefended-run*` | 7 | 472 | No defense |
| Defended 10% | `defended-run*` | 8 | 479 | Deterministic, 10%, [10,25,50,100]ms |
| WTF-PAD 75% | `wtfpad75-run*` | 10 | 488 | Deterministic, 75%, [10,25,50,100]ms |
| **Improved 120%** | `improved120-run*` | **10** | **~555** | **Randomized, 120%, [5,10,15,25]ms** |

Common URLs across all conditions: **~43**

## Evaluation Scenarios

### A. Same-Condition (5-fold CV — attacker knows the defense)

| # | Train | Test | Purpose |
|---|-------|------|---------|
| 1 | Undefended | Undefended | Attack baseline (~98.7%) |
| 2 | WTF-PAD 75% | WTF-PAD 75% | Prior defense result |
| 3 | Improved 120% | Improved 120% | **Main result** — does randomized scheduling reduce accuracy? |

### B. Cross-Condition (attacker trained on wrong defense)

| # | Train | Test | Purpose |
|---|-------|------|---------|
| 4 | Improved 120% | WTF-PAD 75% | Randomized model vs deterministic traces |
| 5 | WTF-PAD 75% | Improved 120% | Deterministic model vs randomized traces |
| 6 | Undefended | Improved 120% | No-defense model vs best defense |
| 7 | Undefended | WTF-PAD 75% | No-defense model vs prior defense |

### C. Expected Results

**Same-condition:**
- Scenarios 1-3 measure the irreducible accuracy for each defense
- Even the best defense may only reduce accuracy by 2-10% when the attacker knows the defense

**Cross-condition (the key contribution):**
- Scenarios 4-5 should show **significant accuracy drops** (potentially 20-50%)
- This proves defense diversity matters — an attacker needs a separate classifier for each defense
- Scenarios 6-7 test the naive attacker who assumes no defense

## Script

`evaluate_cross_defense.py` on the server at:
```
~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism/evaluate_cross_defense.py
```

### Run command (after all 10 improved runs complete):
```bash
cd ~/wf-in-the-age-of-quic/workflows/adaptive-padding-mechanism
source ~/venv/bin/activate
nohup python evaluate_cross_defense.py \
    --traces-dir ../fetch-any-quic/results/traces/saved \
    > cross-defense-eval.log 2>&1 &
```

### Output:
- `results/cross-defense/cross-defense-results.json` — all metrics
- `results/cross-defense/figures/fig_same_condition.png` — same-condition bar chart
- `results/cross-defense/figures/fig_cross_defense_heatmap.png` — train/test accuracy matrix
- `results/cross-defense/figures/fig_all_scenarios.png` — combined comparison

## Research Contribution

This cross-defense evaluation supports two novel claims:

1. **Randomized scheduling is more effective than deterministic** — even at similar overhead, the unpredictable timing makes it harder for DFNet to learn stable features.

2. **Defense diversity breaks classifier transferability** — a real-world deployment that periodically changes its padding strategy forces attackers to continuously retrain, making WF attacks impractical at scale.

Both claims are testable with the 7 scenarios above and strengthen the paper beyond "X% accuracy reduction."
