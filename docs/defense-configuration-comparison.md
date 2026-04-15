# Defense Configuration Comparison

## Overview

Four WTF-PAD defense configurations are evaluated against DFNet (1D-CNN) website fingerprinting attacks on QUIC traffic. All traces are collected through the same pipeline: Chrome 83 (Docker) -> MITM proxy (Go/quic-go) -> WireGuard VPN (Singapore) -> target sites.

---

## Configuration Details

### 1. Undefended (Baseline)
| Property | Value |
|----------|-------|
| **Proxy binary** | `quic-proxy-nopad` |
| **WTF-PAD** | Disabled |
| **Overhead** | 0% |
| **Histogram** | N/A |
| **Scheduling** | N/A |
| **Description** | Raw QUIC traffic with no padding defense. Baseline for measuring DFNet classification accuracy. |

### 2. Defended 10% (Original WTF-PAD + Burst Post-Processing)
| Property | Value |
|----------|-------|
| **Proxy binary** | `quic-proxy-wtfpad75` (with burst post-processing applied after collection) |
| **WTF-PAD** | Enabled |
| **Overhead** | 10% |
| **Histogram** | `[10, 25, 50, 100]` ms |
| **Scheduling** | Deterministic cycling (`sentPackets % len(histogram)`) |
| **Post-processing** | Burst padding: power-of-2 quantization + dummy injection |
| **Description** | Original experiment. Low overhead with burst-based post-collection padding. Only 0.3% accuracy reduction (98.70% -> 98.41%, p=0.34) - **statistically insignificant**. |

### 3. WTF-PAD 75% (Deterministic, High Overhead)
| Property | Value |
|----------|-------|
| **Proxy binary** | `quic-proxy-wtfpad75` |
| **WTF-PAD** | Enabled |
| **Overhead** | 75% |
| **Histogram** | `[10, 25, 50, 100]` ms |
| **Scheduling** | Deterministic cycling (`sentPackets % len(histogram)`) |
| **Description** | Same deterministic scheduler as defended-10%, but with 7.5x higher overhead budget. Tests whether simply increasing overhead helps. Best result: 0.7% reduction (p=0.027) with Burst post-processing - marginal improvement. |

### 4. Improved WTF-PAD 120% (Randomized, Aggressive Histogram) -- NEW (v7)
| Property | Value |
|----------|-------|
| **Proxy binary** | `quic-proxy-v7` |
| **WTF-PAD** | Enabled |
| **Overhead** | 120% |
| **Histogram** | `[5, 10, 15, 25]` ms |
| **Scheduling** | **Randomized** sampling from histogram + **jitter** (0.7x - 1.3x) |
| **Description** | Improved defense addressing weaknesses of deterministic approach. Three key changes from previous configs (see below). |

---

## What Makes v7 (Improved 120%) Different?

### Change 1: Randomized Histogram Sampling
**Previous (deterministic):** Cycles through histogram bins in fixed order: 10ms -> 25ms -> 50ms -> 100ms -> 10ms -> ...
- Predictable pattern that DFNet can learn to recognize and subtract

**Improved (randomized):** Each padding delay is randomly sampled from the histogram, with +-30% jitter:
```go
idx := rand.Intn(len(histogram))        // random bin
baseDelay := histogram[idx]
jitter := 0.7 + rand.Float64()*0.6      // [0.7, 1.3]
targetDelay := baseDelay * jitter        // e.g., 10ms * 1.15 = 11.5ms
```
- Non-deterministic pattern that varies across connections and time
- Harder for classifiers to model and subtract

### Change 2: More Aggressive Histogram Values
**Previous:** `[10, 25, 50, 100]` ms — average delay 46.25ms between padding packets
**Improved:** `[5, 10, 15, 25]` ms — average delay 13.75ms between padding packets

The shorter delays fill more inter-packet gaps, especially the short gaps (5-25ms) that carry the most fingerprinting information in DFNet's 5000-element packet size sequences.

### Change 3: Higher Overhead Budget (120%)
**Previous:** 10% (defended) or 75% (wtfpad75) — padding is `sentPadding / totalPackets`
**Improved:** 120% — allows more padding packets per real packet, ensuring the aggressive histogram can actually be sustained throughout the connection

### Why These Changes Should Work
DFNet uses 5,000-element signed packet size sequences as features. The classifier learns:
- Packet burst patterns (timing of groups)
- Size distributions per direction
- Overall trace shape

Randomized scheduling with short delays injects unpredictable noise into all three dimensions. The 120% budget ensures sustained padding rather than running out early.

---

## Data Collection Summary

| Condition | Runs | Avg URLs/Run | Avg Traces/Run | Traces/URL | URLs (intersection) |
|-----------|:----:|:------------:|:--------------:|:----------:|:-------------------:|
| Undefended | 7 | 46.6 | 472 | ~10 | 46 |
| Defended 10% | 8 | 47.5 | 479 | ~10 | 47 |
| WTF-PAD 75% | 10 | 46.8 | 488 | ~10 | 45 |
| **Improved 120%** | **10 (collecting)** | **~42** | **~420** | **~10** | **TBD** |

**Note:** Improved 120% collection started on 2026-03-23. Estimated completion: ~Mar 27-28.

---

## Proxy Binary Lineage

| Binary | Size | Date | Source |
|--------|------|------|--------|
| `quic-proxy-nopad` | 10.4MB | Mar 11 | No WTF-PAD code |
| `quic-proxy-wtfpad75` | 10.4MB | Mar 6 | Deterministic `NewWTFPadScheduler` only |
| `quic-proxy-v7` | 11.2MB | Mar 23 | Adds `NewImprovedWTFPadScheduler` + env var config |

### Critical Fix in v7's main.go
Previous improved proxy builds (v1-v6) all failed (~18 URLs instead of ~42) due to **missing features in main.go** that the original working proxy had:

1. **`context.WithTimeout(20s)`** on each QUIC request — prevents goroutines from hanging forever on unresponsive endpoints
2. **`continue` after 502 errors** — keeps the HTTP CONNECT tunnel alive so Chrome can retry instead of killing the connection
3. **`resp.Proto = "HTTP/1.1"`** — required for Chrome 83 to correctly parse HTTP/3 responses proxied back as HTTP/1.1

v7 was built from the server's working main.go with env var support added on top.

---

## Evaluation Plan (After Collection)

1. **Filter all datasets to common URLs** — only URLs present in ALL conditions
2. **Run DFNet 5-fold stratified cross-validation** on each condition
3. **Paired t-tests** between conditions for statistical significance
4. **Compare:**
   - Undefended vs Improved 120% (main research question)
   - WTF-PAD 75% (deterministic) vs Improved 120% (randomized) — effect of randomization
   - Defended 10% vs Improved 120% — effect of overhead + strategy combined
