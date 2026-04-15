# Improved WTF-PAD Proxy Debug Results

**Date:** 2026-03-22/23
**Goal:** Identify why improved proxy gets only 18-19 URLs vs old proxy's 42-48

## Summary

The improved WTF-PAD proxy (randomized histogram sampling) consistently captures only 18 URLs per batch (1 trace each), while the original deterministic proxy captures 42+ URLs (2+ traces each). Multiple fixes were attempted.

## Test Results

### Baseline: Old wtfpad75 binary (deterministic, 75% overhead)
- **Promoted URLs: 42**
- **Promotions per URL: ~2 each** (retries succeed)
- **Failed 3x: 5** (sites actually down)
- Histogram: [10, 25, 50, 100]ms, deterministic cycling
- Binary: `/tmp/quic-proxy-wtfpad75` (10.4MB, Mar 6)

### Test 1: Improved proxy, 200% overhead
- Config: `OVERHEAD=2.0, RANDOMIZED=1, RANDOM_SIZES=1, FRONT_LOAD=3.0, HISTOGRAM=5,10,15,25`
- **Promoted URLs: 19** (Run 1: 31, Runs 2-3: 19)
- **Promotions per URL: 1 each** (only first attempt works)
- Binary: `/tmp/quic-proxy-improved` (11.2MB, Mar 20)

### Test 2: Improved proxy, 120% overhead
- Config: `OVERHEAD=1.2, RANDOMIZED=1, RANDOM_SIZES=1, FRONT_LOAD=3.0, HISTOGRAM=5,10,15,25`
- **Promoted URLs: 18**
- **Promotions per URL: 1 each**
- Same pattern as 200% — overhead level doesn't matter

### Test 3: Improved proxy, 75% overhead (same as old)
- Config: `OVERHEAD=0.75, RANDOMIZED=1, RANDOM_SIZES=1, FRONT_LOAD=3.0, HISTOGRAM=5,10,15,25`
- **Promoted URLs: 17**
- **Promotions per URL: 1 each**
- Same pattern — confirms overhead isn't the issue

### Test 4: Improved proxy, randomized ONLY (no var sizes, no front-load)
- Config: `OVERHEAD=0.75, RANDOMIZED=1, RANDOM_SIZES=0, FRONT_LOAD=0, HISTOGRAM=5,10,15,25`
- **Promoted URLs: 17**
- **Promotions per URL: 1 each**
- Same pattern — extra features (var sizes, front-load) aren't the issue

### Test 5: Improved proxy with OLD histogram values
- Config: `OVERHEAD=0.75, RANDOMIZED=1, RANDOM_SIZES=0, FRONT_LOAD=0, HISTOGRAM=10,25,50,100`
- **Promoted URLs: 18**
- **Promotions per URL: 1 each**
- Same pattern — histogram values don't matter

### Test 6: 60s timeout (instead of 30s)
- Config: `OVERHEAD=2.0, RANDOMIZED=1, timeout=60s`
- **Promoted URLs: 14** (WORSE!)
- Longer timeout lets Chrome see actual QUIC failure instead of timeout-with-traffic

## Code Fixes Attempted

### Fix 1: Update wtfPadLastPacketTime after padding (v2)
- Problem hypothesis: ShouldPad called in tight loop, elapsed always large → padding flood
- Fix: `c.wtfPadLastPacketTime = time.Now()` in sendPaddingPacket()
- **Result: No improvement** — still 18 URLs, 1 each

### Fix 2: Thread-safe rand (v3)
- Problem hypothesis: `rand.Rand` not thread-safe, data race corrupts rng
- Fix: Removed per-instance `*rand.Rand`, use global `rand.Intn()` / `rand.Float64()`
- **Result: No improvement** — still 18 URLs, 1 each

### Fix 3: Idle-period guard (v4)
- Problem hypothesis: Padding during idle periods exhausts overhead budget
- Fix: `if elapsed > 2*time.Second { return false }` in ShouldPad
- **Result: No improvement** — but Fix 1 caused padding to keep resetting the timer

### Fix 4: Separate real vs padding timestamps (v5)
- Problem hypothesis: Fix 1 + Fix 3 conflict — padding resets timer defeating idle guard
- Fix: Track `wtfPadLastRealPacketTime` separately from `wtfPadLastPacketTime`
- Use real packet time for idle detection, any-packet time for delay calculation
- **Result: Pending...**

## Key Observation

The **only** difference between working (old) and broken (improved) proxy:
- Old: `randomized: false` → uses `NewWTFPadScheduler`
- New: `randomized: true` → uses `NewImprovedWTFPadScheduler`

Both use same histogram, same overhead, same padding mechanism. The `randomized` flag enables:
1. Random index selection: `rand.Intn(len(histogram))` instead of `sentPackets % len`
2. Jitter: `0.7 + rand.Float64()*0.6` multiplier on delay

## The 18 Working URLs (common across all tests)
```
https://99exch.com
https://9gag.com
https://about.google
https://archiveofourown.org
https://bampt2.com
https://bit.ly
https://brave.com
https://churchcenter.com
https://claude.com
https://darkero.com
https://discord.com
https://ex.co
https://guard.io
https://gulfnews.com
https://hypixel.net
https://iterable.com
https://lolpol.com
https://nungxthai.me
```

## Original 47 URLs (from baseline undefended dataset)
All 47 work with old deterministic proxy, only 18 work with improved randomized proxy.
