# WTF-PAD V8 `WTFPadMaxOverhead` Cap Violation — Bug Report

**Date:** 2026-04-08
**Discovered during:** Phase 1 overhead/performance analysis (RO5)
**Severity:** Critical — invalidates the "120% overhead" claim of the V8 Improved defense
**Affected file:** `wf-in-the-age-of-quic/workflows/fetch-any-quic/docker/client/quic-go-custom/connection.go`

## 1. Symptoms

The WTF-PAD V8 Improved defense was configured with `WTFPadMaxOverhead = 1.2`
(intended to cap padding at +120% of real bandwidth). The overhead analysis
script (`overhead_analysis.py`) measured the actual overhead by comparing
defended traces (`v8-improved120-run{1..10}`) against undefended traces, matching
per-URL.

| Comparison | n URLs | BW overhead (mean / median / p95) | Pkt overhead | Outgoing BW overhead |
|---|---|---|---|---|
| v8 vs v8 (wg0/v8 fair) | 43 | **+10,916% / +5,557% / +35,372%** | +4,515% | +60,663% |
| v8 vs eth0-undef (caveat: cross-interface) | 46 | **+7,687% / +4,505% / +26,177%** | +3,853% | +35,463% |

**Both comparisons agree:** the achieved overhead is **two orders of magnitude
above the 120% target**. The defense is essentially adding *unbounded* outgoing
padding, only limited by network/CPU. Incoming bandwidth is barely changed
(+3 / -20 %) — confirming that all the padding is server-to-client outgoing
dummies.

## 2. Root Cause

There are **three independent bugs** in `connection.go` that compound. The first
one alone is sufficient to disable the cap entirely.

### Bug #1 — Cap is mathematically impossible to trigger when `overheadLimit ≥ 1.0`

**Location:** `connection.go:262–272` (function `WTFPadScheduler.ShouldPad`)

```go
// connection.go:269–272
totalPackets := s.sentPackets + s.sentPadding
if totalPackets > 0 && float64(s.sentPadding)/float64(totalPackets) > s.overheadLimit {
    return false
}
```

The expression `float64(s.sentPadding) / float64(totalPackets)` is, by
construction, a fraction in `[0, 1]` (padding count divided by total of real +
padding). When `overheadLimit = 1.2`, the condition `fraction > 1.2` is **never
true**, so the cap **never fires** and padding is unbounded.

For the entire production "improved120" capture campaign (10 runs, 6,409 traces,
~63 GB of defended traffic), this branch of the cap was effectively dead code.

### Bug #2 — Even when `overheadLimit < 1.0`, the formula is the wrong quantity

The variable is named "overhead", the docs say "Max bandwidth overhead", and
the rest of the codebase treats `1.2` as "120 % bandwidth overhead". But the
formula computes `padding / (real + padding)`, which is the **padding
*share* of total**, not the **bandwidth overhead ratio**.

The correct definition of bandwidth overhead is:

```
overhead = (defended − undefended) / undefended
        = paddingBytes / realBytes
```

The implementation effectively uses:

```
fraction = paddingBytes / (realBytes + paddingBytes)
```

These are different quantities. Mapping:

| `padding/total` (current formula) | `padding/real` (true overhead) |
|---|---|
| 0.10 | +11 % |
| 0.50 | +100 % |
| 0.90 | +900 % |
| 0.99 | +9 900 % |

So even setting `overheadLimit = 0.5` would actually allow up to **+100 %**
overhead. The configured number does not mean what the user thinks it means.

### Bug #3 — Counter is packets, not bytes

**Location:** `connection.go:236–241` (struct definition), `289–296`
(`RecordPacket` / `RecordPadding`).

```go
// connection.go:236–241
type WTFPadScheduler struct {
    targetHistogram []time.Duration
    overheadLimit   float64
    sentPackets     int   // ← counts packets, not bytes
    sentPadding     int   // ← counts packets, not bytes
    randomized      bool
}
```

Real QUIC packets vary widely in size (often 50–500 bytes for outgoing
client→server traffic, larger for server→client responses). Padding packets are
fixed at MTU (~1452 bytes). A packet-count ratio therefore *underestimates* the
true byte ratio by the average size mismatch.

Empirical evidence from the v8-vs-v8 measurement:
- Outgoing **bandwidth** overhead: +60,663 %
- Outgoing **packet-count** overhead: ~+4,500 %
- Ratio: ~13.5×, indicating real outgoing packets averaged ~110 bytes while
  padding packets averaged ~1,450 bytes.

So the cap, even if enforced, would have been off by 13× on the outgoing path.

## 3. Combined Effect

Bugs #1 + #2 + #3 combine to make `WTFPadMaxOverhead = 1.2` behave like
"unlimited padding". The scheduler's `ShouldPad()` only ever returns `false` for
its **other** condition (insufficient idle time elapsed). Once any inter-packet
gap exceeds the histogram minimum (10 ms), padding fires; after each padding
packet, `wtfPadDeadline` is rearmed (`connection.go:2485`) for another 10 ms in
the future, so the loop sustains itself indefinitely until the connection
closes or the network blocks.

This explains exactly the observed behaviour:
- Outgoing bandwidth: 600× (limited only by send-queue throughput)
- Latency: 25× (defense keeps connections alive padding for ~25× longer than the
  natural page-load time)
- Incoming bandwidth: ≈unchanged (no incoming dummy injection by design)

## 4. Proposed Fix

Three coordinated changes. All in `connection.go`.

### Fix 1 — Track bytes, not packets

```diff
@@ connection.go:236
 type WTFPadScheduler struct {
     targetHistogram []time.Duration // Inter-packet delays for target distribution
-    overheadLimit   float64         // Max overhead (e.g., 0.1)
-    sentPackets     int             // Count of real packets sent
-    sentPadding     int             // Count of padding packets sent
+    overheadLimit   float64         // Max bandwidth overhead as fraction (e.g., 0.1 = 10%, 1.2 = 120%)
+    sentPackets     int             // Count of real packets sent (kept for histogram cycling)
+    sentPadding     int             // Count of padding packets sent (kept for stats only)
+    sentPacketBytes int64           // Total bytes of real packets sent
+    sentPaddingBytes int64          // Total bytes of padding packets sent
     randomized      bool            // Use randomized sampling instead of cycling
 }
```

### Fix 2 — Fix the cap formula (relative to real bytes)

```diff
@@ connection.go:262 (ShouldPad)
 func (s *WTFPadScheduler) ShouldPad(lastPacketTime time.Time, currentTime time.Time) bool {
     if len(s.targetHistogram) == 0 {
         return false
     }
     elapsed := currentTime.Sub(lastPacketTime)

-    // Check overhead limit
-    totalPackets := s.sentPackets + s.sentPadding
-    if totalPackets > 0 && float64(s.sentPadding)/float64(totalPackets) > s.overheadLimit {
-        return false
-    }
+    // Check bandwidth overhead limit: paddingBytes / realBytes <= overheadLimit
+    // Until at least one real packet has been sent we cannot meaningfully compare,
+    // so we hold off padding entirely.
+    if s.sentPacketBytes <= 0 {
+        return false
+    }
+    if float64(s.sentPaddingBytes)/float64(s.sentPacketBytes) >= s.overheadLimit {
+        return false
+    }
     ...
 }
```

### Fix 3 — Pass packet sizes into the recorders

```diff
@@ connection.go:288
-// RecordPacket updates counters after sending a real packet
-func (s *WTFPadScheduler) RecordPacket() {
-    s.sentPackets++
-}
-
-// RecordPadding updates counters after sending padding
-func (s *WTFPadScheduler) RecordPadding() {
-    s.sentPadding++
-}
+// RecordPacket updates counters after sending a real packet of `size` bytes.
+func (s *WTFPadScheduler) RecordPacket(size int64) {
+    s.sentPackets++
+    s.sentPacketBytes += size
+}
+
+// RecordPadding updates counters after sending padding of `size` bytes.
+func (s *WTFPadScheduler) RecordPadding(size int64) {
+    s.sentPadding++
+    s.sentPaddingBytes += size
+}
```

### Fix 4 — Update the two call sites

```diff
@@ connection.go:2483 (sendPaddingPacket)
-    if c.wtfPadScheduler != nil {
-        c.wtfPadScheduler.RecordPadding()
+    if c.wtfPadScheduler != nil {
+        c.wtfPadScheduler.RecordPadding(int64(buf.Len()))
         c.wtfPadLastPacketTime = time.Now()
         c.wtfPadDeadline = c.wtfPadScheduler.NextPadTime(c.wtfPadLastPacketTime)
     }

@@ connection.go:2543 (registerPackedShortHeaderPacket)
-    if c.wtfPadScheduler != nil {
-        c.wtfPadScheduler.RecordPacket()
+    if c.wtfPadScheduler != nil {
+        c.wtfPadScheduler.RecordPacket(int64(p.Length))
         c.wtfPadLastPacketTime = now
         if c.handshakeConfirmed {
             c.wtfPadDeadline = c.wtfPadScheduler.NextPadTime(now)
         }
     }
```

### Optional: Fix 5 — Also rate-limit the burst-on-idle path

```go
// connection.go:815-826  (current)
if c.config.WTFPadBurstOnIdle > 0 && len(c.config.WTFPadHistogram) > 0 {
    maxBucket := c.config.WTFPadHistogram[len(c.config.WTFPadHistogram)-1]
    idleGap := now.Sub(c.wtfPadLastPacketTime)
    if idleGap > maxBucket*2 {
        for i := 0; i < c.config.WTFPadBurstOnIdle; i++ {
            if c.sendQueue.WouldBlock() {
                break
            }
            c.sendPaddingPacket()  // ← does not check overhead cap
        }
    }
}
```

The burst-on-idle loop calls `sendPaddingPacket` directly, bypassing
`ShouldPad`. After Fix 2, `ShouldPad` is the only chokepoint that consults the
cap, so the burst path will keep firing past the limit. Add an explicit check:

```go
        for i := 0; i < c.config.WTFPadBurstOnIdle; i++ {
            if c.sendQueue.WouldBlock() {
                break
            }
            // Honour the overhead cap on the burst path too
            if !c.wtfPadScheduler.ShouldPad(c.wtfPadLastPacketTime, time.Now()) {
                break
            }
            c.sendPaddingPacket()
        }
```

## 5. Validation Plan

After applying the fixes, the cap can be verified end-to-end:

1. **Unit-level smoke test** in Go:
   ```go
   s := NewWTFPadScheduler([]time.Duration{10 * time.Millisecond}, 1.2)
   s.RecordPacket(1000)  // 1 KB real
   s.RecordPadding(1200) // 1.2 KB padding → ratio = 1.2, AT cap
   if s.ShouldPad(time.Now().Add(-time.Second), time.Now()) {
       t.Fatal("ShouldPad must be false at the cap")
   }
   ```
2. **Re-collect** 1 short run of `v8-improved120` with the patched build.
3. Re-run `overhead_analysis.py` against that run vs `v8-undefended`. Expected
   bandwidth overhead: **+120 % ± a few %**, not +10,000 %.
4. If overhead now matches the cap, redo the **Phase 1 DFNet evaluation** on
   the corrected captures. The 97.8 % → 63.6 % accuracy reduction observed
   previously is presumably *partly* attributable to the runaway padding, and
   the corrected defense will need to be re-measured against the proposal's
   real cost ceiling. This is the largest downstream impact.

## 6. Implications for the Thesis

- **Section 4.2.3 ("WTF-PAD Integration")** — the description must be updated:
  the previously evaluated build did **not** enforce its `WTFPadMaxOverhead`
  cap.
- **Phase 1 effectiveness numbers (97.8 % → 63.6 %)** are still measurements
  of *something*, but they correspond to an *unbounded* WTF-PAD, not a 120 %
  defense. The thesis cannot honestly cite them as evidence for "lightweight
  defense at 120 % overhead".
- After re-collection with the cap fixed, the numbers will move (probably
  upward, since less padding ⇒ weaker defense). This realignment is critical
  for an honest privacy/overhead trade-off claim — exactly the trade-off the
  proposal commits to characterising (RO5).

## 7. Where The Bug Came From (Brief History)

The cap formula was likely written assuming a *small* limit like `0.1` (10 %),
where the difference between `padding/total` and `padding/real` is small
(`0.10 → +11 %`). The implementation was then reused with the much larger
`1.2` value without revisiting the formula. The consequences only become
catastrophic for `overheadLimit ≥ 0.5`, which is exactly the regime the
"improved120" runs operate in.

---

**File references**

- `connection.go:236-241` — struct fields
- `connection.go:262-286` — `ShouldPad`
- `connection.go:289-296` — recorder methods
- `connection.go:438-577` — scheduler instantiation (server + client)
- `connection.go:807-831` — main run-loop padding entrypoint
- `connection.go:815-826` — burst-on-idle path (also affected)
- `connection.go:2457-2487` — `sendPaddingPacket`
- `connection.go:2503-2549` — `registerPackedShortHeaderPacket` (real packet record)
