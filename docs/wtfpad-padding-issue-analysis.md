# WTF-PAD Padding Issue: Why Padding Never Appears on the Wire

## The Problem

After collecting 10 runs of improved WTF-PAD traces (120% overhead, randomized histogram) and evaluating with DFNet, accuracy was 98.32% — identical to the undefended baseline (98.70%). Investigation revealed:

| Metric | Undefended | Improved 120% | Expected |
|--------|:----------:|:-------------:|:--------:|
| Avg packets/trace | 477 | 475 | ~1050 |
| Avg bytes/trace | 389,633 | 389,857 | ~860,000 |
| Ratio | — | 0.99x | 2.2x |

**The padding was never being sent.** Undefended and defended traces are statistically identical.

## Root Cause: The QUIC Event Loop Never Wakes Up for Padding

### How the QUIC Run Loop Works

Every QUIC connection runs a main event loop in `connection.go`. Think of it as a person at a desk who sleeps until something happens:

```
while connection alive:
    SLEEP until:
        → Packet arrives from server
        → Timer fires (loss detection, keep-alive, idle timeout, pacing)
        → Chrome sends new data
        → Send queue has space

    WAKE UP, handle the event

    if WTF-PAD should pad:     ← This check exists (line 790)
        sendPaddingPacket()     ← This function is correct

    Go back to SLEEP
```

### Why It Fails

**Issue 1: No WTF-PAD Timer (Critical)**

The `select` block at `connection.go:719` listens to 5 channels:
```go
select {
case <-c.closeChan:           // Connection closing
case <-c.timer.Chan():        // Timer fires
case <-c.sendingScheduled:    // New data to send
case <-sendQueueAvailable:    // Queue has space
case <-c.notifyReceivedPacket: // Packet received
}
```

None of these fire during idle periods (gaps between data bursts). The timer system (`maybeResetTimer` at line 878) sets deadlines for:
1. Keep-alive (30s)
2. Idle timeout (60s)
3. Loss detection
4. Packet pacing
5. Connection ID retirement

**There is no WTF-PAD deadline.** The timer doesn't fire every 5-25ms for padding. The loop sleeps through exactly the gaps that WTF-PAD should fill.

**Issue 2: Send Queue Full Skips Padding (Moderate)**

When the send queue is full (capacity = 8 packets), the loop at line 778 does:
```go
if c.sendQueue.WouldBlock() {
    continue  // Skips the WTF-PAD check entirely
}
```

And `sendPaddingPacket()` calls `sendQueue.Send()` which **panics** if the queue is full:
```go
default:
    panic("sendQueue.Send would have blocked")
```

So padding can't fire during active bursts either.

**Issue 3: No Wake-After-Padding**

Even if `sendPaddingPacket()` succeeds once, it doesn't call `scheduleSending()` afterward. The loop doesn't know to iterate again for more padding. Only one padding packet can be sent per loop wake-up.

### Timeline Showing the Bug

```
Time 0ms:     Chrome requests page → loop BUSY handling data
Time 50ms:    Server responds → loop BUSY
              (send queue full → padding check SKIPPED)
Time 200ms:   More data → BUSY (queue full → padding SKIPPED)
Time 500ms:   Transfer done → loop goes to SLEEP 💤
              ↑ WTF-PAD should fill this gap with padding
              But the loop is ASLEEP — no timer wakes it
Time 2000ms:  New data arrives → loop WAKES
              ShouldPad() → true (1500ms gap!)
              sendPaddingPacket() → sends ONE packet
              But the gap already passed
Time 2050ms:  loop goes back to SLEEP 💤
              (no timer set for next padding)
```

**Result: Maybe 1-2 padding packets per connection instead of hundreds.**

## What Works Correctly

- `ShouldPad()` logic — correctly determines when padding is needed
- `PackPaddingPacket()` in `packet_packer.go:507-529` — correctly creates encrypted QUIC PADDING packets
- `sendQueue.Send()` — correctly writes to the UDP socket
- The scheduler's overhead budget tracking
- The randomized histogram sampling with jitter

**The packets are built correctly. They just never get queued because the loop is asleep.**

## Previous Misdiagnoses

Throughout this research, multiple issues were investigated that turned out to NOT be the root cause:

1. **main.go missing request timeouts** (v1-v6 proxy bug) — Fixed in v7. This caused URL failures but was unrelated to padding.
2. **Thread-unsafe rand** — Fixed but not the issue.
3. **Idle-period overhead exhaustion** — Added guards but not the issue.
4. **eth0 vs wg0 capture interface** — Switching to wg0 gives QUIC-level visibility, but padding still doesn't appear because it's never sent.
5. **Randomized vs deterministic scheduling** — Both modes have the same run loop problem.

## The Fix: Add WTF-PAD Timer to the Event Loop

The `SetTimer` function (`connection_timer.go:35`) accepts 5 deadline parameters and picks the earliest. We need to add a 6th: the WTF-PAD padding deadline.

When the timer fires every 5-25ms (based on histogram), the loop wakes up, checks `ShouldPad()`, sends padding, and sets the next timer. This matches how the original WTF-PAD paper (Juarez et al. 2016) described the mechanism.

### Files to Modify:
1. `connection.go` — Add wtfPadDeadline, update maybeResetTimer, add WouldBlock guard
2. `connection_timer.go` — Add 6th parameter to SetTimer

See `implementation-plan` for details.
