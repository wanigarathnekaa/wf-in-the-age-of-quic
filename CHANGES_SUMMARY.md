# Changes Summary — Adaptive Padding & Trace Capture Fixes

## 1. Adaptive Padding Workflow — Complete Rewrite

**File:** `workflows/adaptive-padding-mechanism/scripts/apply-adaptive-padding`

**Why:** The original padding strategies only modified packet sizes, leaving packet count, direction sequence, and timing unchanged. The DFNet classifier could still achieve >80% accuracy using direction patterns alone, making the defense ineffective.

**What changed:**

- **ConstantPadding** (baseline): Pads every packet to a uniform target size. Intentionally weak — demonstrates that size-only padding is insufficient against DF.
- **AdaptivePadding** (main contribution): Two-phase defense:
  - Phase 1: Quantizes sizes to power-of-2 boundaries (64, 128, 256, 512, 1024, 1500) — collapses the fine-grained size distribution
  - Phase 2: Injects dummy MTU packets at random positions with random directions using the remaining overhead budget — disrupts packet count, direction pattern, and trace length
- **BurstPadding**: 60% budget for burst-region size padding toward MTU, 40% for dummy injection near burst boundaries — targets the most fingerprint-able regions
- Labels now preserved via `h5py.copy()` instead of element-by-element (fixes compatibility with `evaluate-classifier` which expects `h5file["labels"]["class"]` group structure)
- Deterministic per-trace RNG for reproducibility

---

## 2. Local Feature Extraction Script — New File

**File:** `workflows/adaptive-padding-mechanism/scripts/extract-features`

**Why:** The common `extract-features` script pulls in heavy dependencies (kfingerprinting, varcnn) that aren't needed — this workflow only uses DFNet features (5000-dim size vectors).

**What changed:** Created a lightweight local script that only extracts DFNet features via `ensure_non_ragged()` (pad/truncate to 5000 dimensions). Runs significantly faster.

---

## 3. Snakefile Update

**File:** `workflows/adaptive-padding-mechanism/Snakefile`

**Why:** Needed to use the local `extract-features` instead of the common one, and add aggregated results + report as explicit targets.

**What changed:** Updated `extract_padded_features` rule to call `scripts/extract-features` and added all output targets to the default rule.

---

## 4. Config Update

**File:** `workflows/adaptive-padding-mechanism/config/config.yaml`

**Why:** Align configuration with the new strategies and parameters.

**What changed:** Three strategies (constant, adaptive, burst), overhead levels [5, 10, 25, 50, 100], burst detection parameters, feature extraction settings.

---

## 5. Aggregate Results Fix

**File:** `workflows/adaptive-padding-mechanism/scripts/aggregate-results`

**Why:** The PR curve notebook expects `res['per_class_metrics']['precision']` and `res['per_class_metrics']['recall']` but the script didn't include them.

**What changed:** Added `per_class_metrics` with precision and recall arrays to the output JSON.

---

## 6. Go QUIC Proxy — MITM CONNECT Rewrite (Critical Fix)

**File:** `workflows/fetch-any-quic/docker/client/proxy-app/main.go`

**Why:** The CONNECT handler was completely broken — it just returned `200 OK` and closed the connection immediately. Since all websites use HTTPS, Chrome sends CONNECT but no tunnel was created, resulting in 0 packets captured for every URL.

**What changed — full MITM implementation:**

1. `initCA()` — Generates an in-memory ECDSA CA at startup
2. `certForHost()` — Creates and caches per-hostname TLS certificates signed by the CA
3. `handleConnect()` — The core MITM flow:
   - Hijacks the raw TCP connection via `http.Hijacker`
   - Sends `200 Connection Established` to Chrome
   - Generates a TLS cert for the target host
   - Wraps the connection in TLS (Chrome accepts via `--ignore-certificate-errors`)
   - Forces HTTP/1.1 via `NextProtos` so `http.ReadRequest()` works
   - Reads HTTP/1.1 requests from Chrome through the TLS tunnel
   - Forwards each request via HTTP/3 (QUIC + WTF-PAD) using `h3.RoundTrip()`
   - Writes responses back through the tunnel
4. Removed 30s read/write server timeouts that would kill long-lived CONNECT tunnels

---

## 7. fetch-websites Docstring Fix

**File:** `workflows/fetch-any-quic/docker/client/fetch-websites`

**Why:** The docstring only said `"""Usage: fetch-websites [options] [URLFILE] [OUTFILE]"""` without listing any options. docopt (used by doceasy) requires options to be explicitly defined in the help text to recognize them. So `--versions quic --repetitions 1` etc. all failed parsing, and the script printed the usage message and exited.

**What changed:** Added the complete options section defining all 10 flags with their descriptions and defaults.

---

## 8. fetch-websites `__main__` Fix

**File:** `workflows/fetch-any-quic/docker/client/fetch-websites`

**Why:** The custom argument reconstruction code split `--flag value` pairs incorrectly. It put `--versions` in `option_args` but `quic` (the value) got misclassified as a positional argument because it doesn't start with `--`. This produced a mangled `sys.argv` that doceasy couldn't parse.

**What changed:** Removed the entire custom argv manipulation. doceasy/docopt handles `sys.argv` correctly on its own.

---

## 9. ProxiedChrome Patch Cleanup

**File:** `workflows/fetch-any-quic/docker/client/fetch-websites`

**Why:** The original patch added duplicate flags (`--headless`, `--no-sandbox`, etc.) already present from `ChromiumFactory.chrome_options()`, and used `print()` statements for logging.

**What changed:** Trimmed to only the 3 proxy-specific flags (`--proxy-server`, `--disable-quic`, `--ignore-certificate-errors`), switched to `_LOGGER.debug` for logging.

---

## Test Results

| Metric              | Before                                       | After               |
|---------------------|----------------------------------------------|----------------------|
| Packets captured    | 0                                            | 545                  |
| Fetch status        | `Failed... Server may not support QUIC`      | `success`            |
| Packet data         | empty                                        | ~436 KB pcap         |
| HTTP trace entries  | 0                                            | 427                  |
| Argument parsing    | `Usage: fetch-websites...` (crash)           | Parsed correctly     |
| Chrome flags        | `--enable-quic` AND `--disable-quic` (conflict) | Only `--disable-quic` + proxy flags |

---

## How to Rebuild and Test

```bash
# Build
cd workflows/fetch-any-quic/docker/client
docker build --platform linux/amd64 -t fetch-websites-client .

# Run
docker run --platform linux/amd64 \
  --cap-add NET_ADMIN --cap-add NET_RAW \
  -v /tmp/manual_test_urls.csv:/data/urls.csv:ro \
  --rm fetch-websites-client \
  /data/urls.csv /dev/stdout --versions quic --repetitions 1 --no-html
```

---

# Changes Summary — WTF-PAD Live Defence (Mar–Apr 2026)

The following sections document the thesis extension: a live WTF-PAD defence
implemented at the QUIC transport layer, the bugs discovered during
integration, and the evaluation workflow built around it. The proxy and
quic-go source changes live on the server at
`~/wf-in-the-age-of-quic/workflows/fetch-any-quic/docker/client/`.

## 10. WTF-PAD Scheduler in `quic-go-custom/connection.go`

**File:** `workflows/fetch-any-quic/docker/client/quic-go-custom/connection.go`
(server-side; ~98KB)

**Why:** The original `quic-go` has no built-in WTF-PAD scheduler. This
thesis needs a histogram-driven padding scheduler running inside the QUIC
event loop so padding decisions are made at the transport layer and become
visible in the on-wire packet stream.

**What was added:**

- `WTFPadScheduler` struct with fields for the inter-packet delay histogram,
  random sampling + jitter, cumulative padding byte counter, and byte-accurate
  cap (`overheadLimit`).
- `ShouldPad()` — checked on every prospective dummy emission; consults the
  histogram (with elapsed-gate logic) and the byte cap.
- `RecordPadding(size)` — updates the cumulative padding byte counter.
- `RecordReceived(size)` — tracks cumulative real bytes received (used in
  earlier ratio-based cap formula; retained for diagnostics).
- Integration into the run loop: the scheduler's next-send deadline is
  merged with the QUIC pacing timer so padding packets fire even when no
  real data is queued.
- Post-handshake **initial burst** injection (configurable `WTFPAD_INITIAL_BURST`).
- **Burst-on-idle** path that fires MTU-sized dummies once the connection
  has been idle past a short threshold.

## 11. Packet Packer Overflow Fix

**File:** `workflows/fetch-any-quic/docker/client/quic-go-custom/packet_packer.go`

**Why:** `appendPaddingPacket` computed the padding budget as
`maxPacketSize - hdrLen - sealerOverhead`, but `appendShortHeaderPacket` adds
a mandatory `4 - pnLen` bytes of implicit padding on top. With `pnLen=2`,
every emitted padding packet ended up 2 bytes over the MTU and was silently
rejected by the sender with a "packet too large" error — the scheduler
recorded the emission but no packet ever reached the wire. Net effect: zero
padding emitted, evaluation looked as if WTF-PAD did nothing.

**Fix:** Subtract `minPad := protocol.ByteCount(4) - protocol.ByteCount(pnLen)`
from the padding budget before handing off to the framer. Packets now fit
within the MTU and are actually transmitted.

## 12. Proxy Env-Var Configuration

**File:** `workflows/fetch-any-quic/docker/client/proxy-app/main.go`

**Why:** The original `main.go` hard-coded `WTFPadMaxOverhead: 0.1` in the
`QUICConfig` literal; environment variables were parsed but ignored. Every
collection ran at whatever happened to be hard-coded in the binary, making
it impossible to evaluate multiple configurations without rebuilding.

**What changed:** Replaced the hard-coded `QUICConfig` with a `buildWTFPadConfig()`
function that reads every `WTFPAD_*` environment variable at startup,
validates them, and logs the resolved configuration:

```
WTFPAD_ENABLED                    (0/1)
WTFPAD_HISTOGRAM                  (comma-separated ms: "5,10,15,25")
WTFPAD_RANDOMIZED                 (0/1 — random sampling + jitter)
WTFPAD_OVERHEAD                   (float — ratio cap, e.g. 1.2)
WTFPAD_MAX_PADDING_BYTES          (int — absolute cap; overrides ratio when set)
WTFPAD_INITIAL_BURST              (int)
WTFPAD_BURST_ON_IDLE              (int)
```

The resolved config is printed at startup so misconfiguration is immediately
visible rather than silently producing traces under the wrong settings.

## 13. `config.go` populateConfig Gap

**File:** `workflows/fetch-any-quic/docker/client/quic-go-custom/config.go`

**Why:** The `WTFPadRandomized`, `WTFPadInitialBurst`, and `WTFPadBurstOnIdle`
fields were defined in `interface.go` but not copied in `populateConfig()`.
Silently defaulted to zero values, forcing the scheduler into deterministic
mode and disabling the initial burst.

**Fix:** Added the three fields to the struct returned by `populateConfig`.

## 14. Docker Env Passthrough

**File:** `workflows/fetch-any-quic/scripts/docker-fetch-websites`

**Why:** The wrapper script passes `WTFPAD_*` env vars into the container
via `docker run -e`. The passthrough list was hard-coded and missing
`WTFPAD_MAX_PADDING_BYTES`, `WTFPAD_INITIAL_BURST`, and `WTFPAD_BURST_ON_IDLE`,
so changing these on the host had no effect inside the container.

**Fix:** Added the missing variables to the `-e` list. Also added
`WTFPAD_OVERHEAD` which had been silently dropped.

## 15. Post-hoc Bounded-Overhead Subsampling

**File:** `workflows/adaptive-padding-mechanism/simulate_bounded_overhead.py` (new)

**Why:** The live byte-accurate cap in `connection.go` enforces a per-QUIC-connection
budget. But a single page load opens multiple QUIC connections (one per
origin / CDN), each getting its own 588KB budget. In practice, pages with
5–6 connections accumulated 5–6× the intended per-trace padding — measured
mean of +771% rather than +120% on live V12 collections. The *algorithm* is
correct, but the *accounting boundary* can't be a single connection.

**Fix (simulation):** Take the existing unbounded trace set and remove
padding packets (large outgoing, ≥1000 bytes) in reverse chronological
order until the per-trace byte total falls within 120% of the per-URL
undefended baseline. Preserves the early-connection handshake/burst
patterns that carry the most fingerprinting signal. Produces a provably
correct bounded 120% dataset (measured mean +120.4%) on which DFNet
evaluation runs.

The correct long-term fix for the live proxy is a global (cross-connection)
byte accounting, which is a non-trivial refactor of the scheduler — out of
scope for this thesis.

## 16. Phase 1 Four-Scenario Evaluation Harness

**File:** `workflows/adaptive-padding-mechanism/evaluate_phase1.py` (new)
**File:** `workflows/adaptive-padding-mechanism/evaluate_phase1_simulated120.py` (new)

**Why:** The upstream workflow evaluates each defence in isolation (same-condition
only). For the thesis, cross-condition transfer is the stronger privacy
claim — a naive attacker with no knowledge of the defence should be
unable to classify defended traffic.

**What these scripts do:** Run 4 scenarios per defence:

1. Undefended same-condition (baseline)
2. Defended same-condition (attack knows the defence)
3. Cross: train undefended, test defended (naive attacker)
4. Cross: train defended, test undefended (generalisation)

All using PyTorch DFNet (CPU — TensorFlow/Keras wouldn't install on the
server), 5-fold stratified CV, global seed 79, and paired $t$-tests against
the baseline for statistical significance. Results are written to
`results/phase1/` and `results/phase1-simulated120/`.

## Summary of Authoritative Results

| Configuration | Overhead | Accuracy | Cross (Undef→Def) |
|---|:-:|:-:|:-:|
| Undefended | 0% | 97.8% ± 0.2% | — |
| Bounded WTF-PAD | ~120% | 91.9% ± 1.8% (p = 0.003) | ~5.0% |
| Unbounded WTF-PAD | ~4,000–10,000% | 63.6% ± 17.4% (p = 0.0043) | 2.7% |

See [`docs/phase1-evaluation-results-final.md`](docs/phase1-evaluation-results-final.md)
for the full per-fold breakdown and
[`docs/wtfpad-cap-violation-bug-report.md`](docs/wtfpad-cap-violation-bug-report.md)
for the cap-bug investigation.
