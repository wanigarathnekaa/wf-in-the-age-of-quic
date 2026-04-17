"""WTF-PAD scheduler simulator.

Replays undefended traces through a Python re-implementation of the
ShouldPad logic from connection.go, sweeps over scheduler variants, and
reports the predicted bandwidth overhead each variant would produce.

Variants:
  baseline           : current proxy logic. Suppress dummy if
                       padBytes/realBytes >= cap (instantaneous ratio).
  warmup_<KB>        : as baseline, but skip cap check until at least
                       <KB> kilobytes of outgoing real bytes have been sent.
  burst_<X>          : allow padding while padBytes/realBytes < cap*X
                       (token bucket: tolerate temporary overshoot).
  warmup<KB>_burst<X>: combination.

The simulator only models the histogram-driven path. Initial-burst and
burst-on-idle are excluded so that the comparison isolates the cap math.
"""
import os, sys, json, random, argparse
import numpy as np
import h5py
from collections import defaultdict

MTU = 1450  # bytes — matches the dummy size emitted by the proxy
CAP = 1.2
HISTOGRAM_MS = [5, 10, 15, 25]


def sample_histogram(rng):
    """Pick the next inter-padding-decision delay (ms)."""
    return rng.choice(HISTOGRAM_MS)


def simulate_one_trace(timestamps, sizes, variant, seed):
    """Run one undefended trace through the scheduler.

    Returns (real_outgoing_bytes, padding_bytes_emitted)."""
    rng = random.Random(seed)
    real_bytes = 0
    pad_bytes = 0
    # next padding decision time, in ms from start of trace
    next_pad_ms = sample_histogram(rng)
    # real packets sorted by timestamp; outgoing positive, incoming negative
    order = np.argsort(timestamps)
    for i in order:
        t_ms = float(timestamps[i]) * 1000.0
        s = int(sizes[i])
        # fire any pending padding events whose time has come
        while next_pad_ms <= t_ms:
            if cap_allows(real_bytes, pad_bytes, variant):
                pad_bytes += MTU
            next_pad_ms += sample_histogram(rng)
        # account real outgoing bytes
        if s > 0:
            real_bytes += s
    # one final flush at end-of-trace (let any remaining histogram firings
    # in the trace duration be accounted; we cap at last real-packet ts)
    return real_bytes, pad_bytes


def cap_allows(real_bytes, pad_bytes, variant):
    """The decision rule under test."""
    warmup = variant.get('warmup_bytes', 0)
    burst = variant.get('burst_factor', 1.0)
    if real_bytes <= 0:
        return False
    if real_bytes < warmup:
        return True  # spend freely until warmup is satisfied
    # token-bucket / burst-tolerant cap: allow if AFTER emitting one
    # more MTU dummy the long-run ratio still fits within cap*burst
    projected = (pad_bytes + MTU) / float(real_bytes)
    return projected <= CAP * burst


def load_traces(traces_dir, prefix):
    rows = []
    files = sorted(f for f in os.listdir(traces_dir)
                   if f.startswith(prefix) and f.endswith('.hdf'))
    for fn in files:
        with h5py.File(os.path.join(traces_dir, fn), 'r') as f:
            labels = f['labels'][:]
            for i in range(len(labels)):
                ts = np.array(f['timestamps'][i], dtype=np.float64)
                sz = np.array(f['sizes'][i], dtype=np.int64)
                if len(sz) == 0:
                    continue
                url = labels[i][0].decode()
                rows.append((url, ts, sz))
    return rows, files


def evaluate_variant(traces, variant, name):
    """Compute per-URL mean overhead under one variant."""
    per_url = defaultdict(list)
    for idx, (url, ts, sz) in enumerate(traces):
        seed = (hash(name) ^ idx) & 0xFFFFFFFF
        real, pad = simulate_one_trace(ts, sz, variant, seed)
        if real > 0:
            per_url[url].append(pad / real * 100.0)
    means = []
    for url, ovs in per_url.items():
        means.append(float(np.mean(ovs)))
    return {
        'name': name,
        'variant': variant,
        'n_urls': len(means),
        'mean_per_url_overhead_pct': float(np.mean(means)),
        'median_per_url_overhead_pct': float(np.median(means)),
        'std_per_url_overhead_pct': float(np.std(means)),
        'p5': float(np.percentile(means, 5)),
        'p95': float(np.percentile(means, 95)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces-dir', required=True)
    ap.add_argument('--prefix', default='v8-undefended-run')
    ap.add_argument('--out', default='results/overhead/simulator-sweep.json')
    args = ap.parse_args()

    print(f'Loading {args.prefix}* from {args.traces_dir}', flush=True)
    traces, files = load_traces(args.traces_dir, args.prefix)
    print(f'  loaded {len(traces)} traces from {len(files)} runs', flush=True)

    variants = [
        ('baseline',           dict(warmup_bytes=0,    burst_factor=1.0)),
        ('warmup_1kb',         dict(warmup_bytes=1000, burst_factor=1.0)),
        ('warmup_5kb',         dict(warmup_bytes=5000, burst_factor=1.0)),
        ('warmup_20kb',        dict(warmup_bytes=20000, burst_factor=1.0)),
        ('burst_2x',           dict(warmup_bytes=0,    burst_factor=2.0)),
        ('burst_5x',           dict(warmup_bytes=0,    burst_factor=5.0)),
        ('burst_10x',          dict(warmup_bytes=0,    burst_factor=10.0)),
        ('warmup5kb_burst2x',  dict(warmup_bytes=5000, burst_factor=2.0)),
        ('warmup5kb_burst5x',  dict(warmup_bytes=5000, burst_factor=5.0)),
        ('warmup20kb_burst5x', dict(warmup_bytes=20000, burst_factor=5.0)),
        ('warmup20kb_burst10x',dict(warmup_bytes=20000, burst_factor=10.0)),
    ]

    results = []
    for name, v in variants:
        r = evaluate_variant(traces, v, name)
        m=r["mean_per_url_overhead_pct"]
        med=r["median_per_url_overhead_pct"]
        p5=r["p5"]
        p95=r["p95"]
        print('  %-25s  mean=%7.2f%%  median=%7.2f%%  p5=%6.1f  p95=%6.1f' % (name,m,med,p5,p95), flush=True)
        results.append(r)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
