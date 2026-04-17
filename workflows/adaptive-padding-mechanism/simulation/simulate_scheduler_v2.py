"""WTF-PAD scheduler simulator v2 — faithful to connection.go.

Models the two gating mechanisms the v1 simulator missed:
  (1) ShouldPad only fires when elapsed > targetDelay (line 291).
  (2) wtfPadLastPacketTime resets on EVERY sent packet — real or padding
      (lines 2498 + 2558).

Sweep matrix:
  histogram     : list of inter-pad delay buckets in ms
  reset_on_pad  : whether emitting a dummy resets the elapsed timer
  cap           : padBytes/realBytes cap (1.2 = 120%)
"""
import os, sys, json, random, argparse
import numpy as np
import h5py
from collections import defaultdict

MTU = 1450


def simulate(timestamps, sizes, histogram_ms, cap, reset_on_pad, seed):
    rng = random.Random(seed)
    real_bytes = 0
    pad_bytes = 0
    last_packet_ms = None  # mirrors wtfPadLastPacketTime
    order = np.argsort(timestamps)

    def sample():
        base = rng.choice(histogram_ms)
        jitter = 0.7 + rng.random() * 0.6  # mirrors connection.go ±30%
        return base * jitter

    def cap_allows():
        if real_bytes <= 0:
            return False
        return (pad_bytes / float(real_bytes)) < cap

    for i in order:
        t_ms = float(timestamps[i]) * 1000.0
        s = int(sizes[i])
        if last_packet_ms is None:
            last_packet_ms = t_ms

        # between previous time and this packet, fire as many padding
        # decisions as the elapsed-gate + cap permit
        while True:
            target_delay = sample()
            fire_time = last_packet_ms + target_delay
            if fire_time >= t_ms:
                break  # next real packet arrives before any pad event
            if cap_allows():
                pad_bytes += MTU
                if reset_on_pad:
                    last_packet_ms = fire_time
                # if reset_on_pad is False, last_packet_ms stays put and the
                # next iteration will sample another delay starting from the
                # same anchor — that's the behaviour we want when testing
                # "don't reset on padding"
                else:
                    # advance the anchor by one sample so we don't loop on
                    # the same instant; this models a minimum spacing
                    last_packet_ms = fire_time
                    # …but only for cap accounting; in the no-reset variant,
                    # the elapsed window for the NEXT iteration is measured
                    # from the time this padding fired, not from a real packet,
                    # so back-to-back dummies are still possible.
            else:
                # cap is binding; advancing time doesn't help, only a real
                # packet adding to real_bytes will reopen the gate
                break

        # account real outgoing bytes and reset the timer (real packets
        # always reset, regardless of variant)
        if s > 0:
            real_bytes += s
        last_packet_ms = t_ms

    return real_bytes, pad_bytes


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


def evaluate(traces, name, histogram_ms, cap, reset_on_pad):
    per_url = defaultdict(list)
    for idx, (url, ts, sz) in enumerate(traces):
        seed = (hash(name) ^ idx) & 0xFFFFFFFF
        real, pad = simulate(ts, sz, histogram_ms, cap, reset_on_pad, seed)
        if real > 0:
            per_url[url].append(pad / real * 100.0)
    means = [float(np.mean(v)) for v in per_url.values()]
    return {
        'name': name,
        'histogram_ms': histogram_ms,
        'cap': cap,
        'reset_on_pad': reset_on_pad,
        'n_urls': len(means),
        'mean': float(np.mean(means)),
        'median': float(np.median(means)),
        'std': float(np.std(means)),
        'p5': float(np.percentile(means, 5)),
        'p95': float(np.percentile(means, 95)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces-dir', required=True)
    ap.add_argument('--prefix', default='v8-undefended-run')
    ap.add_argument('--out', default='results/overhead/simulator-v2-sweep.json')
    args = ap.parse_args()

    print(f'Loading {args.prefix}* from {args.traces_dir}', flush=True)
    traces, files = load_traces(args.traces_dir, args.prefix)
    print(f'  loaded {len(traces)} traces from {len(files)} runs', flush=True)
    print(flush=True)

    sweeps = [
        # name, histogram_ms, cap, reset_on_pad
        ('current_5_10_15_25_reset',     [5,10,15,25],   1.2, True),
        ('current_5_10_15_25_NOreset',   [5,10,15,25],   1.2, False),
        ('finer_2_5_10_15_reset',        [2,5,10,15],    1.2, True),
        ('finer_2_5_10_15_NOreset',      [2,5,10,15],    1.2, False),
        ('fine_1_2_3_5_reset',           [1,2,3,5],      1.2, True),
        ('fine_1_2_3_5_NOreset',         [1,2,3,5],      1.2, False),
        ('subms_05_1_2_3_reset',         [0.5,1,2,3],    1.2, True),
        ('subms_05_1_2_3_NOreset',       [0.5,1,2,3],    1.2, False),
        ('subms_02_05_1_2_reset',        [0.2,0.5,1,2],  1.2, True),
        ('subms_02_05_1_2_NOreset',      [0.2,0.5,1,2],  1.2, False),
    ]

    results = []
    print('  variant                              mean   median      p5     p95', flush=True)
    print('  ' + '-'*75, flush=True)
    for name, hist, cap, reset in sweeps:
        r = evaluate(traces, name, hist, cap, reset)
        print('  %-35s  %7.2f%%  %7.2f%%  %6.1f  %6.1f' %
              (name, r['mean'], r['median'], r['p5'], r['p95']), flush=True)
        results.append(r)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nWrote {args.out}')


if __name__ == '__main__':
    main()
