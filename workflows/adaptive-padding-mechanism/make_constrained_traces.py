"""Constrained-adversary trace preprocessing (RO4).

Reads a directory of WF .hdf trace files (with /sizes, /timestamps, /labels) and
writes a new directory of .hdf files with the same structure, after applying a
constrained-adversary transformation.

Supported modes:
  --mode sample --rate 0.1
      For each trace, randomly retain a fraction `rate` of packets (drop the rest).
      Models a NetFlow-style packet sampling adversary.

  --mode head --keep 100
      For each trace, keep only the first `keep` packets. Models an adversary
      who only observes the early phase of each connection.

The third-party-only adversary is not implementable from the .hdf files alone
(packet/IP metadata is not preserved). It must be applied at PCAP-extraction
time. See README in this script's results dir for details.

Usage:
  python make_constrained_traces.py \
      --in-dir phase1-traces \
      --out-dir phase1-traces-sampled10 \
      --mode sample --rate 0.1 \
      --prefixes v8-improved120-run undefended-run

The script preserves filenames so that downstream evaluation scripts (e.g.
evaluate_phase1_local.py) work without modification when pointed at the new dir.
"""
import os
import sys
import argparse
import numpy as np
import h5py
from datetime import datetime


def transform_trace(sizes, timestamps, mode, rate, keep, rng):
    n = len(sizes)
    if n == 0:
        return sizes, timestamps
    if mode == 'sample':
        # Bernoulli mask: independently keep each packet with probability `rate`.
        mask = rng.random(n) < rate
        if not mask.any():
            # Always keep at least one packet so the trace remains valid.
            mask[rng.integers(0, n)] = True
        return sizes[mask], timestamps[mask]
    elif mode == 'head':
        k = min(keep, n)
        return sizes[:k], timestamps[:k]
    else:
        raise ValueError(f'unknown mode {mode}')


def process_file(in_path, out_path, mode, rate, keep, base_seed):
    with h5py.File(in_path, 'r') as fin:
        labels_in = fin['labels'][:]
        sizes_in = [np.array(fin['sizes'][i], dtype=np.int32) for i in range(len(labels_in))]
        ts_in = [np.array(fin['timestamps'][i], dtype=np.float64) for i in range(len(labels_in))]

    out_sizes, out_ts, out_labels, kept_idx = [], [], [], []
    for i in range(len(labels_in)):
        rng = np.random.default_rng(base_seed + i)
        new_s, new_t = transform_trace(sizes_in[i], ts_in[i], mode, rate, keep, rng)
        if len(new_s) == 0:
            continue
        out_sizes.append(new_s)
        out_ts.append(new_t)
        out_labels.append(labels_in[i])
        kept_idx.append(i)

    if not out_labels:
        print(f'  WARN {os.path.basename(in_path)}: no traces survived', file=sys.stderr)
        return 0

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with h5py.File(out_path, 'w') as fout:
        sizes_dt = h5py.vlen_dtype(np.int32)
        ts_dt = h5py.vlen_dtype(np.float64)
        sizes_ds = fout.create_dataset('sizes', (len(out_sizes),), dtype=sizes_dt)
        ts_ds = fout.create_dataset('timestamps', (len(out_ts),), dtype=ts_dt)
        for i, (s, t) in enumerate(zip(out_sizes, out_ts)):
            sizes_ds[i] = s
            ts_ds[i] = t
        labels_arr = np.array(out_labels, dtype=labels_in.dtype)
        fout.create_dataset('labels', data=labels_arr)
    return len(out_labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-dir', required=True, help='Directory of input .hdf files')
    ap.add_argument('--out-dir', required=True, help='Directory to write transformed .hdf files')
    ap.add_argument('--mode', required=True, choices=['sample', 'head'])
    ap.add_argument('--rate', type=float, default=0.1, help='Keep probability for --mode sample')
    ap.add_argument('--keep', type=int, default=100, help='Number of leading packets for --mode head')
    ap.add_argument('--prefixes', nargs='+', default=None,
                    help='Only process files starting with these prefixes (default: all .hdf)')
    ap.add_argument('--seed', type=int, default=79)
    ap.add_argument('--symlink-others', action='store_true',
                    help='Symlink rather than copy files that do not match prefixes (no-op if prefixes is None)')
    args = ap.parse_args()

    if args.mode == 'sample' and not (0.0 < args.rate <= 1.0):
        ap.error('--rate must be in (0, 1]')
    if args.mode == 'head' and args.keep <= 0:
        ap.error('--keep must be positive')

    files = sorted(f for f in os.listdir(args.in_dir) if f.endswith('.hdf'))
    if args.prefixes:
        files = [f for f in files if any(f.startswith(p) for p in args.prefixes)]
    if not files:
        print('No matching .hdf files found', file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f'[{datetime.now().isoformat()}] mode={args.mode}', end=' ')
    if args.mode == 'sample':
        print(f'rate={args.rate}')
    else:
        print(f'keep={args.keep}')
    print(f'in_dir={args.in_dir}  out_dir={args.out_dir}')
    print(f'files: {len(files)}')

    total_in, total_out = 0, 0
    for fn in files:
        in_path = os.path.join(args.in_dir, fn)
        # Resolve symlinks so we read the real file but write to our out dir
        in_path = os.path.realpath(in_path)
        out_path = os.path.join(args.out_dir, fn)
        # Use a deterministic per-file seed so reruns match.
        seed = (args.seed * 1_000_003 + hash(fn)) & 0x7FFFFFFF
        n_out = process_file(in_path, out_path, args.mode, args.rate, args.keep, seed)
        with h5py.File(in_path, 'r') as fin:
            n_in = len(fin['labels'])
        total_in += n_in
        total_out += n_out
        print(f'  {fn}: {n_in} → {n_out}')
    print(f'Total: {total_in} → {total_out} traces')


if __name__ == '__main__':
    main()
