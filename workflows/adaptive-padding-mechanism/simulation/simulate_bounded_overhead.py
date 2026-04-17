#!/usr/bin/env python3
"""Simulate bounded WTF-PAD by subsampling padding packets from unbounded traces.

Takes unbounded WTF-PAD traces (v8-improved120) and removes padding packets until
each trace has exactly the target overhead ratio relative to the undefended baseline.

Strategy:
  1. Load each unbounded defended trace (sizes + timestamps).
  2. Load the per-URL mean undefended byte count as the baseline.
  3. Identify which packets are likely padding (large outgoing packets near MTU).
  4. Remove padding packets (starting from the end of the trace) until:
       total_defended_bytes <= baseline_bytes * (1 + target_overhead)
  5. Save the trimmed traces in the same HDF5 format.

Usage:
    python simulate_bounded_overhead.py \
        --traces-dir ../fetch-any-quic/results/traces/saved \
        --defended-prefix v8-improved120-run \
        --undefended-prefix undefended-run \
        --target-overhead 1.2 \
        --out-dir ../fetch-any-quic/results/traces/saved \
        --out-prefix v8-simulated120-run
"""
import os, sys, argparse
import numpy as np
import h5py
from collections import defaultdict


def load_traces(traces_dir, prefix):
    """Load all traces for a condition. Returns list of (url, sizes, timestamps, run_file)."""
    rows = []
    files = sorted(f for f in os.listdir(traces_dir)
                   if f.startswith(prefix) and f.endswith('.hdf'))
    for fn in files:
        path = os.path.join(traces_dir, fn)
        with h5py.File(path, 'r') as f:
            labels = f['labels'][:]
            for i in range(len(labels)):
                sizes = np.array(f['sizes'][i], dtype=np.int64)
                timestamps = np.array(f['timestamps'][i], dtype=np.float64)
                if len(sizes) == 0:
                    continue
                url = labels[i][0].decode()
                rows.append((url, sizes, timestamps, fn, i))
    return rows, files


def compute_baseline_bytes(traces_dir, prefix):
    """Compute per-URL mean total bytes from undefended traces."""
    per_url = defaultdict(list)
    files = sorted(f for f in os.listdir(traces_dir)
                   if f.startswith(prefix) and f.endswith('.hdf'))
    for fn in files:
        path = os.path.join(traces_dir, fn)
        with h5py.File(path, 'r') as f:
            labels = f['labels'][:]
            for i in range(len(labels)):
                sizes = np.array(f['sizes'][i], dtype=np.int64)
                if len(sizes) == 0:
                    continue
                url = labels[i][0].decode()
                per_url[url].append(int(np.sum(np.abs(sizes))))
    return {url: np.mean(vals) for url, vals in per_url.items()}


def trim_trace(sizes, timestamps, target_bytes):
    """Remove padding-like packets until total bytes <= target_bytes.

    Padding packets are identified as large outgoing packets (positive, >= 1000 bytes).
    We remove them starting from the end of the trace (latest first) to preserve
    the early-connection patterns that are most distinctive for fingerprinting.

    Returns trimmed (sizes, timestamps).
    """
    total = int(np.sum(np.abs(sizes)))
    if total <= target_bytes:
        return sizes, timestamps  # already within budget

    excess = total - target_bytes

    # Find padding candidates: large outgoing packets (positive, >= 1000 bytes)
    # Sort by timestamp descending (remove latest first)
    padding_mask = (sizes > 0) & (np.abs(sizes) >= 1000)
    padding_indices = np.where(padding_mask)[0]

    if len(padding_indices) == 0:
        return sizes, timestamps  # no padding candidates

    # Sort candidates by timestamp descending (remove from end first)
    ts_order = np.argsort(-timestamps[padding_indices])
    padding_indices = padding_indices[ts_order]

    # Remove packets until we're within budget
    remove_set = set()
    removed_bytes = 0
    for idx in padding_indices:
        if removed_bytes >= excess:
            break
        remove_set.add(idx)
        removed_bytes += abs(int(sizes[idx]))

    keep_mask = np.ones(len(sizes), dtype=bool)
    for idx in remove_set:
        keep_mask[idx] = False

    return sizes[keep_mask], timestamps[keep_mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces-dir', required=True)
    ap.add_argument('--defended-prefix', default='v8-improved120-run')
    ap.add_argument('--undefended-prefix', default='undefended-run')
    ap.add_argument('--target-overhead', type=float, default=1.2,
                    help='Target overhead as ratio (1.2 = +120%%)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--out-prefix', default='v8-simulated120-run')
    args = ap.parse_args()

    print(f'Loading undefended baseline from {args.undefended_prefix}*...')
    baseline = compute_baseline_bytes(args.traces_dir, args.undefended_prefix)
    print(f'  {len(baseline)} URLs, mean baseline: {np.mean(list(baseline.values())):.0f} bytes')

    # Process each defended run file separately to preserve run structure
    def_files = sorted(f for f in os.listdir(args.traces_dir)
                       if f.startswith(args.defended_prefix) and f.endswith('.hdf'))

    os.makedirs(args.out_dir, exist_ok=True)

    total_traces = 0
    total_trimmed = 0
    overhead_ratios = []

    for fn in def_files:
        # Extract run number from filename
        run_num = fn.replace(args.defended_prefix, '').replace('.hdf', '')
        out_fn = f'{args.out_prefix}{run_num}.hdf'
        out_path = os.path.join(args.out_dir, out_fn)

        print(f'\nProcessing {fn} -> {out_fn}...')

        in_path = os.path.join(args.traces_dir, fn)
        with h5py.File(in_path, 'r') as f_in:
            labels = f_in['labels'][:]
            n = len(labels)

            new_sizes = []
            new_timestamps = []
            new_labels = []

            for i in range(n):
                sizes = np.array(f_in['sizes'][i], dtype=np.int64)
                timestamps = np.array(f_in['timestamps'][i], dtype=np.float64)
                url = labels[i][0].decode()

                if len(sizes) == 0:
                    continue

                if url not in baseline:
                    # No baseline for this URL, skip
                    continue

                target_bytes = int(baseline[url] * (1.0 + args.target_overhead))
                orig_bytes = int(np.sum(np.abs(sizes)))

                trimmed_sizes, trimmed_ts = trim_trace(sizes, timestamps, target_bytes)
                final_bytes = int(np.sum(np.abs(trimmed_sizes)))

                actual_overhead = (final_bytes - baseline[url]) / baseline[url]
                overhead_ratios.append(actual_overhead)

                if len(trimmed_sizes) < len(sizes):
                    total_trimmed += 1

                new_sizes.append(trimmed_sizes)
                new_timestamps.append(trimmed_ts)
                new_labels.append(labels[i])
                total_traces += 1

        # Write output HDF5 with variable-length arrays
        with h5py.File(out_path, 'w') as f_out:
            dt_sizes = h5py.vlen_dtype(np.dtype('int32'))
            dt_ts = h5py.vlen_dtype(np.dtype('float64'))

            ds_sizes = f_out.create_dataset('sizes', shape=(len(new_sizes),), dtype=dt_sizes)
            ds_ts = f_out.create_dataset('timestamps', shape=(len(new_timestamps),), dtype=dt_ts)

            for i in range(len(new_sizes)):
                ds_sizes[i] = new_sizes[i].astype(np.int32)
                ds_ts[i] = new_timestamps[i]

            # Copy label structure
            label_dtype = labels.dtype
            ds_labels = f_out.create_dataset('labels', shape=(len(new_labels),), dtype=label_dtype)
            for i in range(len(new_labels)):
                ds_labels[i] = new_labels[i]

        print(f'  Wrote {len(new_sizes)} traces to {out_fn}')

    print(f'\n=== Summary ===')
    print(f'Total traces processed: {total_traces}')
    print(f'Traces trimmed: {total_trimmed} ({total_trimmed/max(total_traces,1)*100:.1f}%)')
    print(f'Target overhead: +{args.target_overhead*100:.0f}%')
    print(f'Actual overhead: mean={np.mean(overhead_ratios)*100:+.1f}%, '
          f'median={np.median(overhead_ratios)*100:+.1f}%, '
          f'std={np.std(overhead_ratios)*100:.1f}%')
    print(f'Output files: {args.out_prefix}*.hdf in {args.out_dir}')


if __name__ == '__main__':
    main()
