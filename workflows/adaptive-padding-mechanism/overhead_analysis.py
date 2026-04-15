"""Phase 1 Overhead/Performance Analysis.

Computes bandwidth, packet count, and latency overhead of WTF-PAD V8 Improved 120%
vs an undefended baseline. Matches traces per-URL and aggregates with rich statistics.

Usage:
    python overhead_analysis.py --traces-dir DIR \
        --defended-prefix v8-improved120-run \
        --undefended-prefix v8-undefended-run \
        --label v8-vs-v8 \
        --out results.md
"""
import os, sys, json, argparse, math
import numpy as np
import h5py
from collections import defaultdict, Counter
from datetime import datetime


def load_condition(traces_dir, prefix):
    """Load all traces for a condition. Returns list of (url, sizes, timestamps)."""
    rows = []
    files = sorted([f for f in os.listdir(traces_dir)
                    if f.startswith(prefix) and f.endswith('.hdf')])
    for fn in files:
        path = os.path.join(traces_dir, fn)
        try:
            with h5py.File(path, 'r') as f:
                labels = f['labels'][:]
                for i in range(len(labels)):
                    sizes = np.array(f['sizes'][i], dtype=np.int64)
                    timestamps = np.array(f['timestamps'][i], dtype=np.float64)
                    if len(sizes) == 0:
                        continue
                    url = labels[i][0].decode()
                    rows.append((url, sizes, timestamps))
        except Exception as e:
            print(f'  WARN {fn}: {e}', file=sys.stderr)
    return rows, files


def per_trace_metrics(sizes, timestamps):
    abs_sizes = np.abs(sizes)
    n_pkts = int(len(sizes))
    total_bytes = int(abs_sizes.sum())
    out_bytes = int(abs_sizes[sizes > 0].sum())
    in_bytes = int(abs_sizes[sizes < 0].sum())
    duration = float(timestamps.max() - timestamps.min()) if len(timestamps) > 1 else 0.0
    return {
        'n_pkts': n_pkts,
        'total_bytes': total_bytes,
        'out_bytes': out_bytes,
        'in_bytes': in_bytes,
        'duration_s': duration,
    }


def aggregate(rows):
    """Compute per-trace metrics for every trace and return as dict-of-lists keyed by URL."""
    by_url = defaultdict(list)
    for url, sizes, ts in rows:
        by_url[url].append(per_trace_metrics(sizes, ts))
    return by_url


def url_means(by_url):
    """Mean per-trace metrics for each URL."""
    out = {}
    for url, metrics_list in by_url.items():
        if not metrics_list:
            continue
        out[url] = {
            k: float(np.mean([m[k] for m in metrics_list]))
            for k in metrics_list[0].keys()
        }
        out[url]['n_traces'] = len(metrics_list)
    return out


def stats(values):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return None
    return {
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'median': float(np.median(arr)),
        'p95': float(np.percentile(arr, 95)),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'n': int(len(arr)),
    }


def fmt_stats(s, unit=''):
    if s is None:
        return 'n/a'
    return f"{s['mean']:.2f}{unit} ± {s['std']:.2f}  (median {s['median']:.2f}, p95 {s['p95']:.2f}, n={s['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces-dir', required=True)
    ap.add_argument('--defended-prefix', required=True)
    ap.add_argument('--undefended-prefix', required=True)
    ap.add_argument('--label', default='comparison')
    ap.add_argument('--out', default='overhead-results.md')
    ap.add_argument('--json-out', default=None)
    args = ap.parse_args()

    print(f'[{datetime.now().isoformat()}] Loading traces from {args.traces_dir}')
    print(f'  Defended prefix:   {args.defended_prefix}')
    print(f'  Undefended prefix: {args.undefended_prefix}')

    def_rows, def_files = load_condition(args.traces_dir, args.defended_prefix)
    und_rows, und_files = load_condition(args.traces_dir, args.undefended_prefix)
    print(f'  Defended:   {len(def_rows)} traces from {len(def_files)} runs')
    print(f'  Undefended: {len(und_rows)} traces from {len(und_files)} runs')

    if not def_rows or not und_rows:
        print('ERROR: missing traces for one or both conditions', file=sys.stderr)
        sys.exit(1)

    def_by_url = aggregate(def_rows)
    und_by_url = aggregate(und_rows)

    def_means = url_means(def_by_url)
    und_means = url_means(und_by_url)

    common = sorted(set(def_means) & set(und_means))
    print(f'  Common URLs: {len(common)}')
    if not common:
        print('ERROR: no common URLs to compare', file=sys.stderr)
        sys.exit(1)

    # Per-URL ratios (defended / undefended)
    bw_ratios, pkt_ratios, lat_ratios = [], [], []
    out_bw_ratios, in_bw_ratios = [], []
    bw_overhead_pct, pkt_overhead_pct, lat_overhead_pct = [], [], []
    per_url_rows = []

    for url in common:
        d = def_means[url]
        u = und_means[url]
        if u['total_bytes'] == 0 or u['n_pkts'] == 0:
            continue
        bw_r = d['total_bytes'] / u['total_bytes']
        pkt_r = d['n_pkts'] / u['n_pkts']
        bw_ratios.append(bw_r)
        pkt_ratios.append(pkt_r)
        out_bw_ratios.append(d['out_bytes'] / u['out_bytes'] if u['out_bytes'] else float('nan'))
        in_bw_ratios.append(d['in_bytes'] / u['in_bytes'] if u['in_bytes'] else float('nan'))
        bw_overhead_pct.append((bw_r - 1) * 100)
        pkt_overhead_pct.append((pkt_r - 1) * 100)
        if u['duration_s'] > 0:
            lat_r = d['duration_s'] / u['duration_s']
            lat_ratios.append(lat_r)
            lat_overhead_pct.append((lat_r - 1) * 100)
        per_url_rows.append({
            'url': url,
            'def_bytes': d['total_bytes'],
            'und_bytes': u['total_bytes'],
            'bw_overhead_pct': (bw_r - 1) * 100,
            'def_pkts': d['n_pkts'],
            'und_pkts': u['n_pkts'],
            'pkt_overhead_pct': (pkt_r - 1) * 100,
            'def_dur_s': d['duration_s'],
            'und_dur_s': u['duration_s'],
            'lat_overhead_pct': ((d['duration_s'] / u['duration_s']) - 1) * 100 if u['duration_s'] > 0 else None,
            'def_traces': d['n_traces'],
            'und_traces': u['n_traces'],
        })

    s_bw = stats(bw_overhead_pct)
    s_pkt = stats(pkt_overhead_pct)
    s_lat = stats(lat_overhead_pct)
    s_out = stats([(r - 1) * 100 for r in out_bw_ratios if not math.isnan(r)])
    s_in = stats([(r - 1) * 100 for r in in_bw_ratios if not math.isnan(r)])

    # Aggregate dataset-level totals (sum across all matched URLs)
    def_total_bytes = sum(def_means[u]['total_bytes'] * def_means[u]['n_traces'] for u in common)
    und_total_bytes = sum(und_means[u]['total_bytes'] * und_means[u]['n_traces'] for u in common)
    def_total_pkts = sum(def_means[u]['n_pkts'] * def_means[u]['n_traces'] for u in common)
    und_total_pkts = sum(und_means[u]['n_pkts'] * und_means[u]['n_traces'] for u in common)
    overall_bw_overhead = (def_total_bytes / und_total_bytes - 1) * 100 if und_total_bytes else None
    overall_pkt_overhead = (def_total_pkts / und_total_pkts - 1) * 100 if und_total_pkts else None

    # Build the markdown report
    md = []
    md.append(f'# Overhead Analysis — {args.label}')
    md.append('')
    md.append(f'Generated: {datetime.now().isoformat()}')
    md.append(f'Traces dir: `{args.traces_dir}`')
    md.append('')
    md.append('## Dataset')
    md.append('')
    md.append('| Condition | Runs | Traces | Common-URL traces |')
    md.append('|---|---|---|---|')
    n_def_common = sum(def_means[u]['n_traces'] for u in common)
    n_und_common = sum(und_means[u]['n_traces'] for u in common)
    md.append(f'| Defended (`{args.defended_prefix}*`)   | {len(def_files)} | {len(def_rows)} | {n_def_common} |')
    md.append(f'| Undefended (`{args.undefended_prefix}*`) | {len(und_files)} | {len(und_rows)} | {n_und_common} |')
    md.append(f'| Common URLs | — | — | {len(common)} |')
    md.append('')
    md.append('## Headline Results')
    md.append('')
    md.append('### Overall (totals across all matched traces)')
    md.append('')
    md.append('| Metric | Defended | Undefended | Overhead |')
    md.append('|---|---|---|---|')
    md.append(f'| Total bytes | {def_total_bytes:,.0f} | {und_total_bytes:,.0f} | **{overall_bw_overhead:+.2f}%** |')
    md.append(f'| Total packets | {def_total_pkts:,.0f} | {und_total_pkts:,.0f} | **{overall_pkt_overhead:+.2f}%** |')
    md.append('')
    md.append('### Per-URL averages (mean of per-URL overhead %)')
    md.append('')
    md.append('| Metric | Mean ± Std | Median | p95 | Min | Max | n URLs |')
    md.append('|---|---|---|---|---|---|---|')
    for label, s in [('Bandwidth overhead', s_bw),
                     ('Packet count overhead', s_pkt),
                     ('Latency (PLT) overhead', s_lat),
                     ('Outgoing bandwidth overhead', s_out),
                     ('Incoming bandwidth overhead', s_in)]:
        if s is None:
            md.append(f'| {label} | n/a | | | | | |')
            continue
        md.append(f'| {label} | {s["mean"]:+.2f}% ± {s["std"]:.2f} | {s["median"]:+.2f}% | {s["p95"]:+.2f}% | {s["min"]:+.2f}% | {s["max"]:+.2f}% | {s["n"]} |')
    md.append('')
    md.append('## Interpretation')
    md.append('')
    target = 120.0
    if s_bw is not None:
        delta = s_bw['mean'] - target
        md.append(f'- WTF-PAD V8 Improved targets **+{target:.0f}%** bandwidth overhead.')
        md.append(f'- Measured per-URL mean: **{s_bw["mean"]:+.2f}%**  (delta vs target: {delta:+.2f} pp)')
        md.append(f'- Measured overall (volume-weighted): **{overall_bw_overhead:+.2f}%**')
    md.append('')
    md.append('## Top 10 URLs by Bandwidth Overhead')
    md.append('')
    md.append('| URL | Def bytes | Und bytes | BW overhead | Pkt overhead | Lat overhead |')
    md.append('|---|---|---|---|---|---|')
    sorted_rows = sorted(per_url_rows, key=lambda r: r['bw_overhead_pct'], reverse=True)
    for r in sorted_rows[:10]:
        lat = f"{r['lat_overhead_pct']:+.1f}%" if r['lat_overhead_pct'] is not None else 'n/a'
        md.append(f"| `{r['url']}` | {r['def_bytes']:,.0f} | {r['und_bytes']:,.0f} | {r['bw_overhead_pct']:+.1f}% | {r['pkt_overhead_pct']:+.1f}% | {lat} |")
    md.append('')
    md.append('## Bottom 10 URLs by Bandwidth Overhead')
    md.append('')
    md.append('| URL | Def bytes | Und bytes | BW overhead | Pkt overhead | Lat overhead |')
    md.append('|---|---|---|---|---|---|')
    for r in sorted_rows[-10:]:
        lat = f"{r['lat_overhead_pct']:+.1f}%" if r['lat_overhead_pct'] is not None else 'n/a'
        md.append(f"| `{r['url']}` | {r['def_bytes']:,.0f} | {r['und_bytes']:,.0f} | {r['bw_overhead_pct']:+.1f}% | {r['pkt_overhead_pct']:+.1f}% | {lat} |")
    md.append('')

    with open(args.out, 'w') as f:
        f.write('\n'.join(md))
    print(f'\nReport written to {args.out}')

    if args.json_out:
        out_json = {
            'timestamp': datetime.now().isoformat(),
            'label': args.label,
            'defended': {'prefix': args.defended_prefix, 'runs': len(def_files), 'traces': len(def_rows)},
            'undefended': {'prefix': args.undefended_prefix, 'runs': len(und_files), 'traces': len(und_rows)},
            'common_urls': len(common),
            'overall_bw_overhead_pct': overall_bw_overhead,
            'overall_pkt_overhead_pct': overall_pkt_overhead,
            'per_url_bw_overhead_stats': s_bw,
            'per_url_pkt_overhead_stats': s_pkt,
            'per_url_lat_overhead_stats': s_lat,
            'per_url_out_bw_overhead_stats': s_out,
            'per_url_in_bw_overhead_stats': s_in,
            'per_url_rows': per_url_rows,
        }
        with open(args.json_out, 'w') as f:
            json.dump(out_json, f, indent=2)
        print(f'JSON written to {args.json_out}')


if __name__ == '__main__':
    main()
