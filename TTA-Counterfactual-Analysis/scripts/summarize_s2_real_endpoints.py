"""Combine complete Table 2 source/student pairs and report seed-level uncertainty."""

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from s1_checkpoint import atomic_write


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'experiments/S2/results/real_domains'
EVIDENCE = ROOT / 'data/reference/endpoints'
DOMAINS = {'DAWN': ('dawn', 1027), 'ExDark': ('exdark', 2563)}
ADDED = (20261010, 20261011)
METRICS = {'AP50': 'AP50', 'AP50:95': 'AP50_95'}


def checked_metrics(folder, domain, method, role, seed, images):
    mark = folder / 'SUCCESS.json'
    if not mark.is_file():
        return None
    receipt = json.loads(mark.read_bytes())
    matching = json.loads((folder / 'metrics.json').read_bytes())
    record = receipt['subsets']['all']
    if (receipt != matching or receipt['status'] != 'succeeded' or receipt['dataset'] != domain
            or receipt['method'] != f'{method}_{role}' or receipt['seed'] != seed
            or receipt['images'] != images or record['images'] != images):
        raise ValueError(f'Endpoint receipt does not match seed, method, or image scope: {folder}')
    if not all(math.isfinite(record[key]) and 0 <= record[key] <= 100 for key in METRICS.values()):
        raise ValueError(f'Invalid metric receipt: {folder}')
    return {metric: record[key] for metric, key in METRICS.items()}


def row(dataset, method, seed, metric, source, final):
    return dict(dataset=dataset, method=method, seed=seed, metric=metric,
                source_pp=source, final_pp=final, gain_pp=final - source)


def collect(evidence=EVIDENCE, work=WORK):
    with (evidence / 'native_performance_full_precision.csv').open(encoding='utf-8-sig', newline='') as file:
        old = [row(entry['dataset'], entry['method'].upper(), int(entry['seed']), entry['metric'],
                   float(entry['source_pp']), float(entry['student_pp']))
               for entry in csv.DictReader(file) if entry['dataset'] in DOMAINS]
    expected = {(dataset, method, 20261009, metric) for dataset in DOMAINS for method in ('AMROD', 'STFAR') for metric in METRICS}
    if len(old) != len(expected) or {(r['dataset'], r['method'], r['seed'], r['metric']) for r in old} != expected:
        raise ValueError('Archived real-domain seed coverage differs from Table 2')
    rows = old.copy()
    for dataset, (domain, images) in DOMAINS.items():
        for method in ('amrod', 'stfar'):
            for seed in ADDED:
                pair = [checked_metrics(work / domain / f'{method}_{role}' / f'seed{seed}',
                                        domain, method, role, seed, images) for role in ('source', 'student')]
                if all(part is not None for part in pair):
                    rows.extend(row(dataset, method.upper(), seed, metric, pair[0][metric], pair[1][metric]) for metric in METRICS)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for record in rows:
        groups[record['dataset'], record['method'], record['metric']].append(record)
    summary = []
    for (dataset, method, metric), group in groups.items():
        seeds = sorted(record['seed'] for record in group)
        n = len(seeds)
        if n == 1:
            continue
        critical = t.ppf(.975, n - 1)
        for field in ('source_pp', 'final_pp', 'gain_pp'):
            values = [record[field] for record in group]
            center, spread = mean(values), stdev(values)
            half = critical * spread / math.sqrt(n)
            summary.append(dict(dataset=dataset, method=method, metric=metric, quantity=field,
                                n=n, coverage='complete' if n == 3 else 'partial',
                                seeds=';'.join(map(str, seeds)), mean_pp=center, sd_pp=spread,
                                t95_low_pp=center - half, t95_high_pp=center + half))
    return summary


def write(path, rows):
    buf = StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buf.getvalue().encode('utf-8'))


def endpoint_arguments(description, default_results):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--archive', type=Path, default=EVIDENCE, help='Original Table 2 CSV directory')
    parser.add_argument('--results', type=Path, default=default_results, help='Directory of completed endpoint receipts')
    parser.add_argument('--output', type=Path, help='Directory for the exported coverage, seed means and summaries')
    return parser.parse_args()


def main():
    args = endpoint_arguments(__doc__, WORK)
    pairs = collect(args.archive, args.results)
    summary = summarize(pairs)
    table_dir = args.output or ROOT / 'tables'
    if args.output is not None or summary:
        table_dir.mkdir(parents=True, exist_ok=True)
        write(table_dir / 's2_real_endpoints_by_seed.csv', pairs)
    if summary:
        write(table_dir / 's2_real_endpoint_summary.csv', summary)
    added = {(x['dataset'], x['method'], x['seed']) for x in pairs if x['seed'] in ADDED}
    print(f'{len(added)} added real-domain seed pairs verified')


if __name__ == '__main__':
    main()
