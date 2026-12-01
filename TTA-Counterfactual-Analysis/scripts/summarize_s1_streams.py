"""Summarize the formal seed expansion from verified stream-level results."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from s1_checkpoint import atomic_write


ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / 'experiments/S1'
from study_paths import study_root

HISTORICAL = ROOT / 'data/reference/s1_verified_stream_means.csv'
HISTORICAL_RUNS = study_root(ROOT) / 'results/update_utility_formal50'
METRICS = {'AP50': 'U_AP50_pp', 'AP50:95': 'U_AP95_pp'}
BASE_SEEDS = {20261009, 20261010, 20261011}
ADDED_SEEDS = {20261012, 20261013, 20261014}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def read_verified_stream(job, analyzed, prediction, s1_work=S1, historical_runs=HISTORICAL_RUNS):
    flow = job['job']
    raw = s1_work / flow
    manifest_bytes = (raw / 'manifest.json').read_bytes()
    manifest_hash = sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    seed = int(job['seed'])
    historical = read_json(historical_runs / f'{job["method"]}_{job["condition"]}_seed20261009' / 'manifest.json')
    if (seed not in ADDED_SEEDS or manifest != dict(historical, seed=seed)
            or prediction['status'] != 'predictions_complete'
            or analyzed['status'] != 'offline_event_errors_complete' or analyzed['flow'] != flow
            or {prediction['manifest_sha256'], analyzed['manifest_sha256']} != {manifest_hash}
            or analyzed['events_sha256'] != sha256((raw / 'events.json').read_bytes()).hexdigest()):
        raise ValueError(f'Unmatched protocol or completion receipts for {flow}')

    events = read_csv(s1_work / 'results/formal50_event_analysis' / flow / 'candidate_events.csv')
    valid = [row for row in events if row['valid'] == 'True']
    candidates = sorted(int(row['candidate']) for row in events)
    if (candidates != manifest['sample_update_indices_one_based'] or len(events) != 50
            or Counter(int(row['stratum']) for row in events) != dict.fromkeys(range(1, 6), 10)
            or not valid or analyzed['candidates'] != len(events) or analyzed['valid'] != len(valid)
            or any(row['flow'] != flow or int(row['seed']) != seed for row in events)):
        raise ValueError(f'Candidate coverage or seed mismatch for {flow}')

    result = dict(flow=flow, method=job['method'], condition=job['condition'], seed=seed,
                  source='added', candidates=len(events), valid=len(valid), undefined=len(events) - len(valid))
    for field in METRICS.values():
        values = [float(row[field]) for row in valid]
        if not all(map(math.isfinite, values)):
            raise ValueError(f'Nonfinite {field} in {flow}')
        result[f'mean_{field}'] = mean(values)
    return result


def collect(historical=HISTORICAL, historical_runs=HISTORICAL_RUNS,
            queue=ROOT / 'configs/stream_matrix.csv', s1_work=S1):
    columns = ('flow', 'method', 'condition', 'seed', 'candidates', 'valid', 'undefined',
               'mean_U_AP50_pp', 'mean_U_AP95_pp')
    rows = [dict({key: row[key] for key in columns}, source='historical') for row in read_csv(historical) if int(row['seed']) in BASE_SEEDS]
    baseline_groups = defaultdict(set)
    for row in rows:
        baseline_groups[row['method'], row['condition']].add(int(row['seed']))
    if (len(rows) != 42 or len(baseline_groups) != 14
            or any(seeds != BASE_SEEDS for seeds in baseline_groups.values())):
        raise ValueError('Historical streams do not cover the expected methods, conditions and seeds')
    for job in read_csv(queue):
        flow = job['job']
        offline = s1_work / 'results/formal50_event_analysis' / flow / 'SUCCESS.json'
        if int(job['seed']) in ADDED_SEEDS and offline.is_file():
            raw = s1_work / flow / 'PREDICTIONS_SUCCESS.json'
            rows.append(read_verified_stream(job, read_json(offline), read_json(raw), s1_work, historical_runs))
    if len({row['flow'] for row in rows}) != len(rows):
        raise ValueError('A stream occurs more than once')
    return sorted(rows, key=lambda row: (row['method'], row['condition'], int(row['seed'])))


def stream_estimate(values):
    n = len(values)
    center, sd = mean(values), stdev(values)
    half_width = t.ppf(.975, n - 1) * sd / math.sqrt(n)
    return dict(n=n, mean_pp=center, stream_sd_pp=sd, t95_low_pp=center - half_width,
                t95_high_pp=center + half_width, min_attainable_two_sided_p=2. ** (1 - n))


def exact_sign_flip_p(values):
    # Match the archived two-sided statistic and tolerance for ties.
    values = np.asarray(values, dtype=float)
    observed = abs(np.mean(values))
    return sum(abs(np.mean(values * signs)) >= observed - 1e-12
               for signs in product((-1, 1), repeat=len(values))) / 2 ** len(values)


def summarize(rows, sign_flip_p):
    groups = defaultdict(list)
    for row in rows:
        groups[row['method'], row['condition']].append(row)
    summary = []
    for (method, condition), streams in groups.items():
        if not any(row['source'] == 'added' for row in streams):
            continue
        seeds = {int(row['seed']) for row in streams}
        complete = seeds == BASE_SEEDS | ADDED_SEEDS
        for metric, utility in METRICS.items():
            baseline = [float(row[f'mean_{utility}']) for row in streams if row['source'] == 'historical']
            values = [float(row[f'mean_{utility}']) for row in streams]
            estimate = stream_estimate(values)
            summary.append(dict(method=method, condition=condition, metric=metric,
                                coverage='complete' if complete else 'partial',
                                seeds=';'.join(str(seed) for seed in sorted(seeds)), n=estimate['n'],
                                historical_mean_pp=mean(baseline), mean_pp=estimate['mean_pp'],
                                stream_sd_pp=estimate['stream_sd_pp'], t95_low_pp=estimate['t95_low_pp'],
                                t95_high_pp=estimate['t95_high_pp'],
                                raw_exact_two_sided_p=sign_flip_p(values) if complete else '',
                                min_attainable_two_sided_p=estimate['min_attainable_two_sided_p']))
    return summary


def summarize_paired(rows, sign_flip_p):
    by_condition = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_condition[row['condition']][row['method']][int(row['seed'])] = float(row['mean_U_AP95_pp'])
    seeds = sorted(BASE_SEEDS | ADDED_SEEDS)
    paired = []
    for condition, methods in sorted(by_condition.items()):
        amrod, stfar = methods['amrod'], methods['stfar']
        if not all(seed in amrod and seed in stfar for seed in seeds):
            continue
        # Retain the original observational contrast and pair by seed ID.
        differences = [amrod[seed] - stfar[seed] for seed in seeds]
        paired.append(dict(condition=condition, contrast='AMROD minus STFAR', metric='AP50:95',
                           seeds=';'.join(map(str, seeds)), **stream_estimate(differences),
                           raw_exact_two_sided_p=sign_flip_p(differences)))
    return paired


def save_csv(path, rows):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, output.getvalue().encode('utf-8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', type=Path, default=HISTORICAL)
    parser.add_argument('--historical-runs', type=Path, default=HISTORICAL_RUNS)
    parser.add_argument('--queue', type=Path, default=ROOT / 'configs/stream_matrix.csv')
    parser.add_argument('--s1-work', type=Path, default=S1)
    parser.add_argument('--output', type=Path, default=ROOT / 'tables')
    args = parser.parse_args()
    streams = collect(args.historical, args.historical_runs, args.queue, args.s1_work)
    summary = summarize(streams, exact_sign_flip_p)
    paired = summarize_paired(streams, exact_sign_flip_p)
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / 's1_verified_stream_means.csv', streams)
    if summary:
        save_csv(args.output / 's1_incremental_stream_summary.csv', summary)
    if paired:
        save_csv(args.output / 's1_paired_native_utility_contrasts.csv', paired)
    print(f'{sum(row["source"] == "added" for row in streams)} added streams verified; '
          f'{len(paired)} complete six-pair contrasts', flush=True)
