"""Summarize the Table 2 synthetic dataset endpoints from complete 45-cell seeds."""

from collections import defaultdict
import csv
from functools import partial
import json
import math
from statistics import mean

from s2_endpoint_layout import stem
from summarize_s2_real_endpoints import EVIDENCE, ROOT, endpoint_arguments, row, summarize, write


METRICS = {'COCO-C': {'mAP50': 'AP50', 'mAP50_95': 'AP50:95'}, 'PASCAL-C': {'AP50_VOC2007': 'AP50'}}
IMAGE_COUNTS = {'COCO-C': 5000, 'PASCAL-C': 4952}
FIELD = {'AP50_VOC2007': 'mAP50_VOC2007'}
SEEDS = (20261009, 20261010, 20261011)
RESULTS = ROOT / 'experiments/S2/results'


def archive_rows(name, evidence):
    with (evidence / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def fraction(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Table 2 AP must be a finite fraction')
    return 100 * value


def checked_archive(evidence=EVIDENCE):
    archives = defaultdict(lambda: defaultdict(dict))
    for record in archive_rows('native_corruption_all_cells.csv', evidence):
        dataset, method, metric = record['dataset'], record['method'], record['metric']
        if (dataset not in METRICS or method not in ('amrod_student', 'stfar_student')
                or metric not in METRICS[dataset] or int(record['images']) != IMAGE_COUNTS[dataset]
                or int(record['seed']) != SEEDS[0]):
            raise ValueError('Unexpected archived Table 2 synthetic endpoint')
        cell = (record['corruption'], int(record['severity']))
        existing = archives[dataset, method.removesuffix('_student').upper()][cell]
        if metric in existing:
            raise ValueError('Duplicated archived corruption and metric')
        existing[metric] = (fraction(record['source']), fraction(record['adapted']))
    expected = {(dataset, method) for dataset in METRICS for method in ('AMROD', 'STFAR')}
    if set(archives) != expected:
        raise ValueError('Historical Table 2 synthetic method coverage differs')
    for (dataset, method), cells in archives.items():
        corruptions = {corruption for corruption, _ in cells}
        if (len(corruptions) != 15 or set(cells) != {(c, s) for c in corruptions for s in (1, 3, 5)}
                or any(set(metrics) != set(METRICS[dataset]) for metrics in cells.values())):
            raise ValueError(f'{dataset} {method} does not match the archived 45-cell protocol')
    if any(set(archives[dataset, 'AMROD']) != set(archives[dataset, 'STFAR']) for dataset in METRICS):
        raise ValueError('The archived methods evaluated different corruption and severity cells')
    return archives


def checked_student(dataset, method, corruption, severity, seed, *, results=RESULTS):
    if method == 'AMROD':
        directory = results / 'amrod_synthetic' / stem(dataset, corruption, severity, seed) / 'student'
    else:
        domain = dataset.lower().replace('-', '_')
        directory = results / f'{domain}/stfar_student/{corruption}_s{severity}_seed{seed}_full'
    marker = directory / 'SUCCESS.json'
    if not marker.is_file():
        return None
    acceptance = json.loads(marker.read_bytes())
    metrics = json.loads((directory / 'metrics.json').read_bytes())
    expected = dict(dataset=dataset, corruption=corruption, severity=severity, seed=seed,
                    images=IMAGE_COUNTS[dataset], endpoint='fixed final student')
    if (acceptance['status'] != 'succeeded'
            or any(record[key] != value for record in (acceptance, metrics) for key, value in expected.items())
            or acceptance['method'] != ('AMROD' if method == 'AMROD' else
                                        'STFAR' if dataset == 'COCO-C' else 'stfar_student')
            or acceptance['method'] != metrics['method']
            or not acceptance.get('checkpoint_sha256') or acceptance['checkpoint_sha256'] != metrics['checkpoint_sha256']
            or acceptance['config_sha256'] != metrics['config_sha256']
            or acceptance['source_weight_sha256'] != metrics['source_weight_sha256']):
        raise ValueError(f'Unmatched Table 2 endpoint receipt: {directory}')
    scores = {}
    for metric in METRICS[dataset]:
        field = FIELD.get(metric, metric)
        if field in acceptance and acceptance[field] != metrics[field]:
            raise ValueError(f'Endpoint AP differs from the scoring receipt: {directory}')
        scores[metric] = fraction(metrics[field])
    return scores


def aggregate(archive, student_lookup=checked_student):
    coverage, matched = [], []
    for (dataset, method), cells in sorted(archive.items()):
        for seed in SEEDS:
            if seed == SEEDS[0]:
                verified = {cell: {name: pair[1] for name, pair in values.items()} for cell, values in cells.items()}
            else:
                verified = {cell: student_lookup(dataset, method, *cell, seed) for cell in cells}
            present = sum(values is not None for values in verified.values())
            coverage.append(dict(dataset=dataset, method=method, seed=seed, cells_verified=present,
                                 cells_expected=len(cells), coverage='complete' if present == len(cells) else 'partial'))
            if present != len(cells):
                continue
            for name, metric in METRICS[dataset].items():
                source = mean(values[name][0] for values in cells.values())
                student = mean(values[name] for values in verified.values())
                matched.append(row(dataset, method, seed, metric, source, student))
    return coverage, matched


def validate_historical_aggregate(matched, evidence=EVIDENCE):
    expected = {(r['dataset'], r['method'].upper(), r['metric']): (float(r['source_pp']), float(r['student_pp']))
                for r in archive_rows('native_performance_full_precision.csv', evidence) if r['dataset'] in METRICS}
    baseline = {(r['dataset'], r['method'], r['metric']): (r['source_pp'], r['final_pp'])
                for r in matched if r['seed'] == SEEDS[0]}
    if set(expected) != set(baseline) or any(
            not math.isclose(a, b, rel_tol=0, abs_tol=1e-10)
            for key in expected for a, b in zip(expected[key], baseline[key])):
        raise ValueError('Equal-weight cell aggregation does not reproduce archived Table 2')


def main():
    args = endpoint_arguments(__doc__, RESULTS)
    lookup = partial(checked_student, results=args.results)
    coverage, matched = aggregate(checked_archive(args.archive), lookup)
    validate_historical_aggregate(matched, args.archive)
    table_dir = args.output or ROOT / 'tables'
    coverage_dir = args.output or ROOT / 'audit'
    coverage_dir.mkdir(parents=True, exist_ok=True)
    write(coverage_dir / 's2_synthetic_seed_coverage.csv', coverage)
    statistics = summarize(matched)
    if args.output is not None or statistics:
        write(table_dir / 's2_synthetic_endpoints_by_seed.csv', matched)
    if statistics:
        write(table_dir / 's2_synthetic_endpoint_summary.csv', statistics)
    added = sum(r['seed'] in SEEDS[1:] and r['coverage'] == 'complete' for r in coverage)
    print(f'All archived synthetic Table 2 means reproduced; {added} added complete 45-cell seeds.')


if __name__ == '__main__':
    main()
