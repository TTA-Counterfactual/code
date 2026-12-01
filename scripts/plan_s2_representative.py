"""Plan and report the seven native endpoint stability conditions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from s1_checkpoint import atomic_write
from summarize_s2_real_endpoints import EVIDENCE, ROOT, checked_metrics, row, write
from summarize_s2_stfar_clipart import CLIPART_TEST_LIST, collect as stfar_clipart
from summarize_s2_synthetic_endpoints import METRICS, checked_archive, checked_student, fraction


S2 = ROOT / 'experiments/S2'
SEEDS = (20261009, 20261010, 20261011)
CONDITIONS = (
    ('COCO-C Fog S5', 'coco_fog_s5', 'COCO-C', 'fog', 5000),
    ('COCO-C Gaussian Noise S5', 'coco_gaussian_noise_s5', 'COCO-C', 'gaussian_noise', 5000),
    ('PASCAL-C Fog S5', 'pascal_c_fog', 'PASCAL-C', 'fog', 4952),
    ('PASCAL-C Gaussian Noise S5', 'pascal_c_gaussian_noise', 'PASCAL-C', 'gaussian_noise', 4952),
    ('Clipart', 'clipart_original', 'Clipart', '', 500),
    ('ExDark', 'exdark_low_light', 'ExDark', '', 2563),
    ('DAWN Sand', 'dawn_sand', 'DAWN', '', 323),
)
METHODS = ('STFAR', 'AMROD')


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def matched_plan(evidence=EVIDENCE, work=S2, test_list=CLIPART_TEST_LIST):
    archive = checked_archive(evidence)
    real = read(evidence / 'native_real_all_subsets_endpoints.csv')
    clip = read(evidence / 'clipart_amrod_saved_endpoints.csv')
    stfar = {r['seed']: r for r in stfar_clipart(evidence, work, test_list)}
    plan, pairs = [], []
    for label, key, dataset, corruption, images in CONDITIONS:
        for method in METHODS:
            low = method.lower()
            for seed in SEEDS:
                fixed, final, evidence = {}, {}, ''
                if corruption:
                    baseline = archive[dataset, method][corruption, 5]
                    fixed = {metric: baseline[name][0] for name, metric in METRICS[dataset].items()}
                    if seed == SEEDS[0]:
                        final = {metric: baseline[name][1] for name, metric in METRICS[dataset].items()}
                        evidence = 'native_corruption_all_cells.csv'
                    else:
                        result = checked_student(dataset, method, corruption, 5, seed, results=work/'results')
                        if result is not None:
                            final = {metric: result[name] for name, metric in METRICS[dataset].items()}
                            evidence = 'S2 fixed-final checkpoint and scoring receipt'
                elif dataset == 'Clipart':
                    if method == 'STFAR':
                        fixed = {'AP50': stfar[SEEDS[0]]['source_pp']}
                        if seed in stfar:
                            final = {'AP50': stfar[seed]['final_pp']}
                            evidence = 'clipart_stfar_fixed_endpoints.csv' if seed == SEEDS[0] else 'S2 Clipart epoch-10 score receipt'
                    else:
                        source, = [r for r in clip if int(r['seed']) == seed and r['endpoint'] == 'fixed source']
                        student, = [r for r in clip if int(r['seed']) == seed and r['endpoint'] == 'fixed final student']
                        assert int(source['images']) == int(student['images']) == images
                        fixed = {'AP50': fraction(source['mAP50_VOC2007'])}
                        final = {'AP50': fraction(student['mAP50_VOC2007'])}
                        evidence = 'clipart_amrod_saved_endpoints.csv'
                else:
                    domain = 'dawn' if dataset == 'DAWN' else 'exdark'
                    subset = 'sand' if dataset == 'DAWN' else 'all'
                    source, = [r for r in real if (r['dataset'],r['subset'],r['method'],int(r['seed']),int(r['images']))
                               == (domain,subset,f'{low}_source',SEEDS[0],images)]
                    fixed = {'AP50': float(source['AP50']), 'AP50:95': float(source['AP50_95'])}
                    if dataset == 'ExDark' and seed == SEEDS[0]:
                        student, = [r for r in real if (r['dataset'],r['subset'],r['method'],int(r['seed']),int(r['images']))
                                    == (domain,subset,f'{low}_student',seed,images)]
                        final = {'AP50': float(student['AP50']), 'AP50:95': float(student['AP50_95'])}
                        evidence = 'native_real_all_subsets_endpoints.csv (full ExDark)'
                    else:
                        run_domain = 'dawn_sand' if dataset == 'DAWN' else 'exdark'
                        output = work / f'results/real_domains/{run_domain}/{low}_student/seed{seed}'
                        final = checked_metrics(output, run_domain, low, 'student', seed, images) or {}
                        if final:
                            evidence = f'S2 {run_domain} fixed-student score receipt'
                    # Sand scores from all-weather adaptation are out of scope.
                status = 'verified' if final else 'pending_native_run'
                if dataset == 'DAWN' and not final and not (work / f'inputs/dawn_sand/CPU_PREFLIGHT_{seed}.json').is_file():
                    status = 'pending_sand_only_runner'
                plan.append(dict(condition=label, condition_id=key, dataset=dataset, method=method,
                                 seed=seed, adaptation_images=images, evaluation_images=images,
                                 metrics=';'.join(fixed), status=status, evidence=evidence,
                                 s1_reuse='incompatible adaptation stream and endpoint state'))
                if final:
                    assert final.keys() == fixed.keys()
                    pairs.extend(dict(**row(label, method, seed, metric, fixed[metric], final[metric]), evidence=evidence)
                                 for metric in fixed)
    assert len(plan) == 42
    return plan, pairs


def complete_results(pairs):
    groups = defaultdict(list)
    for entry in pairs:
        groups[entry['dataset'], entry['method'], entry['metric']].append(entry)
    statistics = []
    for (condition, method, metric), group in groups.items():
        if sorted(r['seed'] for r in group) == list(SEEDS):
            values = {}
            for field in ('source_pp', 'final_pp', 'gain_pp'):
                sample = [r[field] for r in group]
                values[f'{field}_mean'] = mean(sample)
                values[f'{field}_sd'] = stdev(sample)
            statistics.append(dict(condition=condition, method=method, metric=metric,
                                   seeds=';'.join(map(str, SEEDS)), **values))
    return statistics


def render_table(statistics):
    rows = []
    grouped = {(r['condition'], r['method'], r['metric']): r for r in statistics}
    for condition, _, dataset, _, _ in CONDITIONS:
        for method in METHODS:
            for metric in (('AP50',) if dataset in ('PASCAL-C','Clipart') else ('AP50','AP50:95')):
                data = grouped.get((condition, method, metric))
                if data is None:
                    estimates = ['---'] * 3
                else:
                    estimates = [r'\(' + f"{data[field+'_mean']:{sign}.2f}" + r'\pm' +
                                 f"{data[field+'_sd']:.2f}" + r'\)' for field, sign in
                                 (('source_pp',''),('final_pp',''),('gain_pp','+'))]
                rows.append(' & '.join(r'\rev{' + cell + '}' for cell in [condition, method, metric, *estimates]) + r' \\')
    return '\n'.join([*rows, r'\bottomrule']) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=EVIDENCE)
    parser.add_argument('--s2-work', type=Path, default=S2)
    parser.add_argument('--clipart-test-list', type=Path, default=CLIPART_TEST_LIST)
    parser.add_argument('--output', type=Path,
                        help='Export all four outputs to a separate directory')
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    plan, pairs = matched_plan(args.archive, args.s2_work, args.clipart_test_list)
    statistics = complete_results(pairs)
    table_dir = args.output or ROOT / 'tables'
    write((args.output or S2) / 'representative_endpoint_plan.csv', plan)
    write(table_dir / 's2_representative_endpoints_by_seed.csv', pairs)
    write(table_dir / 's2_representative_endpoint_summary.csv', statistics)
    atomic_write((args.output or ROOT / 'manuscript/tables') / 's2_representative_rows.tex',
                 render_table(statistics).encode('utf-8'))
    print(f"{sum(p['status'] == 'verified' for p in plan)}/42 condition-method-seed pairs verified; "
          f"{len({(s['condition'],s['method']) for s in statistics})}/14 method-condition groups have all three seeds.")
