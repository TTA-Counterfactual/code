"""Collect the verified historical probe-bootstrap summaries into final tables."""

from collections import Counter
import csv
from io import StringIO

from historical_prediction_inputs import BATCHES, EVENTS, ROOT
from s1_checkpoint import atomic_write


TABLES = ROOT / 'tables'
ORDER = {
    'dawn_sand': 'DAWN Sand', 'clipart_original': 'Clipart', 'exdark_low_light': 'ExDark',
    'pascal_c_fog': 'PASCAL-C Fog', 'pascal_c_gaussian_noise': 'PASCAL-C Gaussian Noise',
    'coco_fog_s5': 'COCO-C Fog', 'coco_gaussian_noise_s5': 'COCO-C Gaussian Noise',
}
METHODS = ('amrod', 'stfar')
SIGNS = ('beneficial', 'harmful', 'inconclusive')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def save_csv(path, rows):
    output = StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, output.getvalue().encode('utf-8'))


def collect():
    expected = Counter((row['condition'], row['method']) for row in read(EVENTS) if row['valid'] == 'True')
    support, thresholds, monitor = [], [], []
    for condition in ORDER:
        stem = 'dawn' if condition == 'dawn_sand' else BATCHES[condition].stem
        source = read(TABLES / f'{stem}_bootstrap_class_counts.csv')
        for method in METHODS:
            selected = [row for row in source if row['method'] == method]
            defined = sum(int(row['events']) for row in selected)
            if defined != expected[condition, method] or any(
                row['joint_label'] not in SIGNS or row['bootstrap_label'] not in SIGNS for row in selected
            ):
                raise ValueError(f'Unexpected Bootstrap coverage for {method} {condition}')
            counts = {f'{label}_{sign}': sum(int(row['events']) for row in selected if row[label] == sign)
                      for label in ('bootstrap_label', 'joint_label') for sign in SIGNS}
            support.append(dict(condition=condition, method=method, defined=defined, **counts))
        groups = read(TABLES / f'{stem}_threshold_fates.csv')
        if len(groups) != 12 or any(int(row['events']) != expected[condition, row['method']] for row in groups):
            raise ValueError(f'Unexpected target-fate coverage for {condition}')
        thresholds.extend(dict(condition=condition, **row) for row in groups)
        joint, = [row for row in read(TABLES / f'{stem}_monitor_bootstrap_sensitivity.csv') if row['label'] == 'joint_label']
        counts = {key: int(joint[key]) for key in ('tp', 'fp', 'tn', 'fn', 'excluded')}
        if sum(counts.values()) != expected[condition, 'amrod']:
            raise ValueError(f'Unexpected Monitor coverage for {condition}')
        monitor.append(dict(condition=condition, **counts))
    monitor.append(dict(condition='all_conditions', **{k: sum(row[k] for row in monitor)
                                                       for k in ('tp', 'fp', 'tn', 'fn', 'excluded')}))
    return support, thresholds, monitor


def tex(support):
    lines = [
        r'\begin{table}[H]',
        r'\caption{\rev{Paired probe-bootstrap intervals by condition and method.}\label{tab:probe-bootstrap}}',
        r'\centering', r'\small', r'\setlength{\tabcolsep}{4.5pt}',
        r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'& \multicolumn{3}{c}{\rev{AMROD}} & \multicolumn{3}{c}{\rev{STFAR}} \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
        r'\rev{Condition} & \rev{Defined} & \rev{Positive} & \rev{Negative} & \rev{Defined} & \rev{Positive} & \rev{Negative} \\',
        r'\midrule',
    ]
    values = {(row['condition'], row['method']): row for row in support}
    for condition, name in ORDER.items():
        numbers = [values[condition, method][key] for method in METHODS
                   for key in ('defined', 'bootstrap_label_beneficial', 'bootstrap_label_harmful')]
        lines.append(' & '.join(f'\\rev{{{value}}}' for value in (name, *numbers)) + r' \\')
    lines.extend((r'\bottomrule', r'\end{tabular}', r'\end{table}', ''))
    return '\n'.join(lines).encode('utf-8')


if __name__ == '__main__':
    support, thresholds, monitor = collect()
    save_csv(TABLES / 'probe_bootstrap_support_by_condition.csv', support)
    save_csv(TABLES / 'probe_bootstrap_threshold_fates.csv', thresholds)
    save_csv(TABLES / 'probe_bootstrap_monitor_joint_counts.csv', monitor)
    destination = ROOT / 'manuscript/tables/probe_bootstrap_support.tex'
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(destination, tex(support))
    print(f"Collected {sum(row['defined'] for row in support)} defined historical events across {len(ORDER)} conditions")
