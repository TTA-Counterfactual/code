"""Typeset the archived common-threshold sensitivity counts for the manuscript."""

from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path

from s1_checkpoint import atomic_write


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('stfar', 'amrod')
THRESHOLDS = tuple(map(Decimal, ('0', '0.001', '0.005', '0.010', '0.025', '0.050', '0.100')))
COUNTS = ('positive', 'negative', 'unresolved')


def totals(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['method'], row['repeat_control'], Decimal(row['threshold_pp'])].append(row)
    expected = {(method, control, threshold) for method in METHODS
                for control in ('False', 'True') for threshold in THRESHOLDS}
    if grouped.keys() != expected:
        raise ValueError('The archived threshold grid is incomplete')
    summaries = {}
    for key, values in grouped.items():
        counts = tuple(sum(int(row[field]) for row in values) for field in COUNTS)
        expected_events = 1050 if key[0] == 'stfar' else 1023
        if len(values) != 7 or len({row['condition'] for row in values}) != 7 or sum(counts) != expected_events:
            raise ValueError(f'Unexpected coverage for {key}')
        summaries[key] = counts
    return summaries


def render(summaries):
    lines = [r'\begin{table}[H]',
             r'\caption{\rev{Sign counts for defined historical events at common AP50:95 magnitude thresholds (pp). An event is unresolved when its magnitude is at or below the threshold or it fails the RepeatUpdate criterion when that criterion is applied.}\label{tab:utility-thresholds}}',
             r'\centering', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{@{}rlrrrrrr@{}}', r'\toprule',
             r'& & \multicolumn{3}{c}{\rev{STFAR}} & \multicolumn{3}{c}{\rev{AMROD}} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
             r'\rev{Threshold} & \rev{RepeatUpdate} & \rev{Positive} & \rev{Negative} & \rev{Unresolved} & \rev{Positive} & \rev{Negative} & \rev{Unresolved} \\',
             r'\midrule']
    for threshold in THRESHOLDS:
        for control, label in (('False', 'Off'), ('True', 'On')):
            counts = [value for method in METHODS for value in summaries[method, control, threshold]]
            cells = [f'{threshold:.3f}', label, *map(str, counts)]
            lines.append(' & '.join(r'\rev{' + value + '}' for value in cells) + r' \\')
    lines.extend((r'\bottomrule', r'\end{tabular}}', r'\end{table}', ''))
    return '\n'.join(lines)


if __name__ == '__main__':
    source = ROOT / 'results/historical_event_analysis/utility_thresholds.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        tex = render(totals(list(csv.DictReader(stream))))
    atomic_write(ROOT / 'manuscript/tables/utility_threshold_counts.tex', tex.encode('utf-8'))
