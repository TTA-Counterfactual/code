"""Typeset verified AMROD monitor diagnostics for the seven historical conditions."""

import csv
from pathlib import Path

from plot_utility_fn import CONDITIONS
from s1_checkpoint import atomic_write


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('precision', 'recall', 'specificity', 'f1')
COUNTS = ('tp', 'fp', 'tn', 'fn')


def point(row, metric, scale, digits):
    return f'{scale * float(row[metric]):.{digits}f}'


def interval(row, metric, scale, digits):
    estimate, low, high = (point(row, metric + suffix, scale, digits) for suffix in ('', '_lo', '_hi'))
    return f'{estimate} [{low}, {high}]'


def render(rows):
    keys = [*CONDITIONS, 'all_conditions']
    selected = [r for r in rows if r['policy'] == 'definite_only']
    groups = {r['condition']: r for r in selected}
    if len(selected) != len(keys) or groups.keys() != set(keys):
        raise ValueError('Expected seven condition-level diagnostics and the pooled estimate')
    pooled = groups['all_conditions']
    for field in ('streams', *COUNTS, 'uncertain', 'undefined'):
        if int(pooled[field]) != sum(int(groups[c][field]) for c in CONDITIONS):
            raise ValueError(f'Pooled {field} count differs from the condition summaries')
    if any(int(groups[c]['streams']) != 3 for c in CONDITIONS):
        raise ValueError('Expected three independent historical streams per condition')

    lines = [r'\begin{table}[H]',
             r'\caption{\rev{AMROD monitor diagnostics for events with a definite local AP50:95 sign. Precision, recall, specificity, F1 and balanced accuracy are percentages. Brackets give exploratory 95\% intervals from resampling whole streams within conditions. The odds ratio compares the odds of a beneficial event among Allow and Reject decisions.}\label{tab:monitor-condition}}',
             r'\centering', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{@{}lrrrrrrr@{}}', r'\toprule',
             r'\rev{Condition} & \rev{Events} & \rev{Precision} & \rev{Recall} & \rev{Specificity} & \rev{F1} & \rev{Balanced accuracy} & \rev{Odds ratio} \\',
             r'\midrule']
    for condition in keys:
        row = groups[condition]
        events = str(sum(int(row[field]) for field in COUNTS))
        values = [CONDITIONS.get(condition, 'Pooled'), events, *(point(row, key, 100, 1) for key in METRICS),
                  interval(row, 'balanced_accuracy', 100, 1), interval(row, 'odds_ratio', 1, 2)]
        if condition == 'all_conditions':
            lines.append(r'\midrule')
        lines.append(' & '.join(r'\rev{' + value + '}' for value in values) + r' \\')
    lines.extend((r'\bottomrule', r'\end{tabular}}', r'\end{table}', ''))
    return '\n'.join(lines)


if __name__ == '__main__':
    source = ROOT / 'results/historical_event_analysis/monitor_diagnostics.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        tex = render(list(csv.DictReader(stream)))
    atomic_write(ROOT / 'manuscript/tables/monitor_condition_diagnostics.tex', tex.encode('utf-8'))
