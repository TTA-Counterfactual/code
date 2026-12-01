"""Typeset the verified three-stream relationship summaries for the manuscript."""

import csv
from pathlib import Path

from plot_utility_fn import CONDITIONS
from s1_checkpoint import atomic_write


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('stfar', 'amrod')


def interval(row, field):
    return f"[{float(row[field + '_lo']):+.2f}, {float(row[field + '_hi']):+.2f}]"


def render(rows):
    indexed = {(row['condition'], row['method']): row for row in rows}
    if (len(rows) != 14 or indexed.keys() != {(c, m) for c in CONDITIONS for m in METHODS}
            or any(int(row['n_streams']) != 3 for row in rows) or sum(int(row['n']) for row in rows) != 2073):
        raise ValueError('Expected the original three-stream summary for all 14 method-condition pairs')
    lines = [r'\begin{table}[H]',
             r'\caption{\rev{Association between immediate AP50:95 utility and change in missed objects. The coefficients are means of three per-stream estimates. The exploratory 95\% Student-$t$ intervals use the three stream estimates. Slopes are missed objects per AP percentage point.}\label{tab:utility-misses}}',
             r'\centering', r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{@{}llrrrrr@{}}', r'\toprule',
             r'\rev{Condition} & \rev{Method} & \rev{Events} & \rev{Mean $\rho$} & \rev{95\% interval} & \rev{Mean slope} & \rev{95\% interval} \\',
             r'\midrule']
    for condition, label in CONDITIONS.items():
        for method in METHODS:
            row = indexed[condition, method]
            rho, slope = 'flow_mean_spearman', 'flow_mean_slope_fn_per_pp'
            values = [label, method.upper(), row['n'], f'{float(row[rho]):+.2f}', interval(row, rho),
                      f'{float(row[slope]):+.2f}', interval(row, slope)]
            lines.append(' & '.join(r'\rev{' + value + '}' for value in values) + r' \\')
    lines.extend((r'\bottomrule', r'\end{tabular}}', r'\end{table}', ''))
    return '\n'.join(lines)


if __name__ == '__main__':
    summary = ROOT / 'results/historical_event_analysis/utility_relationships_by_condition.csv'
    with summary.open(encoding='utf-8-sig', newline='') as stream:
        output = render(list(csv.DictReader(stream)))
    atomic_write(ROOT / 'manuscript/tables/utility_misses_relationships.tex', output.encode('utf-8'))
