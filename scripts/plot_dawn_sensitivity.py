"""Plot DAWN paired-bootstrap limits and the separate larger-probe check."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bootstrap', type=Path)
    parser.add_argument('larger_probe', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    historic = pd.read_csv(args.bootstrap)
    larger = pd.read_csv(args.larger_probe)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.35), layout='constrained')
    for axis, method, tint in zip(axes, ('stfar', 'amrod'), ('#22668B', '#A94725')):
        events = historic.loc[historic.method.eq(method)].sort_values('original_utility_pp')
        supported = events.bootstrap_label.ne('inconclusive').to_numpy()
        rank = np.arange(1, len(events) + 1)
        colors = np.where(supported, tint, '#A8ACB0')
        axis.vlines(rank, events.lower_pp, events.upper_pp, color=colors, linewidth=.55, alpha=.85)
        axis.scatter(rank, events.original_utility_pp, color=colors, s=5, linewidths=0)
        axis.set_title(f'{method.upper()} image bootstrap', loc='left')
        axis.set_xlabel('Events ranked by observed utility')
    axis = axes[-1]
    for _, comparison in larger.groupby('step', sort=True):
        values = comparison.sort_values('images')
        switched = values.label.nunique() > 1
        axis.plot(values.images, values.utility_pp, color='#A94725' if switched else '#646A70',
                  marker='o', markersize=4, linewidth=1.8 if switched else 1.0)
    axis.set_title('AMROD larger-probe check', loc='left')
    axis.set_xlabel('Probe image records')
    axis.set_xticks(sorted(larger.images.unique()))
    for axis in axes:
        axis.axhline(0, color='#474747', linewidth=.65, zorder=0)
        axis.spines[['top', 'right']].set_visible(False)
    figure.supylabel('Update − Skip AP50:95 (pp)')
    figure.savefig(args.output, bbox_inches='tight')


if __name__ == '__main__':
    main()
