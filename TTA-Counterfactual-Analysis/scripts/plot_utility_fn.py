"""Draw the AP–misses relationship for all events in the seven formal conditions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITIONS = {
    'coco_gaussian_noise_s5': 'COCO-C Gaussian S5',
    'coco_fog_s5': 'COCO-C Fog S5',
    'pascal_c_gaussian_noise': 'PASCAL-C Gaussian S5',
    'pascal_c_fog': 'PASCAL-C Fog S5',
    'clipart_original': 'Clipart',
    'exdark_low_light': 'ExDark',
    'dawn_sand': 'DAWN Sand',
}


def plot(events, summaries, destination):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
    figure, axes = plt.subplots(4, 4, figsize=(8.9, 7.2), layout='constrained')
    for i, (condition, label) in enumerate(CONDITIONS.items()):
        for j, (method, color) in enumerate([('stfar', '#22668B'), ('amrod', '#A94725')]):
            axis = axes.flat[i * 2 + j]
            group = events.loc[events.condition.eq(condition) & events.method.eq(method) & events.valid]
            summary = summaries.loc[summaries.condition.eq(condition) & summaries.method.eq(method)].iloc[0]
            x, y = group.U_AP95_pp, group.delta_FN
            axis.scatter(x, y, c=color, alpha=.36, s=11, linewidths=0)
            axis.axhline(0, linewidth=.5, color='#666666', zorder=0)
            axis.axvline(0, linewidth=.5, color='#666666', zorder=0)
            grid = np.array([x.min(), x.max()])
            intercept = y.mean() - summary.flow_mean_slope_fn_per_pp * x.mean()
            axis.plot(grid, intercept + summary.flow_mean_slope_fn_per_pp * grid, color=color, linewidth=1.25)
            axis.set_title(f'{label}\n{method.upper()} · mean ρ {summary.flow_mean_spearman:+.2f} · n={len(x)}', loc='left', fontsize=7.5)
            axis.spines[['top', 'right']].set_visible(False)
            axis.locator_params(nbins=4)
    for axis in axes.flat[14:]:
        axis.set_visible(False)
    figure.supxlabel('Update − Skip AP50:95 (percentage points)', fontsize=9)
    figure.supylabel('Change in missed annotated objects', fontsize=9)
    figure.savefig(destination, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(pd.read_csv(args.events, float_precision='round_trip'), pd.read_csv(args.summary), args.output)
