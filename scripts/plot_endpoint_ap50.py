"""Plot single-seed AP50 differences from the archived Table 2 endpoints."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'data/reference/endpoints'
DATASETS = ('COCO-C', 'PASCAL-C', 'Clipart', 'ExDark', 'DAWN')
METHODS = {'stfar': ('STFAR', '#22668B'), 'amrod': ('AMROD', '#A94725')}


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def endpoints():
    archived = [r for r in rows(NATIVE / 'native_performance_full_precision.csv') if r['metric'] == 'AP50']
    pairs = {(r['dataset'], r['method']): float(r['gain_pp']) for r in archived}
    if len(archived) != len(pairs) or pairs.keys() != {(d, m) for d in DATASETS for m in METHODS}:
        raise ValueError('Expected one archived AP50 estimate for each Table 2 dataset and method')
    return pairs


def plot(estimates, destination):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(7.1, 3.7), layout='constrained')
    positions = list(range(len(DATASETS)))
    for offset, (key, (method, color)) in zip((-.17, .17), METHODS.items()):
        for index, dataset in enumerate(DATASETS):
            value = estimates[dataset, key]
            ax.barh(index + offset, value, height=.26, color=color, label=method if index == 0 else None, zorder=2)
    ax.axvline(0, linewidth=.8, color='#606060', zorder=1)
    ax.set_yticks(positions, DATASETS)
    ax.invert_yaxis()
    ax.set_xlim(-8, 17.5)
    ax.set_xlabel('Final student − source AP50 (percentage points)')
    ax.grid(axis='x', color='#e3e3e3', linewidth=.7, zorder=0)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(loc='lower right', frameon=False, ncol=2)
    fig.savefig(destination)
    plt.close(fig)


if __name__ == '__main__':
    plot(endpoints(), ROOT / 'manuscript/figures/final_ap50_paired.pdf')
