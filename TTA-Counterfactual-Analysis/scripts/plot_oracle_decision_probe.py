"""Plot the measured decision-probe trajectory from a frozen Oracle receipt."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def trajectory(protocol, receipt):
    frozen = protocol.read_bytes()
    plan = json.loads(frozen)
    completed = json.loads(receipt.read_bytes())
    decisions = completed['decisions']
    positions = [row['cursor'] for row in decisions]
    if (completed['status'] != 'oracle_predictions_complete'
            or completed['protocol_sha256'] != sha256(frozen).hexdigest()
            or positions != plan['candidate_steps'] or completed['completed_steps'] != plan['adaptation_images']):
        raise ValueError('Oracle decisions do not match the frozen protocol')

    committed, alternate = [], []
    for row in decisions:
        branches = {key: row[f'{key}_ap5095_pp'] for key in ('update', 'skip')}
        action = row['action']
        if action not in branches or not math.isfinite(branches[action]):
            raise ValueError(f"Invalid committed probe score at position {row['cursor']}")
        committed.append(branches[action])
        alternate.append(branches['skip' if action == 'update' else 'update'])

    return plan, positions, committed, alternate


def draw(ax, positions, committed, alternate):
    ax.plot(positions, alternate, linestyle='none', marker='s', color='#A34200',
            markerfacecolor='none', label='Other branch', markersize=5)
    ax.plot(positions, committed, linestyle='--', marker='o', color='#005078',
            label='Committed branch', linewidth=1.2, markersize=5)
    ax.set(xticks=positions, xlabel='Adaptation position')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)


def plot(protocol, receipt, output, second=None):
    first = trajectory(protocol, receipt)
    if second is None:
        fig, ax = plt.subplots(figsize=(6.1, 2.8), layout='constrained')
        draw(ax, *first[1:])
        ax.set(ylabel='Decision-probe AP50:95 (%)')
        ax.legend(frameon=False, fontsize=9)
    else:
        other = trajectory(*second)
        expected = sha256(protocol.read_bytes()).hexdigest()
        if (other[0].get('primary_protocol_sha256') != expected or first[1] != other[1]
                or first[0]['seed'] == other[0]['seed']):
            raise ValueError('The two trajectories do not match the shared Oracle protocol')
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.0, 2.85), layout='constrained')
        for ax, series in zip(axes, (first, other)):
            draw(ax, *series[1:])
            ax.set_title(f"Seed {series[0]['seed']}", fontsize=10)
        axes[0].set(ylabel='Decision-probe AP50:95 (%)')
        axes[0].legend(frameon=False, fontsize=8, loc='best')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--second', type=Path, nargs=2, metavar=('PROTOCOL', 'RECEIPT'))
    args = parser.parse_args()
    plot(args.protocol, args.receipt, args.output, args.second)
