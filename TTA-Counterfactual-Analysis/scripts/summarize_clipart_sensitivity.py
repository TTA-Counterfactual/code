"""Validate and summarize a two-method historical bootstrap batch."""

import argparse
from pathlib import Path

import pandas as pd

from historical_prediction_inputs import BATCHES
from summarize_dawn_sensitivity import summarize_bootstrap


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bootstrap', type=Path)
    parser.add_argument('history', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--condition', choices=BATCHES, default='clipart_original')
    args = parser.parse_args()
    batch = BATCHES[args.condition]
    events = pd.read_csv(args.bootstrap)
    history = pd.read_csv(args.history)
    selected = history.loc[history.condition.eq(args.condition) & history.valid]
    keys = ['flow', 'candidate', 'method', 'seed']
    assert len(selected) == batch.events and events.condition.eq(args.condition).all()
    assert len(events.merge(selected[keys], on=keys, validate='one_to_one')) == len(events) == len(selected)
    args.output.mkdir(parents=True, exist_ok=True)
    summarize_bootstrap(events, args.history, args.output, batch.stem)
