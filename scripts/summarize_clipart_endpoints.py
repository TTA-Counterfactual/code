"""Summarize the three Clipart AMROD runs with the original fixed-student metric."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    inputs = pd.read_csv(args.input)
    original = inputs.loc[inputs.endpoint.isin(['fixed source', 'fixed final student'])]
    assert original.images.eq(500).all()
    assert set(original.seed) == {20261009, 20261010, 20261011}
    table = original.pivot(index='seed', columns='endpoint', values='mAP50_VOC2007') * 100
    table = table.rename(columns={'fixed final student': 'final_ap50', 'fixed source': 'source_ap50'})
    assert len(table) == 3 and table.source_ap50.nunique() == 1
    table['delta_ap50_pp'] = table.final_ap50 - table.source_ap50
    summary = table.agg(['mean', 'std']).T.assign(n=table.shape[0])
    summary.loc['source_ap50', 'std'] = 0.0
    half_width = stats.t.ppf(.975, len(table) - 1) * summary['std'] / np.sqrt(len(table))
    summary = summary.assign(ci95_lo=summary['mean'] - half_width, ci95_hi=summary['mean'] + half_width)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / 'clipart_amrod_endpoints_by_seed.csv')
    summary.to_csv(args.output / 'clipart_amrod_endpoint_summary.csv')
