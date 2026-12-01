"""Summarize the two DAWN sensitivity analyses and threshold-level object fates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_historical_events import count_matrix, metrics


def probe_sizes(pilot):
    manifest = json.loads((pilot / 'manifest.json').read_text())
    receipt = json.loads((pilot / 'SUCCESS.json').read_text())
    assert manifest['candidate_steps'] == receipt['candidate_steps']
    assert not (set(manifest['probe_96_groups']) & set(manifest['endpoint_ids']))
    assert not (set(manifest['probe_96_groups']) & set(manifest['stream_ids']))
    assert not (set(manifest['endpoint_ids']) & set(manifest['stream_ids']))
    rows = []
    for step in manifest['candidate_steps']:
        row = json.loads((pilot / f'event_{step:03d}.json').read_text())
        row_ap = row['ap']
        for label, ids in [('smaller', manifest['probe_64_groups']), ('larger', manifest['probe_96_groups'])]:
            updated, skipped, repeated = [row_ap.get(key, {}).get(label, np.nan) for key in ('update', 'skip', 'repeat_update')]
            utility = updated - skipped
            repeat_gap = abs(updated - repeated)
            resolved = np.isfinite(repeat_gap) and abs(utility) > repeat_gap + 1e-12 and np.sign(utility) == np.sign(repeated - skipped)
            sign = 'beneficial' if utility > 0 else 'harmful'
            rows.append(dict(seed=manifest['seed'], step=step, probe=label, images=len(ids),
                             ap_update_pp=updated, ap_skip_pp=skipped, ap_repeat_pp=repeated,
                             utility_pp=utility, repeat_gap_pp=repeat_gap, label=sign if resolved else 'uncertain'))
    return pd.DataFrame(rows)


def summarize_bootstrap(events, history, output, prefix):
    assert events.draws.eq(1000).all() and not events.duplicated(['flow', 'candidate']).any()
    events.groupby(['method', 'bootstrap_label', 'joint_label']).size().rename('events').to_csv(
        output / f'{prefix}_bootstrap_class_counts.csv')
    fates = []
    for method, grouped in events.groupby('method'):
        for comparison in ('update_vs_skip', 'repeat_vs_update'):
            for cut in (3, 5, 7):
                column = f'{comparison}_{cut}'
                fates.append(dict(method=method, comparison=comparison, confidence_threshold=cut / 10,
                                  events=len(grouped), annotations_across_event_probes=int(grouped[f'{column}_n'].sum()),
                                  newly_missed=int(grouped[f'{column}_newly_missed'].sum()), recovered=int(grouped[f'{column}_recovered'].sum()),
                                  mean_event_flip_fraction=grouped[f'{column}_flip_fraction'].mean()))
    pd.DataFrame(fates).to_csv(output / f'{prefix}_threshold_fates.csv', index=False)
    historic = pd.read_csv(history)[['flow', 'candidate', 'normal_monitor_skip']]
    amrod = events.loc[events.method.eq('amrod')].merge(historic, on=['flow', 'candidate'], validate='one_to_one')
    assert len(amrod) == events.method.eq('amrod').sum() and amrod.normal_monitor_skip.notna().all()
    rows = []
    for label in ('bootstrap_label', 'joint_label'):
        counts = count_matrix(amrod, amrod[label].eq('beneficial'), amrod[label].eq('harmful'))
        rows.append(dict(label=label, tp=counts[0], fp=counts[1], tn=counts[2], fn=counts[3], excluded=len(amrod) - counts.sum(), **metrics(counts)))
    pd.DataFrame(rows).to_csv(output / f'{prefix}_monitor_bootstrap_sensitivity.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bootstrap', type=Path)
    parser.add_argument('pilot', type=Path)
    parser.add_argument('history', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(args.bootstrap)
    assert len(events) == 300 and events.groupby('flow').size().eq(50).all()
    summarize_bootstrap(events, args.history, args.output, 'dawn')
    probe_sizes(args.pilot).to_csv(args.output / 'dawn_probe_size_sensitivity.csv', index=False)


if __name__ == '__main__':
    main()
