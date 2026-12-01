"""Summarize anchor fidelity and subsequent H1 utility from accepted trajectory scores."""
import argparse
import csv
from collections import defaultdict
from io import StringIO
import json
import math
from pathlib import Path

from historical_prediction_inputs import EVENTS
from prespecify_h1_continuations import HISTORICAL_RUNS, HORIZONS, OUT, plan
from s1_checkpoint import atomic_write


H1 = OUT.parent


def sign(value):
    return 'beneficial' if value > 0 else 'harmful' if value < 0 else 'zero'


def anchor_summary(flow, scored, anchors):
    groups = defaultdict(dict)
    for row in scored:
        packet, horizon = map(int, (row['packet'], row['horizon']))
        if horizon in groups[packet]:
            raise ValueError(f'Duplicate score for {flow}, packet {packet}, horizon {horizon}')
        groups[packet][horizon] = row
    if set(groups) != {r['native_packet'] for r in anchors}:
        raise ValueError(f'Unmatched anchor coverage for {flow}')
    summaries = []
    for anchor in anchors:
        packet = anchor['native_packet']
        states = groups[packet]
        if set(states) != set(HORIZONS):
            raise ValueError(f'Unmatched horizon coverage for {flow}, packet {packet}')
        archive = anchor['historical_immediate_ap5095_pp']
        repeat = anchor['historical_repeat_gap_pp']
        utilities = {}
        for horizon in HORIZONS:
            record = states[horizon]
            utility = float(record['utility_pp'])
            before, after = (float(record[k]) for k in ('skip_ap5095_pp','update_ap5095_pp'))
            if (record['flow'] != flow or int(record['seed']) != anchor['seed']
                    or not math.isfinite(utility)
                    or not math.isclose(utility, after-before, abs_tol=1e-12, rel_tol=0)
                    or record['paired_sign'] != sign(utility)):
                raise ValueError(f'Inconsistent AP pair at {flow}, packet {packet}, horizon {horizon}')
            utilities[horizon] = utility
        baseline = utilities[0]
        delta = baseline-archive
        reversal = next((h for h in HORIZONS[1:] if baseline*utilities[h] < 0), '')
        summaries.append(dict(flow=flow, method=anchor['method'], condition=anchor['condition'],
                              seed=anchor['seed'], packet=packet, archived_utility_pp=archive,
                              archived_repeat_gap_pp=repeat, archived_sign=anchor['historical_robust_sign'],
                              h0_minus_archive_pp=delta,
                              h0_sign_agrees=sign(baseline)==anchor['historical_robust_sign'],
                              h0_difference_within_archived_repeat_gap=abs(delta)<=repeat,
                              h0_native_monitor_agrees=states[0].get('anchor_monitor_matches_archive',''),
                              first_strict_sign_reversal_horizon=reversal,
                              **{f'h{h}_utility_pp':u for h,u in utilities.items()}))
    return summaries


def collect(work, manifest=OUT, historical_runs=HISTORICAL_RUNS, historical_events=EVENTS):
    all_rows = []
    for scores in sorted(work.glob('*/horizon_summary.csv')):
        flow = scores.parent.name
        completed = json.loads((scores.parent/'PREDICTIONS_SUCCESS.json').read_bytes())
        _, anchors, fingerprint = plan(flow, manifest, historical_runs, historical_events)
        expected = sorted(anchor['native_packet'] for anchor in anchors)
        marker = (completed.get('scope') or completed).get('frozen_manifest_sha256')
        if (completed.get('status') != 'h1_predictions_complete'
                or sorted(completed.get('anchors',[])) != expected or marker != fingerprint):
            raise ValueError(f'Score output has no matching native prediction receipt: {scores}')
        with scores.open(newline='',encoding='utf-8-sig') as stream:
            all_rows.extend(anchor_summary(flow,list(csv.DictReader(stream)),anchors))
    return all_rows


def latex_rows(anchors):
    names = {'dawn_sand': 'DAWN Sand', 'coco_fog_s5': 'COCO-C Fog S5'}
    fields = ('archived_utility_pp', *(f'h{h}_utility_pp' for h in HORIZONS))
    rows = []
    for anchor in sorted(anchors, key=lambda r: (r['condition'] != 'dawn_sand', r['method'], r['packet'])):
        values = [rf"\({anchor[field]:+.3f}\)" for field in fields]
        cells = [names[anchor['condition']], anchor['method'].upper(), str(anchor['packet']), *values]
        rows.append(' & '.join(r'\rev{' + cell + '}' for cell in cells) + r' \\')
    return '\n'.join([*rows, r'\bottomrule']) + '\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=H1)
    p.add_argument('--manifest', type=Path, default=OUT)
    p.add_argument('--historical-runs', type=Path, default=HISTORICAL_RUNS)
    p.add_argument('--historical-events', type=Path, default=EVENTS)
    p.add_argument('--output',type=Path,default=H1/'anchor_comparison.csv')
    p.add_argument('--latex-rows', type=Path, help='Write the manuscript table rows for accepted anchors')
    args=p.parse_args()
    output = collect(args.work, args.manifest, args.historical_runs, args.historical_events)
    if not output:
        print('Awaiting the native H1 trajectory score receipts.')
        raise SystemExit(0)
    content=StringIO(newline='')
    writer=csv.DictWriter(content,fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_write(args.output,content.getvalue().encode('utf-8'))
    if args.latex_rows:
        atomic_write(args.latex_rows, latex_rows(output).encode('utf-8'))
    print(f'Verified {len(output)} H1 anchors across {len({r["flow"] for r in output})} scored flows.')
