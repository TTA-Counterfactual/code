"""Freeze a stratified continuation sample using only historical immediate effects."""

from collections import defaultdict
import csv
import hashlib
import json

from historical_prediction_inputs import EVENTS, HISTORY, ROOT
from s1_checkpoint import atomic_write


CONDITIONS = ('dawn_sand', 'coco_fog_s5')
METHODS = {'amrod': 1, 'stfar': 2}
SEEDS = (20261009, 20261010, 20261011)
SIGNS = ('beneficial', 'harmful')
HORIZONS = (0, 1, 5, 10, 20)
RULE = 'kci-h1-v1: minimum SHA-256 over eligible flow, historical robust sign and native packet'
OUT = ROOT / 'experiments/H1/candidate_manifest.json'
HISTORICAL_RUNS = HISTORY / 'results/update_utility_formal50'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_candidates():
    by_flow = defaultdict(list)
    with EVENTS.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['condition'] in CONDITIONS and int(row['seed']) in SEEDS:
                by_flow[row['flow']].append(row)
    return by_flow


def select_flow(flow, method, condition, seed, rows):
    manifest_path = HISTORICAL_RUNS / flow / 'manifest.json'
    source = manifest_path.read_bytes()
    manifest = json.loads(source)
    stream = manifest['stream_image_ids']
    probe = manifest['probe_image_ids']
    if len(set(stream)) != len(stream) or len(set(probe)) != len(probe) or set(probe) & set(stream):
        raise ValueError(f'Overlapping or repeated image identities in {flow}')
    width = METHODS[method]
    packets = [stream[first:first + width] for first in range(0, len(stream), width)]
    ordered_rows = sorted(rows, key=lambda row: int(row['candidate']))
    if ([int(row['candidate']) for row in ordered_rows] != manifest['sample_update_indices_one_based']
            or len(ordered_rows) != 50 or any(row['method'] != method or row['condition'] != condition
                                                or int(row['seed']) != seed or int(row['probe_images']) != len(probe)
                                                for row in ordered_rows)):
        raise ValueError(f'Historical events and protocol disagree for {flow}')
    selected = []
    for sign in SIGNS:
        eligible = [row for row in ordered_rows if row['valid'].lower() == 'true' and row['robust_sign'] == sign
                    and int(row['candidate']) + HORIZONS[-1] <= len(packets)]
        if not eligible:
            raise ValueError(f'Empty H1 stratum: {flow} / {sign}')

        def rank(row):
            return digest(f'{RULE}|{flow}|{sign}|{row["candidate"]}'.encode())

        anchor = min(eligible, key=rank)
        position = int(anchor['candidate'])
        selected.append(dict(flow=flow, method=method, condition=condition, seed=seed, native_packet=position,
                             historical_robust_sign=sign, historical_immediate_ap5095_pp=float(anchor['U_AP95_pp']),
                             eligible_stratum_size=len(eligible), selection_sha256=rank(anchor),
                             anchor_image_ids=packets[position - 1], next_packets=packets[position:position + HORIZONS[-1]],
                             historical_manifest=manifest_path.relative_to(HISTORICAL_RUNS).as_posix(),
                             historical_manifest_sha256=digest(source), probe_image_ids=probe))
    return selected


def plan(flow, frozen_path=OUT, historical_runs=HISTORICAL_RUNS, historical_events_path=EVENTS):
    method = flow.split('_', 1)[0]
    width = METHODS[method]
    frozen_bytes = frozen_path.read_bytes()
    frozen = json.loads(frozen_bytes)
    if (frozen['status'] != 'historical_sample_frozen' or frozen['horizons_native_packets'] != list(HORIZONS)
            or digest(historical_events_path.read_bytes()) != frozen['historical_candidate_sha256']):
        raise ValueError('Frozen H1 input manifest or event table changed')
    anchors = sorted((row for row in frozen['candidates'] if row['flow'] == flow),
                     key=lambda row: row['native_packet'])
    if (len(anchors) != 2 or {row['historical_robust_sign'] for row in anchors} != {'beneficial', 'harmful'}):
        raise ValueError(f'Expected one anchor of each frozen sign for {flow}')
    reference_path = historical_runs / flow / 'manifest.json'
    history_bytes = reference_path.read_bytes()
    history = json.loads(history_bytes)
    source_ids, probe_ids = history['stream_image_ids'], history['probe_image_ids']
    packets = [source_ids[first:first + width] for first in range(0, len(source_ids), width)]
    if (len(set(source_ids)) != len(source_ids) or len(set(probe_ids)) != len(probe_ids)
            or set(source_ids) & set(probe_ids)):
        raise ValueError('Historical stream and probe contain duplicate or overlapping IDs')
    with historical_events_path.open(encoding='utf-8-sig', newline='') as source:
        historical_events = {int(row['candidate']): row for row in csv.DictReader(source) if row['flow'] == flow}
    for row in anchors:
        packet = row['native_packet']
        prior = historical_events[packet]
        expected = packets[packet:packet + HORIZONS[-1]]
        if (row['historical_manifest_sha256'] != digest(history_bytes)
                or row['method'] != method or row['seed'] != history['seed']
                or packet not in history['sample_update_indices_one_based']
                or row['anchor_image_ids'] != packets[packet - 1]
                or len(expected) != HORIZONS[-1] or row['next_packets'] != expected
                or row['probe_image_ids'] != probe_ids or prior['valid'] != 'True'
                or prior['robust_sign'] != row['historical_robust_sign']
                or float(prior['U_AP95_pp']) != row['historical_immediate_ap5095_pp']):
            raise ValueError(f'Frozen H1 anchor differs from historical input: {flow} packet {packet}')
        prior_metrics = json.loads(prior['branch_metrics'])
        row['historical_native_skip'] = prior['normal_monitor_skip'] == 'True'
        row['historical_ap5095_pp'] = {branch: prior_metrics[branch]['AP95_pp'] for branch in ('update', 'skip')}
        row['historical_repeat_gap_pp'] = float(prior['repeat_discrepancy_AP95_pp'])
    return history, anchors, digest(frozen_bytes)


def main():
    sources = load_candidates()
    targets = []
    for condition in CONDITIONS:
        for method in METHODS:
            for seed in SEEDS:
                flow = f'{method}_{condition}_seed{seed}'
                targets.extend(select_flow(flow, method, condition, seed, sources[flow]))
    manifest = dict(
        version=1, status='historical_sample_frozen', selection_rule=RULE,
        historical_candidate_table=str(EVENTS.relative_to(ROOT)), historical_candidate_sha256=digest(EVENTS.read_bytes()),
        horizons_native_packets=list(HORIZONS), candidates=targets,
        execution_scope='Paired native continuation for each anchor. Reconstruct the prestate only from the named '
                        'historical flow and use the exact subsequent packets with both branches. Label grouping is '
                        'fixed by the archived immediate sign. Record any difference in replayed horizon-zero utility.',
    )
    content = (json.dumps(manifest, indent=2) + '\n').encode()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.read_bytes() != content:
        raise ValueError(f'Different H1 selection is already frozen at {OUT}')
    if not OUT.exists():
        atomic_write(OUT, content)
    print(f'{len(targets)} candidates in {len(sources)} historical flows; saved {OUT}')


if __name__ == '__main__':
    main()
