"""Incremental descriptive integration of completed saved-prediction analyses only.

No model execution, event-IID tests, release decisions, or interim data selection.
Incomplete paired conditions remain explicitly pending.
"""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

R = Path(__file__).resolve().parents[1]
OUT = R / 'results/formal50_integration'
CONDITIONS = ['coco_gaussian_noise_s5', 'coco_fog_s5',
              'pascal_c_gaussian_noise', 'pascal_c_fog', 'clipart_original',
              'exdark_low_light', 'dawn_sand']
SEEDS = [20261009, 20261010, 20261011]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    keys = sorted(set().union(*(r.keys() for r in rows))) if rows else ['status']
    temp = OUT / (name + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    temp.replace(OUT / name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events, flows, sources, manifests = [], [], [], {}
    for marker in sorted((R / 'results/formal50_event_analysis').glob('*/SUCCESS.json')):
        flow = marker.parent.name
        method, rest = flow.split('_', 1)
        condition, seed = rest.rsplit('_seed', 1)
        seed = int(seed)
        assert method in ['stfar', 'amrod'] and condition in CONDITIONS and seed in SEEDS
        proof = json.loads(marker.read_text())
        native = R / 'results/update_utility_formal50' / flow
        assert proof['status'] == 'offline_event_errors_complete'
        assert (native / 'PREDICTIONS_SUCCESS.json').exists()
        for key, filename in [('manifest_sha256', 'manifest.json'), ('events_sha256', 'events.json')]:
            assert sha(native / filename) == proof[key], (flow, filename)
        manifest = json.loads((native / 'manifest.json').read_text())
        assert not set(manifest['probe_image_ids']) & set(manifest['stream_image_ids'])
        manifests[flow] = manifest
        rows = sorted((json.loads(p.read_text()) for p in marker.parent.glob('candidate_*.json')),
                      key=lambda x: x['candidate'])
        native_events = json.loads((native / 'events.json').read_text())
        assert len(rows) == len(native_events) == 50
        assert [r['candidate'] for r in rows] == [r['stream_index'] for r in native_events]
        assert len({r['candidate'] for r in rows}) == 50
        assert all(sum(r['stratum'] == s for r in rows) == 10 for s in range(1, 6))
        valid = [r for r in rows if r['valid']]
        assert len(valid) == proof['valid']
        for row, event in zip(rows, native_events):
            assert row['flow'] == flow and row['seed'] == seed
            audit = event['branch_audit']
            assert audit['common_prestate_sha256'] and audit['normal_flow_state_verified']
            assert audit['GT_used_in_decision'] is False
            if method == 'stfar':
                assert audit['restore_components_and_aliases_verified'] and audit['restore_rng_verified']
                assert audit['update_native_packets'] == 1 and audit['skip_native_packets'] == 0
            else:
                assert audit['restore_complete_graph_and_optimizer_verified']
                assert audit['update_candidate_calls'] == 1 and audit['skip_candidate_calls'] == 1
            measured = {f'native_{key}': event[key] for key in [
                'student_parameter_update_L2', 'student_relative_parameter_update_L2',
                'score_em_before', 'score_em_after', 'mean_output_confidence',
                'native_loss', 'native_log_vars'] if key in event}
            events.append(dict(row, method=method, condition=condition,
                               **measured,
                               source_analysis_marker_sha256=sha(marker)))
        means = [r['U_AP95_pp'] for r in valid]
        summary = dict(flow=flow, method=method, condition=condition, seed=seed,
                       candidates=50, valid=len(valid), undefined=50-len(valid),
                       mean_U_AP95_pp=statistics.mean(means) if means else None,
                       probe_images=len(manifest['probe_image_ids']))
        for sign in ['beneficial', 'harmful', 'uncertain']:
            summary[sign] = sum(r['robust_sign'] == sign for r in valid)
        flows.append(summary)
        sources.append(dict(flow=flow, marker_sha256=sha(marker),
                            candidate_csv_sha256=sha(marker.parent / 'candidate_events.csv')))
    pairs = []
    for condition in CONDITIONS:
        expected = [f'{method}_{condition}_seed{seed}' for method in ['stfar', 'amrod'] for seed in SEEDS]
        available = [f for f in expected if f in manifests]
        complete = len(available) == 6
        row = dict(condition=condition, completed_flows=len(available), expected_flows=6,
                   status='paired_three_seed_descriptive_complete' if complete else 'pending_no_formal_paired_conclusion')
        if complete:
            reference = manifests[available[0]]
            assert all(manifests[f]['probe_image_ids'] == reference['probe_image_ids'] and
                       manifests[f]['stream_image_ids'] == reference['stream_image_ids'] for f in available)
            for method in ['stfar', 'amrod']:
                group = [f for f in flows if f['condition'] == condition and f['method'] == method]
                means = [f['mean_U_AP95_pp'] for f in group if f['mean_U_AP95_pp'] is not None]
                row[method + '_seed_means_pp'] = means
                row[method + '_mean_of_seed_means_pp'] = statistics.mean(means) if means else None
        pairs.append(row)
    write_csv('candidate_events.csv', events)
    write_csv('stream_descriptions.csv', flows)
    write_csv('paired_condition_status.csv', pairs)
    status = dict(updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  status='incremental_descriptive_integration', completed_flows=len(flows),
                  candidate_events=len(events), valid_events=sum(r['valid'] for r in events),
                  paired_complete_conditions=sum(p['completed_flows'] == 6 for p in pairs),
                  target_flows=42, target_candidates=2100, sources=sources,
                  measured_signal_qualification='Native fields joined by exact event cursor. AMROD score_em_before is pre-event; score_em_after and mean_output_confidence follow native processing. Parameter changes and losses are event diagnostics, not prospective harm predictors. STFAR empty-GT unsup_precision/recall log values are not measured pseudo-label quality. Missing method-specific fields remain missing. No thresholds are selected with Probe labels.',
                  scope='Saved complete flows only; no full-study completion or new scientific release. '
                        'Raw event signs use observed repeat discrepancy, not a calibrated error bound. '
                        'Events within a stream and streams sharing Probe are dependent. '
                        'Three seed means are descriptive, not significant method rankings. '
                        'Undefined candidates retained. Historical9/84 remain exploratory elsewhere.')
    destination = OUT / 'INTEGRATION_STATUS.json'
    previous = json.loads(destination.read_text()) if destination.exists() else {}
    # Keep a completed source receipt stable when no real source data changed.
    if {k:v for k,v in previous.items() if k!='updated'} != {k:v for k,v in status.items() if k!='updated'}:
        temp = OUT / 'INTEGRATION_STATUS.json.tmp'
        temp.write_text(json.dumps(status, indent=2))
        temp.replace(destination)
    print(json.dumps({k: status[k] for k in ['completed_flows', 'candidate_events', 'valid_events', 'paired_complete_conditions']}))


if __name__ == '__main__':
    main()
