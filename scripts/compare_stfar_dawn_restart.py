"""Validate both paths of the prespecified STFAR DAWN GPU restart pilot."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from s1_checkpoint import atomic_write


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
HISTORY = study_root(ROOT)
BRANCHES = ('update', 'skip', 'repeat_update')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_segment(directory, protocol, script_sha256, candidates, resume_from):
    if any((directory / name).exists() for name in ('FAILED.json', 'PREDICTIONS_SUCCESS.json')):
        raise ValueError(f'{directory} contains a failure or a formal receipt')
    receipt = read(directory / 'PILOT_SEGMENT.json')
    events = read(directory / 'events.json')
    provenance = read(directory / 'execution_provenance.json')
    if (receipt['status'] != 'pilot_segment_complete' or receipt['cursor'] != 7
            or receipt['resume_from_packet'] != resume_from
            or receipt['events'] != len(candidates) or read(directory / 'manifest.json') != protocol
            or provenance['script_sha256'] != script_sha256
            or [row['stream_index'] for row in events] != candidates):
        raise ValueError(f'{directory} does not match the planned pilot segment')
    probes = set(protocol['probe_image_ids'])
    predictions = {}
    for event in events:
        index = event['stream_index']
        audit = event['branch_audit']
        if (event['image_ids'] != protocol['stream_image_ids'][2 * (index - 1):2 * index]
                or not event['valid_counterfactual'] or audit['GT_used_in_decision']
                or not all(audit[key] for key in ('restore_components_and_aliases_verified',
                                                  'restore_rng_verified', 'normal_flow_state_verified'))):
            raise ValueError(f'{directory} failed the branch audit at packet {index}')
        for branch in BRANCHES:
            path = directory / f'event_{index}_{branch}.json'
            detections = read(path)
            if not isinstance(detections, list) or any(row['image_id'] not in probes for row in detections):
                raise ValueError(f'Invalid probe detections in {path}')
            predictions[index, branch] = detections
    return receipt, predictions


def compare(uninterrupted, restarted, source_root=HISTORY, runner=None):
    if uninterrupted.resolve() == restarted.resolve():
        raise ValueError('The pilot paths must use independent output directories')
    protocol = read(source_root / 'configs/formal50_dawn_sand_adapter.json')
    protocol['seed'] = 20261012
    candidates = [index for index in protocol['sample_update_indices_one_based'] if index <= 7]
    if runner is None:
        runner = ROOT / 'experiments/S1/runners/formal50_stfar_dawn_sand.py'
    script_hash = sha256(runner.read_bytes()).hexdigest()
    left, uninterrupted_predictions = read_segment(uninterrupted, protocol, script_hash, candidates, 0)
    right, restarted_predictions = read_segment(restarted, protocol, script_hash, candidates, 4)
    changed_components = sorted(key for key in left['components'].keys() | right['components'].keys()
                                if left['components'].get(key) != right['components'].get(key))
    rng_matches = left['rng_sha256'] == right['rng_sha256']
    changes = [(packet, branch) for packet, branch in uninterrupted_predictions
               if uninterrupted_predictions[packet, branch] != restarted_predictions[packet, branch]]
    changed_branches = []
    if changes:
        from bootstrap_probe import reference_ap

        dawn = source_root / 'data/dawn/prepared'
        annotation = read(dawn / 'instances_test.json')
        categories = read(dawn / 'AUDIT.json')['evaluation_category_ids']
        for packet, branch in changes:
            before = uninterrupted_predictions[packet, branch]
            after = restarted_predictions[packet, branch]
            with redirect_stdout(StringIO()):
                ap_uninterrupted = float(reference_ap(annotation, before, protocol['probe_image_ids'], categories))
                ap_restarted = float(reference_ap(annotation, after, protocol['probe_image_ids'], categories))
            changed_branches.append(dict(packet=packet, branch=branch, uninterrupted_count=len(before),
                                         restarted_count=len(after), ap_uninterrupted=ap_uninterrupted,
                                         ap_restarted=ap_restarted, ap_delta_pp=ap_restarted - ap_uninterrupted))
    exact = rng_matches and not changed_components and not changed_branches
    return dict(status='exact_match' if exact else 'divergence', seed=protocol['seed'], cursor=7,
                packets=candidates, script_sha256=script_hash, rng_matches=rng_matches,
                changed_components=changed_components, changed_branches=changed_branches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uninterrupted', type=Path)
    parser.add_argument('restarted', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    result = compare(args.uninterrupted, args.restarted)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.receipt, json.dumps(result, indent=2).encode('utf-8'))
    print(result['status'], args.receipt)
    return 0 if result['status'] == 'exact_match' else 1


if __name__ == '__main__':
    raise SystemExit(main())
