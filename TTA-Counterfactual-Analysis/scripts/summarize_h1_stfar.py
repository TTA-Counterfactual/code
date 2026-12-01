"""Score matched STFAR continuation trajectories on the held-out probe."""

import argparse
import csv
from io import StringIO

from historical_prediction_inputs import HISTORY
from preflight_h1_stfar import receipt_directory
from prepare_stfar_s2_pascal import digest
from run_h1_amrod import H1, HORIZONS, plan, read
from run_h1_stfar_dawn import NATIVE
from s1_checkpoint import atomic_write
from summarize_h1_amrod import measured


def branches(base, anchor, reference):
    packet = anchor['native_packet']
    hashes = [reference['packets'][str(packet+i)] for i in range(1, HORIZONS[-1]+1)]
    trials = []
    for role in ('update', 'skip'):
        folder = base / role
        receipt = read(folder / 'PREDICTIONS_SUCCESS.json')
        if (receipt['status'] != 'branch_predictions_complete' or receipt['scope'] != reference['scope']
                or receipt['branch'] != role or receipt['anchor'] != anchor or receipt['next_input_sha256'] != hashes
                or [r['horizon'] for r in receipt['states']] != list(HORIZONS)):
            raise ValueError(f'Unmatched STFAR H1 branch at packet {packet}')
        for state in receipt['states']:
            predictions = folder / f'probe_h{state["horizon"]:02d}.json'
            if digest(predictions) != state['predictions_sha256']:
                raise ValueError(f'Changed STFAR H1 predictions: {predictions}')
        trials.append(receipt['states'])
    return trials


def analyze(folder, anchors, reference, annotation, categories):
    rows = []
    for anchor in anchors:
        packet = anchor['native_packet']
        base = folder / f'anchor_{packet:04d}'
        update, skip = branches(base, anchor, reference)
        ids = anchor['probe_image_ids']
        selected = set(ids)
        reduced = dict(annotation, images=[r for r in annotation['images'] if r['id'] in selected],
                       annotations=[r for r in annotation['annotations'] if r['image_id'] in selected])
        if len(reduced['images']) != len(ids):
            raise ValueError('The historical probe membership changed')
        for offset, horizon in enumerate(HORIZONS):
            saved = f'probe_h{horizon:02d}.json'
            update_ap, update_fates = measured(base / 'update' / saved, reduced, ids, categories)
            skip_ap, skip_fates = measured(base / 'skip' / saved, reduced, ids, categories)
            if not skip_fates or update_fates.keys() != skip_fates.keys():
                raise ValueError('STFAR H1 object pairing changed across branches')
            utility = update_ap - skip_ap
            gained = sum(not skip_fates[k] and update_fates[k] for k in skip_fates)
            missed = sum(skip_fates[k] and not update_fates[k] for k in skip_fates)
            rows.append(dict(flow=anchor['flow'], seed=anchor['seed'], packet=packet, horizon=horizon,
                             historical_sign=anchor['historical_robust_sign'], update_ap5095_pp=update_ap,
                             skip_ap5095_pp=skip_ap, utility_pp=utility,
                             paired_sign='beneficial' if utility > 0 else 'harmful' if utility < 0 else 'zero',
                             historical_utility_pp=anchor['historical_immediate_ap5095_pp'],
                             h0_utility_delta_from_archive_pp=utility-anchor['historical_immediate_ap5095_pp'] if horizon == 0 else '',
                             historical_repeat_gap_pp=anchor['historical_repeat_gap_pp'],
                             annotated_objects=len(skip_fates), recovered_objects=gained, newly_missed_objects=missed,
                             student_states_identical=update[offset]['student_sha256'] == skip[offset]['student_sha256'],
                             ema_states_identical=update[offset]['ema_sha256'] == skip[offset]['ema_sha256']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=NATIVE, default='dawn_sand')
    args = parser.parse_args()
    preflight = read(receipt_directory(args.condition) / 'SUCCESS.json')
    flow = preflight['representative']['flow']
    if not flow.startswith(f'stfar_{args.condition}_seed'):
        raise ValueError('The preflight receipt belongs to a different STFAR condition')
    _, anchors, manifest = plan(flow)
    folder = H1 / flow
    completed = read(folder / 'PREDICTIONS_SUCCESS.json')
    reference = read(folder / 'REFERENCE_SUCCESS.json')
    scope = completed['scope']
    if (completed['status'] != 'h1_predictions_complete' or reference['status'] != 'reference_committed'
            or scope != reference['scope'] or scope['flow'] != flow or scope['frozen_manifest_sha256'] != manifest
            or completed['anchors'] != [x['native_packet'] for x in anchors] or completed['horizons'] != list(HORIZONS)):
        raise ValueError('The final STFAR H1 receipt does not match the frozen plan')
    annotation = HISTORY / scope['probe_annotation']
    if digest(annotation) != scope['probe_annotation_sha256']:
        raise ValueError('Original probe annotations changed after prediction')
    rows = analyze(folder, anchors, reference, read(annotation), scope['probe_category_ids'])
    buffer = StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    output = folder / 'horizon_summary.csv'
    atomic_write(output, buffer.getvalue().encode('utf-8'))
    print(f'Analyzed {len(rows)} paired STFAR horizon records: {output}')


if __name__ == '__main__':
    main()
