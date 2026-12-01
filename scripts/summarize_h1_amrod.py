"""Evaluate accepted AMROD continuation branches on the historical held-out probe."""

import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import math
from pathlib import Path

import numpy as np

from bootstrap_probe import CachedAP, evaluator
from run_h1_amrod import FLOWS, H1, HISTORY, HORIZONS, plan, read
from s1_checkpoint import atomic_write


def measured(path, annotation, ids, categories):
    rows = read(path)
    if not {r['image_id'] for r in rows} <= set(ids):
        raise ValueError(f'Detections outside the held-out probe in {path}')
    predictions = [r for r in rows if r['category_id'] in categories]
    with redirect_stdout(StringIO()):
        cached = CachedAP(evaluator(annotation, predictions, ids, categories), (.5,))
    ap = float(cached.ap(np.ones(len(ids), dtype=int)))
    if not math.isfinite(ap):
        raise ValueError(f'Undefined paired probe in {path}')
    return ap, cached.by_image[.5]


def analyze(folder, anchors, frozen_hash, annotation, categories):
    rows = []
    for anchor in anchors:
        packet = anchor['native_packet']
        ids = anchor['probe_image_ids']
        selected = set(ids)
        reduced = dict(annotation, images=[r for r in annotation['images'] if r['id'] in selected],
                       annotations=[r for r in annotation['annotations'] if r['image_id'] in selected])
        base = folder / f'anchor_{packet:04d}'
        record = read(base / 'PREDICTIONS_SUCCESS.json')
        update, skip = record['update'], record['skip']
        if (record['frozen_manifest_sha256'] != frozen_hash or record['anchor'] != anchor
                or len(reduced['images']) != len(ids)
                or update['next_input_sha256'] != skip['next_input_sha256']
                or len(update['next_input_sha256']) != HORIZONS[-1]
                or any(len(branch['native_monitor_skips']) != HORIZONS[-1]
                       or [item['horizon'] for item in branch['states']] != list(HORIZONS)
                       for branch in (update, skip))):
            raise ValueError(f'Unmatched H1 prediction receipt for packet {packet}')
        historical = anchor['historical_immediate_ap5095_pp']
        archived = anchor['historical_ap5095_pp']
        for position, horizon in enumerate(HORIZONS):
            update_ap, update_fates = measured(base / 'update' / f'probe_h{horizon:02d}.json', reduced, ids, categories)
            skip_ap, skip_fates = measured(base / 'skip' / f'probe_h{horizon:02d}.json', reduced, ids, categories)
            if update_fates.keys() != skip_fates.keys() or not update_fates:
                raise ValueError(f'Invalid object pairing for packet {packet}, horizon {horizon}')
            gained = sum(not skip_fates[k] and update_fates[k] for k in skip_fates)
            missed = sum(skip_fates[k] and not update_fates[k] for k in skip_fates)
            utility = update_ap - skip_ap
            replay_sign = 'beneficial' if utility > 0 else 'harmful' if utility < 0 else 'zero'
            rows.append(dict(
                flow=anchor['flow'], condition=anchor['condition'], seed=anchor['seed'], packet=packet, horizon=horizon,
                original_sign=anchor['historical_robust_sign'], update_ap5095_pp=update_ap, skip_ap5095_pp=skip_ap,
                utility_pp=utility, paired_sign=replay_sign, historical_utility_pp=historical,
                h0_utility_delta_from_archive_pp=utility - historical if horizon == 0 else '',
                h0_update_ap_delta_from_archive_pp=update_ap - archived['update'] if horizon == 0 else '',
                h0_skip_ap_delta_from_archive_pp=skip_ap - archived['skip'] if horizon == 0 else '',
                historical_repeat_gap_pp=anchor['historical_repeat_gap_pp'],
                anchor_monitor_matches_archive=record['replay_native_skip'] == anchor['historical_native_skip'],
                later_native_skips_update=sum(update['native_monitor_skips'][:horizon]),
                later_native_skips_skip=sum(skip['native_monitor_skips'][:horizon]),
                annotated_objects=len(skip_fates), recovered_objects=gained, newly_missed_objects=missed,
                object_flip_fraction=(gained + missed) / len(skip_fates),
                student_states_identical=update['states'][position]['student_sha256'] == skip['states'][position]['student_sha256'],
                ema_states_identical=update['states'][position]['ema_sha256'] == skip['states'][position]['ema_sha256'],
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('flow', choices=FLOWS)
    args = parser.parse_args()
    history, anchors, frozen_hash = plan(args.flow)
    folder = H1 / args.flow
    protocol = read(folder / 'protocol.json')
    receipt = read(folder / 'PREDICTIONS_SUCCESS.json')
    if (receipt['status'] != 'h1_predictions_complete' or receipt['flow'] != args.flow
            or receipt['anchors'] != [row['native_packet'] for row in anchors]
            or {receipt['frozen_manifest_sha256'], protocol['frozen_manifest_sha256']} != {frozen_hash}
            or protocol['historical_manifest'] != history):
        raise ValueError('Missing or unmatched formal GPU evidence for this H1 flow')
    annotation = HISTORY / protocol['probe_annotation']
    if sha256(annotation.read_bytes()).hexdigest() != protocol['probe_annotation_sha256']:
        raise ValueError('Original probe annotation changed after prediction')
    rows = analyze(folder, anchors, frozen_hash, read(annotation), protocol['probe_category_ids'])
    buf = StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    output = folder / 'horizon_summary.csv'
    atomic_write(output, buf.getvalue().encode('utf-8'))
    print(f'Analyzed {len(rows)} paired horizon records: {output}')


if __name__ == '__main__':
    main()
