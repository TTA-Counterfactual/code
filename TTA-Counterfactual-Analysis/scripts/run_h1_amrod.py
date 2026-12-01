"""Replay frozen AMROD anchors and continue both branches on the same native packets."""

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

from historical_prediction_inputs import HISTORY, ROOT
from prespecify_h1_continuations import CONDITIONS, HORIZONS, SEEDS, plan
from s1_checkpoint import atomic_write, remap_dawn


H1 = ROOT / 'experiments/H1'
STATE_VALIDATION = Path(os.environ.get('TTA_H1_STATE_RECEIPT', HISTORY / 'reports/h1/historical_state_validation.json'))
STATE_VALIDATION_SHA256 = '4fd5f868db02874ef356303cda87643b05210e5f9f6a02679ce2bd89505c1ee1'
FLOWS = tuple(f'amrod_{condition}_seed{seed}' for condition in CONDITIONS for seed in SEEDS)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def inputs(condition, history, last_candidate, packet_width=1):
    if condition == 'dawn_sand':
        native_ann = HISTORY / 'data/dawn/prepared/instances_test.json'
        paths = remap_dawn(read(native_ann)['images'], HISTORY)
        probe_ann = native_ann
        category_ids = read(native_ann.with_name('AUDIT.json'))['evaluation_category_ids']
    else:
        native_ann = HISTORY / 'data/coco_c/severity_5/instances_val2017.json'
        directory = native_ann.parent / 'fog'
        paths = [dict(row, file_name=str(directory / row['file_name'])) for row in read(native_ann)['images']]
        probe_ann = HISTORY / 'data/coco/annotations/instances_val2017.json'
        category_ids = [row['id'] for row in read(probe_ann)['categories']]
    lookup = {row['id']: row for row in paths}
    needed = history['stream_image_ids'][:packet_width * (last_candidate + HORIZONS[-1])] + history['probe_image_ids']
    if any(i not in lookup or not Path(lookup[i]['file_name']).is_file() for i in needed):
        raise FileNotFoundError(f'Missing a prespecified native or probe image for {condition}')
    return lookup, read(native_ann)['categories'], probe_ann, category_ids


def native_paths():
    sys.path[:0] = [str(HISTORY / 'AMROD/detectron2'), str(HISTORY / 'scripts')]
    os.environ['DETECTRON2_DATASETS'] = str(HISTORY / 'data')


def native_configuration(output):
    from detectron2.config import get_cfg
    from detectron2.data import DatasetMapper

    cfg = get_cfg()
    cfg.merge_from_file(str(HISTORY / 'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 80
    cfg.MODEL.WEIGHTS = str(HISTORY / 'checkpoints/amrod_coco_r50_fpn_1x.pkl')
    cfg.INPUT.MIN_SIZE_TEST = 800
    cfg.INPUT.MAX_SIZE_TEST = 1333
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = .001
    cfg.DATASETS.TEST = ('fog',)
    cfg.OUTPUT_DIR = str(output / 'unused_checkpoint_lookup')
    cfg.freeze()
    return cfg, DatasetMapper(cfg, is_train=False)


def mapped_input(mapper, lookup, image_id):
    source = lookup[image_id]
    result = mapper(dict(file_name=source['file_name'], height=source['height'],
                         width=source['width'], image_id=image_id))
    if 'annotations' in result or 'instances' in result:
        raise ValueError('Labels reached the native adaptation input')
    return result


def input_fingerprint(row):
    image = row['image'].detach().cpu().contiguous()
    digest = sha256(repr((row['image_id'], tuple(image.shape), str(image.dtype))).encode())
    digest.update(image.numpy().tobytes())
    return digest.hexdigest()


def native_preflight(flow, history, anchors, frozen_hash, data):
    native_paths()
    import torch

    output = ROOT / 'audit/h1_amrod_preflight' / flow
    cfg, mapper = native_configuration(output)
    if not Path(cfg.MODEL.WEIGHTS).is_file():
        raise FileNotFoundError('Original AMROD source weight is missing')
    lookup, _, annotation, category_ids = data
    records = []
    for anchor in anchors:
        anchor_id, = anchor['anchor_image_ids']
        ordered = [anchor_id, *(image_id for image_id, in anchor['next_packets'])]
        fingerprints = []
        for image_id in ordered:
            update = mapped_input(mapper, lookup, image_id)
            skip = mapped_input(mapper, lookup, image_id)
            fingerprints.append(input_fingerprint(update))
            if (update['image'].device.type != 'cpu' or skip['image'].device.type != 'cpu'
                    or update['image'].data_ptr() == skip['image'].data_ptr()
                    or fingerprints[-1] != input_fingerprint(skip)):
                raise ValueError(f'CPU inputs differ or alias at image {image_id}')
        records.append(dict(native_packet=anchor['native_packet'],
                            historical_robust_sign=anchor['historical_robust_sign'],
                            ordered_image_ids=ordered, mapped_sha256=fingerprints))
    if torch.cuda.is_initialized():
        raise ValueError('AMROD H1 CPU preflight created a CUDA context')
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'SUCCESS.json', dict(
        status='amrod_h1_cpu_mapper_verified', flow=flow, seed=history['seed'],
        horizons=list(HORIZONS), frozen_manifest_sha256=frozen_hash,
        mapped_anchors=records, probe_images=len(history['probe_image_ids']),
        probe_annotation_sha256=sha256(annotation.read_bytes()).hexdigest(),
        probe_category_count=len(category_ids), cuda_context_created=False))
    print(f'{flow}: matched CPU tensors for two anchors and their 20 following packets per branch', flush=True)


def run(flow, history, anchors, frozen_hash, data):
    native_paths()
    import numpy as np
    import torch
    from amrod_full_state import _hash, capture, restore
    from detectron2.modeling import build_model
    from detectron2.utils.events import EventStorage
    from formal50_amrod_dawn_sand import intervene, probe

    from s1_checkpoint import validate_local_runtime

    output = H1 / flow
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'PREDICTIONS_SUCCESS.json').exists():
        receipt = read(output / 'PREDICTIONS_SUCCESS.json')
        if receipt['frozen_manifest_sha256'] != frozen_hash:
            raise ValueError('Existing H1 output belongs to a different plan')
        print(f'Already completed: {flow}', flush=True)
        return
    if sha256(STATE_VALIDATION.read_bytes()).hexdigest() != STATE_VALIDATION_SHA256:
        raise ValueError('Native AMROD full-state validation receipt does not match the archive')
    validate_local_runtime(output)
    lookup, categories, annotation, category_ids = data
    source_ids = history['stream_image_ids']
    probe_rows = [lookup[i] for i in history['probe_image_ids']]

    def mapped(image_id):
        return mapped_input(mapper, lookup, image_id)

    def rng_snapshot():
        return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()

    def restore_rng(state):
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        torch.cuda.set_rng_state_all(state[3])

    def module_hash(module):
        digest = sha256()
        _hash(module.state_dict(), digest)
        return digest.hexdigest()

    def observe(model, folder, horizon):
        saved_rng = rng_snapshot()
        try:
            predictions = probe(model, mapper, probe_rows, categories, HISTORY)
            write(folder / f'probe_h{horizon:02d}.json', predictions)
        finally:
            restore_rng(saved_rng)
        return dict(horizon=horizon, student_sha256=module_hash(model.model),
                    ema_sha256=module_hash(model.model_teacher))

    def replay_branch(tag, blob, action, anchor_input, ordered, folder):
        model, payload = restore(blob)
        expected_cursor = ordered['native_packet'] if action is None else ordered['native_packet'] - 1
        if payload['cursor'] != expected_cursor or payload['manifest'] != history:
            raise ValueError('Wrong branch source or cursor')
        del payload
        folder.mkdir(parents=True, exist_ok=True)
        next_input_hashes = []
        native_skips = []
        with EventStorage():
            if action is not None:
                updated = intervene(model, dict(anchor_input, image=anchor_input['image'].clone()), action)
                if updated != (action == 'force'):
                    raise RuntimeError(f'Native {action} intervention did not construct the {tag} branch')
            states = [observe(model, folder, 0)]
            for horizon, (image_id,) in enumerate(ordered['next_packets'], 1):
                row = mapped(image_id)
                next_input_hashes.append(input_fingerprint(row))
                previous_stops = model.stop_count
                model([row])
                native_skips.append(model.stop_count > previous_stops)
                if horizon in HORIZONS:
                    states.append(observe(model, folder, horizon))
        return dict(states=states, next_input_sha256=next_input_hashes, native_monitor_skips=native_skips)

    seed = history['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg, mapper = native_configuration(output)
    config = cfg.dump()
    atomic_write(output / 'config.yaml', config.encode('utf-8'))
    write(output / 'protocol.json', dict(flow=flow, frozen_manifest_sha256=frozen_hash,
                                       historical_manifest=history, probe_annotation=annotation.relative_to(HISTORY).as_posix(),
                                       probe_annotation_sha256=sha256(annotation.read_bytes()).hexdigest(),
                                       probe_category_ids=category_ids, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                                       config_sha256=sha256(config.encode()).hexdigest()))
    by_cursor = {row['native_packet']: row for row in anchors}
    checkpoint = output / 'native_prefix.pt'
    offset = 0
    with EventStorage():
        if checkpoint.is_file():
            model, payload = restore(checkpoint.read_bytes())
            offset = payload['cursor']
            if offset not in by_cursor or payload['manifest'] != history or payload['config'] != config:
                raise ValueError('Native prefix checkpoint belongs to a different H1 flow or config')
            for completed in (packet for packet in by_cursor if packet <= offset):
                receipt = read(output / f'anchor_{completed:04d}/PREDICTIONS_SUCCESS.json')
                if receipt['frozen_manifest_sha256'] != frozen_hash or receipt['anchor'] != by_cursor[completed]:
                    raise ValueError(f'Native prefix checkpoint has no matching output for packet {completed}')
            del payload
        else:
            model = build_model(cfg)
        for cursor, image_id in enumerate(source_ids[offset:max(by_cursor)], offset + 1):
            image_input = mapped(image_id)
            if cursor not in by_cursor:
                model([image_input])
                continue
            anchor = by_cursor[cursor]
            folder = output / f'anchor_{cursor:04d}'
            folder.mkdir(parents=True, exist_ok=True)
            before = capture(model, cursor - 1, config, history)
            previous_stops = model.stop_count
            model([dict(image_input, image=image_input['image'].clone())])
            normal_skip = model.stop_count > previous_stops
            normal = capture(model, cursor, config, history)
            del model
            gc.collect()
            torch.cuda.empty_cache()

            update = replay_branch('update', before if normal_skip else normal, 'force' if normal_skip else None,
                                   image_input, anchor, folder / 'update')
            skip = replay_branch('skip', normal if normal_skip else before, None if normal_skip else 'skip',
                                 image_input, anchor, folder / 'skip')
            if update['next_input_sha256'] != skip['next_input_sha256']:
                raise ValueError(f'{flow} packet {cursor}: mapped continuation input differed across branches')
            write(folder / 'PREDICTIONS_SUCCESS.json', dict(anchor=anchor, replay_native_skip=normal_skip,
                                                           update=update, skip=skip, source_state_sha256=sha256(before).hexdigest(),
                                                           frozen_manifest_sha256=frozen_hash))
            atomic_write(checkpoint, normal)
            model, payload = restore(normal)
            del payload, before, normal
            print(f'{flow}: completed packet {cursor} through horizon {HORIZONS[-1]}', flush=True)
    write(output / 'PREDICTIONS_SUCCESS.json', dict(status='h1_predictions_complete', flow=flow,
                                                   anchors=sorted(by_cursor), frozen_manifest_sha256=frozen_hash))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flow', choices=FLOWS)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--check-native-input', action='store_true',
                        help='On CPU, map both copies of each selected anchor and its continuation')
    args = parser.parse_args()
    if args.check_native_input and (not args.preflight or args.flow is None):
        parser.error('Native input checks require --preflight and one frozen flow')
    if not args.preflight and args.flow is None:
        parser.error('Choose one frozen flow for a native GPU run')
    for flow in (args.flow,) if args.flow else FLOWS:
        history, anchors, frozen_hash = plan(flow)
        data = inputs(anchors[0]['condition'], history, anchors[-1]['native_packet'])
        if args.preflight:
            print(f'{flow}: frozen packets {[row["native_packet"] for row in anchors]}, 20 following images per branch')
            if args.check_native_input:
                native_preflight(flow, history, anchors, frozen_hash, data)
        else:
            run(flow, history, anchors, frozen_hash, data)


if __name__ == '__main__':
    main()
