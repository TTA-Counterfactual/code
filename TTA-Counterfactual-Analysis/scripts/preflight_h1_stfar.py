"""Validate the frozen two-image STFAR anchors and paired continuation inputs on CPU."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import random
from pathlib import Path
import sys

from historical_prediction_inputs import HISTORY, ROOT
from preflight_stfar_dawn import relocate, strip_labels, tensors
from run_h1_amrod import CONDITIONS, HORIZONS, SEEDS, inputs, plan, write


OUTPUT = ROOT / 'audit/h1_stfar_preflight'
NATIVE_CONFIGS = {
    'dawn_sand': ('stfar_dawn_native.py', 259, 64, 130),
    'coco_fog_s5': ('stfar_coco_c_fog.py', 4500, 500, 2250),
}


def receipt_directory(condition):
    return OUTPUT if condition == 'dawn_sand' else OUTPUT / condition


def plans():
    verified = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            flow = f'stfar_{condition}_seed{seed}'
            history, anchors, digest = plan(flow)
            lookup, categories, annotation, evaluation_categories = inputs(
                condition, history, anchors[-1]['native_packet'], packet_width=2)
            verified.append(dict(flow=flow, condition=condition, seed=seed, history=history, anchors=anchors,
                                 manifest_sha256=digest, lookup=lookup, categories=categories,
                                 annotation=annotation, evaluation_categories=evaluation_categories))
    return verified


def representative(entries, condition):
    return min((entry for entry in entries if entry['condition'] == condition),
               key=lambda entry: (entry['anchors'][-1]['native_packet'], entry['seed']))


def cloned_packets(batch, validator, container, torch):
    fingerprint = validator.digest(batch)
    update, skip = deepcopy(batch), deepcopy(batch)
    if validator.digest(update) != fingerprint or validator.digest(skip) != fingerprint:
        raise ValueError('Packet cloning changed the native input')
    originals = list(tensors(batch, torch, container))
    updated = list(tensors(update, torch, container))
    skipped = list(tensors(skip, torch, container))
    if not originals or any(len(values) != len(originals) for values in (updated, skipped)):
        raise ValueError('Native STFAR tensor layout changed when copied')
    for paths in zip(originals, updated, skipped):
        if any(value.device.type != 'cpu' for value in paths):
            raise ValueError('The cached augmentation packets must stay on CPU')
        if paths[0].numel() and len({value.data_ptr() for value in paths}) != 3:
            raise ValueError('Paired packet copies share writable tensor storage')
    return fingerprint


def native_paths():
    sys.path[:0] = [str(HISTORY / part) for part in ('STFAR/thirdparty/mmdetection', 'STFAR', 'scripts')]


def native_loader(selected, output):
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    import validate_stfar_runner_state as validator

    history = selected['history']
    ordered = history['stream_image_ids']
    probe = history['probe_image_ids']
    seed = selected['seed']
    condition = selected['condition']
    config, stream_images, probe_images, packets = NATIVE_CONFIGS[condition]
    if len(ordered) != stream_images or len(probe) != probe_images:
        raise ValueError(f'Representative H1 flow differs from the archived {condition} protocol')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    annotation = output / 'stream_images_only.json'
    images = [selected['lookup'][ident] for ident in ordered]
    if condition == 'coco_fog_s5':
        images = [dict(row, file_name=Path(row['file_name']).name) for row in images]
    write(annotation, dict(images=images, categories=selected['categories'], annotations=[]))
    native_path = HISTORY / 'configs' / config
    native = Config.fromfile(str(native_path))
    cfg = Config(relocate(native._cfg_dict.to_dict()), filename=native.filename)
    cfg.seed = seed
    cfg.work_dir = output.as_posix()
    if condition == 'dawn_sand':
        pipeline = cfg.data.train.pipeline
        strip_labels(pipeline)
        cfg.data.train = dict(type='CocoDataset', ann_file=annotation.as_posix(), img_prefix='', pipeline=pipeline,
                              classes=tuple(row['name'] for row in selected['categories']), filter_empty_gt=False)
    else:
        cfg.data.train.ann_file = annotation.as_posix()
        if Path(cfg.data.train.img_prefix) != HISTORY / 'data/coco_c/severity_5/fog':
            raise ValueError('The native COCO-C loader does not use the archived Fog image directory')
    cfg = validator.patch_config(cfg)
    import_modules_from_strings(**cfg.custom_imports)
    dataset = validator.build_dataset(cfg.data.train)
    if dataset.img_ids != ordered or not Path(cfg.load_from).is_file() or 'LoadAnnotations' in repr(cfg.data.train.pipeline):
        raise ValueError('The native historical loader order, label isolation or source weight changed')
    loader = validator.build_dataloader(dataset, cfg.data.samples_per_gpu, 0, len(cfg.gpu_ids), dist=False,
                                        seed=seed, shuffle=False, sampler_cfg=cfg.data.get('sampler', {}).get('train', {}))
    if len(loader) != packets or cfg.data.samples_per_gpu != 2:
        raise ValueError(f'{condition} H1 loader differs from the native two-image schedule')
    return cfg, dataset, loader, native_path


def check_loader(selected, output):
    import torch
    from mmcv.parallel import DataContainer
    import validate_stfar_runner_state as validator

    from prepare_stfar_s2_clipart import assert_unlabeled
    from stfar_stream_resume import resumed_iterator

    _, _, loader, native_path = native_loader(selected, output)
    heads = []
    for row in selected['anchors']:
        packet = row['native_packet']
        first_future = next(resumed_iterator(loader, packet))
        assert_unlabeled(first_future, torch, DataContainer)
        heads.append(dict(anchor=packet, first_future_packet=packet+1, planned_image_ids=row['next_packets'][0],
                          cpu_packet_sha256=cloned_packets(first_future, validator, DataContainer, torch)))
    if torch.cuda.is_initialized():
        raise ValueError('STFAR H1 CPU preflight created a CUDA context')
    return dict(flow=selected['flow'], seed=selected['seed'], ordered_unlabeled_packets=len(loader),
                image_count=len(selected['history']['stream_image_ids']),
                probe_images=len(selected['history']['probe_image_ids']), representative_packet_checks=heads,
                native_config_sha256=sha256(native_path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=CONDITIONS, default='dawn_sand')
    args = parser.parse_args()
    destination = receipt_directory(args.condition)
    destination.mkdir(parents=True, exist_ok=True)
    native_paths()
    verified = plans()
    selected = representative(verified, args.condition)
    loader_check = check_loader(selected, destination)
    write(destination / 'SUCCESS.json',
          dict(status='stfar_h1_cpu_preflight_verified', frozen_manifest_sha256=selected['manifest_sha256'],
               horizons=list(HORIZONS), planned_anchor_count=sum(len(entry['anchors']) for entry in verified),
               flows=[dict(flow=entry['flow'], signed_anchors=[(row['native_packet'], row['historical_robust_sign'])
                                                             for row in entry['anchors']]) for entry in verified],
               representative=loader_check,
               scope='Frozen identities and paths for all flows; two independent CPU copies of each representative '
                     'future packet. Historical GPU augmentation and branch trajectories are pending.'))
    print(f'12 frozen STFAR anchors and paired CPU packet storage verified; first flow {selected["flow"]}', flush=True)


if __name__ == '__main__':
    main()
