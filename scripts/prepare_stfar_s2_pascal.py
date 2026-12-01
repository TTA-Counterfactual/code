"""Prepare native STFAR PASCAL-C endpoint configurations for Table 2 seeds."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from preflight_s2_pascal import CORRUPTIONS, HISTORY, ROOT, SPLIT_SHA256, VOC
from preflight_stfar_dawn import relocate, tensors
from prepare_stfar_s2_clipart import WEIGHTS, WEIGHT_SHA, assert_unlabeled
from s1_checkpoint import atomic_write


WORK = ROOT / 'experiments/S2'
SEEDS = (20261010, 20261011)


def digest(path):
    checksum = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def native_paths():
    sys.path[:0] = [str(HISTORY / part) for part in ('STFAR/thirdparty/mmdetection', 'STFAR', 'scripts')]


def stem(corruption, severity, seed):
    return f'stfar_pascal_c_{corruption}_s{severity}_seed{seed}'


def receipt_path(corruption, severity, seed):
    return WORK / 'inputs/pascal_c' / f'{stem(corruption, severity, seed)}.json'


def config_path(corruption, severity, seed):
    return WORK / 'configs' / f'{stem(corruption, severity, seed)}.py'


def verified_split(corruption, severity):
    path = ROOT / f'audit/s2_synthetic_inputs/pascal_s{severity}_cpu_preflight.json'
    verified = json.loads(path.read_bytes())
    split = VOC / 'ImageSets/Main/test.txt'
    if (verified['status'] != 'verified_cpu_endpoint_inputs' or verified['dataset'] != 'PASCAL-C'
            or digest(split) != SPLIT_SHA256 or verified['split_sha256'] != SPLIT_SHA256
            or not any(row['corruption'] == corruption and row['severity'] == severity
                       and row['geometry_verified'] == row['images'] == 4952 for row in verified['cells'])):
        raise ValueError('PASCAL-C split or CPU input evidence differs from the planned Table 2 cell')
    ids = split.read_text(encoding='utf-8-sig').split()
    if len(ids) != 4952 or len(set(ids)) != 4952:
        raise ValueError('Original VOC2007 split is incomplete')
    return split, ids


def prepare(corruptions, severity):
    import torch
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmcv.utils import import_modules_from_strings
    from ssod.datasets import build_dataloader, build_dataset
    from ssod.utils import patch_config

    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError('Staged STFAR source differs from the archived VOC checkpoint')
    for corruption in corruptions:
        split, ids = verified_split(corruption, severity)
        image_dir = HISTORY / f'data/pascal_c/severity_{severity}/{corruption}'
        suffix = '' if severity == 5 else f'_s{severity}'
        archived = HISTORY / f'configs/stfar_pascal_c_{corruption}{suffix}.py'
        for seed in SEEDS:
            source = Config.fromfile(str(archived))
            cfg = Config(relocate(source._cfg_dict.to_dict()), filename=source.filename)
            native_dir = f'pascal_c_{corruption}_s{severity}_seed{seed}'
            cfg.work_dir = (WORK / 'results/stfar' / native_dir).as_posix()
            cfg.seed = seed
            stages = tuple(cfg.data[role] for role in ('train', 'val', 'test'))
            if (cfg.runner.max_epochs != 1 or cfg.data.samples_per_gpu != 2 or cfg.data.workers_per_gpu != 0
                    or cfg.model.roi_head.bbox_head.num_classes != 20 or list(cfg.gpu_ids) != [0]
                    or Path(cfg.load_from) != WEIGHTS or 'LoadAnnotations' in repr(cfg.data.train.pipeline)
                    or any(stage.type != 'PascalCorruptionDataset' or Path(stage.ann_file) != split
                           or Path(stage.img_prefix) != VOC or Path(stage.img_subdir) != image_dir
                           or stage.ann_subdir != 'Annotations' or stage.filter_empty_gt for stage in stages)
                    or any(not Path(cfg.semi_wrapper.train_cfg[key]).is_file()
                           for key in ('image_feature_path', 'instance_feature_path'))):
                raise ValueError(f'Archived STFAR configuration mismatch for {corruption} S{severity}')
            output = config_path(corruption, severity, seed)
            candidate = cfg.pretty_text.encode('utf-8')
            if output.is_file() and output.read_bytes() != candidate:
                raise ValueError(f'Existing seed configuration differs: {output}')
            atomic_write(output, candidate)
            loaded = patch_config(Config.fromfile(str(output)))
            import_modules_from_strings(**loaded.custom_imports)
            dataset = build_dataset(loaded.data.train)
            if [info['id'] for info in dataset.data_infos] != ids:
                raise ValueError('STFAR adaptation loader changed archived VOC2007 order')
            loader = build_dataloader(dataset, 2, 0, len(loaded.gpu_ids), dist=False, seed=seed, shuffle=False,
                                      sampler_cfg=loaded.data.get('sampler', {}).get('train', {}))
            first = next(iter(loader))
            assert_unlabeled(first, torch, DataContainer)
            items = list(tensors(first, torch, DataContainer))
            if len(loader) != 2476 or not items or any(item.device.type != 'cpu' for item in items) or torch.cuda.is_initialized():
                raise ValueError('Native STFAR CPU packet validation failed')
            receipt = dict(status='stfar_pascal_cpu_preflight_verified', dataset='PASCAL-C', method='STFAR', seed=seed,
                           corruption=corruption, severity=severity, images=len(ids), packets_per_epoch=len(loader), epochs=1,
                           test_list_sha256=SPLIT_SHA256, source_weight_sha256=WEIGHT_SHA,
                           archived_config_sha256=digest(archived), config_sha256=digest(output))
            marker = receipt_path(corruption, severity, seed)
            marker.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(marker, json.dumps(receipt, indent=2).encode('utf-8'))
            print(f'{corruption} S{severity} seed {seed}: 4,952 images; 2,476 ordered unlabeled packets', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corruption', nargs='+', choices=CORRUPTIONS, required=True)
    parser.add_argument('--severity', type=int, choices=(1, 3, 5), required=True)
    args = parser.parse_args()
    native_paths()
    prepare(args.corruption, args.severity)
