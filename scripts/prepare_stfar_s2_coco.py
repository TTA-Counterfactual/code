"""Prepare STFAR COCO-C Table 2 seeds with the archived full-stream protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from preflight_s2_pascal import HISTORY, image_dimensions
from preflight_stfar_dawn import relocate, tensors
from prepare_stfar_s2_clipart import assert_unlabeled
from prepare_stfar_s2_pascal import CORRUPTIONS, SEEDS, WORK, digest, native_paths
from s1_checkpoint import atomic_write


WEIGHTS = HISTORY / 'checkpoints/stfar/model_weight/res50_coco.pth'
WEIGHT_SHA = '49274d22fac22269dc92b0b8cdad83d590407827860a6c9127d5464a593e8825'
ORIGINAL_ANNOTATION = HISTORY / 'data/coco/annotations/instances_val2017.json'
ORIGINAL_SHA = 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'
INPUTS = WORK / 'inputs/coco_c'


def stem(corruption, severity, seed):
    return f'stfar_coco_c_{corruption}_s{severity}_seed{seed}'


def receipt_path(corruption, severity, seed):
    return INPUTS / f'{stem(corruption, severity, seed)}.json'


def split(root, severity):
    original_bytes = ORIGINAL_ANNOTATION.read_bytes()
    derived_bytes = (root / 'instances_val2017.json').read_bytes()
    if sha256(original_bytes).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Original COCO annotations differ from the archived endpoint')
    original = json.loads(original_bytes)
    derived = json.loads(derived_bytes)
    images, categories = derived['images'], derived['categories']
    order = [image['id'] for image in images]
    names = [image['file_name'] for image in images]
    if len(order) != 5000 or len(set(order)) != 5000 or len(set(names)) != 5000 or len(categories) != 80:
        raise ValueError(f'Incomplete COCO-C S{severity} endpoint split')
    expected_images = [(image['id'], image['width'], image['height'], Path(image['file_name']).with_suffix('.png').name)
                       for image in original['images']]
    actual_images = [(image['id'], image['width'], image['height'], image['file_name']) for image in images]
    if (sorted(actual_images) != sorted(expected_images) or original['annotations'] != derived['annotations']
            or original['categories'] != categories):
        raise ValueError(f'COCO-C S{severity} labels or image geometry differ from the original split')
    return images, order, [item['id'] for item in categories], sha256(derived_bytes).hexdigest()


def prepare(corruptions, severity):
    import torch
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmcv.utils import import_modules_from_strings
    from ssod.datasets import build_dataloader, build_dataset
    from ssod.utils import patch_config

    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError('Staged STFAR checkpoint differs from the archived COCO model')
    root = HISTORY / f'data/coco_c/severity_{severity}'
    images, order, category_ids, ann_hash = split(root, severity)
    INPUTS.mkdir(parents=True, exist_ok=True)
    for corruption in corruptions:
        image_dir = root / corruption
        for image in images:
            if image_dimensions(image_dir / image['file_name']) != (image['width'], image['height']):
                raise ValueError(f'Unexpected COCO-C image geometry: {image["file_name"]}')
        suffix = '' if severity == 5 else f'_s{severity}'
        archived = HISTORY / f'configs/stfar_coco_c_{corruption}{suffix}.py'
        for seed in SEEDS:
            source = Config.fromfile(str(archived))
            cfg = Config(relocate(source._cfg_dict.to_dict()), filename=source.filename)
            cfg.work_dir = (WORK / 'results/stfar' / f'coco_c_{corruption}_s{severity}_seed{seed}').as_posix()
            cfg.seed = seed
            stages = [cfg.data[role] for role in ('train', 'val', 'test')]
            train = cfg.data.train
            if (cfg.runner.max_epochs != 1 or cfg.data.samples_per_gpu != 2 or cfg.data.workers_per_gpu != 0
                    or cfg.model.roi_head.bbox_head.num_classes != 80 or list(cfg.gpu_ids) != [0]
                    or Path(cfg.load_from) != WEIGHTS or 'LoadAnnotations' in repr(train.pipeline) or train.filter_empty_gt
                    or any(Path(stage.ann_file) != root / 'instances_val2017.json' or Path(stage.img_prefix) != image_dir
                           or stage.type != 'CocoDataset' for stage in stages)
                    or any(not Path(cfg.semi_wrapper.train_cfg[key]).is_file()
                           for key in ('image_feature_path', 'instance_feature_path'))):
                raise ValueError(f'Archived STFAR configuration mismatch for {corruption} S{severity}')
            path = WORK / 'configs' / f'{stem(corruption, severity, seed)}.py'
            prepared = cfg.pretty_text.encode('utf-8')
            if path.is_file() and path.read_bytes() != prepared:
                raise ValueError(f'Existing seed configuration differs: {path}')
            atomic_write(path, prepared)
            loaded = patch_config(Config.fromfile(str(path)))
            import_modules_from_strings(**loaded.custom_imports)
            dataset = build_dataset(loaded.data.train)
            if dataset.img_ids != order or dataset.cat_ids != category_ids:
                raise ValueError('STFAR adapted on a different COCO-C order or category index')
            loader = build_dataloader(dataset, 2, 0, len(loaded.gpu_ids), dist=False, seed=seed, shuffle=False,
                                      sampler_cfg=loaded.data.get('sampler', {}).get('train', {}))
            first = next(iter(loader))
            assert_unlabeled(first, torch, DataContainer)
            items = list(tensors(first, torch, DataContainer))
            if len(loader) != 2500 or not items or any(item.device.type != 'cpu' for item in items) or torch.cuda.is_initialized():
                raise ValueError('Native STFAR COCO-C CPU packet validation failed')
            evidence = dict(status='stfar_coco_cpu_preflight_verified', dataset='COCO-C', method='STFAR', seed=seed,
                            corruption=corruption, severity=severity, images=len(order), packets_per_epoch=len(loader),
                            epochs=1, annotation_sha256=ann_hash, source_weight_sha256=WEIGHT_SHA,
                            archived_config_sha256=digest(archived), config_sha256=digest(path))
            atomic_write(receipt_path(corruption, severity, seed), json.dumps(evidence, indent=2).encode('utf-8'))
            print(f'{corruption} S{severity} seed {seed}: 5,000 images; 2,500 ordered unlabeled packets', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corruption', nargs='+', choices=CORRUPTIONS, required=True)
    parser.add_argument('--severity', type=int, choices=(1, 3, 5), required=True)
    args = parser.parse_args()
    native_paths()
    prepare(args.corruption, args.severity)
