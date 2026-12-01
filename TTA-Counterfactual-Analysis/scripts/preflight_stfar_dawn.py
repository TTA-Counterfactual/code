"""Check the historical STFAR DAWN configuration and unlabeled loader on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from s1_checkpoint import atomic_write, remap_dawn


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
HISTORY = study_root(ROOT)
OUT = ROOT / 'audit/stfar_dawn_loader'
from portable_native_paths import relocate


def strip_labels(node):
    if isinstance(node, dict):
        if node.get('type') == 'LoadAnnotations':
            node.clear()
            node.update(type='PseudoSamples', with_bbox=True)
        for value in node.values():
            strip_labels(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            strip_labels(value)


def tensors(node, torch, container):
    if isinstance(node, torch.Tensor):
        yield node
    elif isinstance(node, container):
        yield from tensors(node.data, torch, container)
    elif isinstance(node, dict):
        for value in node.values():
            yield from tensors(value, torch, container)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from tensors(value, torch, container)


def verify_resume(loader, torch, validator, seed):
    from stfar_stream_resume import verify_resume as check_resume

    return check_resume(loader, torch, validator, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-check', action='store_true')
    args = parser.parse_args()
    sys.path[:0] = [str(HISTORY / part) for part in ('STFAR/thirdparty/mmdetection', 'STFAR', 'scripts')]
    import torch
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmcv.utils import import_modules_from_strings
    from validate_stfar_runner_state import build_dataloader, build_dataset, patch_config

    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    manifest_path = HISTORY / 'configs/formal50_dawn_sand_adapter.json'
    protocol = json.loads(manifest_path.read_bytes())
    annotation = json.loads((HISTORY / protocol['ann']).read_bytes())
    images = {row['id']: row for row in remap_dawn(annotation['images'], HISTORY)}
    stream = [images[index] for index in protocol['stream_image_ids']]
    probe = [images[index] for index in protocol['probe_image_ids']]
    assert len(stream) == 259 and len(probe) == 64
    assert not set(protocol['stream_image_ids']) & set(protocol['probe_image_ids'])
    assert all(Path(row['file_name']).is_file() for row in stream + probe)
    OUT.mkdir(parents=True, exist_ok=True)
    loader_ann = OUT / 'stream_images_only.json'
    atomic_write(loader_ann, json.dumps(dict(images=stream, categories=annotation['categories'], annotations=[])).encode())
    config_file = HISTORY / 'configs/stfar_dawn_native.py'
    source = Config.fromfile(str(config_file))
    cfg = Config(relocate(source._cfg_dict.to_dict()), filename=source.filename)
    cfg.seed = 20261012
    cfg.work_dir = OUT.as_posix()
    pipeline = cfg.data.train.pipeline
    strip_labels(pipeline)
    cfg.data.train = dict(type='CocoDataset', ann_file=loader_ann.as_posix(), img_prefix='',
                          pipeline=pipeline, classes=tuple(row['name'] for row in annotation['categories']),
                          filter_empty_gt=False)
    cfg = patch_config(cfg)
    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg.custom_imports)
    dataset = build_dataset(cfg.data.train)
    assert dataset.img_ids == protocol['stream_image_ids']
    assert all(dataset.get_ann_info(i)['bboxes'].size == 0 for i in range(len(dataset)))
    loader = build_dataloader(dataset, cfg.data.samples_per_gpu, 0, len(cfg.gpu_ids), dist=False,
                              seed=cfg.seed, shuffle=False, sampler_cfg=cfg.data.get('sampler', {}).get('train', {}))
    assert len(loader) == 130 and Path(cfg.load_from).is_file()
    first_packet = list(tensors(next(iter(loader)), torch, DataContainer))
    assert first_packet and all(value.device.type == 'cpu' for value in first_packet)
    assert not torch.cuda.is_initialized()
    report = dict(status='cpu_loader_preflight_passed', condition='dawn_sand', method='stfar',
                  torch=torch.__version__, cuda_context_created=False, validation_seed=cfg.seed,
                  stream_images=len(stream), probe_images=len(probe), ordered_unlabeled_packets=len(loader),
                  category_count=len(dataset.CLASSES), manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  historical_config_sha256=hashlib.sha256(config_file.read_bytes()).hexdigest(),
                  scope='Training input, paths, source-weight presence and first CPU packet only')
    atomic_write(OUT / 'SUCCESS.json', json.dumps(report, indent=2).encode())
    print(json.dumps(report), flush=True)
    if args.resume_check:
        import validate_stfar_runner_state as validator

        report = verify_resume(loader, torch, validator, cfg.seed)
        assert not report['cuda_context_created']
        atomic_write(OUT / 'RESUME_SUCCESS.json', json.dumps(report, indent=2).encode())
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
