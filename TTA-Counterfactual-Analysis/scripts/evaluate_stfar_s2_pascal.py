"""Predict the fixed STFAR PASCAL-C student on GPU and score it on CPU."""

import argparse
import json
import math
from pathlib import Path
import pickle
import random
import time

from prepare_stfar_s2_pascal import (
    CORRUPTIONS, SEEDS, SPLIT_SHA256, WEIGHTS, WEIGHT_SHA, WORK,
    config_path, digest, native_paths, receipt_path, verified_split,
)
from s1_checkpoint import atomic_write


PREDICTIONS = 'predictions.pkl'
PROTOCOL = 'VOC2007 11-point AP50'


def write(path, payload):
    atomic_write(path, json.dumps(payload, allow_nan=False).encode('utf-8'))


def check_predictions(output, scope, filename='predictions.json'):
    receipt = json.loads((output / 'PREDICTIONS_SUCCESS.json').read_bytes())
    if (receipt['status'] != 'predictions_complete' or any(receipt[key] != value for key, value in scope.items())
            or receipt['predictions_sha256'] != digest(output / filename) or not receipt.get('checkpoint_sha256')):
        raise ValueError('Prediction receipt or payload does not match the verified endpoint')
    return receipt


def validate_training(corruption, severity, seed):
    config = config_path(corruption, severity, seed)
    preflight = json.loads(receipt_path(corruption, severity, seed).read_bytes())
    expected = dict(status='stfar_pascal_cpu_preflight_verified', dataset='PASCAL-C', method='STFAR',
                    seed=seed, corruption=corruption, severity=severity, images=4952, packets_per_epoch=2476,
                    epochs=1, test_list_sha256=SPLIT_SHA256, source_weight_sha256=WEIGHT_SHA,
                    config_sha256=digest(config))
    if any(preflight[key] != value for key, value in expected.items()):
        raise ValueError('The prepared config and original Table 2 cell no longer match')
    return config, preflight


def fixed_student(cfg, checkpoint, seed, classes):
    import torch
    from mmdet.models import build_detector

    model = build_detector(cfg.model)
    payload = torch.load(str(checkpoint), map_location='cpu')
    metadata = payload.get('meta', {})
    state = payload.get('state_dict', payload)
    if any(key.startswith('student.') for key in state):
        state = {key[8:]: value for key, value in state.items() if key.startswith('student.')}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if (unexpected or any('contrastive_head' not in key and not key.endswith('.scale') for key in missing)
            or metadata.get('seed') != seed or tuple(metadata.get('CLASSES', classes)) != tuple(classes)):
        raise ValueError('Student checkpoint seed, heads or classes differ from the planned evaluator')
    model = model.cuda().eval()
    model.cfg = cfg
    model.CLASSES = tuple(classes)
    return model


def setup(corruption, severity, seed):
    from mmcv import Config

    config, preflight = validate_training(corruption, severity, seed)
    _, order = verified_split(corruption, severity)
    scope = dict(dataset='PASCAL-C', method='stfar_student', endpoint='fixed final student',
                 corruption=corruption, severity=severity, seed=seed, images=len(order),
                 test_list_sha256=SPLIT_SHA256, source_weight_sha256=WEIGHT_SHA,
                 config_sha256=preflight['config_sha256'])
    output = WORK / 'results/pascal_c/stfar_student' / f'{corruption}_s{severity}_seed{seed}_full'
    return Config.fromfile(str(config)), order, output, scope


def native_dataset(cfg, order, *, scoring=False):
    from mmcv.utils import import_modules_from_strings
    from mmdet.datasets import build_dataset

    import_modules_from_strings(**cfg.custom_imports)
    test = cfg.data.test
    dataset = build_dataset(dict(type='PascalCorruptionDataset', ann_file=test.ann_file, img_prefix=test.img_prefix,
                                 img_subdir=test.img_subdir, ann_subdir='Annotations',
                                 pipeline=[] if scoring else cfg.test_pipeline,
                                 test_mode=True, filter_empty_gt=False))
    if (dataset.year != 2007 or [row['id'] for row in dataset.data_infos] != order
            or len(dataset.CLASSES) != cfg.model.roi_head.bbox_head.num_classes or len(dataset.CLASSES) != 20):
        raise ValueError('Native PASCAL-C evaluation order, year or class count changed')
    return dataset


def completed(output, scope):
    marker = output / 'SUCCESS.json'
    if not marker.is_file():
        return False
    saved = json.loads(marker.read_bytes())
    metrics = json.loads((output / 'metrics.json').read_bytes())
    if (saved.get('status') != 'succeeded' or metrics.get('protocol') != PROTOCOL
            or not saved.get('checkpoint_sha256') or metrics.get('checkpoint_sha256') != saved['checkpoint_sha256']
            or any(record.get(key) != value for record in (saved, metrics) for key, value in scope.items())
            or ('mAP50_VOC2007' in saved and saved['mAP50_VOC2007'] != metrics['mAP50_VOC2007'])):
        raise ValueError('Existing PASCAL-C endpoint result has a different scope')
    print(f'Preserved scored PASCAL-C endpoint: {output.name}', flush=True)
    return True


def predict(cfg, order, output, scope):
    import numpy as np
    import torch
    from mmdet.apis import inference_detector

    folder = Path(cfg.work_dir)
    checkpoint = folder / 'epoch_1.pth'
    if not checkpoint.is_file() or not (folder / 'tta_results.pkl').is_file():
        raise FileNotFoundError('Original one-epoch STFAR training has not completed')
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError('The fixed source checkpoint differs from the archived VOC model')
    checkpoint_hash = digest(checkpoint)
    prediction_scope = dict(scope, checkpoint_sha256=checkpoint_hash)
    if (output / 'PREDICTIONS_SUCCESS.json').is_file():
        check_predictions(output, prediction_scope, PREDICTIONS)
        print(f'Preserved completed PASCAL-C predictions: {output.name}', flush=True)
        return
    if completed(output, prediction_scope):
        return
    if not torch.cuda.is_available():
        raise RuntimeError('An exclusive CUDA device is required for native endpoint prediction')
    seed = scope['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = native_dataset(cfg, order)
    model = fixed_student(cfg, checkpoint, seed, dataset.CLASSES)
    torch.cuda.reset_peak_memory_stats()
    predictions = []
    inference_seconds = 0.0
    for index, info in enumerate(dataset.data_infos, 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        predictions.append(inference_detector(model, info['filename']))
        torch.cuda.synchronize()
        inference_seconds += time.perf_counter() - start
        if index == 1 or index % 50 == 0:
            print(f'PASCAL-C fixed student {index}/{len(dataset)}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / 'predictions.pkl.next'
    with temporary.open('wb') as file:
        pickle.dump(predictions, file)
    target = output / PREDICTIONS
    temporary.replace(target)
    write(output / 'PREDICTIONS_SUCCESS.json',
          dict(status='predictions_complete', **prediction_scope, predictions_sha256=digest(target),
               inference_seconds=inference_seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated()))


def score(cfg, order, output, scope):
    if not (output / 'PREDICTIONS_SUCCESS.json').is_file() and completed(output, scope):
        return
    receipt = check_predictions(output, scope, PREDICTIONS)
    if completed(output, dict(scope, checkpoint_sha256=receipt['checkpoint_sha256'],
                              predictions_sha256=receipt['predictions_sha256'])):
        return
    dataset = native_dataset(cfg, order, scoring=True)
    with (output / PREDICTIONS).open('rb') as file:
        detections = pickle.load(file)
    if len(detections) != len(order) or any(
            len(item) != len(dataset.CLASSES) or any(len(boxes.shape) != 2 or boxes.shape[1] != 5 for boxes in item)
            for item in detections):
        raise ValueError('Unexpected PASCAL-C prediction dimensions')
    result = dataset.evaluate(detections, metric='mAP', iou_thr=.5)
    ap = float(result['mAP'])
    if not math.isfinite(ap) or not 0 <= ap <= 1:
        raise ValueError('VOC2007 AP50 is outside its defined range')
    metrics = dict(result, **receipt, protocol=PROTOCOL, mAP50_VOC2007=ap)
    metrics['status'] = 'succeeded'
    write(output / 'metrics.json', metrics)
    write(output / 'SUCCESS.json', metrics)
    print(f'PASCAL-C {output.name}: {ap:.6f} AP50', flush=True)


def evaluate(corruption, severity, seed, mode='evaluate'):
    inputs = setup(corruption, severity, seed)
    if mode in ('evaluate', 'predict'):
        predict(*inputs)
    if mode in ('evaluate', 'score'):
        score(*inputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('evaluate', 'predict', 'score'), default='evaluate', nargs='?')
    parser.add_argument('--corruption', choices=CORRUPTIONS, required=True)
    parser.add_argument('--severity', choices=(1, 3, 5), type=int, required=True)
    parser.add_argument('--seed', choices=SEEDS, type=int, required=True)
    args = parser.parse_args()
    native_paths()
    evaluate(args.corruption, args.severity, args.seed, args.mode)
