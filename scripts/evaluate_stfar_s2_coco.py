"""Predict fixed-student COCO-C endpoints on GPU and score them separately on CPU."""

import argparse
import json
import random
import time

from evaluate_stfar_s2_pascal import check_predictions, fixed_student, write
from prepare_stfar_s2_coco import (
    CORRUPTIONS, HISTORY, SEEDS, WEIGHTS, WEIGHT_SHA, WORK, digest, native_paths, receipt_path, stem,
)


def setup(corruption, severity, seed):
    name = stem(corruption, severity, seed)
    config = WORK / 'configs' / f'{name}.py'
    root = HISTORY / f'data/coco_c/severity_{severity}'
    anno = root / 'instances_val2017.json'
    preflight = json.loads(receipt_path(corruption, severity, seed).read_bytes())
    scope = dict(dataset='COCO-C', method='STFAR', corruption=corruption, severity=severity, seed=seed,
                 images=5000, config_sha256=digest(config), annotation_sha256=digest(anno),
                 source_weight_sha256=WEIGHT_SHA)
    if (preflight['status'] != 'stfar_coco_cpu_preflight_verified' or preflight['packets_per_epoch'] != 2500
            or preflight['epochs'] != 1 or any(preflight[key] != value for key, value in scope.items())):
        raise ValueError('COCO-C endpoint no longer matches verified inputs')
    out = WORK / 'results/coco_c/stfar_student' / f'{corruption}_s{severity}_seed{seed}_full'
    return config, root / corruption, anno, out, scope


def predict(config, image_dir, anno, out, scope):
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.apis import inference_detector

    cfg = Config.fromfile(str(config))
    work = WORK / 'results/stfar' / f"coco_c_{scope['corruption']}_s{scope['severity']}_seed{scope['seed']}"
    checkpoint = work / 'epoch_1.pth'
    if not checkpoint.is_file() or not (work / 'tta_results.pkl').is_file():
        raise FileNotFoundError('Archived one-epoch STFAR training has not completed')
    checkpoint_hash = digest(checkpoint)
    if (out / 'PREDICTIONS_SUCCESS.json').is_file():
        if check_predictions(out, scope)['checkpoint_sha256'] != checkpoint_hash:
            raise ValueError('The trained checkpoint changed after prediction')
        print('Preserved completed COCO-C predictions')
        return
    if digest(WEIGHTS) != WEIGHT_SHA or not torch.cuda.is_available():
        raise RuntimeError('The verified COCO source and exclusive CUDA device are required')
    seed = scope['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    import_modules_from_strings(**cfg.custom_imports)
    annotation = json.loads(anno.read_bytes())
    cats = annotation['categories']
    model = fixed_student(cfg, checkpoint, seed, [c['name'] for c in cats])
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    elapsed = 0.0
    torch.cuda.reset_peak_memory_stats()
    for index, info in enumerate(annotation['images'], 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        per_class = inference_detector(model, str(image_dir / info['file_name']))
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        if len(per_class) != len(cats):
            raise ValueError('Fixed student returned an unexpected category count')
        for category, detections in zip(cats, per_class):
            for x1, y1, x2, y2, confidence in detections:
                predictions.append(dict(image_id=info['id'], category_id=category['id'],
                                        bbox=[float(x1), float(y1), float(x2-x1), float(y2-y1)], score=float(confidence)))
        if index % 100 == 0:
            write(out / 'progress.json', dict(images=index, total=scope['images']))
            print(f'COCO-C fixed student {index}/{scope["images"]}', flush=True)
    path = out / 'predictions.json'
    write(path, predictions)
    write(out / 'PREDICTIONS_SUCCESS.json',
          dict(status='predictions_complete', **scope, endpoint='fixed final student',
               checkpoint_sha256=checkpoint_hash, predictions_sha256=digest(path),
               inference_seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated()))


def score(anno, out, scope):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    prediction = check_predictions(out, scope)
    marker = out / 'SUCCESS.json'
    if marker.is_file():
        receipt = json.loads(marker.read_bytes())
        if (any(receipt.get(key) != prediction[key] for key in (*scope, 'predictions_sha256', 'checkpoint_sha256'))
                or receipt.get('status') != 'succeeded' or not (out / 'metrics.json').is_file()):
            raise ValueError('Existing COCO-C metrics belong to different predictions')
        print('Preserved scored COCO-C endpoint')
        return
    gt = COCO(str(anno))
    ids = [image['id'] for image in gt.dataset['images']]
    if len(ids) != scope['images'] or len(set(ids)) != len(ids) or len(gt.cats) != 80:
        raise ValueError('COCO-C evaluation scope changed')
    records = json.loads((out / 'predictions.json').read_bytes())
    if records:
        dt = gt.loadRes(records)
    else:
        dt = COCO()
        dt.dataset = dict(gt.dataset, annotations=[])
        dt.createIndex()
    result = COCOeval(gt, dt, 'bbox')
    result.params.imgIds = ids
    result.evaluate()
    result.accumulate()
    result.summarize()
    metrics = dict(prediction, status='succeeded', mAP50_95=float(result.stats[0]), mAP50=float(result.stats[1]),
                   AR100=float(result.stats[8]), category_ids=list(gt.cats))
    write(out / 'metrics.json', metrics)
    write(marker, metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('predict', 'score'))
    parser.add_argument('--corruption', choices=CORRUPTIONS, required=True)
    parser.add_argument('--severity', type=int, choices=(1, 3, 5), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    config, images, anno, out, scope = setup(args.corruption, args.severity, args.seed)
    if args.mode == 'predict':
        native_paths()
        predict(config, images, anno, out, scope)
    else:
        score(anno, out, scope)
