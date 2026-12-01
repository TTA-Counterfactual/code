"""Run AMROD PASCAL-C Table 2 endpoints with native VOC scoring on CPU."""

import argparse
import json
import math
import pickle

from amrod_s2_endpoint_runtime import (
    adapt, open_prediction, prediction_receipt, setup_cell, student_detections,
)
from evaluate_stfar_s2_coco import check_predictions, write
from prepare_amrod_s2_synthetic import CORRUPTIONS, SEEDS, VOC, native_paths as amrod_paths
from prepare_stfar_s2_pascal import native_paths as stfar_paths


DATASET = 'PASCAL-C'
PREDICTIONS = 'predictions.pkl'


def predict(config, directory, images, categories, root, scope):
    weight, weight_hash, output, complete = open_prediction(root, scope, PREDICTIONS)
    if complete:
        print('Preserved completed AMROD fixed-student predictions')
        return
    import torch

    predictions = []
    for image_id, detected in student_detections(config, directory, images, weight, output, scope):
        if image_id != images[len(predictions)]:
            raise ValueError('Native AMROD evaluation changed the VOC image order')
        classes = []
        for index in range(len(categories)):
            mask = detected.pred_classes == index
            classes.append(torch.cat([detected.pred_boxes.tensor[mask], detected.scores[mask, None]], dim=1).numpy())
        predictions.append(classes)
    if len(predictions) != scope['images']:
        raise ValueError('Unexpected AMROD VOC prediction count')
    temporary = output / 'predictions.pkl.next'
    with temporary.open('wb') as stream:
        pickle.dump(predictions, stream)
    target = output / PREDICTIONS
    temporary.replace(target)
    prediction_receipt(output, scope, weight_hash, target)


def score_voc(directory, images, categories, output, scope):
    from mmdet.datasets import build_dataset
    import pascal_corruption_dataset  # Registers the archived VOC evaluator.

    prediction = check_predictions(output, scope, PREDICTIONS)
    marker = output / 'SUCCESS.json'
    if marker.is_file():
        receipt = json.loads(marker.read_bytes())
        if (receipt['status'] != 'succeeded' or not (output / 'metrics.json').is_file()
                or any(receipt[key] != prediction[key] for key in (*scope, 'predictions_sha256', 'checkpoint_sha256'))):
            raise ValueError('Existing VOC result belongs to different predictions')
        print('Preserved scored AMROD VOC endpoint')
        return
    dataset = build_dataset(dict(type='PascalCorruptionDataset', ann_file=str(VOC / 'ImageSets/Main/test.txt'),
                                 img_prefix=str(VOC), img_subdir=str(directory), ann_subdir='Annotations',
                                 pipeline=[], test_mode=True, filter_empty_gt=False))
    if dataset.year != 2007 or list(dataset.CLASSES) != categories or [x['id'] for x in dataset.data_infos] != images:
        raise ValueError('Original VOC test order, classes or evaluator changed')
    with (output / PREDICTIONS).open('rb') as stream:
        detections = pickle.load(stream)
    if (len(detections) != scope['images'] or any(
            len(item) != len(categories) or any(len(rows.shape) != 2 or rows.shape[1] != 5 for rows in item)
            for item in detections)):
        raise ValueError('AMROD VOC prediction dimensions differ from the evaluation scope')
    result = dataset.evaluate(detections, metric='mAP', iou_thr=.5)
    ap = float(result['mAP'])
    if not math.isfinite(ap) or not 0 <= ap <= 1:
        raise ValueError('VOC2007 AP50 is outside its defined range')
    metrics = dict(result, **prediction, metric_protocol='VOC2007 11-point AP50', mAP50_VOC2007=ap)
    metrics['status'] = 'succeeded'
    write(output / 'metrics.json', metrics)
    write(marker, metrics)
    print(f'AMROD PASCAL-C fixed student AP50: {ap:.6f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('adapt', 'predict', 'score', 'preflight'))
    parser.add_argument('--corruption', choices=CORRUPTIONS, required=True)
    parser.add_argument('--seed', choices=SEEDS, type=int, required=True)
    parser.add_argument('--severity', choices=(1, 3, 5), type=int, required=True)
    args = parser.parse_args()
    configs, directory, images, categories, root, scope = setup_cell(DATASET, args.corruption, args.severity, args.seed)
    if args.mode in ('adapt', 'predict'):
        amrod_paths()
    if args.mode == 'adapt':
        adapt(configs['adapt'], directory, images, root / 'adapt', scope)
    elif args.mode == 'predict':
        predict(configs['student'], directory, images, categories, root, scope)
    elif args.mode == 'score':
        _, _, output, complete = open_prediction(root, scope, PREDICTIONS)
        if not complete:
            raise FileNotFoundError('AMROD fixed-student predictions have not completed')
        stfar_paths()
        score_voc(directory, images, categories, output, scope)
    else:
        print(f'Verified {len(images)} ordered PASCAL-C inputs for seed {args.seed}')


if __name__ == '__main__':
    main()
