"""Run the archived AMROD COCO-C endpoint with resumable adaptation."""

import argparse

from amrod_s2_endpoint_runtime import (
    adapt, open_prediction, prediction_receipt, setup_cell, student_detections,
)
from evaluate_stfar_s2_coco import score, write
from prepare_amrod_s2_synthetic import CORRUPTIONS, HISTORY, SEEDS, native_paths


DATASET = 'COCO-C'


def setup(corruption, seed, severity=5):
    return setup_cell(DATASET, corruption, severity, seed)


def predict(config, directory, images, categories, root, scope):
    weight, weight_hash, output, complete = open_prediction(root, scope, 'predictions.json')
    if complete:
        print('Preserved completed AMROD fixed-student predictions')
        return
    predictions = []
    for image_id, detected in student_detections(config, directory, images, weight, output, scope):
        for box, confidence, label in zip(detected.pred_boxes.tensor.tolist(), detected.scores.tolist(),
                                          detected.pred_classes.tolist()):
            x1, y1, x2, y2 = box
            predictions.append(dict(image_id=image_id, category_id=categories[label],
                                    bbox=[x1, y1, x2 - x1, y2 - y1], score=confidence))
    path = output / 'predictions.json'
    write(path, predictions)
    prediction_receipt(output, scope, weight_hash, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('adapt', 'predict', 'score', 'preflight'))
    parser.add_argument('--corruption', choices=CORRUPTIONS, required=True)
    parser.add_argument('--seed', choices=SEEDS, type=int, required=True)
    parser.add_argument('--severity', type=int, choices=(1, 3, 5), default=5)
    args = parser.parse_args()
    configs, directory, images, categories, root, scope = setup(args.corruption, args.seed, args.severity)
    if args.mode in ('adapt', 'predict'):
        native_paths()
    if args.mode == 'adapt':
        adapt(configs['adapt'], directory, images, root / 'adapt', scope, categories)
    elif args.mode == 'predict':
        predict(configs['student'], directory, images, categories, root, scope)
    elif args.mode == 'score':
        _, _, output, complete = open_prediction(root, scope, 'predictions.json')
        if not complete:
            raise FileNotFoundError('AMROD fixed-student predictions have not completed')
        score(HISTORY / f'data/coco_c/severity_{args.severity}/instances_val2017.json', output, scope)
    else:
        print(f'Verified {len(images)} ordered COCO-C S{args.severity} inputs for seed {args.seed}')


if __name__ == '__main__':
    main()
