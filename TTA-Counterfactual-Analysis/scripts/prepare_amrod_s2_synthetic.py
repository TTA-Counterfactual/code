"""Prepare label-free native AMROD mappers for Table 2 synthetic endpoints."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

from preflight_s2_pascal import HISTORY, ROOT, SPLIT_SHA256, VOC
from prepare_stfar_s2_coco import receipt_path as coco_input_receipt
from prepare_stfar_s2_pascal import CORRUPTIONS, SEEDS, WORK, digest
from s1_checkpoint import atomic_write
from s2_endpoint_layout import stem


COCO_WEIGHT = HISTORY / 'checkpoints/amrod_coco_r50_fpn_1x.pkl'
COCO_WEIGHT_SHA = 'b6def88fe428c339d60e718c0e9b4d821580df6a92e02435ef439fea8a3a2395'
VOC_WEIGHT = HISTORY / 'checkpoints/amrod_voc_from_official_stfar_student.pth'
VOC_PARITY = HISTORY / 'results/source_conversion/voc_gpu_parity/SUCCESS.json'
PARITY_SHA = '0cc51d5e2bbd1c1dc39b9fe30326671c14962e4bfca90c583bf76fceee41b5f0'
OBSERVATION = HISTORY / 'scripts/observe_amrod_pseudo_labels.py'
OBSERVER_SHA = 'b0cd996205527fe3805e2a479d575e318f41d67579ab26e4656d883856a808fb'
COCO_CFG = HISTORY / 'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'
VOC_CFG = HISTORY / 'configs/amrod_voc_converted_source.yaml'


def receipt_path(dataset, corruption, severity, seed):
    return WORK / 'inputs/amrod_synthetic' / f'{stem(dataset, corruption, severity, seed)}.json'


def config_path(dataset, corruption, severity, seed, role):
    return WORK / 'configs' / f'{stem(dataset, corruption, severity, seed)}_{role}.yaml'


def native_paths():
    sys.path[:0] = [str(HISTORY / folder) for folder in ('AMROD/detectron2', 'scripts')]
    os.environ['DETECTRON2_DATASETS'] = str(HISTORY / 'data')


def certified_sources(dataset):
    if dataset == 'COCO-C':
        weight_hash = digest(COCO_WEIGHT)
        if weight_hash != COCO_WEIGHT_SHA:
            raise ValueError('AMROD COCO source weight differs from the archived source')
        return weight_hash, None
    parity = json.loads(VOC_PARITY.read_bytes())
    if (digest(VOC_PARITY) != PARITY_SHA or parity['status'] != 'succeeded' or parity['images'] != 32
            or parity['coverage'] != 1.0 or not parity['same20_classes'] or not parity['same_resized_RGB_pixels_via_cv2']
            or parity['reference_detections'] != parity['matched_IoU99'] or parity['matched_IoU99'] != 119):
        raise ValueError('Archived AMROD VOC conversion parity evidence did not verify')
    return digest(VOC_WEIGHT), PARITY_SHA


def verified_cell(dataset, corruption, severity):
    prefix = dataset.lower().replace('-', '_')
    images = HISTORY / f'data/{prefix}/severity_{severity}/{corruption}'
    if dataset == 'COCO-C':
        label_file = images.parent / 'instances_val2017.json'
        receipt = json.loads(coco_input_receipt(corruption, severity, SEEDS[0]).read_bytes())
        label_hash = digest(label_file)
        if (receipt['status'] != 'stfar_coco_cpu_preflight_verified' or receipt['annotation_sha256'] != label_hash
                or receipt['images'] != 5000 or receipt['corruption'] != corruption or receipt['severity'] != severity):
            raise ValueError('COCO-C image geometry and annotation evidence is unavailable')
        data = json.loads(label_file.read_bytes())
        return images, data['images'], [row['id'] for row in data['categories']], label_hash
    label_file = VOC / 'ImageSets/Main/test.txt'
    label_hash = digest(label_file)
    receipt = json.loads((ROOT / f'audit/s2_synthetic_inputs/pascal_s{severity}_cpu_preflight.json').read_bytes())
    if (receipt['status'] != 'verified_cpu_endpoint_inputs' or label_hash != SPLIT_SHA256
            or receipt['split_sha256'] != label_hash or len(receipt['classes']) != 20
            or not any(row['corruption'] == corruption and row['severity'] == severity
                       and row['geometry_verified'] == row['images'] == 4952 for row in receipt['cells'])):
        raise ValueError('PASCAL-C image geometry and VOC evaluation evidence is unavailable')
    ids = label_file.read_text(encoding='utf-8-sig').split()
    return images, ids, receipt['classes'], label_hash


def mapper_row(dataset, directory, image):
    if dataset == 'COCO-C':
        return dict(file_name=str(directory / image['file_name']), height=image['height'],
                    width=image['width'], image_id=image['id'])
    xml = ET.parse(VOC / 'Annotations' / f'{image}.xml').getroot()
    return dict(file_name=str(directory / f'{image}.png'), height=int(xml.findtext('size/height')),
                width=int(xml.findtext('size/width')), image_id=image)


def configure(dataset, role, output):
    from detectron2.config import get_cfg

    cfg = get_cfg()
    cfg.merge_from_file(str(COCO_CFG if dataset == 'COCO-C' else VOC_CFG))
    if dataset == 'COCO-C':
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 80
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = .001
        cfg.TEST.DETECTIONS_PER_IMAGE = 100
        cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST = 800, 1333
        cfg.MODEL.WEIGHTS = str(COCO_WEIGHT)
    else:
        if (cfg.MODEL.ROI_HEADS.NUM_CLASSES != 20 or cfg.INPUT.FORMAT != 'RGB'
                or cfg.INPUT.MIN_SIZE_TEST != 600 or cfg.INPUT.MAX_SIZE_TEST != 1000
                or Path(cfg.MODEL.WEIGHTS).name != VOC_WEIGHT.name):
            raise ValueError('The original AMROD VOC source configuration changed')
        cfg.MODEL.WEIGHTS = str(VOC_WEIGHT)
    cfg.DATASETS.TEST = ('fog',)
    cfg.MODEL.META_ARCHITECTURE = 'AMROD' if role == 'adapt' else 'GeneralizedRCNN'
    cfg.OUTPUT_DIR = str(output / 'unused_checkpoint_lookup')
    cfg.freeze()
    return cfg


def build_mapper(dataset, cfg):
    from detectron2.data import DatasetMapper, transforms as T

    mapper = DatasetMapper(cfg, is_train=False)
    if dataset == 'PASCAL-C':
        from run_amrod_voc_dataset import Cv2ShortestEdge

        mapper.augmentations = T.AugmentationList([Cv2ShortestEdge(cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST)])
    return mapper


def prepare(dataset, corruptions, severity):
    import numpy as np
    import torch

    weight_hash, parity_hash = certified_sources(dataset)
    uses_observer = dataset == 'COCO-C' and severity in (1, 3)
    if uses_observer and digest(OBSERVATION) != OBSERVER_SHA:
        raise ValueError('The historical COCO-C pseudo-target observer changed')
    for corruption in corruptions:
        directory, ordered, categories, label_hash = verified_cell(dataset, corruption, severity)
        expected = 5000 if dataset == 'COCO-C' else 4952
        if len(ordered) != expected or len(categories) != (80 if dataset == 'COCO-C' else 20):
            raise ValueError('Image or class count differs from the archived cell')
        first = mapper_row(dataset, directory, ordered[0])
        for seed in SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            run = stem(dataset, corruption, severity, seed)
            adaptation = WORK / 'results/amrod_synthetic' / run / 'adapt'
            student = WORK / 'results/amrod_synthetic' / run / 'student'
            payloads = {}
            for role, output in (('adapt', adaptation), ('student', student)):
                cfg = configure(dataset, role, output)
                encoded = cfg.dump().encode('utf-8')
                payloads[role] = encoded
                mapped = build_mapper(dataset, cfg)(first)
                if (set(mapped) != {*first, 'image', 'image_strong'}
                        or any(mapped[key] != value for key, value in first.items())
                        or any(mapped[key].device.type != 'cpu' or mapped[key].shape[0] != 3
                               for key in ('image', 'image_strong'))
                        or torch.cuda.is_initialized()):
                    raise ValueError('The archived AMROD mapper did not return a label-free CPU image')
            for role, encoded in payloads.items():
                target = config_path(dataset, corruption, severity, seed, role)
                if target.is_file() and target.read_bytes() != encoded:
                    raise ValueError(f'A different AMROD configuration already exists: {target}')
                atomic_write(target, encoded)
            receipt = dict(status='amrod_synthetic_cpu_preflight_verified', dataset=dataset, method='AMROD',
                           corruption=corruption, severity=severity, seed=seed, images=expected, categories=categories,
                           label_sha256=label_hash, source_weight_sha256=weight_hash, source_parity_sha256=parity_hash,
                           observer_sha256=OBSERVER_SHA if uses_observer else None,
                           first_packet_labels_absent=True,
                           config_sha256={role: sha256(value).hexdigest() for role, value in payloads.items()})
            marker = receipt_path(dataset, corruption, severity, seed)
            marker.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(marker, json.dumps(receipt, indent=2).encode('utf-8'))
            print(f'{dataset} {corruption} S{severity} seed {seed}: {expected} images; native CPU mapper verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('COCO-C', 'PASCAL-C'))
    parser.add_argument('--corruption', nargs='+', choices=CORRUPTIONS, required=True)
    parser.add_argument('--severity', choices=(1, 3, 5), type=int, required=True)
    args = parser.parse_args()
    native_paths()
    prepare(args.dataset, args.corruption, args.severity)
