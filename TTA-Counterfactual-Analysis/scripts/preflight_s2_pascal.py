"""Check archived PASCAL-C Table 2 inputs with the native VOC endpoint loader."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from s1_checkpoint import atomic_write


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
HISTORY = study_root(ROOT)
VOC = HISTORY / 'data/pascal/VOCdevkit/VOC2007'
CONFIG = HISTORY / 'STFAR/configs/tta/res50_voc_stfar.py'
SPLIT_SHA256 = '46f3424f5769b4b9032673364380b6652346ab4d2fa66390cb75adf9d0f95afa'
CORRUPTIONS = ('gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur',
               'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast', 'elastic_transform', 'pixelate',
               'jpeg_compression')
PNG_HEADER = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
PNG_END = b'\x00\x00\x00\x00IEND\xaeB\x60\x82'


def image_dimensions(path):
    with path.open('rb') as stream:
        header = stream.read(24)
        stream.seek(-len(PNG_END), 2)
        end = stream.read()
    if header[:16] != PNG_HEADER or len(header) != 24 or end != PNG_END:
        raise ValueError(f'Invalid PNG header or end marker: {path}')
    return struct.unpack('>II', header[16:24])


def inspect(corruptions, severity):
    sys.path[:0] = [str(HISTORY / folder) for folder in ('STFAR/thirdparty/mmdetection', 'STFAR', 'scripts')]
    from mmcv import Config
    from mmdet.datasets import build_dataset
    import pascal_corruption_dataset  # Registers the archived dataset.

    split = VOC / 'ImageSets/Main/test.txt'
    split_hash = sha256(split.read_bytes()).hexdigest()
    ids = split.read_text(encoding='utf-8-sig').split()
    if split_hash != SPLIT_SHA256 or len(ids) != 4952 or len(set(ids)) != 4952:
        raise ValueError('Official VOC2007 split fingerprint or membership mismatch')
    cfg = Config.fromfile(str(CONFIG))
    if cfg.runner.max_epochs != 1 or cfg.model.roi_head.bbox_head.num_classes != 20:
        raise ValueError('Archived STFAR endpoint training config mismatch')
    cells = []
    ground_truth = None
    for corruption in corruptions:
        images = HISTORY / f'data/pascal_c/severity_{severity}/{corruption}'
        data = build_dataset(dict(type='PascalCorruptionDataset', ann_file=str(split), img_prefix=str(VOC),
                                  img_subdir=str(images), ann_subdir='Annotations', pipeline=cfg.test_pipeline,
                                  test_mode=True, filter_empty_gt=False))
        if [row['id'] for row in data.data_infos] != ids or data.year != 2007 or len(data.CLASSES) != 20:
            raise ValueError(f'Native VOC2007 loader has unexpected scope for {corruption}')
        for row in data.data_infos:
            if image_dimensions(Path(row['filename'])) != (row['width'], row['height']):
                raise ValueError(f'PNG geometry differs from VOC annotation: {row["id"]}')
        if ground_truth is None:
            annotations = [data.get_ann_info(index) for index in range(len(data))]
            ground_truth = dict(evaluated_boxes=sum(len(ann['bboxes']) for ann in annotations),
                                difficult_boxes=sum(len(ann['bboxes_ignore']) for ann in annotations))
        cells.append(dict(corruption=corruption, severity=severity, images=len(data), geometry_verified=len(data)))
    return dict(status='verified_cpu_endpoint_inputs', dataset='PASCAL-C', split_sha256=split_hash,
                config_sha256=sha256(CONFIG.read_bytes()).hexdigest(), metric='VOC2007 11-point AP50',
                classes=list(data.CLASSES), annotations=ground_truth, cells=cells)


def merge_receipt(previous, current):
    metadata = {key: value for key, value in current.items() if key != 'cells'}
    if {key: value for key, value in previous.items() if key != 'cells'} != metadata:
        raise ValueError('New PASCAL-C cell has different VOC2007 label or evaluator evidence')
    severities = {item['severity'] for record in (previous, current) for item in record['cells']}
    if len(severities) != 1:
        raise ValueError('A PASCAL-C input receipt must cover a single severity')
    cells = {item['corruption']: item for item in previous['cells']}
    for item in current['cells']:
        key = item['corruption']
        if key in cells and cells[key] != item:
            raise ValueError(f'New PASCAL-C evidence disagrees with the existing {key} cell')
        cells[key] = item
    return dict(metadata, cells=list(cells.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corruption', nargs='+', choices=CORRUPTIONS, required=True)
    parser.add_argument('--severity', type=int, choices=(1, 3, 5), required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.corruption, args.severity)
    newly_checked = len(result['cells'])
    if args.receipt.is_file():
        result = merge_receipt(json.loads(args.receipt.read_bytes()), result)
    atomic_write(args.receipt, json.dumps(result, indent=2).encode())
    print(f'Validated {newly_checked} complete cells against original VOC2007 labels; {len(result["cells"])} in receipt')


if __name__ == '__main__':
    main()
