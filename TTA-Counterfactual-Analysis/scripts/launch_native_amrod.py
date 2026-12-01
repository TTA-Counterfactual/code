"""Run a packaged AMROD stream against a separately provided native input tree."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from launch_native_dawn import BUNDLE, SEEDS, run_native, verify_inputs
from s1_checkpoint import remap_dawn


def read_json(path):
    return json.loads(path.read_bytes())


def selected_split(images, study, scope):
    if scope.get('corruption'):
        ordered = sorted(images, key=lambda row: sha256(f"20261009:probe:{row['id']}".encode()).hexdigest())
        probes = [row['id'] for row in ordered[:500]]
        probe_set = set(probes)
        stream = [row['id'] for row in images if row['id'] not in probe_set]
        points = [int((i + .5) * len(stream) / 50) for i in range(50)]
        directory = study / 'data/coco_c/severity_5' / scope['corruption']
        paths = {row['id']: directory / row['file_name'] for row in images}
    else:
        split = read_json(study / scope['split'])
        stream, probes, points = (split[key] for key in ('stream_image_ids', 'probe_image_ids', 'amrod_points'))
        paths = {row['id']: Path(row['file_name']) for row in remap_dawn(images, study)}
    return stream, probes, points, paths


def preflight(study, scope, native):
    asset_name = scope['assets']
    files = {**native['files'], **native[asset_name], **scope['files']}
    # VOC runs use their converted weight and config rather than COCO assets.
    if asset_name == 'voc_files':
        for path in ('checkpoints/amrod_coco_r50_fpn_1x.pkl', 'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'):
            files.pop(path)
    libraries = verify_inputs(study, files, native['import_roots'])
    annotated = read_json(study / scope['annotations'])
    archived = read_json(study / scope['reference_manifest'])
    stream, probes, points, paths = selected_split(annotated['images'], study, scope)
    if (len(stream) != scope['stream_images'] or len(set(stream)) != len(stream)
            or len(probes) != scope['probe_images'] or len(set(probes)) != len(probes)
            or set(stream) & set(probes) or sorted(set(points)) != points or len(points) != 50
            or not 1 <= points[0] <= points[-1] <= len(stream)
            or any(image not in paths or not paths[image].is_file() for image in stream + probes)):
        raise ValueError('The ordered adaptation, probe or event inputs are incomplete')
    if (stream, probes, points) != tuple(archived[key] for key in
                                        ('stream_image_ids', 'probe_image_ids', 'sample_update_indices_one_based')):
        raise ValueError('The input split or event schedule differs from the archived native manifest')
    return libraries


def main():
    manifest = read_json(BUNDLE / 'native-inputs.json')['amrod']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=manifest['conditions'], required=True)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    study, output = args.study_root.resolve(), args.output.resolve()
    if output == study or study in output.parents:
        raise ValueError('Output must be outside the native input tree')
    scope = manifest['conditions'][args.condition]
    libraries = preflight(study, scope, manifest)
    command = ['--help'] if args.preflight else ['--seed', str(args.seed)]
    if scope.get('corruption') and not args.preflight:
        command += ['--corruption', scope['corruption']]
    code = run_native(study, output, libraries, scope['entry'], command, cpu=args.preflight)
    if args.preflight and code == 0:
        print(f"{args.condition}: pinned inputs, ordered split, 50 event positions and native imports verified", flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
