"""Run an archived STFAR COCO-C severity-5 stream from an extracted bundle."""

import argparse
import json
from pathlib import Path

from launch_native_dawn import BUNDLE, SEEDS, run_native, verify_inputs


CORRUPTIONS = ('fog', 'gaussian_noise')
DATA = Path('data/coco_c/severity_5')


def verified_libraries(study, corruption):
    inputs = json.loads((BUNDLE / 'native-inputs.json').read_bytes())['stfar']
    files = {**inputs['files'], **inputs['coco_weights'], **inputs['coco_common'],
             **inputs['coco_conditions'][corruption]}
    libraries = verify_inputs(study, files, inputs['import_roots'])
    archive = study / 'results/update_utility_formal50' / f'stfar_coco_{corruption}_s5_seed20261009/manifest.json'
    protocol = json.loads(archive.read_bytes())
    metadata = json.loads((study / DATA / 'instances_val2017.json').read_bytes())
    images = {row['id']: row['file_name'] for row in metadata['images']}
    stream, probe = protocol['stream_image_ids'], protocol['probe_image_ids']
    positions = protocol['sample_update_indices_one_based']
    if (len(stream) != 4500 or len(probe) != 500 or set(stream) & set(probe)
            or len(images) != 5000 or set(stream) | set(probe) != set(images)
            or positions != sorted(set(positions)) or len(positions) != 50
            or not all(1 <= position <= 2250 for position in positions)
            or any(Path(name).name != name or not (study / DATA / corruption / name).is_file()
                   for name in images.values())):
        raise ValueError('COCO-C native adaptation inputs or held-out probe differ from the archived plan')
    return libraries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corruption', choices=CORRUPTIONS, required=True)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', choices=SEEDS, required=True, type=int)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    study, output = args.study_root.resolve(), args.output.resolve()
    if output == study or study in output.parents:
        raise ValueError('Output must be outside the native input tree')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a separate empty directory for each STFAR run or CPU preflight')
    libraries = verified_libraries(study, args.corruption)
    command = ['--seed', str(args.seed)]
    if args.preflight:
        command.append('--check-input')
    return run_native(study, output, libraries, f'formal50_stfar_coco_{args.corruption}.py',
                      command, cpu=args.preflight)


if __name__ == '__main__':
    raise SystemExit(main())
