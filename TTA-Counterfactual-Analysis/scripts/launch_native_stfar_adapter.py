"""Run an archived STFAR PASCAL-C, ExDark, or Clipart stream from an extracted bundle."""

import argparse
import json
from pathlib import Path

from launch_native_dawn import BUNDLE, SEEDS, run_native, verify_inputs
from s1_checkpoint import remap_dawn


def verified_libraries(study, condition, inputs):
    scope = inputs['adapter_conditions'][condition]
    files = {**inputs['files'], **inputs[scope['weights']], **scope['files']}
    libraries = verify_inputs(study, files, inputs['import_roots'])

    protocol = json.loads((study / f'configs/formal50_{condition}_adapter.json').read_bytes())
    metadata = json.loads((study / protocol['ann']).read_bytes())
    images = {row['id']: Path(row['file_name']) for row in remap_dawn(metadata['images'], study)}
    stream, probe = protocol['stream_image_ids'], protocol['probe_image_ids']
    positions = protocol['sample_update_indices_one_based']
    if (len(stream) != len(set(stream)) or len(stream) != scope['stream_images']
            or len(probe) != len(set(probe)) or len(probe) != scope['probe_images']
            or set(stream) & set(probe) or set(stream) | set(probe) != set(images)
            or len(images) != len(metadata['images'])
            or positions != sorted(set(positions)) or len(positions) != 50
            or not all(1 <= position <= scope['packets'] for position in positions)
            or any(not path.is_file() for path in images.values())):
        raise ValueError('Native adaptation or held-out probe inputs differ from the archived plan')
    return libraries


def main():
    inputs = json.loads((BUNDLE / 'native-inputs.json').read_bytes())['stfar']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=inputs['adapter_conditions'], required=True)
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
    libraries = verified_libraries(study, args.condition, inputs)
    command = ['--seed', str(args.seed)]
    if args.preflight:
        command.append('--check-input')
    return run_native(study, output, libraries, f'formal50_stfar_{args.condition}.py',
                      command, cpu=args.preflight)


if __name__ == '__main__':
    raise SystemExit(main())
