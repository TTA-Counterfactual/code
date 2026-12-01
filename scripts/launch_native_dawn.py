"""Run a packaged DAWN Sand entrypoint against a separately provided native study tree."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from s1_checkpoint import remap_dawn


BUNDLE = Path(__file__).resolve().parents[1]
SEEDS = (20261012, 20261013, 20261014)


def file_digest(path):
    checksum = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def verify_inputs(study, files, import_roots):
    for path, checksum in files.items():
        if file_digest(study / path) != checksum:
            raise ValueError(f'Native input checksum differs: {path}')
    libraries = [study / name for name in import_roots]
    if any(not path.is_dir() for path in libraries):
        raise FileNotFoundError('A pinned native import directory is missing')
    return libraries


def preflight(study, method):
    manifest = json.loads((BUNDLE / 'native-inputs.json').read_bytes())
    native = manifest[method]
    files = {**manifest['common'], **native['files'], **native.get('coco_weights', {}),
             **native.get('dawn_files', {})}
    libraries = verify_inputs(study, files, native['import_roots'])
    protocol = json.loads((study / 'configs/formal50_dawn_sand_adapter.json').read_bytes())
    metadata = json.loads((study / 'data/dawn/prepared/instances_test.json').read_bytes())
    images = {x['id']: x for x in remap_dawn(metadata['images'], study)}
    stream, probe = protocol['stream_image_ids'], protocol['probe_image_ids']
    if (len(set(stream)) != 259 or len(set(probe)) != 64 or set(stream) & set(probe)
            or any(not Path(images[x]['file_name']).is_file() for x in stream + probe)):
        raise ValueError('The DAWN adaptation or probe images differ from the pinned split')
    return libraries


def run_native(study, output, libraries, entry, args, cpu=False):
    environment = os.environ.copy()
    environment.update(TTA_S1_INPUT=str(study), TTA_S1_OUTPUT=str(output),
                       PYTHONPATH=os.pathsep.join(map(str, (BUNDLE / 'scripts', *libraries))),
                       PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    if cpu:
        environment.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command = [sys.executable, '-u', str(BUNDLE / 'runners' / entry), *args]
    return subprocess.run(command, cwd=BUNDLE, env=environment, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('amrod', 'stfar'), required=True)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    study, output = args.study_root.resolve(), args.output.resolve()
    if output == study or study in output.parents:
        raise ValueError('Output must be outside the native input tree')
    if args.method == 'stfar' and not args.preflight and output.exists() and any(output.iterdir()):
        raise ValueError('The verified STFAR launch requires a fresh output directory')
    libraries = preflight(study, args.method)
    entry = f'formal50_{args.method}_dawn_sand.py'
    command = ['--help'] if args.preflight else ['--seed', str(args.seed)]
    code = run_native(study, output, libraries, entry, command, cpu=args.preflight)
    if args.preflight and code == 0:
        print(f'{args.method}: external checksums, held-out inputs and native imports verified', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
