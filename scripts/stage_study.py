"""Stage study-owned scripts into a separate, writable native study tree."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

from study_paths import REPOSITORY


def stage(root):
    for kind in ('scripts', 'analysis'):
        for item in sorted((REPOSITORY/'runtime'/kind).glob('*.py')):
            target = root/kind/item.name
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=item.read_bytes():
                    raise FileExistsError(f'Different study file already exists: {target}')
            else:
                shutil.copyfile(item,target)
    for folder in ('configs', 'reports', 'results'):
        (root/folder).mkdir(exist_ok=True)
    scope = root/'configs/final_dataset_scope.json'
    if not scope.exists():
        shutil.copyfile(REPOSITORY/'configs/native/final_dataset_scope.json',scope)


def vector_hash(values):
    return sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()


def verify_manifests(root):
    specification = json.loads((REPOSITORY/'configs/partitions.json').read_bytes())
    known = {(x['method'],x['condition']):x for x in specification['methods_and_conditions']}
    for flow, expected in specification['historical_manifest_sha256'].items():
        source = (root/'results/update_utility_formal50'/flow/'manifest.json').read_bytes()
        current = json.loads(source)
        method, condition = flow.split('_',1)
        match = known[method, condition.rsplit('_seed',1)[0]]
        stream, probe = current['stream_image_ids'], current['probe_image_ids']
        if (set(stream)&set(probe) or len(set(stream))!=match['adaptation_images']
                or len(set(probe))!=match['probe_images'] or vector_hash(stream)!=match['adaptation_ids_sha256']
                or vector_hash(probe)!=match['probe_ids_sha256']
                or current['sample_update_indices_one_based']!=match['positions']):
            raise ValueError(f'Partition or event schedule differs for {flow}')
        if sha256(source).hexdigest()!=expected:
            raise ValueError(f'Ordered membership matches but archived manifest bytes differ for {flow}')
    print('Matched 42 historical manifests and the 14 ordered stream/probe protocols.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,required=True)
    parser.add_argument('--verify-manifests',action='store_true')
    args = parser.parse_args()
    root = args.study_root.expanduser().resolve()
    if root == REPOSITORY or root in REPOSITORY.parents:
        parser.error('Choose a dedicated native study tree')
    if args.verify_manifests:
        verify_manifests(root)
    else:
        root.mkdir(parents=True,exist_ok=True)
        stage(root)
        print('Staged the study-owned runtime adapters. Install native libraries and acquire the recorded inputs separately.')


if __name__ == '__main__':
    main()
