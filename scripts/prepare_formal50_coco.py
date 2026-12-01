"""Reconstruct historical STFAR COCO-C split files from local annotations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stage_study import vector_hash
from study_paths import REPOSITORY


def write_local(path, payload):
    if path.is_file():
        if path.read_bytes() != payload:
            raise FileExistsError(f'Existing protocol has different bytes: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def prepare(annotation, output):
    native = REPOSITORY / 'configs/native'
    templates = json.loads((native / 'stfar_coco_historical_templates.json').read_bytes())
    fingerprints = json.loads((REPOSITORY / 'configs/partitions.json').read_bytes())
    expected = {row['condition']: row for row in fingerprints['methods_and_conditions'] if row['method'] == 'stfar'}
    ids = [row['id'] for row in json.loads(annotation.read_bytes())['images']]
    probe = sorted(ids, key=lambda value: sha256(f'20261009:probe:{value}'.encode()).hexdigest())[:500]
    held_out = set(probe)
    stream = [value for value in ids if value not in held_out]
    for corruption, template in templates.items():
        split = expected[f'coco_{corruption}_s5']
        if (len(set(ids)) != 5000 or len(ids) != 5000 or vector_hash(probe) != split['probe_ids_sha256']
                or vector_hash(stream) != split['adaptation_ids_sha256']
                or template['sample_update_indices_one_based'] != split['positions']):
            raise ValueError('Local COCO-C annotation ordering differs from the recorded partition')
        protocol = dict(template, probe_image_ids=probe, stream_image_ids=stream)
        # Preserve the recorded Windows JSON bytes on every platform.
        payload = json.dumps(protocol, indent=2).replace('\n', '\r\n').encode()
        write_local(output / f'formal50_stfar_coco_{corruption}.json', payload)
    replica = 'stfar_counterfactual_replication.json'
    write_local(output / replica, (native / replica).read_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotation', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.annotation, args.output)
