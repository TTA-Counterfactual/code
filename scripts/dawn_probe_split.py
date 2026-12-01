"""Rebuild the DAWN Sand larger-probe split from local prepared inputs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image

from s1_checkpoint import atomic_write, remap_dawn


SEED = 20261009
POSITIONS = (.1, .25, .4, .6, .75, .9)


def partition(annotation, image_root):
    image_root = image_root.resolve()
    images = {}
    groups = defaultdict(list)
    rows = remap_dawn([row for row in annotation['images'] if row['subset'] == 'sand'], image_root)
    for row in rows:
        path = Path(row['file_name']).resolve()
        path.relative_to(image_root)
        with Image.open(path) as file:
            rgb = file.convert('RGB')
            identity = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        groups[identity].append(row['id'])
        images[row['id']] = row
    if len(rows) != 323 or len(images) != 323 or len(groups) != 314:
        raise ValueError('DAWN Sand requires 323 records in 314 distinct decoded-image groups')

    ordered = sorted(groups, key=lambda key: hashlib.sha256(('revision:B2:dawn-sand:' + key).encode()).hexdigest())
    small, added, endpoint, stream = [
        [image for key in ordered[lower:upper] for image in sorted(groups[key])]
        for lower, upper in ((0, 64), (64, 96), (96, 160), (160, len(ordered)))
    ]
    stream.sort()
    config = dict(seed=SEED, dataset='dawn_sand', probe_64_groups=small, probe_96_groups=small + added,
                  endpoint_ids=endpoint, stream_ids=stream, candidate_steps=[int(len(stream) * p) for p in POSITIONS],
                  partition_rule='Whole decoded RGB groups, ranked by salted SHA-256 before evaluation. Counts in probe names denote groups.')
    return images, config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotation', type=Path)
    parser.add_argument('image_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    _, manifest = partition(json.loads(args.annotation.read_bytes()), args.image_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, json.dumps(manifest, indent=2).encode('utf-8'))
