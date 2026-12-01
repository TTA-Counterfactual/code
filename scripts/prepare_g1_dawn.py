"""Freeze the DAWN Sand Oracle pilot using the already accepted B2 split."""

from hashlib import sha256
import json
from pathlib import Path

from historical_prediction_inputs import HISTORY, ROOT
from s1_checkpoint import atomic_write, remap_dawn


B2 = ROOT / 'experiments/B2/amrod_dawn_sand'
G1 = ROOT / 'experiments/G1/dawn_amrod'


def read(path):
    return json.loads(path.read_bytes())


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')


def freeze(path, data):
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f'Frozen Oracle input changed: {path.name}')
    else:
        atomic_write(path, data)
    return sha256(data).hexdigest()


def prepare():
    split_path = B2 / 'manifest.json'
    split = read(split_path)
    native = read(B2 / 'SUCCESS.json')
    source = read(B2 / 'source_endpoint.json')
    stream, decision, endpoint = (split[key] for key in ('stream_ids', 'probe_64_groups', 'endpoint_ids'))
    pool = [set(ids) for ids in (stream, decision, endpoint)]
    steps = split['candidate_steps']
    if (split['seed'] != 20261009 or [len(ids) for ids in pool] != [155, 67, 67]
            or sum(len(ids) for ids in (stream, decision, endpoint)) != 289
            or pool[0] & pool[1] or pool[0] & pool[2] or pool[1] & pool[2]
            or not pool[1] <= set(split['probe_96_groups'])
            or steps != native['candidate_steps'] or len(steps) != 6
            or native['completed_steps'] != len(stream) or native['endpoint_images'] != len(endpoint)
            or source['images'] != len(endpoint)):
        raise ValueError('Accepted B2 split or the matched controls do not have the planned scope')

    annotation_path = HISTORY / 'data/dawn/prepared/instances_test.json'
    annotation = read(annotation_path)
    categories = read(annotation_path.with_name('AUDIT.json'))['evaluation_category_ids']
    lookup = {row['id']: row for row in remap_dawn(annotation['images'], HISTORY)}

    def metadata(ids):
        rows = []
        for image_id in ids:
            row = lookup[image_id]
            path = Path(row['file_name']).resolve()
            if row['subset'] != 'sand' or not path.is_file():
                raise ValueError(f'Missing DAWN Sand input {image_id}')
            rows.append(dict(id=image_id, height=row['height'], width=row['width'],
                             file_name=path.relative_to(HISTORY.resolve()).as_posix()))
        return rows

    def ground_truth(ids):
        selected = set(ids)
        labels = [row for row in annotation['annotations'] if row['image_id'] in selected]
        if not labels or len({row['id'] for row in labels}) != len(labels):
            raise ValueError('Invalid Oracle probe annotation set')
        return dict(info=annotation.get('info', {}), images=metadata(ids), annotations=labels,
                    categories=annotation['categories'])

    G1.mkdir(parents=True, exist_ok=True)
    payloads = {
        'adaptation_images.json': metadata(stream),
        'decision_probe_gt.json': ground_truth(decision),
        'endpoint_images.json': metadata(endpoint),
        'endpoint_gt.json': ground_truth(endpoint),
        'controls.json': dict(source_ap5095_pp=source['ap95_pp'], native_ap5095_pp=native['final_ap95_pp'],
                              source_receipt_sha256=sha256((B2/'source_endpoint.json').read_bytes()).hexdigest(),
                              native_receipt_sha256=sha256((B2/'SUCCESS.json').read_bytes()).hexdigest()),
    }
    signatures = {name: freeze(G1 / name, encoded(value)) for name, value in payloads.items()}
    protocol = dict(status='oracle_pilot_frozen', dataset='dawn_sand', method='amrod', seed=split['seed'],
                    adaptation_images=len(stream), decision_probe_images=len(decision), endpoint_images=len(endpoint),
                    candidate_steps=steps, evaluation_category_ids=categories,
                    split_sha256=sha256(split_path.read_bytes()).hexdigest(),
                    original_annotation_sha256=sha256(annotation_path.read_bytes()).hexdigest(),
                    b2_config_sha256=sha256((B2 / 'config.yaml').read_bytes()).hexdigest(), inputs_sha256=signatures,
                    selection_rule='Commit Update only when both Update evaluations exceed Skip and their immediate '
                                   'effect exceeds the RepeatUpdate discrepancy. Otherwise commit Skip. Between '
                                   'candidates, use the native monitor from the Oracle policy state.')
    freeze(G1 / 'protocol.json', encoded(protocol))
    print('Oracle pilot frozen: 155 adaptation, 67 decision, 67 final evaluation images and six interventions')


if __name__ == '__main__':
    prepare()
