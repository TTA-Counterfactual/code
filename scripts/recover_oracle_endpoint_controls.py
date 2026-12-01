"""Fill the missing AP50 controls using the accepted B2 checkpoint and split."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
import os
import random
import sys

from run_g1_amrod_dawn import B2, G1, HISTORY, encoded, inputs, locked, read
from s1_checkpoint import atomic_write, validate_local_runtime


OUTPUT = G1 / 'control_predictions'
CHECKPOINT = B2 / 'latest_state.pt'
ROLES = ('source', 'native', 'oracle')


def verify_source():
    protocol = read(G1 / 'protocol.json')
    plan_hash = sha256((G1 / 'protocol.json').read_bytes()).hexdigest()
    prediction = (OUTPUT / 'source.json').read_bytes()
    annotation = locked('endpoint_gt.json', protocol, G1)
    ids = sorted(row['id'] for row in annotation['images'])
    if len(ids) != protocol['endpoint_images'] or len(set(ids)) != len(ids):
        raise ValueError('Fixed Source endpoint image identities differ from the protocol')
    metrics = endpoint_metrics(annotation, json.loads(prediction), ids, protocol['evaluation_category_ids'])
    if metrics['AP50_95'] != read(G1 / 'endpoint_comparison.json')['source_ap5095_pp']:
        raise ValueError('Fixed Source does not reproduce the accepted AP50:95')
    atomic_write(OUTPUT / 'source_verified.json', encoded(dict(protocol_sha256=plan_hash,
                 prediction_sha256=sha256(prediction).hexdigest(), metrics=metrics)))
    print(json.dumps(metrics))


def preflight():
    protocol, plan_hash, adaptation, decision, endpoint = inputs()
    archive = (B2 / 'manifest.json').read_bytes()
    native = read(B2 / 'SUCCESS.json')
    cursor = protocol['candidate_steps'][-1]
    if (sha256(archive).hexdigest() != protocol['split_sha256']
            or native['candidate_steps'] != protocol['candidate_steps']
            or native['completed_steps'] != len(adaptation)
            or not CHECKPOINT.is_file()):
        raise ValueError('Missing accepted B2 checkpoint or matching split')
    return protocol, plan_hash, adaptation, decision['categories'], endpoint, read(B2 / 'manifest.json'), cursor


def recover():
    protocol, plan_hash, adaptation, categories, endpoint, split, cursor = preflight()
    sys.path[:0] = [str(HISTORY / 'AMROD/detectron2'), str(HISTORY / 'scripts')]
    os.environ['DETECTRON2_DATASETS'] = str(HISTORY / 'data')
    import numpy as np
    import torch
    import yaml
    from amrod_full_state import restore
    from detectron2.config import get_cfg
    from detectron2.data import DatasetMapper
    from detectron2.modeling import build_model
    from detectron2.utils.events import EventStorage
    from formal50_amrod_dawn_sand import probe

    OUTPUT.mkdir(parents=True, exist_ok=True)
    completed = OUTPUT / 'PREDICTIONS_SUCCESS.json'
    if completed.is_file():
        control_predictions(plan_hash)
        print('Preserved completed control predictions', flush=True)
        return
    validate_local_runtime(OUTPUT)
    cfg = get_cfg()
    cfg.merge_from_file(str(B2 / 'config.yaml'))
    cfg.freeze()
    mapper = DatasetMapper(cfg, is_train=False)
    endpoint = sorted(endpoint, key=lambda row: row['id'])
    random.seed(protocol['seed'])
    np.random.seed(protocol['seed'])
    torch.manual_seed(protocol['seed'])
    signatures = {}

    def save_predictions(role, model):
        payload = encoded(probe(model, mapper, endpoint, categories, HISTORY))
        atomic_write(OUTPUT / f'{role}.json', payload)
        signatures[role] = sha256(payload).hexdigest()

    with EventStorage():
        source_receipt = OUTPUT / 'source_verified.json'
        if source_receipt.is_file():
            verified = read(source_receipt)
            source_hash = sha256((OUTPUT / 'source.json').read_bytes()).hexdigest()
            if verified['protocol_sha256'] != plan_hash or verified['prediction_sha256'] != source_hash:
                raise ValueError('Preserved fixed Source artifact is from a different protocol or changed')
            signatures['source'] = source_hash
        else:
            source = build_model(cfg)
            save_predictions('source', source)
            del source
            torch.cuda.empty_cache()
        native, state = restore(CHECKPOINT.read_bytes())
        if state['cursor'] != cursor or state['manifest'] != split:
            raise ValueError(f'Native checkpoint cursor {state["cursor"]} or manifest does not match frozen B2')
        saved_config = yaml.safe_load(state['config'].dump())
        frozen_config = yaml.safe_load((B2 / 'config.yaml').read_text(encoding='utf-8'))
        if saved_config != frozen_config:
            differing_sections = sorted(k for k in saved_config.keys() | frozen_config.keys()
                                       if saved_config.get(k) != frozen_config.get(k))
            raise ValueError(f'Native checkpoint config differs from frozen B2: {differing_sections}')
        del state
        for row in adaptation[cursor:]:
            image = mapper(dict(row, file_name=str(HISTORY / row['file_name'])))
            if 'annotations' in image or 'instances' in image:
                raise ValueError('Labels reached the native adaptation input')
            native([image])
        save_predictions('native', native)
    atomic_write(completed, encoded(dict(status='oracle_control_predictions_complete',
                 protocol_sha256=plan_hash, native_start_cursor=cursor, native_end_cursor=len(adaptation),
                 endpoint_images=len(endpoint), prediction_sha256=signatures)))
    print(f'Wrote both fixed controls after continuing the native checkpoint by {len(adaptation)-cursor} images.')


def control_predictions(plan_hash):
    receipt = read(OUTPUT / 'PREDICTIONS_SUCCESS.json')
    if receipt['status'] != 'oracle_control_predictions_complete' or receipt['protocol_sha256'] != plan_hash:
        raise ValueError('Recovered controls belong to a different Oracle protocol')
    result = {}
    for role in ROLES[:2]:
        artifact = (OUTPUT / f'{role}.json').read_bytes()
        if sha256(artifact).hexdigest() != receipt['prediction_sha256'][role]:
            raise ValueError(f'Control prediction hash mismatch for {role}')
        result[role] = artifact
    return receipt, result


def endpoint_metrics(annotation, predictions, ids, categories):
    from bootstrap_probe import evaluator

    if not {row['image_id'] for row in predictions} <= set(ids):
        raise ValueError('Unexpected endpoint image IDs')
    predictions = [row for row in predictions if row['category_id'] in categories]
    with redirect_stdout(StringIO()):
        result = evaluator(annotation, predictions, ids, categories, full=True)
        result.accumulate()
        result.summarize()
    metrics = dict(AP50=float(result.stats[1])*100, AP50_95=float(result.stats[0])*100)
    if not all(math.isfinite(value) and value >= 0 for value in metrics.values()):
        raise ValueError('Undefined endpoint AP')
    return metrics


def score():
    frozen = (G1 / 'protocol.json').read_bytes()
    protocol = read(G1 / 'protocol.json')
    plan_hash = sha256(frozen).hexdigest()
    recovered, payloads = control_predictions(plan_hash)
    oracle = read(G1 / 'PREDICTIONS_SUCCESS.json')
    payloads['oracle'] = (G1 / 'endpoint_predictions.json').read_bytes()
    if (oracle['status'] != 'oracle_predictions_complete' or oracle['protocol_sha256'] != plan_hash
            or sha256(payloads['oracle']).hexdigest() != oracle['endpoint_predictions_sha256']
            or recovered['native_end_cursor'] != protocol['adaptation_images']
            or recovered['native_start_cursor'] != protocol['candidate_steps'][-1]
            or recovered['endpoint_images'] != protocol['endpoint_images']):
        raise ValueError('Recovered controls or Oracle predictions do not match the frozen endpoint')
    annotation = locked('endpoint_gt.json', protocol, G1)
    categories = protocol['evaluation_category_ids']
    ids = sorted(row['id'] for row in annotation['images'])
    if len(ids) != protocol['endpoint_images'] or len(set(ids)) != len(ids):
        raise ValueError('Endpoint annotation or image identities differ from the protocol')
    measures = {role: endpoint_metrics(annotation, json.loads(artifact), ids, categories)
                for role, artifact in payloads.items()}
    accepted = read(G1 / 'endpoint_comparison.json')
    matches = {role: measures[role]['AP50_95'] == accepted[f'{role}_ap5095_pp'] for role in ROLES}
    report = dict(status='oracle_matched_endpoint_verified' if all(matches.values()) else 'ap50_controls_require_review',
                  endpoint_images=len(ids), matched_ap5095=matches, metrics=measures,
                  oracle_minus={role: {name: value-measures[role][name] for name, value in measures['oracle'].items()}
                                for role in ROLES[:2]})
    filename = 'matched_endpoint_metrics.json' if all(matches.values()) else 'control_endpoint_candidates.json'
    atomic_write(G1 / filename, encoded(report))
    if not all(matches.values()):
        raise ValueError('Recovered AP50:95 differs from accepted controls; see control_endpoint_candidates.json')
    print(G1 / filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'verify-source', 'predict', 'score'))
    stage = parser.parse_args().stage
    if stage == 'preflight':
        *_, cursor = preflight()
        print(f'Frozen B2 controls and checkpoint present; expected checkpoint cursor {cursor}')
    elif stage == 'predict':
        recover()
    elif stage == 'verify-source':
        verify_source()
    else:
        score()
