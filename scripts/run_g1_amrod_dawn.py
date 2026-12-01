"""Run the rolling AMROD Oracle policy and score its held-out endpoint separately."""

import argparse
from contextlib import redirect_stdout
import gc
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import random
import sys
import time

from historical_prediction_inputs import HISTORY
from prepare_g1_dawn import B2, G1, encoded, read
from s1_checkpoint import atomic_write, validate_local_runtime


def choose(update, skip, repeat):
    if skip is None or not math.isfinite(skip) or skip < 0:
        raise ValueError('Oracle requires a defined Skip probe')
    if update is None or repeat is None:
        return 'skip', 'update_infeasible_or_not_repeatable'
    if not all(math.isfinite(value) and value >= 0 for value in (update, repeat)):
        raise ValueError('Oracle probe AP is undefined')
    if update - skip > abs(update - repeat) + 1e-12 and repeat > skip:
        return 'update', 'positive_after_numerical_control'
    return 'skip', 'no_positive_effect_after_numerical_control'


def locked(name, protocol, work=G1):
    source = (work / name).read_bytes()
    if sha256(source).hexdigest() != protocol['inputs_sha256'][name]:
        raise ValueError(f'Frozen Oracle input changed: {name}')
    return json.loads(source)


def inputs(work=G1, *, seed=20261009):
    plan_bytes = (work / 'protocol.json').read_bytes()
    protocol = json.loads(plan_bytes)
    adaptation = locked('adaptation_images.json', protocol, work)
    decision = locked('decision_probe_gt.json', protocol, work)
    endpoint = locked('endpoint_images.json', protocol, work)
    groups = (adaptation, decision['images'], endpoint)
    ids = [{image['id'] for image in group} for group in groups]
    if (protocol['status'] != 'oracle_pilot_frozen' or protocol['seed'] != seed
            or [len(group) for group in groups] != [155, 67, 67]
            or len(set.union(*ids)) != 289
            or not {box['image_id'] for box in decision['annotations']} <= ids[1]
            or not all((HISTORY / row['file_name']).is_file() for group in groups for row in group)
            or sha256((B2 / 'config.yaml').read_bytes()).hexdigest() != protocol['b2_config_sha256']):
        raise ValueError('Oracle runtime inputs do not match the frozen split')
    return protocol, sha256(plan_bytes).hexdigest(), adaptation, decision, endpoint


def run(preflight, work=G1, *, seed=20261009, native=False):
    protocol, plan_hash, adaptation, decision, endpoint = inputs(work, seed=seed)
    output = work / 'native' if native else work
    status = 'native_predictions_complete' if native else 'oracle_predictions_complete'
    started = time.monotonic()
    sys.path[:0] = [str(HISTORY / 'AMROD/detectron2'), str(HISTORY / 'scripts')]
    os.environ['DETECTRON2_DATASETS'] = str(HISTORY / 'data')
    import numpy as np
    import torch
    from amrod_full_state import capture, restore
    from detectron2.config import get_cfg
    from detectron2.data import DatasetMapper
    from detectron2.modeling import build_model
    from detectron2.utils.events import EventStorage
    from formal50_amrod_dawn_sand import intervene, probe

    from bootstrap_probe import reference_ap

    cfg = get_cfg()
    cfg.merge_from_file(str(B2 / 'config.yaml'))
    cfg.MODEL.WEIGHTS = str(HISTORY / 'checkpoints/amrod_coco_r50_fpn_1x.pkl')
    cfg.OUTPUT_DIR = str(output / 'checkpoint_lookup')
    cfg.freeze()
    mapper = DatasetMapper(cfg, is_train=False)
    if not Path(cfg.MODEL.WEIGHTS).is_file():
        raise FileNotFoundError('Original AMROD source weight')
    if preflight:
        sample = adaptation[0]
        image = mapper(dict(file_name=str(HISTORY / sample['file_name']), image_id=sample['id'],
                            height=sample['height'], width=sample['width']))
        if 'instances' in image or 'annotations' in image:
            raise ValueError('Labels reached the native adaptation input')
        print(f"Oracle native mapper ready for {len(adaptation)} stream images and {len(protocol['candidate_steps'])} candidate steps")
        return

    completed = output / 'PREDICTIONS_SUCCESS.json'
    if completed.is_file():
        receipt = read(completed)
        if (receipt['protocol_sha256'] != plan_hash or receipt['status'] != status
                or receipt['endpoint_predictions_sha256'] != sha256((output / 'endpoint_predictions.json').read_bytes()).hexdigest()):
            raise ValueError('Existing Oracle run belongs to another protocol')
        print(f'Preserved completed {status}')
        return
    output.mkdir(parents=True, exist_ok=True)
    validate_local_runtime(output)
    random.seed(protocol['seed'])
    np.random.seed(protocol['seed'])
    torch.manual_seed(protocol['seed'])
    categories = decision['categories']
    evaluated = protocol['evaluation_category_ids']
    decision_ids = sorted(image['id'] for image in decision['images'])
    decision_rows = sorted(decision['images'], key=lambda row: row['id'])
    config_text = cfg.dump()
    checkpoint = output / ('native_state.pt' if native else 'oracle_state.pt')

    def score(model):
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        try:
            rows = probe(model, mapper, decision_rows, categories, HISTORY)
            rows = [row for row in rows if row['category_id'] in evaluated]
            with redirect_stdout(StringIO()):
                return float(reference_ap(decision, rows, decision_ids, evaluated))
        finally:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])

    def branch(before, image, policy, cursor, *, keep):
        model, metadata = restore(before)
        if metadata['cursor'] != cursor - 1:
            raise ValueError('Oracle branch restored the wrong packet')
        del metadata
        updated = intervene(model, dict(image, image=image['image'].clone()), policy)
        if updated and policy == 'skip':
            raise RuntimeError('AMROD native Skip unexpectedly updated')
        measured = score(model) if updated or policy == 'skip' else None
        saved = capture(model, cursor, config_text, {'protocol_sha256': plan_hash}) if keep and measured is not None else None
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return measured, saved

    decisions = []
    offset = 0
    steps = protocol['candidate_steps']
    decisions_at = [] if native else steps
    with EventStorage():
        if checkpoint.is_file():
            model, payload = restore(checkpoint.read_bytes())
            offset = payload['cursor']
            decisions = payload['manifest']['decisions']
            if (payload['config'] != config_text or payload['manifest']['protocol_sha256'] != plan_hash
                    or offset not in steps + [len(adaptation)]
                    or [row['cursor'] for row in decisions] != [step for step in decisions_at if step <= offset]):
                raise ValueError('Oracle resume state belongs to a different protocol or cursor')
            del payload
        else:
            model = build_model(cfg)
        for cursor, row in enumerate(adaptation[offset:], offset + 1):
            image = mapper(dict(file_name=str(HISTORY / row['file_name']), height=row['height'],
                                width=row['width'], image_id=row['id']))
            if 'annotations' in image or 'instances' in image:
                raise ValueError('Labels reached the native adaptation input')
            if cursor in decisions_at:
                before = capture(model, cursor - 1, config_text, {'protocol_sha256': plan_hash})
                del model
                gc.collect()
                torch.cuda.empty_cache()
                update, update_state = branch(before, image, 'force', cursor, keep=True)
                repeated, _ = branch(before, image, 'force', cursor, keep=False)
                skip, skip_state = branch(before, image, 'skip', cursor, keep=True)
                action, reason = choose(update, skip, repeated)
                model, saved = restore(update_state if action == 'update' else skip_state)
                decisions.append(dict(cursor=cursor, image_id=row['id'], action=action, reason=reason,
                                      update_ap5095_pp=update, skip_ap5095_pp=skip, repeat_ap5095_pp=repeated,
                                      common_prestate_sha256=sha256(before).hexdigest()))
                del saved, before, update_state, skip_state
                print(f'Oracle packet {cursor}: {action} ({reason})', flush=True)
            else:
                model([image])
            if cursor in steps or cursor == len(adaptation):
                progress = dict(protocol_sha256=plan_hash, decisions=decisions)
                atomic_write(checkpoint, capture(model, cursor, config_text, progress))
        predictions = probe(model, mapper, sorted(endpoint, key=lambda row: row['id']), categories, HISTORY)

    payload = encoded(predictions)
    atomic_write(output / 'endpoint_predictions.json', payload)
    receipt = dict(status=status, protocol_sha256=plan_hash,
                                         endpoint_predictions_sha256=sha256(payload).hexdigest(), decisions=decisions,
                                         completed_steps=len(adaptation), endpoint_images=len(endpoint))
    if work != G1:
        receipt.update(process_start_cursor=offset, process_elapsed_seconds=time.monotonic() - started)
    atomic_write(completed, encoded(receipt))


def evaluate(work=G1, output=None):
    from bootstrap_probe import reference_ap

    source = (work / 'protocol.json').read_bytes()
    protocol = json.loads(source)
    receipt = read(work / 'PREDICTIONS_SUCCESS.json')
    predictions = (work / 'endpoint_predictions.json').read_bytes()
    annotation = locked('endpoint_gt.json', protocol, work)
    controls = locked('controls.json', protocol, work)
    ids = sorted(row['id'] for row in annotation['images'])
    if (receipt['status'] != 'oracle_predictions_complete' or receipt['protocol_sha256'] != sha256(source).hexdigest()
            or receipt['endpoint_predictions_sha256'] != sha256(predictions).hexdigest()
            or [row['cursor'] for row in receipt['decisions']] != protocol['candidate_steps']
            or receipt['completed_steps'] != protocol['adaptation_images']
            or len(ids) != receipt['endpoint_images'] or len(ids) != protocol['endpoint_images']):
        raise ValueError('Endpoint predictions or policy decisions do not match the frozen protocol')
    rows = json.loads(predictions)
    if not {row['image_id'] for row in rows} <= set(ids):
        raise ValueError('Oracle predictions include images outside the held-out endpoint')
    categories = protocol['evaluation_category_ids']
    with redirect_stdout(StringIO()):
        oracle = float(reference_ap(annotation, [row for row in rows if row['category_id'] in categories], ids, categories))
    if not math.isfinite(oracle) or oracle < 0:
        raise ValueError('Undefined Oracle endpoint AP')
    native, initial = controls['native_ap5095_pp'], controls['source_ap5095_pp']
    report = dict(status='oracle_endpoint_evaluated', seed=protocol['seed'], endpoint_images=len(ids),
                  source_ap5095_pp=initial, native_ap5095_pp=native, oracle_ap5095_pp=oracle,
                  oracle_minus_native_pp=oracle - native, oracle_minus_source_pp=oracle - initial,
                  candidate_updates=sum(row['action'] == 'update' for row in receipt['decisions']),
                  candidate_skips=sum(row['action'] == 'skip' for row in receipt['decisions']))
    output = output or work / 'endpoint_comparison.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, encoded(report))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'run', 'evaluate'))
    parser.add_argument('--work', type=Path, help='Directory with the frozen and scored inputs for evaluate')
    parser.add_argument('--output', type=Path, help='Comparison JSON generated by evaluate')
    args = parser.parse_args()
    if args.stage == 'evaluate':
        evaluate(args.work or G1, args.output)
    else:
        if args.work or args.output:
            parser.error('--work and --output apply to evaluate')
        run(preflight=args.stage == 'preflight')
