"""Shared native AMROD adaptation and fixed-student inference for Table 2."""

from contextlib import nullcontext
import json
from pathlib import Path
import random
import time

from amrod_s2_observation import TargetObservation, verify_observations
from evaluate_stfar_s2_coco import check_predictions, write
from prepare_amrod_s2_synthetic import (
    COCO_WEIGHT, COCO_WEIGHT_SHA, OBSERVATION, OBSERVER_SHA, PARITY_SHA, VOC_WEIGHT, WORK, build_mapper,
    config_path, digest, mapper_row, receipt_path, stem, verified_cell,
)
from s1_checkpoint import atomic_write


def setup_cell(dataset, corruption, severity, seed):
    evidence = json.loads(receipt_path(dataset, corruption, severity, seed).read_bytes())
    directory, images, categories, label_hash = verified_cell(dataset, corruption, severity)
    configs = {role: config_path(dataset, corruption, severity, seed, role) for role in ('adapt', 'student')}
    scope = dict(dataset=dataset, corruption=corruption, severity=severity, seed=seed, images=len(images))
    observer_hash = OBSERVER_SHA if dataset == 'COCO-C' and severity in (1, 3) else None
    if (any(evidence[key] != value for key, value in scope.items()) or evidence['method'] != 'AMROD'
            or evidence['status'] != 'amrod_synthetic_cpu_preflight_verified' or not evidence['first_packet_labels_absent']
            or evidence['label_sha256'] != label_hash or evidence['categories'] != categories
            or evidence['observer_sha256'] != observer_hash
            or evidence['config_sha256'] != {role: digest(path) for role, path in configs.items()}):
        raise ValueError('The AMROD endpoint no longer matches its verified configuration')
    if observer_hash:
        if digest(OBSERVATION) != observer_hash:
            raise ValueError('The original AMROD observer source differs')
        scope['observer_sha256'] = observer_hash
    if dataset == 'COCO-C' and evidence['source_weight_sha256'] != COCO_WEIGHT_SHA:
        raise ValueError('The original AMROD COCO source differs')
    if dataset == 'PASCAL-C' and evidence['source_parity_sha256'] != PARITY_SHA:
        raise ValueError('The native VOC source parity does not verify')
    label_key = 'annotation_sha256' if dataset == 'COCO-C' else 'test_list_sha256'
    scope.update(method='AMROD', source_weight_sha256=evidence['source_weight_sha256'],
                 adaptation_config_sha256=evidence['config_sha256']['adapt'],
                 config_sha256=evidence['config_sha256']['student'], **{label_key: label_hash})
    output = WORK / 'results/amrod_synthetic' / stem(dataset, corruption, severity, seed)
    return configs, directory, images, categories, output, scope


def validate_adaptation(output, scope):
    receipt = output / 'ADAPTATION_SUCCESS.json'
    if not receipt.is_file():
        raise FileNotFoundError('The native AMROD adaptation pass has not completed')
    result = json.loads(receipt.read_bytes())
    weight = output / 'final_prediction_state.pth'
    if (result['status'] != 'adaptation_complete' or result['cursor'] != scope['images']
            or any(result[key] != value for key, value in scope.items())
            or result['checkpoint_sha256'] != digest(weight)):
        raise ValueError('AMROD final student and adaptation receipt no longer match')
    if scope.get('observer_sha256'):
        verify_observations(output, result)
    return weight, result['checkpoint_sha256']


def restored_progress(snapshot, model_config, scope):
    if not snapshot.is_file():
        return None, 0, [], 0.0, None
    from amrod_full_state import restore

    model, saved = restore(snapshot.read_bytes())
    progress = saved['manifest']
    cursor = saved['cursor']
    signals = progress['signals']
    observation = progress.get('observation')
    if (saved['config'] != model_config or progress['scope'] != scope or not 0 < cursor <= scope['images']
            or len(signals) != cursor or signals[-1]['index'] != cursor
            or (observation is not None) != bool(scope.get('observer_sha256'))):
        raise ValueError('Saved AMROD state belongs to a different endpoint or cursor')
    return model, cursor, signals, progress['elapsed'], observation


def start(role_config, scope, architecture):
    import numpy as np
    import torch
    from detectron2.config import get_cfg

    expected = COCO_WEIGHT if scope['dataset'] == 'COCO-C' else VOC_WEIGHT
    cfg = get_cfg()
    cfg.merge_from_file(str(role_config))
    if (Path(cfg.MODEL.WEIGHTS) != expected or digest(expected) != scope['source_weight_sha256']
            or cfg.MODEL.META_ARCHITECTURE != architecture or not torch.cuda.is_available()):
        raise RuntimeError('The verified AMROD source, architecture and exclusive CUDA device are required')
    seed = scope['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg.freeze()
    return cfg


def adapt(config, directory, images, output, scope, categories=None):
    import torch
    from amrod_full_state import capture
    from detectron2.modeling import build_model
    from detectron2.utils.events import EventStorage

    if (output / 'ADAPTATION_SUCCESS.json').is_file():
        validate_adaptation(output, scope)
        print('Preserved completed AMROD adaptation')
        return
    cfg = start(config, scope, 'AMROD')
    model_config = cfg.dump()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / 'native_state.pt'
    model, cursor, signals, elapsed, observation = restored_progress(snapshot, model_config, scope)
    if model is None:
        model = build_model(cfg)
    dataset = scope['dataset']
    mapper = build_mapper(dataset, cfg)
    observer_context = nullcontext()
    if scope.get('observer_sha256'):
        observer_context = TargetObservation(output, [{'id': value} for value in categories], cursor, observation)
    with observer_context as observer, EventStorage():
        for index, image in enumerate(images[cursor:], cursor + 1):
            item = mapper(mapper_row(dataset, directory, image))
            if 'annotations' in item or 'instances' in item:
                raise ValueError('AMROD adaptation input contains ground truth')
            before = model.stop_count
            torch.cuda.synchronize()
            tick = time.perf_counter()
            if observer:
                observer.observe_image(image, index - 1)
            model([item])
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - tick
            signals.append(dict(index=index, image_id=item['image_id'], monitor_skip=model.stop_count > before,
                                score_em=float(model.score_em), thresholds=[float(x) for x in model.thresholds],
                                iteration=model.iter))
            if index % 100 == 0 or index == len(images):
                progress = dict(scope=scope, signals=signals, elapsed=elapsed)
                if observer:
                    progress['observation'] = observer.checkpoint()
                atomic_write(snapshot, capture(model, index, model_config, progress))
                write(output / 'progress.json', dict(images=index, total=len(images)))
                print(f'AMROD native adaptation {index}/{len(images)}', flush=True)
        observation_receipt = observer.finish() if observer else {}
    pending = output / 'final_prediction_state.pth.next'
    weight = output / 'final_prediction_state.pth'
    torch.save(dict(model=model.model.state_dict()), str(pending))
    pending.replace(weight)
    atomic_write(output / 'signals.jsonl', ''.join(json.dumps(row) + '\n' for row in signals).encode('utf-8'))
    write(output / 'ADAPTATION_SUCCESS.json',
          dict(status='adaptation_complete', **scope, cursor=len(signals), checkpoint_sha256=digest(weight),
               monitor_skips=sum(row['monitor_skip'] for row in signals), native_forward_seconds=elapsed,
               **observation_receipt))


def open_prediction(root, scope, filename):
    weight, weight_hash = validate_adaptation(root / 'adapt', scope)
    output = root / 'student'
    complete = (output / 'PREDICTIONS_SUCCESS.json').is_file()
    if complete and check_predictions(output, scope, filename)['checkpoint_sha256'] != weight_hash:
        raise ValueError('The trained checkpoint changed after prediction')
    return weight, weight_hash, output, complete


def student_detections(config, directory, images, weight, output, scope):
    import torch
    from detectron2.modeling import build_model
    from detectron2.utils.events import EventStorage

    cfg = start(config, scope, 'GeneralizedRCNN')
    model = build_model(cfg)
    model.load_state_dict(torch.load(str(weight), map_location='cpu')['model'], strict=True)
    model.eval()
    dataset = scope['dataset']
    mapper = build_mapper(dataset, cfg)
    output.mkdir(parents=True, exist_ok=True)
    with EventStorage(), torch.no_grad():
        for index, image in enumerate(images, 1):
            item = mapper(mapper_row(dataset, directory, image))
            detected = model([item])[0]['instances'].to('cpu')
            yield item['image_id'], detected
            if index % 100 == 0 or index == len(images):
                write(output / 'progress.json', dict(images=index, total=len(images)))
                print(f'AMROD fixed student {index}/{len(images)}', flush=True)


def prediction_receipt(output, scope, weight_hash, path):
    write(output / 'PREDICTIONS_SUCCESS.json',
          dict(status='predictions_complete', **scope, endpoint='fixed final student',
               checkpoint_sha256=weight_hash, predictions_sha256=digest(path)))
