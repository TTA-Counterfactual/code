"""Save and restore complete STFAR state at native packet boundaries."""

import hashlib
import json

from s1_checkpoint import atomic_write
from stfar_stream_resume import resumed_iterator


def config_digest(cfg):
    from mmcv import Config
    from mmdet.datasets import replace_ImageToTensor

    # Native construction mutates the detector and LR dictionaries, and the
    # first probe rewrites the test pipeline. Hash the resolved settings.
    normalized = Config(cfg._cfg_dict.to_dict(), filename=cfg.filename)
    detector = normalized.model.model
    roi = detector.roi_head
    train = detector.get('train_cfg')
    roi.setdefault('train_cfg', train.rcnn if train is not None else None)
    roi.setdefault('test_cfg', detector.test_cfg.rcnn)
    roi.setdefault('pretrained', detector.get('pretrained'))
    learning_rate = normalized.lr_config
    if 'policy' in learning_rate:
        policy = learning_rate.pop('policy')
        learning_rate.setdefault('type', (policy.title() if policy.islower() else policy) + 'LrUpdaterHook')
    normalized.data.test.pipeline = replace_ImageToTensor(normalized.data.test.pipeline)
    return hashlib.sha256(normalized.dump().encode('utf-8')).hexdigest()


def write_events(out, events):
    atomic_write(out / 'events.json', json.dumps(events, indent=2).encode('utf-8'))


def save_stfar(out, runner, cfg, protocol, events, validator):
    rng = validator.rng()
    scalers = {i: dict(vars(h.loss_scaler)) for i, h in enumerate(runner.hooks)
               if isinstance(h, validator.Fp16OptimizerHook)}
    assert all(not h.loss_scaler._per_optimizer_states for h in runner.hooks
               if isinstance(h, validator.Fp16OptimizerHook))
    payload = dict(
        runner=runner,
        gradients={n: None if p.grad is None else p.grad.detach().clone()
                   for n, p in runner.model.named_parameters()},
        scaler_fields=scalers, rng=rng, aliases=validator.aliases(runner),
        components=validator.components(runner), cursor=runner.iter, events=events,
        protocol=protocol, config_sha256=config_digest(cfg),
    )
    final = out / 'latest_state.pt'
    pending = out / 'latest_state.pt.next'
    validator.torch.save(payload, str(pending), pickle_module=validator.cloudpickle)
    assert validator.digest(validator.rng()) == validator.digest(rng)
    pending.replace(final)


def resume_stfar(out, cfg, protocol, restore):
    runner, payload = restore((out / 'latest_state.pt').read_bytes())
    if payload['protocol'] != protocol or payload['config_sha256'] != config_digest(cfg):
        raise ValueError('Saved STFAR state belongs to a different protocol or configuration')
    completed = payload['cursor']
    events = payload['events']
    assert runner.iter == completed
    assert [r['stream_index'] for r in events] == [
        index for index in protocol['sample_update_indices_one_based'] if index <= completed]
    write_events(out, events)
    return runner, events, completed, resumed_iterator(runner.data_loader, completed)
