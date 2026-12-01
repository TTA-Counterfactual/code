"""Replay representative STFAR anchors on shared future packets."""

import argparse
import gc
from hashlib import sha256
from importlib import import_module
import logging
import os
from pathlib import Path
import sys

from historical_prediction_inputs import HISTORY, ROOT
from preflight_h1_stfar import native_loader, native_paths, plans, receipt_directory, representative
from prepare_stfar_s2_pascal import digest
from run_h1_amrod import H1, HORIZONS, read, write


NATIVE = {
    'dawn_sand': ROOT / 'runners/formal50_stfar_dawn_sand.py',
    'coco_fog_s5': ROOT / 'runners/formal50_stfar_coco_fog.py',
}


def packet_schedule(anchors):
    return sorted({position for anchor in anchors
                   for position in range(anchor['native_packet'], anchor['native_packet'] + HORIZONS[-1] + 1)})


def paths(output, position):
    return output / f'anchor_{position:04d}', output / 'packets' / f'packet_{position:04d}.pt'


def native_runner(cfg, dataset, loader, output, seed, v):
    from mmdet.models import build_detector

    model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.CLASSES = dataset.CLASSES
    model = v.MMDataParallel(model.cuda(0), device_ids=[0])
    optimizer = v.build_optimizer(model, cfg.optimizer)
    runner = v.build_runner(cfg.runner, default_args=dict(model=model, optimizer=optimizer, work_dir=str(output),
                            logger=logging.getLogger('stfar_h1'), meta={'seed': seed}))
    runner.register_training_hooks(cfg.lr_config, v.Fp16OptimizerHook(**cfg.optimizer_config, **cfg.fp16,
                                    distributed=False), None, None, cfg.get('momentum_config'))
    for settings in cfg.custom_hooks:
        options = settings.copy()
        priority = options.pop('priority', 'NORMAL')
        runner.register_hook(v.build_from_cfg(options, v.HOOKS), priority=priority)
    runner.load_checkpoint(cfg.load_from)
    runner.data_loader = loader
    runner._max_iters = len(loader) * runner.max_epochs
    runner.model.train()
    runner.call_hook('before_run')
    runner.call_hook('before_train_epoch')
    return runner


def build_reference(output, selected, cfg, dataset, loader, scope, v):
    from stfar_s1_checkpoint import save_stfar
    from prepare_stfar_s2_clipart import assert_unlabeled
    from mmcv.parallel import DataContainer

    complete = output / 'REFERENCE_SUCCESS.json'
    if complete.is_file():
        receipt = read(complete)
        if receipt['scope'] != scope or receipt['status'] != 'reference_committed':
            raise ValueError('Existing STFAR H1 reference belongs to a different protocol')
        return receipt
    started = output / 'REFERENCE_STARTED.json'
    if started.exists():
        raise RuntimeError('Interrupted STFAR H1 prefix is preserved for review')
    write(started, scope)
    (output / 'packets').mkdir(exist_ok=True)
    runner = native_runner(cfg, dataset, loader, output, selected['seed'], v)
    anchors = {row['native_packet'] for row in selected['anchors']}
    schedule = set(packet_schedule(selected['anchors']))
    last_packet = max(schedule)
    packets = {}
    prestates = {}
    for index, batch in enumerate(loader, 1):
        if index in schedule:
            previous_rng = v.digest(v.rng())
            assert_unlabeled(batch, v.torch, DataContainer)
            anchor_dir, packet = paths(output, index)
            pending = packet.with_suffix('.pt.next')
            v.torch.save(batch, str(pending), pickle_module=v.cloudpickle)
            pending.replace(packet)
            packets[str(index)] = v.digest(batch)
            if index in anchors:
                anchor_dir.mkdir(exist_ok=True)
                save_stfar(anchor_dir, runner, cfg, selected['history'], [], v)
                prestates[str(index)] = digest(anchor_dir / 'latest_state.pt')
            if v.digest(v.rng()) != previous_rng:
                raise ValueError('Caching changed the native random state')
        v.step(runner, batch, index - 1)
        if index >= last_packet:
            break
    if runner.iter != last_packet or set(map(int, packets)) != schedule or set(map(int, prestates)) != anchors:
        raise ValueError('Reference STFAR prefix did not cache the frozen continuation')
    receipt = dict(status='reference_committed', scope=scope, packets=packets, prestates=prestates)
    write(complete, receipt)
    del runner
    gc.collect()
    v.torch.cuda.empty_cache()
    return receipt


def cached_packet(output, index, reference, v):
    _, source = paths(output, index)
    packet = v.torch.load(str(source), map_location='cpu')
    fingerprint = v.digest(packet)
    if fingerprint != reference['packets'][str(index)]:
        raise ValueError(f'Native cached H1 input differs at packet {index}')
    return packet, fingerprint


def run_branch(output, anchor, selected, cfg, reference, branch, native, v):
    index = anchor['native_packet']
    anchor_dir, _ = paths(output, index)
    directory = anchor_dir / branch
    marker = directory / 'PREDICTIONS_SUCCESS.json'
    if marker.is_file():
        receipt = read(marker)
        if (receipt['status'] != 'branch_predictions_complete' or receipt['scope'] != reference['scope']
                or receipt['anchor'] != anchor or receipt['branch'] != branch
                or [item['horizon'] for item in receipt['states']] != list(HORIZONS)):
            raise ValueError('Existing STFAR H1 branch has a different scope')
        if any(digest(directory / f'probe_h{item["horizon"]:02d}.json') != item['predictions_sha256']
               for item in receipt['states']):
            raise ValueError('Existing STFAR H1 probe predictions changed')
        return receipt
    directory.mkdir(parents=True, exist_ok=True)
    prestate = anchor_dir / 'latest_state.pt'
    blob = prestate.read_bytes()
    if sha256(blob).hexdigest() != reference['prestates'][str(index)]:
        raise ValueError('Saved STFAR H1 prestate differs from the committed reference')
    runner, saved = native.restore(blob)
    if runner.iter != index - 1 or saved['protocol'] != selected['history']:
        raise ValueError('Saved STFAR H1 cursor or manifest differs')
    del blob, saved
    packet, _ = cached_packet(output, index, reference, v)
    if branch == 'update':
        v.step(runner, packet, index - 1)
    else:
        runner._inner_iter = index - 1
        runner._iter += 1
    del packet
    probe = [selected['lookup'][image_id] for image_id in anchor['probe_image_ids']]
    states = []
    fingerprints = []
    for horizon in range(HORIZONS[-1] + 1):
        if horizon:
            packet, fingerprint = cached_packet(output, index + horizon, reference, v)
            fingerprints.append(fingerprint)
            v.step(runner, packet, index + horizon - 1)
            del packet
        if horizon in HORIZONS:
            output_file = directory / f'probe_h{horizon:02d}.json'
            write(output_file, native.probe(runner, cfg, probe, selected['categories']))
            states.append(dict(horizon=horizon, student_sha256=v.digest(runner.model.module.student.state_dict()),
                               ema_sha256=v.digest(runner.model.module.teacher.state_dict()),
                               predictions_sha256=digest(output_file)))
    receipt = dict(status='branch_predictions_complete', scope=reference['scope'], anchor=anchor, branch=branch,
                   next_input_sha256=fingerprints, states=states)
    write(marker, receipt)
    del runner
    gc.collect()
    v.torch.cuda.empty_cache()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=NATIVE, default='dawn_sand')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    selected = representative(plans(), args.condition)
    receipt = read(receipt_directory(args.condition) / 'SUCCESS.json')
    if (receipt['status'] != 'stfar_h1_cpu_preflight_verified'
            or receipt['representative']['flow'] != selected['flow']
            or receipt['frozen_manifest_sha256'] != selected['manifest_sha256']):
        raise ValueError('The frozen plan differs from the representative CPU preflight')
    entry = NATIVE[args.condition]
    native_paths()
    sys.path.insert(0, str(entry.parent))
    os.environ['TTA_S1_INPUT'] = str(HISTORY)
    native = import_module(entry.stem)
    v = native.v
    if args.preflight:
        if v.torch.cuda.is_initialized():
            raise ValueError('H1 preflight created a CUDA context')
        print(f'{selected["flow"]}: native runtime imported; {len(packet_schedule(selected["anchors"]))} cached packet positions planned')
        return
    if 'stfar_env' not in sys.executable.lower() or not v.torch.cuda.is_available():
        raise RuntimeError('An exclusive GPU in the native STFAR environment is required')
    output = H1 / selected['flow']
    output.mkdir(exist_ok=True)
    native.OUT = output
    scope = dict(flow=selected['flow'], frozen_manifest_sha256=selected['manifest_sha256'],
                 native_runner_sha256=digest(entry), h1_runner_sha256=digest(Path(__file__)),
                 probe_annotation=selected['annotation'].relative_to(HISTORY).as_posix(),
                 probe_annotation_sha256=digest(selected['annotation']), probe_category_ids=selected['evaluation_categories'])
    cfg, data, loader, source = native_loader(selected, output)
    scope['native_config_sha256'] = digest(source)
    if scope['native_config_sha256'] != receipt['representative']['native_config_sha256']:
        raise ValueError('The native H1 configuration changed after CPU preflight')
    reference = build_reference(output, selected, cfg, data, loader, scope, v)
    for anchor in selected['anchors']:
        update, skip = (run_branch(output, anchor, selected, cfg, reference, branch, native, v)
                        for branch in ('update', 'skip'))
        index = anchor['native_packet']
        expected = [reference['packets'][str(index + i)] for i in range(1, HORIZONS[-1] + 1)]
        if update['next_input_sha256'] != expected or skip['next_input_sha256'] != expected:
            raise ValueError('STFAR H1 branches received different future inputs')
    write(output / 'PREDICTIONS_SUCCESS.json',
          dict(status='h1_predictions_complete', scope=scope, anchors=[row['native_packet'] for row in selected['anchors']],
               horizons=list(HORIZONS)))
    print(f'Native STFAR H1 predictions completed for {selected["flow"]}', flush=True)


if __name__ == '__main__':
    main()
