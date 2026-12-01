"""Persist the already validated native state after sampled AMROD events."""

import json
from pathlib import Path, PureWindowsPath


def atomic_write(path, payload):
    partial = path.with_name(path.name + '.next')
    partial.write_bytes(payload)
    partial.replace(path)


def remap_dawn(images, root):
    remapped = []
    for image in images:
        parts = PureWindowsPath(image['file_name']).parts
        first = next(i for i, part in enumerate(parts) if part.lower() == 'data')
        remapped.append(dict(image, file_name=str(root.joinpath(*parts[first:]))))
    return remapped


def validate_local_runtime(out):
    import torch
    from detectron2.layers import nms_rotated

    boxes = torch.tensor([[1., 1., 2., 2., 0.], [1., 1., 2., 2., 0.], [8., 8., 3., 2., -15.]], device='cuda')
    scores = torch.tensor([.98, .8, .7], device='cuda')
    assert nms_rotated(boxes, scores, .5).tolist() == [0, 2]
    receipt = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   validation='Detectron2 native CUDA extension; exact full component and optimizer-alias checks are applied at each sampled real state')
    atomic_write(out / 'runtime_validation.json', json.dumps(receipt).encode())


def restore_amrod(out, config, manifest, create):
    from amrod_full_state import restore

    checkpoint = out / 'latest_state.pt'
    if not checkpoint.exists():
        return create(), [], 0
    model, saved = restore(checkpoint.read_bytes())
    if saved['manifest'] != manifest or saved['config'] != config:
        raise RuntimeError('The checkpoint does not match this protocol and configuration')
    offset = saved['cursor']
    events = [e for e in json.loads((out / 'events.json').read_text()) if e['stream_index'] <= offset]
    assert [e['stream_index'] for e in events] == [index for index in manifest['sample_update_indices_one_based'] if index <= offset]
    print(f'Resuming at image {offset + 1}; {len(events)} committed sampled events', flush=True)
    return model, events, offset


def commit_amrod(out, events, native_state):
    atomic_write(out / 'events.json', json.dumps(events, indent=2).encode())
    if len(events) == 1 or len(events) % 5 == 0:
        atomic_write(out / 'latest_state.pt', native_state)
