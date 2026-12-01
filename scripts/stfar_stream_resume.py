"""Continue the native ordered STFAR loader without decoding earlier packets."""

import io
from itertools import islice
import random

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler


def capture_cpu_rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_cpu_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


class RemainingPackets:
    def __init__(self, batches, completed):
        self.batches = batches
        self.completed = completed

    def __iter__(self):
        return islice(self.batches, self.completed, None)

    def __len__(self):
        return len(self.batches) - self.completed


def resumed_iterator(loader, completed):
    if (loader.num_workers != 0 or loader.generator is not None
            or type(loader.batch_sampler) is not BatchSampler
            or type(loader.sampler) is not SequentialSampler):
        raise ValueError('STFAR resume requires the native single-process sequential loader')
    if not 0 < completed <= len(loader):
        raise ValueError(f'STFAR checkpoint packet cursor out of range: {completed}')
    suffix = DataLoader(loader.dataset, batch_sampler=RemainingPackets(loader.batch_sampler, completed),
                        collate_fn=loader.collate_fn, num_workers=0, pin_memory=loader.pin_memory,
                        worker_init_fn=loader.worker_init_fn)
    state = capture_cpu_rng()
    try:
        return iter(suffix)
    finally:
        # PyTorch creates a new iterator base seed even with no workers.
        restore_cpu_rng(state)


def verify_resume(loader, torch, validator, seed):
    def draw_training_rng():
        random.random()
        validator.np.random.random_sample()
        torch.rand(3)

    def fingerprints(iterator, count):
        values = []
        for _ in range(count):
            packet = next(iterator)
            values.append(validator.digest(packet))
            draw_training_rng()
        return values

    random.seed(seed)
    validator.np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    uninterrupted = iter(loader)
    completed = 4
    for _ in range(completed):
        next(uninterrupted)
        draw_training_rng()
    saved_rng = capture_cpu_rng()
    checkpoint = io.BytesIO()
    torch.save((loader, completed, saved_rng), checkpoint, pickle_module=validator.cloudpickle)
    expected = fingerprints(uninterrupted, 3)
    expected_rng = validator.digest(capture_cpu_rng())
    draw_training_rng()
    checkpoint.seek(0)
    restored_loader, offset, state = torch.load(checkpoint, map_location='cpu')
    restore_cpu_rng(state)
    restored = resumed_iterator(restored_loader, offset)
    assert validator.digest(capture_cpu_rng()) == validator.digest(state)
    actual = fingerprints(restored, 3)
    assert expected == actual, (expected, actual)
    assert validator.digest(capture_cpu_rng()) == expected_rng
    return dict(status='cpu_packet_resume_verified', condition='dawn_sand', method='stfar',
                seed=seed, completed_packets=offset, next_packets_verified=len(actual),
                resumed_packet_sha256=actual, final_cpu_rng_sha256=expected_rng,
                cuda_context_created=torch.cuda.is_initialized(),
                scope='Serialized native loader and CPU RNG. GPU adaptation and full model state are not exercised.')
