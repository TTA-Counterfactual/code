"""Commit the archived read-only AMROD observations alongside adaptation snapshots."""

import json
import os
import re
from uuid import uuid4

from prepare_amrod_s2_synthetic import digest


LOG = 'actual_pseudo_targets.jsonl'
RECEIPT = 'PSEUDO_TARGET_OBSERVER.json'
SEGMENT = re.compile(r'target_segment_\d+_[0-9a-f]{32}\.jsonl')


class TargetObservation:
    def __init__(self, output, categories, cursor, previous):
        from observe_amrod_pseudo_labels import PseudoLabelObserver

        self.output = output
        self.previous_segments = [] if previous is None else previous['segments']
        for name, length in self.previous_segments:
            if not SEGMENT.fullmatch(name) or length <= 0 or (output / name).stat().st_size < length:
                raise ValueError('A committed AMROD observation segment is unavailable')
            with (output / name).open('rb') as stream:
                stream.seek(length - 1)
                if stream.read(1) != b'\n':
                    raise ValueError('An AMROD observation segment ends in an incomplete row')
        self.segment = f'target_segment_{cursor}_{uuid4().hex}.jsonl'
        self.native = PseudoLabelObserver(output / self.segment, categories)
        if previous is not None:
            self.native.calls = previous['calls']
            self.native.seconds = previous['seconds']
            self.native.parity_checked = previous['parity_checked']

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        if not self.native.file.closed:
            self.native.close(self.output / (RECEIPT + '.next'))

    def observe_image(self, image, stream_index):
        self.native.context = dict(image_id=image['id'], stream_index=stream_index,
                                   original_height=image['height'], original_width=image['width'])

    def checkpoint(self):
        stream = self.native.file
        stream.flush()
        os.fsync(stream.fileno())
        length = os.fstat(stream.fileno()).st_size
        segments = self.previous_segments + ([(self.segment, length)] if length else [])
        return dict(segments=segments, calls=self.native.calls, seconds=self.native.seconds,
                    parity_checked=self.native.parity_checked)

    def finish(self):
        committed = self.checkpoint()
        pending_receipt = self.output / (RECEIPT + '.next')
        self.native.close(pending_receipt)
        pending_log = self.output / (LOG + '.next')
        with pending_log.open('wb') as destination:
            for name, remaining in committed['segments']:
                with (self.output / name).open('rb') as source:
                    while remaining:
                        block = source.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise ValueError('An AMROD observation segment was truncated')
                        destination.write(block)
                        remaining -= len(block)
        pending_log.replace(self.output / LOG)
        pending_receipt.replace(self.output / RECEIPT)
        return dict(target_observations_sha256=digest(self.output / LOG),
                    observer_receipt_sha256=digest(self.output / RECEIPT))


def verify_observations(output, result):
    receipt = output / RECEIPT
    record = json.loads(receipt.read_bytes())
    calls = record['native_target_generation_calls']
    if (record['status'] != 'observations_saved' or record['labels_accessed']
            or not 0 <= calls <= result['images']
            or record['first_actual_target_numerical_and_rng_parity'] != bool(calls)
            or result['observer_receipt_sha256'] != digest(receipt)
            or result['target_observations_sha256'] != digest(output / LOG)):
        raise ValueError('The completed AMROD observations do not match the adaptation receipt')
