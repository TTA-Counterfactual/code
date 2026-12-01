"""Identify the exact historical prediction files for each bootstrap condition."""

import csv
from dataclasses import dataclass
from pathlib import Path


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
HISTORY = study_root(ROOT)
EVENTS = ROOT / 'data/reference/events_historical.csv'
COCO_ANNOTATION = Path('data/coco/annotations/instances_val2017.json')
GIB = 1024**3


@dataclass(frozen=True)
class PredictionBatch:
    stem: str
    events: int
    cap: int

    @property
    def phase(self):
        return f'{self.stem}_predictions'


BATCHES = {
    'clipart_original': PredictionBatch('clipart', 297, 4 * GIB),
    'exdark_low_light': PredictionBatch('exdark', 300, 12 * GIB),
    'pascal_c_fog': PredictionBatch('pascal_fog', 300, 16 * GIB),
    'pascal_c_gaussian_noise': PredictionBatch('pascal_gaussian', 293, 16 * GIB),
    'coco_fog_s5': PredictionBatch('coco_fog', 300, 16 * GIB),
    'coco_gaussian_noise_s5': PredictionBatch('coco_gaussian', 283, 16 * GIB),
}
REMAINING = ('pascal_c_fog', 'pascal_c_gaussian_noise', 'coco_fog_s5', 'coco_gaussian_noise_s5')


def prediction_paths(condition):
    expected_flows = {f'{method}_{condition}_seed{seed}'
                      for method in ('amrod', 'stfar') for seed in (20261009, 20261010, 20261011)}
    events = set()
    with EVENTS.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['condition'] != condition or row['valid'].lower() != 'true':
                continue
            flow, candidate = row['flow'], row['candidate']
            if flow not in expected_flows or not candidate.isascii() or not candidate.isdecimal():
                raise ValueError(f'Unexpected historical event key: {flow}, {candidate}')
            key = (flow, int(candidate))
            if key in events:
                raise ValueError(f'Duplicate historical event key: {key}')
            events.add(key)
    if len(events) != BATCHES[condition].events or {flow for flow, _ in events} != expected_flows:
        raise ValueError(f'Unexpected historical event coverage for {condition}')
    raw = Path('results/update_utility_formal50')
    paths = {raw / flow / 'manifest.json' for flow in expected_flows}
    paths.update(raw / flow / f'event_{candidate}_{branch}.json'
                 for flow, candidate in events for branch in ('update', 'skip', 'repeat_update'))
    return sorted(paths)
