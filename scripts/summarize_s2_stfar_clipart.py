"""Summarize the STFAR Clipart fixed-student endpoints across seeds."""

import csv
from hashlib import sha256
import json
import math
from study_paths import study_root

from summarize_s2_real_endpoints import EVIDENCE, ROOT, row, summarize, write


S2 = ROOT / 'experiments/S2'
CLIPART_TEST_LIST = study_root(ROOT) / 'data/clipart/ImageSets/Main/test.txt'
ADDED = (20261010, 20261011)
METRIC = 'AP50_VOC2007'


def validated(folder, role, seed, test_hash):
    marker = folder / 'SUCCESS.json'
    if not marker.is_file():
        return None
    receipt = json.loads(marker.read_bytes())
    metrics = json.loads((folder/'metrics.json').read_bytes())
    if (receipt['status'] != 'succeeded' or receipt['metrics'] != 'metrics.json'
            or any(entry['endpoint_role'] != role or entry['seed'] != seed or entry['images'] != 500
                   for entry in (receipt, metrics))
            or metrics['test_list_sha256'] != test_hash or not math.isfinite(metrics['mAP'])
            or not 0 <= metrics['mAP'] <= 1):
        raise ValueError(f'Seed, role, or official split differs from the archived Clipart protocol: {folder}')
    return 100 * metrics['mAP']


def collect(evidence=EVIDENCE, work=S2, test_list=CLIPART_TEST_LIST):
    with (evidence/'clipart_stfar_fixed_endpoints.csv').open(encoding='utf-8-sig', newline='') as file:
        archive = {r['method']: r for r in csv.DictReader(file)}
    legacy = [archive[name] for name in ('Source Only', 'STFAR final student')]
    if any(int(item['seed']) != 20261009 or int(item['images']) != 500 for item in legacy):
        raise ValueError('Original Clipart endpoints changed scope')
    fixed_source, first_final = [100 * float(item['mAP50_VOC2007']) for item in legacy]
    records = [row('Clipart', 'STFAR', 20261009, METRIC, fixed_source, first_final)]
    output = work / 'results/clipart'
    for seed in ADDED:
        student = output / f'stfar_student/seed{seed}'
        if not (student/'SUCCESS.json').is_file():
            continue
        preflight = json.loads((work/f'inputs/clipart/CPU_PREFLIGHT_{seed}.json').read_bytes())
        test_hash = sha256(test_list.read_bytes()).hexdigest()
        if (preflight['status'] != 'stfar_clipart_cpu_preflight_verified' or preflight['seed'] != seed
                or preflight['training_images'] != 500 or preflight['endpoint_images'] != 500
                or preflight['epochs'] != 10 or preflight['test_list_sha256'] != test_hash):
            raise ValueError('Missing original epoch-10 Clipart preflight evidence')
        source = validated(output/f'stfar_source/seed{seed}', 'source', seed, test_hash)
        final = validated(student, 'student', seed, test_hash)
        records.append(row('Clipart', 'STFAR', seed, METRIC, fixed_source if source is None else source, final))
    return records


if __name__ == '__main__':
    pairs = collect()
    summaries = summarize(pairs)
    if summaries:
        write(ROOT/'tables/s2_stfar_clipart_by_seed.csv', pairs)
        write(ROOT/'tables/s2_stfar_clipart_endpoint_summary.csv', summaries)
    print(f'{len(pairs) - 1} added STFAR Clipart endpoints verified')
