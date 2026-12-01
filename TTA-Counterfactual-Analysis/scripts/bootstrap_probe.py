"""Paired image bootstrap and threshold-level object fates from saved COCO detections."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluator(annotation, detections, ids, categories, full=False):
    gt = COCO()
    gt.dataset = annotation
    gt.createIndex()
    if detections:
        dt = gt.loadRes([dict(row) for row in detections])
    else:
        dt = COCO()
        dt.dataset = dict(images=annotation['images'], categories=annotation['categories'], annotations=[])
        dt.createIndex()
    ev = COCOeval(gt, dt, 'bbox')
    ev.params.imgIds = list(ids)
    ev.params.catIds = categories
    if not full:
        ev.params.areaRng = [ev.params.areaRng[0]]
        ev.params.areaRngLbl = ['all']
        ev.params.maxDets = [100]
    ev.evaluate()
    return ev


class CachedAP:
    def __init__(self, ev, thresholds):
        self.groups = []
        self.by_image = {threshold: {} for threshold in thresholds}
        n = len(ev.params.imgIds)
        for category in range(len(ev.params.catIds)):
            block = ev.evalImgs[category * n:(category + 1) * n]
            gt_count = np.array([np.count_nonzero(~row['gtIgnore'].astype(bool)) if row else 0 for row in block])
            if not gt_count.any():
                continue
            for row in block:
                if row is None:
                    continue
                for threshold in thresholds:
                    scores = [ev.cocoDt.anns[int(match)]['score'] if match else -1. for match in row['gtMatches'][0]]
                    self.by_image[threshold].update((gid, score >= threshold) for gid, score, ignored in zip(row['gtIds'], scores, row['gtIgnore']) if not ignored)
            empty_scores = np.empty(0)
            empty_flags = np.empty((10, 0), dtype=bool)
            scores = [np.asarray(row['dtScores']) if row else empty_scores for row in block]
            match = [row['dtMatches'] > 0 if row else empty_flags for row in block]
            ignore = [row['dtIgnore'] if row else empty_flags for row in block]
            det = [np.concatenate([tp & ~ign, ~tp & ~ign]) for tp, ign in zip(match, ignore)]
            self.groups.append((gt_count, scores, det))

    def ap(self, multiplicity):
        category_ap = []
        for gt_count, score, flags in self.groups:
            npos = gt_count @ multiplicity
            if not npos:
                continue
            # Each duplicate image contributes its entire score-ordered detection block.
            # Stable merging preserves equal-score order, including ties inside copies.
            selected = np.repeat(np.arange(len(multiplicity)), multiplicity)
            order = np.argsort(-np.concatenate([score[i] for i in selected]), kind='stable')
            if not order.size:
                category_ap.append(0.)
                continue
            flags_combined = np.concatenate([flags[i] for i in selected], axis=1)[:, order]
            tp, fp = np.split(np.cumsum(flags_combined, axis=1), 2)
            precision = tp / (tp + fp + np.spacing(1))
            precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            recall = tp / npos
            targets = np.linspace(0, 1, 101)
            precision = np.pad(precision, ((0, 0), (0, 1)))
            category_ap.append(np.mean([pr[np.searchsorted(re, targets, side='left')] for re, pr in zip(recall, precision)]))
        return 100 * np.mean(category_ap) if category_ap else np.nan


def reference_ap(annotation, detections, ids, categories):
    ev = evaluator(annotation, detections, ids, categories, full=True)
    ev.accumulate()
    ev.summarize()
    return 100 * ev.stats[0]


def replicate_images(annotation, detections, ids, draws):
    image_map = {row['id']: row for row in annotation['images']}
    images, boxes, predictions = [], [], []
    for new_id, source_idx in enumerate(np.sort(draws), 1):
        old_id = ids[source_idx]
        images.append(dict(image_map[old_id], id=new_id))
        for row in annotation['annotations']:
            if row['image_id'] == old_id:
                boxes.append(dict(row, image_id=new_id, id=len(boxes) + 1))
        predictions.extend(dict(row, image_id=new_id) for row in detections if row['image_id'] == old_id)
    return dict(annotation, images=images, annotations=boxes), predictions


def fates(branches):
    output = {}
    for threshold in (.3, .5, .7):
        for name, first, second in [('update_vs_skip', 'skip', 'update'), ('repeat_vs_update', 'update', 'repeat_update')]:
            before = branches[first].by_image[threshold]
            after = branches[second].by_image[threshold]
            assert before.keys() == after.keys()
            missed = sum(before[gt] and not after[gt] for gt in before)
            recovered = sum(after[gt] and not before[gt] for gt in before)
            prefix = f'{name}_{int(threshold * 10)}'
            output.update({f'{prefix}_n': len(before), f'{prefix}_newly_missed': missed,
                           f'{prefix}_recovered': recovered, f'{prefix}_flip_fraction': (missed + recovered) / len(before)})
    return output


def event(job):
    row, source, output, replicates, checks = job
    flow, candidate = row['flow'], row['candidate']
    result_path = output / f'{flow}_{candidate}.json'
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous['draws'] == replicates and previous['reference_checks'] == checks:
            return previous
    folder = source / 'results/update_utility_formal50' / flow
    manifest = json.loads((folder / 'manifest.json').read_text())
    ids = sorted(manifest['probe_image_ids'])
    assert not set(ids) & set(manifest['stream_image_ids']) and len(ids) == row['probe_images']
    condition = row['condition']
    if condition.startswith('coco_'):
        annotation_file = source / 'data/coco/annotations/instances_val2017.json'
    else:
        protocol = source / 'configs' / f'formal50_{condition}_adapter.json'
        annotation_file = source / json.loads(protocol.read_text())['ann']
    base = json.loads(annotation_file.read_text())
    categories = [entry['id'] for entry in base['categories']]
    if condition in ('dawn_sand', 'exdark_low_light'):
        categories = json.loads(annotation_file.with_name('AUDIT.json').read_text())['evaluation_category_ids']
    ids_set = set(ids)
    annotation = dict(base, images=[r for r in base['images'] if r['id'] in ids_set],
                      annotations=[r for r in base['annotations'] if r['image_id'] in ids_set])
    detections, branches = {}, {}
    original = json.loads(row['branch_metrics'])
    keys = ('update', 'skip', 'repeat_update')
    stable_seed = int.from_bytes(hashlib.sha256(f'20261127/{flow}/{candidate}'.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(stable_seed)
    sizes = np.ones(len(ids), dtype=int)
    with redirect_stdout(io.StringIO()):
        for name in keys:
            raw = json.loads((folder / f'event_{candidate}_{name}.json').read_text())
            assert {p['image_id'] for p in raw} <= ids_set
            detections[name] = [d for d in raw if d['category_id'] in categories]
            branches[name] = CachedAP(evaluator(annotation, detections[name], ids, categories), (.3, .5, .7))
            np.testing.assert_allclose(branches[name].ap(sizes), original[name]['AP95_pp'], atol=1e-10, rtol=0)
        for _ in range(checks):
            draw = rng.integers(0, len(ids), len(ids))
            weights = np.bincount(draw, minlength=len(ids))
            for name in ('update', 'skip'):
                repeated_gt, repeated_dt = replicate_images(annotation, detections[name], ids, draw)
                baseline = reference_ap(repeated_gt, repeated_dt, range(1, len(ids) + 1), categories)
                np.testing.assert_allclose(branches[name].ap(weights), baseline, atol=1e-10, rtol=0)
    fate = fates(branches)
    recorded_fate = json.loads(row['fates'])
    assert fate['update_vs_skip_5_newly_missed'] == recorded_fate['newly_missed']
    assert fate['update_vs_skip_5_recovered'] == recorded_fate['recovered']
    # Reset after independent validation so draw count and validation do not change the analysis seed.
    rng = np.random.default_rng(stable_seed)
    differences = np.empty(replicates)
    for i in range(replicates):
        weights = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        differences[i] = branches['update'].ap(weights) - branches['skip'].ap(weights)
    low, high = np.quantile(differences, [.025, .975])
    classification = 'beneficial' if low > 0 else 'harmful' if high < 0 else 'inconclusive'
    result = dict(flow=flow, candidate=candidate, method=row['method'], seed=row['seed'], condition=row['condition'],
                  original_utility_pp=row['U_AP95_pp'], original_class=row['robust_sign'],
                  draws=replicates, rng_seed=stable_seed, reference_checks=checks, bootstrap_mean_pp=float(differences.mean()),
                  bootstrap_median_pp=float(np.median(differences)), lower_pp=float(low), upper_pp=float(high),
                  positive_support=float((differences > 0).mean()), negative_support=float((differences < 0).mean()),
                  bootstrap_label=classification, joint_label='inconclusive' if classification != row['robust_sign'] else classification, **fate)
    temporary = result_path.with_suffix('.partial')
    temporary.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    temporary.replace(result_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--condition', default='dawn_sand')
    parser.add_argument('--method', choices=('amrod', 'stfar'))
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--checks', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.draws < 1 or args.checks < 0 or args.workers < 1:
        parser.error('Draws and worker count must be positive and checks must be nonnegative')
    records = args.output / 'events'
    records.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.events, float_precision='round_trip')
    selected = df.valid & df.condition.eq(args.condition)
    if args.method:
        selected &= df.method.eq(args.method)
    rows = df.loc[selected].to_dict('records')[:args.limit]
    if not rows:
        parser.error('No valid events selected')
    jobs = [(r, args.source, records, args.draws, args.checks) for r in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        results = []
        for item in pool.map(event, jobs):
            results.append(item)
            if len(results) == 1 or len(results) % 10 == 0:
                print(f'Completed {len(results)}/{len(rows)}', flush=True)
    table = pd.DataFrame(results)
    table.to_csv(args.output / 'paired_bootstrap.csv', index=False)
    table.groupby(['method', 'original_class', 'bootstrap_label']).size().rename('events').to_csv(args.output / 'classification_transitions.csv')


if __name__ == '__main__':
    main()
