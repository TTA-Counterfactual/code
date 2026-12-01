"""DAWN Sand AMROD pilot for larger-probe sensitivity on a disjoint split."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from dawn_probe_split import SEED, partition


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
PROJECT = study_root(ROOT)
OUTPUT = ROOT / 'experiments/B2/amrod_dawn_sand'


def write_json(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.path[:0] = [str(PROJECT / 'AMROD/detectron2'), str(PROJECT / 'scripts')]
    os.environ['DETECTRON2_DATASETS'] = str(PROJECT / 'data')
    import torch
    from detectron2 import _C
    from detectron2.config import get_cfg
    from detectron2.data import DatasetMapper
    from detectron2.modeling import build_model
    from detectron2.utils.events import EventStorage
    from amrod_full_state import capture, restore
    from formal50_amrod_dawn_sand import intervene, probe
    from bootstrap_probe import reference_ap

    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / 'SUCCESS.json').is_file():
        print('Verified completed pilot receipt exists.', flush=True)
        return
    start = time.monotonic()
    assert torch.cuda.is_available()
    Path(_C.__file__).resolve().relative_to(PROJECT.resolve())
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    ann_dir = PROJECT / 'data/dawn/prepared'
    anno = json.loads((ann_dir / 'instances_test.json').read_text())
    category_ids = json.loads((ann_dir / 'AUDIT.json').read_text())['evaluation_category_ids']
    images, manifest = partition(anno, PROJECT)
    manifest_path = OUTPUT / 'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        write_json(manifest_path, manifest)
    categories = anno['categories']
    small = set(manifest['probe_64_groups'])
    large = set(manifest['probe_96_groups'])
    endpoint = set(manifest['endpoint_ids'])
    split_ids = {'smaller': small, 'larger': large, 'endpoint': endpoint}
    reduced = {key: dict(anno, images=[images[i] for i in sorted(ids)], annotations=[row for row in anno['annotations'] if row['image_id'] in ids])
               for key, ids in split_ids.items()}

    def measure(key, predictions):
        ids = split_ids[key]
        filtered = [row for row in predictions if row['image_id'] in ids and row['category_id'] in category_ids]
        with redirect_stdout(io.StringIO()):
            return reference_ap(reduced[key], filtered, sorted(ids), category_ids)

    cfg = get_cfg()
    cfg.merge_from_file(str(PROJECT / 'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 80
    cfg.MODEL.WEIGHTS = str(PROJECT / 'checkpoints/amrod_coco_r50_fpn_1x.pkl')
    cfg.INPUT.MIN_SIZE_TEST = 800
    cfg.INPUT.MAX_SIZE_TEST = 1333
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = .001
    cfg.DATASETS.TEST = ('fog',)
    cfg.OUTPUT_DIR = str(OUTPUT / 'checkpoint_lookup')
    cfg.freeze()
    (OUTPUT / 'config.yaml').write_text(cfg.dump(), encoding='utf-8')
    mapper = DatasetMapper(cfg, is_train=False)
    print(f'AMROD runtime ready on {torch.cuda.get_device_name()}.', flush=True)
    checkpoint = OUTPUT / 'latest_state.pt'
    offset = 0
    with EventStorage():
        if checkpoint.exists():
            model, saved = restore(checkpoint.read_bytes())
            assert saved['manifest'] == manifest
            offset = saved['cursor']
            del saved
        else:
            model = build_model(cfg)
            baseline = probe(model, mapper, [images[i] for i in sorted(endpoint)], categories, PROJECT)
            write_json(OUTPUT / 'source_endpoint.json', dict(ap95_pp=measure('endpoint', baseline), images=len(endpoint)))
        print(f'Running the independent stream from step {offset + 1}.', flush=True)
        for cursor, image_id in enumerate(manifest['stream_ids'][offset:], offset + 1):
            source = images[image_id]
            inputs = mapper(dict(file_name=source['file_name'], image_id=image_id, height=source['height'], width=source['width']))
            assert 'annotations' not in inputs and 'instances' not in inputs
            if cursor in manifest['candidate_steps']:
                python_rng = random.getstate()
                numpy_rng = np.random.get_state()
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all()
                state = capture(model, cursor - 1, cfg, manifest)
                branch_predictions = {}
                branch_ap = {}
                for tag, policy in [('update', 'force'), ('skip', 'skip'), ('repeat_update', 'force')]:
                    copy, saved = restore(state)
                    del saved
                    updated = intervene(copy, dict(inputs, image=inputs['image'].clone()), policy)
                    feasible = updated if policy == 'force' else not updated
                    if feasible:
                        predictions = probe(copy, mapper, [images[i] for i in sorted(large)], categories, PROJECT)
                        branch_predictions[tag] = predictions
                        branch_ap[tag] = {group: measure(group, predictions) for group in ('smaller', 'larger')}
                    del copy
                del state
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state_all(cuda_rng)
                write_json(OUTPUT / f'event_{cursor:03d}.json', dict(cursor=cursor, image_id=image_id, ap=branch_ap, predictions=branch_predictions))
                print(f'Candidate {cursor}: {branch_ap}', flush=True)
            model([inputs])
            if cursor in manifest['candidate_steps']:
                interim = checkpoint.with_suffix('.partial')
                interim.write_bytes(capture(model, cursor, cfg, manifest))
                interim.replace(checkpoint)
        final = probe(model, mapper, [images[i] for i in sorted(endpoint)], categories, PROJECT)
        write_json(OUTPUT / 'SUCCESS.json', dict(elapsed_seconds=time.monotonic() - start,
                   completed_steps=len(manifest['stream_ids']), candidate_steps=manifest['candidate_steps'],
                   final_ap95_pp=measure('endpoint', final), endpoint_images=len(endpoint)))


if __name__ == '__main__':
    main()
