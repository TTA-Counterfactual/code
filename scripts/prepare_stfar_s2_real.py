"""Prepare the original STFAR DAWN and ExDark endpoint protocol for new seeds."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import sys

from preflight_stfar_dawn import relocate, tensors
from source_edit import replace_once
from s1_checkpoint import atomic_write, remap_dawn


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
HISTORY = study_root(ROOT)
WORK = ROOT / 'experiments/S2'
DOMAINS = {'dawn': 1027, 'dawn_sand': 323, 'exdark': 2563}
SEEDS = (20261010, 20261011)
SAND_SEMANTIC_SHA256 = 'dd2bd01354532f356cdf56ed1dc647c7f275bf6dae48a118a63f5c74bfff6a36'


def write_json(path, data):
    atomic_write(path, (json.dumps(data, indent=2) + '\n').encode('utf-8'))


def prepare_assessment():
    source = HISTORY / 'scripts/run_new_domain_endpoint.py'
    original = source.read_bytes()
    script = original.decode('utf-8-sig').replace('\r\n', '\n')
    script = replace_once(script, 'from pathlib import Path',
                          'from pathlib import Path\nfrom preflight_stfar_dawn import relocate\nfrom s1_checkpoint import atomic_write, remap_dawn')
    script = replace_once(script, 'R=Path(__file__).resolve().parents[1]',
                          "R=Path(os.environ['TTA_S2_INPUT']).resolve()")
    script = replace_once(script, "p.add_argument('--dataset',required=True)",
                          "p.add_argument('--dataset',choices=('dawn','exdark'),required=True)")
    script = replace_once(script, "choices=['stfar_source','stfar_student','stfar_teacher','amrod_source','amrod','amrod_student','amrod_teacher']",
                          "choices=['stfar_source','stfar_student']")
    script = replace_once(script, "assert torch.cuda.is_available();assert ('stfar_env' if a.method.startswith('stfar') else 'amrod_env') in sys.executable.lower()",
                          "if a.seed not in (20261010,20261011):raise ValueError('Expected a pending Table 2 seed')\n"
                          "assert torch.cuda.is_available() and 'stfar_env' in sys.executable.lower()")
    if script.count("prepared/'SUCCESS.json'") != 2:
        raise ValueError('Unexpected archived real-domain audit checks')
    script = script.replace("prepared/'SUCCESS.json'", "prepared/'AUDIT.json'")
    script = replace_once(script, "out=R/'results/real_domains'/a.dataset/a.method/f'seed{a.seed}';out.mkdir(parents=True,exist_ok=True)",
                          "ann['images']=remap_dawn(ann['images'],R)\n"
                          "output_root=Path(os.environ['TTA_S2_OUTPUT']).resolve()\n"
                          "out=output_root/'results/real_domains'/a.dataset/a.method/f'seed{a.seed}';out.mkdir(parents=True,exist_ok=True)")
    script = replace_once(script, "cfg=Config.fromfile(str(R/'configs/stfar_coco_c_gaussian_noise.py'));model=build_detector(cfg.model)",
                          "native=Config.fromfile(str(R/'configs/stfar_coco_c_gaussian_noise.py'))\n"
                          "    cfg=Config(relocate(native._cfg_dict.to_dict()),filename=native.filename);model=build_detector(cfg.model)")
    script = replace_once(script, "else R/'results/stfar'/f'{a.dataset}_seed{a.seed}'/'epoch_1.pth'",
                          "else output_root/'results/stfar'/f'{a.dataset}_seed{a.seed}'/'epoch_1.pth'")
    script = replace_once(script, "(out/'metrics.json').write_text(json.dumps(payload,indent=2));(out/'SUCCESS.json').write_text(json.dumps(payload,indent=2))",
                          "atomic_write(out/'metrics.json',json.dumps(payload,indent=2).encode('utf-8'))\n"
                          "atomic_write(out/'SUCCESS.json',json.dumps(payload,indent=2).encode('utf-8'))")
    result = f'# Historical source SHA-256: {sha256(original).hexdigest()}\n' + script
    output = WORK / 'runners/run_stfar_real_endpoint.py'
    compile(result, str(output), 'exec')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and output.read_text(encoding='utf-8') != result:
        raise ValueError(f'Different STFAR endpoint adapter already exists: {output}')
    atomic_write(output, result.encode('utf-8'))


def prepare_sand():
    prepared = HISTORY / 'data/dawn/prepared'
    source = json.loads((prepared / 'instances_test.json').read_bytes())
    audit = json.loads((prepared / 'AUDIT.json').read_bytes())
    images = [row for row in source['images'] if row['subset'] == 'sand']
    identities = {row['id'] for row in images}
    annotations = [row for row in source['annotations'] if row['image_id'] in identities]
    stable = dict(images=[{**row, 'file_name': PurePosixPath(row['file_name'].replace('\\', '/')).name}
                          for row in images], annotations=annotations, categories=source['categories'])
    digest = sha256(json.dumps(stable, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (len(identities) != 323 or len(annotations) != 2235 or digest != SAND_SEMANTIC_SHA256
            or audit['status'] != 'succeeded' or audit['evaluation_category_ids'] != [1, 2, 3, 4, 6, 7, 8]):
        raise ValueError('Prepared DAWN data differ from the archived 323-image Sand endpoint')
    images = remap_dawn(images, HISTORY)
    if any(not Path(row['file_name']).is_file() for row in images):
        raise FileNotFoundError('The DAWN Sand endpoint images must be staged locally')
    output = WORK / 'inputs/dawn_sand'
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'instances_test.json', dict(images=images, annotations=annotations,
                                                    categories=source['categories']))
    write_json(output / 'AUDIT.json', dict(status='succeeded', dataset='dawn', images=len(images),
                                        evaluation_category_ids=audit['evaluation_category_ids'],
                                        semantic_annotation_sha256=digest))


def prepare_training(domain, seed):
    import torch
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmcv.utils import import_modules_from_strings
    from ssod.datasets import build_dataloader, build_dataset
    from ssod.utils import patch_config

    native_domain = 'dawn' if domain == 'dawn_sand' else domain
    native_annotation = (WORK / 'inputs/dawn_sand/instances_test.json' if domain == 'dawn_sand'
                         else HISTORY / f'data/{domain}/prepared/instances_test.json')
    digest = sha256(native_annotation.read_bytes()).hexdigest()
    annotation = json.loads(native_annotation.read_bytes())
    annotation['images'] = remap_dawn(annotation['images'], HISTORY)
    images = annotation['images']
    order = [row['id'] for row in images]
    if (len(set(order)) != DOMAINS[domain] or len(order) != DOMAINS[domain]
            or any(not Path(row['file_name']).is_file() for row in images)):
        raise ValueError(f'Missing an image from the native {domain} Table 2 stream')

    derived = WORK / 'inputs' / domain
    derived.mkdir(parents=True, exist_ok=True)
    adaptation = derived / 'images_only.json'
    evaluation = derived / ('validation.json' if domain == 'dawn_sand' else 'instances_test.json')
    write_json(adaptation, dict(images=images, categories=annotation['categories'], annotations=[]))
    write_json(evaluation, annotation)

    archived = HISTORY / f'configs/stfar_{native_domain}_native.py'
    source = Config.fromfile(str(archived))
    cfg = Config(relocate(source._cfg_dict.to_dict()), filename=source.filename)
    cfg.data.train.ann_file = adaptation.as_posix()
    cfg.data.val.ann_file = cfg.data.test.ann_file = evaluation.as_posix()
    cfg.work_dir = (WORK / f'results/stfar/{domain}_seed{seed}').as_posix()
    cfg.seed = seed
    if ('LoadAnnotations' in repr(cfg.data.train.pipeline) or cfg.data.train.filter_empty_gt
            or cfg.data.samples_per_gpu != 2 or cfg.data.workers_per_gpu != 0
            or cfg.runner.max_epochs != 1 or not Path(cfg.load_from).is_file()):
        raise ValueError(f'Local configuration does not preserve the native {domain} protocol')
    output = WORK / f'configs/stfar_{domain}_seed{seed}.py'
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, cfg.pretty_text.encode('utf-8'))

    cfg = patch_config(Config.fromfile(str(output)))
    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg.custom_imports)
    dataset = build_dataset(cfg.data.train)
    if dataset.img_ids != order or any(dataset.get_ann_info(i)['bboxes'].size for i in range(len(dataset))):
        raise ValueError(f'Native {domain} loader changed image order or received annotations')
    loader = build_dataloader(dataset, cfg.data.samples_per_gpu, cfg.data.workers_per_gpu, len(cfg.gpu_ids),
                              dist=False, seed=seed, shuffle=False,
                              sampler_cfg=cfg.data.get('sampler', {}).get('train', {}))
    packet = list(tensors(next(iter(loader)), torch, DataContainer))
    if (len(loader) != (DOMAINS[domain] + 1) // 2 or not packet
            or any(tensor.device.type != 'cpu' for tensor in packet) or torch.cuda.is_initialized()):
        raise ValueError(f'Native {domain} CPU packet preflight failed')
    receipt = dict(status='stfar_s2_cpu_loader_verified', domain=domain, seed=seed, images=len(order),
                   ordered_unlabeled_packets=len(loader), original_annotation_sha256=digest,
                   archived_config_sha256=sha256(archived.read_bytes()).hexdigest(),
                   config_sha256=sha256(output.read_bytes()).hexdigest())
    write_json(derived / f'CPU_PREFLIGHT_{seed}.json', receipt)
    print(f'{domain} {seed}: {len(order)} images in {len(loader)} ordered unlabeled packets', flush=True)


if __name__ == '__main__':
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('domain', choices=DOMAINS)
    arguments.add_argument('seed', choices=(20261009, *SEEDS), nargs='?', type=int)
    arguments.add_argument('--inputs-only', action='store_true', help='Materialize the local DAWN Sand evaluation split')
    args = arguments.parse_args()
    if args.inputs_only and args.domain != 'dawn_sand':
        arguments.error('--inputs-only requires dawn_sand')
    if not args.inputs_only and (args.seed is None or (args.seed not in SEEDS and args.domain != 'dawn_sand')):
        arguments.error('Choose a seed assigned to the requested native endpoint')
    if args.domain == 'dawn_sand':
        prepare_sand()
    if args.inputs_only:
        raise SystemExit(0)
    sys.path[:0] = [str(HISTORY / 'STFAR/thirdparty/mmdetection'), str(HISTORY / 'STFAR')]
    if args.domain != 'dawn_sand':
        prepare_assessment()
    prepare_training(args.domain, args.seed)
