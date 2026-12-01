"""Prepare the official Clipart STFAR epoch-10 endpoint for the missing seeds."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from preflight_stfar_dawn import relocate, tensors
from source_edit import replace_once
from s1_checkpoint import atomic_write


from study_paths import study_root


ROOT = Path(__file__).resolve().parents[1]
HISTORY = study_root(ROOT)
WORK = ROOT / 'experiments/S2'
WEIGHTS = HISTORY / 'checkpoints/stfar/model_weight/res50_voc.pth'
WEIGHT_SHA = '11e8c378e637d14f53e2a843851050ac48fe317024a17f644fe34d63943e1d64'
SEEDS = (20261010, 20261011)


def prepare_evaluation(role, filename):
    archived = (HISTORY / 'scripts' / filename).read_bytes()
    script = archived.decode('utf-8-sig').replace('\r\n', '\n')
    script = replace_once(script, 'ROOT=Path(__file__).resolve().parents[1]',
                          "ROOT=Path(os.environ['TTA_S2_INPUT']).resolve()")
    script = replace_once(script, 'from pathlib import Path',
                          'from hashlib import sha256\nfrom pathlib import Path\nfrom s1_checkpoint import atomic_write')
    if role == 'source':
        script = replace_once(script, 'def main():\n', 'def main():\n    import argparse\n'
                              "    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True);args=parser.parse_args()\n")
        script = replace_once(script, "ROOT/'STFAR/pretrain/res50_voc.pth'", "ROOT/'checkpoints/stfar/model_weight/res50_voc.pth'")
        old_output = "    out=ROOT/'results/baselines/stfar_clipart_seed20261009'; out.mkdir(parents=True,exist_ok=True)\n"
    else:
        script = replace_once(script, 'parser.add_argument("--branch",choices=["student","teacher"],required=True);args=parser.parse_args()',
                              "parser.add_argument('--seed',type=int,required=True);args=parser.parse_args();args.branch='student'")
        script = replace_once(script, "ROOT/'results/stfar/clipart_persistent_seed20261009/epoch_10.pth'",
                              "output_root/f'results/stfar/clipart_persistent_seed{args.seed}/epoch_10.pth'")
        old_output = "    out=ROOT/('results/stfar/clipart_fixed_epoch10_'+args.branch); out.mkdir(parents=True,exist_ok=True)\n"
    script = replace_once(script, old_output, "    if len(dataset)!=500:raise ValueError('Official Clipart test needs 500 images')\n")
    script = replace_once(script, "    os.chdir(ROOT/'STFAR')", f"""    if args.seed not in (20261010,20261011):raise ValueError('Expected one of the two pending Clipart seeds')
    output_root=Path(os.environ['TTA_S2_OUTPUT']).resolve()
    out=output_root/'results/clipart/stfar_{role}'/f'seed{{args.seed}}'
    if (out/'SUCCESS.json').is_file():
        receipt=json.loads((out/'SUCCESS.json').read_bytes())
        if receipt['seed']!=args.seed or receipt['endpoint_role']!='{role}' or receipt['images']!=500:
            raise ValueError('Existing Clipart receipt has different scope')
        print('Preserved completed Clipart {role} evaluation',flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    os.chdir(ROOT/'STFAR')""")
    script = replace_once(script, 'random.seed(20261009); np.random.seed(20261009); torch.manual_seed(20261009)',
                          'random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)')
    script = replace_once(script, 'seed=20261009,inference_seconds=', 'seed=args.seed,inference_seconds=')
    script = replace_once(script, "    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')",
                          f"    metrics['endpoint_role']='{role}'\n"
                          "    metrics['test_list_sha256']=sha256((root/'ImageSets/Main/test.txt').read_bytes()).hexdigest()\n"
                          "    atomic_write(out/'metrics.json',json.dumps(metrics,indent=2).encode('utf-8'))")
    script = replace_once(script, "    (out/'SUCCESS.json').write_text(json.dumps({'status':'succeeded','metrics':'metrics.json','images':len(dataset)}))",
                          f"    atomic_write(out/'SUCCESS.json',json.dumps(dict(status='succeeded',metrics='metrics.json',images=len(dataset),seed=args.seed,endpoint_role='{role}')).encode('utf-8'))")
    content = f'# Historical source SHA-256: {sha256(archived).hexdigest()}\n' + script
    out = WORK / f'runners/evaluate_stfar_clipart_{role}.py'
    compile(content, str(out), 'exec')
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.read_text(encoding='utf-8') != content:
        raise ValueError(f'Different prepared Clipart evaluator already exists: {out}')
    atomic_write(out, content.encode('utf-8'))


def assert_unlabeled(packet, torch, container):
    if isinstance(packet, container):
        assert_unlabeled(packet.data, torch, container)
    elif isinstance(packet, (list, tuple)):
        for item in packet:
            assert_unlabeled(item, torch, container)
    elif isinstance(packet, dict):
        for key, data in packet.items():
            if key in ('gt_bboxes', 'gt_labels', 'gt_bboxes_ignore'):
                if any(t.numel() for t in tensors(data, torch, container)):
                    raise ValueError('Native adaptation packet contains labeled objects')
            else:
                assert_unlabeled(data, torch, container)


def preflight():
    import torch
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmcv.utils import import_modules_from_strings
    from ssod.datasets import build_dataloader, build_dataset
    from ssod.utils import patch_config

    native = HISTORY / 'STFAR'
    split = HISTORY / 'data/clipart/ImageSets/Main/test.txt'
    ids = split.read_text(encoding='utf-8-sig').split()
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError('Original Clipart split is incomplete or unordered')
    root = split.parents[2]
    if any(not (root/'JPEGImages'/f'{image_id}.jpg').is_file() or not (root/'Annotations'/f'{image_id}.xml').is_file()
           for image_id in ids):
        raise FileNotFoundError('Clipart official test images or VOC annotations are still incomplete')

    digest = sha256()
    with WEIGHTS.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHT_SHA:
        raise ValueError('Staged VOC source does not match the historical pretrain file')

    assessment = Config.fromfile(str(native/'configs/tta/res50_clipart_stfar.py'))
    import_modules_from_strings(**assessment.custom_imports)
    test = build_dataset(dict(type='ClipartDataset', ann_file=str(split), img_prefix=str(root),
                              pipeline=assessment.test_pipeline, test_mode=True))
    if [str(info['id']) for info in test.data_infos] != ids:
        raise ValueError('Native test loader changed original Clipart evaluation order')

    source = HISTORY / 'configs/stfar_clipart_windows.py'
    for seed in SEEDS:
        original = Config.fromfile(str(source))
        config = Config(relocate(original._cfg_dict.to_dict()), filename=original.filename)
        config.load_from = WEIGHTS.as_posix()
        config.seed = seed
        config.work_dir = (WORK / f'results/stfar/clipart_persistent_seed{seed}').as_posix()
        if (config.runner.max_epochs != 10 or config.data.samples_per_gpu != 2 or config.data.workers_per_gpu != 0
                or 'LoadAnnotations' in repr(config.data.train.pipeline) or config.data.train.filter_empty_gt
                or any(Path(stage.ann_file) != split for stage in (config.data.train, config.data.val, config.data.test))):
            raise ValueError('Local Clipart configuration does not match the original ten-epoch protocol')
        output = WORK / f'configs/stfar_clipart_seed{seed}.py'
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(output, config.pretty_text.encode('utf-8'))
        config = patch_config(Config.fromfile(str(output)))
        import_modules_from_strings(**config.custom_imports)
        dataset = build_dataset(config.data.train)
        if [str(info['id']) for info in dataset.data_infos] != ids:
            raise ValueError('Native adaptation loader changed original Clipart image order')
        loader = build_dataloader(dataset, 2, 0, len(config.gpu_ids), dist=False, seed=seed, shuffle=False,
                                  sampler_cfg=config.data.get('sampler', {}).get('train', {}))
        packet = next(iter(loader))
        items = list(tensors(packet, torch, DataContainer))
        assert_unlabeled(packet, torch, DataContainer)
        if len(loader) != 250 or not items or any(item.device.type != 'cpu' for item in items) or torch.cuda.is_initialized():
            raise ValueError('Native Clipart CPU packet preflight failed')
        receipt = dict(status='stfar_clipart_cpu_preflight_verified', seed=seed, training_images=500, endpoint_images=500,
                       packets_per_epoch=250, epochs=10, test_list_sha256=sha256(split.read_bytes()).hexdigest(),
                       source_weight_sha256=WEIGHT_SHA, config_sha256=sha256(output.read_bytes()).hexdigest())
        audit = WORK / 'inputs/clipart'
        audit.mkdir(parents=True, exist_ok=True)
        atomic_write(audit/f'CPU_PREFLIGHT_{seed}.json', json.dumps(receipt, indent=2).encode('utf-8'))
        print(f'Clipart {seed}: original 500-image split, unlabeled CPU packet, 10 epochs')


if __name__ == '__main__':
    for role, filename in [('source', 'run_stfar_clipart_source.py'), ('student', 'evaluate_stfar_final_snapshot.py')]:
        prepare_evaluation(role, filename)
    sys.path[:0] = [str(HISTORY / 'STFAR/thirdparty/mmdetection'), str(HISTORY / 'STFAR')]
    preflight()
