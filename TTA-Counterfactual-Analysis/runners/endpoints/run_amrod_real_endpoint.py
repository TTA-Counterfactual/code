# Historical source SHA-256: 41ea7ff0febfb601deea3ddc1fd52744e27d25da7c28e228c7d4cb7324dadbba
"""Native GPU endpoints on audited real domains; source heads are unchanged."""
import argparse,json,os,sys,time,random,gc
from hashlib import sha256
from pathlib import Path
from s1_checkpoint import atomic_write, remap_dawn
import numpy as np,torch
R=Path(os.environ['TTA_S2_INPUT']).resolve()
os.environ['DETECTRON2_DATASETS']=str(R/'data')
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('dawn','exdark'),required=True);p.add_argument('--method',choices=['amrod_source','amrod','amrod_student'],required=True);p.add_argument('--seed',type=int,default=20261009);p.add_argument('--preflight',action='store_true');a=p.parse_args()
scope=json.loads((R/'configs/final_dataset_scope.json').read_text())
assert a.dataset.lower() in [x.lower() for x in scope['final_datasets']], 'Dataset is outside the recorded endpoint protocol'
prepared=R/'data'/a.dataset/'prepared';assert (prepared/'AUDIT.json').exists()
ann=json.loads((prepared/'instances_test.json').read_text());audit=json.loads((prepared/'AUDIT.json').read_text());cats=ann['categories'];assert len(cats)==80
ann['images'] = remap_dawn(ann['images'], R)
image_count = {'dawn': 1027, 'exdark': 2563}[a.dataset]
if (audit['status'] != 'succeeded' or audit['images'] != image_count or len(ann['images']) != image_count
        or len({row['id'] for row in ann['images']}) != image_count
        or any(not Path(row['file_name']).is_file() for row in ann['images'])):
    raise ValueError('Archived Table 2 image scope is unavailable')
if a.preflight:
    for relative in ('checkpoints/amrod_coco_r50_fpn_1x.pkl', 'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'):
        if not (R / relative).is_file():
            raise FileNotFoundError(relative)
    print(f'{a.dataset}: {image_count} ordered images, categories {audit["evaluation_category_ids"]}')
    raise SystemExit(0)
if a.seed not in (20261010, 20261011):
    raise ValueError('Expected a pending Table 2 seed')
assert torch.cuda.is_available() and 'amrod_env' in sys.executable.lower()
output_root = Path(os.environ['TTA_S2_OUTPUT']).resolve()
out = output_root / 'results/real_domains' / a.dataset / a.method / f'seed{a.seed}'
out.mkdir(parents=True, exist_ok=True)
if (out/'SUCCESS.json').exists():print('Preserved completed endpoint');raise SystemExit(0)
random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.reset_peak_memory_stats()
if a.method.startswith('stfar'):
    sys.path.insert(0,str(R/'STFAR'));import tta
    from mmcv import Config
    from mmdet.models import build_detector
    from mmdet.apis import inference_detector
    cfg=Config.fromfile(str(R/'configs/stfar_coco_c_gaussian_noise.py'));model=build_detector(cfg.model)
    weight=R/'checkpoints/stfar/model_weight/res50_coco.pth' if a.method=='stfar_source' else R/'results/stfar'/f'{a.dataset}_seed{a.seed}'/'epoch_1.pth'
    ck=torch.load(weight,map_location='cpu');params=ck.get('state_dict',ck)
    branch='teacher.' if a.method=='stfar_teacher' else 'student.'
    if any(k.startswith(branch) for k in params):params={k[len(branch):]:v for k,v in params.items() if k.startswith(branch)}
    missing,extra=model.load_state_dict(params,strict=False);assert not extra and all('contrastive_head' in k or k.endswith('.scale') for k in missing)
    model=model.cuda().eval();model.cfg=cfg;model.CLASSES=tuple(c['name'] for c in cats)
else:
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetMapper
    from detectron2.utils.events import EventStorage
    cfg=get_cfg();cfg.merge_from_file(str(R/'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES=80;cfg.MODEL.WEIGHTS=str(R/'checkpoints/amrod_coco_r50_fpn_1x.pkl');cfg.OUTPUT_DIR=str(out)
    cfg.INPUT.MIN_SIZE_TEST=800;cfg.INPUT.MAX_SIZE_TEST=1333;cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=.001;cfg.TEST.DETECTIONS_PER_IMAGE=100
    cfg.DATASETS.TEST=('fog',);cfg.MODEL.META_ARCHITECTURE='AMROD' if a.method=='amrod' else 'GeneralizedRCNN';cfg.freeze();model=build_model(cfg)
    if a.method!='amrod':
        if a.method=='amrod_source':DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
        else:
            state=torch.load(output_root/'results/real_domains'/a.dataset/'amrod'/f'seed{a.seed}'/'final_prediction_state.pth',map_location='cpu')
            model.load_state_dict(state['teacher' if a.method=='amrod_teacher' else 'student'],strict=True)
        model.eval()
    mapper=DatasetMapper(cfg,is_train=False);storage=EventStorage();storage.__enter__()
(out/'config.txt').write_text(cfg.pretty_text if a.method.startswith('stfar') else cfg.dump())
records = []
durations = []
signals = []
skips = completed = 0
checkpoint = out / 'native_state.pt'
protocol = dict(dataset=a.dataset, seed=a.seed, method=a.method, images=image_count,
                annotation_sha256=sha256((prepared/'instances_test.json').read_bytes()).hexdigest(),
                audit_sha256=sha256((prepared/'AUDIT.json').read_bytes()).hexdigest())
if a.method == 'amrod':
    from amrod_full_state import capture, restore
    if checkpoint.is_file():
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model, saved = restore(checkpoint.read_bytes())
        progress = saved['manifest']
        completed = saved['cursor']
        if (saved['config'] != cfg.dump() or progress['protocol'] != protocol
                or not 0 < completed <= image_count or len(progress['signals']) != completed
                or len(progress['durations']) != completed):
            raise ValueError('Checkpoint does not belong to this Table 2 endpoint')
        records, durations, signals, skips = [progress[key] for key in ('records', 'durations', 'signals', 'skips')]
        del progress, saved
        print(f'Resuming native adaptation after {completed} images', flush=True)
with (out/'signals.jsonl').open('w') as stream:
    for signal in signals:
        stream.write(json.dumps(signal)+'\n')
    for index,info in enumerate(ann['images'][completed:], completed):
        torch.cuda.synchronize();start=time.perf_counter()
        if a.method.startswith('stfar'):
            result=inference_detector(model,info['file_name'])
            for cls,bs in enumerate(result):
                for b in bs:records.append(dict(image_id=info['id'],category_id=cats[cls]['id'],bbox=[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])],score=float(b[4])))
        else:
            inp=mapper(dict(file_name=info['file_name'],height=info['height'],width=info['width'],image_id=info['id']));assert 'instances' not in inp and 'annotations' not in inp
            before=getattr(model,'stop_count',0)
            if a.method=='amrod':result=model([inp])
            else:
                with torch.no_grad():result=model([inp])
            inst=result[0]['instances'].to('cpu')
            for b,score,cls in zip(inst.pred_boxes.tensor.tolist(),inst.scores.tolist(),inst.pred_classes.tolist()):records.append(dict(image_id=info['id'],category_id=cats[cls]['id'],bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=score))
            if a.method=='amrod':
                rejected=model.stop_count>before;skips+=int(rejected)
                signal = dict(image_id=info['id'], index=index, monitor_skip=rejected, score_em=float(model.score_em),
                              thresholds=[float(x) for x in model.thresholds], iter=model.iter)
                signals.append(signal)
                stream.write(json.dumps(signal)+'\n')
                stream.flush()
        torch.cuda.synchronize();durations.append(time.perf_counter()-start)
        if a.method == 'amrod' and ((index + 1) % 100 == 0 or index + 1 == image_count):
            progress = dict(protocol=protocol, records=records, durations=durations, signals=signals, skips=skips)
            atomic_write(checkpoint, capture(model, index + 1, cfg.dump(), progress))
        if index%25==0:print(a.dataset,a.method,index+1,'/',len(ann['images']),flush=True)
if a.method == 'amrod':
    temporary_state = out / 'final_prediction_state.pth.next'
    torch.save(dict(student=model.model.state_dict(), teacher=model.model_teacher.state_dict(),
                    scope='Prediction endpoint only, not full counterfactual state'), temporary_state)
    temporary_state.replace(out/'final_prediction_state.pth')
(out/'predictions.json').write_text(json.dumps(records))
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
gt=COCO(str(prepared/'instances_test.json'));dt=gt.loadRes(records);groups={'all':[x['id'] for x in ann['images']]}
for info in ann['images']:groups.setdefault(info['subset'],[]).append(info['id'])
metrics={}
for subset,imgids in groups.items():
    ev=COCOeval(gt,dt,'bbox');ev.params.catIds=audit['evaluation_category_ids'];ev.params.imgIds=imgids;ev.evaluate();ev.accumulate();ev.summarize()
    metrics[subset]=dict(images=len(imgids),AP50=float(ev.stats[1])*100,AP50_95=float(ev.stats[0])*100)
payload=dict(status='succeeded',dataset=a.dataset,method=a.method,seed=a.seed,images=len(ann['images']),subsets=metrics,monitor_skips=skips,allowed_updates=len(ann['images'])-skips if a.method=='amrod' else 0,
    forward_seconds=sum(durations),peak_allocated_bytes=torch.cuda.max_memory_allocated(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
    endpoint='native pre-update teacher online' if a.method=='amrod' else a.method,
    protocol='Intact official COCO80 head; category-subset COCO maxDet100 metrics; no GT in adaptation; inference/normal stream latency includes updates for AMROD')
payload['protocol_sha256'] = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
atomic_write(out/'metrics.json', json.dumps(payload, indent=2).encode('utf-8'))
atomic_write(out/'SUCCESS.json', json.dumps(payload, indent=2).encode('utf-8'))
print(json.dumps(payload,indent=2))
