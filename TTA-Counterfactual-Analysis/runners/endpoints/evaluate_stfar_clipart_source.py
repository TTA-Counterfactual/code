# Historical source SHA-256: 028071d9a89455f71a0ec7dd4286529456a682ede985d06b726f474a88250ad6
import os, sys, json, time, pickle, random
from hashlib import sha256
from pathlib import Path
from s1_checkpoint import atomic_write
import numpy as np
import torch
ROOT=Path(os.environ['TTA_S2_INPUT']).resolve()
sys.path.insert(0,str(ROOT/'STFAR'))
from mmcv import Config
from mmdet.models import build_detector
from mmdet.apis import inference_detector
from mmdet.datasets import build_dataset
import tta
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True);args=parser.parse_args()
    if args.seed not in (20261010,20261011):raise ValueError('Expected one of the two pending Clipart seeds')
    output_root=Path(os.environ['TTA_S2_OUTPUT']).resolve()
    out=output_root/'results/clipart/stfar_source'/f'seed{args.seed}'
    if (out/'SUCCESS.json').is_file():
        receipt=json.loads((out/'SUCCESS.json').read_bytes())
        if receipt['seed']!=args.seed or receipt['endpoint_role']!='source' or receipt['images']!=500:
            raise ValueError('Existing Clipart receipt has different scope')
        print('Preserved completed Clipart source evaluation',flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    os.chdir(ROOT/'STFAR')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    assert torch.cuda.is_available()
    cfg=Config.fromfile(str(ROOT/'STFAR/configs/tta/res50_clipart_stfar.py'))
    cfg.model.backbone.init_cfg=None
    model=build_detector(cfg.model)
    ckpt=torch.load(str(ROOT/'checkpoints/stfar/model_weight/res50_voc.pth'),map_location='cpu')
    state=ckpt.get('state_dict',ckpt)
    print('Checkpoint keys:', list(state)[:10],flush=True)
    if all(k.startswith('module.') for k in state): state={k[7:]:v for k,v in state.items()}
    if any(k.startswith('student.') for k in state): state={k[8:]:v for k,v in state.items() if k.startswith('student.')}
    missing,unexpected=model.load_state_dict(state,strict=False)
    print('Missing:',missing,'Unexpected:',unexpected,flush=True)
    assert all('contrastive_head' in k or k.endswith('.scale') for k in missing) and not unexpected, 'Prediction weights mismatch'
    print('All prediction weights loaded; auxiliary contrastive parameters absent from official checkpoint',flush=True)
    model=model.cuda().eval(); model.cfg=cfg
    root=ROOT/'data/clipart'
    dataset=build_dataset(dict(type='ClipartDataset',ann_file=str(root/'ImageSets/Main/test.txt'),img_prefix=str(root),pipeline=cfg.test_pipeline,test_mode=True))
    model.CLASSES=dataset.CLASSES
    if len(dataset)!=500:raise ValueError('Official Clipart test needs 500 images')
    results=[]; timings=[]
    for i,info in enumerate(dataset.data_infos):
        torch.cuda.synchronize(); start=time.perf_counter()
        pred=inference_detector(model,str(root/info['filename']))
        torch.cuda.synchronize(); timings.append(time.perf_counter()-start); results.append(pred)
        if (i+1)%25==0 or i==0: print('GPU detections',i+1,'/',len(dataset), 'VRAM',torch.cuda.max_memory_allocated(),flush=True)
    with open(out/'predictions.pkl','wb') as f: pickle.dump(results,f)
    metrics=dataset.evaluate(results,metric='mAP',iou_thr=.5)
    metrics.update(images=len(dataset),seed=args.seed,inference_seconds=sum(timings),mean_inference_seconds=float(np.mean(timings)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch=torch.__version__,cuda=torch.version.cuda,python=sys.executable,protocol='Official Clipart test split; VOC2007 AP50; no adaptation')
    metrics['endpoint_role']='source'
    metrics['test_list_sha256']=sha256((root/'ImageSets/Main/test.txt').read_bytes()).hexdigest()
    atomic_write(out/'metrics.json',json.dumps(metrics,indent=2).encode('utf-8'))
    print(json.dumps(metrics,indent=2),flush=True)
    atomic_write(out/'SUCCESS.json',json.dumps(dict(status='succeeded',metrics='metrics.json',images=len(dataset),seed=args.seed,endpoint_role='source')).encode('utf-8'))
    

if __name__ == '__main__':
    main()
