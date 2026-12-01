import os, sys, json, time, pickle, random
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'STFAR'))
from mmcv import Config
from mmdet.models import build_detector
from mmdet.apis import inference_detector
from mmdet.datasets import build_dataset
import tta
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--branch",choices=["student","teacher"],required=True);args=parser.parse_args()
    os.chdir(ROOT/'STFAR')
    random.seed(20261009); np.random.seed(20261009); torch.manual_seed(20261009)
    assert torch.cuda.is_available()
    cfg=Config.fromfile(str(ROOT/'STFAR/configs/tta/res50_clipart_stfar.py'))
    cfg.model.backbone.init_cfg=None
    model=build_detector(cfg.model)
    ckpt=torch.load(str(ROOT/'results/stfar/clipart_persistent_seed20261009/epoch_10.pth'),map_location='cpu')
    state=ckpt.get('state_dict',ckpt)
    print('Checkpoint keys:', list(state)[:10],flush=True)
    if all(k.startswith('module.') for k in state): state={k[7:]:v for k,v in state.items()}
    state={k[len(args.branch)+1:]:v for k,v in state.items() if k.startswith(args.branch+'.')}
    missing,unexpected=model.load_state_dict(state,strict=False)
    print('Missing:',missing,'Unexpected:',unexpected,flush=True)
    assert all('contrastive_head' in k or k.endswith('.scale') for k in missing) and not unexpected, 'Prediction weights mismatch'
    print('All prediction weights loaded; auxiliary contrastive parameters absent from official checkpoint',flush=True)
    model=model.cuda().eval(); model.cfg=cfg
    root=ROOT/'data/clipart'
    dataset=build_dataset(dict(type='ClipartDataset',ann_file=str(root/'ImageSets/Main/test.txt'),img_prefix=str(root),pipeline=cfg.test_pipeline,test_mode=True))
    model.CLASSES=dataset.CLASSES
    out=ROOT/('results/stfar/clipart_fixed_epoch10_'+args.branch); out.mkdir(parents=True,exist_ok=True)
    results=[]; timings=[]
    for i,info in enumerate(dataset.data_infos):
        torch.cuda.synchronize(); start=time.perf_counter()
        pred=inference_detector(model,str(root/info['filename']))
        torch.cuda.synchronize(); timings.append(time.perf_counter()-start); results.append(pred)
        if (i+1)%25==0 or i==0: print('GPU detections',i+1,'/',len(dataset), 'VRAM',torch.cuda.max_memory_allocated(),flush=True)
    with open(out/'predictions.pkl','wb') as f: pickle.dump(results,f)
    metrics=dataset.evaluate(results,metric='mAP',iou_thr=.5)
    metrics.update(images=len(dataset),seed=20261009,inference_seconds=sum(timings),mean_inference_seconds=float(np.mean(timings)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch=torch.__version__,cuda=torch.version.cuda,python=sys.executable,protocol='Post-adaptation epoch10 fixed unaugmented test; VOC2007 AP50; no further updates',branch=args.branch)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(json.dumps(metrics,indent=2),flush=True)
    (out/'SUCCESS.json').write_text(json.dumps({'status':'succeeded','metrics':'metrics.json','images':len(dataset)}))
    

if __name__ == '__main__':
    main()
