import os,sys,json,time,pickle,random,argparse,subprocess,hashlib,datetime
from pathlib import Path
import numpy as np,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'STFAR'));sys.path.insert(0,str(R/'scripts'))
from mmcv import Config
import tta,pascal_corruption_dataset
from mmdet.models import build_detector
from mmdet.apis import inference_detector
from mmdet.datasets import build_dataset

def configure(condition,severity=5):
    cfg=Config.fromfile(str(R/'STFAR/configs/tta/res50_voc_stfar.py'))
    cfg.model.backbone.init_cfg=None;cfg.custom_imports=dict(imports=['tta','pascal_corruption_dataset'],allow_failed_imports=False)
    source=R/'data/pascal/VOCdevkit/VOC2007';images=R/f'data/pascal_c/severity_{severity}'/condition
    assert (images/'SUCCESS.json').exists()
    for split in ['train','val','test']:
        cfg.data[split].type='PascalCorruptionDataset';cfg.data[split].ann_file=(source/'ImageSets/Main/test.txt').as_posix()
        cfg.data[split].img_prefix=source.as_posix();cfg.data[split].img_subdir=images.as_posix();cfg.data[split].ann_subdir='Annotations'
        cfg.data[split].filter_empty_gt=False
    cfg.data.workers_per_gpu=0
    def strip(value):
        if isinstance(value,dict):
            if value.get('type')=='LoadAnnotations':value.clear();value.update(type='PseudoSamples',with_bbox=True)
            else:
                for x in value.values():strip(x)
        elif isinstance(value,(tuple,list)):
            for x in value:strip(x)
    strip(cfg.data.train.pipeline)
    cfg.semi_wrapper.train_cfg.align_foreground=False
    for key,kind in [('image_feature_path','image'),('instance_feature_path','instance')]:
        cfg.semi_wrapper.train_cfg[key]=(R/f'checkpoints/stfar_statistics/feat_statistics/voc_{kind}_feature.pkl').as_posix()
    cfg.load_from=(R/'checkpoints/stfar/model_weight/res50_voc.pth').as_posix();cfg.gpu_ids=[0];cfg.seed=20261009
    cfg.work_dir=(R/f'results/stfar/pascal_c_{condition}_s{severity}_seed20261009').as_posix()
    suffix='' if severity==5 else f'_s{severity}';path=R/f'configs/stfar_pascal_c_{condition}{suffix}.py';cfg.dump(str(path));return cfg,path

def evaluate(cfg,condition,method,severity=5):
    out=R/('results/pascal_c' if severity==5 else 'results/pascal_severity')/method/(condition+f'_s{severity}_seed20261009_full');out.mkdir(parents=True,exist_ok=True)
    if (out/'SUCCESS.json').exists():return
    dataset=build_dataset(dict(type='PascalCorruptionDataset',ann_file=cfg.data.test.ann_file,img_prefix=cfg.data.test.img_prefix,img_subdir=cfg.data.test.img_subdir,ann_subdir='Annotations',pipeline=cfg.test_pipeline,test_mode=True,filter_empty_gt=False))
    assert len(dataset)==4952 and cfg.model.roi_head.bbox_head.num_classes==20
    model=build_detector(cfg.model)
    weight=Path(cfg.load_from) if method=='stfar_source' else Path(cfg.work_dir)/'epoch_1.pth'
    ckpt=torch.load(weight,map_location='cpu');state=ckpt.get('state_dict',ckpt)
    if any(k.startswith('student.') for k in state):state={k[8:]:v for k,v in state.items() if k.startswith('student.')}
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all('contrastive_head' in k or k.endswith('.scale') for k in missing)
    assert tuple(ckpt.get('meta',{}).get('CLASSES',dataset.CLASSES))==tuple(dataset.CLASSES)
    model=model.cuda().eval();model.cfg=cfg;model.CLASSES=dataset.CLASSES;results=[];timings=[]
    torch.cuda.reset_peak_memory_stats()
    for i,info in enumerate(dataset.data_infos):
        path=Path(info['filename']);assert path.is_file()
        torch.cuda.synchronize();start=time.perf_counter();results.append(inference_detector(model,str(path)))
        torch.cuda.synchronize();timings.append(time.perf_counter()-start)
        if i==0 or (i+1)%50==0:print(method,i+1,'/4952',flush=True)
    with open(out/'predictions.pkl','wb') as f:pickle.dump(results,f)
    metrics=dataset.evaluate(results,metric='mAP',iou_thr=.5)
    metrics['mAP50_VOC2007']=float(metrics['mAP'])
    metrics.update(dataset='PASCAL-C',method=method,corruption=condition,severity=severity,images=4952,seed=20261009,endpoint='fixed source' if method=='stfar_source' else 'fixed final student',inference_seconds=sum(timings),peak_allocated_bytes=torch.cuda.max_memory_allocated(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,protocol='VOC2007 11-point AP50, inclusive coordinates, difficult ignored; official res50_voc20 classes; fixed1000x600 FP32; original XML; PNG same image geometry')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'SUCCESS.json').write_text(json.dumps(dict(status='succeeded',images=4952)));print(json.dumps(metrics,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--corruption',default='gaussian_noise');p.add_argument('--mode',choices=['source','full','loader_audit'],default='full');p.add_argument('--severity',type=int,choices=range(1,6),default=5);a=p.parse_args()
    assert 'stfar_env' in sys.executable.lower()
    cfg,path=configure(a.corruption,a.severity)
    if a.mode=='loader_audit':
        dataset=build_dataset(dict(**{k:cfg.data.test[k] for k in ['type','ann_file','img_prefix','img_subdir','ann_subdir','pipeline','filter_empty_gt']},test_mode=True))
        assert len(dataset)==4952
        count=0
        for i,info in enumerate(dataset.data_infos):
            assert Path(info['filename']).is_file();ann=dataset.get_ann_info(i);count+=len(ann['labels'])
        result=dict(images=len(dataset),non_difficult_objects=count,classes=list(dataset.CLASSES),geometry='Original VOC XML one-based coordinates converted to zero-based; inclusive evaluator',scope='Full loader audit only; no GPU experiment')
        (R/'reports/pascal_loader_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return
    assert torch.cuda.is_available();random.seed(20261009);np.random.seed(20261009);torch.manual_seed(20261009)
    evaluate(cfg,a.corruption,'stfar_source',a.severity)
    if a.mode=='source':return
    done=Path(cfg.work_dir)/'SUCCESS.json'
    if not done.exists():
        command=[sys.executable,'-u','tools/train.py','--config',str(path),'--seed','20261009','--work-dir',cfg.work_dir]
        env=os.environ.copy();env['PYTHONPATH']=str(R/'scripts')+os.pathsep+str(R/'STFAR')+os.pathsep+env.get('PYTHONPATH','')
        code=subprocess.call(command,cwd=R/'STFAR',env=env)
        assert code==0 and (Path(cfg.work_dir)/'epoch_1.pth').exists() and (Path(cfg.work_dir)/'tta_results.pkl').exists(),'Official PASCAL-C adaptation failed'
        done.write_text(json.dumps(dict(status='succeeded',exit_code=code,command=command,config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=20261009)))
    evaluate(cfg,a.corruption,'stfar_student',a.severity)
if __name__=='__main__':main()

