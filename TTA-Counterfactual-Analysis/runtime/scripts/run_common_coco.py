import os,sys,json,time,argparse,random,pickle,csv
from pathlib import Path
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];os.environ.setdefault('DETECTRON2_DATASETS',str(R/'data'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['stfar_source','stfar_student','amrod_source','amrod','amrod_student'],required=True);p.add_argument('--corruption',default='gaussian_noise');p.add_argument('--limit',type=int,default=0);p.add_argument('--seed',type=int,default=20261009);p.add_argument('--severity',type=int,choices=range(1,6),default=5);a=p.parse_args()
    assert torch.cuda.is_available();expected='stfar_env' if a.method.startswith('stfar') else 'amrod_env';assert expected in sys.executable.lower()
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    root=R/f'data/coco_c/severity_{a.severity}';annpath=root/'instances_val2017.json';ann=json.loads(annpath.read_text());images=ann['images'][:a.limit] if a.limit else ann['images'];cats=ann['categories'];assert len(cats)==80
    resultbase='results/p2_validation' if a.limit else ('results/coco_c' if a.severity==5 else 'results/coco_severity')
    expected_images=len(images);out=R/resultbase/a.method/(a.corruption+f'_s{a.severity}_seed'+str(a.seed)+('_n'+str(a.limit) if a.limit else '_full'));out.mkdir(parents=True,exist_ok=True)
    if (out/'SUCCESS.json').exists():print('Already validated complete',out);return
    records=[];timings=[];signals=[];skipped=0
    if a.method.startswith('stfar'):
        sys.path.insert(0,str(R/'STFAR'));from mmcv import Config;import tta
        from mmdet.models import build_detector
        from mmdet.apis import inference_detector
        cfg=Config.fromfile(str(R/('configs/stfar_coco_c_'+a.corruption+('' if a.severity==5 else f'_s{a.severity}')+'.py')));model=build_detector(cfg.model)
        weight=(R/'checkpoints/stfar/model_weight/res50_coco.pth') if a.method=='stfar_source' else (R/('results/stfar/coco_c_'+a.corruption+f'_s{a.severity}_seed'+str(a.seed))/'epoch_1.pth')
        ck=torch.load(weight,map_location='cpu');state=ck.get('state_dict',ck)
        if any(k.startswith('student.') for k in state):state={k[8:]:v for k,v in state.items() if k.startswith('student.')}
        missing,unexpected=model.load_state_dict(state,strict=False);print('Missing auxiliary:',missing,'Unexpected:',unexpected,flush=True)
        assert not unexpected and all('contrastive_head' in k or k.endswith('.scale') for k in missing)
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
        cfg.DATASETS.TEST=('fog',);cfg.MODEL.META_ARCHITECTURE='AMROD' if a.method=='amrod' else 'GeneralizedRCNN';cfg.freeze()
        model=build_model(cfg)
        if a.method!='amrod':
            weight=cfg.MODEL.WEIGHTS if a.method=='amrod_source' else str(R/resultbase/'amrod'/(a.corruption+f'_s{a.severity}_seed'+str(a.seed)+'_full')/'final_prediction_state.pth')
            DetectionCheckpointer(model).load(weight);model.eval()
        mapper=DatasetMapper(cfg,is_train=False)
        (out/'config.yaml').write_text(cfg.dump())
        storage=EventStorage();storage.__enter__()
    observer=None
    if a.method=='amrod' and a.severity in [1,3]:
        from observe_amrod_pseudo_labels import PseudoLabelObserver
        observer=PseudoLabelObserver(out/'actual_pseudo_targets.jsonl',cats)
    with open(out/'signals.jsonl','w',encoding='utf8') as log:
        for idx,info in enumerate(images):
            imagepath=root/a.corruption/info['file_name'];assert imagepath.exists()
            if not a.method.startswith('stfar'):
                inp=mapper(dict(file_name=str(imagepath),height=info['height'],width=info['width'],image_id=info['id']))
                assert 'annotations' not in inp and 'instances' not in inp
            torch.cuda.synchronize();start=time.perf_counter()
            if a.method.startswith('stfar'):
                boxes=inference_detector(model,str(imagepath))
                for c,bs in enumerate(boxes):
                    for b in bs:
                        records.append(dict(image_id=info['id'],category_id=cats[c]['id'],bbox=[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])],score=float(b[4])))
            else:
                before=getattr(model,'stop_count',0)
                if a.method=='amrod':
                    if observer is not None:observer.context=dict(image_id=info['id'],stream_index=idx,original_height=info['height'],original_width=info['width'])
                    outputs=model([inp])
                else:
                    with torch.no_grad():outputs=model([inp])
                inst=outputs[0]['instances'].to('cpu')
                for b,score,c in zip(inst.pred_boxes.tensor.tolist(),inst.scores.tolist(),inst.pred_classes.tolist()):
                    records.append(dict(image_id=info['id'],category_id=cats[c]['id'],bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=score))
                if a.method=='amrod':
                    rejected=model.stop_count>before;skipped+=int(rejected)
                    sig=dict(image_id=info['id'],stream_index=idx,monitor_skip=rejected,score_em=float(model.score_em),thresholds=[float(x) for x in model.thresholds],iter=model.iter)
                    log.write(json.dumps(sig)+'\n');log.flush()
            torch.cuda.synchronize();timings.append(time.perf_counter()-start)
            if idx==0 or (idx+1)%25==0:print(a.method,idx+1,'/',expected_images,'skips',skipped,'VRAM',torch.cuda.max_memory_allocated(),flush=True)
            if (idx+1)%100==0:(out/'progress.json').write_text(json.dumps(dict(processed=idx+1,total=expected_images,skips=skipped)))
    if observer is not None:observer.close(out/'PSEUDO_TARGET_OBSERVER.json')
    if not a.method.startswith('stfar'):storage.__exit__(None,None,None)
    if a.method=='amrod':
        torch.save(dict(model=model.model.state_dict(),teacher=model.model_teacher.state_dict(),scope='Final prediction parameters only; NOT a full counterfactual snapshot'),out/'final_prediction_state.pth')
    (out/'predictions.json').write_text(json.dumps(records))
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt=COCO(str(annpath));dt=gt.loadRes(records);ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=[i['id'] for i in images];ev.evaluate();ev.accumulate();ev.summarize()
    metrics=dict(method=a.method,dataset='COCO-C',corruption=a.corruption,severity=a.severity,seed=a.seed,images=expected_images,validation_only=bool(a.limit),mAP50_95=float(ev.stats[0]),mAP50=float(ev.stats[1]),AR100=float(ev.stats[8]),forward_seconds=sum(timings),mean_forward_seconds=float(np.mean(timings)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),monitor_skips=skipped,allowed_updates=expected_images-skipped if a.method=='amrod' else 0,endpoint='pre-update teacher online' if a.method=='amrod' else 'fixed final student' if a.method.endswith('student') else 'fixed source',category_ids=[c['id'] for c in cats],protocol='Both implementations use original-resolution PNG, resize800/max1333, maxDet100, score threshold.001, COCO metrics. Own distinct source models. No GT in mapper/model update.')
    metrics['pseudo_target_observer']=dict(enabled=observer is not None,latency_scope='Native adaptation plus read-only target observation; raw latency includes observer overhead' if observer is not None else 'No pseudo-target observer')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'SUCCESS.json').write_text(json.dumps(dict(status='succeeded',images=expected_images,validation_only=bool(a.limit))))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
