import os,sys,json,pickle,random,time,xml.etree.ElementTree as ET,argparse
from pathlib import Path
import numpy as np,torch,cv2
R=Path(__file__).resolve().parents[1];os.environ['DETECTRON2_DATASETS']=str(R/'data')
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetMapper,transforms as T
from detectron2.utils.events import EventStorage
class Cv2Resize(T.ResizeTransform):
    def apply_image(self,image):return cv2.resize(image,(self.new_w,self.new_h),interpolation=cv2.INTER_LINEAR)
class Cv2ShortestEdge(T.ResizeShortestEdge):
    def get_transform(self,image):
        t=super().get_transform(image);return Cv2Resize(t.h,t.w,t.new_h,t.new_w,t.interp)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['clipart','pascal_c'],required=True);p.add_argument('--method',choices=['source','amrod','student'],required=True);p.add_argument('--corruption',default='gaussian_noise');p.add_argument('--seed',type=int,default=20261009);p.add_argument('--severity',type=int,choices=range(1,6),default=5);a=p.parse_args()
    assert 'amrod_env' in sys.executable.lower() and torch.cuda.is_available()
    assert (R/'results/source_conversion/voc_gpu_parity/SUCCESS.json').exists(),'20-class source GPU parity required'
    seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    name=('clipart' if a.dataset=='clipart' else a.corruption+f'_s{a.severity}')+f'_seed{seed}_full'
    out=R/('results/amrod_voc' if a.severity==5 else 'results/amrod_voc_severity')/a.dataset/a.method/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'PREDICTIONS_SUCCESS.json').exists():print('Already complete GPU predictions',out);return
    root=R/'data/clipart' if a.dataset=='clipart' else R/'data/pascal/VOCdevkit/VOC2007'
    ids=(root/'ImageSets/Main/test.txt').read_text().split();assert len(ids)==(500 if a.dataset=='clipart' else 4952)
    cfg=get_cfg();cfg.merge_from_file(str(R/'configs/amrod_voc_converted_source.yaml'));cfg.MODEL.META_ARCHITECTURE='AMROD' if a.method=='amrod' else 'GeneralizedRCNN';cfg.DATASETS.TEST=('fog',);cfg.OUTPUT_DIR=str(out/'unused_checkpoint_lookup');cfg.freeze()
    model=build_model(cfg)
    if a.method!='amrod':
        if a.method=='source':DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
        else:
            state=torch.load(R/('results/amrod_voc' if a.severity==5 else 'results/amrod_voc_severity')/a.dataset/'amrod'/name/'final_prediction_state.pth',map_location='cpu');model.load_state_dict(state['student'],strict=True)
        model.eval()
    mapper=DatasetMapper(cfg,is_train=False);mapper.augmentations=T.AugmentationList([Cv2ShortestEdge(cfg.INPUT.MIN_SIZE_TEST,cfg.INPUT.MAX_SIZE_TEST)])
    (out/'config.yaml').write_text(cfg.dump());results=[];times=[];skips=0
    with EventStorage(),open(out/'signals.jsonl','w') as signal:
        for index,ident in enumerate(ids):
            xml=ET.parse(root/'Annotations'/(ident+'.xml')).getroot();height=int(xml.find('size/height').text);width=int(xml.find('size/width').text)
            image=root/'JPEGImages'/(ident+'.jpg') if a.dataset=='clipart' else R/f'data/pascal_c/severity_{a.severity}'/a.corruption/(ident+'.png')
            inp=mapper(dict(file_name=str(image),height=height,width=width,image_id=ident));assert 'annotations' not in inp and 'instances' not in inp
            before=getattr(model,'stop_count',0);torch.cuda.synchronize();start=time.perf_counter()
            if a.method=='amrod':output=model([inp])
            else:
                with torch.no_grad():output=model([inp])
            torch.cuda.synchronize();times.append(time.perf_counter()-start);det=output[0]['instances'].to('cpu');boxes=[]
            for cls in range(20):
                mask=det.pred_classes==cls;boxes.append(torch.cat([det.pred_boxes.tensor[mask],det.scores[mask,None]],dim=1).numpy())
            results.append(boxes)
            if a.method=='amrod':
                rejected=model.stop_count>before;skips+=int(rejected);signal.write(json.dumps(dict(index=index+1,image_id=ident,monitor_skip=rejected,score_em=float(model.score_em),thresholds=[float(x) for x in model.thresholds]))+'\n');signal.flush()
            if index==0 or (index+1)%50==0:print(a.dataset,a.method,index+1,'/',len(ids),'skips',skips,flush=True)
    with open(out/'predictions.pkl','wb') as f:pickle.dump(results,f)
    if a.method=='amrod':torch.save(dict(student=model.model.state_dict(),teacher=model.model_teacher.state_dict(),scope='Final prediction weights only; not complete adaptation state'),out/'final_prediction_state.pth')
    (out/'PREDICTIONS_SUCCESS.json').write_text(json.dumps(dict(status='predictions_complete',images=len(ids),seed=seed,method=a.method,endpoint='pre-update teacher online' if a.method=='amrod' else 'fixed final student' if a.method=='student' else 'fixed source',monitor_skips=skips,allowed_updates=len(ids)-skips if a.method=='amrod' else 0,model_forward_seconds=sum(times),latency_scope='AMROD includes native adaptation; other methods inference only',peak_allocated_bytes=torch.cuda.max_memory_allocated(),class_count=20,source='Official STFAR student VOC source weights converted with full mapping and GPU parity',preprocessing='RGB/source mean/std, cv2 fixed600/max1000 resize, official strong augmentation; no GT in updates',python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda),indent=2))
if __name__=='__main__':main()
