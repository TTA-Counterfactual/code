import sys,json,pickle,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'STFAR'));sys.path.insert(0,str(R/'scripts'))
import tta,pascal_corruption_dataset
from mmdet.datasets import build_dataset
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--corruption',default='gaussian_noise');p.add_argument('--seed',type=int,default=20261009);p.add_argument('--severity',type=int,choices=range(1,6),default=5);a=p.parse_args()
name=('clipart' if a.dataset=='clipart' else a.corruption+f'_s{a.severity}')+f'_seed{a.seed}_full';out=R/('results/amrod_voc' if a.severity==5 else 'results/amrod_voc_severity')/a.dataset/a.method/name
assert (out/'PREDICTIONS_SUCCESS.json').exists()
if (out/'SUCCESS.json').exists():raise SystemExit(0)
root=R/'data/clipart' if a.dataset=='clipart' else R/'data/pascal/VOCdevkit/VOC2007'
cfg=dict(type='ClipartDataset' if a.dataset=='clipart' else 'PascalCorruptionDataset',ann_file=str(root/'ImageSets/Main/test.txt'),img_prefix=str(root),pipeline=[],test_mode=True,filter_empty_gt=False)
if a.dataset!='clipart':cfg['img_subdir']=str(R/f'data/pascal_c/severity_{a.severity}'/a.corruption)
dataset=build_dataset(cfg);results=pickle.load(open(out/'predictions.pkl','rb'));assert len(dataset)==len(results)
metrics=dataset.evaluate(results,metric='mAP',iou_thr=.5);metrics['mAP50_VOC2007']=float(metrics['mAP']);metrics.update(json.loads((out/'PREDICTIONS_SUCCESS.json').read_text()));metrics['status']='succeeded';metrics['metric_protocol']='Exact shared official VOC07 11-point AP50, inclusive coordinates, difficult ignored; CPU evaluation only, all model computation GPU'
(out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'SUCCESS.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
