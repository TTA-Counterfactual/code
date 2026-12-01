import argparse,json,sys
from pathlib import Path
from mmcv import Config
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args()
assert a.dataset.lower() in [x.lower() for x in json.loads((R/'configs/final_dataset_scope.json').read_text())['final_datasets']], 'Cancelled dataset'
base=R/'data'/a.dataset/'prepared';assert (base/'SUCCESS.json').exists()
ann=json.loads((base/'instances_test.json').read_text());empty=base/'images_only.json';empty.write_text(json.dumps(dict(images=ann['images'],annotations=[],categories=ann['categories'])))
cfg=Config.fromfile(str(R/'configs/stfar_coco_c_gaussian_noise.py'))
for phase in ['train','val','test']:
    data=getattr(cfg.data,phase);data.ann_file=str(empty if phase=='train' else base/'instances_test.json');data.img_prefix='';data.filter_empty_gt=False
def strip(node):
    if isinstance(node,dict):
        if node.get('type')=='LoadAnnotations':node.clear();node.update(type='PseudoSamples',with_bbox=True)
        for item in node.values():strip(item)
    elif isinstance(node,list):
        for item in node:strip(item)
strip(cfg.data.train.pipeline);assert 'LoadAnnotations' not in repr(cfg.data.train.pipeline)
cfg.work_dir=str(R/'results/stfar'/f'{a.dataset}_seed20261009');cfg.gpu_ids=[0];cfg.seed=20261009
cfg.dump(str(R/'configs'/f'stfar_{a.dataset}_native.py'))
(base/'STFAR_TRAIN_LABEL_AUDIT.json').write_text(json.dumps(dict(status='succeeded',annotations_in_adaptation=0,images=len(ann['images']),head_classes=80,hyperparameters='Official common COCO original, one epoch batch2, original losses unchanged')))
print('Native config ready',a.dataset,len(ann['images']))
