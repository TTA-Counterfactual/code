import os,sys,json,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'STFAR'))
from mmcv import Config
p=R/'STFAR/configs/tta/res50_coco_stfar.py'
s=p.read_text().replace('../../../thirdparty/','../../thirdparty/').replace('../../baseline/','../baseline/')
local_config = p.with_name('local_res50_coco_stfar.py')
local_config.write_text(s, encoding='utf-8')
parser=argparse.ArgumentParser();parser.add_argument('--corruption',default='gaussian_noise');parser.add_argument('--severity',type=int,choices=range(1,6),default=5);args=parser.parse_args()
cfg=Config.fromfile(str(local_config));cfg.custom_imports=dict(imports=['tta'],allow_failed_imports=False);cfg.model.backbone.init_cfg=None
root=R/f'data/coco_c/severity_{args.severity}'
assert (root/args.corruption/'SUCCESS.json').exists()
for key in ['train','val','test']:
    cfg.data[key].ann_file=(root/'instances_val2017.json').as_posix();cfg.data[key].img_prefix=(root/args.corruption).as_posix()+'/'
cfg.data.workers_per_gpu=0
# Remove labels from adaptation, keeping original official empty pseudo sample structure.
def strip(x):
    if isinstance(x,dict):
        if x.get('type')=='LoadAnnotations':x.clear();x.update(type='PseudoSamples',with_bbox=True)
        else:
            for z in x.values():strip(z)
    elif isinstance(x,(list,tuple)):
        for z in x:strip(z)
strip(cfg.data.train.pipeline)
cfg.semi_wrapper.train_cfg.align_foreground=False
cfg.semi_wrapper.train_cfg.image_feature_path=(R/'checkpoints/stfar_statistics/feat_statistics/coco_image_feature.pkl').as_posix()
cfg.semi_wrapper.train_cfg.instance_feature_path=(R/'checkpoints/stfar_statistics/feat_statistics/coco_instance_feature.pkl').as_posix()
cfg.load_from=(R/'checkpoints/stfar/model_weight/res50_coco.pth').as_posix();cfg.gpu_ids=[0];cfg.seed=20261009
cfg.work_dir=(R/('results/stfar/coco_c_'+args.corruption+f'_s{args.severity}_seed20261009')).as_posix()
suffix='' if args.severity==5 else f'_s{args.severity}'
cfg.dump(str(R/('configs/stfar_coco_c_'+args.corruption+suffix+'.py')))
print('Official COCO config resolved; classes80; epochs:',cfg.runner.max_epochs)
