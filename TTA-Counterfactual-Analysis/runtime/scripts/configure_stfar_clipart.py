import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'STFAR'))
from mmcv import Config
cfg=Config.fromfile(str(ROOT/'STFAR/configs/tta/res50_clipart_stfar.py'))
cfg.custom_imports=dict(imports=['tta'],allow_failed_imports=False)
cfg.model.backbone.init_cfg=None
root=(ROOT/'data/clipart').as_posix()+'/'
for split in ['train','val','test']:
    cfg.data[split].ann_file=root+'ImageSets/Main/test.txt'
    cfg.data[split].img_prefix=root
cfg.data.workers_per_gpu=0
# Ground truth is withheld from adaptation. The official quality logging then sees empty GT.
def strip_annotations(value):
    if isinstance(value,dict):
        if value.get('type')=='LoadAnnotations':
            value.clear(); value.update(type='PseudoSamples',with_bbox=True)
        else:
            for x in value.values():strip_annotations(x)
    elif isinstance(value,(list,tuple)):
        for x in value:strip_annotations(x)
strip_annotations(cfg.data.train.pipeline)
cfg.semi_wrapper.train_cfg.align_foreground=False # assigned but never read in the published implementation
cfg.semi_wrapper.train_cfg.image_feature_path=(ROOT/'STFAR/feat_statistics/voc_image_feature.pkl').as_posix()
cfg.semi_wrapper.train_cfg.instance_feature_path=(ROOT/'STFAR/feat_statistics/voc_instance_feature.pkl').as_posix()
cfg.load_from=(ROOT/'STFAR/pretrain/res50_voc.pth').as_posix()
cfg.work_dir=(ROOT/'results/stfar/clipart_official_seed20261009').as_posix()
cfg.seed=20261009
cfg.gpu_ids=[0]
cfg.dump(str(ROOT/'configs/stfar_clipart_windows.py'))
print('Configuration generated with official losses, optimizer, EMA, augmentation and 10 epochs')

