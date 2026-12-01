import os,re,json,hashlib
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];os.environ['DETECTRON2_DATASETS']=str(R/'data')
from detectron2.config import get_cfg
from detectron2.modeling import build_model
cfg=get_cfg();cfg.merge_from_file(str(R/'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'))
cfg.MODEL.META_ARCHITECTURE='GeneralizedRCNN';cfg.MODEL.DEVICE='cpu';cfg.MODEL.ROI_HEADS.NUM_CLASSES=20
cfg.MODEL.PIXEL_MEAN=[123.675,116.28,103.53];cfg.MODEL.PIXEL_STD=[58.395,57.12,57.375];cfg.INPUT.FORMAT='RGB'
cfg.MODEL.RESNETS.STRIDE_IN_1X1=False;cfg.MODEL.ANCHOR_GENERATOR.OFFSET=0.
cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE='ROIAlignV2';cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO=0
cfg.MODEL.RPN.PRE_NMS_TOPK_TEST=1000;cfg.MODEL.RPN.POST_NMS_TOPK_TEST=1000
cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST=.5;cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=.001
cfg.INPUT.MIN_SIZE_TEST=600;cfg.INPUT.MAX_SIZE_TEST=1000
target=build_model(cfg).state_dict();source_path=R/'checkpoints/stfar/model_weight/res50_voc.pth';checkpoint=torch.load(source_path,map_location='cpu')
source={k[8:]:v for k,v in checkpoint['state_dict'].items() if k.startswith('student.')};mapped={};mapping={};ignored=[]
for key,value in source.items():
    if key.endswith('num_batches_tracked'):ignored.append(key);continue
    new=None
    if key=='backbone.conv1.weight':new='backbone.bottom_up.stem.conv1.weight'
    elif key.startswith('backbone.bn1.'):new=key.replace('backbone.bn1.','backbone.bottom_up.stem.conv1.norm.')
    elif key.startswith('backbone.layer'):
        m=re.match(r'backbone.layer(\d)\.(\d)\.(.*)',key);stage,block,tail=m.groups();prefix=f'backbone.bottom_up.res{int(stage)+1}.{block}.'
        if tail.startswith('bn'):tail=re.sub(r'^bn(\d)\.',r'conv\1.norm.',tail)
        elif tail.startswith('downsample.0.'):tail=tail.replace('downsample.0.','shortcut.')
        elif tail.startswith('downsample.1.'):tail=tail.replace('downsample.1.','shortcut.norm.')
        new=prefix+tail
    elif key.startswith('neck.'):
        m=re.match(r'neck\.(lateral_convs|fpn_convs)\.(\d)\.conv\.(.*)',key)
        if m:new=f"backbone.fpn_{'lateral' if m[1]=='lateral_convs' else 'output'}{int(m[2])+2}.{m[3]}"
    elif key.startswith('rpn_head.'):
        new=key.replace('rpn_head.rpn_conv.','proposal_generator.rpn_head.conv.').replace('rpn_head.rpn_cls.','proposal_generator.rpn_head.objectness_logits.').replace('rpn_head.rpn_reg.','proposal_generator.rpn_head.anchor_deltas.')
    elif key.startswith('roi_head.bbox_head.shared_fcs.'):
        m=re.match(r'roi_head.bbox_head.shared_fcs.(\d)\.(.*)',key);new=f'roi_heads.box_head.fc{int(m[1])+1}.{m[2]}'
    elif key.startswith('roi_head.bbox_head.fc_cls.'):new=key.replace('roi_head.bbox_head.fc_cls.','roi_heads.box_predictor.cls_score.')
    elif key.startswith('roi_head.bbox_head.fc_reg.'):new=key.replace('roi_head.bbox_head.fc_reg.','roi_heads.box_predictor.bbox_pred.')
    assert new in target,'Unmapped/nonexistent prediction key: '+key+' -> '+str(new)
    assert value.shape==target[new].shape,(key,new,value.shape,target[new].shape)
    assert new not in mapped;mapped[new]=value;mapping[key]=new
assert set(mapped)==set(target),sorted(set(target)-set(mapped))
file=R/'checkpoints/amrod_voc_from_official_stfar_student.pth';torch.save(dict(model=mapped,classes=list(checkpoint['meta']['CLASSES']),conversion='Predictor weights only; complete key/shape accounting; GPU source parity still required'),file)
cfg.MODEL.DEVICE='cuda';cfg.MODEL.WEIGHTS=str(file);cfg.OUTPUT_DIR=str(R/'results/source_conversion/unused_checkpoint_lookup');(R/'configs/amrod_voc_converted_source.yaml').write_text(cfg.dump())
(R/'reports/voc_source_conversion_map.json').write_text(json.dumps(dict(source_checkpoint_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),source_prefix='student',classes=list(checkpoint['meta']['CLASSES']),mapped_keys=mapping,ignored_only_BN_tracking_counters=ignored,all_prediction_keys_and_shapes_matched=True,scope='Weight/config conversion audit; NOT yet GPU prediction/evaluation parity'),indent=2));print('Converted',len(mapped),'predictor tensors; ignored only',len(ignored),'BN tracking counters')
