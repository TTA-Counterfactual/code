import os,sys,json,random,gc
from pathlib import Path
import numpy as np,torch
R=Path(__file__).resolve().parents[1];os.environ['DETECTRON2_DATASETS']=str(R/'data')
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.data import DatasetMapper
from detectron2.utils.events import EventStorage
from amrod_full_state import capture,restore,state_fingerprint

def predictions(model,inp):
    output=model([inp])[0]['instances'].to('cpu')
    return dict(boxes=output.pred_boxes.tensor.clone(),scores=output.scores.clone(),classes=output.pred_classes.clone())

def main():
    assert 'amrod_env' in sys.executable.lower() and torch.cuda.is_available()
    random.seed(20261009);np.random.seed(20261009);torch.manual_seed(20261009)
    cfg=get_cfg();cfg.merge_from_file(str(R/'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'));cfg.MODEL.ROI_HEADS.NUM_CLASSES=80;cfg.MODEL.WEIGHTS=str(R/'checkpoints/amrod_coco_r50_fpn_1x.pkl');cfg.INPUT.MIN_SIZE_TEST=800;cfg.INPUT.MAX_SIZE_TEST=1333;cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=.001;cfg.DATASETS.TEST=('fog',);cfg.OUTPUT_DIR=str(R/'results/state_validation/unused_checkpoint_lookup');cfg.freeze()
    model=build_model(cfg);mapper=DatasetMapper(cfg,is_train=False);ann=json.loads((R/'data/coco_c/severity_5/instances_val2017.json').read_text());images=ann['images'][:33]
    with EventStorage():
        for x in images[:32]:
            inp=mapper(dict(file_name=str(R/'data/coco_c/severity_5/gaussian_noise'/x['file_name']),height=x['height'],width=x['width'],image_id=x['id']))
            assert 'annotations' not in inp and 'instances' not in inp;model([inp])
        assert model.iter-model.stop_count>0 and len(model.optimizer.state)>0
        x=images[32];inp=mapper(dict(file_name=str(R/'data/coco_c/severity_5/gaussian_noise'/x['file_name']),height=x['height'],width=x['width'],image_id=x['id']))
        updates=model.iter-model.stop_count;fingerprint=state_fingerprint(model)
        blob=capture(model,32,cfg.dump(),dict(validation=True,input_image_ids=[x['id'] for x in images],purpose='full state and deterministic replay correctness, not utility'))
        pred_a=predictions(model,inp);after_a=state_fingerprint(model)
        del model;gc.collect();torch.cuda.empty_cache()
        restored,payload=restore(blob);assert state_fingerprint(restored)==fingerprint
        pred_b=predictions(restored,inp);after_b=state_fingerprint(restored)
        assert after_a==after_b,'Subsequent algorithm trajectory differs after restoring full state/RNG'
        assert all(torch.equal(pred_a[k],pred_b[k]) for k in pred_a),'Prediction replay differs'
    out=R/'results/state_validation/amrod';out.mkdir(parents=True,exist_ok=True)
    result=dict(status='succeeded',scope='serialization and deterministic replay validation; NOT sampled update utility',real_prefix_images=32,real_allowed_updates=updates,optimizer_state_nonempty=True,optimizer_aliases_verified=True,all_module_attributes_buffers_gradients_verified=True,random_state_restored=True,restored_prediction_and_next_state_bitwise_equal=True,snapshot_bytes=len(blob),cursor=32,format='whole-object-graph-v2')
    (out/'SUCCESS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
