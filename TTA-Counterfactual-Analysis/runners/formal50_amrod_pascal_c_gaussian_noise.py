# Historical source SHA-256: 40844e7d18aa7d2515c88ccc4defc33ccb34c91b5770516bf65b224fd65af772
"""Independent native stream for pascal_c_gaussian_noise,50 prespecified candidates and500 disjoint Probe images."""
import os,sys,json,random,gc,hashlib,datetime,traceback,argparse
from pathlib import Path
import numpy as np,torch
R=Path(os.environ['TTA_S1_INPUT']);os.environ['DETECTRON2_DATASETS']=str(R/'data')
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.data import DatasetMapper
from detectron2.utils.events import EventStorage
from amrod_full_state import capture,restore,state_fingerprint
from s1_checkpoint import restore_amrod, commit_amrod, remap_dawn, validate_local_runtime
OUT=None

def load(blob):
    model,payload=restore(blob);del payload;return model

def intervene(model,inp,policy):
    old=model.score_thresh;before=model.stop_count
    try:
        if policy=='force':model.score_thresh=float('inf')
        elif policy=='skip':model.score_thresh=0.
        model([inp])
    finally:model.score_thresh=old
    return model.stop_count==before

def probe(model,mapper,images,cats,root):
    before=state_fingerprint(model);flags={n:m.training for n,m in model.named_modules()};records=[]
    model.model.eval()
    try:
        with torch.no_grad():
            for image in images:
                inp=mapper(dict(file_name=str(root/image['file_name']),height=image['height'],width=image['width'],image_id=image['id']))
                assert 'annotations' not in inp and 'instances' not in inp
                detections=model.model.inference([inp])[0]['instances'].to('cpu')
                for box,score,cls in zip(detections.pred_boxes.tensor.tolist(),detections.scores.tolist(),detections.pred_classes.tolist()):
                    records.append(dict(image_id=image['id'],category_id=cats[cls]['id'],bbox=[box[0],box[1],box[2]-box[0],box[3]-box[1]],score=score))
    finally:
        for name,module in model.named_modules():module.training=flags[name]
    assert state_fingerprint(model)==before,'Probe inference mutated algorithm state'
    return records

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=20261009);parser.add_argument('--corruption',choices=['gaussian_noise','fog'],default='gaussian_noise');args=parser.parse_args()
    OUT=Path(os.environ['TTA_S1_OUTPUT']);OUT.mkdir(parents=True,exist_ok=True)
    assert 'amrod_env' in sys.executable.lower() and torch.cuda.is_available()
    validate_local_runtime(OUT)
    if args.seed not in (20261012,20261013,20261014):raise ValueError('Not a prespecified new seed')
    if (OUT/'PREDICTIONS_SUCCESS.json').exists():print('Counterfactual predictions already complete');return
    seed=args.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    ann=json.loads((R/'data/formal50_adapters/pascal_c_gaussian_noise/instances.json').read_text());all_images=remap_dawn(ann['images'],R);cats=ann['categories']
    # Selection depends only on immutable image IDs/seed, never annotations or utility.
    sealed=json.loads((R/'configs/formal50_pascal_c_gaussian_noise_adapter.json').read_text());lookup={x['id']:x for x in all_images}
    probes=[lookup[x] for x in sealed['probe_image_ids']];probe_ids={x['id'] for x in probes};stream=[lookup[x] for x in sealed['stream_image_ids']];points=sealed['amrod_points']
    assert not ({x['id'] for x in stream}&probe_ids) and len(set(points))==50
    manifest=dict(seed=seed,dataset='pascal_c_gaussian_noise',environment='pascal_c_gaussian_noise',probe_image_ids=[x['id'] for x in probes],stream_image_ids=[x['id'] for x in stream],sample_update_indices_one_based=points,selection='Fifty image-progress midpoints across five20%-progress strata; sealed domain-specific disjoint Probe/stream',endpoint='fixed student',skip_semantics='Official monitor-rejection path, retaining native iter/stop_count/score_em advancement; no optimizer/EMA/threshold update',force_semantics='Temporarily bypass ratio monitor with infinite threshold; preserve no-valid-detection early exit; restore threshold before probing; normal flow unchanged')
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():assert json.loads(manifest_path.read_text())==manifest
    else:manifest_path.write_text(json.dumps(manifest,indent=2))
    cfg=get_cfg();cfg.merge_from_file(str(R/'configs/amrod_voc_converted_source.yaml'));cfg.MODEL.WEIGHTS=str(R/'checkpoints/amrod_voc_from_official_stfar_student.pth');cfg.MODEL.ROI_HEADS.NUM_CLASSES=20;cfg.INPUT.MIN_SIZE_TEST=600;cfg.INPUT.MAX_SIZE_TEST=1000;cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=.001;cfg.DATASETS.TEST=('fog',);cfg.MODEL.META_ARCHITECTURE='AMROD';cfg.OUTPUT_DIR=str(OUT/'unused_checkpoint_lookup');cfg.freeze()
    (OUT/'config.yaml').write_text(cfg.dump())
    (OUT/'execution_provenance.json').write_text(json.dumps(dict(seed=seed,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),AMROD_commit='199133286d603159c6bcae2ce4338dbc31fb50fd',python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,executing_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scripts_sha256={name:hashlib.sha256((R/'scripts'/name).read_bytes()).hexdigest() for name in ['run_amrod_counterfactual.py','amrod_full_state.py']},config_sha256=hashlib.sha256(cfg.dump().encode()).hexdigest(),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()),indent=2))
    mapper=DatasetMapper(cfg,is_train=False);from run_amrod_voc_dataset import Cv2ShortestEdge;from detectron2.data import transforms as T;mapper.augmentations=T.AugmentationList([Cv2ShortestEdge(cfg.INPUT.MIN_SIZE_TEST,cfg.INPUT.MAX_SIZE_TEST)]);root=R;events=[]
    with EventStorage():
        model,events,offset=restore_amrod(OUT,cfg.dump(),manifest,lambda:build_model(cfg))
        for index,image in enumerate(stream[offset:],offset+1):
            inp=mapper(dict(file_name=str(root/image['file_name']),height=image['height'],width=image['width'],image_id=image['id']))
            assert 'annotations' not in inp and 'instances' not in inp
            if index not in points:
                model([inp])
            else:
                before_weights={n:p.detach().cpu().clone() for n,p in model.model.named_parameters() if p.requires_grad}
                before_blob=capture(model,index-1,cfg.dump(),manifest);old_skips=model.stop_count;score_before=float(model.score_em)
                output=model([inp]);normal_skip=model.stop_count>old_skips;normal_blob=capture(model,index,cfg.dump(),manifest)
                scores=output[0]['instances'].scores.detach().cpu().numpy();normal_fingerprint=state_fingerprint(model)
                event=dict(branch_audit=dict(common_prestate_sha256=hashlib.sha256(before_blob).hexdigest(),restore_complete_graph_and_optimizer_verified=True,normal_flow_state_verified=True,update_candidate_calls=1,skip_candidate_calls=1,skip_semantics='official monitoring-rejection path; original counter and score_EM transitions retained',GT_used_in_decision=False),stream_index=index,image_id=image['id'],normal_monitor_skip=normal_skip,score_em_before=score_before,score_em_after=float(model.score_em),mean_output_confidence=float(scores.mean()) if len(scores) else None,thresholds_after_normal=[float(x) for x in model.thresholds],state_before_sha256=hashlib.sha256(before_blob).hexdigest(),normal_state_fingerprint=normal_fingerprint,probe_images=500,valid_counterfactual=False)
                del model,output;gc.collect();torch.cuda.empty_cache()
                branch=load(before_blob if normal_skip else normal_blob)
                feasible=intervene(branch,inp,'force') if normal_skip else True
                if feasible:
                    change=sum(float((p.detach().cpu().double()-before_weights[n].double()).square().sum()) for n,p in branch.model.named_parameters() if n in before_weights)
                    scale=sum(float(p.double().square().sum()) for p in before_weights.values())
                    event['student_parameter_update_L2']=change**.5;event['student_relative_parameter_update_L2']=(change/scale)**.5 if scale else None
                    predictions=probe(branch,mapper,probes,cats,root);(OUT/f'event_{index}_update.json').write_text(json.dumps(predictions));del predictions,branch;gc.collect();torch.cuda.empty_cache()
                    branch=load(normal_blob if normal_skip else before_blob)
                    if not normal_skip:assert not intervene(branch,inp,'skip'),'Skip branch unexpectedly updated'
                    predictions=probe(branch,mapper,probes,cats,root);(OUT/f'event_{index}_skip.json').write_text(json.dumps(predictions));del predictions
                    event['valid_counterfactual']=True
                else:event['invalid_reason']='Official no-valid-detection early exit persists even with ratio monitor bypass; no update constructed'
                del branch;gc.collect();torch.cuda.empty_cache()
                if event['valid_counterfactual']:
                    repeat=load(before_blob)
                    event['repeat_update_valid']=intervene(repeat,inp,'force' if normal_skip else 'native')
                    if event['repeat_update_valid']:
                        repeated_predictions=probe(repeat,mapper,probes,cats,root)
                        (OUT/f'event_{index}_repeat_update.json').write_text(json.dumps(repeated_predictions))
                        del repeated_predictions
                    else:event['repeat_update_invalid_reason']='Native repeated candidate changed feasibility/monitor decision; retain event as numerically uncertain'
                    del repeat;gc.collect();torch.cuda.empty_cache()
                model=load(normal_blob)
                assert state_fingerprint(model)==normal_fingerprint,'Normal trajectory restore mismatch'
                events.append(event);commit_amrod(OUT,events,normal_blob)
                del before_blob,normal_blob,before_weights
                print('Measured branch predictions',index,'valid',event['valid_counterfactual'],'original skip',normal_skip,flush=True)
            if index%50==0:
                print('Normal independent stream',index,'/4452',flush=True);(OUT/'progress.json').write_text(json.dumps(dict(images=index,total=4452,events=len(events))))
    assert len(events)==50
    (OUT/'PREDICTIONS_SUCCESS.json').write_text(json.dumps(dict(status='predictions_complete',stream_images=4452,sampled_events=50,valid_events=sum(x['valid_counterfactual'] for x in events),scope='Paired real GPU predictions; offline utility evaluation pending',manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),config_sha256=hashlib.sha256(cfg.dump().encode()).hexdigest(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda)))
if __name__=='__main__':
    try:main()
    except Exception:
        if OUT is not None:(OUT/'FAILED.json').write_text(json.dumps(dict(status='failed',traceback=traceback.format_exc())))
        raise
