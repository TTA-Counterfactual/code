"""Offline incremental analysis of saved branches. Never imports an adaptation model."""
import argparse,csv,datetime,hashlib,json,os,traceback,contextlib,time
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tidecv import TIDE,Data
R=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2));os.replace(temporary,path)
def iou(a,b):
    intersection=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))*max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    union=a[2]*a[3]+b[2]*b[3]-intersection
    return intersection/union if union else 0.
def domain_annotation(name):
    if '_coco_' in name:return R/'data/coco/annotations/instances_val2017.json',None
    for domain in ['pascal_c_gaussian_noise','pascal_c_fog','clipart_original','exdark_low_light','dawn_sand']:
        if name.startswith(('stfar_'+domain+'_seed','amrod_'+domain+'_seed')):
            protocol=json.loads((R/'configs'/f'formal50_{domain}_adapter.json').read_text())
            cats=None
            if domain.startswith(('exdark','dawn')):
                ds=domain.split('_')[0];cats=json.loads((R/'data'/ds/'prepared/SUCCESS.json').read_text())['evaluation_category_ids']
            return R/protocol['ann'],cats
    raise ValueError('Not in current formal five-dataset scope: '+name)
def evaluate(prediction_path,gt,ids,cats,tag):
    raw=json.loads(prediction_path.read_text());assert set(p['image_id'] for p in raw)<=set(ids)
    predictions=[p for p in raw if p['category_id'] in cats]
    if predictions:dt=gt.loadRes(predictions)
    else:
        dt=COCO();dt.dataset=dict(images=list(gt.imgs.values()),categories=list(gt.cats.values()),annotations=[]);dt.createIndex()
    ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=ids;ev.params.catIds=cats;ev.evaluate();ev.accumulate();ev.summarize()
    assert ev.stats[0]>=0 and ev.stats[1]>=0,'Undefined Probe AP'
    counts=dict(TP=0,FP=0,FN=0,ignored_predictions=0);objects={}
    for e in ev.evalImgs:
        if e is None or e['aRng']!=ev.params.areaRng[0] or e['maxDet']!=100:continue
        high=np.asarray(e['dtScores'])>=.5;di=e['dtIgnore'][0].astype(bool);matched=e['dtMatches'][0]>0
        counts['TP']+=int(np.sum(high&~di&matched));counts['FP']+=int(np.sum(high&~di&~matched));counts['ignored_predictions']+=int(np.sum(high&di))
        for gid,did,ignored in zip(e['gtIds'],e['gtMatches'][0],e['gtIgnore']):
            if ignored:continue
            detected=bool(did) and dt.anns[int(did)]['score']>=.5
            objects[int(gid)]=dict(detected=detected,IoU=iou(dt.anns[int(did)]['bbox'],gt.anns[int(gid)]['bbox']) if detected else None,score=float(dt.anns[int(did)]['score']) if detected else None)
            counts['FN']+=int(not detected)
    target=Data('probe_annotations');detections=Data(tag)
    for g in gt.anns.values():
        if g['category_id'] not in cats:continue
        if g.get('iscrowd',0):target.add_ignore_region(g['image_id'],g['category_id'],box=g['bbox'])
        else:target.add_ground_truth(g['image_id'],g['category_id'],box=g['bbox'])
    for p in predictions:
        if p['score']>=.5:detections.add_detection(p['image_id'],p['category_id'],p['score'],p['bbox'],None)
    tide=TIDE(pos_threshold=.5,background_threshold=.1).evaluate(target,detections,mode=TIDE.BOX,name=tag)
    categorized={e.short_name:int(n) for e,n in tide.count_errors().items()}
    return dict(AP95_pp=100*float(ev.stats[0]),AP50_pp=100*float(ev.stats[1]),**counts,tide_instance_counts=categorized),objects
def analyze_flow(folder):
    import msvcrt

    name=folder.name;out=R/'results/formal50_event_analysis'/name;out.mkdir(parents=True,exist_ok=True)
    # The interim gate may request the last flow while the CPU worker is finishing it.
    # Serialize cache writes per flow; the second reader reuses actual completed outputs.
    with (out/'analysis.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush()
        while True:
            try:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:time.sleep(5)
        try:_analyze_flow(folder,out)
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
def _analyze_flow(folder,out):
    name=folder.name
    if (out/'SUCCESS.json').exists():return
    assert (folder/'PREDICTIONS_SUCCESS.json').exists()
    manifest=json.loads((folder/'manifest.json').read_text());events=json.loads((folder/'events.json').read_text());ids=manifest['probe_image_ids']
    assert len(events)==50 and len(set(manifest['sample_update_indices_one_based']))==50
    assert [e['stream_index'] for e in events]==manifest['sample_update_indices_one_based'];assert not set(ids)&set(manifest['stream_image_ids'])
    annpath,cats=domain_annotation(name);ann=json.loads(annpath.read_text());selected=set(ids)
    reduced=dict(ann,images=[g for g in ann['images'] if g['id'] in selected],annotations=[g for g in ann['annotations'] if g['image_id'] in selected]);assert len(reduced['images'])==len(ids)
    if cats is None:cats=[c['id'] for c in ann['categories']]
    gtpath=out/'probe_gt_offline.json';write_json(gtpath,reduced);gt=COCO(str(gtpath));rows=[]
    for ordinal,event in enumerate(events):
        index=event['stream_index'];dest=out/f'candidate_{index}.json'
        if dest.exists():rows.append(json.loads(dest.read_text()));continue
        row=dict(flow=name,seed=manifest['seed'],candidate=index,stratum=ordinal//10+1,probe_images=len(ids),valid=bool(event['valid_counterfactual']),invalid_reason=event.get('invalid_reason',''),normal_monitor_skip=event.get('normal_monitor_skip'),uncertain=True)
        if row['valid']:
            branch={};objects={};hashes={}
            for policy in ['update','skip','repeat_update']:
                path=folder/f'event_{index}_{policy}.json'
                if not path.exists():
                    if policy=='repeat_update':continue
                    raise FileNotFoundError(str(path))
                branch[policy],objects[policy]=evaluate(path,gt,ids,cats,policy);hashes[policy]=sha(path)
            update,skip=branch['update'],branch['skip'];u=update['AP95_pp']-skip['AP95_pp'];row.update(branch_metrics=branch,prediction_sha256=hashes,U_AP95_pp=u,U_AP50_pp=update['AP50_pp']-skip['AP50_pp'],raw_sign='beneficial' if u>0 else 'harmful' if u<0 else 'neutral')
            for k in ['TP','FP','FN']:row['delta_'+k]=update[k]-skip[k]
            row['tide_count_changes']={k:update['tide_instance_counts'].get(k,0)-skip['tide_instance_counts'].get(k,0) for k in set(update['tide_instance_counts'])|set(skip['tide_instance_counts'])}
            fates=dict(shared_detected=0,recovered=0,newly_missed=0,shared_missed=0);changes=[];objectrows=[]
            assert objects['update'].keys()==objects['skip'].keys()
            for gid in sorted(objects['skip']):
                b,c=objects['skip'][gid],objects['update'][gid];g=gt.anns[gid]
                fate='shared_detected' if b['detected'] and c['detected'] else 'recovered' if c['detected'] else 'newly_missed' if b['detected'] else 'shared_missed';fates[fate]+=1
                delta=c['IoU']-b['IoU'] if fate=='shared_detected' else None
                if delta is not None:changes.append(delta)
                objectrows.append(dict(gt_id=gid,image_id=g['image_id'],category_id=g['category_id'],area=g['area'],size='small' if g['area']<1024 else 'medium' if g['area']<9216 else 'large',fate=fate,skip_IoU=b['IoU'],update_IoU=c['IoU'],IoU_delta=delta,skip_score=b['score'],update_score=c['score']))
            assert row['delta_FN']==fates['newly_missed']-fates['recovered']
            with (out/f'candidate_{index}_paired_gt_objects.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(objectrows[0]));w.writeheader();w.writerows(objectrows)
            row.update(fates=fates,mean_IoU_delta_shared=float(np.mean(changes)) if changes else None,shared_localization_degraded=sum(x<0 for x in changes),shared_localization_improved=sum(x>0 for x in changes))
            if 'repeat_update' in branch:
                noise=abs(branch['repeat_update']['AP95_pp']-update['AP95_pp']);ru=branch['repeat_update']['AP95_pp']-skip['AP95_pp'];uncertain=abs(u)<=noise+1e-12 or np.sign(u)!=np.sign(ru)
                row.update(repeat_discrepancy_AP95_pp=noise,uncertain=bool(uncertain),robust_sign='uncertain' if uncertain else row['raw_sign'])
            else:row.update(robust_sign='uncertain',numerical_control_reason='RepeatUpdate missing or native candidate undefined')
        write_json(dest,row);rows.append(row)
        write_json(out/'progress.json',dict(completed_candidates=len(rows),expected=50,updated=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        print(name,'offline candidate',index,len(rows),'/50',flush=True)
    keys=sorted(set().union(*(x.keys() for x in rows)))
    with (out/'candidate_events.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)
    write_json(out/'SUCCESS.json',dict(status='offline_event_errors_complete',flow=name,candidates=50,valid=sum(r['valid'] for r in rows),manifest_sha256=sha(folder/'manifest.json'),events_sha256=sha(folder/'events.json'),annotation_sha256=sha(annpath),evaluation_category_ids=cats,
        rules='AP50:95 and AP50 in percentage points; score0.5,IoU0.5,maxDet100 standard counts; TIDE classification/localization/other counts independently categorized at score0.5,positiveIoU0.5,backgroundIoU0.1; same-GT fate/IoU pairs.',
        qualifier='Offline Update-minus-Skip of whole native event, not optimizer-only. FP/background mean unmatched to supplied annotations; partial label coverage limits background claims. Within-flow50 events not independent. Repeat discrepancy is observed, not a calibrated error bound. Completion here does not release the interim scientific gate.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--flow',required=True);a=p.parse_args();folder=R/'results/update_utility_formal50'/a.flow
    with (R/'logs'/f'formal50_event_errors_{a.flow}.log').open('a') as log,contextlib.redirect_stdout(log):analyze_flow(folder)
