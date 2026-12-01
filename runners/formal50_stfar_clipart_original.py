# Historical source SHA-256: 3af791ea19a8b5b029035aa98f5e8435164f9fe2bfe08ac9187563b59059af75
"""Official STFAR Runner; sampled complete-packet Update/Skip plus same-update control."""
import os,sys,json,io,random,gc,logging,hashlib,datetime,traceback,argparse
from pathlib import Path
import numpy as np,torch
import validate_stfar_runner_state as v
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmdet.models import build_detector
from mmdet.apis import inference_detector
from portable_native_paths import relocate
from s1_checkpoint import atomic_write, remap_dawn
from stfar_s1_checkpoint import save_stfar, resume_stfar, write_events
R=Path(os.environ['TTA_S1_INPUT']);OUT=None
def restore(blob):
    payload=torch.load(io.BytesIO(blob));runner=payload['runner']
    for i,fields in payload['scaler_fields'].items():vars(runner.hooks[i].loss_scaler).clear();vars(runner.hooks[i].loss_scaler).update(fields)
    for n,p in runner.model.named_parameters():p.grad=payload['gradients'][n]
    from stfar_restore_diagnostics import verify
    verify(runner,payload,blob,OUT,v)
    v.reset_rng(payload['rng']);assert v.digest(v.rng())==v.digest(payload['rng']), 'Restored RNG mismatch';return runner,payload
def probe(runner,cfg,images,cats):
    before=v.components(runner);random_before=v.rng();model=runner.model.module.student;flags={n:m.training for n,m in model.named_modules()};had_cfg=hasattr(model,'cfg');old_cfg=getattr(model,'cfg',None)
    model.eval();model.cfg=cfg;records=[]
    try:
        with torch.no_grad():
            for image in images:
                outputs=inference_detector(model,image['file_name'])
                for cls,boxes in enumerate(outputs):
                    for b in boxes:records.append(dict(image_id=image['id'],category_id=cats[cls]['id'],bbox=[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])],score=float(b[4])))
    finally:
        for n,m in model.named_modules():m.training=flags[n]
        if had_cfg:model.cfg=old_cfg
        else:del model.cfg
        v.reset_rng(random_before)
    after=v.components(runner)
    assert after==before,'Probe mutated adaptation state: '+repr([k for k in set(before)|set(after) if before.get(k)!=after.get(k)][:25])
    return records
def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True);parser.add_argument('--stop-after-packet',type=int);parser.add_argument('--check-input',action='store_true');args=parser.parse_args()
    if args.seed not in (20261012,20261013,20261014):raise ValueError('Not a prespecified new seed')
    if args.stop_after_packet is not None and not 0<args.stop_after_packet<2000:raise ValueError('Pilot cursor must precede the full endpoint')
    OUT=Path(os.environ['TTA_S1_OUTPUT']);OUT.mkdir(parents=True,exist_ok=True)
    assert 'stfar_env' in sys.executable.lower() and (args.check_input or torch.cuda.is_available())
    assert (R/'results/state_validation/stfar_cached_runner/RESTORE_ONLY_AUDIT.json').exists() and (R/'results/state_validation/stfar_probe_noise/SUCCESS.json').exists()
    if (OUT/'PREDICTIONS_SUCCESS.json').exists():print('Completed predictions preserved');return
    assert not (OUT/'FAILED.json').exists(),'Explicit diagnosis/archive required before retry'
    archived=R/'results/update_utility_formal50/stfar_clipart_original_seed20261009/manifest.json'
    protocol=json.loads(archived.read_bytes());seed=args.seed
    template=json.loads((R/'configs/formal50_clipart_original_adapter.json').read_bytes())
    if template!=protocol:raise ValueError('clipart_original plan differs from the recorded native stream')
    protocol['seed']=seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    ann=json.loads((R/'data/formal50_adapters/clipart_original/instances.json').read_text());lookup={x['id']:x for x in remap_dawn(ann['images'],R)};probes=[lookup[i] for i in protocol['probe_image_ids']];stream=[lookup[i] for i in protocol['stream_image_ids']]
    assert len(probes)==100 and len(stream)==400 and not(set(protocol['probe_image_ids'])&set(protocol['stream_image_ids']))
    # Adaptation loader annotations contain image metadata/categories and zero GT boxes.
    loader_ann=OUT/'stream_images_only.json';loader_ann.write_text(json.dumps(dict(images=stream,categories=ann['categories'],annotations=[])))
    native=Config.fromfile(str(R/'configs/stfar_clipart_windows.py'));cfg=Config(relocate(native._cfg_dict.to_dict()),filename=native.filename);cfg.seed=seed;cfg.work_dir=OUT.as_posix()
    cfg.load_from=(R/'checkpoints/stfar/model_weight/res50_voc.pth').as_posix()
    original_pipeline=cfg.data.train.pipeline
    def strip_labels(node):
        if isinstance(node,dict):
            if node.get('type')=='LoadAnnotations':node.clear();node.update(type='PseudoSamples',with_bbox=True)
            for value in node.values():strip_labels(value)
        elif isinstance(node,list):
            for value in node:strip_labels(value)
    strip_labels(original_pipeline)
    cfg.data.train=dict(type='CocoDataset',ann_file=loader_ann.as_posix(),img_prefix='',pipeline=original_pipeline,classes=tuple(c['name'] for c in ann['categories']),filter_empty_gt=False)
    cfg=v.patch_config(cfg);assert 'LoadAnnotations' not in repr(cfg.data.train.pipeline)
    if cfg.get('custom_imports'):import_modules_from_strings(**cfg.custom_imports)
    dataset=v.build_dataset(cfg.data.train);assert dataset.img_ids==protocol['stream_image_ids']
    loader=v.build_dataloader(dataset,cfg.data.samples_per_gpu,0,len(cfg.gpu_ids),dist=False,seed=seed,shuffle=False,sampler_cfg=cfg.data.get('sampler',{}).get('train',{}));assert len(loader)==200
    if args.check_input:
        from stfar_stream_resume import verify_resume
        assert len(set(protocol['stream_image_ids']))==400 and len(set(protocol['probe_image_ids']))==100
        assert len(dataset.CLASSES)==protocol['head_classes']==20 and cfg.runner.max_epochs==protocol['stfar_epochs']==10
        features=cfg.model.train_cfg
        assert all(Path(path).is_file() for path in (cfg.load_from,features.image_feature_path,features.instance_feature_path))
        selections=protocol['sample_update_indices_one_based']
        assert selections==sorted(set(selections)) and all(1<=index<=len(loader)*cfg.runner.max_epochs for index in selections)
        assert len(protocol['sample_update_indices_one_based'])==50
        assert all(Path(row['file_name']).is_file() for row in stream+probes)
        assert all(dataset.get_ann_info(i)['bboxes'].size==0 for i in range(len(dataset)))
        report=verify_resume(loader,torch,v,seed)
        report.update(condition='clipart_original',stream_images=len(stream),probe_images=len(probes),native_packets=len(loader),archived_manifest_sha256=hashlib.sha256(archived.read_bytes()).hexdigest())
        report.update(exposure_epochs=cfg.runner.max_epochs,exposure_packets=len(loader)*cfg.runner.max_epochs)
        if report['cuda_context_created']:raise ValueError('CPU loader check initialized CUDA')
        atomic_write(OUT/'CPU_INPUT_SUCCESS.json',json.dumps(report,indent=2).encode('utf-8'))
        print(json.dumps(report),flush=True)
        return
    if (OUT/'latest_state.pt').exists():raise ValueError('Clipart multi-epoch GPU restart has not been qualified')
    model=build_detector(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'));model.CLASSES=dataset.CLASSES;model=v.MMDataParallel(model.cuda(0),device_ids=[0]);optimizer=v.build_optimizer(model,cfg.optimizer)
    runner=v.build_runner(cfg.runner,default_args=dict(model=model,optimizer=optimizer,work_dir=str(OUT),logger=logging.getLogger('stfar_counterfactual'),meta={'seed':seed}))
    runner.register_training_hooks(cfg.lr_config,v.Fp16OptimizerHook(**cfg.optimizer_config,**cfg.fp16,distributed=False),None,None,cfg.get('momentum_config'))
    for settings in cfg.custom_hooks:
        hook_args=settings.copy();priority=hook_args.pop('priority','NORMAL');runner.register_hook(v.build_from_cfg(hook_args,v.HOOKS),priority=priority)
    runner.load_checkpoint(cfg.load_from);runner.data_loader=loader;runner._max_iters=len(loader)*runner.max_epochs;runner.model.train();runner.call_hook('before_run')
    events=[]
    (OUT/'config.py').write_text(cfg.dump());(OUT/'manifest.json').write_text(json.dumps(protocol,indent=2))
    (OUT/'execution_provenance.json').write_text(json.dumps(dict(python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,seed=seed,STFAR_commit='e371d762ebbc934433b02511f3d3f202dddf5f1c',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),started=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    def exposure_batches():
        for epoch in range(runner.max_epochs):
            runner._epoch=epoch;runner.call_hook('before_train_epoch')
            for batch in loader:yield batch
            runner.call_hook('after_train_epoch')
    for index,batch in enumerate(exposure_batches(),1):
        if index not in protocol['sample_update_indices_one_based']:
            v.step(runner,batch,(index-1)%len(loader))
        else:
            pre_weights={n:p.detach().cpu().clone() for n,p in runner.model.module.student.named_parameters()};components=v.components(runner)
            scaler={i:dict(vars(h.loss_scaler)) for i,h in enumerate(runner.hooks) if isinstance(h,v.Fp16OptimizerHook)}
            assert all(not h.loss_scaler._per_optimizer_states for h in runner.hooks if isinstance(h,v.Fp16OptimizerHook))
            payload=dict(runner=runner,gradients={n:None if p.grad is None else p.grad.detach().clone() for n,p in runner.model.named_parameters()},scaler_fields=scaler,rng=v.rng(),cached_batch=batch,aliases=v.aliases(runner),components=components)
            state=io.BytesIO();torch.save(payload,state,pickle_module=v.cloudpickle);blob=state.getvalue();del state,payload
            loss=v.step(runner,batch,(index-1)%len(loader));normal_rng=v.rng();normal_components=v.components(runner)
            (OUT/f'event_{index}_update.json').write_text(json.dumps(probe(runner,cfg,probes,ann['categories'])))
            change=sum(float(((p.detach().cpu().double()-pre_weights[n].double())**2).sum()) for n,p in runner.model.module.student.named_parameters())**.5
            for policy in ['repeat_update','skip']:
                branch,saved=restore(blob)
                if policy=='repeat_update':v.step(branch,saved['cached_batch'],(index-1)%len(loader))
                else:
                    # Skip the whole adaptation packet: no EMA/forward/memory/SGD;
                    # only observation cursor advances. This is not optimizer-only skip.
                    branch._inner_iter=(index-1)%len(loader);branch._iter+=1
                (OUT/f'event_{index}_{policy}.json').write_text(json.dumps(probe(branch,cfg,probes,ann['categories'])))
                del branch,saved;gc.collect();torch.cuda.empty_cache()
            v.reset_rng(normal_rng);assert v.components(runner)==normal_components,'Original normal flow changed by branches'
            events.append(dict(branch_audit=dict(common_prestate_sha256=hashlib.sha256(blob).hexdigest(),prestate_component_fingerprint=hashlib.sha256(json.dumps(components,sort_keys=True).encode()).hexdigest(),restore_components_and_aliases_verified=True,restore_rng_verified=True,normal_flow_state_verified=True,update_native_packets=1,skip_native_packets=0,skip_semantics='whole native packet incl EMA/memory/SGD; observation cursor advances',GT_used_in_decision=False),stream_index=index,image_ids=protocol['stream_image_ids'][2*((index-1)%len(loader)):2*((index-1)%len(loader))+2],student_parameter_update_L2=change,native_loss=loss,native_log_vars={k:float(x) for k,x in runner.outputs['log_vars'].items()},valid_counterfactual=True,restored_components=len(components),state_bytes=len(blob)))
            write_events(OUT,events);del blob,pre_weights;gc.collect();torch.cuda.empty_cache();print('Three real paired branch predictions',index,flush=True)
        if index==args.stop_after_packet or (index in protocol['sample_update_indices_one_based'] and (len(events)==1 or len(events)%5==0)):
            save_stfar(OUT,runner,cfg,protocol,events,v)
        if index==args.stop_after_packet:
            atomic_write(OUT/'PILOT_SEGMENT.json',json.dumps(dict(status='pilot_segment_complete',cursor=index,resume_from_packet=offset,events=len(events),components=v.components(runner),rng_sha256=v.digest(v.rng()))).encode())
            return
        if index%25==0:
            (OUT/'progress.json').write_text(json.dumps(dict(updates=index,total=2000,sampled_events=len(events))));print('Official normal STFAR independent stream',index,'/2000',flush=True)
    assert len(events)==50
    (OUT/'PREDICTIONS_SUCCESS.json').write_text(json.dumps(dict(status='predictions_complete',updates=2000,images=4000,probe_images=100,events=50,branches_per_event=3,manifest_sha256=hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest(),scope='Real official STFAR native GPU normal stream, whole-packet local Update/Skip plus repeat-Update numerical control; offline utilities pending'),indent=2))
if __name__=='__main__':
    try:main()
    except Exception:
        if OUT is not None:(OUT/'FAILED.json').write_text(json.dumps(dict(status='failed',traceback=traceback.format_exc()),indent=2))
        raise
