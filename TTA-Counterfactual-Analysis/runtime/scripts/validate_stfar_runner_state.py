"""Native GPU complete-object Runner replay on cached unlabeled batches.

This is a state-validation experiment, not a benchmark or update utility result.
It does not establish full-loader iterator resumption beyond the cached inputs.
"""
import io,os,sys,json,hashlib,random,traceback,logging
from pathlib import Path
from collections import deque
import numpy as np,torch
import cloudpickle
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'STFAR'),str(R/'scripts')]
import tta
from mmcv import Config
from mmcv.utils import import_modules_from_strings,build_from_cfg
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_runner,build_optimizer,Fp16OptimizerHook,HOOKS
from ssod.datasets import build_dataset,build_dataloader
from ssod.utils import patch_config
OUT=R/'results/state_validation/stfar_cached_runner'
MODULE_PATHS={}
def digest(value,h=None,seen=None):
    own=h is None
    if own:h=hashlib.sha256()
    if seen is None:seen={}
    if isinstance(value,torch.nn.Module):
        assert id(value) in MODULE_PATHS,'Uncovered module reference'
        h.update(('module-reference:'+MODULE_PATHS[id(value)]).encode())
        return h.hexdigest() if own else None
    tracked=isinstance(value,(dict,list,tuple,deque,set,frozenset)) or (hasattr(value,'__dict__') and not isinstance(value,torch.Tensor) and not callable(value))
    if tracked:
        if id(value) in seen:
            h.update(('object-reference:'+str(seen[id(value)])).encode())
            return h.hexdigest() if own else None
        seen[id(value)]=len(seen)
    if isinstance(value,np.random.RandomState):
        h.update(b'numpy-RandomState:');digest(value.get_state(),h,seen)
    elif isinstance(value,np.random.Generator):
        h.update(('numpy-Generator:'+type(value.bit_generator).__name__).encode());digest(value.bit_generator.state,h,seen)
    elif isinstance(value,torch.Generator):
        h.update(('torch-Generator:'+str(value.device)).encode());digest(value.get_state(),h,seen)
    elif isinstance(value,torch.Tensor):
        x=value.detach().cpu().contiguous();h.update(str((str(x.dtype),tuple(x.shape),str(value.device))).encode());h.update(x.numpy().tobytes())
    elif isinstance(value,dict):
        for k in sorted(value,key=str):digest(k,h,seen);digest(value[k],h,seen)
    elif isinstance(value,(list,tuple,deque)):
        h.update(type(value).__name__.encode())
        for x in value:digest(x,h,seen)
    elif isinstance(value,(set,frozenset)):
        for x in sorted(value,key=str):digest(x,h,seen)
    elif isinstance(value,np.ndarray):h.update(str((value.dtype,value.shape)).encode());h.update(value.tobytes())
    elif value is None or isinstance(value,(str,int,float,bool,np.generic)):h.update(repr(value).encode())
    elif isinstance(value,(torch.device,torch.dtype)):h.update(str(value).encode())
    elif callable(value):h.update((getattr(value,'__module__','')+getattr(value,'__qualname__',type(value).__name__)).encode())
    elif hasattr(value,'__dict__'):h.update((type(value).__module__+'.'+type(value).__name__).encode());digest(vars(value),h,seen)
    else:raise TypeError('Uncovered state type: '+type(value).__module__+'.'+type(value).__name__)
    if own:return h.hexdigest()
def aliases(runner):
    names={id(p):n for n,p in runner.model.named_parameters()}
    return [[names[id(p)] for p in g['params']] for g in runner.optimizer.param_groups]
def components(runner):
    global MODULE_PATHS
    MODULE_PATHS={id(m):n for n,m in runner.model.named_modules()}
    out={}
    for name,mod in runner.model.named_modules():
        for k,v in vars(mod).items():
            if k not in ['_parameters','_buffers','_modules']:out['attr:'+name+'.'+k]=digest(v)
    for n,b in runner.model.named_buffers():out['buffer:'+n]=digest(b)
    for n,p in runner.model.named_parameters():out['param:'+n]=digest((p.requires_grad,p,p.grad))
    out['optimizer']=digest(runner.optimizer.state_dict());out['aliases']=digest(aliases(runner))
    out['cursor']=digest((runner.iter,runner.epoch,runner.inner_iter,runner.max_iters,runner.max_epochs))
    for h in runner.hooks:
        if type(h).__name__ in ['Fp16OptimizerHook','MeanTeacher','StepLrUpdaterHook','NumClassCheckHook']:out['hook:'+type(h).__name__]=digest(vars(h))
    return out
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def reset_rng(value):
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['torch']);torch.cuda.set_rng_state_all(value['cuda'])
def step(runner,batch,index):
    runner._inner_iter=index;runner.call_hook('before_train_iter');runner.run_iter(batch,train_mode=True);runner.call_hook('after_train_iter');runner._iter+=1;torch.cuda.synchronize()
    return float(runner.outputs['loss'].detach().cpu())
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'SUCCESS.json').exists():print('Already validated:',OUT);return
    if (OUT/'FAILED.json').exists():print('Previous failure retained; diagnose/archive explicitly before retry');raise SystemExit(1)
    assert 'stfar_env' in sys.executable.lower() and torch.cuda.is_available()
    random.seed(20261009);np.random.seed(20261009);torch.manual_seed(20261009)
    cfg=Config.fromfile(str(R/'configs/stfar_coco_c_gaussian_noise.py'))
    cfg.work_dir=OUT.as_posix();cfg=patch_config(cfg)
    if cfg.get('custom_imports'):import_modules_from_strings(**cfg.custom_imports)
    from mmdet.models import build_detector
    model=build_detector(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    dataset=build_dataset(cfg.data.train)
    loader=build_dataloader(dataset,cfg.data.samples_per_gpu,0,len(cfg.gpu_ids),dist=False,seed=20261009,shuffle=False,sampler_cfg=cfg.data.get('sampler',{}).get('train',{}))
    model.CLASSES=dataset.CLASSES;model=MMDataParallel(model.cuda(0),device_ids=[0])
    optimizer=build_optimizer(model,cfg.optimizer)
    runner=build_runner(cfg.runner,default_args=dict(model=model,optimizer=optimizer,work_dir=cfg.work_dir,logger=logging.getLogger('stfar_state_validation'),meta={'seed':20261009}))
    runner.register_training_hooks(cfg.lr_config,Fp16OptimizerHook(**cfg.optimizer_config,**cfg.fp16,distributed=False),None,None,cfg.get('momentum_config'))
    for settings in cfg.custom_hooks:
        args=settings.copy();priority=args.pop('priority','NORMAL');runner.register_hook(build_from_cfg(args,HOOKS),priority=priority)
    runner.load_checkpoint(cfg.load_from);runner.data_loader=loader;runner._max_iters=runner.max_epochs*len(loader);runner.model.train()
    runner.call_hook('before_run');runner.call_hook('before_train_epoch')
    batches=[];iterator=iter(loader)
    for i in range(9):batches.append(next(iterator))
    # The configured pipeline contains only PseudoSamples, never LoadAnnotations.
    assert 'LoadAnnotations' not in repr(cfg.data.train.pipeline)
    initial=digest([p for n,p in runner.model.named_parameters() if 'student.' in n])
    losses=[]
    for i in range(8):losses.append(step(runner,batches[i],i));print('Actual GPU prefix',i+1,'loss',losses[-1],flush=True)
    assert digest([p for n,p in runner.model.named_parameters() if 'student.' in n])!=initial,'No student parameter update occurred in prefix'
    for h in runner.hooks:
        if isinstance(h,Fp16OptimizerHook):assert not h.loss_scaler._per_optimizer_states,'Capture must be after completed AMP step/update'
    print('Capturing adaptation state components',flush=True);expected=components(runner);print('Component fingerprints complete',len(expected),flush=True)
    # GradScaler.__getstate__ intentionally replaces CUDA scale/tracker tensors
    # with lazy scalar initialization. Preserve raw fields too for exact replay.
    scaler_fields={i:dict(vars(h.loss_scaler)) for i,h in enumerate(runner.hooks) if isinstance(h,Fp16OptimizerHook)}
    payload=dict(runner=runner,gradients={n:None if p.grad is None else p.grad.detach().clone() for n,p in runner.model.named_parameters()},scaler_fields=scaler_fields,rng=rng(),cached_batches=batches,cache_cursor=8,aliases=aliases(runner),components=expected,config=cfg.dump(),scope='Complete Runner object graph + explicit gradients/AMP internals/RNG; next cached batch only, not full-loader iterator resumption')
    print('Serializing complete Runner object graph',flush=True);stream=io.BytesIO();torch.save(payload,stream,pickle_module=cloudpickle);blob=stream.getvalue();(OUT/'temporary_state.pth').write_bytes(blob);print('Serialized bytes',len(blob),flush=True)
    normal_loss=step(runner,batches[8],8);normal=components(runner);normal_rng=rng()
    restored=torch.load(io.BytesIO(blob));other=restored['runner']
    for i,fields in restored['scaler_fields'].items():vars(other.hooks[i].loss_scaler).clear();vars(other.hooks[i].loss_scaler).update(fields)
    for n,p in other.model.named_parameters():p.grad=restored['gradients'][n]
    assert aliases(other)==restored['aliases'],'Optimizer aliases detached'
    got=components(other);differences=[k for k in set(got)|set(expected) if got.get(k)!=expected.get(k)]
    assert not differences,'Roundtrip state differs: '+repr(differences[:30])
    reset_rng(restored['rng']);replay_loss=step(other,restored['cached_batches'][8],8);replay=components(other)
    differences=[k for k in set(normal)|set(replay) if normal.get(k)!=replay.get(k)]
    assert normal_loss==replay_loss and not differences,'Next GPU adaptation differs: '+repr(differences[:30])
    assert digest(normal_rng)==digest(rng()),'Next-step RNG trajectory differs'
    result=dict(status='succeeded',python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,prefix_iterations=8,cached_batches=9,normal_next_loss=normal_loss,replayed_next_loss=replay_loss,bitwise_adaptation_state_replay=True,optimizer_aliases_preserved=True,whole_runner_serialized=True,state_bytes=len(blob),components=len(expected),scope=payload['scope'],limitation='Does not validate arbitrary future sampler iterator resumption or estimate STFAR update utility')
    (OUT/'SUCCESS.json').write_text(json.dumps(result,indent=2));(OUT/'temporary_state.pth').unlink();print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True);(OUT/'FAILED.json').write_text(json.dumps(dict(status='failed',error=traceback.format_exc(),scope='No validated state-replay claim'),indent=2));raise
