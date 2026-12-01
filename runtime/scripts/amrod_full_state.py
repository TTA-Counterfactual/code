import io,hashlib,random
import numpy as np
import torch

def parameter_aliases(model):
    names={id(p):name for name,p in model.named_parameters()}
    groups=[[names[id(p)] for p in group['params']] for group in model.optimizer.param_groups]
    return groups

def _hash(value,h):
    if isinstance(value,torch.Tensor):
        t=value.detach().cpu().contiguous();h.update(str((str(t.dtype),tuple(t.shape),str(value.device))).encode());h.update(t.numpy().tobytes())
    elif isinstance(value,dict):
        for key in sorted(value,key=lambda x:str(x)):_hash(key,h);_hash(value[key],h)
    elif isinstance(value,(list,tuple)):
        h.update(type(value).__name__.encode())
        for item in value:_hash(item,h)
    elif isinstance(value,(set,frozenset)):
        for item in sorted(value,key=str):_hash(item,h)
    elif isinstance(value,np.ndarray):h.update(str((value.dtype,value.shape)).encode());h.update(value.tobytes())
    elif value is None or isinstance(value,(str,int,float,bool)):h.update(repr(value).encode())
    elif callable(value):h.update((getattr(value,'__module__','')+getattr(value,'__qualname__',type(value).__name__)).encode())
    elif hasattr(value,'__dict__'):
        # Box2BoxTransform/Matcher metadata must hash by values, not address repr.
        h.update((type(value).__module__+'.'+type(value).__name__).encode());_hash(vars(value),h)
    elif isinstance(value,(torch.device,torch.dtype)):h.update(str(value).encode())
    else:raise TypeError('Uncovered state type: '+type(value).__module__+'.'+type(value).__name__)

def state_components(model):
    result={}
    def add(key,value):
        h=hashlib.sha256();_hash(value,h);result[key]=h.hexdigest()
    for name,module in model.named_modules():
        for k,v in module.__dict__.items():
            if k not in ['_parameters','_buffers','_modules','optimizer']:add('attr:'+name+'.'+k,v)
    for name,b in model.named_buffers():add('buffer:'+name,b)
    for name,p in model.named_parameters():add('param:'+name,(p.requires_grad,p,p.grad))
    add('optimizer',model.optimizer.state_dict());add('aliases',parameter_aliases(model))
    return result

def state_fingerprint(model):
    h=hashlib.sha256()
    for name,module in model.named_modules():
        _hash(name,h)
        attrs={k:v for k,v in module.__dict__.items() if k not in ['_parameters','_buffers','_modules','optimizer']}
        _hash(attrs,h)
    _hash(dict(model.named_buffers()),h)
    for name,p in model.named_parameters():
        _hash((name,p.requires_grad),h);_hash(p,h);_hash(p.grad,h)
    _hash(model.optimizer.state_dict(),h);_hash(parameter_aliases(model),h)
    return h.hexdigest()

def capture(model,cursor,config,manifest):
    # Serialize the ENTIRE official object graph jointly with its optimizer aliases.
    # This includes student,teacher,anchor,query/value heads,buffers,counters,histories,
    # thresholds,monitoring state and every module-owned Python attribute.
    payload=dict(algorithm=model,gradients={n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()},python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),cursor=cursor,config=config,manifest=manifest,fingerprint=state_fingerprint(model),components=state_components(model),optimizer_aliases=parameter_aliases(model),format='whole-object-graph-v2')
    stream=io.BytesIO();torch.save(payload,stream);return stream.getvalue()

def restore(blob):
    # Preserve original CPU/CUDA tensor placement; do not map all tensors to CUDA.
    payload=torch.load(io.BytesIO(blob));model=payload['algorithm']
    for name,p in model.named_parameters():
        grad=payload['gradients'][name];p.grad=None if grad is None else grad.to(p.device).clone()
    assert parameter_aliases(model)==payload['optimizer_aliases'],'Optimizer references are detached from restored parameters'
    actual=state_components(model);expected=payload['components']
    differences=[k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k)]
    assert not differences,'Full-state roundtrip mismatches: '+repr(differences[:50])
    assert state_fingerprint(model)==payload['fingerprint'],'Full-state aggregate mismatch'
    random.setstate(payload['python_rng']);np.random.set_state(payload['numpy_rng']);torch.set_rng_state(payload['torch_rng']);torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return model,payload
