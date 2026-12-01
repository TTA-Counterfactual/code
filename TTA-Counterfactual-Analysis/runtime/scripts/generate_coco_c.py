import argparse,json,hashlib,os,time,importlib.metadata
from pathlib import Path
import numpy as np
from PIL import Image
from imagecorruptions import corrupt
import imagecorruptions.corruptions as ic
p=argparse.ArgumentParser();p.add_argument('--validate-only',action='store_true');p.add_argument('--severity',type=int,choices=range(1,6),default=5);p.add_argument('--corruptions',nargs='+');args=p.parse_args()
R=Path(__file__).resolve().parents[1];SRC=R/'data/coco';OUT=R/f'data/coco_c/severity_{args.severity}';OUT.mkdir(parents=True,exist_ok=True)
original_gaussian=ic.gaussian
def gaussian_compat(*args,**kw):
    if 'multichannel' in kw:kw['channel_axis']=-1 if kw.pop('multichannel') else None
    return original_gaussian(*args,**kw)
ic.gaussian=gaussian_compat
names=['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression']
annfile=SRC/'annotations/instances_val2017.json';ann=json.loads(annfile.read_text())
spec=dict(corruptions=names,severity=args.severity,base_seed=20261009,annotation_sha256=hashlib.sha256(annfile.read_bytes()).hexdigest(),format='PNG lossless, original resolution',versions={n:importlib.metadata.version(n) for n in ['imagecorruptions','numpy','scikit-image','Pillow']},compatibility='multichannel=True -> channel_axis=-1 for skimage gaussian; identical channel semantics')
specfile=OUT/'source_spec.json'
if specfile.exists():assert json.loads(specfile.read_text())==spec,'Changed generation protocol requires a new output directory'
else:specfile.write_text(json.dumps(spec,indent=2))
selected=args.corruptions or names;assert set(selected)<=set(names)
if args.validate_only:
    image=np.array(Image.open(SRC/'val2017'/ann['images'][0]['file_name']).convert('RGB'))
    for name in selected:
        try:
            result=corrupt(image,corruption_name=name,severity=args.severity);assert result.shape==image.shape; print(name,'VALID',flush=True)
        except Exception as e:print(name,'FAILED',repr(e),flush=True);raise
    raise SystemExit(0)
annout=json.loads(json.dumps(ann))
for info in annout['images']:info['file_name']=Path(info['file_name']).with_suffix('.png').name
(OUT/'instances_val2017.json').write_text(json.dumps(annout))
for name in selected:
    dest=OUT/name;dest.mkdir(exist_ok=True)
    done=dest/'SUCCESS.json'
    if done.exists():print('Already complete:',name,flush=True);continue
    try:
        for i,info in enumerate(ann['images']):
            target=dest/Path(info['file_name']).with_suffix('.png')
            if target.exists():
                with Image.open(target) as im:assert im.size==(info['width'],info['height']);im.verify()
                continue
            seed=int.from_bytes(hashlib.sha256(f'20261009:{name}:{args.severity}:{info["id"]}'.encode()).digest()[:4],'little');np.random.seed(seed)
            image=np.array(Image.open(SRC/'val2017'/info['file_name']).convert('RGB'))
            result=corrupt(image,corruption_name=name,severity=args.severity)
            assert result.shape==image.shape and result.dtype==np.uint8
            temp=target.with_suffix('.tmp');Image.fromarray(result).save(temp,format='PNG');os.replace(temp,target)
            if (i+1)%100==0:print(name,i+1,'/',len(ann['images']),flush=True)
        assert all((dest/Path(info['file_name']).with_suffix('.png')).exists() for info in ann['images'])
        done.write_text(json.dumps(dict(status='succeeded',images=len(ann['images']),severity=args.severity,corruption=name,spec=spec)))
    except Exception as e:
        (dest/'FAILED.json').write_text(json.dumps(dict(status='failed',error=repr(e))));print(name,'FAILED',repr(e),flush=True)
