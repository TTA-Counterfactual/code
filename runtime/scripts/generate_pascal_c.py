import hashlib,json,os,importlib.metadata,argparse
from pathlib import Path
import numpy as np
from PIL import Image
from imagecorruptions import corrupt
import imagecorruptions.corruptions as ic
p=argparse.ArgumentParser();p.add_argument('--severity',type=int,choices=range(1,6),default=5);p.add_argument('--corruptions',nargs='+');args=p.parse_args()
R=Path(__file__).resolve().parents[1];SRC=R/'data/pascal/VOCdevkit/VOC2007';OUT=R/f'data/pascal_c/severity_{args.severity}';OUT.mkdir(parents=True,exist_ok=True)
original_gaussian=ic.gaussian
def gaussian_compat(*args,**kw):
    if 'multichannel' in kw:kw['channel_axis']=-1 if kw.pop('multichannel') else None
    return original_gaussian(*args,**kw)
ic.gaussian=gaussian_compat
ids=(SRC/'ImageSets/Main/test.txt').read_text().split()
names=['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression']
spec=dict(corruptions=names,severity=args.severity,seed=20261009,images=len(ids),original_annotations=str(SRC/'Annotations'),split_sha256=hashlib.sha256((SRC/'ImageSets/Main/test.txt').read_bytes()).hexdigest(),image_extension='.png',format='Lossless PNG; original resolution; original XML GT must be reused with file-path mapping',versions={n:importlib.metadata.version(n) for n in ['imagecorruptions','numpy','scikit-image','Pillow']})
sp=OUT/'source_spec.json'
if sp.exists():assert json.loads(sp.read_text())==spec
else:sp.write_text(json.dumps(spec,indent=2))
selected=args.corruptions or names;assert set(selected)<=set(names)
for name in selected:
    dest=OUT/name;dest.mkdir(exist_ok=True)
    if (dest/'SUCCESS.json').exists():continue
    try:
        for i,ident in enumerate(ids):
            target=dest/(ident+'.png')
            if target.exists():
                with Image.open(target) as im:im.verify()
                continue
            np.random.seed(int.from_bytes(hashlib.sha256(f'20261009:{name}:{args.severity}:{ident}'.encode()).digest()[:4],'little'))
            image=np.array(Image.open(SRC/'JPEGImages'/(ident+'.jpg')).convert('RGB'))
            result=corrupt(image,corruption_name=name,severity=args.severity);assert result.shape==image.shape
            temp=target.with_suffix('.tmp');Image.fromarray(result).save(temp,format='PNG');os.replace(temp,target)
            if (i+1)%100==0:print(name,i+1,'/',len(ids),flush=True)
        assert all((dest/(ident+'.png')).exists() for ident in ids)
        (dest/'SUCCESS.json').write_text(json.dumps(dict(status='succeeded',images=len(ids),spec=spec)))
    except Exception as e:(dest/'FAILED.json').write_text(json.dumps(dict(status='failed',error=repr(e))));print(name,'FAILED',repr(e),flush=True)
