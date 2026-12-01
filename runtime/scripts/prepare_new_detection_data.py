"""Validate original detection annotations and export COCO IDs without changing heads."""
import argparse,json,xml.etree.ElementTree as ET,hashlib,datetime
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['dawn','exdark'],required=True);p.add_argument('--exclude-invalid-images',action='store_true');a=p.parse_args()
assert a.dataset.lower() in [x.lower() for x in json.loads((R/'configs/final_dataset_scope.json').read_text())['final_datasets']], 'Cancelled dataset; preparation disabled'
cats=json.loads((R/'data/coco/annotations/instances_val2017.json').read_text())['categories']
ids={c['name']:c['id'] for c in cats};aliases={'motorbike':'motorcycle','bike':'bicycle','people':'person','table':'dining table'}
out=R/'data'/a.dataset/'prepared';out.mkdir(parents=True,exist_ok=True)
images=[];boxes=[];issues=[];classes=set();sources=[];clipped=[]
def add(image,objects,subset,origin):
    try:
        with Image.open(image) as im:im.load();w,h=im.size
        ident=len(images)+1
        images.append(dict(id=ident,file_name=str(image.resolve()),width=w,height=h,subset=subset))
        sources.append(dict(image_id=ident,annotation=str(origin.relative_to(R)),sha256=hashlib.sha256(origin.read_bytes()).hexdigest()))
        for name,xywh,ignored in objects:
            name=aliases.get(name.lower(),name.lower());assert name in ids,f'Unknown category {name}'
            x,y,bw,bh=xywh
            assert bw>0 and bh>0,f'Nonpositive box {xywh}'
            # Standard visible-image intersection; never rescale stale annotations.
            x2=min(w,x+bw);y2=min(h,y+bh);nx=max(0,x);ny=max(0,y)
            assert x2>nx and y2>ny,f'Box entirely outside image {xywh} in {w}x{h}'
            bounded=[nx,ny,x2-nx,y2-ny]
            if any(abs(u-v)>1e-6 for u,v in zip(xywh,bounded)):
                clipped.append(dict(image_id=ident,original_bbox=xywh,visible_bbox=bounded))
            xywh=bounded;bw,bh=xywh[2:]
            classes.add(ids[name]);boxes.append(dict(id=len(boxes)+1,image_id=ident,category_id=ids[name],bbox=xywh,area=bw*bh,iscrowd=int(ignored),original_difficult=int(ignored)))
    except Exception as e:issues.append(dict(image=str(image),annotation=str(origin),reason=repr(e)))
def xml_objects(xml):
    tree=ET.parse(xml).getroot();objects=[]
    for obj in tree.findall('object'):
        b=obj.find('bndbox');x1,y1,x2,y2=[float(b.find(k).text) for k in ['xmin','ymin','xmax','ymax']]
        # VOC inclusive coordinates converted to zero-based xywh; originals retained.
        objects.append((obj.find('name').text,[x1-1,y1-1,x2-x1+1,y2-y1+1],int(obj.findtext('difficult','0'))))
    return tree,objects
if a.dataset=='dawn':
    for weather in ['Fog','Rain','Sand','Snow']:
        base=R/'data/dawn/raw'/weather
        for xml in sorted(base.rglob('*.xml')):
            tree,objects=xml_objects(xml);name=Path(tree.findtext('filename')).name
            candidates=[f for f in base.rglob(name if Path(name).suffix else name+'.*') if '__MACOSX' not in f.parts and f.suffix.lower() in ['.jpg','.png','.jpeg']]
            assert len(candidates)==1,(xml,candidates)
            add(candidates[0],objects,weather.lower(),xml)
elif a.dataset=='exdark':
    base=R/'data/exdark/raw/ExDark_images';ann=R/'data/exdark/raw/ExDark_boxes/ExDark_Annno'
    mapping={f.name:f for f in base.rglob('*') if f.is_file() and '__MACOSX' not in f.parts and not f.name.startswith('._')}
    for line in (R/'reports/new_dataset_sources/exdark_splits.txt').read_text().splitlines()[1:]:
        name,cls,light,inside,split=line.split()
        if split!='3':continue
        found=list(ann.glob('*/'+name+'.txt'));assert len(found)==1
        objects=[]
        for row in found[0].read_text().splitlines()[1:]:
            vals=row.split()
            if not vals:continue
            xywh=[float(v) for v in vals[1:5]];xywh[0]-=1;xywh[1]-=1
            objects.append((vals[0],xywh,0))
        add(mapping[name],objects,'light_'+light,found[0])
payload=dict(images=images,annotations=boxes,categories=cats)
excluded=[]
if a.exclude_invalid_images and issues:
    excluded=issues.copy();bad={x['image'] for x in issues};badids={x['id'] for x in images if x['file_name'] in bad}
    payload['images']=[x for x in images if x['id'] not in badids];payload['annotations']=[x for x in boxes if x['image_id'] not in badids]
    images=payload['images'];boxes=payload['annotations'];issues=[]
(out/'instances_test.json').write_text(json.dumps(payload))
report=dict(status='succeeded' if not issues else 'failed',dataset=a.dataset,images=len(images),boxes=len(boxes),evaluation_category_ids=sorted(classes),
    issues=issues,excluded_invalid_images=excluded,full_official_split_valid=not bool(excluded),annotation_sources=sources,clipped_visible_boxes=clipped,coordinate_rule='VOC/PMT one-based inclusive to zero-based COCO xywh; YOLO normalized continuous xywh; visible image intersection recorded; entirely outside boxes fail; original files retained',
    partial_labels_policy='Only explicitly annotated dataset categories scored. Other model classes excluded offline; no head or adaptation modification. Within-category annotation completeness is not independently established.',
    difficult_policy='Original difficult retained and treated as COCO crowd-style ignored regions in harmonized metric; not identical to VOC07 ignore matching. Crowd provenance is explicit.',
    source_head='Official COCO80 intact, both native implementations, own weights',updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
(out/'AUDIT.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='annotation_sources'},indent=2))
if not issues:(out/'SUCCESS.json').write_text(json.dumps(dict(status='succeeded',images=len(images),evaluation_category_ids=sorted(classes))))
raise SystemExit(bool(issues))
