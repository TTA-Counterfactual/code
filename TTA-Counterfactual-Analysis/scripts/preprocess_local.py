"""Regenerate ExDark/DAWN COCO-format annotations from locally acquired data.

Research-specific port of prepare_new_detection_data.py. No download, detector,
model-head modification, or test-label adaptation. Output must be outside input
project layout. Dataset rights continue to apply to these generated annotations.
"""
import argparse,collections,hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['dawn','exdark'],required=True)
    p.add_argument('--project-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--coco-annotations',type=Path);p.add_argument('--exdark-split-file',type=Path);a=p.parse_args()
    root=a.project_root.resolve();out=a.output.resolve()
    assert not out.is_relative_to(root),'Output must not modify the input project/data layout'
    assert not out.exists() or not any(out.iterdir()),'Choose an empty,new output folder'
    categories=json.loads((a.coco_annotations or root/'data/coco/annotations/instances_val2017.json').read_text())['categories']
    ids={c['name']:c['id'] for c in categories};aliases={'motorbike':'motorcycle','bike':'bicycle','people':'person','table':'dining table'}
    images=[];boxes=[];clipped=[]
    def add(image,objects,subset):
        with Image.open(image) as im:im.load();w,h=im.size
        ident=len(images)+1;images.append(dict(id=ident,file_name=str(image.resolve()),width=w,height=h,subset=subset))
        for label,xywh,difficult in objects:
            label=aliases.get(label.lower(),label.lower());assert label in ids,label
            x,y,bw,bh=xywh;assert bw>0 and bh>0
            x2=min(w,x+bw);y2=min(h,y+bh);nx=max(0,x);ny=max(0,y);assert x2>nx and y2>ny,'Entirely outside box'
            visible=[nx,ny,x2-nx,y2-ny]
            if any(abs(u-v)>1e-6 for u,v in zip(xywh,visible)):clipped.append(dict(image_id=ident,original_bbox=xywh,visible_bbox=visible))
            boxes.append(dict(id=len(boxes)+1,image_id=ident,category_id=ids[label],bbox=visible,area=visible[2]*visible[3],iscrowd=int(difficult),original_difficult=int(difficult)))
    if a.dataset=='dawn':
        for weather in ['Fog','Rain','Sand','Snow']:
            base=root/'data/dawn/raw'/weather
            for xml in sorted(base.rglob('*.xml')):
                tree=ET.parse(xml).getroot();objects=[]
                for obj in tree.findall('object'):
                    b=obj.find('bndbox');x1,y1,x2,y2=[float(b.find(k).text) for k in ['xmin','ymin','xmax','ymax']]
                    objects.append((obj.find('name').text,[x1-1,y1-1,x2-x1+1,y2-y1+1],int(obj.findtext('difficult','0'))))
                name=Path(tree.findtext('filename')).name
                candidates=[f for f in base.rglob(name if Path(name).suffix else name+'.*') if '__MACOSX' not in f.parts and f.suffix.lower() in ['.jpg','.png','.jpeg']]
                assert len(candidates)==1,(xml,len(candidates));add(candidates[0],objects,weather.lower())
    else:
        base=root/'data/exdark/raw/ExDark_images';ann=root/'data/exdark/raw/ExDark_boxes/ExDark_Annno'
        mapping={f.name:f for f in base.rglob('*') if f.is_file() and '__MACOSX' not in f.parts and not f.name.startswith('._')}
        split=a.exdark_split_file or root/'reports/new_dataset_sources/exdark_splits.txt'
        for line in split.read_text().splitlines()[1:]:
            name,cls,light,inside,subset=line.split()
            if subset!='3':continue
            found=list(ann.glob('*/'+name+'.txt'));assert len(found)==1;objects=[]
            for row in found[0].read_text().splitlines()[1:]:
                vals=row.split()
                if not vals:continue
                xywh=[float(v) for v in vals[1:5]];xywh[0]-=1;xywh[1]-=1;objects.append((vals[0],xywh,0))
            add(mapping[name],objects,'light_'+light)
    target=(1027,7846,99) if a.dataset=='dawn' else (2563,7117,5)
    assert (len(images),len(boxes),len(clipped))==target,'Input release/split differs from study;do not silently accept it'
    payload=dict(images=images,annotations=boxes,categories=categories);out.mkdir(parents=True,exist_ok=True)
    text=json.dumps(payload);(out/'instances_test.json').write_text(text)
    stable=dict(payload);stable['images']=[dict(x,file_name=Path(x['file_name']).name) for x in images]
    result=dict(dataset=a.dataset,images=len(images),boxes=len(boxes),visible_clipped_boxes=len(clipped),subsets=dict(collections.Counter(x['subset'] for x in images)),
        prepared_annotation_sha256=hashlib.sha256(text.encode()).hexdigest(),clipping_trace_sha256=hashlib.sha256(json.dumps(clipped,sort_keys=True).encode()).hexdigest(),
        semantic_annotation_sha256=hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest(),
        note='Generated annotations are local-use data,not included in the public supplement. Absolute image paths depend on local input location.')
    (out/'processing_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
