"""Build controlled adapters from verified state harnesses; never execute GPU jobs."""
import argparse,ast,datetime,hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--partitions-only',action='store_true',help='Keep the staged native runners; write only locally derived inputs')
args=parser.parse_args()
VOC=['aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow','diningtable','dog','horse','motorbike','person','pottedplant','sheep','sofa','train','tvmonitor']
domains=[]
for dataset,condition in [('pascal_c','gaussian_noise'),('pascal_c','fog'),('clipart','original')]:
    name=dataset+'_'+condition;dest=R/'data/formal50_adapters'/name;dest.mkdir(parents=True,exist_ok=True)
    base=R/'data/clipart' if dataset=='clipart' else R/'data/pascal/VOCdevkit/VOC2007';identifiers=(base/'ImageSets/Main/test.txt').read_text().split();images=[];boxes=[]
    for index,ident in enumerate(identifiers,1):
        tree=ET.parse(base/'Annotations'/(ident+'.xml')).getroot();image=base/'JPEGImages'/(ident+'.jpg') if dataset=='clipart' else R/'data/pascal_c/severity_5'/condition/(ident+'.png')
        with Image.open(image) as im:w,h=im.size
        assert (w,h)==(int(tree.findtext('size/width')),int(tree.findtext('size/height')))
        images.append(dict(id=index,file_name=str(image.resolve()),width=w,height=h,original_image_id=ident))
        for obj in tree.findall('object'):
            label=obj.findtext('name');assert label in VOC
            b=obj.find('bndbox');x1,y1,x2,y2=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']];assert x2>=x1 and y2>=y1
            box=[x1-1,y1-1,x2-x1+1,y2-y1+1];boxes.append(dict(id=len(boxes)+1,image_id=index,category_id=VOC.index(label)+1,bbox=box,area=box[2]*box[3],iscrowd=int(obj.findtext('difficult','0')),original_difficult=int(obj.findtext('difficult','0'))))
    ann=dict(images=images,annotations=boxes,categories=[dict(id=i+1,name=n) for i,n in enumerate(VOC)])
    (dest/'instances.json').write_text(json.dumps(ann));probe_n=100 if dataset=='clipart' else 500
    ranked=sorted(images,key=lambda x:hashlib.sha256(('formal50:'+name+':probe:'+str(x['original_image_id'])).encode()).hexdigest());probes=[x['id'] for x in ranked[:probe_n]];stream=[x['id'] for x in images if x['id'] not in set(probes)]
    epochs=10 if dataset=='clipart' else 1;packets=(len(stream)+1)//2*epochs;points=[max(1,int((k+.5)/50*packets)) for k in range(50)];assert len(set(points))==50
    cfg='configs/stfar_clipart_windows.py' if dataset=='clipart' else f'configs/stfar_pascal_c_{condition}.py'
    domains.append(dict(name=name,ann=(dest/'instances.json').relative_to(R).as_posix(),probe_image_ids=probes,stream_image_ids=stream,stfar_config=cfg,head_classes=20,stfar_epochs=epochs,stfar_points=points,amrod_points=[max(1,int((k+.5)/50*len(stream))) for k in range(50)]))
for dataset in ['exdark','dawn']:
    protocol=json.loads((R/'configs'/f'formal50_{dataset}_partition.json').read_text());name=dataset+'_'+('sand' if dataset=='dawn' else 'low_light')
    domains.append(dict(name=name,ann=f'data/{dataset}/prepared/instances_test.json',probe_image_ids=protocol['probe_image_ids'],stream_image_ids=protocol['stream_image_ids'],stfar_config=f'configs/stfar_{dataset}_native.py',head_classes=80,stfar_epochs=1,stfar_points=protocol['stfar_one_based_batch2_packet_indices'],amrod_points=protocol['amrod_one_based_candidate_indices']))
source_s=(R/'scripts/formal50_stfar_coco_gaussian_noise.py').read_text();source_a=(R/'scripts/formal50_amrod_coco.py').read_text();records=[]
for d in domains:
    name=d['name'];ann=json.loads((R/d['ann']).read_text());stream_n=len(d['stream_image_ids']);probe_n=len(d['probe_image_ids']);packets=(stream_n+1)//2
    manifest=dict(seed=20261009,prespecified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**d,sample_update_indices_one_based=d['stfar_points'],image_progress_targets=[(k+.5)/50 for k in range(50)],
        source_head_policy='Intact official source head, ordered native20 VOC labels or80 COCO labels; no reinitialization',
        selection='Fixed ID-only SHA256 Probe split for original VOC targets; real-domain cluster-aware split from sealed manifests.50 progress midpoints; native repeated Clipart10 epochs retained versus AMROD1 pass.',
        evaluation='Harmonized COCO AP50:95 on corresponding native category IDs; original difficult retained as ignored regions, not claimed identical to VOC07. Labels offline only.',
        validation_status='adapter generated and metadata inspected; native GPU complete-state replay must still pass before any formal completion claim')
    path=R/'configs'/f'formal50_{name}_adapter.json';path.write_text(json.dumps(manifest,indent=2))
    if args.partitions_only:continue
    s=source_s.replace('stfar_coco_gaussian_noise_s5',f'stfar_{name}').replace('configs/formal50_stfar_coco_gaussian_noise.json',f'configs/formal50_{name}_adapter.json')
    s=s.replace("str(R/'data/coco_c/severity_5/gaussian_noise'/image['file_name'])","image['file_name']")
    s=s.replace("R/'data/coco_c/severity_5/instances_val2017.json'",f"R/'{d['ann']}'")
    s=s.replace('len(probes)==500 and len(stream)==4500',f'len(probes)=={probe_n} and len(stream)=={stream_n}')
    old="cfg=Config.fromfile(str(R/'configs/stfar_coco_c_gaussian_noise.py'));cfg.seed=seed;cfg.work_dir=OUT.as_posix();cfg.data.train.ann_file=loader_ann.as_posix();cfg=v.patch_config(cfg);assert 'LoadAnnotations' not in repr(cfg.data.train.pipeline)"
    new=f"""cfg=Config.fromfile(str(R/'{d['stfar_config']}'));cfg.seed=seed;cfg.work_dir=OUT.as_posix()
    original_pipeline=cfg.data.train.pipeline
    def strip_labels(node):
        if isinstance(node,dict):
            if node.get('type')=='LoadAnnotations':node.clear();node.update(type='PseudoSamples',with_bbox=True)
            for value in node.values():strip_labels(value)
        elif isinstance(node,list):
            for value in node:strip_labels(value)
    strip_labels(original_pipeline)
    cfg.data.train=dict(type='CocoDataset',ann_file=loader_ann.as_posix(),img_prefix='',pipeline=original_pipeline,classes=tuple(c['name'] for c in ann['categories']),filter_empty_gt=False)
    cfg=v.patch_config(cfg);assert 'LoadAnnotations' not in repr(cfg.data.train.pipeline)"""
    assert old in s;s=s.replace(old,new).replace('assert len(loader)==2250',f'assert len(loader)=={packets}')
    if d['stfar_epochs']>1:
        s=s.replace("runner.call_hook('before_run');runner.call_hook('before_train_epoch')","runner.call_hook('before_run')")
        s=s.replace('for index,batch in enumerate(loader,1):',"""def exposure_batches():
        for epoch in range(runner.max_epochs):
            runner._epoch=epoch;runner.call_hook('before_train_epoch')
            for batch in loader:yield batch
            runner.call_hook('after_train_epoch')
    for index,batch in enumerate(exposure_batches(),1):""")
        s=s.replace('v.step(runner,batch,index-1)','v.step(runner,batch,(index-1)%len(loader))').replace("v.step(branch,saved['cached_batch'],index-1)","v.step(branch,saved['cached_batch'],(index-1)%len(loader))").replace('branch._inner_iter=index-1','branch._inner_iter=(index-1)%len(loader)')
        s=s.replace("protocol['stream_image_ids'][2*(index-1):2*index]","protocol['stream_image_ids'][2*((index-1)%len(loader)):2*((index-1)%len(loader))+2]")
    s=s.replace('total=2250',f'total={packets*d["stfar_epochs"]}').replace('updates=2250,images=4500,probe_images=500',f'updates={packets*d["stfar_epochs"]},images={stream_n*d["stfar_epochs"]},probe_images={probe_n}')
    s=s.replace('/2250',f'/{packets*d["stfar_epochs"]}')
    start=s.index('    if seed!=20261009:');end=s.index("    protocol['seed']=seed",start)
    s=s[:start]+"    assert seed in [20261009,20261010,20261011]\n"+s[end:]
    ast.parse(s);starget=R/'scripts'/f'formal50_stfar_{name}.py';starget.write_text(s)
    a=source_a.replace('amrod_coco_{args.corruption}_s5',f'amrod_{name}').replace("R/'data/coco_c/severity_5/instances_val2017.json'",f"R/'{d['ann']}'")
    a=a.replace('One independent4500-image stream, ten prespecified paired500-image probes.',f'Independent native stream for {name},50 prespecified candidates and{probe_n} disjoint Probe images.')
    a=a.replace("scripts_sha256={name:","python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,executing_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scripts_sha256={name:")
    start=a.index("    ranked=sorted(all_images,");end=a.index('    manifest=dict(',start)
    a=a[:start]+f"    sealed=json.loads((R/'configs/formal50_{name}_adapter.json').read_text());lookup={{x['id']:x for x in all_images}}\n    probes=[lookup[x] for x in sealed['probe_image_ids']];probe_ids={{x['id'] for x in probes}};stream=[lookup[x] for x in sealed['stream_image_ids']];points=sealed['amrod_points']\n    assert not ({{x['id'] for x in stream}}&probe_ids) and len(set(points))==50\n"+a[end:]
    a=a.replace("root=R/'data/coco_c/severity_5'/args.corruption","root=R")
    a=a.replace('probe_images=500',f'probe_images={probe_n}').replace('stream_images=4500',f'stream_images={stream_n}').replace('total=4500',f'total={stream_n}')
    a=a.replace('corruption=args.corruption,severity=5',f"dataset='{name}',environment='{name}'").replace('SHA256 ID-only500-image independent probes','sealed domain-specific disjoint Probe/stream').replace('/4500',f'/{stream_n}')
    if d['head_classes']==20:
        a=a.replace("R/'AMROD/detectron2/tools/cfg_cityscapes_c_long.yaml'","R/'configs/amrod_voc_converted_source.yaml'").replace('cfg.MODEL.ROI_HEADS.NUM_CLASSES=80','cfg.MODEL.ROI_HEADS.NUM_CLASSES=20')
        a=a.replace("cfg.MODEL.WEIGHTS=str(R/'checkpoints/amrod_coco_r50_fpn_1x.pkl');",'').replace('cfg.INPUT.MIN_SIZE_TEST=800','cfg.INPUT.MIN_SIZE_TEST=600').replace('cfg.INPUT.MAX_SIZE_TEST=1333','cfg.INPUT.MAX_SIZE_TEST=1000')
        a=a.replace("cfg.DATASETS.TEST=('fog',);","cfg.DATASETS.TEST=('fog',);cfg.MODEL.META_ARCHITECTURE='AMROD';")
        a=a.replace('model=build_model(cfg);mapper=DatasetMapper(cfg,is_train=False);',"model=build_model(cfg);mapper=DatasetMapper(cfg,is_train=False);from run_amrod_voc_dataset import Cv2ShortestEdge;from detectron2.data import transforms as T;mapper.augmentations=T.AugmentationList([Cv2ShortestEdge(cfg.INPUT.MIN_SIZE_TEST,cfg.INPUT.MAX_SIZE_TEST)]);")
    ast.parse(a);atarget=R/'scripts'/f'formal50_amrod_{name}.py';atarget.write_text(a)
    records.append(dict(name=name,manifest=str(path.relative_to(R)),head_classes=d['head_classes'],probe_images=probe_n,stream_unique_images=stream_n,stfar_epochs=d['stfar_epochs'],stfar_candidates=50,amrod_candidates=50,stfar_script_hash=hashlib.sha256(starget.read_bytes()).hexdigest(),amrod_script_hash=hashlib.sha256(atarget.read_bytes()).hexdigest(),status='prepared_not_executed'))
if args.partitions_only:
    print('Locally derived adapter annotations and partitions written.')
    raise SystemExit(0)
(R/'reports/REMAINING_FORMAL50_ADAPTER_PREPARATION.json').write_text(json.dumps(records,indent=2));print(json.dumps(records,indent=2))
