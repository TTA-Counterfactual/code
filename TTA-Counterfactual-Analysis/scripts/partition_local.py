"""Recreate real-domain duplicate-cluster-safe partitions from authorised local data.

Exact decoded-image hash and ranking rule from the executed preparation scripts.
Only local output is written;original images/annotations are never modified.
"""
import argparse,collections,hashlib,json
from pathlib import Path
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['dawn','exdark'],required=True);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists(),'Use a new output path'
    ann=json.loads(a.prepared.read_text());lookup={}
    for im in ann['images']:
        with Image.open(im['file_name']) as source:
            rgb=source.convert('RGB');w,h=rgb.size;lookup[im['id']]=hashlib.sha256(f'{w}x{h}:'.encode()+rgb.tobytes()).hexdigest()
    images=ann['images'];selection={}
    if a.dataset=='dawn':
        groups={}
        for im in images:groups.setdefault(im['subset'],[]).append(im)
        eligible=[]
        for weather,items in groups.items():
            ids={x['id'] for x in items};counts=collections.Counter(x['category_id'] for x in ann['annotations'] if x['image_id'] in ids and not x.get('iscrowd',0));unique=len({lookup[x['id']] for x in items})
            selection[weather]=dict(images=len(items),unique_pixels=unique,categories_with_at_least20_nonignored_boxes=sum(n>=20 for n in counts.values()))
            if unique>=200 and sum(n>=20 for n in counts.values())>=3:eligible.append(weather)
        chosen=sorted(eligible,key=lambda w:(-selection[w]['unique_pixels'],-selection[w]['categories_with_at_least20_nonignored_boxes'],w))[0];images=groups[chosen]
    else:chosen='all_official_test_low_light'
    clusters={}
    for im in images:clusters.setdefault(lookup[im['id']],[]).append(im['id'])
    ranked=sorted(clusters,key=lambda h:hashlib.sha256(('formal50:fixed-probe:'+a.dataset+':'+h).encode()).hexdigest());probe=[]
    target=max(50,int(.2*len(images)))
    for h in ranked:
        if len(probe)>=target:break
        probe.extend(clusters[h])
    ids=set(probe);stream=[x['id'] for x in images if x['id'] not in ids];assert not ids&set(stream)
    targets=[(k+.5)/50 for k in range(50)]
    result=dict(dataset=a.dataset,environment=chosen,probe_image_ids=probe,stream_image_ids=stream,probe_images=len(probe),stream_images=len(stream),
        ordered_probe_ids_sha256=hashlib.sha256(json.dumps(probe).encode()).hexdigest(),ordered_adaptation_ids_sha256=hashlib.sha256(json.dumps(stream).encode()).hexdigest(),
        progress_targets=targets,amrod_one_based_candidate_indices=[max(1,int(x*len(stream))) for x in targets],stfar_one_based_batch2_packet_indices=[max(1,int(x*len(stream)/2)) for x in targets],weather_candidates=selection)
    assert len(set(result['amrod_one_based_candidate_indices']))==len(set(result['stfar_one_based_batch2_packet_indices']))==50
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if 'image_ids' not in k and 'indices' not in k and k!='progress_targets'},indent=2))
if __name__=='__main__':main()
