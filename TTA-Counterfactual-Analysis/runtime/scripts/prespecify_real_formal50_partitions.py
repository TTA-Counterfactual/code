"""ID/hash-only cluster-safe Probe split and weather choice before utilities."""
import collections,datetime,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
inventory=json.loads((R/'results/data_audit/new_datasets/image_inventory.json').read_text());lookup={str((R/x['path']).resolve()).lower():x['decoded_sha256'] for x in inventory}
report={}
for ds in ['dawn','exdark']:
    ann=json.loads((R/'data'/ds/'prepared/instances_test.json').read_text());images=ann['images'];selection={}
    if ds=='dawn':
        groups={}
        for im in images:groups.setdefault(im['subset'],[]).append(im)
        eligible=[]
        for weather,items in groups.items():
            imageids={x['id'] for x in items};counts=collections.Counter(x['category_id'] for x in ann['annotations'] if x['image_id'] in imageids and not x.get('iscrowd',0));unique=len({lookup[str(Path(x['file_name']).resolve()).lower()] for x in items})
            selection[weather]=dict(images=len(items),unique_pixels=unique,categories_with_at_least20_nonignored_boxes=sum(n>=20 for n in counts.values()),GT_category_counts=dict(counts))
            if unique>=200 and sum(n>=20 for n in counts.values())>=3:eligible.append(weather)
        assert eligible,'No weather meets prespecified count/coverage rule'
        chosen=sorted(eligible,key=lambda w:(-selection[w]['unique_pixels'],-selection[w]['categories_with_at_least20_nonignored_boxes'],w))[0];images=groups[chosen]
    else:chosen='all_official_test_low_light'
    clusters={}
    for im in images:clusters.setdefault(lookup[str(Path(im['file_name']).resolve()).lower()],[]).append(im['id'])
    ranked=sorted(clusters,key=lambda h:hashlib.sha256(('formal50:fixed-probe:'+ds+':'+h).encode()).hexdigest());probe=[]
    target=max(50,int(.2*len(images)))
    for h in ranked:
        if len(probe)>=target:break
        probe.extend(clusters[h])
    probe_set=set(probe);stream=[x['id'] for x in images if x['id'] not in probe_set];assert len(stream)//2>=50
    targets=[(k+.5)/50 for k in range(50)];amrod=[max(1,int(x*len(stream))) for x in targets];stfar=[max(1,int(x*len(stream)/2)) for x in targets]
    assert len(set(amrod))==len(set(stfar))==50
    manifest=dict(status='prespecified_not_executed',dataset=ds,environment=chosen,prespecified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),weather_selection_rule='Largest unique image group with>=200 unique decoded images and>=3 categories with>=20 nonignored boxes; tie by category coverage then alphabetical; no AP/utility-based selection',weather_candidates=selection,
        probe_image_ids=probe,stream_image_ids=stream,probe_images=len(probe),stream_images=len(stream),progress_targets=targets,amrod_one_based_candidate_indices=amrod,stfar_one_based_batch2_packet_indices=stfar,
        partition_rule='20% fixed Probe by SHA256 duplicate clusters; IDs-only hash ordering within target condition; complete exact duplicate clusters kept in one partition; 50 unique packet candidates verified',
        evaluation='Same fixed Probe/target for both methods, intact COCO heads; GT offline only; official test target-domain counterfactual independent of full base flows')
    (R/'configs'/f'formal50_{ds}_partition.json').write_text(json.dumps(manifest,indent=2));report[ds]={k:manifest[k] for k in ['environment','probe_images','stream_images']}
print(json.dumps(report,indent=2))
