"""Single local/Colab implementation of audited, duplicate-grouped FracAtlas manifests."""
import argparse,csv,hashlib,json,random,shutil
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageFile

PARTITIONS={'train':.60,'model_val':.10,'calibration':.15,'test':.15}
SCHEMA='bonescan.dataset.v2'
def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class Groups:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,x):
        while x!=self.parent[x]:self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def union(self,a,b):self.parent[self.find(b)]=self.find(a)

def split_records(records,seed=42):
    grouped=defaultdict(list)
    for r in records:grouped[r['group_id']].append(r)
    groups=list(grouped.values());random.Random(seed).shuffle(groups);groups.sort(key=len,reverse=True)
    totals=Counter(int(r['is_fractured']) for r in records)
    assigned={k:Counter() for k in PARTITIONS};splits={k:[] for k in PARTITIONS}
    for group in groups:
        counts=Counter(int(r['is_fractured']) for r in group)
        def cost(k):
            return sum(((assigned[k][c]+counts[c]-totals[c]*PARTITIONS[k])**2-(assigned[k][c]-totals[c]*PARTITIONS[k])**2)/(totals[c]*PARTITIONS[k]+1) for c in (0,1))
        chosen=min(PARTITIONS,key=cost)
        assigned[chosen].update(counts)
        for r in group:r['partition']=chosen;splits[chosen].append(r)
    return {k:sorted(v,key=lambda r:r['image_id']) for k,v in splits.items()}

def inspect_image(path):
    data=path.read_bytes()
    # verify() and load() together reject truncated files rather than silently repairing them.
    with Image.open(path) as im:im.verify()
    with Image.open(path) as im:
        im.load();rgb=im.convert('RGB');arr=np.asarray(rgb)
        small=np.asarray(rgb.convert('L').resize((9,8)))
        bits=(small[:,1:]>small[:,:-1]).flatten()
        dhash=sum(int(v)<<i for i,v in enumerate(bits))
        return {'sha256':hashlib.sha256(data).hexdigest(),'pixel_sha256':hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest(),
                'width':rgb.width,'height':rgb.height,'dhash':dhash}

def annotation_instances(annotations,width,height):
    instances=[];issues=[]
    for ann in annotations:
        if ann.get('iscrowd',0):issues.append('crowd_annotation_excluded');continue
        polygons=[]
        for poly in ann.get('segmentation',[]) if isinstance(ann.get('segmentation'),list) else []:
            if len(poly)<6 or len(poly)%2:issues.append('invalid_polygon');continue
            pts=np.asarray(poly,dtype=float).reshape(-1,2)
            if not np.isfinite(pts).all():issues.append('nonfinite_polygon');continue
            if np.any(pts[:,0]<0) or np.any(pts[:,0]>width) or np.any(pts[:,1]<0) or np.any(pts[:,1]>height):
                issues.append('polygon_out_of_bounds');continue
            area=abs(np.dot(pts[:,0],np.roll(pts[:,1],1))-np.dot(pts[:,1],np.roll(pts[:,0],1)))/2
            if area>0:polygons.append(pts.tolist())
        box=ann.get('bbox',[])
        if len(box)==4:
            x,y,w,h=map(float,box)
            if all(np.isfinite([x,y,w,h])) and w>0 and h>0 and x>=0 and y>=0 and x+w<=width+1 and y+h<=height+1:
                box=[x,y,min(width,x+w),min(height,y+h)]
            else:box=[];issues.append('invalid_box')
        if not box and polygons:
            p=np.concatenate(polygons);box=[float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())]
        if box or polygons:instances.append({'annotation_id':ann.get('id'),'box':box,'polygons':polygons,'annotation_type':'mask' if polygons else 'box'})
    return instances,issues

def prepare_dataset(source_root,output_dir,seed=42):
    source_root=Path(source_root).resolve();out=Path(output_dir)
    if not (source_root/'dataset.csv').exists():
        matches=sorted(source_root.rglob('dataset.csv'))
        if len(matches)!=1:raise ValueError('Select the FracAtlas root containing dataset.csv')
        source_root=matches[0].parent
    coco_files=sorted(source_root.rglob('COCO_fracture_masks.json'))
    if len(coco_files)!=1:raise ValueError('Expected exactly one COCO fracture annotation file')
    coco=json.loads(coco_files[0].read_text(encoding='utf-8'));by_id={x['id']:x['file_name'] for x in coco['images']};by_name=defaultdict(list)
    for ann in coco['annotations']:by_name[by_id[ann['image_id']]].append(ann)
    metadata=list(csv.DictReader((source_root/'dataset.csv').open(encoding='utf-8-sig',newline='')))
    records=[];quarantine=[];annotation_issues=[]
    for row in sorted(metadata,key=lambda r:r['image_id']):
        name=row['image_id'];fractured=row['fractured']=='1'
        image=source_root/'images'/('Fractured' if fractured else 'Non_fractured')/name
        try:
            info=inspect_image(image)
            instances,issues=annotation_instances(by_name[name],info['width'],info['height'])
            if not fractured and instances:raise ValueError('normal_label_conflicts_with_annotation')
            records.append({'image_id':name,'source_path':image.relative_to(source_root).as_posix(),'is_fractured':fractured,
                **info,'instances':instances,'annotation_type':'mask' if any(a['polygons'] for a in instances) else ('box' if instances else 'image'),
                'metadata':{k:v for k,v in row.items() if k!='image_id'},'patient_id':None})
            if issues:annotation_issues.append({'image_id':name,'issues':sorted(set(issues))})
        except Exception as e:quarantine.append({'image_id':name,'reason':str(e)})
    groups=Groups(len(records));exact_maps=[{},{}];exact_pairs=[]
    for i,r in enumerate(records):
        for table,key in zip(exact_maps,['sha256','pixel_sha256']):
            if r[key] in table:groups.union(i,table[r[key]]);exact_pairs.append([records[table[r[key]]]['image_id'],r['image_id']])
            else:table[r[key]]=i
    confirmed=defaultdict(list)
    for i in range(len(records)):confirmed[groups.find(i)].append(i)
    bad=set()
    for indices in confirmed.values():
        if len({records[i]['is_fractured'] for i in indices})>1:
            bad.update(indices)
            quarantine.extend({'image_id':records[i]['image_id'],'reason':'conflicting_labels_in_confirmed_duplicate_group'} for i in indices)
    records=[r for i,r in enumerate(records) if i not in bad]
    groups=Groups(len(records));exact_maps=[{},{}]
    for i,r in enumerate(records):
        for table,key in zip(exact_maps,['sha256','pixel_sha256']):
            if r[key] in table:groups.union(i,table[r[key]])
            else:table[r[key]]=i
    candidates=[]
    for i,r in enumerate(records):
        aspect=r['width']/r['height']
        for j in range(i):
            other=records[j]
            if abs(aspect/(other['width']/other['height'])-1)>.1:continue
            distance=(r['dhash']^other['dhash']).bit_count()
            if distance<=4 and r['pixel_sha256']!=other['pixel_sha256']:
                candidates.append({'a':other['image_id'],'b':r['image_id'],'dhash_distance':distance,'review_status':'unresolved_grouped_conservatively'})
                groups.union(i,j)
    members=defaultdict(list)
    for i,r in enumerate(records):members[groups.find(i)].append(r['image_id'])
    for i,r in enumerate(records):r['group_id']=canonical_hash(sorted(members[groups.find(i)]))[:20]
    partitions=split_records(records,seed)
    stable_records=[r for k in PARTITIONS for r in partitions[k]]
    payload={'schema_version':SCHEMA,'seed':seed,'proportions':PARTITIONS,'records':stable_records,
             'source_metadata_sha256':hashlib.sha256((source_root/'dataset.csv').read_bytes()).hexdigest(),
             'source_annotations_sha256':hashlib.sha256(coco_files[0].read_bytes()).hexdigest(),
             'limitations':['Patient identifiers unavailable; patient-level independence is unverified.','Overlap with upstream pretrained model training data is unverified.','Perceptual candidates are conservatively grouped, not confirmed identical.']}
    fingerprint=canonical_hash(payload);payload['manifest_sha256']=fingerprint
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists():
        prior=json.loads(manifest.read_text(encoding='utf-8'))
        if prior.get('manifest_sha256')!=fingerprint:raise ValueError('Frozen manifest differs. Use a new versioned output directory.')
    manifest.write_text(json.dumps(payload,indent=2,sort_keys=True),encoding='utf-8')
    for k,items in partitions.items():
        (out/f'{k}_manifest.json').write_text(json.dumps({'schema_version':SCHEMA,'manifest_sha256':fingerprint,'partition':k,'records':items},indent=2,sort_keys=True),encoding='utf-8')
    audit={'input_images':len(metadata),'included_images':len(records),'quarantined_images':len(quarantine),'quarantine':quarantine,
           'confirmed_duplicate_pairs':sorted(set(tuple(p) for p in exact_pairs)), 'perceptual_candidates':candidates,
           'annotation_issues':annotation_issues,'partitions':{k:{'images':len(v),'fractured':sum(r['is_fractured'] for r in v),'normal':sum(not r['is_fractured'] for r in v),'groups':len({r['group_id'] for r in v})} for k,v in partitions.items()},'manifest_sha256':fingerprint}
    (out/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k in ('input_images','included_images','quarantined_images','partitions','manifest_sha256')},indent=2))
    return payload

def materialize_yolo(source_root,manifest_path,output_dir):
    """Runtime-only absolute YAML paths; canonical manifests remain portable."""
    source_root=Path(source_root).resolve();out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    data=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    stats=Counter()
    for r in data['records']:
        if r['is_fractured'] and not any(i['polygons'] for i in r['instances']):stats['class_only_excluded_from_segmentation']+=1;continue
        partition=r['partition'];image_dir=out/'images'/partition;label_dir=out/'labels'/partition
        image_dir.mkdir(parents=True,exist_ok=True);label_dir.mkdir(parents=True,exist_ok=True)
        source=(source_root/r['source_path']).resolve()
        if not source.is_relative_to(source_root) or not source.is_file():raise ValueError('Manifest source is missing or outside dataset root')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Source image hash mismatch')
        dest=image_dir/r['image_id']
        if not dest.exists():shutil.copy2(source,dest)
        # Multipart polygons retain their component identity in manifests and evaluation.
        # YOLO labels require one contour per instance: use Ultralytics' documented merge utility.
        lines=[]
        for instance in r['instances']:
            polygons=instance['polygons']
            if not polygons:continue
            if len(polygons)>1:
                from ultralytics.data.converter import merge_multi_segment
                segments=merge_multi_segment([np.asarray(p).reshape(-1).tolist() for p in polygons])
                pts=np.concatenate(segments,axis=0)
            else:pts=np.asarray(polygons[0])
            normalized=pts/np.array([r['width'],r['height']])
            lines.append('0 '+' '.join(f'{v:.8f}' for v in normalized.flatten()))
        (label_dir/(Path(r['image_id']).stem+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
        stats[partition]+=1
    yaml=out/'dataset.yaml'
    yaml.write_text(f'path: {out.as_posix()}\ntrain: images/train\nval: images/model_val\ntest: images/test\nnames:\n  0: fracture\n',encoding='utf-8')
    return yaml,dict(stats)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--output',default='datasets/fracatlas_v2');args=parser.parse_args()
    prepare_dataset(args.source,args.output)
