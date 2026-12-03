"""Bounded, resumable segmentation experiments. Never activates model weights."""
import argparse,gc,hashlib,importlib.metadata,json,shutil,sys,time,zipfile
from pathlib import Path
from urllib.request import urlopen,Request
from .dataset_prep import materialize_yolo,canonical_hash

FIGSHARE_URL='https://ndownloader.figshare.com/files/65518038'

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,sort_keys=True),encoding='utf-8');temp.replace(path)

def atomic_copy(source,destination):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_suffix(destination.suffix+'.tmp');shutil.copy2(source,temp);temp.replace(destination)

def safe_extract(archive,destination):
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target=(destination/info.filename).resolve()
            if not target.is_relative_to(destination) or (info.external_attr>>16)&0o170000==0o120000:raise ValueError('Unsafe archive member')
        z.extractall(destination)

def download_source(workdir,manifest):
    root=Path(workdir)/'source';matches=sorted(root.rglob('dataset.csv')) if root.exists() else []
    if not matches:
        archive=Path(workdir)/'FracAtlas.zip';temp=archive.with_suffix('.partial')
        if not archive.exists():
            with urlopen(Request(FIGSHARE_URL,headers={'User-Agent':'BoneScan research'}),timeout=120) as source,temp.open('wb') as out:
                shutil.copyfileobj(source,out,1024*1024)
            temp.replace(archive)
        safe_extract(archive,root);matches=sorted(root.rglob('dataset.csv'))
    if len(matches)!=1:raise ValueError('Expected one FracAtlas source root')
    source_root=matches[0].parent;annotations=next(source_root.rglob('COCO_fracture_masks.json'))
    if hashlib.sha256(matches[0].read_bytes()).hexdigest()!=manifest['source_metadata_sha256'] or hashlib.sha256(annotations.read_bytes()).hexdigest()!=manifest['source_annotations_sha256']:
        raise ValueError('Downloaded dataset version differs from the frozen manifest')
    return source_root

def environment():
    import torch
    packages={}
    for p in ['torch','torchvision','ultralytics','numpy','pillow','scikit-learn','transformers','onnxruntime-gpu']:
        try:packages[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:pass
    return {'python':sys.version,'packages':packages,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'cuda':torch.version.cuda}

def train_experiment(manifest_path,source_root,workdir,artifacts,run_id,smoke=False,resume=False,stop_after_epoch=None):
    import torch
    from ultralytics import YOLO
    if not run_id.replace('_','').replace('-','').isalnum():raise ValueError('Use letters, numbers, underscores or hyphens for run ID')
    if not torch.cuda.is_available():raise RuntimeError('A GPU runtime is required. Select the Colab GPU kernel first.')
    workdir=Path(workdir).resolve();workdir.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    check=dict(manifest);expected=check.pop('manifest_sha256')
    if canonical_hash(check)!=expected:raise ValueError('Manifest fingerprint mismatch')
    source_root=Path(source_root).resolve() if source_root else download_source(workdir,manifest)
    job=Path(artifacts).resolve()/run_id/('smoke' if smoke else 'full');job.mkdir(parents=True,exist_ok=True)
    initial_path=workdir/'pretrained'/'yolov8s-seg.pt';initial_path.parent.mkdir(exist_ok=True)
    initial=YOLO(str(initial_path))
    if initial.task!='segment' or len(initial.names)!=80:
        raise ValueError('Initial weights must be the generic COCO pretrained segmenter, not project fracture weights')
    initial_sha256=hashlib.sha256(Path(initial.ckpt_path).read_bytes()).hexdigest()
    del initial;gc.collect();torch.cuda.empty_cache()
    config={'manifest_sha256':expected,'seeds':[42] if smoke else [42,43],'epochs':2 if smoke else 30,'imgsz':640,'patience':8,'initial_weights':'yolov8s-seg.pt','initial_weights_sha256':initial_sha256,'hsv_h':0.,'hsv_s':0.}
    if (job/'config.json').exists() and json.loads((job/'config.json').read_text())!=config:raise ValueError('Run configuration differs. Use a new run ID.')
    write_json(job/'config.json',config);write_json(job/'environment.json',environment())
    if smoke:
        subset=[]
        for partition,pos_count,neg_count in [('train',16,16),('model_val',8,8)]:
            for label,count in [(True,pos_count),(False,neg_count)]:
                subset.extend([r for r in manifest['records'] if r['partition']==partition and r['is_fractured']==label][:count])
        small={**manifest,'records':subset};small_path=workdir/'smoke_manifest.json';write_json(small_path,small);material_manifest=small_path
    else:material_manifest=Path(manifest_path)
    yaml,stats=materialize_yolo(source_root,material_manifest,workdir/('smoke_dataset' if smoke else 'dataset'))
    write_json(job/'materialization.json',stats)
    completed=[]
    for seed in config['seeds']:
        seed_dir=job/f'seed_{seed}';seed_dir.mkdir(parents=True,exist_ok=True);state_path=seed_dir/'state.json'
        prior=json.loads(state_path.read_text()) if state_path.exists() else {}
        if prior.get('complete'):
            completed.append(prior);continue
        if prior and not resume:raise ValueError('An unfinished run exists. Use --resume or a new run ID.')
        initial_batch=int(prior.get('batch',16)) if resume and prior else 16
        batches=[16,8] if initial_batch==16 else [8]
        for batch in batches:
            seen=set();best_score=float(prior.get('best_mask_map50_95',-1))
            last=seed_dir/'last.pt';mask_best=seed_dir/'mask_best.pt';partial=False
            def persist(trainer):
                nonlocal best_score,partial
                epoch=int(trainer.epoch)+1
                if epoch in seen:return
                seen.add(epoch)
                score=trainer.metrics.get('metrics/mAP50-95(M)')
                if score is None:raise RuntimeError('Mask mAP50-95 missing from validation metrics')
                if Path(trainer.last).exists():atomic_copy(trainer.last,last)
                if float(score)>best_score:
                    best_score=float(score);atomic_copy(trainer.last,mask_best)
                write_json(state_path,{'seed':seed,'batch':batch,'epoch':epoch,'best_mask_map50_95':best_score,'manifest_sha256':expected,'complete':False})
                if Path(trainer.csv).exists():atomic_copy(trainer.csv,seed_dir/'results.csv')
                if stop_after_epoch and epoch>=stop_after_epoch:
                    partial=True;trainer.stop=True
            checkpoint=str(last) if resume and last.exists() else str(initial_path)
            # final_eval also fires on_fit_epoch_end after stripping optimizer state
            # and increments trainer.epoch. Persist only immediately after a real save.
            model=YOLO(checkpoint);model.add_callback('on_model_save',persist)
            kwargs=dict(data=str(yaml),epochs=config['epochs'],imgsz=640,batch=batch,seed=seed,device=0,amp=True,
                patience=8,hsv_h=0.,hsv_s=0.,workers=2,save=True,save_period=1,
                project=str(workdir/'runs'),name=f'{run_id}_{"smoke" if smoke else "full"}_{seed}_batch{batch}',exist_ok=True,verbose=True)
            try:
                if resume and last.exists():kwargs['resume']=str(last)
                model.train(**kwargs)
                if partial:return {'status':'checkpoint_saved','job':str(job),'resume_required':True}
                if not mask_best.exists():raise RuntimeError('No selected mask checkpoint was persisted')
                info=json.loads(state_path.read_text());info.update({'complete':True,'checkpoint':'mask_best.pt','checkpoint_sha256':hashlib.sha256(mask_best.read_bytes()).hexdigest()})
                write_json(state_path,info);completed.append(info);break
            except (torch.cuda.OutOfMemoryError,RuntimeError) as e:
                if 'out of memory' not in str(e).lower() or batch==8:raise
                write_json(seed_dir/'oom_retry.json',{'failed_batch':batch,'retry_batch':8,'message':str(e)})
                resume=False;prior={}
            finally:
                del model;gc.collect();torch.cuda.empty_cache()
    selected=max(completed,key=lambda r:r['best_mask_map50_95'])
    export=job/'export';export.mkdir(exist_ok=True)
    atomic_copy(job/f"seed_{selected['seed']}"/'mask_best.pt',export/'fracatlas_yolov8s_seg.pt')
    payload={'schema_version':'bonescan.training.v2','manifest_sha256':expected,'run_id':run_id,'smoke':smoke,'selected_seed':selected['seed'],
             'validation_mask_map50_95':selected['best_mask_map50_95'],'checkpoint_sha256':selected['checkpoint_sha256'],'config':config,'environment':environment(),
             'upstream_training_overlap':'unverified','patient_level_independence':'unverified','eligible_for_activation':False}
    write_json(export/'training_manifest.json',payload)
    archive=job/'training_result.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(export.iterdir()):z.write(file,file.name)
        z.write(job/'config.json','config.json');z.write(job/'environment.json','environment.json')
        for file in sorted(job.glob('seed_*/*.csv')):z.write(file,file.relative_to(job).as_posix())
    return {'status':'complete','job':str(job),'export':str(archive),'selected_seed':selected['seed']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='datasets/fracatlas_v2/manifest.json');p.add_argument('--source');p.add_argument('--workdir',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--run-id',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--stop-after-epoch',type=int);a=p.parse_args()
    if not a.run_id.replace('_','').replace('-','').isalnum():raise ValueError('Use letters, numbers, underscores or hyphens for run ID')
    print(json.dumps(train_experiment(a.manifest,a.source,a.workdir,a.artifacts,a.run_id,a.smoke,a.resume,a.stop_after_epoch),indent=2))
if __name__=='__main__':main()
