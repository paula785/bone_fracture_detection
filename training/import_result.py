"""Validate a returned training export in staging; never change active weights."""
import argparse,hashlib,json,shutil,tempfile,zipfile
from pathlib import Path
from .run_segmentation import safe_extract,write_json

def import_result(archive,manifest_path,models_root,validate_model=True):
    archive=Path(archive).resolve();manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if archive.stat().st_size>300*1024*1024:raise ValueError('Training export exceeds 300 MB')
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist())>100 or sum(f.file_size for f in z.infolist())>1024**3:raise ValueError('Training export is too large')
        allowed={'fracatlas_yolov8s_seg.pt','training_manifest.json','config.json','environment.json'}
        for member in z.infolist():
            if member.filename not in allowed and not (member.filename.startswith('seed_') and member.filename.endswith('/results.csv')):raise ValueError('Unexpected training export member')
    root=Path(models_root).resolve();stage_root=root/'staging';stage_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage_root) as temp:
        temp=Path(temp);safe_extract(archive,temp)
        metadata=json.loads((temp/'training_manifest.json').read_text(encoding='utf-8'))
        checkpoint=temp/'fracatlas_yolov8s_seg.pt';digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest!=metadata['checkpoint_sha256']:raise ValueError('Checkpoint fingerprint mismatch')
        if metadata['manifest_sha256']!=manifest['manifest_sha256']:raise ValueError('Training used a different dataset manifest')
        if metadata.get('schema_version')!='bonescan.training.v2':raise ValueError('Unsupported training export schema')
        if validate_model:
            from ultralytics import YOLO
            model=YOLO(str(checkpoint))
            if model.task!='segment' or list(model.names.values())!=['fracture']:raise ValueError('Expected a single-class fracture segmentation checkpoint')
            del model
        candidate=stage_root/('smoke-' if metadata.get('smoke') else 'candidate-')/digest[:16]
        if candidate.exists():raise ValueError('This checkpoint is already staged')
        weights=candidate/'weights';weights.mkdir(parents=True)
        base=root/'weights'
        for rel in ['yolo11_fracture.onnx','siglip_fracture']:
            source=base/rel;dest=weights/rel
            if source.is_dir():shutil.copytree(source,dest)
            elif source.is_file():shutil.copy2(source,dest)
            else:raise ValueError('Base classifier/detector assets are missing')
        shutil.copy2(checkpoint,weights/checkpoint.name)
        for source in temp.iterdir():
            if source.name!=checkpoint.name:
                if source.is_dir():shutil.copytree(source,candidate/source.name)
                else:shutil.copy2(source,candidate/source.name)
        hashes={p.relative_to(weights).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in weights.rglob('*') if p.is_file()}
        write_json(candidate/'staging_manifest.json',{'model_validation':'passed' if validate_model else 'not_run','weight_hashes':hashes,'activation':'not_requested','smoke':metadata.get('smoke',False)})
        return candidate

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--manifest',default='datasets/fracatlas_v2/manifest.json');p.add_argument('--models-root',default='backend/models');a=p.parse_args()
    print(import_result(a.archive,a.manifest,a.models_root))
if __name__=='__main__':main()
