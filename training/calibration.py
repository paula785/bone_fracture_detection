"""Grouped calibration, threshold selection, and gated local bundle promotion."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .dataset_prep import canonical_hash
from .evaluation import classification_metrics
from .run_segmentation import write_json

FEATURE_MODELS={'siglip_probability':'siglip_classifier','yolo_max_confidence':'yolo11_detector','seg_max_confidence':'yolov8s_seg_fracatlas'}
CANDIDATES={'siglip':['siglip_probability'],'detector':['yolo_max_confidence'],'segmenter':['seg_max_confidence'],
            'fusion':['siglip_probability','yolo_max_confidence','seg_max_confidence']}

def code_fingerprint():
    root=Path(__file__).resolve().parents[1]
    h=hashlib.sha256()
    for directory in ('backend','training'):
        for p in sorted((root/directory).rglob('*.py')):
            h.update(p.relative_to(root).as_posix().encode());h.update(p.read_bytes())
    return h.hexdigest()

def operating_threshold(y,p,target=.9):
    options=[]
    for t in np.unique(np.r_[0.,p,1.]):
        pred=p>=t;tp=np.sum((y==1)&pred);tn=np.sum((y==0)&~pred)
        sensitivity=tp/max(1,np.sum(y==1));specificity=tn/max(1,np.sum(y==0))
        if sensitivity>=target:options.append((float(specificity),float(sensitivity),float(t)))
    if not options:raise ValueError('No threshold meets the requested calibration sensitivity')
    return max(options)[2]

def fit_calibration(cache_path,output):
    cache=json.loads(Path(cache_path).read_text(encoding='utf-8'))
    if cache.get('partition')!='calibration':raise ValueError('Only the calibration partition may fit calibration')
    rows=cache['records']
    if any('error' in r for r in rows):raise ValueError('Calibration cache has failures. Resolve them rather than silently dropping cases.')
    y=np.array([r['is_fractured'] for r in rows],dtype=int);groups=np.array([r['group_id'] for r in rows])
    if len(set(y))!=2 or min(sum(y==c) for c in [0,1])<5 or len(set(groups))<5:raise ValueError('Grouped five-fold calibration needs enough cases from both classes')
    out=Path(output)
    if out.exists():raise ValueError('Calibration output is immutable. Use a new directory.')
    comparisons=[];models={};excluded=[]
    for name,features in CANDIDATES.items():
        if any(any(r['component_scores'].get(k) is None for k in features) for r in rows):
            excluded.append({'candidate':name,'reason':'missing_component_scores'});continue
        x=np.array([[r['component_scores'][k] for k in features] for r in rows],dtype=float)
        if not np.isfinite(x).all():raise ValueError('Nonfinite component scores')
        oof=np.empty(len(y));splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
        for train,val in splitter.split(x,y,groups):
            if len(set(y[train]))!=2:raise ValueError('A calibration fold lacks a class')
            assert not set(groups[train])&set(groups[val])
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=42))
            model.fit(x[train],y[train]);oof[val]=model.predict_proba(x[val])[:,1]
        threshold=operating_threshold(y,oof);m=classification_metrics(y,oof>=threshold,oof)
        latency=float(np.median([r.get('timing',{}).get('inference_time_ms',0.) for r in rows]))
        # Component count is the deterministic latency tie-break proxy when isolated timings are absent.
        comparisons.append({'name':name,'features':features,'threshold':threshold,'metrics':m,'component_count':len(features),'measured_pipeline_median_ms':latency})
        final=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=42));final.fit(x,y);models[name]=final
    if not comparisons:raise ValueError('No candidate has complete calibration inputs')
    winner=max(comparisons,key=lambda c:(c['metrics']['specificity'],-c['metrics']['brier_score'],-c['component_count'],c['name']))
    final=models[winner['name']];scaler=final.steps[0][1];lr=final.steps[1][1]
    calibration={'features':winner['features'],'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'coef':lr.coef_[0].tolist(),'intercept':float(lr.intercept_[0]),'threshold':winner['threshold']}
    bundle={'schema_version':'bonescan.bundle.v2','required_models':[FEATURE_MODELS[k] for k in winner['features']],
            'manifest_sha256':cache['manifest_sha256'],'weight_hashes':cache['weight_hashes'],'weights_directory':cache.get('weights_directory','weights'),
            'calibration':calibration,'candidate_name':winner['name'],'training_provenance':cache.get('training_provenance'),
            'status':'experimental_candidate','calibration_targets_met':winner['metrics']['specificity']>=.7,
            'preprocessing_id':'legacy-clahe-letterbox-v1','code_sha256':code_fingerprint(),
            'upstream_overlap':'unverified','patient_independence':'unverified'}
    bundle['bundle_id']='candidate-'+canonical_hash(bundle)[:20]
    out.mkdir(parents=True)
    write_json(out/'bundle.json',bundle);write_json(out/'comparison.json',{'candidates':comparisons,'excluded':excluded,'selected':winner['name'],'manifest_sha256':cache['manifest_sha256'],'method':'grouped 5-fold out-of-fold calibration; threshold chosen on calibration data only'})
    return bundle

def promotion_gate(bundle,report,models_root):
    reasons=[]
    if bundle.get('patient_independence')!='verified' or bundle.get('upstream_overlap')!='verified':
        reasons.append('Independent validation blocked: patient independence or upstream overlap is unverified')
    if report.get('partition')!='test' or not report.get('complete'):reasons.append('A complete locked-test evaluation is required')
    if report.get('manifest_sha256')!=bundle.get('manifest_sha256'):reasons.append('Manifest fingerprints differ')
    if report.get('model_bundle_id')!=bundle.get('bundle_id'):reasons.append('Evaluation did not use this frozen candidate')
    if report.get('weight_hashes')!=bundle.get('weight_hashes'):reasons.append('Evaluated weight fingerprints differ')
    metrics=report.get('classification',{})
    if (metrics.get('sensitivity') or 0)<.9:reasons.append('Test sensitivity is below 90%')
    if (metrics.get('specificity') or 0)<.7:reasons.append('Test specificity is below 70%')
    baseline=report.get('baseline_classification',{}).get('brier_score');score=metrics.get('brier_score')
    if baseline is None or score is None or score>=baseline:reasons.append('Calibration did not improve Brier score against the same-component legacy fusion')
    if 'yolov8s_seg_fracatlas' in bundle['required_models']:
        provenance=bundle.get('training_provenance') or {}
        if provenance.get('smoke') or provenance.get('manifest_sha256')!=bundle['manifest_sha256']:reasons.append('Segmentation needs a full retraining provenance bundle')
    root=Path(models_root).resolve();weights=(root/bundle.get('weights_directory','weights')).resolve()
    if not weights.is_relative_to(root):reasons.append('Weight directory is outside the model store')
    else:
        for rel,expected in bundle['weight_hashes'].items():
            f=(weights/rel).resolve()
            if not f.is_relative_to(weights) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
                reasons.append('Weight fingerprint mismatch: '+rel)
    return {'eligible':not reasons,'reasons':reasons}

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    fit=sub.add_parser('fit');fit.add_argument('--cache',required=True);fit.add_argument('--output',required=True)
    experimental=sub.add_parser('activate-experimental');experimental.add_argument('--bundle',required=True);experimental.add_argument('--models-root',default='backend/models')
    promote=sub.add_parser('promote');promote.add_argument('--bundle',required=True);promote.add_argument('--report',required=True);promote.add_argument('--models-root',default='backend/models')
    a=p.parse_args()
    if a.command=='fit':print(json.dumps(fit_calibration(a.cache,a.output),indent=2))
    elif a.command=='activate-experimental':
        from backend.schemas import ModelBundle
        bundle=ModelBundle.model_validate_json(Path(a.bundle).read_text()).model_dump()
        if bundle.get('code_sha256')!=code_fingerprint():raise SystemExit('Code changed since candidate freeze; regenerate the candidate')
        root=Path(a.models_root).resolve();weights=(root/bundle['weights_directory']).resolve()
        if not weights.is_relative_to(root):raise SystemExit('Weights outside model store')
        for rel,expected in bundle['weight_hashes'].items():
            f=(weights/rel).resolve()
            if not f.is_relative_to(weights) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=expected:raise SystemExit('Weight fingerprint mismatch')
        active=root/'active_bundle.json'
        if active.exists():write_json(root/'previous_active_bundle.json',json.loads(active.read_text()))
        bundle['status']='active_experimental';write_json(active,bundle)
        print('Experimental research candidate activated. Independent validation remains unverified.')
    else:
        bundle=json.loads(Path(a.bundle).read_text());report=json.loads(Path(a.report).read_text());gate=promotion_gate(bundle,report,a.models_root)
        write_json(Path(a.bundle).parent/'promotion_check.json',gate)
        if not gate['eligible']:raise SystemExit(json.dumps(gate,indent=2))
        active=Path(a.models_root)/'active_bundle.json'
        if active.exists():write_json(active.with_name('previous_active_bundle.json'),json.loads(active.read_text()))
        bundle['status']='active_research';write_json(active,bundle);print('Activated verified research bundle. Restart the local server.')
if __name__=='__main__':main()
