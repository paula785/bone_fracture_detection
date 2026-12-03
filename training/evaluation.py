"""Shared research metrics and auditable per-image evaluation. No silent skips."""
import argparse,json,math,time,hashlib
from pathlib import Path
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss

def wilson_interval(k,n,z=1.959963984540054):
    if n==0:return None
    p=k/n;denom=1+z*z/n;center=(p+z*z/(2*n))/denom
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [max(0,center-half),min(1,center+half)]

def compute_ece(y,probabilities,bins=10):
    y=np.asarray(y);p=np.asarray(probabilities)
    if not len(y):return None
    total=0.
    for i in range(bins):
        mask=(p>=i/bins)&((p<(i+1)/bins) if i<bins-1 else (p<=1))
        if mask.any():total+=mask.mean()*abs(y[mask].mean()-p[mask].mean())
    return float(total)

def classification_metrics(y,pred,p):
    y=np.asarray(y,dtype=int);pred=np.asarray(pred,dtype=int);p=np.asarray(p,dtype=float)
    if not len(y):return {'completed_cases':0}
    tp=int(np.sum((y==1)&(pred==1)));tn=int(np.sum((y==0)&(pred==0)))
    fp=int(np.sum((y==0)&(pred==1)));fn=int(np.sum((y==1)&(pred==0)))
    def rate(k,n):return k/n if n else None
    metrics={'completed_cases':len(y),'tp':tp,'tn':tn,'fp':fp,'fn':fn}
    for name,k,n in [('sensitivity',tp,tp+fn),('specificity',tn,tn+fp),('precision',tp,tp+fp),('npv',tn,tn+fn),('accuracy',tp+tn,len(y))]:
        metrics[name]=rate(k,n);metrics[name+'_95ci']=wilson_interval(k,n)
    metrics.update({'f1':rate(2*tp,2*tp+fp+fn),'roc_auc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,
        'average_precision':float(average_precision_score(y,p)) if np.any(y) else None,
        'brier_score':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,np.clip(p,1e-8,1-1e-8),labels=[0,1])),
        'ece_10bin':compute_ece(y,p),'balanced_accuracy':(metrics['sensitivity']+metrics['specificity'])/2 if metrics['sensitivity'] is not None and metrics['specificity'] is not None else None})
    reliability=[]
    for i in range(10):
        mask=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        reliability.append({'bin':[i/10,(i+1)/10],'count':int(mask.sum()),'mean_score':float(p[mask].mean()) if mask.any() else None,'positive_fraction':float(y[mask].mean()) if mask.any() else None})
    metrics['reliability_bins']=reliability
    return metrics

def mask_from_polygons(polygons,h,w):
    mask=np.zeros((h,w),dtype=np.uint8)
    for poly in polygons:
        if len(poly)>=3:cv2.fillPoly(mask,[np.rint(np.asarray(poly)).astype(np.int32).reshape(-1,1,2)],1)
    return mask

def overlap(a,b):
    intersection=np.count_nonzero(a & b);union=np.count_nonzero(a | b);total=np.count_nonzero(a)+np.count_nonzero(b)
    return {'dice':2*intersection/total if total else 1.,'iou':intersection/union if union else 1.}

def box_iou(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-area
    return area/union if union else 0.

def average_precision_101(recalls,precisions):
    return float(np.mean([max((p for r,p in zip(recalls,precisions) if r>=level),default=0.) for level in np.linspace(0,1,101)]))

def detection_ap(cases,masks=False):
    """Single-class 101-point AP, IoU .50:.95, max 100 predictions per image.
    Explicitly COCO-style, not a replacement for pycocotools crowd/area evaluation.
    """
    truth={};predictions=[];excluded=0
    for c in cases:
        instances=c['instances']
        # Positive images without complete annotations have unknown localization
        # ground truth. Normals remain evaluable and their predictions count as FP.
        if c['is_fractured'] and (not instances or (masks and any(not i['polygons'] for i in instances))):
            excluded+=1;continue
        truth[c['image_id']]=instances
        ds=sorted(c.get('raw_detections',[]),key=lambda d:d['confidence'],reverse=True)[:100]
        ground_masks=[mask_from_polygons(i['polygons'],c['height'],c['width']) for i in instances] if masks else []
        for d in ds:
            if masks and (d.get('segmentation_source')!='yolov8s_seg_neural' or not d.get('polygon')):continue
            if masks:
                predicted_mask=mask_from_polygons([d['polygon']],c['height'],c['width'])
                ious=[overlap(predicted_mask,m)['iou'] for m in ground_masks]
            else:ious=[box_iou(d['box'],g['box']) if g['box'] else 0. for g in instances]
            predictions.append((d['confidence'],c['image_id'],ious))
    total=sum(len(x) for x in truth.values())
    denominators={'ground_truth_instances':total,'evaluable_images':len(truth),'excluded_images_without_complete_annotations':excluded}
    if not total:return {'map50':None,'map50_95':None,**denominators}
    predictions.sort(key=lambda x:x[0],reverse=True);aps=[]
    for threshold in np.linspace(.5,.95,10):
        used={k:set() for k in truth};tp=[];fp=[]
        for score,image_id,ious in predictions:
            best=max(((iou,j) for j,iou in enumerate(ious) if j not in used[image_id]),default=(0.,-1))
            matched=best[0]>=threshold
            if matched:used[image_id].add(best[1])
            tp.append(int(matched));fp.append(int(not matched))
        ctp=np.cumsum(tp);cfp=np.cumsum(fp);recall=ctp/total;precision=ctp/np.maximum(ctp+cfp,1)
        aps.append(average_precision_101(recall,precision))
    return {'map50':aps[0],'map50_95':float(np.mean(aps)),**denominators,'ap_by_iou':aps,'definition':'single-class 101-point COCO-style AP, maxDet=100, no crowd/area stratification'}


def grouped_intervals(cases, repeats=1000):
    completed=[c for c in cases if 'error' not in c]
    grouped={}
    for c in completed:grouped.setdefault(c['group_id'],[]).append(c)
    keys=list(grouped)
    if not keys:return {}
    rng=np.random.default_rng(42);values={'sensitivity':[],'specificity':[],'brier_score':[]}
    for _ in range(repeats):
        sample=[c for i in rng.integers(0,len(keys),len(keys)) for c in grouped[keys[i]]]
        y=np.array([c['is_fractured'] for c in sample]);pred=np.array([c['is_broken'] for c in sample]);p=np.array([c['fracture_probability'] for c in sample])
        if y.any():values['sensitivity'].append(float(pred[y].mean()))
        if (~y).any():values['specificity'].append(float((~pred[~y]).mean()))
        values['brier_score'].append(float(np.mean((p-y)**2)))
    return {key:list(np.percentile(value,[2.5,97.5])) if value else None for key,value in values.items()}

def summarize(cases,manifest_sha256,partition,startup_ms):
    completed=[c for c in cases if 'error' not in c]
    metrics=classification_metrics([c['is_fractured'] for c in completed],[c['is_broken'] for c in completed],[c['fracture_probability'] for c in completed])
    dice=[];iou=[];normals=0;normal_masks=0
    for c in completed:
        pred=[d['polygon'] for d in c['detections'] if d.get('segmentation_source')=='yolov8s_seg_neural' and d.get('polygon')] if c['is_broken'] else []
        if c['is_fractured']:
            gt=[p for ins in c['instances'] for p in ins['polygons']]
            if gt:
                o=overlap(mask_from_polygons(gt,c['height'],c['width']),mask_from_polygons(pred,c['height'],c['width']))
                dice.append(o['dice']);iou.append(o['iou'])
        else:normals+=1;normal_masks+=bool(pred)
    def timing(key):
        values=[c['timing'][key] for c in completed if key in c.get('timing',{})]
        return {'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95))} if values else None
    baseline_rows=[c for c in completed if c.get('component_scores',{}).get('siglip_probability') is not None]
    baseline=None
    if len(baseline_rows)==len(completed) and completed:
        scores=[];decisions=[]
        for c in baseline_rows:
            components=c['component_scores'];sig=components['siglip_probability']
            det=max([v for k,v in components.items() if k!='siglip_probability' and v is not None],default=0.)
            scores.append(.6*sig+.4*max(sig,det));decisions.append(sig>=.55 or (sig>=.4 and det>=.35) or det>=.55)
        baseline=classification_metrics([c['is_fractured'] for c in baseline_rows],decisions,scores)
    subgroups={}
    for field in ['hand','leg','hip','shoulder','hardware','multiscan','frontal','lateral','oblique']:
        subset=[c for c in completed if c.get('metadata',{}).get(field)=='1']
        if subset:subgroups[field]=classification_metrics([c['is_fractured'] for c in subset],[c['is_broken'] for c in subset],[c['fracture_probability'] for c in subset])
    return {'schema_version':'bonescan.evaluation.v2','partition':partition,'manifest_sha256':manifest_sha256,
        'attempted_cases':len(cases),'failed_cases':len(cases)-len(completed),'coverage':len(completed)/len(cases) if cases else 0,
        'complete':len(completed)==len(cases) and bool(cases),'classification':metrics,'group_bootstrap_95ci':grouped_intervals(cases),'prevalence_baseline_brier':float(np.var([c['is_fractured'] for c in completed])) if completed else None,'baseline_classification':baseline,'baseline_definition':'legacy fusion rule using the same fixed model components',
        'segmentation':{'annotated_completed_positives':len(dice),'mean_dice':float(np.mean(dice)) if dice else None,'mean_iou':float(np.mean(iou)) if iou else None,'missed_fractures_count_as_empty_masks':True,'normal_images_with_masks':normal_masks,'normal_images':normals,'normal_false_mask_rate':normal_masks/normals if normals else None},
        'detection_ap':detection_ap([{**c,'raw_detections':c.get('candidate_detections',c.get('raw_detections',[]))} for c in cases]),'mask_ap':detection_ap(cases,masks=True),'component_ap':{name:{'boxes':detection_ap([{**c,'raw_detections':[d for d in c.get('raw_detections',[]) if d.get('source')==name]} for c in cases])} for name in ['yolo11_detector','yolov8s_seg_fracatlas']},'subgroups':subgroups,
        'timing':{'cold_start_ms':startup_ms,'inference':timing('inference_time_ms'),'preprocessing':timing('preprocessing_time_ms'),'rendering':timing('rendering_time_ms'),'pipeline':timing('pipeline_time_ms')},
        'limitations':['Project holdout; upstream pretrained overlap and patient-level independence unverified.','Classification metrics describe completed cases; failures are explicitly reported and block promotion.','Legacy scores are uncalibrated unless the recorded model bundle contains a fitted calibrator.']}

def evaluate_manifest(engine,manifest_path,source_root,partition,output_dir,allow_test=False):
    if partition=='test':
        if not allow_test:raise ValueError('Test is locked. Freeze a candidate first.')
        from .calibration import code_fingerprint
        if not engine.bundle or not engine.bundle.get('calibration_targets_met') or engine.bundle.get('code_sha256')!=code_fingerprint():
            raise ValueError('Test requires an unchanged frozen candidate meeting calibration targets')
    data=json.loads(Path(manifest_path).read_text(encoding='utf-8'));source_root=Path(source_root).resolve();out=Path(output_dir)
    from .dataset_prep import canonical_hash
    if canonical_hash({k:v for k,v in data.items() if k!='manifest_sha256'})!=data['manifest_sha256']:raise ValueError('Canonical manifest fingerprint mismatch')
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new evaluation output directory; existing results are immutable.')
    out.mkdir(parents=True,exist_ok=True)
    records=[r for r in data['records'] if r['partition']==partition]
    if not records:raise ValueError('Partition has no records')
    groups={}
    for record in data['records']:
        group=record['group_id'];part=record['partition']
        if group in groups and groups[group]!=part:raise ValueError('Duplicate group crosses partitions')
        groups[group]=part
    t=time.perf_counter();engine.ensure_loaded();startup=(time.perf_counter()-t)*1000;cases=[]
    weight_hashes={p.relative_to(engine.weights_dir).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in engine.weights_dir.rglob('*') if p.is_file() and p.suffix in ('.pt','.onnx','.safetensors','.json')}
    try:
        for record_index,r in enumerate(records,1):
            if record_index==1 or record_index%25==0: print(f"Evaluating {record_index}/{len(records)}",flush=True)
            case={k:r[k] for k in ('image_id','group_id','partition','is_fractured','width','height','instances','metadata')}
            try:
                source=(source_root/r['source_path']).resolve()
                if not source.is_relative_to(source_root) or hashlib.sha256(source.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Image missing, outside root, or hash mismatch')
                result=engine.predict(source,filename=r['image_id'],return_visualizations=False)
                case.update({k:result[k] for k in ('is_broken','fracture_probability','component_scores','detections','raw_detections','model_bundle_id','calibration_status')})
                case['candidate_detections']=result.get('candidate_detections',result['raw_detections'])
                case['timing']=result['hardware']
            except Exception as e:case['error']={'type':type(e).__name__,'message':str(e)}
            cases.append(case)
        report=summarize(cases,data['manifest_sha256'],partition,startup)
        from .calibration import code_fingerprint
        report['code_sha256']=code_fingerprint();report['preprocessing_id']='legacy-clahe-letterbox-v1'
        report['weight_hashes']=weight_hashes;report['model_bundle_id']=engine.bundle_id
        store=Path(__file__).resolve().parents[1]/'backend/models'
        weights_directory=engine.weights_dir.resolve().relative_to(store.resolve()).as_posix() if engine.weights_dir.resolve().is_relative_to(store.resolve()) else None
        provenance_path=engine.weights_dir.parent/'training_manifest.json'
        provenance=json.loads(provenance_path.read_text()) if provenance_path.exists() else None
        (out/'predictions.json').write_text(json.dumps({'manifest_sha256':data['manifest_sha256'],'partition':partition,'weight_hashes':weight_hashes,'weights_directory':weights_directory,'training_provenance':provenance,'records':cases},indent=2),encoding='utf-8')
        (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        write_report(report,out/'report.md')
        return report
    finally:engine.shutdown()

def write_report(report,path):
    m=report['classification'];lines=['# BoneScan research evaluation',f"Partition: {report['partition']}",f"Completed: {m.get('completed_cases',0)} / {report['attempted_cases']}",f"Failures: {report['failed_cases']}",f"Manifest: `{report['manifest_sha256']}`",'','## Classification']
    for key in ['sensitivity','specificity','precision','npv','f1','roc_auc','average_precision','brier_score','ece_10bin']:
        val=m.get(key);lines.append(f"- {key}: {val:.4f}" if val is not None else f"- {key}: unavailable")
    lines+=['','## Segmentation',json.dumps(report['segmentation'],indent=2),'','## Limitations',*['- '+x for x in report['limitations']]]
    Path(path).write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',default='datasets/fracatlas_v2/manifest.json');parser.add_argument('--source',required=True);parser.add_argument('--partition',choices=['model_val','calibration','test'],default='model_val');parser.add_argument('--output',required=True);parser.add_argument('--bundle');parser.add_argument('--weights');parser.add_argument('--allow-test',action='store_true');parser.add_argument('--cpu',action='store_true');a=parser.parse_args()
    from backend.pipeline.inference_engine import BoneFractureInferenceEngine
    engine=BoneFractureInferenceEngine(use_gpu=not a.cpu,weights_dir=a.weights,bundle_path=a.bundle)
    print(json.dumps(evaluate_manifest(engine,a.manifest,a.source,a.partition,a.output,a.allow_test),indent=2))

if __name__=='__main__':main()
