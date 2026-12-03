import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from training.dataset_prep import prepare_dataset,annotation_instances,split_records
from training.evaluation import classification_metrics,overlap,mask_from_polygons,detection_ap,summarize

def make_dataset(root):
    rows=['image_id,fractured,hardware,frontal'];images=[];annotations=[]
    for i in range(40):
        fractured=i<20;name=f'IMG{i:04}.png';folder=root/'images'/('Fractured' if fractured else 'Non_fractured');folder.mkdir(parents=True,exist_ok=True)
        im=np.random.default_rng(i if i!=1 else 0).integers(0,255,(32,32,3),dtype=np.uint8)
        Image.fromarray(im).save(folder/name)
        rows.append(f'{name},{int(fractured)},0,1')
        if fractured:
            images.append({'id':i,'file_name':name,'width':32,'height':32})
            annotations.append({'id':i,'image_id':i,'bbox':[5,5,10,10],'segmentation':[[5,5,15,5,15,15,5,15]],'iscrowd':0})
    rows.append('broken.png,0,0,1');(root/'images/Non_fractured/broken.png').write_bytes(b'broken')
    (root/'dataset.csv').write_text('\n'.join(rows),encoding='utf-8')
    (root/'COCO_fracture_masks.json').write_text(json.dumps({'images':images,'annotations':annotations}),encoding='utf-8')

def test_preparation_reproducible_and_groups_do_not_cross(tmp_path):
    source=tmp_path/'source';source.mkdir();make_dataset(source)
    a=prepare_dataset(source,tmp_path/'a');b=prepare_dataset(source,tmp_path/'b')
    assert a['manifest_sha256']==b['manifest_sha256']
    by_id={r['image_id']:r for r in a['records']}
    assert by_id['IMG0000.png']['group_id']==by_id['IMG0001.png']['group_id']
    assignments={}
    for r in a['records']:
        assert assignments.setdefault(r['group_id'],r['partition'])==r['partition']
        assert not Path(r['source_path']).is_absolute()
    assert len(a['records'])==40
    assert json.loads((tmp_path/'a/audit.json').read_text())['quarantined_images']==1
    assert set(r['partition'] for r in a['records'])=={'train','model_val','calibration','test'}

def test_box_only_is_not_segmentation_ground_truth():
    instances,issues=annotation_instances([{'id':1,'bbox':[1,2,5,6],'segmentation':[]}],32,32)
    assert instances[0]['box']==[1.,2.,6.,8.]
    assert instances[0]['polygons']==[] and instances[0]['annotation_type']=='box'
    instances,_=annotation_instances([{'id':2,'bbox':[0,0,20,20],'segmentation':[[1,1,5,1,5,5],[10,10,15,10,15,15]]}],32,32)
    assert len(instances[0]['polygons'])==2

def test_classification_known_answers():
    m=classification_metrics([1,1,0,0],[1,0,0,1],[.9,.2,.1,.8])
    assert (m['tp'],m['fn'],m['tn'],m['fp'])==(1,1,1,1)
    assert m['sensitivity']==m['specificity']==m['precision']==m['npv']==m['f1']==.5
    assert m['brier_score']==pytest.approx(.325)
    assert sum(b['count'] for b in m['reliability_bins'])==4

def case(name,detected):
    polygon=[[5,5],[15,5],[15,15],[5,15]]
    d={'box':[5,5,15,15],'polygon':polygon,'confidence':.9,'segmentation_source':'yolov8s_seg_neural'}
    return {'image_id':name,'group_id':name,'partition':'model_val','is_fractured':True,'is_broken':detected,'fracture_probability':.9 if detected else .1,
            'width':32,'height':32,'instances':[{'box':[5,5,15,15],'polygons':[polygon]}],'detections':[d] if detected else [],'raw_detections':[d] if detected else [],'metadata':{},'timing':{}}

def test_missed_fracture_receives_zero_mask_score():
    r=summarize([case('a',True),case('b',False)],'test-hash','model_val',0)
    assert r['segmentation']['annotated_completed_positives']==2
    assert r['segmentation']['mean_dice']==r['segmentation']['mean_iou']==.5
    assert r['detection_ap']['map50_95']==pytest.approx(51/101)
    assert detection_ap([case('a',True)])['map50_95']==1.
    assert detection_ap([case('a',True)],masks=True)['map50_95']==1.

def test_failures_are_visible_and_block_complete_evaluation():
    failure=case('b',False);failure['error']={'type':'ModelUnavailableError','message':'failure'}
    r=summarize([case('a',True),failure],'x','model_val',0)
    assert not r['complete'] and r['failed_cases']==1 and r['coverage']==.5

def test_unknown_masks_are_excluded_and_normal_false_masks_count():
    unknown=case('unknown',True);unknown['instances'][0]['polygons']=[]
    normal=case('normal',True);normal['is_fractured']=False;normal['instances']=[]
    normal['raw_detections'][0]['confidence']=.99
    result=detection_ap([case('positive',True),unknown,normal],masks=True)
    assert result['excluded_images_without_complete_annotations']==1
    assert result['evaluable_images']==2 and result['ground_truth_instances']==1
    assert result['map50']==.5
