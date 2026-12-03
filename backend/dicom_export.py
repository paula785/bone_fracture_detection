"""Referenced, unverified research SR and real-mask-only SEG artifacts."""
from io import BytesIO
import json
import numpy as np
import pydicom
from pydicom.uid import generate_uid
from pydicom.sr.coding import Code
from .dicom_view import read_source

def build_exports(folder, result):
    import highdicom as hd
    index = folder/'exports.json'
    if index.exists():
        saved = json.loads(index.read_text())
        return [folder/name for name in saved['files']], saved['warnings']
    ds = read_source((folder/'source').read_bytes())
    required = ['StudyInstanceUID','SeriesInstanceUID','SOPInstanceUID','SOPClassUID','PatientID','PatientName','PatientBirthDate','PatientSex','StudyDate','StudyTime','AccessionNumber','StudyID']
    missing = [tag for tag in required if not hasattr(ds,tag)]
    if missing:
        raise ValueError('DICOM export requires source metadata: '+', '.join(missing))
    root = hd.sr.ContainerContentItem(Code('126000','DCM','Imaging Measurement Report'), is_content_continuous=False)
    content = [hd.sr.TextContentItem(Code('121106','DCM','Comment'), 'RESEARCH ONLY; UNVERIFIED. '+result['report']['markdown'], relationship_type='CONTAINS'),
               hd.sr.ImageContentItem(Code('121112','DCM','Source of Measurement'), str(ds.SOPClassUID), str(ds.SOPInstanceUID), relationship_type='CONTAINS')]
    for i, detection in enumerate(result.get('detections',[]),1):
        x1,y1,x2,y2 = detection['box']
        region = hd.sr.ScoordContentItem(Code('111030','DCM','Image Region'), graphic_type='POLYLINE', graphic_data=np.array([[x1+1,y1+1],[x2+1,y1+1],[x2+1,y2+1],[x1+1,y2+1],[x1+1,y1+1]],dtype=float), relationship_type='CONTAINS')
        region.ContentSequence = [hd.sr.ImageContentItem(Code('121112','DCM','Source of Measurement'), str(ds.SOPClassUID), str(ds.SOPInstanceUID), relationship_type='SELECTED FROM')]
        content.append(region)
    root.ContentSequence = content
    sr = hd.sr.EnhancedSR(evidence=[ds], content=root, series_instance_uid=generate_uid(), series_number=900, sop_instance_uid=generate_uid(), instance_number=1, manufacturer='BoneScan Research', is_complete=True, is_verified=False, is_final=False)
    sr.SeriesDescription = 'BoneScan UNVERIFIED research assessment'
    sr_path = folder/'research-sr.dcm'
    sr.save_as(sr_path, enforce_file_format=True)
    files, warnings = [sr_path], []
    polygons = [d['polygon'] for d in result.get('detections',[]) if d.get('segmentation_source')=='yolov8s_seg_neural' and d.get('polygon')]
    if polygons:
        try:
            import cv2
            mask = np.zeros((int(ds.Rows),int(ds.Columns)),dtype=np.uint8)
            for polygon in polygons:
                cv2.fillPoly(mask,[np.rint(polygon).astype(np.int32)],1)
            algorithm = hd.AlgorithmIdentificationSequence(name='BoneScan neural segmenter', family=Code('123110','DCM','Artificial Intelligence'), version=result['model_bundle_id'])
            segment = hd.seg.SegmentDescription(segment_number=1,segment_label='Research fracture candidate',segmented_property_category=Code('49755003','SCT','Morphologically Abnormal Structure'),segmented_property_type=Code('72704001','SCT','Fracture'),algorithm_type='AUTOMATIC',algorithm_identification=algorithm)
            seg = hd.seg.Segmentation(source_images=[ds],pixel_array=mask,segmentation_type='BINARY',segment_descriptions=[segment],series_instance_uid=generate_uid(),series_number=901,sop_instance_uid=generate_uid(),instance_number=1,manufacturer='BoneScan Research',manufacturer_model_name='BoneScan',software_versions='4.1',device_serial_number='RESEARCH')
            seg.SeriesDescription='BoneScan research neural mask'
            seg_path=folder/'research-seg.dcm'
            seg.save_as(seg_path,enforce_file_format=True)
            files.append(seg_path)
        except (ValueError,AttributeError) as exc:
            warnings.append('SEG unavailable for this source geometry: '+str(exc))
    else:
        warnings.append('No genuine neural mask available; exported SR only.')
    # Index is committed last. Once created, retries reuse all SOP instance UIDs.
    temp=index.with_suffix('.tmp')
    temp.write_text(json.dumps({'files':[p.name for p in files],'warnings':warnings}))
    temp.replace(index)
    return files,warnings
