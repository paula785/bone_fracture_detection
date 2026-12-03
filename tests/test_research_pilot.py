import io
import json
import numpy as np
import pytest
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, DigitalXRayImageStorageForPresentation, generate_uid
from PIL import Image
from backend.dicom_view import render_source
from backend.history import HistoryStore
from backend.schemas import Calibration

def source():
    ds=Dataset();ds.file_meta=FileMetaDataset();ds.file_meta.TransferSyntaxUID=ExplicitVRLittleEndian
    ds.SOPClassUID=DigitalXRayImageStorageForPresentation
    ds.SOPInstanceUID=generate_uid();ds.StudyInstanceUID=generate_uid();ds.SeriesInstanceUID=generate_uid()
    ds.PatientID='SYNTHETIC';ds.PatientName='Research^Fixture';ds.PatientBirthDate='';ds.PatientSex=''
    ds.StudyDate='20261112';ds.StudyTime='120000';ds.AccessionNumber='';ds.StudyID='1';ds.Modality='DX'
    ds.Rows=16;ds.Columns=16;ds.SamplesPerPixel=1;ds.BitsAllocated=16;ds.BitsStored=12;ds.HighBit=11;ds.PixelRepresentation=0
    ds.PhotometricInterpretation='MONOCHROME2';ds.PixelData=np.arange(256,dtype=np.uint16).reshape(16,16).tobytes()
    ds.WindowCenter=128;ds.WindowWidth=256
    output=io.BytesIO();pydicom.dcmwrite(output,ds,enforce_file_format=True)
    return output.getvalue()

def test_true_windowing_retains_source():
    raw=source()
    a=np.asarray(Image.open(io.BytesIO(render_source(raw,128,256))))
    b=np.asarray(Image.open(io.BytesIO(render_source(raw,64,128))))
    assert a.shape==b.shape==(16,16)
    assert not np.array_equal(a,b)
    with pytest.raises(ValueError):render_source(raw,20,0)

def test_history_persistence_deletion_and_paths(tmp_path):
    store=HistoryStore(tmp_path)
    identifier=store.create(b'raw','fixture.dcm',{'is_broken':False,'visualizations':{'original_base64':'fixture'}})
    assert store.list()==[]
    store.save(identifier)
    restored=HistoryStore(tmp_path)
    assert restored.list()[0]['id']==identifier
    assert restored.get(identifier)[1]['visualizations']['original_base64']=='fixture'
    with pytest.raises(KeyError):restored.get('../escape')
    restored.delete(identifier)
    with pytest.raises(KeyError):restored.get(identifier)

def test_invalid_calibration_rejected():
    with pytest.raises(ValueError):
        Calibration(features=['siglip_probability'],mean=[0],scale=[0],coef=[1],intercept=0,threshold=.5)

def test_sr_source_reference_and_retry_identity(tmp_path):
    pytest.importorskip('highdicom')
    from backend.dicom_export import build_exports
    raw=source();(tmp_path/'source').write_bytes(raw)
    ds=pydicom.dcmread(io.BytesIO(raw))
    result={'report':{'markdown':'UNVERIFIED synthetic research fixture'},'model_bundle_id':'fixture','detections':[]}
    paths,warnings=build_exports(tmp_path,result)
    sr=pydicom.dcmread(paths[0]);identity=sr.SOPInstanceUID
    assert sr.VerificationFlag=='UNVERIFIED'
    assert str(ds.SOPInstanceUID) in str(sr.CurrentRequestedProcedureEvidenceSequence)
    again,_=build_exports(tmp_path,result)
    assert pydicom.dcmread(again[0]).SOPInstanceUID==identity
    assert len(paths)==1 and warnings

def test_segmentation_preserves_source_pixels(tmp_path):
    pytest.importorskip('highdicom')
    from backend.dicom_export import build_exports
    ds=pydicom.dcmread(io.BytesIO(source()))
    ds.FrameOfReferenceUID=generate_uid();ds.ImagePositionPatient=[0,0,0];ds.ImageOrientationPatient=[1,0,0,0,1,0];ds.PixelSpacing=[.2,.2];ds.SliceThickness=1
    output=io.BytesIO();ds.save_as(output,enforce_file_format=True);(tmp_path/'source').write_bytes(output.getvalue())
    result={'report':{'markdown':'Synthetic fixture'},'model_bundle_id':'fixture','detections':[{'box':[2,2,8,8],'polygon':[[2,2],[8,2],[8,8],[2,8]],'segmentation_source':'yolov8s_seg_neural'}]}
    paths,warnings=build_exports(tmp_path,result)
    assert len(paths)==2,warnings
    seg=pydicom.dcmread(paths[1]);assert seg.Modality=='SEG'
    assert np.count_nonzero(seg.pixel_array)==49
    assert str(ds.SOPInstanceUID) in str(seg.ReferencedSeriesSequence)

@pytest.mark.skipif(__import__('os').getenv('BONESCAN_RUN_PACS_TESTS')!='1',reason='Local Orthanc integration opt-in')
def test_live_orthanc_round_trip(tmp_path):
    import run_server  # loads server-side generated settings
    from backend.pacs import PacsClient
    from backend.dicom_export import build_exports
    raw=source();ds=pydicom.dcmread(io.BytesIO(raw));pacs=PacsClient()
    pacs.store([raw])
    studies=pacs.query('/studies',{'StudyInstanceUID':str(ds.StudyInstanceUID)})
    assert studies
    retrieved=pacs.retrieve(str(ds.StudyInstanceUID),str(ds.SeriesInstanceUID),str(ds.SOPInstanceUID))
    assert pydicom.dcmread(io.BytesIO(retrieved)).SOPInstanceUID==ds.SOPInstanceUID
    (tmp_path/'source').write_bytes(retrieved)
    paths,_=build_exports(tmp_path,{'report':{'markdown':'Synthetic fixture'},'model_bundle_id':'fixture','detections':[]})
    pacs.store([p.read_bytes() for p in paths])
    sr=pydicom.dcmread(paths[0]);roundtrip=pacs.retrieve(str(sr.StudyInstanceUID),str(sr.SeriesInstanceUID),str(sr.SOPInstanceUID))
    assert pydicom.dcmread(io.BytesIO(roundtrip)).VerificationFlag=='UNVERIFIED'


def test_rle_source_rendering():
    from pydicom.uid import RLELossless
    raw=source();ds=pydicom.dcmread(io.BytesIO(raw));ds.compress(RLELossless)
    output=io.BytesIO();ds.save_as(output,enforce_file_format=True)
    assert render_source(output.getvalue())==render_source(raw)

def test_installed_reference_codecs():
    from pathlib import Path
    root=Path(pydicom.__file__).parent/'data/test_files'
    # Bundled public pydicom reference encodings: decode pixels before applying
    # the workstation's CR/DX-only modality restriction.
    for filename in ('MR_small_jp2klossless.dcm','SC_rgb_jpeg_gdcm.dcm'):
        ds=pydicom.dcmread(root/filename)
        assert ds.pixel_array.shape[0]==ds.Rows
        assert ds.pixel_array.shape[1]==ds.Columns
