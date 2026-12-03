import asyncio
import base64
import io
import threading
import time
from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian
from backend.app import create_app
from backend.service import InferenceService,QueueFullError,RequestTimeoutError
from backend.pipeline.errors import ModelUnavailableError,InvalidImageError,UnsupportedImageError,ImageLimitError
from backend.pipeline.inference_engine import BoneFractureInferenceEngine
from backend.pipeline.preprocessor import RadiographPreprocessor,MAX_UPLOAD_BYTES
from backend.pipeline.morphological_analyzer import MorphologicalAnalyzer
from backend.pipeline.report_generator import RadiologyReportGenerator
from backend.pipeline.visualizer import RadiographVisualizer

class StubEngine:
    device_info='CPU test';bundle_id='test';calibration=None
    required_models={'siglip_classifier','yolo11_detector'}
    ready=False
    def ensure_loaded(self): self.ready=True
    def shutdown(self): self.ready=False
    def model_status(self):return {k:self.ready for k in self.required_models}
    def predict(self,raw,**kwargs):
        if raw==b'bad':raise InvalidImageError('Invalid image')
        if raw==b'unsupported':raise UnsupportedImageError('Unsupported transfer syntax')
        if raw==b'failed':raise ModelUnavailableError('Model failed')
        return {'status':'success','is_broken':False,'schema_version':'2.0','raw_detections':[]}

def dicom(photometric='MONOCHROME2'):
    ds=Dataset();ds.file_meta=FileMetaDataset();ds.file_meta.TransferSyntaxUID=ExplicitVRLittleEndian
    ds.Rows=16;ds.Columns=16;ds.SamplesPerPixel=1;ds.BitsAllocated=16;ds.BitsStored=12;ds.HighBit=11;ds.PixelRepresentation=0
    ds.PhotometricInterpretation=photometric;ds.PixelData=np.arange(256,dtype=np.uint16).reshape(16,16).tobytes()
    ds.WindowCenter=128;ds.WindowWidth=256
    return ds

def test_import_does_not_load_weights():
    from backend.app import engine
    assert not engine._attempted
    assert not engine.ready

def test_no_models_cannot_return_normal(tmp_path):
    engine=BoneFractureInferenceEngine(use_gpu=False,weights_dir=tmp_path,bundle_path=tmp_path/'not-active.json')
    with pytest.raises(ModelUnavailableError):engine.predict(np.zeros((64,64,3),np.uint8))
    assert engine.extract_fracture_segmentation_polygon(np.zeros((64,64,3),np.uint8),[10,10,40,40])==[]

def test_global_positive_can_have_no_localization(tmp_path,monkeypatch):
    engine=BoneFractureInferenceEngine(use_gpu=False,weights_dir=tmp_path,bundle_path=tmp_path/'not-active.json');engine._attempted=True
    engine.siglip_model=engine.siglip_processor=engine.onnx_session=object()
    monkeypatch.setattr(engine,'predict_siglip_with_rollout',lambda im:(True,.9,None))
    monkeypatch.setattr(engine,'run_detection',lambda im,conf_threshold:([],[],None))
    image=np.tile(np.arange(64,dtype=np.uint8),(64,1));image=np.repeat(image[:,:,None],3,2)
    a=engine.predict(image,conf_threshold=.1,return_visualizations=False)
    b=engine.predict(image,conf_threshold=.75,return_visualizations=False)
    assert a['is_broken'] and a['detections']==[] and a['localization_status']=='not_localized'
    assert a['fracture_probability']==b['fracture_probability']
    assert a['metrics']['angle_degrees'] is None
    monkeypatch.setattr(engine,'predict_siglip_with_rollout',lambda im:(_ for _ in ()).throw(RuntimeError('failed')))
    with pytest.raises(ModelUnavailableError):engine.predict(image,return_visualizations=False)

def test_fitted_probability_controls_decision(tmp_path,monkeypatch):
    engine=BoneFractureInferenceEngine(use_gpu=False,weights_dir=tmp_path,bundle_path=tmp_path/'not-active.json');engine._attempted=True
    engine.siglip_model=engine.siglip_processor=engine.onnx_session=object()
    engine.calibration={'features':['siglip_probability'],'mean':[0.],'scale':[1.],'coef':[1.],'intercept':0.,'threshold':.6}
    monkeypatch.setattr(engine,'predict_siglip_with_rollout',lambda im:(True,.8,None))
    monkeypatch.setattr(engine,'run_detection',lambda im,conf_threshold:([],[],None))
    im=np.repeat(np.tile(np.arange(64,dtype=np.uint8),(64,1))[:,:,None],3,2)
    r=engine.predict(im,return_visualizations=False)
    assert r['is_broken']==(r['fracture_probability']>=r['decision_threshold'])
    assert r['overall_confidence']==r['fracture_probability']

def test_blank_and_dimensions_rejected():
    p=RadiographPreprocessor()
    with pytest.raises(InvalidImageError):p.load_image_with_meta(np.zeros((32,32,3),np.uint8))
    with pytest.raises(InvalidImageError):p.load_image_with_meta(np.full((32,32,3),[255,0,0],np.uint8))
    with pytest.raises(ImageLimitError):p._check_dimensions(20000,20)
    with pytest.raises(InvalidImageError):p.load_image_with_meta(b'junk')

def test_decoder_does_not_use_runtime_pillow_patches(monkeypatch):
    from PIL import Image
    calls=[]
    monkeypatch.setattr(Image,'open',lambda *a,**kw:calls.append('unexpected patched codec'))
    with pytest.raises(InvalidImageError):RadiographPreprocessor().load_image_with_meta(b'not an image')
    assert not calls

def test_dicom_transform_and_inversion():
    p=RadiographPreprocessor();a=dicom();b=dicom('MONOCHROME1')
    aa=p._process_dicom_pixels(a,p._extract_dicom_tags(a));bb=p._process_dicom_pixels(b,p._extract_dicom_tags(b))
    np.testing.assert_allclose(aa.astype(int)+bb.astype(int),255,atol=1)
    a.RescaleSlope=2;a.RescaleIntercept=-100;a.WindowCenter=156;a.WindowWidth=512
    transformed=p._process_dicom_pixels(a,p._extract_dicom_tags(a))
    assert transformed[0,0,0]<transformed[-1,-1,0]
    a.NumberOfFrames=2
    with pytest.raises(UnsupportedImageError):p._process_dicom_pixels(a,p._extract_dicom_tags(a))
    a.NumberOfFrames=1;a.PhotometricInterpretation='RGB'
    with pytest.raises(UnsupportedImageError):p._process_dicom_pixels(a,p._extract_dicom_tags(a))

def test_spacing_provenance_and_unknown_geometry():
    p=RadiographPreprocessor();ds=dicom();ds.ImagerPixelSpacing=[.2,.3]
    assert p._extract_dicom_tags(ds)['spacing_kind']=='detector'
    ds.PixelSpacing=[.1,.1];assert p._extract_dicom_tags(ds)['spacing_kind']=='patient'
    r=MorphologicalAnalyzer().analyze_fracture(np.zeros((64,64,3),np.uint8),[10,10,40,40])
    assert r['primary_type'] is None and r['angle_degrees'] is None and r['fragment_count'] is None

def test_report_does_not_assert_geometry():
    r=RadiologyReportGenerator.generate_report({'is_broken':True,'detections':[],'fracture_type':'Oblique','metrics':{'angle_degrees':42}},filename='sample.png')
    assert 'no detector localization' in r['findings']
    assert '42' not in r['markdown'] and 'Oblique' not in r['markdown']
    assert 'follow-up' not in r['markdown'] and 'compliant' not in r['markdown']

def test_mask_background_is_transparent():
    vis=RadiographVisualizer();r=vis.draw_overlays(np.zeros((64,64,3),np.uint8),True,'Unknown',[[10,10,40,40]],[.8],[[[10,10],[40,10],[40,40]]])
    data=base64.b64decode(r['base64_mask'].split(',')[1]);im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
    assert im.shape[2]==4 and im[0,0,3]==0 and im[20,30,3]==255

def test_api_contracts_and_lifespan():
    stub=StubEngine()
    with TestClient(create_app(stub)) as client:
        assert client.get('/api/readiness').status_code==200
        assert client.get('/api/health').json()['ready']
        r=client.post('/api/analyze',files={'file':('x.png',b'bytes','image/png')})
        assert r.status_code==200 and 'raw_detections' not in r.json()
        assert 'Server-Timing' in r.headers
        assert client.post('/api/analyze',files={'file':('x.png',b'bad')}).status_code==400
        assert client.post('/api/analyze',files={'file':('x.png',b'failed')}).status_code==503
        assert client.post('/api/analyze',files={'file':('x.dcm',b'unsupported')}).json()['error']['code']=='unsupported_format'
        assert client.post('/api/analyze',files={'file':('x.png',b'')}).status_code==400
        assert client.post('/api/analyze',files={'file':('x.png',b'bytes')},params={'conf_threshold':2}).status_code==400
        assert client.post('/api/analyze').status_code==400
        assert client.post('/api/analyze-base64',json={'image_base64':'%%%'}).status_code==400
        assert client.post('/api/analyze-base64',json={'image_base64':base64.b64encode(b'bytes').decode()}).status_code==200
        assert client.post('/api/analyze-base64',json={'image_base64':'data:image/png;base64,'+base64.b64encode(b'bytes').decode()}).status_code==200
        assert client.post('/api/analyze-base64',json={'image_base64':'invalid-header,'+base64.b64encode(b'bytes').decode()}).status_code==400
        stub.ready=False
        assert client.get('/api/readiness').status_code==503
        assert client.post('/api/analyze',files={'file':('x.png',b'bytes')}).status_code==503
    assert not stub.ready

def test_html_versions_assets_and_disables_stale_caching():
    import re
    with TestClient(create_app(StubEngine())) as client:
        response=client.get('/')
        assert response.status_code==200 and 'no-store' in response.headers['Cache-Control']
        build=response.headers['X-BoneScan-UI-Build']
        assert f'/styles.css?v={build}' in response.text
        assert f'/app.js?v={build}' in response.text
        assert client.get('/index.html').headers['X-BoneScan-UI-Build']==build
        for asset in ('styles.css','app.js'):
            r=client.get(f'/{asset}?v={build}')
            assert r.status_code==200 and 'no-store' in r.headers['Cache-Control']
            assert r.content==(Path(__file__).parents[1]/'frontend'/asset).read_bytes()
        health=client.get('/api/health')
        assert health.json()['application_id']=='bonescan-ai'
        assert health.json()['workspace_id'] and health.json()['process_id']>0
        assert 'no-store' in health.headers['Cache-Control']

def test_timeout_retains_worker_and_queue_capacity():
    gate=threading.Event();active=0;peak=0;lock=threading.Lock()
    class Slow(StubEngine):
        def predict(self,*args,**kwargs):
            nonlocal active,peak
            with lock: active+=1;peak=max(peak,active)
            gate.wait(3)
            with lock:active-=1
            return {}
    async def check():
        service=InferenceService(Slow(),timeout=.03);await service.start()
        try:
            for _ in range(3):
                with pytest.raises(RequestTimeoutError):await service.predict(b'bytes')
            with pytest.raises(QueueFullError):await service.predict(b'bytes')
            assert peak==1
        finally:
            gate.set();await service.close()
        assert peak==1
    asyncio.run(check())

def test_worker_owns_loading_inference_and_shutdown():
    events=[]
    class Owned(StubEngine):
        def ensure_loaded(self):events.append(('load',threading.get_ident()));super().ensure_loaded()
        def predict(self,*a,**kw):events.append(('infer',threading.get_ident()));return {}
        def shutdown(self):events.append(('shutdown',threading.get_ident()));super().shutdown()
    async def check():
        service=InferenceService(Owned());await service.start()
        await asyncio.gather(service.predict(b'a'),service.predict(b'b'))
        await service.close()
    asyncio.run(check())
    assert [e[0] for e in events]==['load','infer','infer','shutdown']
    assert len({e[1] for e in events})==1

def test_startup_failure_is_unavailable():
    class Failed(StubEngine):
        def ensure_loaded(self):raise RuntimeError('Missing weights')
    with TestClient(create_app(Failed())) as client:
        assert client.get('/api/health').status_code==200
        assert not client.get('/api/health').json()['ready']
        assert client.get('/api/readiness').status_code==503
        r=client.post('/api/analyze',files={'file':('x.png',b'bytes')})
        assert r.status_code==503 and r.json()['error']['code']=='model_unavailable'

def test_raw_neural_predictions_retain_their_own_scores(tmp_path,monkeypatch):
    engine=BoneFractureInferenceEngine(use_gpu=False,weights_dir=tmp_path,bundle_path=tmp_path/'not-active.json');engine._attempted=True
    engine.siglip_model=engine.siglip_processor=engine.onnx_session=engine.seg_model=object()
    monkeypatch.setattr(engine,'predict_siglip_with_rollout',lambda im:(True,.9,None))
    monkeypatch.setattr(engine,'run_detection',lambda im,conf_threshold:([[5,5,30,30]],[.8],None))
    polygon=[[5,5],[30,5],[30,30]]
    monkeypatch.setattr(engine,'run_neural_segmentation',lambda im,conf_threshold:[{'box':[5,5,30,30],'confidence':.4,'source':'yolov8s_seg_fracatlas','polygon':polygon}])
    image=np.repeat(np.tile(np.arange(64,dtype=np.uint8),(64,1))[:,:,None],3,2)
    result=engine.predict(image,return_visualizations=False)
    assert len(result['raw_detections'])==2 and len(result['candidate_detections'])==1
    masks=[d for d in result['raw_detections'] if d['segmentation_source']=='yolov8s_seg_neural']
    assert len(masks)==1 and masks[0]['confidence']==.4
    assert result['candidate_detections'][0]['confidence']==.8
    monkeypatch.setattr(engine,'predict_siglip_with_rollout',lambda im:(True,float('nan'),None))
    with pytest.raises(ModelUnavailableError):engine.predict(image,return_visualizations=False)
