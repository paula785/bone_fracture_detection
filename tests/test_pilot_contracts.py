import asyncio
import io
import pytest
import httpx
from backend.body_limit import BodyLimitMiddleware
from backend.pacs import PacsClient
from backend.schemas import ModelBundle

def test_chunked_body_rejected_before_application():
    called=[];sent=[]
    async def app(scope,receive,send):called.append(True)
    chunks=iter([{'type':'http.request','body':b'1234','more_body':True},{'type':'http.request','body':b'5678','more_body':False}])
    async def receive():return next(chunks)
    async def send(message):sent.append(message)
    asyncio.run(BodyLimitMiddleware(app,5)({'type':'http','method':'POST'},receive,send))
    assert called==[] and sent[0]['status']==413

def test_stow_partial_failure_is_not_success(monkeypatch):
    from contextlib import contextmanager
    pacs=PacsClient()
    @contextmanager
    def client():
        with httpx.Client(transport=httpx.MockTransport(lambda request:httpx.Response(200,json={'00081198':{'Value':[{}]}}))) as c:
            yield c
    monkeypatch.setattr(pacs,'client',client)
    with pytest.raises(ValueError,match='rejected'):pacs.store([b'fixture'])

def test_invalid_bundle_dependencies_rejected():
    with pytest.raises(ValueError):
        ModelBundle(bundle_id='fixture',required_models=['siglip_classifier'],weight_hashes={'a':'0'*64},calibration={'features':['seg_max_confidence'],'mean':[0],'scale':[1],'coef':[1],'intercept':0,'threshold':.5})

def test_independent_promotion_remains_blocked(tmp_path):
    from training.calibration import promotion_gate
    bundle={'required_models':['siglip_classifier'],'manifest_sha256':'fixture','bundle_id':'fixture','weights_directory':'weights','weight_hashes':{},'patient_independence':'unverified','upstream_overlap':'unverified'}
    report={'partition':'test','complete':True,'manifest_sha256':'fixture','model_bundle_id':'fixture','weight_hashes':{},'classification':{'sensitivity':1.,'specificity':1.,'brier_score':0},'baseline_classification':{'brier_score':.5}}
    gate=promotion_gate(bundle,report,tmp_path)
    assert not gate['eligible'] and any('Independent validation blocked' in r for r in gate['reasons'])
