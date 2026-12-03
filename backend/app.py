"""Local fracture research API with explicit failures and one model-owning worker."""
import base64
import binascii
import logging
import time
import uuid
import re
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Query, HTTPException, Request
from fastapi.responses import JSONResponse,HTMLResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .pipeline.inference_engine import BoneFractureInferenceEngine
from .pipeline.errors import AnalysisError
from .pipeline.preprocessor import MAX_UPLOAD_BYTES
from .service import InferenceService,QueueFullError,RequestTimeoutError
from .schemas import Assessment
from .body_limit import BodyLimitMiddleware
from .history import HistoryStore
from .research_routes import research_router
from .identity import APPLICATION_ID,workspace_id,frontend_build

logger=logging.getLogger("bonescan.api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler=logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
    logger.addHandler(handler)
PROJECT_ROOT=Path(__file__).resolve().parents[1]
# Construction is cheap. Loading is performed by the lifespan worker only.
engine=BoneFractureInferenceEngine(use_gpu=True)

class AnalyzeBase64Request(BaseModel):
    image_base64:str
    conf_threshold:float=Field(default=.25,ge=.01,le=1.)
    mask_alpha:float=Field(default=.45,ge=0.,le=1.)
    filename:str="study_base64.png"

def create_app(inference_engine=None,request_timeout=60):
    selected=engine if inference_engine is None else inference_engine
    @asynccontextmanager
    async def lifespan(app):
        app.state.history=HistoryStore(Path(os.getenv('BONESCAN_DATA_DIR',str(PROJECT_ROOT/'runtime'))))
        service=InferenceService(selected,timeout=request_timeout)
        app.state.inference_service=service
        await service.start()
        try: yield
        finally: await service.close()
    app=FastAPI(title="BoneScan AI Research API",version="4.0.0",lifespan=lifespan)

    @app.exception_handler(StarletteHTTPException)
    async def http_failure(request,exc):
        codes={400:'invalid_input',413:'input_too_large',415:'unsupported_format',429:'busy',503:'model_unavailable',504:'timeout'}
        return JSONResponse({'detail':exc.detail,'error':{'code':codes.get(exc.status_code,'request_error'),'message':exc.detail}},status_code=exc.status_code,headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request,exc):
        return JSONResponse({'detail':'Invalid analysis parameters or missing upload.','error':{'code':'invalid_input','message':'Invalid analysis parameters or missing upload.'}},status_code=400)

    @app.middleware("http")
    async def request_metadata(request:Request,call_next):
        t=time.perf_counter()
        request_id=uuid.uuid4().hex[:12]
        response=await call_next(request)
        logger.info('request_id=%s method=%s status=%s duration_ms=%.1f',request_id,request.method,response.status_code,(time.perf_counter()-t)*1000)
        response.headers["X-Request-ID"]=request_id
        response.headers["Server-Timing"]=f"request;dur={(time.perf_counter()-t)*1000:.1f}"
        if request.url.path.startswith('/api/') or request.url.path in ('/','/index.html','/styles.css','/app.js'):
            response.headers['Cache-Control']='no-store, max-age=0'
        return response

    @app.get('/',include_in_schema=False)
    @app.get('/index.html',include_in_schema=False)
    def workstation():
        build=frontend_build(PROJECT_ROOT)
        html=(PROJECT_ROOT/'frontend/index.html').read_text(encoding='utf-8')
        html=html.replace('href="styles.css"',f'href="/styles.css?v={build}"')
        html=html.replace('src="app.js"',f'src="/app.js?v={build}"')
        html=html.replace('</head>',f'<meta name="bonescan-ui-build" content="{build}"></head>')
        return HTMLResponse(html,headers={'X-BoneScan-UI-Build':build})

    def service():
        s=getattr(app.state,'inference_service',None)
        if s is None: raise HTTPException(503,"Analysis service has not started.")
        return s

    @app.get('/api/health')
    def health():
        s=getattr(app.state,'inference_service',None)
        return {'status':'online','ready':bool(s and s.ready),'version':'4.0.0','device':selected.device_info,
                'application_id':APPLICATION_ID,'workspace_id':workspace_id(PROJECT_ROOT),'process_id':os.getpid(),
                'models':selected.model_status(),'required_models':sorted(selected.required_models),
                'model_bundle_id':selected.bundle_id,'calibration_status':'fitted' if selected.calibration else 'uncalibrated'}

    @app.get('/api/readiness')
    def readiness():
        s=getattr(app.state,'inference_service',None);ready=bool(s and s.ready)
        return JSONResponse({'status':'ready' if ready else 'not_ready','ready':ready,'device':selected.device_info},status_code=200 if ready else 503)

    async def run(raw,filename,conf_threshold,mask_alpha):
        if not raw: raise HTTPException(400,'Image data is empty.')
        if len(raw)>MAX_UPLOAD_BYTES: raise HTTPException(413,'Image exceeds the 25 MB upload limit.')
        try:
            result=await service().predict(raw,filename=filename,conf_threshold=conf_threshold,mask_alpha=mask_alpha,return_visualizations=True,include_composite_base64=False)
            if not isinstance(selected, BoneFractureInferenceEngine):
                result['filename']=filename
            else:
                result=Assessment.model_validate(result).model_dump()
                result['filename']=filename
            result['record_id']=app.state.history.create(raw,filename,result)
            # Raw predictions are retained by CLI evaluation, not sent as duplicate API payloads.
            result.pop('raw_detections',None)
            result.pop('candidate_detections',None)
            return JSONResponse(result)
        except AnalysisError as e: raise HTTPException(e.status_code,str(e)) from e
        except QueueFullError as e: raise HTTPException(429,str(e),headers={'Retry-After':'5'}) from e
        except RequestTimeoutError as e: raise HTTPException(504,str(e)) from e
        except ValueError as e: raise HTTPException(400,str(e)) from e
        except Exception as e:
            logger.exception('Analysis failed')
            raise HTTPException(500,'The analysis could not be completed.') from e

    @app.post('/api/analyze')
    async def analyze(file:UploadFile=File(...),conf_threshold:float=Query(.25,ge=.01,le=1.,deprecated=True),mask_alpha:float=Query(.45,ge=0.,le=1.)):
        raw=await file.read(MAX_UPLOAD_BYTES+1)
        return await run(raw,file.filename or 'upload.dcm',conf_threshold,mask_alpha)

    @app.post('/api/analyze-base64')
    async def analyze_base64(request:Request):
        # Bound the JSON body before parsing its base64 string.
        chunks=[];size=0;limit=4*((MAX_UPLOAD_BYTES+2)//3)+8192
        async for chunk in request.stream():
            size+=len(chunk)
            if size>limit: raise HTTPException(413,'Encoded image exceeds the upload limit.')
            chunks.append(chunk)
        try: payload=AnalyzeBase64Request.model_validate_json(b''.join(chunks))
        except Exception as e: raise HTTPException(400,'Invalid image JSON payload.') from e
        data=payload.image_base64
        if ',' in data:
            prefix,data=data.split(',',1)
            if not re.fullmatch(r'data:(?:image/(?:png|jpeg|dicom)|application/dicom);base64',prefix,re.IGNORECASE):
                raise HTTPException(400,'Invalid base64 data URI header.')
        try: raw=base64.b64decode(data,validate=True)
        except (binascii.Error,ValueError) as e: raise HTTPException(400,'Invalid base64 image payload.') from e
        return await run(raw,payload.filename,payload.conf_threshold,payload.mask_alpha)

    @app.get('/api/samples')
    @app.get('/api/examples')
    def samples():
        root=PROJECT_ROOT/'samples'
        return [{'id':p.name,'filename':p.name,'url':'/samples/'+p.name} for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.dcm')] if root.exists() else []
    app.include_router(research_router_proxy(app,run))
    app.add_middleware(BodyLimitMiddleware,limit=4*((MAX_UPLOAD_BYTES+2)//3)+8192)
    if (PROJECT_ROOT/'samples').exists(): app.mount('/samples',StaticFiles(directory=str(PROJECT_ROOT/'samples')),name='samples')
    app.mount('/',StaticFiles(directory=str(PROJECT_ROOT/'frontend'),html=True),name='frontend')
    return app

def research_router_proxy(app, run):
    class StoreProxy:
        def __getattr__(self,name):
            return getattr(app.state.history,name)
    return research_router(StoreProxy(),run)

app=create_app()
