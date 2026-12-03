"""Local records, source windowing and explicit PACS exchange."""
import asyncio
import os
import json
import threading
from pathlib import Path
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from .history import HistoryStore
from .pacs import PacsClient, uid
from .dicom_view import render_source
from .pipeline.errors import AnalysisError

def research_router(store, analyze):
    router = APIRouter(prefix='/api')
    pacs = PacsClient()
    render_slots = threading.BoundedSemaphore(2)

    @router.get('/history')
    def history():
        return store.list()

    @router.get('/records/{record_id}')
    def get(record_id: str):
        try: return store.get(record_id)[1]
        except KeyError as exc: raise HTTPException(404, str(exc)) from exc

    @router.post('/records/{record_id}/save')
    def save(record_id: str):
        try: store.save(record_id)
        except KeyError as exc: raise HTTPException(404, str(exc)) from exc
        return {'saved': True}

    @router.delete('/records/{record_id}')
    def delete(record_id: str):
        try: store.delete(record_id)
        except KeyError as exc: raise HTTPException(404, str(exc)) from exc
        return {'deleted': True}

    @router.get('/records/{record_id}/preview')
    def preview(record_id: str, center: float | None = None, width: float | None = None):
        if not render_slots.acquire(blocking=False):
            raise HTTPException(429, 'Preview renderer busy. Retry shortly.')
        try:
            store.get(record_id)
            raw = (store.path(record_id)/'source').read_bytes()
            return Response(render_source(raw, center, width), media_type='image/png')
        except KeyError as exc: raise HTTPException(404, str(exc)) from exc
        except (ValueError, AnalysisError) as exc: raise HTTPException(getattr(exc,'status_code',400), str(exc)) from exc
        finally: render_slots.release()

    @router.get('/pacs/status')
    def status():
        try:
            pacs.query('/studies', {'limit': 1})
            return {'ready': True, 'connection_id': 'local'}
        except Exception:
            return {'ready': False, 'connection_id': 'local', 'message': 'Orthanc unavailable or not configured. Check local PACS setup.'}

    @router.get('/pacs/studies')
    def studies(patient_id: str = ''):
        try: return pacs.query('/studies', {'limit': 100, **({'PatientID':patient_id} if patient_id else {})})
        except Exception as exc: raise HTTPException(502,'PACS study search failed. Check connection and credentials.') from exc

    @router.get('/pacs/studies/{study}/series')
    def series(study: str):
        try: return pacs.query(f'/studies/{uid(study)}/series', {'limit': 100})
        except Exception as exc: raise HTTPException(502,'PACS series search failed.') from exc

    @router.get('/pacs/studies/{study}/series/{series_id}/instances')
    def instances(study: str, series_id: str):
        try: return pacs.query(f'/studies/{uid(study)}/series/{uid(series_id)}/instances', {'limit': 200})
        except Exception as exc: raise HTTPException(502,'PACS instance search failed.') from exc

    @router.post('/pacs/studies/{study}/series/{series_id}/instances/{instance}/analyze')
    async def import_instance(study: str, series_id: str, instance: str):
        try: raw = await asyncio.to_thread(pacs.retrieve, study, series_id, instance)
        except Exception as exc: raise HTTPException(502, 'PACS retrieval failed or exceeded limits.') from exc
        return await analyze(raw, instance+'.dcm', .25, .45)

    @router.post('/records/{record_id}/export')
    def export(record_id: str):
        from .dicom_export import build_exports
        try:
            _, result = store.get(record_id)
            store.save(record_id)
            folder = store.path(record_id)
            with store.lock:
                paths, warnings = build_exports(folder, result)
                store.export_status(record_id, 'sending')
                pacs.store([p.read_bytes() for p in paths])
                store.export_status(record_id, 'exported')
            return {'exported': [p.name for p in paths], 'warnings': warnings}
        except KeyError as exc: raise HTTPException(404,str(exc)) from exc
        except ValueError as exc:
            store.export_status(record_id,'failed')
            raise HTTPException(400,str(exc)) from exc
        except Exception as exc:
            store.export_status(record_id,'failed')
            raise HTTPException(502,'DICOM export failed. Saved artifacts can be retried with the same instance UIDs.') from exc

    return router
