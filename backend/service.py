"""One model-owning worker with bounded admission and timeout-safe ownership."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
from .pipeline.errors import ModelUnavailableError

logger=logging.getLogger(__name__)
class QueueFullError(Exception): pass
class RequestTimeoutError(Exception): pass

class InferenceService:
    def __init__(self,engine,timeout=60):
        self.engine=engine;self.timeout=timeout
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="bonescan-inference")
        self.slots=threading.BoundedSemaphore(3)
        self.startup_error=None;self.accepting=False

    async def start(self):
        try: await asyncio.wrap_future(self.executor.submit(self.engine.ensure_loaded))
        except Exception as e:
            self.startup_error=str(e);logger.exception("Model initialization failed")
        self.accepting=True

    @property
    def ready(self): return self.accepting and not self.startup_error and self.engine.ready

    async def predict(self,*args,**kwargs):
        if not self.ready: raise ModelUnavailableError("Required fracture models are unavailable.")
        if not self.slots.acquire(blocking=False): raise QueueFullError("The analysis queue is full. Try again shortly.")
        queued=time.perf_counter()
        def execute():
            queue_ms=(time.perf_counter()-queued)*1000
            result=self.engine.predict(*args,**kwargs)
            result.setdefault('hardware',{})['queue_time_ms']=round(queue_ms,2)
            return result
        try: future=self.executor.submit(execute)
        except Exception:
            self.slots.release();raise
        # Release only when the actual worker completes, even after caller timeout/cancellation.
        future.add_done_callback(lambda _:self.slots.release())
        wrapped=asyncio.wrap_future(future)
        wrapped.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        try: return await asyncio.wait_for(asyncio.shield(wrapped),timeout=self.timeout)
        except asyncio.TimeoutError as e: raise RequestTimeoutError("Analysis timed out. The worker may still be finishing this study.") from e

    async def close(self):
        self.accepting=False
        await asyncio.wrap_future(self.executor.submit(self.engine.shutdown))
        self.executor.shutdown(wait=True)
