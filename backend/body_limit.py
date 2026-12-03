"""Bound request bodies before Starlette parses multipart uploads."""
from starlette.responses import JSONResponse

class BodyLimitMiddleware:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') not in ('POST', 'PUT', 'PATCH'):
            return await self.app(scope, receive, send)
        if self.active >= 8:
            return await JSONResponse({'detail':'Upload admission is busy.','error':{'code':'busy','message':'Retry shortly.'}},status_code=429)(scope,receive,send)
        self.active += 1
        try:
            await self.bounded(scope,receive,send)
        finally:
            self.active -= 1

    async def bounded(self, scope, receive, send):
        # Buffer bounded bytes before passing any data to a multipart parser.
        chunks, total = [], 0
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            body = message.get('body', b'')
            total += len(body)
            if total > self.limit:
                response = JSONResponse({'detail': 'Request body exceeds upload limit.', 'error': {'code': 'input_too_large', 'message': 'Request body exceeds upload limit.'}}, status_code=413)
                return await response(scope, receive, send)
            chunks.append(body)
            if not message.get('more_body', False):
                break
        replayed = False
        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {'type': 'http.request', 'body': b''.join(chunks), 'more_body': False}
            return await receive()
        await self.app(scope, replay, send)
