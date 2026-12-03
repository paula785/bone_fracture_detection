"""Start one local BoneScan instance, or reuse the instance for this workspace.

The port is reserved before importing Uvicorn or loading any model. Competing
launchers cannot initialize duplicate GPU models before discovering a bind error.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from backend.identity import APPLICATION_ID,frontend_build,workspace_id

BASE_DIR=Path(__file__).resolve().parent
# Load only the generated server-side PACS settings, never expose them to the UI.
_env=BASE_DIR/'.env'
if _env.exists():
    for line in _env.read_text().splitlines():
        key,sep,value=line.partition('=')
        if sep and key in ('BONESCAN_PACS_URL','BONESCAN_PACS_USER','BONESCAN_PACS_PASSWORD'):
            os.environ.setdefault(key,value)
HOST='127.0.0.1'
PORT=8000


def read_health(base_url):
    try:
        request=urllib.request.Request(base_url+'/api/health',headers={'Cache-Control':'no-cache'})
        with urllib.request.urlopen(request,timeout=1) as response:
            return json.loads(response.read(65536))
    except (urllib.error.HTTPError,ValueError):return {}
    except (OSError,urllib.error.URLError):return None


def is_bonescan(health):
    if not isinstance(health,dict):return False
    if health.get('application_id')==APPLICATION_ID:return True
    return False


def can_reuse(health):
    return is_bonescan(health) and health.get('workspace_id')==workspace_id(BASE_DIR)


def workstation_url(base_url):
    # A fresh document URL also bypasses HTML cached by an older application build.
    return base_url+'/?ui='+frontend_build(BASE_DIR)


def reserve_listener(host,port):
    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    try:
        if os.name=='nt' and hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        elif os.name!='nt':sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind((host,port))
        sock.listen(128)
        return sock
    except OSError:
        sock.close();raise


def wait_for_existing(base_url,timeout=90):
    deadline=time.monotonic()+timeout
    while True:
        health=read_health(base_url)
        if health is not None:return health
        if time.monotonic()>=deadline:return None
        time.sleep(.25)


def open_when_started(base_url,timeout=90):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        health=read_health(base_url)
        if can_reuse(health) and health.get('process_id')==os.getpid():
            state='Models ready' if health.get('ready') else 'Application online; models unavailable'
            url=workstation_url(base_url)
            print('[OK] '+state+'. Opening '+url,flush=True)
            webbrowser.open(url);return
        time.sleep(.25)
    print('[WARN] Browser launch timed out. Check the server log before opening '+base_url,flush=True)


def serve(sock,host,port):
    import uvicorn
    server=uvicorn.Server(uvicorn.Config('backend.app:app',host=host,port=port,reload=False,log_level='info'))
    server.run(sockets=[sock])


def main(host=HOST,port=PORT,launch_browser=True,busy_timeout=90):
    base_url=f'http://{host}:{port}'
    print('BoneScan AI fracture research workstation',flush=True)
    health=read_health(base_url)
    if health is not None:
        if not can_reuse(health):
            print('[ERROR] The occupied port is not identified as this BoneScan workspace. Stop the existing server before starting this one. No models were loaded.',flush=True)
            return 1
        print('[OK] BoneScan is already running. Reusing '+base_url+'. No additional models loaded.',flush=True)
        if launch_browser:webbrowser.open(workstation_url(base_url))
        return 0
    try:sock=reserve_listener(host,port)
    except OSError as error:
        if error.errno not in (48,98,10048,10013) and getattr(error,'winerror',None) not in (10048,10013):
            print('[ERROR] Cannot reserve '+base_url+': '+str(error),flush=True);return 1
        print('[INFO] Port is reserved. Waiting for an existing instance to finish starting...',flush=True)
        health=wait_for_existing(base_url,busy_timeout)
        if not can_reuse(health):
            print('[ERROR] Port is busy and no matching BoneScan instance became available. No models were loaded.',flush=True)
            return 1
        print('[OK] Reusing existing BoneScan at '+base_url+'. No additional models loaded.',flush=True)
        if launch_browser:webbrowser.open(workstation_url(base_url))
        return 0
    print('[INFO] Port reserved. Starting the model-owning server at '+base_url,flush=True)
    try:
        if launch_browser:threading.Thread(target=open_when_started,args=(base_url,),daemon=True).start()
        serve(sock,host,port)
        return 0
    except KeyboardInterrupt:return 0
    finally:sock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=PORT)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    raise SystemExit(main(port=args.port,launch_browser=not args.no_browser))
