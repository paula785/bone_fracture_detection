"""Startup admission, duplicate reuse and frontend cache regression checks."""
import errno
import os
import subprocess
import sys
from pathlib import Path
import pytest
import run_server
from backend.identity import APPLICATION_ID,workspace_id,frontend_build


def matching_health():
    return {'application_id':APPLICATION_ID,'workspace_id':workspace_id(),'ready':True}


def must_not_start(*args,**kwargs):
    pytest.fail('A duplicate or unrelated instance must not initialize another server')


def test_launcher_import_does_not_import_models():
    result=subprocess.run([sys.executable,'-c',"import run_server,sys; assert 'torch' not in sys.modules; assert 'backend.app' not in sys.modules; assert 'uvicorn' not in sys.modules"],capture_output=True,text=True,cwd=run_server.BASE_DIR,timeout=10)
    assert result.returncode==0,result.stderr


def test_running_instance_is_reused_without_reserving_port(monkeypatch):
    opened=[]
    monkeypatch.setattr(run_server,'read_health',lambda url:matching_health())
    monkeypatch.setattr(run_server,'reserve_listener',must_not_start)
    monkeypatch.setattr(run_server,'serve',must_not_start)
    monkeypatch.setattr(run_server.webbrowser,'open',opened.append)
    assert run_server.main()==0
    assert opened==['http://127.0.0.1:8000/?ui='+frontend_build()]


@pytest.mark.parametrize('health',[{'application_id':'another-app'},{'application_id':APPLICATION_ID,'workspace_id':'other-workspace'},{'status':'online','model_bundle_id':'x','models':None},{'application_id':APPLICATION_ID}])
def test_unrelated_or_different_workspace_is_not_reused(monkeypatch,health):
    monkeypatch.setattr(run_server,'read_health',lambda url:health)
    monkeypatch.setattr(run_server,'reserve_listener',must_not_start)
    monkeypatch.setattr(run_server,'serve',must_not_start)
    monkeypatch.setattr(run_server.webbrowser,'open',must_not_start)
    assert run_server.main()==1


def test_reserve_happens_before_serve_and_is_closed(monkeypatch):
    events=[]
    class Reservation:
        def close(self):events.append('close')
    def reserve(host,port):events.append('reserve');return Reservation()
    monkeypatch.setattr(run_server,'read_health',lambda url:None)
    monkeypatch.setattr(run_server,'reserve_listener',reserve)
    monkeypatch.setattr(run_server,'serve',lambda *args:events.append('serve'))
    assert run_server.main(launch_browser=False)==0
    assert events==['reserve','serve','close']


def test_competing_start_waits_instead_of_loading_models(monkeypatch):
    monkeypatch.setattr(run_server,'read_health',lambda url:None)
    monkeypatch.setattr(run_server,'reserve_listener',lambda *a:(_ for _ in ()).throw(OSError(errno.EADDRINUSE,'busy')))
    monkeypatch.setattr(run_server,'wait_for_existing',lambda *a:matching_health())
    monkeypatch.setattr(run_server,'serve',must_not_start)
    assert run_server.main(launch_browser=False)==0


def test_real_port_reservation_rejects_second_bind():
    sock=run_server.reserve_listener('127.0.0.1',0)
    try:
        port=sock.getsockname()[1]
        with pytest.raises(OSError):run_server.reserve_listener('127.0.0.1',port)
    finally:sock.close()


def test_frontend_version_depends_on_content_not_modification_time(tmp_path):
    folder=tmp_path/'frontend';folder.mkdir()
    for name in ('index.html','styles.css','app.js'):(folder/name).write_text('initial')
    original=frontend_build(tmp_path);css=folder/'styles.css';stat=css.stat()
    css.write_text('changed');os.utime(css,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    assert frontend_build(tmp_path)!=original
