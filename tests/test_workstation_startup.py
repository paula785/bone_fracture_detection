"""Full-start sequencing without importing GPU libraries or starting a backend."""
import json
import os
import subprocess
import sys
from pathlib import Path
import pytest
import start_workstation as startup


def test_import_does_not_load_models():
    result = subprocess.run([sys.executable, '-s', '-c', "import start_workstation,sys; assert 'torch' not in sys.modules; assert 'backend.app' not in sys.modules"], capture_output=True, text=True, cwd=startup.ROOT)
    assert result.returncode == 0, result.stderr


def test_pacs_precedes_backend(monkeypatch):
    events=[]
    monkeypatch.setattr(startup,'ensure_pacs',lambda:events.append('pacs'))
    monkeypatch.setattr(startup,'start_backend',lambda:events.append('backend') or 0)
    assert startup.main()==0
    assert events==['pacs','backend']


def test_pacs_failure_never_starts_models(monkeypatch):
    def failed():raise startup.StartupError('Docker missing')
    monkeypatch.setattr(startup,'ensure_pacs',failed)
    monkeypatch.setattr(startup,'start_backend',lambda:pytest.fail('Backend must stay stopped'))
    assert startup.main()==1


def test_pacs_only_keeps_backend_stopped(monkeypatch):
    monkeypatch.setattr(startup,'ensure_pacs',lambda:None)
    monkeypatch.setattr(startup,'start_backend',lambda:pytest.fail('Backend must stay stopped'))
    assert startup.main(pacs_only=True)==0


def test_running_docker_is_reused(monkeypatch):
    monkeypatch.setattr(startup,'docker_ready',lambda:True)
    monkeypatch.setattr(startup,'launch_docker_desktop',lambda:pytest.fail('Desktop already running'))
    monkeypatch.setattr(startup,'docker_command',lambda *a,**kw:subprocess.CompletedProcess(a,0,'Compose version',''))
    startup.ensure_docker()


def test_stopped_docker_is_started_then_waited_for(monkeypatch):
    states=iter([False,False,True]);events=[]
    monkeypatch.setattr(startup,'docker_ready',lambda:next(states))
    monkeypatch.setattr(startup,'launch_docker_desktop',lambda:events.append('desktop'))
    monkeypatch.setattr(startup.time,'sleep',lambda _:None)
    monkeypatch.setattr(startup,'docker_command',lambda *a,**kw:subprocess.CompletedProcess(a,0,'Compose version',''))
    startup.ensure_docker()
    assert events==['desktop']


def test_partial_config_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(startup,'ROOT',tmp_path)
    (tmp_path/'.env').write_text('preserve-existing-file')
    with pytest.raises(startup.StartupError,match='incomplete'):startup.ensure_configuration()
    assert (tmp_path/'.env').read_text()=='preserve-existing-file'


def test_new_config_created_once(tmp_path,monkeypatch):
    monkeypatch.setattr(startup,'ROOT',tmp_path)
    for key in ('BONESCAN_PACS_URL','BONESCAN_PACS_USER','BONESCAN_PACS_PASSWORD'):
        monkeypatch.delenv(key,raising=False)
    startup.ensure_configuration()
    original=(tmp_path/'.env').read_bytes()
    startup.ensure_configuration()
    assert (tmp_path/'.env').read_bytes()==original
    config=json.loads((tmp_path/'infra/orthanc.json').read_text())
    assert config['RegisteredUsers']['bonescan']==os.environ['BONESCAN_PACS_PASSWORD']


def test_batch_runs_complete_launcher():
    batch=(startup.ROOT/'START_BONESCAN.bat').read_text()
    assert '"%PY_EXE%" -s start_workstation.py' in batch


def test_paused_docker_reports_resume_action(monkeypatch):
    monkeypatch.setattr(startup,'docker_command',lambda *a,**kw:subprocess.CompletedProcess(a,0,'\n','Docker Desktop is manually paused.'))
    with pytest.raises(startup.StartupError,match='Resume it'):startup.docker_ready()


def test_empty_docker_info_is_not_a_windows_engine(monkeypatch):
    monkeypatch.setattr(startup,'docker_command',lambda *a,**kw:subprocess.CompletedProcess(a,0,'\n','Engine unavailable'))
    assert not startup.docker_ready()


def test_windows_container_engine_reports_switch_action(monkeypatch):
    monkeypatch.setattr(startup,'docker_command',lambda *a,**kw:subprocess.CompletedProcess(a,0,'windows\n',''))
    with pytest.raises(startup.StartupError,match='Switch Docker Desktop'):startup.docker_ready()
