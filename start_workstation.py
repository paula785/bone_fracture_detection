"""Start the complete local workstation before importing any GPU models."""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent


class StartupError(RuntimeError):
    pass


def docker_command(*args, timeout=15):
    executable = shutil.which('docker')
    if executable is None:
        raise StartupError('Docker Desktop is not installed or docker.exe is not on PATH. Install Docker Desktop and enable Linux containers.')
    try:
        return subprocess.run([executable, *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=timeout,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.TimeoutExpired as exc:
        raise StartupError('Docker did not respond in time. Check Docker Desktop and retry.') from exc


def docker_ready():
    try:
        result = docker_command('info', '--format', '{{.OSType}}', timeout=5)
    except StartupError:
        if shutil.which('docker') is None:
            raise
        return False
    if 'manually paused' in result.stderr.lower():
        raise StartupError('Docker Desktop is paused. Resume it from the Docker Desktop dashboard or whale menu, then double-click START_BONESCAN.bat again.')
    if result.returncode or not result.stdout.strip():
        return False
    if result.stdout.strip() == 'windows':
        raise StartupError('Docker is using Windows containers. Switch Docker Desktop to Linux containers and retry.')
    return result.stdout.strip() == 'linux'


def launch_docker_desktop():
    if os.name != 'nt':
        raise StartupError('Start your Docker engine, then retry.')
    candidates = [Path(os.environ.get('ProgramFiles', r'C:\Program Files'))/'Docker/Docker/Docker Desktop.exe',
                  Path(os.environ.get('LOCALAPPDATA', ''))/'Programs/Docker/Docker Desktop.exe']
    desktop = next((path for path in candidates if path.is_file()), None)
    if desktop is None:
        raise StartupError('Docker Desktop could not be found. Start it manually, then retry.')
    # Escape a literal PowerShell string; no shell interpolation of the path.
    command = "Start-Process -FilePath '" + str(desktop).replace("'", "''") + "' -WindowStyle Hidden"
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                   check=True, creationflags=subprocess.CREATE_NO_WINDOW)


def ensure_docker(timeout=180):
    if not docker_ready():
        print('[INFO] Starting Docker Desktop in the background...', flush=True)
        launch_docker_desktop()
        deadline = time.monotonic() + timeout
        while not docker_ready():
            if time.monotonic() >= deadline:
                raise StartupError('Docker Desktop is not ready after three minutes. Complete any Docker setup prompts and retry.')
            print('[INFO] Waiting for the Docker engine...', flush=True)
            time.sleep(3)
    result = docker_command('compose', 'version')
    if result.returncode:
        raise StartupError('Docker Compose is unavailable. Update Docker Desktop and retry.')


def ensure_configuration():
    config, env = ROOT/'infra/orthanc.json', ROOT/'.env'
    if config.exists() != env.exists():
        raise StartupError('PACS configuration is incomplete: both .env and infra/orthanc.json are required. Restore the missing file before retrying; existing credentials were preserved.')
    if not config.exists():
        from setup_pacs import configure
        configure(ROOT)
    for line in env.read_text(encoding='utf-8').splitlines():
        key, separator, value = line.partition('=')
        if separator and key in ('BONESCAN_PACS_URL', 'BONESCAN_PACS_USER', 'BONESCAN_PACS_PASSWORD'):
            os.environ.setdefault(key, value)


def pacs_ready():
    password = os.environ.get('BONESCAN_PACS_PASSWORD', '')
    if not password:
        raise StartupError('PACS password is missing from .env. Restore the generated configuration.')
    username = os.environ.get('BONESCAN_PACS_USER', 'bonescan')
    url = os.environ.get('BONESCAN_PACS_URL', 'http://127.0.0.1:8042/dicom-web').rstrip('/')
    token = base64.b64encode(f'{username}:{password}'.encode()).decode()
    request = urllib.request.Request(url+'/studies?limit=1', headers={'Authorization': 'Basic '+token, 'Accept': 'application/dicom+json'})
    try:
        # Local PACS must not be routed through a system HTTP proxy.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3) as response:
            return isinstance(json.loads(response.read(1024*1024)), list)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise StartupError('PACS rejected the configured credentials. Check .env against infra/orthanc.json.') from exc
        return False
    except (OSError, ValueError):
        return False


def ensure_pacs(timeout=90):
    ensure_docker()
    ensure_configuration()
    print('[INFO] Starting or reusing the local Orthanc PACS...', flush=True)
    # Stream Docker's pull progress without capturing configuration or secrets.
    executable = shutil.which('docker')
    result = subprocess.run([executable, 'compose', '-f', str(ROOT/'infra/compose.yaml'), 'up', '-d'], cwd=ROOT)
    if result.returncode:
        raise StartupError('Orthanc could not start. Check Docker Desktop and whether ports 8042/4242 are occupied.')
    deadline = time.monotonic() + timeout
    while not pacs_ready():
        if time.monotonic() >= deadline:
            raise StartupError('Orthanc DICOMweb is not ready. Check Docker container logs and the local PACS configuration.')
        print('[INFO] Waiting for authenticated PACS readiness...', flush=True)
        time.sleep(2)
    print('[OK] Orthanc PACS is ready.', flush=True)


def start_backend():
    from run_server import main
    return main()


def main(pacs_only=False):
    try:
        ensure_pacs()
        if pacs_only:
            print('[OK] PACS-only check complete. Backend and GPU models were not started.', flush=True)
            return 0
        print('[INFO] Starting or reopening BoneScan...', flush=True)
        return start_backend()
    except (StartupError, OSError, subprocess.SubprocessError) as exc:
        print('[ERROR] '+str(exc), flush=True)
        return 1
    except KeyboardInterrupt:
        print('\n[INFO] Startup cancelled. Orthanc may remain running.', flush=True)
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pacs-only', action='store_true', help='Start/check PACS without starting the backend or using the GPU')
    args = parser.parse_args()
    raise SystemExit(main(pacs_only=args.pacs_only))
