"""Read-only runtime diagnostics. Run with the environment's Python."""
import hashlib
import importlib
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def inspect():
    checks = {'python': {'version': sys.version, 'supported': sys.version_info[:2] == (3, 10)}, 'free_disk_gib': round(shutil.disk_usage(ROOT).free / 1024**3, 1)}
    for name in ['numpy','torch','onnxruntime','cv2','fastapi','pydicom','transformers','ultralytics','highdicom']:
        try:
            module = importlib.import_module(name)
            checks[name] = {'version': getattr(module, '__version__', 'unknown')}
            if name == 'torch':
                checks[name]['cuda'] = module.cuda.is_available()
            if name == 'onnxruntime':
                checks[name]['providers'] = module.get_available_providers()
            if name == 'pydicom':
                from pydicom.pixels import get_decoder
                checks['decoders'] = {syntax: {'available':get_decoder(syntax).is_available,'plugins':get_decoder(syntax).available_plugins} for syntax in ('1.2.840.10008.1.2.5','1.2.840.10008.1.2.4.70','1.2.840.10008.1.2.4.90')}
        except Exception as exc:
            checks[name] = {'error': str(exc)}
    locked = json.loads((ROOT/'evaluation/active_weights_locked.json').read_text())['weights']
    checks['weights'] = {}
    for rel, expected in locked.items():
        path = ROOT/'backend/models/weights'/rel
        checks['weights'][rel] = path.is_file() and hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == expected if sys.version_info >= (3, 11) else path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected
    with socket.socket() as sock:
        checks['port_8000_occupied'] = sock.connect_ex(('127.0.0.1',8000)) == 0
    try:
        result = subprocess.run(['docker','info','--format','{{.ServerVersion}}'], capture_output=True, text=True, timeout=10)
        checks['docker'] = {'ready': result.returncode == 0, 'detail': (result.stdout or result.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        checks['docker'] = {'ready': False, 'detail': str(exc)}
    return checks

if __name__ == '__main__':
    result = inspect()
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result['python']['supported'] or any(isinstance(v,dict) and 'error' in v for v in result.values()) or not all(result['weights'].values())))
