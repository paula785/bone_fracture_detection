"""Lightweight application identity, safe to import from the launcher."""
import hashlib
import os
from pathlib import Path

APPLICATION_ID = 'bonescan-ai'
PROJECT_ROOT = Path(__file__).resolve().parents[1]

def workspace_id(root=PROJECT_ROOT):
    return hashlib.sha256(os.path.normcase(str(Path(root).resolve())).encode()).hexdigest()[:16]

def frontend_build(root=PROJECT_ROOT):
    digest=hashlib.sha256()
    for name in ('index.html','styles.css','app.js'):
        digest.update(name.encode());digest.update((Path(root)/'frontend'/name).read_bytes())
    return digest.hexdigest()[:16]
