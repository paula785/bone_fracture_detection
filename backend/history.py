"""SQLite migration and opaque source/artifact storage for a local operator."""
import json
import sqlite3
import time
import uuid
import shutil
import threading
from pathlib import Path

class HistoryStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, created REAL NOT NULL, saved INTEGER NOT NULL DEFAULT 0, filename TEXT NOT NULL, result TEXT NOT NULL, export_status TEXT NOT NULL DEFAULT \'not_exported\')')
            db.execute('PRAGMA user_version=1')
        self.cleanup()

    def connect(self):
        db = sqlite3.connect(self.root / 'history.sqlite3', timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def path(self, record_id):
        if len(record_id) != 32 or any(c not in '0123456789abcdef' for c in record_id):
            raise KeyError('Unknown research record')
        return self.root / record_id

    def create(self, raw, filename, result):
        with self.lock:
            self.cleanup()
            record_id = uuid.uuid4().hex
            folder = self.path(record_id)
            folder.mkdir()
            (folder / 'source').write_bytes(raw)
            # Images are stored as artifacts, not inside SQLite.
            stored = dict(result)
            visuals = stored.pop('visualizations', {})
            (folder / 'visualizations.json').write_text(json.dumps(visuals), encoding='utf-8')
            with self.connect() as db:
                db.execute('INSERT INTO records(id,created,filename,result) VALUES(?,?,?,?)', (record_id, time.time(), filename, json.dumps(stored)))
            return record_id

    def get(self, record_id):
        folder = self.path(record_id)
        with self.connect() as db:
            row = db.execute('SELECT * FROM records WHERE id=?', (record_id,)).fetchone()
        if row is None:
            raise KeyError('Research record expired or was deleted')
        result = json.loads(row['result'])
        result['visualizations'] = json.loads((folder / 'visualizations.json').read_text(encoding='utf-8'))
        result['record_id'] = record_id
        return dict(row), result

    def list(self):
        self.cleanup()
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT id,created,filename,export_status FROM records WHERE saved=1 ORDER BY created DESC LIMIT 200')]

    def save(self, record_id):
        self.get(record_id)
        with self.connect() as db:
            db.execute('UPDATE records SET saved=1 WHERE id=?', (record_id,))

    def export_status(self, record_id, status):
        with self.connect() as db:
            db.execute('UPDATE records SET export_status=? WHERE id=?', (status, record_id))

    def delete(self, record_id):
        folder = self.path(record_id)
        with self.lock, self.connect() as db:
            db.execute('DELETE FROM records WHERE id=?', (record_id,))
            if folder.exists():
                shutil.rmtree(folder)

    def cleanup(self):
        with self.lock, self.connect() as db:
            rows = db.execute('SELECT id FROM records WHERE saved=0 AND created<?', (time.time()-3600,)).fetchall()
            for row in rows:
                self.delete(row['id'])
            excess = db.execute('SELECT id FROM records WHERE saved=0 ORDER BY created DESC LIMIT -1 OFFSET 20').fetchall()
            for row in excess:
                self.delete(row['id'])
