"""Persist model-specific vectors independently of job retention."""
import fcntl
import hashlib
import json
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path

class FeatureCache:
    def __init__(self, path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS image_features (image_id TEXT, model_id TEXT, vector TEXT NOT NULL, PRIMARY KEY(image_id, model_id))')
    def connect(self): return sqlite3.connect(str(self.path), timeout=60)
    def get(self,image_id,model_id):
        with self.connect() as db:
            row=db.execute('SELECT vector FROM image_features WHERE image_id=? AND model_id=?',(image_id,model_id)).fetchone()
        return json.loads(row[0]) if row else None
    def put(self,image_id,model_id,vector):
        if len(vector)!=512 or not all(math.isfinite(x) for x in vector):raise ValueError('invalid embedding')
        with self.connect() as db:db.execute('INSERT OR REPLACE INTO image_features VALUES (?,?,?)',(image_id,model_id,json.dumps(vector)))
    @contextmanager
    def lock(self,image_id,model_id):
        folder=self.path.parent/'feature_locks';folder.mkdir(exist_ok=True)
        name=hashlib.sha256((model_id+image_id).encode()).hexdigest()
        with (folder/name).open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)
