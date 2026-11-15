"""Small persistent SQLite task queue shared by the local HTTP services."""
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid
import socket
import errno


class TaskQueue:
    def __init__(self, path, handler, workers=1, telemetry_provider=None):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.handler=handler
        self.telemetry_provider=telemetry_provider
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('''CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload BLOB,
                status TEXT NOT NULL, result TEXT, error TEXT,
                created REAL NOT NULL, updated REAL NOT NULL)''')
            columns={row[1] for row in db.execute('PRAGMA table_info(tasks)')}
            if 'duration' not in columns:db.execute('ALTER TABLE tasks ADD COLUMN duration REAL')
            if 'worker_id' not in columns:db.execute('ALTER TABLE tasks ADD COLUMN worker_id TEXT')
            db.execute('''CREATE TABLE IF NOT EXISTS workers (
                id TEXT PRIMARY KEY, role TEXT NOT NULL, status TEXT NOT NULL,
                current_task TEXT, started REAL NOT NULL, heartbeat REAL NOT NULL,
                device TEXT NOT NULL DEFAULT 'n/a')''')
            worker_columns={row[1] for row in db.execute('PRAGMA table_info(workers)')}
            if 'device' not in worker_columns:db.execute("ALTER TABLE workers ADD COLUMN device TEXT NOT NULL DEFAULT 'n/a'")
            if 'host' not in worker_columns:db.execute("ALTER TABLE workers ADD COLUMN host TEXT NOT NULL DEFAULT 'unknown'")
            if 'pid' not in worker_columns:db.execute('ALTER TABLE workers ADD COLUMN pid INTEGER NOT NULL DEFAULT 0')
            if 'telemetry' not in worker_columns:db.execute('ALTER TABLE workers ADD COLUMN telemetry TEXT')
        self.threads=[]
        for i in range(workers):
            thread=threading.Thread(target=self.worker,name='task-worker-%d'%i,daemon=True);thread.start();self.threads.append(thread)

    def connect(self):
        db=sqlite3.connect(str(self.path),timeout=30)
        db.execute('PRAGMA busy_timeout=30000')
        return db

    def submit(self,kind,payload):
        task_id=uuid.uuid4().hex;now=time.time()
        with self.connect() as db:db.execute('INSERT INTO tasks (id,kind,payload,status,result,error,created,updated) VALUES (?,?,?,\'queued\',NULL,NULL,?,?)',(task_id,kind,sqlite3.Binary(payload),now,now))
        return task_id

    def get(self,task_id):
        with self.connect() as db:row=db.execute('SELECT id,kind,status,result,error,created,updated,duration,worker_id FROM tasks WHERE id=?',(task_id,)).fetchone()
        if row is None:return None
        return dict(id=row[0],kind=row[1],status=row[2],result=json.loads(row[3]) if row[3] else None,
                    error=row[4],created_at=row[5],updated_at=row[6],duration_seconds=row[7],worker_id=row[8])

    def metrics(self,include_workers=False):
        now=time.time()
        with self.connect() as db:
            counts={row[0]:row[1] for row in db.execute('SELECT status,COUNT(*) FROM tasks GROUP BY status')}
            samples=db.execute("SELECT duration FROM tasks WHERE status='completed' AND duration IS NOT NULL ORDER BY updated DESC LIMIT 100").fetchall()
            recent=db.execute("SELECT COUNT(*) FROM tasks WHERE status='completed' AND updated>=?",(now-3600,)).fetchone()[0]
            oldest=db.execute("SELECT MIN(created) FROM tasks WHERE status='queued'").fetchone()[0]
        durations=sorted(float(row[0]) for row in samples)
        result=dict(queue='sqlite',counts={k:int(counts.get(k,0)) for k in ['queued','running','completed','failed']},
                    completed_last_hour=int(recent),throughput_tasks_per_second=int(recent)/3600,
                    queued_oldest_seconds=max(0,now-oldest) if oldest is not None else 0,
                    recent_sample_size=len(durations),
                    mean_duration_seconds=sum(durations)/len(durations) if durations else None,
                    p50_duration_seconds=durations[len(durations)//2] if durations else None,
                    p95_duration_seconds=durations[min(len(durations)-1,int(len(durations)*.95))] if durations else None)
        if include_workers:
            with self.connect() as db:
                rows=db.execute('SELECT id,status,current_task,device,host,pid,heartbeat,telemetry FROM workers WHERE heartbeat>=? AND role=? ORDER BY host,pid',(now-15,self.path.stem)).fetchall()
            result['workers']=[dict(id=r[0],status=r[1],current_task=r[2],device=r[3],host=r[4],pid=r[5],
                heartbeat=r[6],telemetry=json.loads(r[7]) if r[7] else None) for r in rows]
            result['worker_processes_live']=len(rows)
        return result

    def worker(self):
        worker_id='%s:%s:%s'%(socket.gethostname(),os.getpid(),uuid.uuid4().hex[:8])
        role=self.path.stem
        device=os.environ.get('SSCD_DEVICE','n/a')
        telemetry=None
        if self.telemetry_provider:
            try:telemetry=json.dumps(self.telemetry_provider(),separators=(',',':'))
            except Exception as exc:print('worker telemetry error',repr(exc),flush=True)
        now=time.time()
        with self.connect() as db:
            old=db.execute('SELECT id,heartbeat FROM workers').fetchall()
            dead=[]
            for old_id,heartbeat in old:
                try:host,pid,_=old_id.rsplit(':',2);pid=int(pid)
                except Exception:continue
                if host==socket.gethostname():
                    try:os.kill(pid,0)
                    except OSError as exc:
                        if exc.errno==errno.ESRCH:dead.append(old_id)
                elif now-heartbeat>30:dead.append(old_id)
            if dead:
                marks=','.join('?' for _ in dead)
                db.execute("UPDATE tasks SET status='queued',worker_id=NULL,updated=? WHERE status='running' AND worker_id IN (%s)"%marks,[now]+dead)
                db.execute('DELETE FROM workers WHERE id IN (%s)'%marks,dead)
        with self.connect() as db:db.execute('INSERT OR REPLACE INTO workers (id,role,status,current_task,started,heartbeat,device,host,pid,telemetry) VALUES (?,?,\'idle\',NULL,?,?,?,?,?,?)',(worker_id,role,now,now,device,socket.gethostname(),os.getpid(),telemetry))
        last_heartbeat=0
        while True:
            task=None
            try:
                if time.time()-last_heartbeat>=5:
                    if self.telemetry_provider:
                        try:telemetry=json.dumps(self.telemetry_provider(),separators=(',',':'))
                        except Exception as exc:print('worker telemetry error',repr(exc),flush=True)
                    with self.connect() as db:db.execute('UPDATE workers SET heartbeat=?,telemetry=? WHERE id=?',(time.time(),telemetry,worker_id))
                    last_heartbeat=time.time()
                with self.connect() as db:
                    db.execute('BEGIN IMMEDIATE')
                    row=db.execute("SELECT id,kind,payload FROM tasks WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                    if row:
                        db.execute("UPDATE tasks SET status='running',updated=?,worker_id=? WHERE id=? AND status='queued'",(time.time(),worker_id,row[0]))
                        task=row
                if task is None:time.sleep(.5);continue
                task_id,kind,payload=task
                with self.connect() as db:db.execute("UPDATE workers SET status='busy',current_task=?,heartbeat=? WHERE id=?",(task_id,time.time(),worker_id))
                started=time.perf_counter()
                try:
                    result=self.handler(kind,bytes(payload))
                    elapsed=time.perf_counter()-started
                    with self.connect() as db:db.execute("UPDATE tasks SET status='completed',payload=NULL,result=?,error=NULL,updated=?,duration=? WHERE id=?",
                        (json.dumps(result,ensure_ascii=False),time.time(),elapsed,task_id))
                    with self.connect() as db:db.execute("UPDATE workers SET status='idle',current_task=NULL,heartbeat=? WHERE id=?",(time.time(),worker_id))
                except Exception as exc:
                    print('task failed',task_id,repr(exc),flush=True)
                    elapsed=time.perf_counter()-started
                    with self.connect() as db:db.execute("UPDATE tasks SET status='failed',payload=NULL,error=?,updated=?,duration=? WHERE id=?",
                        (repr(exc),time.time(),elapsed,task_id))
                    with self.connect() as db:db.execute("UPDATE workers SET status='idle',current_task=NULL,heartbeat=? WHERE id=?",(time.time(),worker_id))
            except Exception as exc:
                print('queue worker error',repr(exc),flush=True);time.sleep(1)
