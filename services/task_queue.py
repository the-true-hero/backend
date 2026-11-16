"""Redis Streams job queue with persistent job results and worker heartbeats."""
import base64
import json
import os
from pathlib import Path
import socket
import threading
import time
import uuid

import redis


class TaskQueue:
    def __init__(self, name, handler, workers=1, telemetry_provider=None):
        # `name` accepts the former queue path for a painless service config migration;
        # only its basename is used and no local database is opened.
        self.name=Path(str(name)).stem
        self.prefix='sscd:'+self.name
        self.stream=self.prefix+':stream'
        self.group='workers'
        self.client=redis.Redis.from_url(os.environ['REDIS_URL'],decode_responses=True,
                                        socket_connect_timeout=5,socket_timeout=30,
                                        health_check_interval=30)
        self.client.ping()
        try:self.client.xgroup_create(self.stream,self.group,id='0-0',mkstream=True)
        except redis.exceptions.ResponseError as exc:
            if 'BUSYGROUP' not in str(exc):raise
        self.handler=handler;self.telemetry_provider=telemetry_provider
        self.threads=[]
        for i in range(workers):
            thread=threading.Thread(target=self.worker,name=f'{self.name}-worker-{i}',daemon=True)
            thread.start();self.threads.append(thread)

    def _task_key(self,task_id):return self.prefix+':job:'+task_id
    def _count(self,status,delta):self.client.hincrby(self.prefix+':counts',status,delta)

    def submit(self,kind,payload):
        task_id=uuid.uuid4().hex;now=time.time();raw=bytes(payload)
        task={'id':task_id,'kind':kind,'status':'queued','result':None,'error':None,
              'created_at':now,'updated_at':now,'duration_seconds':None,'worker_id':None,
              'payload':base64.b64encode(raw).decode('ascii')}
        pipe=self.client.pipeline(transaction=True)
        pipe.hset(self._task_key(task_id),mapping={'data':json.dumps(task,separators=(',',':'))})
        pipe.expire(self._task_key(task_id),30*24*3600)
        pipe.xadd(self.stream,{'id':task_id,'kind':kind,'payload':base64.b64encode(raw).decode('ascii'),'created_at':str(now)})
        pipe.hincrby(self.prefix+':counts','queued',1)
        pipe.execute()
        return task_id

    def get(self,task_id):
        raw=self.client.hget(self._task_key(task_id),'data')
        return json.loads(raw) if raw else None

    def metrics(self,include_workers=False):
        now=time.time();counts=self.client.hgetall(self.prefix+':counts')
        names=['queued','running','completed','failed']
        values={k:int(counts.get(k,0)) for k in names}
        recent=self.client.zrevrange(self.prefix+':recent',0,99,withscores=True)
        durations=sorted(float(member.split('|',1)[1]) for member,_ in recent)
        recent_hour=self.client.zcount(self.prefix+':recent',now-3600,'+inf')
        oldest=self.client.xrange(self.stream,min='-',max='+',count=1)
        queued_age=max(0,now-float(oldest[0][1].get('created_at',now))) if oldest else 0
        result={'queue':'redis-streams','counts':values,
                'completed_last_hour':int(recent_hour),'throughput_tasks_per_second':int(recent_hour)/3600,
                'queued_oldest_seconds':queued_age,'recent_sample_size':len(durations),
                'mean_duration_seconds':sum(durations)/len(durations) if durations else None,
                'p50_duration_seconds':durations[len(durations)//2] if durations else None,
                'p95_duration_seconds':durations[min(len(durations)-1,int(len(durations)*.95))] if durations else None}
        if include_workers:
            rows=self.client.hgetall(self.prefix+':workers');workers=[]
            for raw in rows.values():
                item=json.loads(raw)
                if now-float(item.get('heartbeat',0))<=15:workers.append(item)
            result['workers']=sorted(workers,key=lambda w:(w.get('host',''),w.get('pid',0)))
            result['worker_processes_live']=len(workers)
        return result

    def _set_worker(self,worker_id,role,status,current_task,device,host,pid,started,telemetry):
        data={'id':worker_id,'role':role,'status':status,'current_task':current_task,
              'device':device,'host':host,'pid':pid,'started':started,'heartbeat':time.time(),
              'telemetry':telemetry}
        self.client.hset(self.prefix+':workers',worker_id,json.dumps(data,separators=(',',':')))

    def _finish(self,task_id,status,result,error,duration,worker_id):
        key=self._task_key(task_id);raw=self.client.hget(key,'data')
        if not raw:return
        task=json.loads(raw);old=task['status'];now=time.time()
        task.update(status=status,result=result,error=error,updated_at=now,duration_seconds=duration,
                    worker_id=worker_id);task.pop('payload',None)
        pipe=self.client.pipeline(transaction=True)
        pipe.hset(key,'data',json.dumps(task,separators=(',',':')));pipe.expire(key,30*24*3600)
        if old in ('queued','running'):pipe.hincrby(self.prefix+':counts',old,-1)
        pipe.hincrby(self.prefix+':counts',status,1)
        if status=='completed':pipe.zadd(self.prefix+':recent',{f'{task_id}|{duration}':now})
        pipe.execute()

    def _run_message(self,consumer,message_id,message):
        task_id=message['id'];key=self._task_key(task_id);raw=self.client.hget(key,'data')
        if not raw:
            self.client.xack(self.stream,self.group,message_id);self.client.xdel(self.stream,message_id);return
        task=json.loads(raw);old=task['status'];now=time.time()
        if old=='queued':self._count('queued',-1);self._count('running',1)
        task.update(status='running',updated_at=now,worker_id=consumer)
        self.client.hset(key,'data',json.dumps(task,separators=(',',':')))
        telemetry=self._worker_telemetry()
        self._set_worker(consumer,self.name,'busy',task_id,os.environ.get('SSCD_DEVICE','n/a'),
                         socket.gethostname(),os.getpid(),task.get('created_at'),telemetry)
        heartbeat_stop=threading.Event()
        def heartbeat():
            while not heartbeat_stop.wait(5):
                try:self._set_worker(consumer,self.name,'busy',task_id,os.environ.get('SSCD_DEVICE','n/a'),
                                     socket.gethostname(),os.getpid(),task.get('created_at'),telemetry)
                except Exception as exc:print('redis worker heartbeat error',repr(exc),flush=True)
        heartbeat_thread=threading.Thread(target=heartbeat,daemon=True);heartbeat_thread.start()
        started=time.perf_counter()
        try:
            payload=base64.b64decode(message['payload'])
            result=self.handler(message['kind'],payload)
            duration=time.perf_counter()-started
            self._finish(task_id,'completed',result,None,duration,consumer)
        except Exception as exc:
            duration=time.perf_counter()-started
            print('task failed',task_id,repr(exc),flush=True)
            self._finish(task_id,'failed',None,repr(exc),duration,consumer)
        finally:
            heartbeat_stop.set();heartbeat_thread.join(timeout=1)
            self.client.xack(self.stream,self.group,message_id);self.client.xdel(self.stream,message_id)
            self._set_worker(consumer,self.name,'idle',None,os.environ.get('SSCD_DEVICE','n/a'),
                             socket.gethostname(),os.getpid(),task.get('created_at'),None)

    def worker(self):
        consumer='%s:%s:%s'%(socket.gethostname(),os.getpid(),uuid.uuid4().hex[:8])
        telemetry=self._worker_telemetry()
        self._set_worker(consumer,self.name,'idle',None,os.environ.get('SSCD_DEVICE','n/a'),
                                     socket.gethostname(),os.getpid(),time.time(),self._worker_telemetry())
        last_telemetry=0
        while True:
            try:
                if self.telemetry_provider and time.time()-last_telemetry>=5:
                    try:telemetry=self.telemetry_provider()
                    except Exception as exc:print('worker telemetry error',repr(exc),flush=True)
                    self._set_worker(consumer,self.name,'idle',None,os.environ.get('SSCD_DEVICE','n/a'),
                                     socket.gethostname(),os.getpid(),time.time(),telemetry)
                    last_telemetry=time.time()
                messages=self.client.xreadgroup(self.group,consumer,{self.stream:'>'},count=1,block=1000)
                if messages:
                    for _,entries in messages:
                        for message_id,message in entries:self._run_message(consumer,message_id,message)
                    continue
                # Reclaim jobs abandoned by a worker process after a full deadline.
                reclaimed=self.client.xautoclaim(self.stream,self.group,consumer,3600000,'0-0',count=1)
                for message_id,message in reclaimed[1]:self._run_message(consumer,message_id,message)
            except Exception as exc:
                if not isinstance(exc,redis.exceptions.ConnectionError):
                    print('redis queue worker error',repr(exc),flush=True)
                time.sleep(1)

    def _worker_telemetry(self):
        if not self.telemetry_provider:return None
        try:return self.telemetry_provider()
        except Exception as exc:
            print('worker telemetry error',repr(exc),flush=True);return None
