"""SSCD TorchScript image-to-vector service."""
import io
import os
import json
import hashlib
import time
from urllib.parse import urlsplit,parse_qs
from pathlib import Path

from common import JsonHandler, send_json, serve, read_json
from task_queue import TaskQueue

QUEUE_NAME=os.environ.get('FEATURE_QUEUE_NAME','features')
MODEL_PATH=Path(os.environ.get('SSCD_MODEL',Path(__file__).resolve().parents[1]/'sscd_disc_mixup.torchscript.pt'))
MODEL_ID=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()+'/exif-white-firstframe-short288-imagenet-v1'
from feature_cache import FeatureCache
FEATURE_CACHE=FeatureCache()


class Handler(JsonHandler):
    queue = None


    def do_GET(self):
        if self.path == '/health':
            device=os.environ.get('SSCD_DEVICE','auto')
            value=dict(status='ok',model=os.environ.get('SSCD_MODEL','sscd_disc_mixup.torchscript.pt'),model_id=MODEL_ID,device=device,
                       dimension=512,role='queue_api',queue_metrics=self.queue.metrics(include_workers=True),
                       configured_workers=int(os.environ.get('FEATURE_WORKERS','1')),
                       configured_devices=[x.strip() for x in os.environ.get('FEATURE_WORKER_DEVICES','0').split(',') if x.strip()])
            send_json(self, 200, value)
            return
        path=urlsplit(self.path);parts=path.path.strip('/').split('/')
        if len(parts)>=3 and parts[:2]==['v1','jobs']:
            task_id=parts[2];wait=len(parts)==4 and parts[3]=='wait'
            deadline=time.monotonic()+min(900,max(1,int(parse_qs(path.query).get('timeout',['900'])[0]))) if wait else 0
            while True:
                job=self.queue.get(task_id)
                if job is None:return self.fail(404,'job not found')
                if not wait or job['status'] in ('completed','failed') or time.monotonic()>=deadline:
                    return send_json(self,200,job)
                time.sleep(.1)
        if self.path == '/v1/metrics':
            return send_json(self,200,dict(role='queue_api',configured_workers=int(os.environ.get('FEATURE_WORKERS','1')),
                                           configured_devices=[x.strip() for x in os.environ.get('FEATURE_WORKER_DEVICES','0').split(',') if x.strip()],
                                           queue=self.queue.metrics(include_workers=True)))
        self.fail(404, 'not found')

    def do_POST(self):
        try:
            if self.path == '/v1/features/lookup':
                value=read_json(self,max_bytes=4096);image_id=value.get('id');model_id=value.get('model_id') or MODEL_ID
                if not isinstance(image_id,str) or len(image_id)!=64 or any(c not in '0123456789abcdef' for c in image_id):return self.fail(400,'invalid image id')
                vector=FEATURE_CACHE.get(image_id,model_id)
                send_json(self,200,{'vector':vector,'model_id':model_id,'cache_hit':vector is not None});return
            if self.path == '/v1/features/lookup/batch':
                value=read_json(self,max_bytes=128*1024);items=value.get('items',[]);model_id=value.get('model_id') or MODEL_ID
                if not items or len(items)>128:return self.fail(400,'items must contain 1 to 128 image IDs')
                ids=[item['id'] for item in items]
                vectors=FEATURE_CACHE.get_many(ids,model_id)
                send_json(self,200,{'model_id':model_id,'items':vectors});return
            if self.path == '/v1/features/delete':
                value=read_json(self,max_bytes=4096);image_id=value.get('id')
                if not isinstance(image_id,str) or len(image_id)!=64 or any(c not in '0123456789abcdef' for c in image_id):return self.fail(400,'invalid image id')
                removed=FEATURE_CACHE.delete_image(image_id)
                send_json(self,200,{'id':image_id,'removed_feature_records':removed});return
            if self.path == '/v1/features/delete/batch':
                value=read_json(self,max_bytes=128*1024);ids=value.get('ids',[])
                if not ids or len(ids)>1000 or any(not isinstance(i,str) or len(i)!=64 or any(c not in '0123456789abcdef' for c in i) for i in ids):return self.fail(400,'ids must contain 1 to 1000 SHA256 values')
                removed=FEATURE_CACHE.delete_images(ids)
                send_json(self,200,{'removed_feature_records':removed,'images':len(ids)});return
            if self.path == '/v1/jobs/batch':
                value=read_json(self,max_bytes=128*1024);items=value.get('items',[])
                if not items or len(items)>128:return self.fail(400,'items must contain 1 to 128 objects')
                for item in items:
                    key=item.get('key');image_id=item.get('id')
                    if not isinstance(key,str) or not (key.startswith('originals/') or key.startswith('queries/')):return self.fail(400,'invalid object key')
                    if not isinstance(image_id,str) or len(image_id)!=64:return self.fail(400,'invalid image id')
                task_id=self.queue.submit('embedding_batch',json.dumps({'items':items}).encode())
                send_json(self,202,{'job_id':task_id,'status':'queued'});return
            if self.path != '/v1/jobs': return self.fail(404, 'not found')
            value=read_json(self, max_bytes=4096)
            key=value.get('key')
            if not isinstance(key,str) or not (key.startswith('originals/') or key.startswith('queries/')):
                raise ValueError('invalid object key')
            job_id=self.queue.submit('embedding',json.dumps({'key':key,'id':value.get('id')}).encode())
            send_json(self, 202, {'job_id':job_id,'status':'queued'})
        except Exception as exc: self.fail(400, exc)


def run_task(kind,payload):
    raise RuntimeError('Feature inference runs only in feature_worker.py; API process must not own workers')


if __name__ == '__main__':
    Handler.queue=TaskQueue(QUEUE_NAME,run_task,workers=0)
    serve(Handler, os.environ.get('FEATURE_PORT', '8101'), os.environ.get('FEATURE_HOST', '0.0.0.0'))
