"""SSCD TorchScript image-to-vector service."""
import io
import os
import json
from pathlib import Path

from common import JsonHandler, send_json, serve, read_json
from task_queue import TaskQueue

STATE_DIR=os.environ.get('SSCD_STATE_DIR',str(Path.home()/'.local/share/sscd'))
QUEUE_PATH=os.environ.get('FEATURE_QUEUE_DB',str(Path(STATE_DIR)/'service_queue/features.sqlite3'))


class Handler(JsonHandler):
    queue = None

    def do_GET(self):
        if self.path == '/health':
            device=os.environ.get('SSCD_DEVICE','auto')
            value=dict(status='ok',model=os.environ.get('SSCD_MODEL','sscd_disc_mixup.torchscript.pt'),device=device,
                       dimension=512,role='queue_api',queue_metrics=self.queue.metrics(include_workers=True),
                       configured_workers=int(os.environ.get('FEATURE_WORKERS','1')),
                       configured_devices=[x.strip() for x in os.environ.get('FEATURE_WORKER_DEVICES','0').split(',') if x.strip()])
            send_json(self, 200, value)
            return
        if self.path.startswith('/v1/jobs/'):
            job=self.queue.get(self.path.rsplit('/',1)[-1])
            return send_json(self,200,job) if job else self.fail(404,'job not found')
        if self.path == '/v1/metrics':
            return send_json(self,200,dict(role='queue_api',configured_workers=int(os.environ.get('FEATURE_WORKERS','1')),
                                           configured_devices=[x.strip() for x in os.environ.get('FEATURE_WORKER_DEVICES','0').split(',') if x.strip()],
                                           queue=self.queue.metrics(include_workers=True)))
        self.fail(404, 'not found')

    def do_POST(self):
        if self.path != '/v1/jobs': return self.fail(404, 'not found')
        try:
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
    Handler.queue=TaskQueue(QUEUE_PATH,run_task,workers=0)
    serve(Handler, os.environ.get('FEATURE_PORT', '8101'), os.environ.get('FEATURE_HOST', '0.0.0.0'))
