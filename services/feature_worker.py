"""Independent SSCD inference worker; multiple processes share one SQLite queue."""
import os
import json
import hashlib
from urllib.request import Request, urlopen
from feature_cache import FeatureCache
import image_store
import threading
from pathlib import Path

from feature_engine import DEVICE, MODEL, MODEL_ID, embedding
from task_queue import TaskQueue
from device_metrics import collect

STATE_DIR=os.environ.get('SSCD_STATE_DIR',str(Path.home()/'.local/share/sscd'))
QUEUE_PATH=os.environ.get('FEATURE_QUEUE_DB',str(Path(STATE_DIR)/'service_queue/features.sqlite3'))


def run_task(kind,payload):
    if kind!='embedding':raise ValueError('unsupported feature task: '+kind)
    ref=json.loads(payload)
    image_id=ref.get('id') or (ref['key'][len('originals/'):] if ref['key'].startswith('originals/') else '')
    if not image_store.ID.fullmatch(image_id):raise ValueError('image SHA256 is required')
    cache=FeatureCache(os.environ.get('FEATURE_CACHE_DB',str(Path(QUEUE_PATH).with_name('image_features.sqlite3'))))
    with cache.lock(image_id,MODEL_ID):
        vector=cache.get(image_id,MODEL_ID)
        source='cache'
        if vector is None and os.environ.get('VECTOR_URL'):
            body=json.dumps({'id':image_id,'model_id':MODEL_ID}).encode()
            req=Request(os.environ['VECTOR_URL'].rstrip('/')+'/v1/features/lookup',data=body,headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=30) as response:vector=json.loads(response.read()).get('vector')
            source='index'
        hit=vector is not None
        if vector is None:
            obj=image_store.get(ref['key'])
            try:data=obj['Body'].read()
            finally:obj['Body'].close()
            if hashlib.sha256(data).hexdigest()!=image_id:raise ValueError('image checksum mismatch')
            vector=embedding(data);source='inference'
        cache.put(image_id,MODEL_ID,vector)
    return {'dimension':512,'vector':vector,'model_id':MODEL_ID,'cache_hit':hit,'feature_source':source}



if __name__=='__main__':
    print('feature worker ready','model='+str(MODEL),'device='+DEVICE,flush=True)
    TaskQueue(QUEUE_PATH,run_task,workers=1,telemetry_provider=collect)
    threading.Event().wait()
