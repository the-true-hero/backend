"""Independent SSCD inference worker; multiple processes share one SQLite queue."""
import os
import json
import hashlib
from urllib.request import Request, urlopen
from feature_cache import FeatureCache
import image_store
import threading
from pathlib import Path

from feature_engine import DEVICE, MODEL, MODEL_ID, embedding, embedding_batch
from task_queue import TaskQueue
from device_metrics import collect
from concurrent.futures import ThreadPoolExecutor

QUEUE_NAME=os.environ.get('FEATURE_QUEUE_NAME','features')


def run_task(kind,payload):
    if kind=='embedding_batch':
        items=json.loads(payload)['items'];cache=FeatureCache() 
        ids=[item['id'] for item in items];found=cache.get_many(ids,MODEL_ID)
        missing=[item for item in items if item['id'] not in found]
        def download(item):
            obj=image_store.get(item['key'])
            try:data=obj['Body'].read()
            finally:obj['Body'].close()
            if hashlib.sha256(data).hexdigest()!=item['id']:raise ValueError('image checksum mismatch')
            return item['id'],data
        with ThreadPoolExecutor(max_workers=min(8,max(1,len(missing)))) as pool:
            downloaded=dict(pool.map(download,missing)) if missing else {}
        vectors=embedding_batch([downloaded[item['id']] for item in missing]) if missing else []
        for item,vector in zip(missing,vectors):cache.put(item['id'],MODEL_ID,vector);found[item['id']]=vector
        return {'model_id':MODEL_ID,'items':[{'id':item['id'],'vector':found[item['id']],
            'feature_source':'cache' if item['id'] not in downloaded else 'inference'} for item in items]}
    if kind!='embedding':raise ValueError('unsupported feature task: '+kind)
    ref=json.loads(payload)
    image_id=ref.get('id') or (ref['key'][len('originals/'):] if ref['key'].startswith('originals/') else '')
    if not image_store.ID.fullmatch(image_id):raise ValueError('image SHA256 is required')
    cache=FeatureCache() 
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
    TaskQueue(QUEUE_NAME,run_task,workers=1,telemetry_provider=collect)
    threading.Event().wait()
