"""FastAPI user API; the standalone browser UI lives under web/."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Body
from fastapi.responses import FileResponse, StreamingResponse
from botocore.exceptions import ClientError
import image_store

from device_metrics import collect as collect_device_metrics
from task_queue import TaskQueue

ROOT = Path(os.environ.get('PIXIV_BENCH', str(Path.cwd()/'data'))).resolve()
WEB_FILE = Path(os.environ.get('WEB_FILE',Path(__file__).resolve().parents[1]/'webapp'/'app'/'index.html'))
FEATURE = os.environ['FEATURE_URL'].rstrip('/')
VECTOR = os.environ['VECTOR_URL'].rstrip('/')
MAX_UPLOAD = int(os.environ.get('MAX_UPLOAD_BYTES', str(128 * 1024 * 1024)))
MAX_BATCH_BYTES=int(os.environ.get('MAX_BATCH_BYTES',str(512*1024*1024)))
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff'}
QUEUE = None
FEATURE_MODEL_ID = None


@asynccontextmanager
async def lifespan(_app):
    global QUEUE,FEATURE_MODEL_ID
    image_store.client()
    with urlopen(FEATURE+'/health',timeout=10) as response:FEATURE_MODEL_ID=json.loads(response.read())['model_id']
    QUEUE=TaskQueue(os.environ.get('USER_QUEUE_NAME','user'),
                    run_workflow,workers=int(os.environ.get('USER_WORKERS','4')))
    yield


app = FastAPI(title='SSCD Image Search API', version='1.0.0',lifespan=lifespan)


def request_json(url, value=None, data=None, content_type='application/json'):
    body=data if data is not None else json.dumps(value).encode('utf-8')
    req=Request(url,data=body,method='POST',headers={'Content-Type':content_type})
    with urlopen(req,timeout=120) as response:return json.loads(response.read())


def wait_service_task(base,task_id,timeout=900):
    with urlopen(base+'/v1/jobs/'+task_id+'/wait?timeout='+str(int(timeout)),timeout=timeout+10) as response:
        job=json.loads(response.read())
    if job['status']=='completed':return job
    if job['status']=='failed':raise RuntimeError(job.get('error') or '后台任务失败')
    raise TimeoutError('后台任务超时：'+task_id)


def run_workflow(kind,payload):
    if kind=='add_batch':return run_add_batch(json.loads(payload))
    if kind=='delete_batch':
        ids=json.loads(payload)['ids']
        queued=request_json(VECTOR+'/v1/jobs/delete/batch',{'ids':ids})
        vectors=wait_service_task(VECTOR,queued['job_id'])['result']
        with urlopen(FEATURE+'/v1/features/delete/batch',data=json.dumps({'ids':ids}).encode(),timeout=60) as response:
            features=json.loads(response.read())
        s3_objects=image_store.delete_many(ids)
        return {'deleted_ids':len(ids),'deleted_vector_ids':vectors.get('deleted',0),
                'removed_feature_records':features.get('removed_feature_records',0),'deleted_s3_objects':s3_objects}
    if kind=='delete':
        image_id=json.loads(payload)['id']
        queued=request_json(VECTOR+'/v1/jobs/delete',{'id':image_id})
        vector_job=wait_service_task(VECTOR,queued['job_id'])['result']
        with urlopen(FEATURE+'/v1/features/delete',data=json.dumps({'id':image_id}).encode(),
                     timeout=30) as response:feature_result=json.loads(response.read())
        image_store.delete(image_store.key(image_id))
        return {'id':image_id,'deleted':True,'removed_feature_records':feature_result['removed_feature_records'],
                'vector':vector_job}
    operation,ext,limit=kind.split(':',2)
    ref=json.loads(payload)
    image_id=ref['id']
    model_id=FEATURE_MODEL_ID
    embedded=None;feature_task=None;feature_source='inference';feature_reused=False
    if operation=='add':
        indexed=request_json(VECTOR+'/v1/features/lookup',{'id':image_id,'model_id':model_id})
        if indexed.get('vector') is not None:
            embedded={'vector':indexed['vector'],'model_id':model_id};feature_source='index';feature_reused=True
    if embedded is None:
        cached=request_json(FEATURE+'/v1/features/lookup',{'id':image_id,'model_id':model_id})
        if cached.get('vector') is not None:
            embedded={'vector':cached['vector'],'model_id':model_id};feature_source='cache';feature_reused=True
    if embedded is None:
        queued=request_json(FEATURE+'/v1/jobs',value={'key':ref['key'],'id':image_id})
        feature_task=wait_service_task(FEATURE,queued['job_id'])
        embedded=feature_task['result'];feature_source=embedded.get('feature_source','inference');feature_reused=embedded.get('cache_hit',False)
    if operation=='add':
        filename=image_id+ext
        vector_task={};result={'indexed':True}
        index_reused=feature_source=='index'
        if not index_reused:
            vector_job=request_json(VECTOR+'/v1/jobs',{'operation':'upsert','id':image_id,
                'filename':filename,'vector':embedded['vector'],'model_id':embedded['model_id']})
            vector_task=wait_service_task(VECTOR,vector_job['job_id'])
            result=vector_task['result']
        return {'id':image_id,'filename':filename,'indexed':result.get('indexed',False),'model_id':embedded['model_id'],'feature_reused':feature_reused,'feature_source':feature_source,'index_reused':index_reused,'already_present':ref['already_present'],
            'timing':{'feature_worker_seconds':feature_task.get('duration_seconds') if feature_task else 0,
                      'vector_worker_seconds':vector_task.get('duration_seconds'),
                      'qdrant_write_seconds':result.get('qdrant_write_seconds')}}
    vector_job=request_json(VECTOR+'/v1/jobs',{'operation':'search','vector':embedded['vector'],'model_id':embedded['model_id'],'limit':int(limit)})
    vector_task=wait_service_task(VECTOR,vector_job['job_id'])
    result=vector_task['result']
    result['timing']={'feature_worker_seconds':feature_task.get('duration_seconds') if feature_task else 0,
                      'vector_worker_seconds':vector_task.get('duration_seconds'),
                      'qdrant_search_seconds':result.get('qdrant_search_seconds')}
    return result


def run_add_batch(refs):
    model_id=FEATURE_MODEL_ID
    unique_refs=list({r['id']:r for r in refs}.values())
    indexed=request_json(VECTOR+'/v1/features/lookup/batch',{'items':[{'id':r['id'],'model_id':model_id} for r in unique_refs]})['items']
    needs_feature=[r for r in unique_refs if r['id'] not in indexed]
    cached=request_json(FEATURE+'/v1/features/lookup/batch',{'model_id':model_id,'items':[{'id':r['id']} for r in needs_feature]})['items'] if needs_feature else {}
    needs_inference=[r for r in needs_feature if r['id'] not in cached]
    inferred={}
    if needs_inference:
        job=request_json(FEATURE+'/v1/jobs/batch',{'items':[{'id':r['id'],'key':r['key']} for r in needs_inference]})
        outcome=wait_service_task(FEATURE,job['job_id'])['result']
        inferred={item['id']:item for item in outcome['items']}
    to_upsert=[];results={}
    for ref in refs:
        image_id=ref['id']
        if image_id in indexed:
            results[image_id]=dict(indexed=True,feature_source='index',feature_reused=True,index_reused=True)
            continue
        if image_id in cached:
            vector=cached[image_id];source='cache';reused=True
        else:
            item=inferred[image_id];vector=item['vector'];source=item['feature_source'];reused=source=='cache'
        results[image_id]=dict(feature_source=source,feature_reused=reused,index_reused=False)
        to_upsert.append({'id':image_id,'filename':image_id+ref['ext'],'vector':vector})
    if to_upsert:
        queued=request_json(VECTOR+'/v1/jobs/batch',{'model_id':model_id,'items':to_upsert})
        written=wait_service_task(VECTOR,queued['job_id'])['result']
        for image_id in written['ids']:results[image_id]['indexed']=True
    return {'model_id':model_id,'items':[dict(id=r['id'],model_id=model_id,already_present=r['already_present'],**results[r['id']]) for r in refs]}


@app.get('/',include_in_schema=False)
def index():
    return FileResponse(WEB_FILE,media_type='text/html')


@app.get('/health')
def health():
    return {'status':'ok','framework':'fastapi','feature_service':FEATURE,'vector_service':VECTOR}


@app.get('/api/stats')
def stats():
    try:
        with urlopen(VECTOR+'/v1/stats',timeout=10) as response:return json.loads(response.read())
    except Exception as exc:raise HTTPException(status_code=503,detail=str(exc))


@app.get('/api/device')
async def device():
    return await asyncio.to_thread(collect_device_metrics,str(ROOT))


@app.get('/api/metrics')
async def metrics():
    def collect():
        values={}
        for name,base in [('feature',FEATURE),('vector',VECTOR)]:
            with urlopen(base+'/v1/metrics',timeout=10) as response:values[name]=json.loads(response.read())
        values['user']={'role':'workflow_queue','queue':QUEUE.metrics()}
        values['device']=collect_device_metrics(str(ROOT))
        return values
    try:return await asyncio.to_thread(collect)
    except Exception as exc:raise HTTPException(status_code=503,detail=str(exc))


@app.get('/api/jobs/{job_id}')
def get_job(job_id:str):
    job=QUEUE.get(job_id)
    if job is None:raise HTTPException(status_code=404,detail='job not found')
    return job


async def read_image(image:UploadFile):
    filename=Path(image.filename or 'image.png').name
    ext=Path(filename).suffix.lower()
    if ext not in EXTENSIONS:raise HTTPException(status_code=400,detail='不支持的图片格式')
    data=await image.read(MAX_UPLOAD+1)
    if not data:raise HTTPException(status_code=400,detail='上传图片为空')
    if len(data)>MAX_UPLOAD:raise HTTPException(status_code=413,detail='图片超过上传大小限制')
    return data,ext


@app.post('/api/add',status_code=202)
async def add_image(image:UploadFile=File(...)):
    data,ext=await read_image(image)
    image_id=await asyncio.to_thread(lambda:hashlib.sha256(data).hexdigest()); key=image_store.key(image_id)
    already_present=await asyncio.to_thread(image_store.exists,key)
    if not already_present: await asyncio.to_thread(image_store.put,key,data,mimetypes.guess_type('x'+ext)[0] or 'application/octet-stream')
    ref=json.dumps({'id':image_id,'key':key,'already_present':already_present}).encode()
    task_id=await asyncio.to_thread(QUEUE.submit,'add:%s:0'%ext,ref)
    return {'job_id':task_id,'status':'queued'}


@app.post('/api/add/batch',status_code=202)
async def add_images_batch(images:list[UploadFile]=File(...)):
    if not images or len(images)>128:raise HTTPException(status_code=400,detail='每批需包含1到128张图片')
    parsed=await asyncio.gather(*(read_image(image) for image in images))
    if sum(len(data) for data,_ in parsed)>MAX_BATCH_BYTES:raise HTTPException(status_code=413,detail='批次总大小超过限制')
    async def store_one(pair):
        data,ext=pair;image_id=await asyncio.to_thread(lambda:hashlib.sha256(data).hexdigest());key=image_store.key(image_id)
        already=await asyncio.to_thread(image_store.exists,key)
        if not already:await asyncio.to_thread(image_store.put,key,data,mimetypes.guess_type('image'+ext)[0] or 'application/octet-stream')
        return {'id':image_id,'key':key,'ext':ext,'already_present':already}
    refs=await asyncio.gather(*(store_one(pair) for pair in parsed))
    task_id=await asyncio.to_thread(QUEUE.submit,'add_batch',json.dumps(refs).encode())
    return {'job_id':task_id,'status':'queued','images':len(refs)}


@app.post('/api/delete',status_code=202)
async def delete_image(value:dict=Body(...)):
    image_id=value.get('id') or value.get('image_id')
    if not isinstance(image_id,str) or len(image_id)!=64 or any(c not in '0123456789abcdef' for c in image_id):
        raise HTTPException(status_code=400,detail='invalid image id')
    task_id=await asyncio.to_thread(QUEUE.submit,'delete',json.dumps({'id':image_id}).encode())
    return {'job_id':task_id,'status':'queued'}


@app.post('/api/delete/batch',status_code=202)
async def delete_images_batch(value:dict=Body(...)):
    ids=value.get('ids',[])
    if not isinstance(ids,list) or not ids or len(ids)>1000 or any(not isinstance(i,str) or len(i)!=64 or any(c not in '0123456789abcdef' for c in i) for i in ids):
        raise HTTPException(status_code=400,detail='ids must contain 1 to 1000 SHA256 values')
    ids=list(dict.fromkeys(ids))
    task_id=await asyncio.to_thread(QUEUE.submit,'delete_batch',json.dumps({'ids':ids}).encode())
    return {'job_id':task_id,'status':'queued','images':len(ids)}


@app.post('/api/search',status_code=202)
async def search_image(image:UploadFile=File(...),limit:int=Form(10)):
    data,ext=await read_image(image)
    limit=max(1,min(100,limit))
    image_id=await asyncio.to_thread(lambda:hashlib.sha256(data).hexdigest()); key='queries/'+uuid.uuid4().hex
    await asyncio.to_thread(image_store.put,key,data,mimetypes.guess_type('x'+ext)[0] or 'application/octet-stream')
    ref=json.dumps({'id':image_id,'key':key}).encode()
    task_id=await asyncio.to_thread(QUEUE.submit,'search:%s:%s'%(ext,limit),ref)
    return {'job_id':task_id,'status':'queued'}


@app.get('/image/{image_id}',include_in_schema=False)
def get_image(image_id:str):
    if len(image_id)!=64 or any(char not in '0123456789abcdef' for char in image_id):
        raise HTTPException(status_code=400,detail='invalid image id')
    try: obj=image_store.get(image_store.key(image_id))
    except ClientError as exc:
        if exc.response['ResponseMetadata']['HTTPStatusCode']==404: raise HTTPException(status_code=404,detail='image not found')
        raise HTTPException(status_code=503,detail='image storage unavailable')
    def chunks():
        body=obj['Body']
        try:
            for chunk in iter(lambda:body.read(65536),b''): yield chunk
        finally: body.close()
    return StreamingResponse(chunks(),media_type=obj.get('ContentType','application/octet-stream'))



if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host=os.environ.get('USER_HOST','0.0.0.0'),port=int(os.environ.get('USER_PORT','8100')),workers=1)
