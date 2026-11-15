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
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from botocore.exceptions import ClientError
import image_store

from device_metrics import collect as collect_device_metrics
from task_queue import TaskQueue

ROOT = Path(os.environ.get('PIXIV_BENCH', str(Path.cwd()/'data'))).resolve()
STATE_DIR=Path(os.environ.get('SSCD_STATE_DIR',str(Path.home()/'.local/share/sscd')))
WEB_DIR = Path(__file__).resolve().parents[1] / 'web'
FEATURE = os.environ['FEATURE_URL'].rstrip('/')
VECTOR = os.environ['VECTOR_URL'].rstrip('/')
MAX_UPLOAD = int(os.environ.get('MAX_UPLOAD_BYTES', str(32 * 1024 * 1024)))
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff'}
QUEUE = None


@asynccontextmanager
async def lifespan(_app):
    global QUEUE
    image_store.client()
    QUEUE=TaskQueue(os.environ.get('USER_QUEUE_DB',str(STATE_DIR/'service_queue/user.sqlite3')),
                    run_workflow,workers=int(os.environ.get('USER_WORKERS','4')))
    yield


app = FastAPI(title='SSCD Image Search API', version='1.0.0',lifespan=lifespan)


def request_json(url, value=None, data=None, content_type='application/json'):
    body=data if data is not None else json.dumps(value).encode('utf-8')
    req=Request(url,data=body,method='POST',headers={'Content-Type':content_type})
    with urlopen(req,timeout=120) as response:return json.loads(response.read())


def wait_service_task(base,task_id,timeout=900):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        with urlopen(base+'/v1/jobs/'+task_id,timeout=10) as response:job=json.loads(response.read())
        if job['status']=='completed':return job
        if job['status']=='failed':raise RuntimeError(job.get('error') or '后台任务失败')
        time.sleep(.5)
    raise TimeoutError('后台任务超时：'+task_id)


def run_workflow(kind,payload):
    operation,ext,limit=kind.split(':',2)
    ref=json.loads(payload)
    queued=request_json(FEATURE+'/v1/jobs',value={'key':ref['key'],'id':ref['id']})
    feature_task=wait_service_task(FEATURE,queued['job_id'])
    embedded=feature_task['result']
    image_id=ref['id']
    if operation=='add':
        filename=image_id+ext
        indexed=request_json(VECTOR+'/v1/features/lookup',{'id':image_id,'model_id':embedded['model_id']})
        vector_task={};result={'indexed':True}
        index_reused=indexed.get('vector') is not None
        if not index_reused:
            vector_job=request_json(VECTOR+'/v1/jobs',{'operation':'upsert','id':image_id,
                'filename':filename,'vector':embedded['vector'],'model_id':embedded['model_id']})
            vector_task=wait_service_task(VECTOR,vector_job['job_id'])
            result=vector_task['result']
        return {'id':image_id,'filename':filename,'indexed':result.get('indexed',False),'model_id':embedded['model_id'],'feature_reused':embedded['cache_hit'],'feature_source':embedded['feature_source'],'index_reused':index_reused,'already_present':ref['already_present'],
            'timing':{'feature_worker_seconds':feature_task.get('duration_seconds'),
                      'vector_worker_seconds':vector_task.get('duration_seconds'),
                      'qdrant_write_seconds':result.get('qdrant_write_seconds')}}
    vector_job=request_json(VECTOR+'/v1/jobs',{'operation':'search','vector':embedded['vector'],'model_id':embedded['model_id'],'limit':int(limit)})
    vector_task=wait_service_task(VECTOR,vector_job['job_id'])
    result=vector_task['result']
    result['timing']={'feature_worker_seconds':feature_task.get('duration_seconds'),
                      'vector_worker_seconds':vector_task.get('duration_seconds'),
                      'qdrant_search_seconds':result.get('qdrant_search_seconds')}
    return result


@app.get('/',include_in_schema=False)
def index():
    return FileResponse(WEB_DIR/'index.html',media_type='text/html')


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
    if len(data)>MAX_UPLOAD:raise HTTPException(status_code=413,detail='图片超过32 MiB限制')
    return data,ext


@app.post('/api/add',status_code=202)
async def add_image(image:UploadFile=File(...)):
    data,ext=await read_image(image)
    image_id=hashlib.sha256(data).hexdigest(); key=image_store.key(image_id)
    already_present=await asyncio.to_thread(image_store.exists,key)
    if not already_present: await asyncio.to_thread(image_store.put,key,data,mimetypes.guess_type('x'+ext)[0] or 'application/octet-stream')
    ref=json.dumps({'id':image_id,'key':key,'already_present':already_present}).encode()
    task_id=await asyncio.to_thread(QUEUE.submit,'add:%s:0'%ext,ref)
    return {'job_id':task_id,'status':'queued'}


@app.post('/api/search',status_code=202)
async def search_image(image:UploadFile=File(...),limit:int=Form(10)):
    data,ext=await read_image(image)
    limit=max(1,min(100,limit))
    image_id=hashlib.sha256(data).hexdigest(); key='queries/'+uuid.uuid4().hex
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
