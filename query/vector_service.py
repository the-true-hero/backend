"""Qdrant-backed SSCD vector indexing and search service."""
import json
import os
import uuid
from pathlib import Path
import time
from urllib.parse import urlsplit,parse_qs
from urllib.error import URLError

from common import JsonHandler, read_json, send_json, proxy_json, serve
from task_queue import TaskQueue

QDRANT = os.environ['QDRANT_URL'].rstrip('/')
COLLECTION = os.environ.get('QDRANT_COLLECTION', 'sscd_images')
DIMENSION = 512


def ensure_collection():
    deadline=time.monotonic()+90;last_error=None
    while time.monotonic()<deadline:
        try:
            status,_=proxy_json(QDRANT+'/collections/'+COLLECTION)
            if status==200:return
            if status==404:
                status,result=proxy_json(QDRANT+'/collections/'+COLLECTION,'PUT',
                    {'vectors':{'size':DIMENSION,'distance':'Cosine'}})
                if status in (200,201):return
                raise RuntimeError('Qdrant collection setup failed: %s'%result)
            raise RuntimeError('Qdrant collection check failed: HTTP %s'%status)
        except URLError as exc:
            last_error=exc;time.sleep(.5)
    raise RuntimeError('Qdrant unavailable during startup: %r'%last_error)


class Handler(JsonHandler):
    queue = None

    def do_GET(self):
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
        if self.path == '/v1/stats':
            status, result = proxy_json(QDRANT + '/collections/' + COLLECTION)
            if status != 200: return self.fail(502, {'qdrant_status': status, 'detail': result})
            data = result.get('result', {})
            return send_json(self, 200, {'collection': COLLECTION,
                'images': int(data.get('points_count') or 0),
                'indexed_vectors': int(data.get('indexed_vectors_count') or 0),
                'optimizer_status': data.get('optimizer_status','unknown'),
                'status': data.get('status', 'unknown')})
        if self.path == '/v1/metrics':
            collection_status,collection=proxy_json(QDRANT+'/collections/'+COLLECTION)
            if collection_status!=200:return self.fail(503,{'qdrant_status':collection_status,'detail':collection})
            info=collection.get('result',{})
            return send_json(self,200,dict(role='vector_queue_api',search_engine='Qdrant',search_device='CPU',
                collection={'name':COLLECTION,'status':info.get('status'),'points':info.get('points_count'),
                            'indexed_vectors':info.get('indexed_vectors_count'),'segments':info.get('segments_count')},
                queue=self.queue.metrics()))
        if self.path != '/health': return self.fail(404, 'not found')
        status, result = proxy_json(QDRANT + '/collections/' + COLLECTION)
        if status != 200: return self.fail(503, {'qdrant_status': status, 'detail': result})
        send_json(self, 200, {'status': 'ok', 'backend': 'qdrant', 'collection': COLLECTION, 'dimension': DIMENSION,
                              'queue_metrics':self.queue.metrics()})

    def do_POST(self):
        try:
            value = read_json(self)
            if self.path == '/v1/features/lookup/batch':
                items=value.get('items',[])
                if not items or len(items)>128:return self.fail(400,'items must contain 1 to 128 image references')
                ids=[item['id'] for item in items];model_id=items[0]['model_id']
                if any(item.get('model_id')!=model_id for item in items):return self.fail(400,'batch model_id must be identical')
                status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points/scroll','POST',
                    {'filter':{'must':[{'key':'model_id','match':{'value':model_id}},
                                       {'key':'sha256','match':{'any':ids}}]},
                     'limit':len(ids),'with_vector':True,'with_payload':True})
                if status!=200:return self.fail(502,result)
                found={p['payload']['sha256']:{'vector':p['vector'],'filename':p['payload'].get('filename')}
                       for p in result.get('result',{}).get('points',[])}
                return send_json(self,200,{'items':found,'model_id':model_id})
            if self.path == '/v1/jobs/batch':
                items=value.get('items',[]);model_id=value.get('model_id')
                if not items or len(items)>128:return self.fail(400,'items must contain 1 to 128 vectors')
                if not isinstance(model_id,str) or any(len(i.get('vector',[]))!=DIMENSION for i in items):return self.fail(400,'model_id and 512-dimensional vectors are required')
                task_id=self.queue.submit('upsert_batch',json.dumps({'items':items,'model_id':model_id}).encode())
                return send_json(self,202,{'job_id':task_id,'status':'queued'})
            if self.path == '/v1/jobs/delete':
                image_id=value.get('id')
                if not isinstance(image_id,str) or len(image_id)!=64 or any(c not in '0123456789abcdef' for c in image_id):return self.fail(400,'invalid image id')
                task_id=self.queue.submit('delete',json.dumps({'id':image_id}).encode())
                return send_json(self,202,{'job_id':task_id,'status':'queued'})
            if self.path == '/v1/jobs/delete/batch':
                ids=value.get('ids',[])
                if not ids or len(ids)>1000 or any(not isinstance(i,str) or len(i)!=64 or any(c not in '0123456789abcdef' for c in i) for i in ids):return self.fail(400,'ids must contain 1 to 1000 SHA256 values')
                task_id=self.queue.submit('delete_batch',json.dumps({'ids':list(dict.fromkeys(ids))}).encode())
                return send_json(self,202,{'job_id':task_id,'status':'queued'})
            if self.path == '/v1/features/lookup':
                image_id=value['id'];model_id=value['model_id']
                point=find_feature(image_id,model_id)
                match=point and point.get('payload',{}).get('model_id')==model_id and point['payload'].get('sha256')==image_id
                return send_json(self,200,{'vector':point['vector'] if match else None,'model_id':model_id})
            if self.path == '/v1/jobs':
                operation=value.get('operation')
                if not isinstance(value.get('model_id'),str) or not value['model_id']:return self.fail(400,'model_id is required')
                if operation=='upsert':
                    image_id=value['id'];vector=value['vector']
                    if len(image_id)!=64 or len(bytes.fromhex(image_id))!=32:return self.fail(400,'id must be a 64-character SHA256')
                    if len(vector)!=DIMENSION:return self.fail(400,'vector must have 512 dimensions')
                elif operation=='search':
                    if len(value['vector'])!=DIMENSION:return self.fail(400,'vector must have 512 dimensions')
                    value['limit']=max(1,min(100,int(value.get('limit',10))))
                else:return self.fail(400,'operation must be upsert or search')
                task_id=self.queue.submit(operation,json.dumps(value).encode())
                return send_json(self,202,{'job_id':task_id,'status':'queued'})
            self.fail(404, 'not found')
        except (KeyError, ValueError, TypeError) as exc: self.fail(400, exc)
        except Exception as exc: self.fail(502, exc)


def find_feature(image_id,model_id):
    status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points/scroll','POST',
        {'filter':{'must':[{'key':'sha256','match':{'value':image_id}},
                           {'key':'model_id','match':{'value':model_id}}]},
         'limit':1,'with_vector':True,'with_payload':True})
    if status!=200:raise RuntimeError('feature lookup failed: %s'%result)
    points=result.get('result',{}).get('points',[])
    return points[0] if points else None


def point_id(image_id,model_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL,model_id+'/'+image_id))


def run_task(kind,payload):
    value=json.loads(payload)
    if kind=='upsert':
        image_id=value['id'];vector=value['vector']
        existing=find_feature(image_id,value['model_id'])
        point={'id':existing['id'] if existing else point_id(image_id,value['model_id']),'vector':vector,
               'payload':{'sha256':image_id,'model_id':value['model_id'],'filename':value.get('filename',image_id)}}
        status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points?wait=true','PUT',{'points':[point]})
        if status not in (200,201):raise RuntimeError('Qdrant upsert failed: %s'%result)
        return {'id':image_id,'indexed':True,'qdrant_write_seconds':result.get('time')}
    if kind=='upsert_batch':
        model_id=value['model_id'];points=[]
        for item in value['items']:
            image_id=item['id']
            points.append({'id':point_id(image_id,model_id),'vector':item['vector'],
                'payload':{'sha256':image_id,'model_id':model_id,'filename':item.get('filename',image_id)}})
        status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points?wait=true','PUT',{'points':points})
        if status not in (200,201):raise RuntimeError('Qdrant batch upsert failed: %s'%result)
        return {'indexed':len(points),'ids':[i['payload']['sha256'] for i in points],
                'qdrant_write_seconds':result.get('time')}
    if kind=='delete':
        image_id=value['id']
        status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points/delete?wait=true','POST',
            {'filter':{'must':[{'key':'sha256','match':{'value':image_id}}]}})
        if status not in (200,201):raise RuntimeError('Qdrant delete failed: %s'%result)
        return {'id':image_id,'deleted':True,'qdrant_delete_seconds':result.get('time')}
    if kind=='delete_batch':
        ids=value['ids']
        status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points/delete?wait=true','POST',
            {'filter':{'must':[{'key':'sha256','match':{'any':ids}}]}})
        if status not in (200,201):raise RuntimeError('Qdrant batch delete failed: %s'%result)
        return {'deleted':len(ids),'qdrant_delete_seconds':result.get('time')}
    if kind=='search':
        status,result=proxy_json(QDRANT+'/collections/'+COLLECTION+'/points/search','POST',
            {'vector':value['vector'],'limit':value['limit'],'with_payload':True,'with_vector':False,
             'filter':{'must':[{'key':'model_id','match':{'value':value['model_id']}}]}})
        if status!=200:raise RuntimeError('Qdrant search failed: %s'%result)
        return {'results':[{'id':p.get('payload',{}).get('sha256'),'filename':p.get('payload',{}).get('filename'),
                            'score':p.get('score')} for p in result.get('result',[])],
                'qdrant_search_seconds':result.get('time')}
    raise ValueError('unsupported task kind')


if __name__ == '__main__':
    ensure_collection()
    Handler.queue=TaskQueue(os.environ.get('VECTOR_QUEUE_NAME','vectors'),run_task,
                            workers=int(os.environ.get('VECTOR_WORKERS','2')))
    serve(Handler, os.environ.get('VECTOR_PORT', '8102'), os.environ.get('VECTOR_HOST', '0.0.0.0'))
