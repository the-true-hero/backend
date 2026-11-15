"""Qdrant-backed SSCD vector indexing and search service."""
import json
import os
import uuid
from pathlib import Path

from common import JsonHandler, read_json, send_json, proxy_json, serve
from task_queue import TaskQueue

QDRANT = os.environ['QDRANT_URL'].rstrip('/')
COLLECTION = os.environ.get('QDRANT_COLLECTION', 'sscd_images')
DIMENSION = 512
STATE_DIR=os.environ.get('SSCD_STATE_DIR',str(Path.home()/'.local/share/sscd'))


def ensure_collection():
    status, _ = proxy_json(QDRANT + '/collections/' + COLLECTION)
    if status == 200: return
    status, result = proxy_json(QDRANT + '/collections/' + COLLECTION, 'PUT',
                                {'vectors': {'size': DIMENSION, 'distance': 'Cosine'}})
    if status not in (200, 201): raise RuntimeError('Qdrant collection setup failed: %s' % result)


class Handler(JsonHandler):
    queue = None

    def do_GET(self):
        if self.path.startswith('/v1/jobs/'):
            job=self.queue.get(self.path.rsplit('/',1)[-1])
            return send_json(self,200,job) if job else self.fail(404,'job not found')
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
    Handler.queue=TaskQueue(os.environ.get('VECTOR_QUEUE_DB',os.path.join(STATE_DIR,'service_queue/vectors.sqlite3')),run_task,
                            workers=int(os.environ.get('VECTOR_WORKERS','2')))
    serve(Handler, os.environ.get('VECTOR_PORT', '8102'), os.environ.get('VECTOR_HOST', '0.0.0.0'))
