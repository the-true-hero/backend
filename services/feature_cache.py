"""Redis-backed, model-scoped SSCD feature cache."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
import time
import uuid

import redis


class FeatureCache:
    def __init__(self):
        self.client=redis.Redis.from_url(os.environ['REDIS_URL'],decode_responses=True,
                                        socket_connect_timeout=5,socket_timeout=30,
                                        health_check_interval=30)
        self.client.ping()
        self.prefix='sscd:feature:'

    def _model_key(self,model_id):return hashlib.sha256(model_id.encode()).hexdigest()
    def _key(self,image_id,model_id):return self.prefix+self._model_key(model_id)+':'+image_id
    def get(self,image_id,model_id):
        raw=self.client.get(self._key(image_id,model_id))
        return json.loads(raw) if raw else None
    def get_many(self,image_ids,model_id):
        result={}
        for start in range(0,len(image_ids),800):
            group=image_ids[start:start+800];values=self.client.mget([self._key(i,model_id) for i in group])
            result.update({i:json.loads(v) for i,v in zip(group,values) if v is not None})
        return result
    def put(self,image_id,model_id,vector):
        if len(vector)!=512 or not all(math.isfinite(x) for x in vector):raise ValueError('invalid embedding')
        self.client.set(self._key(image_id,model_id),json.dumps(vector,separators=(',',':')))
        self.client.sadd(self.prefix+'models:'+image_id,self._model_key(model_id))
    def delete_image(self,image_id):return self.delete_images([image_id])
    def delete_images(self,image_ids):
        removed=0;keys=[]
        for image_id in image_ids:
            model_keys=self.client.smembers(self.prefix+'models:'+image_id)
            removed+=len(model_keys)
            keys.extend(self.prefix+model_key+':'+image_id for model_key in model_keys)
            keys.append(self.prefix+'models:'+image_id)
        for start in range(0,len(keys),1000):self.client.delete(*keys[start:start+1000])
        return removed
    @contextmanager
    def lock(self,image_id,model_id):
        key=self.prefix+'lock:'+self._model_key(model_id)+':'+image_id
        token=uuid.uuid4().hex
        while not self.client.set(key,token,nx=True,px=30*60*1000):time.sleep(.05)
        try:yield
        finally:
            self.client.eval("if redis.call('get',KEYS[1])==ARGV[1] then return redis.call('del',KEYS[1]) else return 0 end",1,key,token)
