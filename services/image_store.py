"""S3-compatible object storage for all online image bytes."""
import os
import re
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

_CLIENT=None
_BUCKET=None

ID = re.compile(r'^[0-9a-f]{64}$')

def client():
    global _CLIENT,_BUCKET
    endpoint = os.environ.get('S3_ENDPOINT_URL')
    bucket = os.environ.get('S3_BUCKET')
    if not endpoint or not bucket:
        raise RuntimeError('S3_ENDPOINT_URL and S3_BUCKET must be configured')
    if _CLIENT is None or _BUCKET!=bucket:
        _CLIENT=boto3.client('s3', endpoint_url=endpoint, region_name=os.environ.get('S3_REGION','us-east-1'),
                             config=Config(s3={'addressing_style':'path'},retries={'max_attempts':3},max_pool_connections=128))
        _BUCKET=bucket
    return _CLIENT,bucket

def key(image_id):
    if not ID.fullmatch(image_id): raise ValueError('invalid image id')
    return 'originals/' + image_id

def put(object_key, data, content_type):
    s3,bucket=client()
    s3.put_object(Bucket=bucket, Key=object_key, Body=data, ContentType=content_type)

def get(object_key):
    s3,bucket=client()
    return s3.get_object(Bucket=bucket, Key=object_key)

def exists(object_key):
    s3,bucket=client()
    try: s3.head_object(Bucket=bucket, Key=object_key); return True
    except ClientError as exc:
        if exc.response['ResponseMetadata']['HTTPStatusCode'] == 404: return False
        raise

def delete(object_key):
    s3,bucket=client()
    s3.delete_object(Bucket=bucket,Key=object_key)

def delete_many(image_ids):
    s3,bucket=client();deleted=0
    for start in range(0,len(image_ids),1000):
        objects=[{'Key':key(image_id)} for image_id in image_ids[start:start+1000]]
        if not objects:continue
        response=s3.delete_objects(Bucket=bucket,Delete={'Objects':objects,'Quiet':True})
        errors=response.get('Errors',[])
        if errors:raise RuntimeError('S3 batch delete failed: '+repr(errors[:3]))
        deleted+=len(objects)
    return deleted
