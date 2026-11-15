"""S3-compatible object storage for all online image bytes."""
import os
import re
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ID = re.compile(r'^[0-9a-f]{64}$')

def client():
    endpoint = os.environ.get('S3_ENDPOINT_URL')
    bucket = os.environ.get('S3_BUCKET')
    if not endpoint or not bucket:
        raise RuntimeError('S3_ENDPOINT_URL and S3_BUCKET must be configured')
    return boto3.client('s3', endpoint_url=endpoint, region_name=os.environ.get('S3_REGION', 'us-east-1'),
                        config=Config(s3={'addressing_style':'path'}, retries={'max_attempts': 3})), bucket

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
