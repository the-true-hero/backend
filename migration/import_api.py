"""Standalone image importer. Only talks to the public user HTTP API."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

EXTENSIONS={'.jpg','.jpeg','.png','.webp','.gif','.bmp','.tif','.tiff'}
MAX_BYTES=32*1024*1024


def json_request(url, data=None, content_type=None, timeout=60):
    headers={'Content-Type':content_type} if content_type else {}
    request=urllib.request.Request(url,data=data,headers=headers)
    try:
        with urllib.request.urlopen(request,timeout=timeout) as response:return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code}: {exc.read(4096).decode(errors="replace")}') from exc


def paths(source, recursive):
    # Scandir streams directory entries and avoids stat calls for non-image files.
    with os.scandir(source) as entries:
        for entry in entries:
            if entry.is_symlink():continue
            if Path(entry.name).suffix.lower() in EXTENSIONS and entry.is_file():yield Path(entry.path)
            elif recursive and entry.is_dir():yield from paths(Path(entry.path),True)


def upload(path, api, task_timeout):
    started=time.monotonic()
    if path.stat().st_size>MAX_BYTES:raise ValueError('image exceeds 32 MiB')
    data=path.read_bytes()
    if not data:raise ValueError('empty image')
    digest=hashlib.sha256(data).hexdigest()
    boundary='sscd-'+uuid.uuid4().hex
    # Fixed filename avoids user filenames breaking multipart headers.
    name='image'+path.suffix.lower()
    head=(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
          f'Content-Type: {mimetypes.guess_type(name)[0] or "application/octet-stream"}\r\n\r\n').encode()
    accepted=json_request(api+'/api/add',head+data+f'\r\n--{boundary}--\r\n'.encode(),
                          'multipart/form-data; boundary='+boundary)
    job_id=accepted['job_id'];deadline=time.monotonic()+task_timeout
    while time.monotonic()<deadline:
        job=json_request(api+'/api/jobs/'+job_id)
        if job['status']=='failed':raise RuntimeError(f'job {job_id}: {job.get("error")}')
        if job['status']=='completed':
            result=job['result']
            if result.get('id')!=digest:raise ValueError('API image ID differs from source SHA256')
            return dict(status='completed',image_id=digest,job_id=job_id,result=result,seconds=time.monotonic()-started)
        time.sleep(.5)
    raise TimeoutError('job timed out: '+job_id)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--api',required=True,help='Public user API base URL')
    parser.add_argument('--output',type=Path,required=True)
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--limit',type=int,default=1000)
    selection.add_argument('--all',action='store_true',help='Import every supported image in source')
    parser.add_argument('--concurrency',type=int,default=4)
    parser.add_argument('--task-timeout',type=float,default=1800)
    parser.add_argument('--recursive',action='store_true')
    args=parser.parse_args()
    if min(args.limit,args.concurrency,args.task_timeout)<=0:parser.error('limits and timeouts must be positive')
    source=args.source.resolve(strict=True)
    if not source.is_dir():parser.error('--source must be a directory')
    if not args.api.startswith(('http://','https://')):parser.error('--api must be an HTTP URL')
    # Every run owns its output: historical databases or migration journals are never read.
    args.output.mkdir(parents=True,exist_ok=False)
    api=args.api.rstrip('/')
    started=time.monotonic();records=[];selected=0
    iterator=iter(paths(source,args.recursive));pending={}
    with (args.output/'results.jsonl').open('w') as output, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        def fill():
            nonlocal selected
            while len(pending)<args.concurrency and (args.all or selected<args.limit):
                try:path=next(iterator)
                except StopIteration:return
                selected+=1;pending[pool.submit(upload,path,api,args.task_timeout)]=path
        fill()
        while pending:
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in finished:
                path=pending.pop(future)
                try:row=future.result()
                except Exception as exc:row={'status':'failed','error':str(exc)}
                row['source']=str(path.relative_to(source));records.append(row)
                output.write(json.dumps(row,ensure_ascii=False)+'\n');output.flush()
            print(f'completed {len(records)} / selected {selected}',flush=True)
            fill()
    ok=[r for r in records if r['status']=='completed']
    summary=dict(api=api,selected=selected,completed=len(ok),failed=len(records)-len(ok),
                 unique_image_ids=len({r['image_id'] for r in ok}),
                 image_already_present=sum(bool(r['result'].get('already_present')) for r in ok),
                 feature_reused=sum(bool(r['result'].get('feature_reused')) for r in ok),
                 index_reused=sum(bool(r['result'].get('index_reused')) for r in ok),
                 model_ids=sorted({r['result'].get('model_id','unknown') for r in ok}),
                 duration_seconds=time.monotonic()-started)
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 1 if summary['failed'] else 0

if __name__=='__main__':raise SystemExit(main())
