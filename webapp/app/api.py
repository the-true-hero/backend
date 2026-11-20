"""FastAPI user API; the standalone browser UI lives under web/."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from botocore.exceptions import ClientError
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from truehero.schemas import ImageID
from truehero.storage import S3Client
from truehero.task_queue.consumer import TaskConsumer
from truehero.task_queue.producer import TaskProducer
from truehero.telemetry import DeviceMetricsCollector

from webapp.app.config import settings
from webapp.app.feature_client import FeatureClient
from webapp.app.http import wait_for_job
from webapp.app.qdrant import QdrantClient
from webapp.app.schemas import (
    BatchSubmission,
    CollectionStats,
    DeleteBatchRequest,
    DeleteImageRequest,
    DeviceMetrics,
    HealthResponse,
    HTTPError,
    JobSubmission,
    MetricsResponse,
    QueueError,
    WorkflowJob,
)
from webapp.app.tasks import execute_workflow
from webapp.app.vector_repository import VectorRepository
from webapp.app.workflows import ImageWorkflows

DEVICE_METRICS = DeviceMetricsCollector()
WEB_FILE = settings.web_file
QDRANT = QdrantClient(settings.qdrant_url, settings.collection)
VECTORS = VectorRepository(QDRANT)
MAX_UPLOAD = settings.max_upload_bytes
MAX_BATCH_BYTES = settings.max_batch_bytes
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
QUEUE = None
CONSUMER: TaskConsumer
FEATURES = None
IMAGE_STORE: S3Client


def initialize_queue() -> TaskProducer:
    global FEATURES, IMAGE_STORE, CONSUMER
    QDRANT.ensure_collection()
    IMAGE_STORE = S3Client()
    FEATURES = None
    queue = None
    consumer = None
    try:
        IMAGE_STORE.connect()
        FEATURES = FeatureClient(settings.feature_queue_name)
        FEATURES.metadata()
        workflows = ImageWorkflows(FEATURES, VECTORS, IMAGE_STORE)
        queue = TaskProducer(settings.queue_name)
        consumer = TaskConsumer(
            queue,
            partial(execute_workflow, workflows),
            workers=settings.workers,
            on_finished=workflows.cleanup,
        )
        consumer.start()
        CONSUMER = consumer
        return queue
    except Exception:
        if consumer is not None:
            consumer.close()
        if queue is not None:
            queue.close()
        try:
            if FEATURES is not None:
                FEATURES.close()
        finally:
            IMAGE_STORE.close()
        raise


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global QUEUE
    QUEUE = await run_in_threadpool(initialize_queue)
    try:
        yield
    finally:
        if await run_in_threadpool(CONSUMER.close):
            await run_in_threadpool(QUEUE.close)
            try:
                await run_in_threadpool(FEATURES.close)
            finally:
                await run_in_threadpool(IMAGE_STORE.close)


app = FastAPI(title="truehero Image Search API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Keep the existing 400 contract for JSON deletion and image IDs. Other
    # FastAPI parameter/upload validation retains its standard 422 response.
    if request.url.path in (
        "/api/delete",
        "/api/delete/batch",
    ) or request.url.path.startswith("/image/"):
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    return await request_validation_exception_handler(request, exc)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_FILE, media_type="text/html")


@app.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_unset=True,
    responses={503: {"model": HTTPError}},
)
def health():
    try:
        metadata = FEATURES.metadata()
        QDRANT.collection_info()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ok",
        "framework": "fastapi",
        "feature_transport": "redis-streams",
        "feature_model_id": metadata.model_id,
        "vector_backend": "qdrant",
        "collection": QDRANT.collection,
        "dimension": QDRANT.dimension,
    }


@app.get(
    "/api/stats",
    response_model=CollectionStats,
    response_model_exclude_unset=True,
    responses={503: {"model": HTTPError}},
)
def stats():
    try:
        info = QDRANT.collection_info()
        return dict(
            collection=QDRANT.collection,
            images=int(info.get("points_count") or 0),
            indexed_vectors=int(info.get("indexed_vectors_count") or 0),
            optimizer_status=info.get("optimizer_status", "unknown"),
            status=info.get("status", "unknown"),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/device", response_model=DeviceMetrics, response_model_exclude_unset=True)
async def device():
    return await asyncio.to_thread(DEVICE_METRICS.collect)


@app.get(
    "/api/metrics",
    response_model=MetricsResponse,
    response_model_exclude_unset=True,
    responses={503: {"model": HTTPError}},
)
async def metrics():

    def collect():
        values = {}
        values["feature"] = {
            "role": "gpu_worker",
            "queue": FEATURES.queue.monitor.metrics(include_workers=True),
            **FEATURES.metadata().model_dump(),
        }
        info = QDRANT.collection_info()
        values["vector"] = dict(
            role="vector_repository",
            search_engine="Qdrant",
            search_device="CPU",
            collection=dict(
                name=QDRANT.collection,
                status=info.get("status"),
                points=info.get("points_count"),
                indexed_vectors=info.get("indexed_vectors_count"),
                segments=info.get("segments_count"),
            ),
        )
        values["user"] = {
            "role": "workflow_queue",
            "queue": QUEUE.monitor.metrics(include_workers=True),
        }
        values["device"] = DEVICE_METRICS.collect()
        return values

    try:
        return await asyncio.to_thread(collect)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get(
    "/api/jobs/{job_id}",
    response_model=WorkflowJob,
    response_model_exclude_unset=True,
    responses={404: {"model": HTTPError}},
)
def get_job(job_id: str):
    job = QUEUE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.get(
    "/api/jobs/{job_id}/wait",
    response_model=WorkflowJob,
    response_model_exclude_unset=True,
    responses={404: {"model": QueueError}, 499: {"model": QueueError}},
)
async def wait_job(job_id: str, request: Request, timeout: int = 900):
    return await wait_for_job(
        QUEUE, job_id, wait=True, timeout=timeout, request=request
    )


async def read_image(image: UploadFile) -> tuple[bytes, str]:
    filename = Path(image.filename or "image.png").name
    ext = Path(filename).suffix.lower()
    if ext not in EXTENSIONS:
        raise HTTPException(status_code=400, detail="不支持的图片格式")
    data = await image.read(MAX_UPLOAD + 1)
    if not data:
        raise HTTPException(status_code=400, detail="上传图片为空")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="图片超过上传大小限制")
    return (data, ext)


@app.post(
    "/api/add",
    status_code=202,
    response_model=JobSubmission,
    responses={400: {"model": HTTPError}, 413: {"model": HTTPError}},
)
async def add_image(image: UploadFile = File(...)):
    data, ext = await read_image(image)
    image_id = await asyncio.to_thread(lambda: hashlib.sha256(data).hexdigest())
    key = IMAGE_STORE.key(image_id)
    already_present = await asyncio.to_thread(IMAGE_STORE.exists, key)
    if not already_present:
        await asyncio.to_thread(
            IMAGE_STORE.put,
            key,
            data,
            mimetypes.guess_type("x" + ext)[0] or "application/octet-stream",
        )
    ref = json.dumps(
        {"id": image_id, "key": key, "already_present": already_present}
    ).encode()
    task_id = await asyncio.to_thread(QUEUE.submit, "add:%s:0" % ext, ref)
    return {"job_id": task_id, "status": "queued"}


@app.post(
    "/api/add/batch",
    status_code=202,
    response_model=BatchSubmission,
    responses={400: {"model": HTTPError}, 413: {"model": HTTPError}},
)
async def add_images_batch(images: list[UploadFile] = File(...)):
    if not images or len(images) > 128:
        raise HTTPException(status_code=400, detail="每批需包含1到128张图片")
    parsed = await asyncio.gather(*(read_image(image) for image in images))
    if sum((len(data) for data, _ in parsed)) > MAX_BATCH_BYTES:
        raise HTTPException(status_code=413, detail="批次总大小超过限制")

    async def store_one(pair):
        data, ext = pair
        image_id = await asyncio.to_thread(lambda: hashlib.sha256(data).hexdigest())
        key = IMAGE_STORE.key(image_id)
        already = await asyncio.to_thread(IMAGE_STORE.exists, key)
        if not already:
            await asyncio.to_thread(
                IMAGE_STORE.put,
                key,
                data,
                mimetypes.guess_type("image" + ext)[0] or "application/octet-stream",
            )
        return {"id": image_id, "key": key, "ext": ext, "already_present": already}

    refs = await asyncio.gather(*(store_one(pair) for pair in parsed))
    task_id = await asyncio.to_thread(
        QUEUE.submit, "add_batch", json.dumps(refs).encode()
    )
    return {"job_id": task_id, "status": "queued", "images": len(refs)}


@app.post(
    "/api/delete",
    status_code=202,
    response_model=JobSubmission,
    responses={400: {"model": HTTPError}},
)
async def delete_image(value: DeleteImageRequest):
    image_id = value.id
    task_id = await asyncio.to_thread(
        QUEUE.submit, "delete", json.dumps({"id": image_id}).encode()
    )
    return {"job_id": task_id, "status": "queued"}


@app.post(
    "/api/delete/batch",
    status_code=202,
    response_model=BatchSubmission,
    responses={400: {"model": HTTPError}},
)
async def delete_images_batch(value: DeleteBatchRequest):
    ids = value.ids
    task_id = await asyncio.to_thread(
        QUEUE.submit, "delete_batch", json.dumps({"ids": ids}).encode()
    )
    return {"job_id": task_id, "status": "queued", "images": len(ids)}


@app.post(
    "/api/search",
    status_code=202,
    response_model=JobSubmission,
    responses={400: {"model": HTTPError}, 413: {"model": HTTPError}},
)
async def search_image(image: UploadFile = File(...), limit: int = Form(10)):
    data, ext = await read_image(image)
    limit = max(1, min(100, limit))
    image_id = await asyncio.to_thread(lambda: hashlib.sha256(data).hexdigest())
    key = "queries/" + uuid.uuid4().hex
    await asyncio.to_thread(
        IMAGE_STORE.put,
        key,
        data,
        mimetypes.guess_type("x" + ext)[0] or "application/octet-stream",
    )
    ref = json.dumps({"id": image_id, "key": key}).encode()
    task_id = await asyncio.to_thread(QUEUE.submit, "search:%s:%s" % (ext, limit), ref)
    return {"job_id": task_id, "status": "queued"}


@app.get("/image/{image_id}", include_in_schema=False)
def get_image(image_id: ImageID) -> StreamingResponse:
    try:
        obj = IMAGE_STORE.get(IMAGE_STORE.key(image_id))
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            raise HTTPException(status_code=404, detail="image not found")
        raise HTTPException(status_code=503, detail="image storage unavailable")

    def chunks():
        body = obj["Body"]
        try:
            for chunk in iter(lambda: body.read(65536), b""):
                yield chunk
        finally:
            body.close()

    return StreamingResponse(
        chunks(), media_type=obj.get("ContentType", "application/octet-stream")
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, workers=1)
