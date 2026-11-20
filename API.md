# truehero REST API

## Base URLs

| Service | Base URL |
|---|---|
| User API | `http://127.0.0.1:8100` |

All endpoints accept and return JSON unless stated otherwise. User image endpoints use `multipart/form-data`.

## Pydantic contracts

Request and response models live in `webapp/app/schemas.py`. Workflow operations construct and return their result models directly; invalid results fail during task execution. `webapp/app/tasks.py` converts these models to JSON-compatible dictionaries at the Redis boundary using `model_dump(mode="json", exclude_unset=True)`. All JSON success responses use FastAPI `response_model` validation and expose their nested schemas in `/openapi.json` and `/docs`, including job results, queue metrics and host/GPU telemetry. File uploads retain FastAPI multipart `UploadFile` fields; image downloads remain binary streams.

Deletion requests validate SHA256 IDs and batch size before queue submission. Single deletion accepts the legacy `image_id` alias; batch deletion deduplicates IDs. Invalid deletion bodies and image IDs retain HTTP 400; other FastAPI parameter/upload validation retains HTTP 422. Existing 404, 413 and 503 responses retain their envelopes. Missing optional fields are omitted rather than added as nulls.

Persisted jobs with the earlier `vector_worker_seconds` timing field use an explicit legacy timing model. Current jobs use `vector_seconds`; reading history does not rename its timing fields.

## User API

### `GET /health`

Returns dependency health, `vector_backend=qdrant`, collection, dimension, `feature_transport=redis-streams`, and the live GPU worker model ID.

### `GET /api/stats`

Returns Qdrant collection statistics.

### `GET /api/device`

Returns host CPU, memory, and GPU information.

### `GET /api/metrics`

Returns user and feature queue metrics, Qdrant collection statistics, and device metrics. Vector operations execute directly inside the webapp workflow; there is no vector queue.

### `POST /api/add`

Upload one image. Field: `image`.

```sh
curl -F 'image=@image.jpg' http://127.0.0.1:8100/api/add
```

Response `202`:

```json
{"job_id":"<id>","status":"queued"}
```

### `POST /api/add/batch`

Upload 1–128 images. Repeat the `images` field. Default limits: 128 MiB per image and 512 MiB per batch.

```sh
curl -F 'images=@a.jpg' -F 'images=@b.png' http://127.0.0.1:8100/api/add/batch
```

Response `202`:

```json
{"job_id":"<id>","status":"queued","images":2}
```

On completion, `result.items` contains one result per input image, in input order.

### `POST /api/search`

Upload one query image. Fields: `image` and optional `limit` (1–100, default 10).

```sh
curl -F 'image=@query.jpg' -F 'limit=10' http://127.0.0.1:8100/api/search
```

Response `202`: `{"job_id":"<id>","status":"queued"}`.

### `POST /api/delete`

Delete an image and all its model vectors. JSON body:

```json
{"id":"<64-character SHA256>"}
```

Response `202`: `{"job_id":"<id>","status":"queued"}`.

### `POST /api/delete/batch`

Delete 1–1000 image IDs in one job. JSON body:

```json
{"ids":["<sha256-1>","<sha256-2>"]}
```

Response `202`: `{"job_id":"<id>","status":"queued","images":2}`.

### `GET /api/jobs/{job_id}`

Returns job state and result.

```json
{
  "id":"<id>",
  "kind":"add_batch",
  "status":"completed",
  "result":{},
  "error":null,
  "created_at":0,
  "updated_at":0,
  "duration_seconds":1.23,
  "worker_id":"<worker>"
}
```

`duration_seconds` measures server job execution. It excludes client-side file reading and upload time. Status is `queued`, `running`, `completed`, or `failed`.

### `GET /api/jobs/{job_id}/wait?timeout=25`

Wait for completion using Redis Stream notifications. Timeout is clamped to 1–900 seconds and returns the latest state; missing jobs return 404. The browser uses this endpoint immediately after submission, without a fixed polling delay.

### `GET /image/{image_id}`

Returns original image bytes for a 64-character SHA256 ID. Returns `404` if absent.

## Feature tasks over Redis

There is no embed HTTP API or port 8101. `webapp.app.feature_client.FeatureClient` validates and submits feature tasks directly to the `features` Redis Stream. The GPU worker validates the expected model ID before loading images. Metadata (protocol version, model ID, preprocessing and dimension) is published with live worker heartbeats; absent or inconsistent workers cause a failure instead of reusing stale metadata.

A task contains `model_id` and 1–128 `items` with SHA256 `id` and an `originals/` or `queries/` S3 key. Results contain the same model ID and ordered items with finite 512-dimensional vectors. Indexed features are reused through Qdrant; the embed worker only shares in-flight computation.

Results and completion events commit in one Redis transaction. Each waiter reads the completion stream independently, so concurrent and late waiters receive the durable result. Feature results and completion streams expire after one hour.

## Vector operations inside webapp

The webapp backend calls Qdrant directly for lookup, search, upsert and deletion. There is no standalone vector API, port 8102 or vector task queue. User workflows remain asynchronous and are observed through `/api/jobs/{job_id}` and `/wait`.

`webapp/app/qdrant.py` owns Qdrant transport and collection startup. `webapp/app/vector_repository.py` owns image/model-scoped operations and validates IDs, model IDs and finite 512-dimensional vectors before sending requests. Configure `QDRANT_URL` and optionally `QDRANT_COLLECTION` (default `truehero_images`) on webapp. Existing collections and model-scoped point IDs remain compatible.

Add/search result timing uses `vector_seconds` for the local repository call, replacing `vector_worker_seconds`. Qdrant's own `qdrant_write_seconds` and `qdrant_search_seconds` remain available. Workflow workers bound vector-operation concurrency through `USER_WORKERS`.

Feature results expire after one hour; user workflow results normally expire after 30 days. Search query objects are cleaned up after their workflow result is persisted. Failed Qdrant operations fail the parent workflow; originals are deleted only after vector deletion succeeds.
