# SSCD REST API

## Base URLs

| Service | Base URL |
|---|---|
| User API | `http://127.0.0.1:8100` |
| Feature API | `http://127.0.0.1:8101` |
| Query API | `http://127.0.0.1:8102` |

All endpoints accept and return JSON unless stated otherwise. User image endpoints use `multipart/form-data`.

## User API

### `GET /health`

Returns service status and downstream URLs.

### `GET /api/stats`

Returns Qdrant collection statistics.

### `GET /api/device`

Returns host CPU, memory, and GPU information.

### `GET /api/metrics`

Returns user, feature, and query queue metrics plus device metrics.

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

Delete an image, all its model vectors, and feature cache entries. JSON body:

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

### `GET /image/{image_id}`

Returns original image bytes for a 64-character SHA256 ID. Returns `404` if absent.

## Feature API

### `GET /health`

Returns model ID, device, dimensions, and queue status.

### `GET /v1/metrics`

Returns feature queue and worker metrics.

### `POST /v1/features/lookup`

Look up a cached feature. JSON body:

```json
{"id":"<image SHA256>","model_id":"<model ID>"}
```

Returns `vector` or `null`.

### `POST /v1/features/lookup/batch`

Look up up to 128 cached features. JSON body:

```json
{"model_id":"<model ID>","items":[{"id":"<image SHA256>"}]}
```

Response maps image IDs to vectors in `items`.

### `POST /v1/features/delete`

Delete cached features for one image. JSON body: `{"id":"<image SHA256>"}`.

### `POST /v1/features/delete/batch`

Delete cached features for 1–1000 images. JSON body: `{"ids":["<image SHA256>"]}`.

### `POST /v1/jobs`

Submit one feature job. JSON body: `{"id":"<image SHA256>","key":"originals/<image SHA256>"}`.

Response `202`: `{"job_id":"<id>","status":"queued"}`.

### `POST /v1/jobs/batch`

Submit 1–128 feature items in one job. JSON body:

```json
{"items":[{"id":"<image SHA256>","key":"originals/<image SHA256>"}]}
```

Response `202`: `{"job_id":"<id>","status":"queued"}`.

### `GET /v1/jobs/{job_id}` · `GET /v1/jobs/{job_id}/wait`

Get a feature job or wait for completion. The wait endpoint accepts optional `timeout` seconds (1–900).

## Query API

### `GET /health`

Returns Qdrant collection and vector dimensions.

### `GET /v1/stats`

Returns collection point and index counts.

### `GET /v1/metrics`

Returns query queue and collection metrics.

### `POST /v1/features/lookup`

Look up an indexed vector for an image and model. JSON body:

```json
{"id":"<image SHA256>","model_id":"<model ID>"}
```

Returns `vector` or `null`.

### `POST /v1/features/lookup/batch`

Look up up to 128 image vectors for one model. JSON body:

```json
{"items":[{"id":"<image SHA256>","model_id":"<model ID>"}]}
```

### `POST /v1/jobs`

Submit one vector operation.

Upsert:

```json
{"operation":"upsert","id":"<image SHA256>","filename":"image.jpg","model_id":"<model ID>","vector":[0.1,"…512 values…"]}
```

Search:

```json
{"operation":"search","model_id":"<model ID>","vector":[0.1,"…512 values…"],"limit":10}
```

Response `202`: `{"job_id":"<id>","status":"queued"}`.

### `POST /v1/jobs/batch`

Upsert 1–128 vectors for one model. JSON body:

```json
{"model_id":"<model ID>","items":[{"id":"<image SHA256>","filename":"image.jpg","vector":[0.1,"…512 values…"]}]}
```

### `POST /v1/jobs/delete`

Delete all model vectors for one image. JSON body: `{"id":"<image SHA256>"}`.

### `POST /v1/jobs/delete/batch`

Delete vectors for 1–1000 images. JSON body: `{"ids":["<image SHA256>"]}`.

### `GET /v1/jobs/{job_id}` · `GET /v1/jobs/{job_id}/wait`

Get a query job or wait for completion. The wait endpoint accepts optional `timeout` seconds (1–900).
