# Engineering review — 2026-11-17

This pass inspected the online services, shared infrastructure, deployment scripts, offline evaluation entry points and migration clients. It corrected the following concrete problems.

| Finding | Correction | Evidence |
| --- | --- | --- |
| Three queue copies and several HTTP/storage/telemetry copies | One installable `truehero-runtime` package; component-owned application packages | Package build and all three Docker image builds |
| Bare `config`, `common`, `task_queue` imports could resolve the wrong service module | Package-qualified imports and module entry points | All three APIs imported in the same process |
| HTTP handlers mixed routing, payload checks and backend orchestration | Explicit typed routes, service schemas, `vectors/repository.py`, `webapp/app/workflows.py` | HTTP contract tests and real GPU smoke test |
| Result write failures could acknowledge and discard pending work | Durable result before acknowledgement; Redis WATCH protects ownership/state transitions | Injected persistence failure, pending recovery and stale-owner tests |
| Completed tasks could be rerun and recounted after replay | Terminal-state replay skips handlers and counter updates | Replay regression test |
| UI heartbeat did not renew stream ownership; idle workers disappeared | Renewable pending-message leases and independent idle heartbeats | Active lease, idle heartbeat and abandoned-message recovery tests |
| APIs/workers had no coherent queue shutdown | Queue drain, API lifespan cleanup, SIGTERM handling and a deployment stop budget | Redis shutdown tests and actual CUDA-worker SIGTERM exit |
| Signal callbacks acquired threading locks | Callback only sets a boolean; main loop initiates queue shutdown | Added subprocess regression plus real GPU shutdown test |
| Search uploads accumulated under `queries/` | Cleanup runs after terminal result persistence; failed cleanup is retried independently | Cleanup retry test; S3 query-object count returned to the pre-test baseline |
| S3 client creation raced and ignored endpoint/region changes | Serialized creation and full storage-settings identity | Concurrent client reuse/reconfiguration test |
| GPU monitoring failed on WSL when `nvidia-smi` was absent from PATH | Detect WSL's driver executable | Actual GTX 1650 telemetry query |
| Invalid vectors/IDs could reach background jobs | Shared ID/vector types, finite-float and dimension checks, bounded batches and JSON bodies | Invalid/malformed/oversized HTTP requests rejected before queue submission |
| Startup could kill an unrelated process through a stale PID; dependency state could be misreported | Check worker command/cwd, fingerprint source/config, verify actual GPU worker heartbeats | Shell syntax checks; actual package worker launch and heartbeat checks |
| Dead imports and stale references existed in evaluation/migration code | Repository-wide static cleanup; preserve the offline evaluation algorithms | Ruff F checks and Black/syntax checks across all Python source files |

## Validation performed

- 18 regression tests passed against an isolated, ephemeral Redis container. The application's Redis was not used by this test suite.
- Real host CUDA inference ran on the GTX 1650 with the newly packaged API containers and shared queue. No CPU inference worker was started.
- Generated-image upload, inference, download checksum, first-result search match, Qdrant vector reuse, duplicate batch input, repeat-add reuse, single deletion and batch deletion passed.
- Generated S3 originals and Qdrant points were deleted. Temporary query object count was 7 before and 7 after the smoke test; existing unrelated objects were retained.
- The temporary GPU worker exited normally after SIGTERM. New API containers remained running and healthy.
- The shared package built and installed successfully into a temporary target. The CI workflow and rerunnable `scripts/test.sh` / `scripts/smoke_test.py` checks were added.

## Boundaries

This is not a proof of exactly-once processing or cross-store transactions. A process can fail after an S3/Qdrant side effect but before publishing its result, so handlers use stable identifiers and tolerate retries. Concurrent add/delete workflows for the same image still require application-level coordination if strict operation ordering becomes a requirement.

The full offline evaluation was not rerun, and no claim is made about throughput, prolonged overload, host power-loss durability or multi-host network partitions. The deployment start/stop shell scripts were syntax checked; the live test rebuilt/recreated only the three API services and started a temporary host GPU worker, preserving existing backend mounts and configuration.

## Deployment update

After NVIDIA Container Toolkit became available, embed inference moved entirely into the Compose `embed-worker` service. Host-worker startup and PID management were removed. The earlier host-GPU observations above describe historical validation; current startup and tests are containerized.


## Redis Streams deployment update

The embed HTTP API and its container were removed. The shared feature client submits validated, model-scoped tasks directly to Redis. GPU workers publish versioned model metadata with their live heartbeats. Completion events and durable results commit atomically under the existing ownership fence; independent Stream readers support concurrent and late waiters. Completion streams contain one event and expire within one hour.

Public workflow and vector HTTP waits now use completion notifications. The browser immediately opens a bounded long request instead of sleeping 500ms before polling. Vector HTTP operations and their queue remain in place.

All 35 regression tests passed in Docker against an isolated Redis, including stream races, fan-out, reconnects, stale metadata and HTTP disconnect handling. Ruff and Black checks passed for all 55 Python files. Real GPU smoke tests passed for uploads, inference of unindexed searches, indexed-vector reuse, a batch with distinct and repeated images, and deletion; generated originals and vectors were removed. The Compose GPU worker, vectors and webapp remain healthy, with the default `small_288` policy. No host or CPU inference worker was started.


## Vector backend merge

The standalone `vectors/` project, API, Compose service and vector subtask queue have been removed. `webapp/app/qdrant.py` owns Qdrant transport and collection initialization; `webapp/app/vector_repository.py` owns validated vector lookup, search, upsert and deletion. Workflows call that repository directly. Webapp now owns `QDRANT_URL` and `QDRANT_COLLECTION`; deployment preserved the existing collection and connection settings. The GPU worker stayed running in Docker throughout the migration.

Vector queue UI metrics were removed; Qdrant collection statistics remain. Add/search results report `vector_seconds` for the local operation instead of `vector_worker_seconds`. Public workflow jobs and Stream completion notifications remain unchanged.

All 38 final regression tests passed in Docker, including direct repository dispatch, index reuse, batch ordering/deduplication, input validation and deletion failure behavior. Ruff and Black passed for all 51 Python files; browser JavaScript syntax and Compose configuration checks passed. Real GPU smoke tests passed with the vectors container stopped, and confirmed generated originals and Qdrant points were deleted. The obsolete container was then removed. Webapp and the GPU worker remain healthy.


## Typed FastAPI contracts

`webapp/app/schemas.py` now defines JSON deletion requests, submission responses, health/statistics, nested queue/device metrics, workflow jobs and the five workflow result shapes. Routes declare response models, so FastAPI validates returned data and publishes complete nested OpenAPI schemas. Multipart uploads and binary downloads retain their native FastAPI types. Deletion validation preserves HTTP 400, the `image_id` alias and batch deduplication.

A read-only audit of all 12,842 persisted user jobs found 27 older results using `vector_worker_seconds`. An explicit legacy timing model preserves these records and their original fields. All audited jobs now validate, and live health/device/metrics payloads match their models. No historical Redis records were rewritten.

All 42 final regression tests passed in Docker, including schema generation, malformed requests, aliases, response validation and legacy result serialization. Ruff and Black passed for 52 Python files. The rebuilt webapp is healthy; the existing GPU worker was kept running. Real GPU upload, inference, search, batch reuse and deletion smoke tests passed, and generated S3 originals and Qdrant points were cleaned up.
