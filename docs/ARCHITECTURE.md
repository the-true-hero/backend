# truehero service architecture

The online system has one public HTTP API and containerized GPU workers. Each component owns its application code; the shared runtime contains cross-component message contracts and infrastructure.

| Directory | Responsibility | Entry point |
| --- | --- | --- |
| `../embed/embed/` | Redis feature task consumers, image preprocessing and model execution | `python -m embed.worker` |
| `webapp/app/` | Uploads, public API, Qdrant vector operations and image add/search/delete workflows | `uvicorn webapp.app.api:app` |
| `shared/truehero/` | Redis queue, S3 storage, feature wire contracts, configuration readers and device telemetry | Installed from `shared/` |
| `eval/` | Offline evaluation and reporting; independent from online service state | See `eval/README.md` |
| `migration/` | Public API clients for importing/deleting images | See `migration/README.md` |

All Python imports use package-qualified names. Each service's Docker build uses its own repository as the context. Each repository includes a copy of `shared/truehero` so it can build independently. Update both copies when changing queue behavior or message contracts. The integration test script verifies that the copies match. The webapp feature client does not import Torch or create CUDA resources. The GPU worker loads `embed.inference` and its model once per process.

`api.py` contains routes and lifecycle; `webapp/app/schemas.py` defines Pydantic HTTP request/response contracts, typed workflow results and nested telemetry. FastAPI validates JSON responses and generates their OpenAPI schemas. `webapp/app/qdrant.py` owns Qdrant transport and collection management; `webapp/app/vector_repository.py` owns validated vector operations. `webapp/app/workflows.py` owns orchestration and returns typed Pydantic results. `webapp/app/tasks.py` serializes those results at the Redis boundary; the generic queue does not depend on workflow models. Per-service `config.py` files contain typed environment configuration. `TRUEHERO_PREPROCESSING` selects a versioned policy (`small_288` by default, `square_288` or `square_320`). Its identifier is published by the GPU worker through Redis heartbeats, while the existing default model identity is preserved.

Webapp calls Qdrant directly through its local repository. There is no vector service, HTTP forwarding hop or vector subtask queue. User workflow workers bound concurrency with `USER_WORKERS`. Startup ensures the configured Qdrant collection exists; `/health`, `/api/stats` and `/api/metrics` query Qdrant directly. Configure `QDRANT_URL` and `QDRANT_COLLECTION` in webapp. For an existing collection, set `QDRANT_COLLECTION` to its current name. Image and model identifiers are preserved.

HTTP response/wait helpers live in `webapp/app/http.py`; the Redis feature producer lives in `webapp/app/feature_client.py`. Shared `truehero.features` contains only the cross-component request, result and metadata contracts. The shared package has no FastAPI dependency. Its queue, object storage, settings and telemetry remain common to webapp and embed.

Public configuration, storage, queue and backend interfaces carry type annotations. `TaskRecord` describes the durable queue envelope; handlers own their result schemas. Business methods return Pydantic result models, while external JSON/SDK boundaries retain flexible payload types. Torch inference is isolated from type-only business dependency imports.

The task runtime lives under `shared/truehero/task_queue/`:

```text
task_queue/
  producer.py     TaskProducer: submission and result access
  consumer.py     TaskConsumer: execution, leases and recovery
  monitoring.py   QueueMonitor: worker presence and task statistics
  types.py        Shared task records, callbacks and protocol constants
```

The task runtime separates producer and consumer roles:

- `truehero.task_queue.producer.TaskProducer` owns submission, result lookup/waiting and its Redis connection. It starts no threads and creates no consumer group.
- `truehero.task_queue.consumer.TaskConsumer` owns execution, renewable leases, recovery, result commits and cleanup. Call `start()` explicitly; `close()` drains handlers and returns whether all consumer threads stopped.
- `truehero.task_queue.monitoring.QueueMonitor` owns worker presence and task statistics, accessed through `queue.monitor`.

A service stops its consumer before closing the queue connection and business dependencies. Closing a consumer leaves the producer usable. Both services use `REDIS_KEY_PREFIX=truehero` by default. Set the same prefix on both services. See the webapp README for reusing existing queues.

## Storage and task semantics

S3 stores image bytes. Qdrant stores indexed vectors, scoped by image hash and model identity. The embed worker only deduplicates overlapping inference in one process; it does not keep a separate completed-vector cache.

`truehero.storage.S3` owns its configuration, SDK connection pool and initialization lock. Webapp creates one instance during startup and injects it into its image workflows; the GPU worker owns its own instance. Environment settings resolve once on first use, or callers may supply explicit `StorageSettings`. Shutdown closes the client after queued operations drain. The storage module has no module-level client cache or standalone operation functions.

Redis Streams provides **at-least-once delivery**, not exactly once. Handlers must tolerate retries; object keys and Qdrant point IDs are deterministic. Queue results and message acknowledgements have separate roles:

1. A consumer atomically records ownership and starts the task.
2. A heartbeat renews the pending-message lease every five seconds. Idle consumers also publish heartbeats.
3. The terminal result and a bounded completion Stream event are persisted in the same fenced transaction before the message can be acknowledged. A failed result write leaves the message pending.
4. Only the current recorded owner can publish a result. A replay of a completed task does not run the handler or increment counters again.
5. Search query objects are deleted after the workflow result is durable. Failed cleanup remains pending and can be retried without rerunning the workflow.
6. Unrenewed pending messages become eligible for recovery after 60 seconds. Handler side effects can still repeat after a crash; a Redis queue does not make S3/Qdrant writes transactional.

Feature requests include the expected model ID, validated by the GPU consumer. The producer reads metadata only from live CUDA worker heartbeats and rejects incompatible workers. This prevents preprocessing changes from silently indexing vectors under another model identity.

Task waiters use independent `XREAD` cursors rather than a consumer group. They check durable state before subscribing and after each event; a result committed before subscription is immediately visible. Events contain only status, are limited to one entry per job, and expire within one hour. A one-second bounded blocking read permits cancellation and recovery checks; it adds no delay when an event arrives. Public workflow waits use this mechanism. The browser immediately starts a 25-second long request and repeats only if that request times out.

Task payloads are stored directly as UTF-8 text in the task Stream. `submit` and handler/cleanup callbacks retain their bytes interface; invalid UTF-8 is rejected before submission writes. There is no Base64 wrapping. When upgrading from the earlier encoding, drain queued and pending messages with the old workers before updating producers and consumers together; completed job records do not require migration.

Job records normally remain for 30 days; feature inference results remain for one hour. Queue counters are cumulative and recent duration samples are retained for one day. Shutdown stops taking work and allows 30 seconds for in-progress handlers; jobs interrupted after this budget can be recovered through their expired lease.

## Running

Run these commands from the webapp repository with embed checked out next to it. All online components run in Docker. Install Docker Compose and NVIDIA Container Toolkit, then configure a shell-compatible `.env` using `.env.example`. Set `EMBED_GPU_DEVICE` to the GPU index or UUID to expose to the `embed-worker` container. For external configuration use `COMPOSE_ENV_FILE=/absolute/path/to/config.env`.

```sh
bash start_services.sh
docker compose ps embed-worker
docker compose logs -f embed-worker
bash stop_services.sh
```

The start script builds and starts the Compose stack and waits for readiness, including the GPU worker's own Redis heartbeat. The worker reserves its selected GPU, uses `cuda:0` inside the container, and restarts automatically unless explicitly stopped. The webapp submits feature tasks directly to Redis; there is no embed API container. Neither script starts a host Python worker or requires host Torch/CUDA Python packages.

Each Docker image installs its directory's `requirements.txt`; `requirements-dev.txt` aggregates non-GPU test dependencies and development tools. Host-worker PID files and source fingerprints are no longer used. The stop script stops the Compose stack without deleting its data.

## Validation

```sh
python -m pip install -r requirements-dev.txt
scripts/test.sh
ruff check .
black --check .
```

The test script builds a dedicated test image, executes all checks inside Docker and creates an isolated ephemeral Redis container and deletes it afterward. It never runs `FLUSHDB` against the application Redis. Set `TRUEHERO_TEST_REDIS_URL` only to a dedicated test instance to reuse an external test Redis. Tests cover API contracts, package import isolation, input validation, direct vector operations, inference deduplication, result-persistence failure, replay, lease renewal, recovery and shutdown. They do not start CPU inference workers.

Run `python scripts/smoke_test.py` against a running GPU-backed stack. Real GPU smoke testing additionally exercises upload, GPU inference, Qdrant lookup reuse, search, duplicate batch input and deletion. It must use generated test images and clean up their S3 objects and indexed vectors afterward. This is not a stress or chaos test of the complete system.

After every Python edit, run `ruff check --fix <changed paths>` followed by `black <changed paths>`. Before delivery, run both `ruff check .` and `black --check .`; repository settings live in `pyproject.toml`.
