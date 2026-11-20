"""Isolated task-transport research; does not change production queues.

Run a generic delayed handler (not image inference) against a dedicated Redis,
then compare HTTP/Redis transport and 100ms polling/durable completion events.
The notification hook is a research prototype; production would integrate the
result and notification into the same fenced transaction.
"""

import argparse
import json
import math
import random
import signal
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
from truehero.task_queue.consumer import TaskConsumer
from truehero.task_queue.producer import TaskProducer
from truehero.task_queue.types import TERMINAL_STATES

from webapp.app.http import wait_for_job

QUEUE_NAME = "transport-research"
VECTOR = [math.sin(index * 0.01) for index in range(512)]
PROTOCOLS = ("http_poll", "redis_poll", "http_event", "redis_event")
SCENARIOS = {
    "noop": (0, 0),
    "short_vector": (5, 1),
    "inference_like": (40, 1),
    "batch_result": (40, 128),
}


class NotifyingProducer(TaskProducer):
    """Prototype only: persist a one-entry, expiring completion stream per job."""

    def event_key(self, job_id):
        return self.task_key(job_id) + ":event"


class NotifyingConsumer(TaskConsumer):
    """Consumer-side hook for the historical prototype event stream."""

    def _finish(self, task, status, result, error, duration, consumer):
        finished = super()._finish(task, status, result, error, duration, consumer)
        if finished:
            pipe = self.client.pipeline(transaction=True)
            pipe.xadd(
                self.queue.event_key(task["id"]),
                {"status": status},
                maxlen=1,
                approximate=False,
            )
            pipe.expire(self.queue.event_key(task["id"]), self.result_ttl)
            pipe.execute()
        return finished


def event_wait(queue, job_id, timeout=30):
    deadline = time.monotonic() + timeout
    cursor = "0-0"  # Read already-published completion too: do not use '$'.
    while True:
        job = queue.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] in TERMINAL_STATES:
            return job
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(job_id)
        events = queue.client.xread(
            {queue.event_key(job_id): cursor},
            count=1,
            block=max(1, min(1000, int(remaining * 1000))),
        )
        if events:
            cursor = events[0][1][-1][0]


def handler(kind, payload):
    value = json.loads(payload)
    time.sleep(value["work_ms"] / 1000)
    count = value["result_vectors"]
    return {"ok": True} if count == 0 else {"vectors": [VECTOR] * count}


def server_app():
    queue = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal queue
        queue = NotifyingProducer(QUEUE_NAME)
        try:
            yield
        finally:
            await run_in_threadpool(queue.close)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/jobs", status_code=202)
    def submit(value: dict):
        return {"job_id": queue.submit("delayed", json.dumps(value).encode())}

    @app.get("/jobs/{job_id}/poll")
    async def poll(job_id: str):
        return await wait_for_job(queue, job_id, wait=True, timeout=30)

    @app.get("/jobs/{job_id}/event")
    async def event(job_id: str):
        return await run_in_threadpool(event_wait, queue, job_id)

    return app


def http_json(url, value=None):
    body = None if value is None else json.dumps(value).encode()
    request = Request(
        url, data=body, headers={"Content-Type": "application/json"} if body else {}
    )
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def benchmark(args):
    queue = NotifyingProducer(QUEUE_NAME)
    args.output.mkdir(parents=True, exist_ok=True)
    points = []

    def sample(protocol, work_ms, result_vectors):
        value = dict(work_ms=work_ms, result_vectors=result_vectors)
        begin = time.perf_counter()
        if protocol.startswith("http"):
            job_id = http_json(args.url + "/jobs", value)["job_id"]
            accepted = time.perf_counter()
            suffix = "event" if protocol.endswith("event") else "poll"
            job = http_json(args.url + "/jobs/" + job_id + "/" + suffix)
        else:
            job_id = queue.submit("delayed", json.dumps(value).encode())
            accepted = time.perf_counter()
            if protocol.endswith("event"):
                job = event_wait(queue, job_id)
            else:
                while True:
                    job = queue.get(job_id)
                    if job["status"] in TERMINAL_STATES:
                        break
                    time.sleep(0.1)
        observed = time.perf_counter()
        observed_wall = time.time()
        if job["status"] != "completed":
            raise RuntimeError(job)
        result = dict(
            total_ms=(observed - begin) * 1000,
            submit_ms=(accepted - begin) * 1000,
            after_updated_ms=(observed_wall - job["updated_at"]) * 1000,
            handler_ms=job["duration_seconds"] * 1000,
            result_json_bytes=len(json.dumps(job["result"]).encode()),
        )
        queue.client.delete(queue.task_key(job_id), queue.event_key(job_id))
        return result

    try:
        for repetition in range(args.repeats):
            cases = [
                (scenario, concurrency, protocol)
                for scenario in SCENARIOS
                for concurrency in (1, 8)
                for protocol in PROTOCOLS
            ]
            random.Random(511 + repetition).shuffle(cases)
            for scenario, concurrency, protocol in cases:
                work_ms, result_vectors = SCENARIOS[scenario]
                with ThreadPoolExecutor(concurrency) as pool:
                    list(
                        pool.map(
                            lambda _: sample(protocol, work_ms, result_vectors),
                            range(concurrency),
                        )
                    )
                    begin = time.perf_counter()
                    samples = list(
                        pool.map(
                            lambda _: sample(protocol, work_ms, result_vectors),
                            range(args.samples),
                        )
                    )
                    elapsed = time.perf_counter() - begin
                point = dict(
                    repetition=repetition,
                    scenario=scenario,
                    concurrency=concurrency,
                    protocol=protocol,
                    throughput=args.samples / elapsed,
                    samples=samples,
                )
                points.append(point)
                (args.output / "partial.json").write_text(json.dumps(points))
                print(
                    repetition,
                    scenario,
                    concurrency,
                    protocol,
                    "p50",
                    round(statistics.median(s["total_ms"] for s in samples), 2),
                    "ms",
                    flush=True,
                )
        summary = {}
        for scenario in SCENARIOS:
            for concurrency in (1, 8):
                for protocol in PROTOCOLS:
                    group = [
                        p
                        for p in points
                        if (p["scenario"], p["concurrency"], p["protocol"])
                        == (scenario, concurrency, protocol)
                    ]
                    samples = [sample for point in group for sample in point["samples"]]
                    summary[f"{scenario}/{concurrency}/{protocol}"] = dict(
                        p50_ms=statistics.median(s["total_ms"] for s in samples),
                        p95_ms=percentile([s["total_ms"] for s in samples], 0.95),
                        submit_p50_ms=statistics.median(
                            s["submit_ms"] for s in samples
                        ),
                        after_updated_p50_ms=statistics.median(
                            s["after_updated_ms"] for s in samples
                        ),
                        handler_p50_ms=statistics.median(
                            s["handler_ms"] for s in samples
                        ),
                        throughput_median=statistics.median(
                            p["throughput"] for p in group
                        ),
                        result_json_bytes=samples[0]["result_json_bytes"],
                        n=len(samples),
                    )
        (args.output / "results.json").write_text(
            json.dumps(
                dict(
                    summary=summary,
                    raw=points,
                    config=dict(
                        samples=args.samples,
                        repeats=args.repeats,
                        workers=16,
                        poll_ms=100,
                        queue=QUEUE_NAME,
                        note="Synthetic handlers, not GPU inference; isolated Redis. Prototype notifications emitted after durable result, not atomically with it. updated_at precedes result serialization/persistence.",
                    ),
                ),
                indent=2,
            )
        )
    finally:
        queue.close()
    print("TRANSPORT COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("serve", "worker", "benchmark"))
    parser.add_argument("--url", default="http://task-api:8000")
    parser.add_argument("--output", type=Path, default=Path("/results"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Run this research in dedicated Docker containers")
    if args.role == "serve":
        import uvicorn

        uvicorn.run(server_app(), host="0.0.0.0", port=8000, log_level="warning")
    elif args.role == "worker":
        queue = NotifyingProducer(QUEUE_NAME)
        consumer = NotifyingConsumer(queue, handler, workers=16, result_ttl=60)
        consumer.start()
        stopping = False

        def stop(signum, frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print("research worker ready", flush=True)
        try:
            while not stopping:
                time.sleep(0.2)
        finally:
            if consumer.close():
                queue.close()
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
