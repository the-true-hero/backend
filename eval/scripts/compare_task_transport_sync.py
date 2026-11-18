"""Synchronous HTTP control: same simulated work/results, without a task queue.

This is only applicable when the caller already owns a durable parent workflow.
It is not a replacement for durable GPU task distribution.
"""

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI

from eval.scripts.compare_task_transport import (
    SCENARIOS,
    handler,
    http_json,
    percentile,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("serve", "benchmark"))
    parser.add_argument("--url", default="http://sync-api:8000")
    parser.add_argument("--output", type=Path, default=Path("/results"))
    args = parser.parse_args()
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Run this research inside Docker")
    if args.role == "serve":
        import uvicorn

        app = FastAPI()

        @app.post("/rpc")
        def rpc(value: dict):
            return handler("delayed", json.dumps(value).encode())

        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
        return
    points = []
    for repetition in range(3):
        cases = [
            (scenario, concurrency) for scenario in SCENARIOS for concurrency in (1, 8)
        ]
        random.Random(521 + repetition).shuffle(cases)
        for scenario, concurrency in cases:
            work_ms, result_vectors = SCENARIOS[scenario]
            value = dict(work_ms=work_ms, result_vectors=result_vectors)

            def sample(_):
                start = time.perf_counter()
                response = http_json(args.url + "/rpc", value)
                return dict(
                    total_ms=(time.perf_counter() - start) * 1000,
                    result_json_bytes=len(json.dumps(response).encode()),
                )

            with ThreadPoolExecutor(concurrency) as pool:
                list(pool.map(sample, range(concurrency)))
                begin = time.perf_counter()
                samples = list(pool.map(sample, range(16)))
                elapsed = time.perf_counter() - begin
            points.append(
                dict(
                    repetition=repetition,
                    scenario=scenario,
                    concurrency=concurrency,
                    samples=samples,
                    throughput=16 / elapsed,
                )
            )
            print(
                repetition,
                scenario,
                concurrency,
                "sync HTTP p50",
                round(statistics.median(s["total_ms"] for s in samples), 2),
                flush=True,
            )
    summary = {}
    for scenario in SCENARIOS:
        for concurrency in (1, 8):
            group = [
                p
                for p in points
                if (p["scenario"], p["concurrency"]) == (scenario, concurrency)
            ]
            samples = [sample for point in group for sample in point["samples"]]
            summary[f"{scenario}/{concurrency}"] = dict(
                p50_ms=statistics.median(s["total_ms"] for s in samples),
                p95_ms=percentile([s["total_ms"] for s in samples], 0.95),
                result_json_bytes=samples[0]["result_json_bytes"],
                n=len(samples),
                throughput_median=statistics.median(p["throughput"] for p in group),
            )
    (args.output / "sync_control.json").write_text(
        json.dumps(dict(summary=summary, raw=points), indent=2)
    )
    print("SYNC CONTROL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
