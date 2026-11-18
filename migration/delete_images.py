"""Delete content IDs through the public API's asynchronous DELETE job model."""

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def request(url, body=None, timeout=60):
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    last = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                raise RuntimeError(
                    "HTTP %s: %s" % (exc.code, exc.read(4096).decode(errors="replace"))
                ) from exc
            last = exc
        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
            BrokenPipeError,
        ) as exc:
            last = exc
        time.sleep(min(0.2 * 2**attempt, 3))
    raise RuntimeError("transport retry exhausted: " + repr(last))


def remove_batch(ids, api, timeout):
    accepted = request(api + "/api/delete/batch", json.dumps({"ids": ids}).encode())
    job_id = accepted["job_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = request(api + "/api/jobs/" + job_id)
        if job["status"] == "failed":
            raise RuntimeError(job.get("error") or job_id)
        if job["status"] == "completed":
            result = job["result"]
            duration = job.get("duration_seconds")
            return [
                dict(
                    id=image_id,
                    job_id=job_id,
                    duration_seconds=(
                        duration / len(ids) if duration is not None else None
                    ),
                    result=result,
                )
                for image_id in ids
            ]
        time.sleep(0.25)
    raise TimeoutError(job_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ids", type=Path, required=True, help="one SHA256 image ID per line"
    )
    parser.add_argument("--api", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.concurrency < 1 or args.timeout <= 0 or not 1 <= args.batch_size <= 1000:
        parser.error("concurrency and timeout must be positive")
    ids = list(
        dict.fromkeys(
            line.strip() for line in args.ids.read_text().splitlines() if line.strip()
        )
    )
    if any(len(x) != 64 or any(c not in "0123456789abcdef" for c in x) for x in ids):
        parser.error("ID list contains invalid SHA256 values")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    batches = [
        ids[i : i + args.batch_size] for i in range(0, len(ids), args.batch_size)
    ]
    rows = []
    started = time.monotonic()
    api = args.api.rstrip("/")
    with (
        args.output.open("w") as out,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        futures = {
            pool.submit(remove_batch, batch, api, args.timeout): batch
            for batch in batches
        }
        for future in as_completed(futures):
            batch = futures[future]
            try:
                batch_rows = [{"status": "completed", **row} for row in future.result()]
            except Exception as exc:
                batch_rows = [
                    {"status": "failed", "id": image_id, "error": str(exc)}
                    for image_id in batch
                ]
            for row in batch_rows:
                rows.append(row)
                out.write(json.dumps(row) + "\n")
            out.flush()
    summary = {
        "selected": len(ids),
        "deleted": sum(r["status"] == "completed" for r in rows),
        "failed": sum(r["status"] != "completed" for r in rows),
        "client_wall_seconds": time.monotonic() - started,
        "mean_server_job_seconds": (
            sum(
                r.get("duration_seconds") or 0
                for r in rows
                if r["status"] == "completed"
            )
            / max(1, sum(r["status"] == "completed" for r in rows))
        ),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
