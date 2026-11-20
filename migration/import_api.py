"""Standalone image importer. Only talks to the public user HTTP API."""

import argparse
import json
import mimetypes
import os
import statistics
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
MAX_BYTES = 128 * 1024 * 1024


def json_request(url, data=None, content_type=None, timeout=60):
    headers = {"Content-Type": content_type} if content_type else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    last = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                raise RuntimeError(
                    f'HTTP {exc.code}: {exc.read(4096).decode(errors="replace")}'
                ) from exc
            last = exc
        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
            BrokenPipeError,
        ) as exc:
            last = exc
        time.sleep(min(0.2 * (2**attempt), 3.0))
    raise RuntimeError(f"HTTP transport failed after retries: {last!r}")


def paths(source, recursive):
    # Scandir streams directory entries and avoids stat calls for non-image files.
    with os.scandir(source) as entries:
        for entry in entries:
            if entry.is_symlink():
                continue
            if Path(entry.name).suffix.lower() in EXTENSIONS and entry.is_file():
                yield Path(entry.path)
            elif recursive and entry.is_dir():
                yield from paths(Path(entry.path), True)


def upload_payload(source_name, data, api, task_timeout):
    started = time.monotonic()
    if len(data) > MAX_BYTES:
        raise ValueError(f"image exceeds {MAX_BYTES//(1024*1024)} MiB")
    if not data:
        raise ValueError("empty image")
    suffix = Path(source_name).suffix.lower()
    name = "image" + suffix
    boundary = "truehero-" + uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
        f'Content-Type: {mimetypes.guess_type(name)[0] or "application/octet-stream"}\r\n\r\n'
    ).encode()
    accepted = json_request(
        api + "/api/add",
        head + data + f"\r\n--{boundary}--\r\n".encode(),
        "multipart/form-data; boundary=" + boundary,
    )
    accepted_at = time.monotonic()
    job_id = accepted["job_id"]
    deadline = accepted_at + task_timeout
    while time.monotonic() < deadline:
        job = json_request(api + "/api/jobs/" + job_id)
        if job["status"] == "failed":
            raise RuntimeError(f'job {job_id}: {job.get("error")}')
        if job["status"] == "completed":
            result = job["result"]
            finished = time.monotonic()
            return dict(
                status="completed",
                image_id=result["id"],
                job_id=job_id,
                result=result,
                upload_seconds=accepted_at - started,
                job_execution_seconds=job.get("duration_seconds"),
                job_wait_seconds=finished - accepted_at,
                client_elapsed_seconds=finished - started,
            )
        time.sleep(0.25)
    raise TimeoutError("job timed out: " + job_id)


def upload(path, api, task_timeout):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"image exceeds {MAX_BYTES//(1024*1024)} MiB")
    return upload_payload(path.name, path.read_bytes(), api, task_timeout)


def source_items(source, recursive):
    if source.is_file() and tarfile.is_tarfile(source):
        with tarfile.open(source, "r|*", bufsize=4 * 1024 * 1024) as archive:
            for member in archive:
                if (
                    not member.isfile()
                    or Path(member.name).suffix.lower() not in EXTENSIONS
                ):
                    continue
                if member.size > MAX_BYTES:
                    yield member.name, None, f"image exceeds {MAX_BYTES//(1024*1024)} MiB"
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    yield member.name, None, "could not read tar member"
                    continue
                with stream:
                    data = stream.read()
                if len(data) != member.size:
                    yield member.name, None, "truncated tar member"
                    continue
                yield member.name, data, None
    else:
        for path in paths(source, recursive):
            yield str(path.relative_to(source)), path, None


def upload_batch(batch, api, task_timeout):
    started = time.monotonic()
    valid = []
    rows = []
    for name, item, error in batch:
        if error:
            rows.append(dict(status="failed", source=name, error=error))
            continue
        data = item.read_bytes() if isinstance(item, Path) else item
        if len(data) > MAX_BYTES:
            rows.append(
                dict(
                    status="failed",
                    source=name,
                    error=f"image exceeds {MAX_BYTES//(1024*1024)} MiB",
                )
            )
            continue
        valid.append((name, data))
    if not valid:
        return rows
    boundary = "truehero-" + uuid.uuid4().hex
    parts = []
    for name, data in valid:
        filename = "image" + Path(name).suffix.lower()
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="images"; filename="{filename}"\r\n'
                f'Content-Type: {mimetypes.guess_type(filename)[0] or "application/octet-stream"}\r\n\r\n'
            ).encode()
            + data
            + b"\r\n"
        )
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    accepted = json_request(
        api + "/api/add/batch", body, "multipart/form-data; boundary=" + boundary
    )
    accepted_at = time.monotonic()
    job_id = accepted["job_id"]
    deadline = accepted_at + task_timeout
    while time.monotonic() < deadline:
        job = json_request(api + "/api/jobs/" + job_id)
        if job["status"] == "failed":
            raise RuntimeError("batch job %s: %s" % (job_id, job.get("error")))
        if job["status"] == "completed":
            results = job["result"]["items"]
            if len(results) != len(valid):
                raise ValueError("batch result count does not match input")
            finished = time.monotonic()
            rows.extend(
                dict(
                    status="completed",
                    source=name,
                    image_id=result["id"],
                    job_id=job_id,
                    result=result,
                    upload_seconds=(accepted_at - started) / len(valid),
                    job_execution_seconds=job.get("duration_seconds"),
                    job_wait_seconds=(finished - accepted_at) / len(valid),
                    client_elapsed_seconds=(finished - started) / len(valid),
                )
                for (name, _), result in zip(valid, results)
            )
            return rows
        time.sleep(0.25)
    raise TimeoutError("batch job timed out: " + job_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--api", required=True, help="Public user API base URL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="resume completed source paths from an earlier results.jsonl",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=1000)
    selection.add_argument(
        "--all", action="store_true", help="Import every supported image in source"
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--task-timeout", type=float, default=1800)
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()
    if min(args.limit, args.concurrency, args.task_timeout, args.batch_size) <= 0:
        parser.error("limits and timeouts must be positive")
    source = args.source.resolve(strict=True)
    if not source.is_dir() and not (source.is_file() and tarfile.is_tarfile(source)):
        parser.error("--source must be a directory or tar archive")
    if not args.api.startswith(("http://", "https://")):
        parser.error("--api must be an HTTP URL")
    # Every run owns its output; resume is explicit and uses only its prior JSONL report.
    args.output.mkdir(parents=True, exist_ok=False)
    api = args.api.rstrip("/")
    started = time.monotonic()
    records = []
    done_sources = set()
    if args.resume_from:
        with args.resume_from.open(encoding="utf-8") as previous:
            for line in previous:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("status") == "completed" and row.get("source"):
                    records.append(row)
                    done_sources.add(row["source"])
    selected = len(records)
    iterator = iter(source_items(source, args.recursive))
    pending = {}
    with (
        (args.output / "results.jsonl").open("w", encoding="utf-8") as output,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        for row in records:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()

        def fill():
            nonlocal selected
            while len(pending) < args.concurrency and (
                args.all or selected < args.limit
            ):
                batch = []
                while len(batch) < args.batch_size and (
                    args.all or selected < args.limit
                ):
                    try:
                        item = next(iterator)
                    except StopIteration:
                        break
                    if item[0] in done_sources:
                        continue
                    batch.append(item)
                    selected += 1
                if not batch:
                    return
                future = pool.submit(upload_batch, batch, api, args.task_timeout)
                pending[future] = batch

        fill()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                batch = pending.pop(future)
                try:
                    rows = future.result()
                except Exception as exc:
                    rows = [
                        dict(status="failed", source=name, error=str(exc))
                        for name, _, _ in batch
                    ]
                for row in rows:
                    records.append(row)
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
            print(f"completed {len(records)} / selected {selected}", flush=True)
            fill()
    ok = [r for r in records if r["status"] == "completed"]
    job_durations = {}
    for row in ok:
        if row.get("job_id") and row.get("job_execution_seconds") is not None:
            job_durations.setdefault(row["job_id"], row["job_execution_seconds"])
    summary = dict(
        api=api,
        selected=selected,
        completed=len(ok),
        failed=len(records) - len(ok),
        unique_image_ids=len({r["image_id"] for r in ok}),
        image_already_present=sum(bool(r["result"].get("already_present")) for r in ok),
        feature_reused=sum(bool(r["result"].get("feature_reused")) for r in ok),
        index_reused=sum(bool(r["result"].get("index_reused")) for r in ok),
        model_ids=sorted({r["result"].get("model_id", "unknown") for r in ok}),
        client_wall_seconds=time.monotonic() - started,
        upload_seconds_per_image_mean=(
            statistics.mean(r["upload_seconds"] for r in ok) if ok else None
        ),
        client_elapsed_seconds_per_image_mean=(
            statistics.mean(r["client_elapsed_seconds"] for r in ok) if ok else None
        ),
        job_execution_seconds_by_job=job_durations,
        job_execution_seconds_per_image_mean=(
            (sum(job_durations.values()) / len(ok)) if ok else None
        ),
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
