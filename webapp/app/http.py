"""JSON request, response and upstream HTTP helpers."""

from __future__ import annotations

import json
from typing import Any, Optional, Union
from urllib.error import HTTPError
from urllib.request import Request as URLRequest
from urllib.request import urlopen

from fastapi import Request
from fastapi.responses import JSONResponse
from truehero.task_queue.producer import TaskProducer
from truehero.task_queue.types import TaskRecord


def json_response(status: int, value: Any) -> JSONResponse:
    return JSONResponse(value, status_code=status)


def error_response(status: int, message: str) -> JSONResponse:
    return json_response(status, {"error": str(message)})


def proxy_json(
    url: str,
    method: str = "GET",
    value: Optional[dict[str, Any]] = None,
    timeout: float = 30,
) -> tuple[int, dict[str, Any]]:
    body = None if value is None else json.dumps(value).encode("utf-8")
    req = URLRequest(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body else {},
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except HTTPError as exc:
        try:
            payload = json.loads(exc.read() or b"{}")
        except Exception:
            payload = {"detail": str(exc)}
        return exc.code, payload


async def wait_for_job(
    queue: TaskProducer,
    job_id: str,
    wait: bool = False,
    timeout: float = 900,
    request: Optional[Request] = None,
) -> Union[TaskRecord, JSONResponse]:
    """Wait on completion events in bounded slices so disconnects can cancel."""
    import time

    from starlette.concurrency import run_in_threadpool

    deadline = time.monotonic() + min(900, max(1, timeout))
    while True:
        if request is not None and await request.is_disconnected():
            return error_response(499, "client disconnected")
        job = await run_in_threadpool(queue.get, job_id)
        if job is None:
            return error_response(404, "job not found")
        if (
            not wait
            or job["status"] in ("completed", "failed")
            or time.monotonic() >= deadline
        ):
            return job
        await run_in_threadpool(
            queue.wait, job_id, min(1, max(0, deadline - time.monotonic()))
        )
