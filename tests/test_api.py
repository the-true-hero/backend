"""HTTP contract checks with in-memory queues and stubbed backend calls."""

import importlib
import json
import os
import unittest
from unittest.mock import patch

import httpx

os.environ.setdefault("QDRANT_URL", "http://qdrant.test")


class MemoryQueue:
    def __init__(self):
        self.jobs = []

    def submit(self, kind, payload):
        self.jobs.append((kind, payload))
        return "job-1"

    def get(self, job_id):
        if job_id == "missing":
            return None
        return {
            "id": job_id,
            "kind": "search:.png:10",
            "status": "completed",
            "result": {
                "results": [],
                "qdrant_search_seconds": 0.01,
                "timing": {
                    "feature_worker_seconds": 0,
                    "vector_seconds": 0.02,
                    "qdrant_search_seconds": 0.01,
                },
            },
            "error": None,
            "created_at": 1.0,
            "updated_at": 2.0,
            "duration_seconds": 1.0,
            "worker_id": "test-worker",
        }

    def metrics(self, **kwargs):
        return {}


class APITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.user = importlib.import_module("backend.app.api")
        self.user.QUEUE = MemoryQueue()
        self.clients = []

    async def asyncTearDown(self):
        for client in self.clients:
            await client.aclose()

    def client(self, app):
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.clients.append(client)
        return client

    async def test_only_public_api_is_exposed(self):
        client = self.client(self.user.app)
        self.assertEqual((await client.get("/")).status_code, 404)
        response = await client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            any(path.startswith("/v1/") for path in response.json()["paths"])
        )
        self.assertEqual(self.user.settings.port, 8100)

    async def test_openapi_has_typed_json_requests_and_responses(self):
        spec = (await self.client(self.user.app).get("/openapi.json")).json()
        for path, operations in spec["paths"].items():
            for method in ("get", "post"):
                if method not in operations:
                    continue
                operation = operations[method]
                code = "202" if method == "post" else "200"
                schema = operation["responses"][code]["content"]["application/json"][
                    "schema"
                ]
                self.assertIn("$ref", schema, (path, schema))
        delete = spec["paths"]["/api/delete"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        self.assertTrue(delete["$ref"].endswith("/DeleteImageRequest"))
        job = spec["components"]["schemas"]["WorkflowJob"]
        self.assertIn("anyOf", job["properties"]["result"])

    async def test_delete_alias_deduplication_and_bad_json_contract(self):
        client = self.client(self.user.app)
        image_id = "a" * 64
        for body in (
            {"id": image_id},
            {"image_id": image_id},
            {"id": None, "image_id": image_id},
            {"id": "", "image_id": image_id},
        ):
            response = await client.post("/api/delete", json=body)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(json.loads(self.user.QUEUE.jobs[-1][1]), {"id": image_id})
        response = await client.post(
            "/api/delete/batch", json={"ids": [image_id, image_id]}
        )
        self.assertEqual(response.json()["images"], 1)
        self.assertEqual(json.loads(self.user.QUEUE.jobs[-1][1]), {"ids": [image_id]})
        submitted = len(self.user.QUEUE.jobs)
        for body in ([], {"id": 12}, {}, {"ids": [image_id] * 1001}):
            path = (
                "/api/delete/batch"
                if isinstance(body, dict) and "ids" in body
                else "/api/delete"
            )
            self.assertEqual((await client.post(path, json=body)).status_code, 400)
        self.assertEqual(
            (
                await client.post(
                    "/api/delete",
                    content=b"{",
                    headers={"Content-Type": "application/json"},
                )
            ).status_code,
            400,
        )
        self.assertEqual(len(self.user.QUEUE.jobs), submitted)
        self.assertEqual((await client.get("/image/bad-id")).status_code, 400)
        self.assertEqual((await client.post("/api/search")).status_code, 422)

    async def test_job_responses_preserve_shape_and_reject_invalid_results(self):
        from fastapi.exceptions import ResponseValidationError

        client = self.client(self.user.app)
        response = await client.get("/api/jobs/done")
        self.assertEqual(response.json(), self.user.QUEUE.get("done"))
        self.assertNotIn("qdrant_write_seconds", response.json()["result"]["timing"])
        with patch.object(
            self.user.QUEUE,
            "get",
            return_value={
                **self.user.QUEUE.get("done"),
                "result": {"results": "invalid"},
            },
        ):
            with self.assertRaises(ResponseValidationError):
                await client.get("/api/jobs/done")

    async def test_legacy_job_timing_preserves_persisted_fields(self):
        job = self.user.QUEUE.get("old-job")
        timing = job["result"]["timing"]
        timing["vector_worker_seconds"] = timing.pop("vector_seconds")
        with patch.object(self.user.QUEUE, "get", return_value=job):
            response = await self.client(self.user.app).get("/api/jobs/old-job")
            self.assertEqual(response.json(), job)
            self.assertNotIn("vector_seconds", response.json()["result"]["timing"])

    async def test_stream_wait_endpoints_and_disconnection(self):
        from unittest.mock import AsyncMock, Mock

        from backend.app.http import wait_for_job

        client = self.client(self.user.app)
        self.assertEqual(
            (await client.get("/api/jobs/done/wait")).json()["status"], "completed"
        )
        self.assertEqual((await client.get("/api/jobs/missing/wait")).status_code, 404)
        queue = Mock()
        request = Mock(is_disconnected=AsyncMock(return_value=True))
        response = await wait_for_job(queue, "id", wait=True, request=request)
        self.assertEqual(response.status_code, 499)
        queue.get.assert_not_called()

    async def test_stats_use_qdrant_directly_and_report_unavailability(self):
        client = self.client(self.user.app)
        with patch.object(
            self.user.QDRANT,
            "collection_info",
            return_value={
                "points_count": 12,
                "indexed_vectors_count": 8,
                "status": "green",
            },
        ):
            response = await client.get("/api/stats")
            self.assertEqual(response.json()["images"], 12)
        with patch.object(
            self.user.QDRANT,
            "collection_info",
            side_effect=RuntimeError("backend failed"),
        ):
            response = await client.get("/api/stats")
            self.assertEqual(response.status_code, 503)

    async def test_invalid_delete_is_rejected_before_workflow_submission(self):
        client = self.client(self.user.app)
        for path, body in (
            ("/api/delete", {"id": "bad"}),
            ("/api/delete/batch", {"ids": []}),
            ("/api/delete/batch", {"ids": ["bad"]}),
        ):
            self.assertEqual((await client.post(path, json=body)).status_code, 400)
        self.assertEqual(self.user.QUEUE.jobs, [])
