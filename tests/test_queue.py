"""Redis integration checks; use an isolated Redis via TRUEHERO_TEST_REDIS_URL."""

import os
import threading
import time
import unittest
import uuid
from unittest.mock import patch

import redis
from truehero.settings import queue_key_prefix
from truehero.task_queue.consumer import TaskConsumer
from truehero.task_queue.producer import TaskProducer


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("condition did not become true")


@unittest.skipUnless(
    os.environ.get("TRUEHERO_TEST_REDIS_URL"),
    "set TRUEHERO_TEST_REDIS_URL to an isolated Redis",
)
class QueueTests(unittest.TestCase):
    def setUp(self):
        self.client = redis.Redis.from_url(
            os.environ["TRUEHERO_TEST_REDIS_URL"], decode_responses=True
        )
        self.name = "review-" + uuid.uuid4().hex
        self.queues = []
        self.consumers = {}

    def tearDown(self):
        for consumer in self.consumers.values():
            self.assertTrue(consumer.close(timeout=5))
        for queue in self.queues:
            queue.close()
        keys = list(self.client.scan_iter(match=queue_key_prefix(self.name) + ":*"))
        if keys:
            self.client.delete(*keys)
        self.client.close()

    def queue(self, handler=None, workers=0, **kwargs):
        connection = kwargs.pop("connection", None)
        queue = TaskProducer(self.name, client=self.client, connection=connection)
        self.queues.append(queue)
        if handler is not None:
            consumer = TaskConsumer(queue, handler, workers=max(1, workers), **kwargs)
            self.consumers[queue] = consumer
            if workers:
                consumer.start()
            else:
                consumer._ensure_group()
        return queue

    def read(self, queue, consumer="first"):
        entries = self.client.xreadgroup(
            self.consumers[queue].group, consumer, {queue.stream: ">"}, count=1
        )
        return entries[0][1][0]

    def test_consumer_starts_explicitly_and_stopping_it_keeps_producer_usable(self):
        queue = self.queue()
        first = queue.submit("echo", b"first")
        consumer = TaskConsumer(queue, lambda kind, payload: payload.decode())
        self.consumers[queue] = consumer
        self.assertEqual(self.client.xinfo_groups(queue.stream), [])
        self.assertEqual(queue.get(first)["status"], "queued")
        consumer.start()
        self.assertEqual(queue.wait(first, 3)["result"], "first")
        with self.assertRaisesRegex(RuntimeError, "already started"):
            consumer.start()
        self.assertTrue(consumer.close())
        second = queue.submit("echo", b"second")
        self.assertEqual(queue.get(second)["status"], "queued")
        self.assertEqual(
            queue.monitor.metrics(include_workers=True)["worker_threads_live"], 0
        )
        replacement = TaskConsumer(queue, lambda kind, payload: payload.decode())
        self.consumers[queue] = replacement
        replacement.start()
        self.assertEqual(queue.wait(second, 3)["result"], "second")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            consumer.start()

    def test_consumer_rejects_invalid_configuration_before_start(self):
        queue = self.queue()
        with self.assertRaises(ValueError):
            TaskConsumer(queue, None)
        with self.assertRaises(ValueError):
            TaskConsumer(queue, lambda *args: None, workers=0)

    def test_workflow_models_serialize_and_invalid_results_fail_the_job(self):
        import json
        from functools import partial
        from types import SimpleNamespace
        from unittest.mock import Mock

        from webapp.app.tasks import execute_workflow
        from webapp.app.workflows import ImageWorkflows

        features, vectors = Mock(), Mock()
        features.metadata.return_value = SimpleNamespace(model_id="model")
        vectors.get_feature.return_value = {"vector": [0.1] * 512}
        vectors.search.return_value = {
            "results": [{"id": "a" * 64, "filename": "a.png", "score": "bad-score"}],
            "qdrant_search_seconds": 0.01,
        }
        workflows = ImageWorkflows(features, vectors, Mock())
        queue = self.queue(partial(execute_workflow, workflows), workers=1)
        ref = {"id": "a" * 64, "key": "originals/" + "a" * 64, "already_present": True}
        good = queue.submit("add:.png:0", json.dumps(ref).encode())
        bad = queue.submit("search:.png:10", json.dumps(ref).encode())
        self.assertEqual(queue.wait(good, 3)["status"], "completed")
        failed = queue.wait(bad, 3)
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(failed["result"])
        self.assertIn("validation error for SearchResult", failed["error"])
        self.assertIn("results.0.score", failed["error"])
        result = queue.get(good)["result"]
        self.assertIsInstance(result, dict)
        self.assertTrue(result["index_reused"])
        self.assertEqual(
            result["timing"],
            {
                "feature_worker_seconds": 0,
                "vector_seconds": 0,
                "qdrant_write_seconds": None,
            },
        )
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(queue.monitor.metrics()["counts"]["completed"], 1)
        self.assertEqual(queue.monitor.metrics()["counts"]["failed"], 1)

    def test_utf8_payloads_are_stored_directly_and_callbacks_receive_original_bytes(
        self,
    ):
        import json

        executed, cleaned = [], []

        def handle(kind, payload):
            executed.append((kind, payload))
            return payload.decode("utf-8")

        queue = self.queue(
            handle, on_finished=lambda kind, payload: cleaned.append((kind, payload))
        )
        payloads = [
            b"",
            b"YWJj",  # Text resembling Base64 is still literal payload text.
            json.dumps(
                {"key": "queries/中文🌅", "message": "line one\nline two"},
                ensure_ascii=False,
            ).encode("utf-8"),
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                task_id = queue.submit("echo", payload)
                message_id, message = self.read(queue)
                self.assertEqual(message["payload"], payload.decode("utf-8"))
                self.consumers[queue]._run_message("first", message_id, message)
                self.assertEqual(queue.get(task_id)["result"], payload.decode("utf-8"))
        expected = [("echo", payload) for payload in payloads]
        self.assertEqual(executed, expected)
        self.assertEqual(cleaned, expected)
        self.assertEqual(self.client.xlen(queue.stream), 0)

    def test_invalid_utf8_is_rejected_before_queuing(self):
        queue = self.queue()
        with self.assertRaises(UnicodeDecodeError):
            queue.submit("echo", b"\xff\x00")
        self.assertEqual(self.client.xlen(queue.stream), 0)
        self.assertEqual(queue.monitor.metrics()["counts"]["queued"], 0)
        self.assertEqual(list(self.client.scan_iter(match=queue.prefix + ":job:*")), [])

    def test_results_errors_and_graceful_close(self):
        def handle(kind, payload):
            if kind == "fail":
                raise ValueError("expected failure")
            return payload.decode()

        queue = self.queue(handle, workers=2, result_ttl=60)
        good = queue.submit("echo", b"hello")
        bad = queue.submit("fail", b"x")
        eventually(lambda: queue.get(good)["status"] == "completed")
        eventually(lambda: queue.get(bad)["status"] == "failed")
        self.assertEqual(queue.get(good)["result"], "hello")
        self.assertNotIn("payload", queue.get(good))
        self.assertIn("expected failure", queue.get(bad)["error"])
        self.assertLessEqual(self.client.ttl(queue.task_key(good)), 60)
        self.assertTrue(self.consumers[queue].close())
        self.assertEqual(
            queue.monitor.metrics(include_workers=True)["worker_processes_live"], 0
        )
        queue.close()
        with self.assertRaises(RuntimeError):
            queue.submit("echo", b"closed")

    def test_feature_client_stream_roundtrip_and_stale_metadata(self):
        from truehero.features import FeatureMetadata, InferenceRequest
        from truehero.settings import QueueSettings

        from webapp.app.feature_client import FeatureClient

        metadata = FeatureMetadata(model_id="model", preprocessing="small_288")

        def handle(kind, payload):
            request = InferenceRequest.model_validate_json(payload)
            return {
                "model_id": request.model_id,
                "items": [
                    {
                        "id": item.id,
                        "vector": [0.1] * 512,
                        "feature_source": "inference",
                        "feature_reused": False,
                    }
                    for item in request.items
                ],
            }

        queue = self.queue(
            handle,
            workers=1,
            connection=QueueSettings("", "cuda:0"),
            worker_metadata=metadata.model_dump(),
        )
        client = FeatureClient(queue=queue)
        eventually(lambda: queue.monitor.live_workers())
        self.assertEqual(client.metadata(), metadata)
        result = client.infer(
            [{"id": "a" * 64, "key": "originals/" + "a" * 64}], "model", timeout=3
        )
        self.assertEqual(len(result["result"]["items"][0]["vector"]), 512)
        self.assertTrue(self.consumers[queue].close())
        with self.assertRaises(RuntimeError):
            client.metadata()
        import json

        self.client.hset(
            queue.prefix + ":workers",
            "stale",
            json.dumps(
                {
                    "heartbeat": time.time() - 60,
                    "device": "cuda:0",
                    "metadata": metadata.model_dump(),
                }
            ),
        )
        with self.assertRaises(RuntimeError):
            client.metadata()

    def test_stream_wait_fanout_late_subscription_and_expired_event(self):
        from concurrent.futures import ThreadPoolExecutor

        queue = self.queue(lambda *args: "result", result_ttl=60)
        task_id = queue.submit("echo", b"x")
        with ThreadPoolExecutor(3) as pool:
            waits = [pool.submit(queue.wait, task_id, 3) for _ in range(3)]
            time.sleep(0.1)
            message_id, message = self.read(queue)
            self.consumers[queue]._run_message("first", message_id, message)
            self.assertTrue(all(f.result()["result"] == "result" for f in waits))
        self.assertEqual(self.client.xlen(queue.completion_key(task_id)), 1)
        self.assertGreater(self.client.ttl(queue.completion_key(task_id)), 0)
        self.assertEqual(queue.wait(task_id, 0)["result"], "result")
        self.client.delete(queue.completion_key(task_id))
        self.assertEqual(queue.wait(task_id, 0)["result"], "result")

    def test_stream_wait_timeout_missing_failure_and_subscription_race(self):
        queue = self.queue(lambda *args: (_ for _ in ()).throw(ValueError("bad")))
        task_id = queue.submit("fail", b"x")
        self.assertIsNone(queue.wait("missing", 1))
        self.assertEqual(queue.wait(task_id, 0.01)["status"], "queued")
        original = queue.client.xread

        def finish_before_subscribe(*args, **kwargs):
            message_id, message = self.read(queue)
            self.consumers[queue]._run_message("first", message_id, message)
            return original(*args, **kwargs)

        with patch.object(queue.client, "xread", side_effect=finish_before_subscribe):
            self.assertEqual(queue.wait(task_id, 2)["status"], "failed")

    def test_wait_recovers_after_redis_disconnect(self):
        queue = self.queue(lambda *args: "ok")
        task_id = queue.submit("echo", b"x")
        original = queue.client.hget
        calls = []

        def reconnect(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise redis.ConnectionError("disconnected")
            return original(*args, **kwargs)

        message_id, message = self.read(queue)
        self.consumers[queue]._run_message("first", message_id, message)
        with patch.object(queue.client, "hget", side_effect=reconnect):
            self.assertEqual(queue.wait(task_id, 2)["result"], "ok")
        self.assertEqual(len(calls), 2)

    def test_persistence_failure_does_not_acknowledge(self):
        calls = []
        queue = self.queue(lambda *args: calls.append(1) or "result")
        task_id = queue.submit("echo", b"x")
        message_id, message = self.read(queue)
        with patch.object(
            self.consumers[queue],
            "_finish",
            side_effect=redis.ConnectionError("write failed"),
        ):
            with self.assertRaises(redis.ConnectionError):
                self.consumers[queue]._run_message("first", message_id, message)
        self.assertEqual(
            self.client.xpending(queue.stream, self.consumers[queue].group)["pending"],
            1,
        )
        self.client.xclaim(
            queue.stream, self.consumers[queue].group, "second", 0, [message_id]
        )
        self.consumers[queue]._run_message("second", message_id, message)
        self.assertEqual(calls, [1, 1])
        self.assertEqual(queue.get(task_id)["status"], "completed")
        self.assertEqual(
            self.client.xpending(queue.stream, self.consumers[queue].group)["pending"],
            0,
        )
        self.assertEqual(queue.monitor.metrics()["counts"]["completed"], 1)

    def test_terminal_replay_does_not_execute_or_count_twice(self):
        calls = []
        queue = self.queue(lambda *args: calls.append(1) or "ok")
        task_id = queue.submit("echo", b"x")
        message_id, message = self.read(queue)
        self.consumers[queue]._run_message("first", message_id, message)
        self.client.xadd(queue.stream, message)
        replay_id, replay = self.read(queue)
        self.consumers[queue]._run_message("first", replay_id, replay)
        self.assertEqual(calls, [1])
        self.assertEqual(queue.get(task_id)["result"], "ok")
        self.assertEqual(queue.monitor.metrics()["counts"]["completed"], 1)

    def test_old_owner_cannot_overwrite_new_owner(self):
        queue = self.queue(lambda *args: None)
        task_id = queue.submit("echo", b"x")
        old = self.consumers[queue]._claim_task("old", task_id)
        new = self.consumers[queue]._claim_task("new", task_id)
        self.assertFalse(
            self.consumers[queue]._finish(old, "completed", "old", None, 1, "old")
        )
        self.assertEqual(queue.get(task_id)["worker_id"], "new")
        self.assertEqual(self.client.xlen(queue.completion_key(task_id)), 0)
        self.assertTrue(
            self.consumers[queue]._finish(new, "completed", "new", None, 1, "new")
        )
        self.assertEqual(queue.get(task_id)["result"], "new")
        self.assertEqual(queue.monitor.metrics()["counts"]["running"], 0)

    def test_idle_heartbeat_and_active_lease(self):
        release, entered = threading.Event(), threading.Event()

        def handle(*args):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test stalled")
            return "ok"

        with patch("truehero.task_queue.consumer.HEARTBEAT_SECONDS", 0.03):
            queue = self.queue(handle, workers=1)
            first = eventually(
                lambda: queue.monitor.metrics(include_workers=True)["workers"]
            )[0]["heartbeat"]
            eventually(
                lambda: queue.monitor.metrics(include_workers=True)["workers"][0][
                    "heartbeat"
                ]
                > first
            )
            task_id = queue.submit("echo", b"x")
            self.assertTrue(entered.wait(2))
            try:
                time.sleep(0.2)
                reclaimed = self.client.xautoclaim(
                    queue.stream, self.consumers[queue].group, "intruder", 100, "0-0"
                )
                self.assertEqual(reclaimed[1], [])
            finally:
                release.set()
            eventually(lambda: queue.get(task_id)["status"] == "completed")
            self.assertTrue(self.consumers[queue].close())

    def test_abandoned_message_is_reclaimed(self):
        queue = self.queue(lambda *args: "recovered")
        task_id = queue.submit("echo", b"x")
        message_id, _ = self.read(queue)
        self.client.xclaim(
            queue.stream,
            self.consumers[queue].group,
            "crashed",
            0,
            [message_id],
            idle=1000,
        )
        with patch("truehero.task_queue.consumer.RECLAIM_IDLE_MS", 10):
            worker = self.queue(lambda *args: "recovered", workers=1)
            eventually(lambda: worker.get(task_id)["status"] == "completed")
            self.assertEqual(worker.get(task_id)["result"], "recovered")

    def test_cleanup_after_commit_is_retried_without_reexecuting_handler(self):
        calls, cleanups = [], []

        def cleanup(kind, payload):
            cleanups.append((kind, payload))
            if len(cleanups) == 1:
                raise RuntimeError("temporary storage outage")

        queue = self.queue(lambda *args: calls.append(1) or "ok", on_finished=cleanup)
        task_id = queue.submit("search", "queries/中文".encode("utf-8"))
        message_id, message = self.read(queue)
        with self.assertRaises(RuntimeError):
            self.consumers[queue]._run_message("first", message_id, message)
        self.assertEqual(queue.get(task_id)["status"], "completed")
        self.assertEqual(
            self.client.xpending(queue.stream, self.consumers[queue].group)["pending"],
            1,
        )
        self.client.xclaim(
            queue.stream, self.consumers[queue].group, "second", 0, [message_id]
        )
        self.consumers[queue]._run_message("second", message_id, message)
        self.assertEqual(calls, [1])
        self.assertEqual(cleanups, [("search", "queries/中文".encode("utf-8"))] * 2)
        self.assertEqual(
            self.client.xpending(queue.stream, self.consumers[queue].group)["pending"],
            0,
        )
