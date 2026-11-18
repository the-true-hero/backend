"""Inference task deduplication without loading a GPU model."""

import hashlib
import importlib
import io
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch


class InferenceTests(unittest.TestCase):
    def test_overlapping_requests_share_work_then_release_it(self):
        fake = SimpleNamespace(
            DEVICE="cuda:0", MODEL="test", MODEL_ID="test", embedding_batch=None
        )
        data = b"image"
        image_id = hashlib.sha256(data).hexdigest()
        with patch.dict(sys.modules, {"embed.inference": fake}):
            sys.modules.pop("embed.worker", None)
            worker = importlib.import_module("embed.worker")
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def infer(images):
            calls.append(len(images))
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test stalled")
            return [[1.0] * 512 for _ in images]

        item = {"id": image_id, "key": "originals/" + image_id}
        with (
            patch.object(
                worker.IMAGE_STORE,
                "get",
                side_effect=lambda key: {"Body": io.BytesIO(data)},
            ),
            patch.object(worker, "embedding_batch", side_effect=infer),
        ):
            with ThreadPoolExecutor(2) as pool:
                first = pool.submit(worker.infer_images, [item, item])
                self.assertTrue(entered.wait(2))
                second = pool.submit(worker.infer_images, [item])
                try:
                    time.sleep(0.05)
                finally:
                    release.set()
                self.assertEqual(len(first.result()), 2)
                self.assertTrue(second.result()[0]["feature_reused"])
            self.assertEqual(calls, [1])
            self.assertFalse(worker._INFLIGHT)
            worker.infer_images([item])
            self.assertEqual(calls, [1, 1])
        with patch.object(
            worker, "download_image", side_effect=RuntimeError("download failed")
        ):
            with self.assertRaises(RuntimeError):
                worker.infer_images([item])
        self.assertFalse(worker._INFLIGHT)
        sys.modules.pop("embed.worker", None)

    def test_worker_sigterm_drains_queue(self):
        import subprocess

        code = """
import sys
from types import SimpleNamespace
sys.modules["embed.inference"] = SimpleNamespace(DEVICE="cuda:0", MODEL="test", MODEL_ID="test", embedding_batch=None)
class Queue:
    def __init__(self, *args, **kwargs):
        print("queue ready", flush=True)
    def close(self):
        print("queue closed", flush=True)
class Consumer:
    def __init__(self, *args, **kwargs):
        pass
    def start(self):
        pass
    def close(self):
        return True
from embed import worker
worker.TaskProducer = Queue
worker.TaskConsumer = Consumer
worker.main()
"""
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for _ in range(2):
                self.assertTrue(process.stdout.readline())
            # The queue constructor prints before signal handlers are registered.
            time.sleep(0.1)
            process.terminate()
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 0, stderr)
            self.assertIn("queue closed", stdout)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_worker_health_requires_its_own_fresh_cuda_heartbeat(self):
        import json
        from unittest.mock import Mock

        from embed.health import worker_is_alive

        client = Mock()
        client.hvals.return_value = [
            json.dumps({"host": "other", "device": "cuda:0", "heartbeat": 100})
        ]
        self.assertFalse(worker_is_alive(client, hostname="self", now=100))
        client.hvals.return_value = [
            json.dumps({"host": "self", "device": "cuda:0", "heartbeat": 80})
        ]
        self.assertFalse(worker_is_alive(client, hostname="self", now=100))
        client.hvals.return_value = [
            json.dumps({"host": "self", "device": "cpu", "heartbeat": 100})
        ]
        self.assertFalse(worker_is_alive(client, hostname="self", now=100))
        client.hvals.return_value = [
            json.dumps({"host": "self", "device": "cuda:0", "heartbeat": 100})
        ]
        self.assertTrue(worker_is_alive(client, hostname="self", now=100))
