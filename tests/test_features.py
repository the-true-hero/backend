"""Feature protocol checks without loading Torch or running inference."""

import unittest
from unittest.mock import Mock

from pydantic import ValidationError
from truehero.features import FeatureMetadata, InferenceRequest

from webapp.app.feature_client import FeatureClient


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.queue = Mock()
        self.queue.submit.return_value = "task-id"
        self.client = FeatureClient(queue=self.queue)
        self.ref = {"id": "a" * 64, "key": "originals/" + "a" * 64}

    def test_metadata_requires_live_consistent_gpu_workers(self):
        metadata = FeatureMetadata(
            model_id="model", preprocessing="small_288"
        ).model_dump()
        worker = {"device": "cuda:0", "metadata": metadata}
        self.queue.monitor.live_workers.return_value = [worker, worker]
        self.assertEqual(self.client.metadata().model_id, "model")
        for workers in (
            [],
            [{**worker, "device": "cpu"}],
            [worker, {**worker, "metadata": {**metadata, "model_id": "other"}}],
        ):
            self.queue.monitor.live_workers.return_value = workers
            with self.assertRaises(RuntimeError):
                self.client.metadata()

    def test_validated_requests_results_failure_and_timeout(self):
        item = {
            **self.ref,
            "vector": [0.1] * 512,
            "feature_source": "inference",
            "feature_reused": False,
        }
        result = {"model_id": "model", "items": [item]}
        self.queue.wait.return_value = {"status": "completed", "result": result}
        self.client.infer([self.ref], "model")
        kind, payload = self.queue.submit.call_args.args
        self.assertEqual(kind, "embedding_batch")
        self.assertEqual(
            InferenceRequest.model_validate_json(payload).model_id, "model"
        )
        for refs in ([], [{**self.ref, "key": "../bad"}], [{**self.ref, "id": "bad"}]):
            with self.assertRaises(ValidationError):
                self.client.infer(refs, "model")
        for value, error in (
            (None, RuntimeError),
            ({"status": "failed", "error": "bad"}, RuntimeError),
            ({"status": "running"}, TimeoutError),
            (
                {"status": "completed", "result": {**result, "model_id": "wrong"}},
                RuntimeError,
            ),
            ({"status": "completed", "result": {**result, "items": []}}, RuntimeError),
        ):
            self.queue.wait.return_value = value
            with self.assertRaises(error):
                self.client.infer([self.ref], "model")

    def test_worker_rejects_wrong_model_before_reading_images(self):
        import importlib
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        fake = SimpleNamespace(
            DEVICE="cuda:0", MODEL="test", MODEL_ID="model", embedding_batch=None
        )
        with patch.dict(sys.modules, {"embed.inference": fake}):
            sys.modules.pop("embed.worker", None)
            worker = importlib.import_module("embed.worker")
        request = InferenceRequest(model_id="wrong", items=[self.ref])
        with patch.object(worker, "infer_images") as infer:
            with self.assertRaisesRegex(ValueError, "model"):
                worker.handle_inference_task(
                    "embedding_batch", request.model_dump_json()
                )
            infer.assert_not_called()
        sys.modules.pop("embed.worker", None)
