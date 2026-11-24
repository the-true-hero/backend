"""Workflows invoke the local repository and preserve ordering and cleanup."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from truehero.storage import S3Client

from backend.app.schemas import (
    AddResult,
    BatchAddResult,
    BatchDeleteResult,
    DeleteResult,
    SearchResult,
)
from backend.app.tasks import execute_workflow
from backend.app.workflows import ImageWorkflows


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.features = Mock()
        self.features.metadata.return_value = SimpleNamespace(model_id="model")
        self.vectors = Mock()
        self.images = Mock(spec=S3Client)
        self.images.key.side_effect = S3Client.key
        self.workflows = ImageWorkflows(self.features, self.vectors, self.images)
        self.ref = {
            "id": "a" * 64,
            "key": "originals/" + "a" * 64,
            "already_present": False,
            "ext": ".png",
        }
        self.item = {
            "id": self.ref["id"],
            "vector": [0.1] * 512,
            "feature_source": "inference",
            "feature_reused": False,
        }
        self.features.infer.return_value = {
            "result": {"model_id": "model", "items": [self.item]},
            "duration_seconds": 0.01,
        }

    def test_add_and_search_invoke_repository_without_child_queue(self):
        self.vectors.get_feature.return_value = None
        self.vectors.upsert.return_value = {"indexed": True}
        result = self.workflows.run("add:.png:0", json.dumps(self.ref).encode())
        self.assertIsInstance(result, AddResult)
        self.assertTrue(result.indexed)
        self.vectors.upsert.assert_called_once_with(
            self.ref["id"], "model", self.item["vector"], self.ref["id"] + ".png"
        )
        self.assertIn("vector_seconds", result.timing.model_dump(exclude_unset=True))
        self.vectors.get_feature.return_value = {"vector": self.item["vector"]}
        self.vectors.search.return_value = {"results": []}
        self.features.infer.reset_mock()
        result = self.workflows.run("search:.png:5", json.dumps(self.ref).encode())
        self.assertIsInstance(result, SearchResult)
        self.features.infer.assert_not_called()
        self.vectors.search.assert_called_once_with(self.item["vector"], "model", 5)
        self.assertEqual(result.timing.feature_worker_seconds, 0)

    def test_repeated_add_skips_inference_and_write(self):
        self.vectors.get_feature.return_value = {"vector": self.item["vector"]}
        result = self.workflows.run("add:.webp:0", json.dumps(self.ref))
        self.features.infer.assert_not_called()
        self.vectors.upsert.assert_not_called()
        self.assertTrue(result.indexed)
        self.assertTrue(result.index_reused)
        self.assertTrue(result.feature_reused)
        self.assertEqual(result.filename, self.ref["id"] + ".webp")
        self.assertEqual(
            result.timing.model_dump(exclude_unset=True),
            {
                "feature_worker_seconds": 0,
                "vector_seconds": 0,
                "qdrant_write_seconds": None,
            },
        )

    def test_unindexed_search_preserves_inference_metadata_and_timing(self):
        self.vectors.get_feature.return_value = {"vector": None}
        self.vectors.search.return_value = {
            "results": [],
            "qdrant_search_seconds": 0.02,
        }
        with patch("backend.app.workflows.perf_counter", side_effect=[1.0, 1.25]):
            result = self.workflows.run("search:.png:7", json.dumps(self.ref).encode())
        self.features.infer.assert_called_once_with(
            [{"id": self.ref["id"], "key": self.ref["key"]}], "model"
        )
        self.features.metadata.assert_called_once()
        self.vectors.search.assert_called_once_with(self.item["vector"], "model", 7)
        self.assertEqual(
            result.timing.model_dump(exclude_unset=True),
            {
                "feature_worker_seconds": 0.01,
                "vector_seconds": 0.25,
                "qdrant_search_seconds": 0.02,
            },
        )

    def test_invalid_task_and_inference_failure_do_not_write_vectors(self):
        with self.assertRaisesRegex(ValueError, "unsupported workflow"):
            self.workflows.run("unknown:.png:10", b"{}")
        self.features.metadata.assert_not_called()
        self.vectors.get_feature.assert_not_called()
        self.vectors.get_feature.return_value = None
        self.features.infer.side_effect = RuntimeError("GPU unavailable")
        with self.assertRaisesRegex(RuntimeError, "GPU unavailable"):
            self.workflows.run("add:.png:0", json.dumps(self.ref).encode())
        self.vectors.upsert.assert_not_called()
        self.vectors.search.assert_not_called()

    def test_batch_reuses_index_and_preserves_duplicate_input_order(self):
        indexed_ref = {**self.ref, "id": "b" * 64}
        self.vectors.get_features.return_value = {
            indexed_ref["id"]: {"vector": [0.2] * 512}
        }
        self.vectors.upsert_batch.return_value = {"ids": [self.ref["id"]]}
        result = self.workflows.add_batch(
            [indexed_ref, self.ref, {**self.ref, "already_present": True}]
        )
        self.assertIsInstance(result, BatchAddResult)
        self.assertEqual(
            [item.id for item in result.items],
            [indexed_ref["id"], self.ref["id"], self.ref["id"]],
        )
        self.assertTrue(result.items[0].index_reused)
        self.assertEqual(
            [item.already_present for item in result.items], [False, False, True]
        )
        self.assertEqual(len(self.vectors.upsert_batch.call_args.args[0]), 1)
        self.features.infer.assert_called_once_with(
            [{"id": self.ref["id"], "key": self.ref["key"]}], "model"
        )

    def test_delete_failure_preserves_original_and_fails_parent_workflow(self):
        self.vectors.delete.side_effect = RuntimeError("Qdrant unavailable")
        with patch.object(self.images, "delete") as delete:
            with self.assertRaisesRegex(RuntimeError, "Qdrant"):
                self.workflows.delete(self.ref["id"])
            delete.assert_not_called()
        self.vectors.delete_batch.return_value = {"deleted": 1}
        with patch.object(self.images, "delete_many", return_value=1) as delete_many:
            result = self.workflows.delete_batch([self.ref["id"]])
            self.assertIsInstance(result, BatchDeleteResult)
            self.assertEqual(result.deleted_vector_ids, 1)
            delete_many.assert_called_once_with([self.ref["id"]])

    def test_delete_returns_model_and_queue_adapter_preserves_json_shape(self):
        from pydantic import ValidationError

        vector = {"id": self.ref["id"], "deleted": True, "qdrant_delete_seconds": 0.01}
        self.vectors.delete.return_value = vector
        with patch.object(self.images, "delete"):
            result = self.workflows.delete(self.ref["id"])
            self.assertIsInstance(result, DeleteResult)
            self.assertEqual(result.vector.id, self.ref["id"])
            serialized = execute_workflow(
                self.workflows, "delete", json.dumps({"id": self.ref["id"]})
            )
        self.assertEqual(
            serialized, {"id": self.ref["id"], "deleted": True, "vector": vector}
        )
        self.assertEqual(json.loads(json.dumps(serialized)), serialized)
        self.vectors.delete.return_value = {**vector, "id": "bad"}
        with patch.object(self.images, "delete") as delete:
            with self.assertRaises(ValidationError):
                self.workflows.delete(self.ref["id"])
            delete.assert_not_called()
