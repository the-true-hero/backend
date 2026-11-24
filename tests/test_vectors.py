"""Boundaries between Qdrant transport, vector operations and task dispatch."""

from unittest import TestCase
from unittest.mock import Mock, patch

from backend.app.qdrant import QdrantClient
from backend.app.vector_repository import VectorRepository, point_id


class VectorClientTests(TestCase):
    def test_create_collection_and_status_errors(self):
        client = QdrantClient("http://qdrant/", "images", 512)
        with patch(
            "backend.app.qdrant.proxy_json", side_effect=[(404, {}), (201, {})]
        ) as request:
            client.ensure_collection()
        self.assertEqual(
            request.call_args.args,
            (
                "http://qdrant/collections/images",
                "PUT",
                {"vectors": {"size": 512, "distance": "Cosine"}},
            ),
        )
        with patch(
            "backend.app.qdrant.proxy_json", return_value=(503, {"error": "unavailable"})
        ):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                client.collection_info()

    def test_collection_name_is_a_single_url_component(self):
        client = QdrantClient("http://qdrant/", "images/archive")
        self.assertEqual(
            client.collection_url, "http://qdrant/collections/images%2Farchive"
        )


class VectorRepositoryTests(TestCase):
    def test_upsert_preserves_existing_point_id(self):
        client = Mock()
        client.request.side_effect = [
            {"result": {"points": [{"id": "existing"}]}},
            {"time": 0.01},
        ]
        result = VectorRepository(client).upsert(
            "a" * 64, "model", [0.1] * 512, "file.png"
        )
        self.assertTrue(result["indexed"])
        point = client.request.call_args.args[2]["points"][0]
        self.assertEqual(point["id"], "existing")
        self.assertEqual(point["payload"]["model_id"], "model")

    def test_batch_write_uses_deterministic_model_scoped_ids(self):
        client = Mock()
        client.request.return_value = {"time": 0.01}
        image_id = "a" * 64
        VectorRepository(client).upsert_batch(
            [{"id": image_id, "vector": [0.1] * 512}], "model"
        )
        point = client.request.call_args.args[2]["points"][0]
        self.assertEqual(point["id"], point_id(image_id, "model"))
        self.assertNotEqual(point_id(image_id, "model"), point_id(image_id, "another"))

    def test_search_filters_the_model_and_maps_results(self):
        client = Mock()
        client.request.return_value = {
            "result": [
                {"payload": {"sha256": "a" * 64, "filename": "a.png"}, "score": 1}
            ],
            "time": 0.01,
        }
        result = VectorRepository(client).search([0.1] * 512, "model", 5)
        body = client.request.call_args.args[2]
        self.assertEqual(
            body["filter"], {"must": [{"key": "model_id", "match": {"value": "model"}}]}
        )
        self.assertEqual(result["results"][0]["id"], "a" * 64)

    def test_invalid_vectors_and_ids_never_reach_qdrant(self):
        client = Mock()
        repository = VectorRepository(client)
        for call in (
            lambda: repository.upsert("a" * 64, "m", [1]),
            lambda: repository.search([float("nan")] * 512, "m", 10),
            lambda: repository.search([1] * 512, "", 10),
            lambda: repository.delete("bad"),
            lambda: repository.get_features(["bad"], "m"),
            lambda: repository.upsert_batch(
                [{"id": "a" * 64, "vector": [float("inf")] * 512}], "m"
            ),
        ):
            with self.assertRaises(ValueError):
                call()
        client.request.assert_not_called()

    def test_batch_lookup_and_delete_are_model_scoped_or_cover_all_models(self):
        client = Mock()
        client.request.return_value = {"result": {"points": []}}
        repository = VectorRepository(client)
        image_id = "a" * 64
        self.assertEqual(repository.get_features([image_id, image_id], "model"), {})
        body = client.request.call_args.args[2]
        self.assertEqual(body["filter"]["must"][0]["match"]["value"], "model")
        self.assertEqual(body["limit"], 1)
        repository.delete_batch([image_id, image_id])
        self.assertEqual(
            client.request.call_args.args[2]["filter"],
            {"must": [{"key": "sha256", "match": {"any": [image_id]}}]},
        )
