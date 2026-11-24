"""Image/model-scoped vector operations backed by Qdrant."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from pydantic import TypeAdapter
from truehero.schemas import FeatureVector, ImageID, ModelID

from backend.app.qdrant import QdrantClient

IMAGE_ID = TypeAdapter(ImageID)
MODEL_ID = TypeAdapter(ModelID)
VECTOR = TypeAdapter(FeatureVector)


def validate_ids(image_ids: list[str], maximum: int) -> list[str]:
    if len(image_ids) > maximum:
        raise ValueError(f"batch exceeds {maximum} images")
    return list(dict.fromkeys(IMAGE_ID.validate_python(value) for value in image_ids))


def point_id(image_id: str, model_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, model_id + "/" + image_id))


class VectorRepository:

    def __init__(self, client: QdrantClient) -> None:
        self.client = client

    def get_feature(self, image_id: str, model_id: str) -> Optional[dict[str, Any]]:
        image_id = IMAGE_ID.validate_python(image_id)
        model_id = MODEL_ID.validate_python(model_id)
        result = self.client.request(
            "/points/scroll",
            "POST",
            {
                "filter": {
                    "must": [
                        {"key": "sha256", "match": {"value": image_id}},
                        {"key": "model_id", "match": {"value": model_id}},
                    ]
                },
                "limit": 1,
                "with_vector": True,
                "with_payload": True,
            },
        )
        points = result.get("result", {}).get("points", [])
        return points[0] if points else None

    def get_features(
        self, image_ids: list[str], model_id: str
    ) -> dict[str, dict[str, Any]]:
        model_id = MODEL_ID.validate_python(model_id)
        ids = validate_ids(image_ids, 128)
        if not ids:
            return {}
        result = self.client.request(
            "/points/scroll",
            "POST",
            {
                "filter": {
                    "must": [
                        {"key": "model_id", "match": {"value": model_id}},
                        {"key": "sha256", "match": {"any": ids}},
                    ]
                },
                "limit": len(ids),
                "with_vector": True,
                "with_payload": True,
            },
        )
        return {
            point["payload"]["sha256"]: {
                "vector": point["vector"],
                "filename": point["payload"].get("filename"),
            }
            for point in result.get("result", {}).get("points", [])
        }

    def upsert(
        self,
        image_id: str,
        model_id: str,
        vector: list[float],
        filename: Optional[str] = None,
    ) -> dict[str, Any]:
        vector = VECTOR.validate_python(vector)
        existing = self.get_feature(image_id, model_id)
        point = {
            "id": existing["id"] if existing else point_id(image_id, model_id),
            "vector": vector,
            "payload": {
                "sha256": image_id,
                "model_id": model_id,
                "filename": filename or image_id,
            },
        }
        result = self.client.request(
            "/points?wait=true", "PUT", {"points": [point]}, expected=(200, 201)
        )
        return {
            "id": image_id,
            "indexed": True,
            "qdrant_write_seconds": result.get("time"),
        }

    def upsert_batch(
        self, items: list[dict[str, Any]], model_id: str
    ) -> dict[str, Any]:
        model_id = MODEL_ID.validate_python(model_id)
        validate_ids([item["id"] for item in items], 128)
        if not items:
            return {"indexed": 0, "ids": []}
        points = []
        for item in items:
            image_id = item["id"]
            points.append(
                {
                    "id": point_id(image_id, model_id),
                    "vector": VECTOR.validate_python(item["vector"]),
                    "payload": {
                        "sha256": image_id,
                        "model_id": model_id,
                        "filename": item.get("filename", image_id),
                    },
                }
            )
        result = self.client.request(
            "/points?wait=true", "PUT", {"points": points}, expected=(200, 201)
        )
        return {
            "indexed": len(points),
            "ids": [i["payload"]["sha256"] for i in points],
            "qdrant_write_seconds": result.get("time"),
        }

    def delete(self, image_id: str) -> dict[str, Any]:
        image_id = IMAGE_ID.validate_python(image_id)
        result = self.client.request(
            "/points/delete?wait=true",
            "POST",
            {"filter": {"must": [{"key": "sha256", "match": {"value": image_id}}]}},
            expected=(200, 201),
        )
        return {
            "id": image_id,
            "deleted": True,
            "qdrant_delete_seconds": result.get("time"),
        }

    def delete_batch(self, image_ids: list[str]) -> dict[str, Any]:
        image_ids = validate_ids(image_ids, 1000)
        if not image_ids:
            return {"deleted": 0}
        result = self.client.request(
            "/points/delete?wait=true",
            "POST",
            {"filter": {"must": [{"key": "sha256", "match": {"any": image_ids}}]}},
            expected=(200, 201),
        )
        return {"deleted": len(image_ids), "qdrant_delete_seconds": result.get("time")}

    def search(self, vector: list[float], model_id: str, limit: int) -> dict[str, Any]:
        vector = VECTOR.validate_python(vector)
        model_id = MODEL_ID.validate_python(model_id)
        if not 1 <= limit <= 100:
            raise ValueError("search limit must be between 1 and 100")
        result = self.client.request(
            "/points/search",
            "POST",
            {
                "vector": vector,
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
                "filter": {"must": [{"key": "model_id", "match": {"value": model_id}}]},
            },
        )
        return {
            "results": [
                {
                    "id": p.get("payload", {}).get("sha256"),
                    "filename": p.get("payload", {}).get("filename"),
                    "score": p.get("score"),
                }
                for p in result.get("result", [])
            ],
            "qdrant_search_seconds": result.get("time"),
        }
