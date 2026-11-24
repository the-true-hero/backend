"""Image add/search/delete workflows executed by the user task queue."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from backend.app.schemas import (
    AddResult,
    BatchAddItem,
    BatchAddResult,
    BatchDeleteResult,
    DeleteResult,
    OperationTiming,
    SearchResult,
    VectorDeleteResult,
    WorkflowResult,
)

if TYPE_CHECKING:
    from truehero.storage import S3Client

    from backend.app.feature_client import FeatureClient
    from backend.app.vector_repository import VectorRepository


@dataclass(frozen=True)
class ResolvedFeature:
    vector: list[float]
    model_id: str
    source: Literal["index", "inference"]
    reused: bool
    worker_seconds: Optional[float]


class ImageWorkflows:

    def __init__(
        self, features: FeatureClient, vectors: VectorRepository, images: S3Client
    ) -> None:
        self.features = features
        self.vectors = vectors
        self.images = images

    @property
    def model_id(self) -> str:
        return self.features.metadata().model_id

    def cleanup(self, kind: str, payload: Union[str, bytes]) -> None:
        """Delete temporary queries only after their terminal result is durable."""
        if kind.startswith("search:"):
            key = json.loads(payload)["key"]
            if key.startswith("queries/"):
                self.images.delete(key)

    def run(self, kind: str, payload: Union[str, bytes]) -> WorkflowResult:
        """Decode one queued task and dispatch its workflow."""
        value = json.loads(payload)
        if kind == "add_batch":
            return self.add_batch(value)
        if kind == "delete_batch":
            return self.delete_batch(value["ids"])
        if kind == "delete":
            return self.delete(value["id"])
        if kind.startswith("add:"):
            _, extension, _ = kind.split(":", 2)
            return self.add(value, extension)
        if kind.startswith("search:"):
            _, _, limit = kind.split(":", 2)
            return self.search(value, int(limit))
        raise ValueError("unsupported workflow task: " + kind)

    def _resolve_feature(self, ref: dict[str, Any]) -> ResolvedFeature:
        """Reuse an indexed vector, otherwise request GPU inference."""
        model_id = self.model_id
        indexed = self.vectors.get_feature(ref["id"], model_id)
        if indexed is not None and indexed.get("vector") is not None:
            return ResolvedFeature(
                vector=indexed["vector"],
                model_id=model_id,
                source="index",
                reused=True,
                worker_seconds=0,
            )
        task = self.features.infer([{"key": ref["key"], "id": ref["id"]}], model_id)
        item = task["result"]["items"][0]
        return ResolvedFeature(
            vector=item["vector"],
            model_id=model_id,
            source=item.get("feature_source", "inference"),
            reused=item.get("feature_reused", False),
            worker_seconds=task.get("duration_seconds"),
        )

    def add(self, ref: dict[str, Any], extension: str) -> AddResult:
        feature = self._resolve_feature(ref)
        image_id = ref["id"]
        filename = image_id + extension
        index_reused = feature.source == "index"
        vector_seconds = 0
        written = {"indexed": True}
        if not index_reused:
            started = perf_counter()
            written = self.vectors.upsert(
                image_id, feature.model_id, feature.vector, filename
            )
            vector_seconds = perf_counter() - started
        return AddResult(
            id=image_id,
            filename=filename,
            indexed=written.get("indexed", False),
            model_id=feature.model_id,
            feature_reused=feature.reused,
            feature_source=feature.source,
            index_reused=index_reused,
            already_present=ref["already_present"],
            timing=OperationTiming(
                feature_worker_seconds=feature.worker_seconds,
                vector_seconds=vector_seconds,
                qdrant_write_seconds=written.get("qdrant_write_seconds"),
            ),
        )

    def search(self, ref: dict[str, Any], limit: int) -> SearchResult:
        feature = self._resolve_feature(ref)
        started = perf_counter()
        result = self.vectors.search(feature.vector, feature.model_id, limit)
        vector_seconds = perf_counter() - started
        return SearchResult(
            results=result["results"],
            qdrant_search_seconds=result.get("qdrant_search_seconds"),
            timing=OperationTiming(
                feature_worker_seconds=feature.worker_seconds,
                vector_seconds=vector_seconds,
                qdrant_search_seconds=result.get("qdrant_search_seconds"),
            ),
        )

    def add_batch(self, refs: list[dict[str, Any]]) -> BatchAddResult:
        model_id = self.model_id
        unique_refs = list({r["id"]: r for r in refs}.values())
        indexed = self.vectors.get_features([r["id"] for r in unique_refs], model_id)
        needs_inference = [r for r in unique_refs if r["id"] not in indexed]
        inferred = {}
        if needs_inference:
            outcome = self.features.infer(
                [{"id": r["id"], "key": r["key"]} for r in needs_inference], model_id
            )["result"]
            inferred = {item["id"]: item for item in outcome["items"]}
        to_upsert = []
        results: dict[str, BatchAddItem] = {}
        for ref in unique_refs:
            image_id = ref["id"]
            if image_id in indexed:
                results[image_id] = BatchAddItem(
                    id=image_id,
                    model_id=model_id,
                    already_present=ref["already_present"],
                    indexed=True,
                    feature_source="index",
                    feature_reused=True,
                    index_reused=True,
                )
                continue
            item = inferred[image_id]
            vector = item["vector"]
            source = item["feature_source"]
            reused = item.get("feature_reused", False)
            results[image_id] = BatchAddItem(
                id=image_id,
                model_id=model_id,
                already_present=ref["already_present"],
                indexed=False,
                feature_source=source,
                feature_reused=reused,
                index_reused=False,
            )
            to_upsert.append(
                {"id": image_id, "filename": image_id + ref["ext"], "vector": vector}
            )
        if to_upsert:
            written = self.vectors.upsert_batch(to_upsert, model_id)
            for image_id in written["ids"]:
                results[image_id].indexed = True
        items = []
        for ref in refs:
            item = results[ref["id"]]
            # Repeated uploads retain each input's original presence flag.
            items.append(
                BatchAddItem(
                    id=item.id,
                    model_id=item.model_id,
                    already_present=ref["already_present"],
                    indexed=item.indexed,
                    feature_source=item.feature_source,
                    feature_reused=item.feature_reused,
                    index_reused=item.index_reused,
                )
            )
        return BatchAddResult(model_id=model_id, items=items)

    def delete_batch(self, ids: list[str]) -> BatchDeleteResult:
        vectors = self.vectors.delete_batch(ids)
        s3_objects = self.images.delete_many(ids)
        return BatchDeleteResult(
            deleted_ids=len(ids),
            deleted_vector_ids=vectors.get("deleted", 0),
            deleted_s3_objects=s3_objects,
        )

    def delete(self, image_id: str) -> DeleteResult:
        vector_result = VectorDeleteResult.model_validate(self.vectors.delete(image_id))
        self.images.delete(self.images.key(image_id))
        return DeleteResult(id=image_id, deleted=True, vector=vector_result)
