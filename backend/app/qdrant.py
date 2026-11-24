"""Qdrant HTTP transport and collection lifecycle."""

from __future__ import annotations

import time
from typing import Any, Optional
from urllib.error import URLError
from urllib.parse import quote

from backend.app.http import proxy_json


class QdrantClient:
    def __init__(self, endpoint: str, collection: str, dimension: int = 512) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.collection = collection
        self.dimension = dimension
        self.collection_url = (
            self.endpoint + "/collections/" + quote(collection, safe="")
        )

    def request(
        self,
        path: str = "",
        method: str = "GET",
        value: Optional[dict[str, Any]] = None,
        expected: tuple[int, ...] = (200,),
    ) -> dict[str, Any]:
        status, result = proxy_json(self.collection_url + path, method, value)
        if status not in expected:
            raise RuntimeError(
                f"Qdrant {method} {path or 'collection'} failed: HTTP {status}: {result}"
            )
        return result

    def ensure_collection(self, timeout: float = 90) -> None:
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                status, result = proxy_json(self.collection_url)
                if status == 200:
                    return
                if status == 404:
                    self.request(
                        method="PUT",
                        value={
                            "vectors": {"size": self.dimension, "distance": "Cosine"}
                        },
                        expected=(200, 201),
                    )
                    return
                raise RuntimeError(
                    f"Qdrant collection check failed: HTTP {status}: {result}"
                )
            except URLError as exc:
                last_error = exc
                time.sleep(0.5)
        raise RuntimeError(f"Qdrant unavailable during startup: {last_error!r}")

    def collection_info(self) -> dict[str, Any]:
        return self.request().get("result", {})
