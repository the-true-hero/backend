"""Real HTTP/GPU smoke test using generated images; removes its test records."""

import argparse
import hashlib
import io
import uuid

import httpx
from PIL import Image, ImageDraw


def image_bytes():
    image = Image.new("RGB", (128, 128), (30, 80, 140))
    ImageDraw.Draw(image).text((3, 50), uuid.uuid4().hex, fill="white")
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8100")
    parser.add_argument("--qdrant", default="http://127.0.0.1:6333")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    with httpx.Client(timeout=30) as client:

        def post(path, **kwargs):
            response = client.post(args.api + path, **kwargs)
            response.raise_for_status()
            assert response.status_code == 202, response.text
            return response.json()

        def wait(job):
            response = client.get(
                args.api + "/api/jobs/" + job["job_id"] + "/wait",
                params={"timeout": args.timeout},
                timeout=args.timeout + 10,
            )
            response.raise_for_status()
            value = response.json()
            if value["status"] == "completed":
                return value["result"]
            raise RuntimeError(str(value))

        for base in (args.api,):
            for path in ("/health", "/openapi.json"):
                response = client.get(base + path)
                response.raise_for_status()
            print(base, "health/OpenAPI passed", flush=True)
        data = image_bytes()
        image_id = hashlib.sha256(data).hexdigest()
        generated_ids = [image_id]
        try:
            added = wait(
                post("/api/add", files={"image": ("smoke.png", data, "image/png")})
            )
            assert (
                added["id"] == image_id
                and added["indexed"]
                and added["feature_source"] == "inference"
            )
            response = client.get(args.api + "/image/" + image_id)
            response.raise_for_status()
            assert hashlib.sha256(response.content).hexdigest() == image_id
            result = wait(
                post(
                    "/api/search",
                    files={"image": ("smoke.png", data, "image/png")},
                    data={"limit": "10"},
                )
            )
            assert (
                result["results"][0]["id"] == image_id
                and result["results"][0]["score"] > 0.999
            )
            assert result["timing"]["feature_worker_seconds"] == 0
            fresh = wait(
                post(
                    "/api/search",
                    files={"image": ("fresh.png", image_bytes(), "image/png")},
                    data={"limit": "10"},
                )
            )
            assert fresh["timing"]["feature_worker_seconds"] > 0
            print(
                "single add/inference/download/search with Qdrant reuse passed",
                flush=True,
            )
        finally:
            wait(post("/api/delete", json={"id": image_id}))
            assert client.get(args.api + "/image/" + image_id).status_code == 404
        data = image_bytes()
        image_id = hashlib.sha256(data).hexdigest()
        second = image_bytes()
        image_ids = [image_id, hashlib.sha256(second).hexdigest()]
        generated_ids.extend(image_ids)
        files = [
            ("images", ("batch.png", value, "image/png"))
            for value in (data, second, data)
        ]
        try:
            result = wait(post("/api/add/batch", files=files))
            assert [item["id"] for item in result["items"]] == [
                image_ids[0],
                image_ids[1],
                image_ids[0],
            ]
            result = wait(post("/api/add/batch", files=files))
            assert all(item["index_reused"] for item in result["items"])
            print("duplicate batch input and repeated-add reuse passed", flush=True)
        finally:
            wait(post("/api/delete/batch", json={"ids": image_ids}))
            assert client.get(args.api + "/image/" + image_id).status_code == 404
            for deleted_id in image_ids:
                assert client.get(args.api + "/image/" + deleted_id).status_code == 404
            health = client.get(args.api + "/health").json()
            assert health["vector_backend"] == "qdrant"
            metrics = client.get(args.api + "/api/metrics").json()
            assert "queue" not in metrics["vector"]

        health = client.get(args.api + "/health").json()
        response = client.post(
            args.qdrant + "/collections/" + health["collection"] + "/points/scroll",
            json={
                "filter": {
                    "must": [{"key": "sha256", "match": {"any": generated_ids}}]
                },
                "limit": 10,
                "with_vector": False,
            },
        )
        response.raise_for_status()
        assert response.json()["result"]["points"] == []
        print(
            "GPU HTTP smoke test passed; generated test objects/vectors deleted",
            flush=True,
        )


if __name__ == "__main__":
    main()
