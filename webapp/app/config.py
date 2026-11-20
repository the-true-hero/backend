"""Environment configuration for this service."""

from dataclasses import dataclass
from pathlib import Path

from truehero.settings import integer, text


@dataclass(frozen=True)
class Settings:
    web_file: Path
    feature_queue_name: str
    qdrant_url: str
    collection: str
    max_upload_bytes: int
    max_batch_bytes: int
    queue_name: str
    workers: int
    host: str
    port: int


def load_settings() -> Settings:
    return Settings(
        web_file=Path(text("WEB_FILE", str(Path(__file__).with_name("index.html")))),
        feature_queue_name=text("FEATURE_QUEUE_NAME", "features"),
        qdrant_url=text("QDRANT_URL").rstrip("/"),
        collection=text("QDRANT_COLLECTION", "truehero_images"),
        max_upload_bytes=integer("MAX_UPLOAD_BYTES", 128 * 1024 * 1024, minimum=1),
        max_batch_bytes=integer("MAX_BATCH_BYTES", 512 * 1024 * 1024, minimum=1),
        queue_name=text("USER_QUEUE_NAME", "user"),
        workers=integer("USER_WORKERS", 16, minimum=1),
        host=text("USER_HOST", "0.0.0.0"),
        port=integer("USER_PORT", 8100, minimum=1, maximum=65535),
    )


settings = load_settings()
