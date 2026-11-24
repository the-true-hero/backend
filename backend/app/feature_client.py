"""backend producer for validated GPU inference tasks over Redis."""

from typing import Optional

from truehero.features import FeatureMetadata, InferenceRequest, InferenceResult
from truehero.task_queue.producer import TaskProducer
from truehero.task_queue.types import TaskRecord


class FeatureClient:
    def __init__(
        self, name: str = "features", *, queue: Optional[TaskProducer] = None
    ) -> None:
        self.queue = queue if queue is not None else TaskProducer(name)

    def metadata(self) -> FeatureMetadata:
        workers = self.queue.monitor.live_workers()
        if not workers:
            raise RuntimeError("no live GPU feature worker")
        identities = []
        for worker in workers:
            if not str(worker.get("device", "")).startswith("cuda"):
                raise RuntimeError("feature queue contains a non-GPU worker")
            identities.append(FeatureMetadata.model_validate(worker.get("metadata")))
        if any(item != identities[0] for item in identities[1:]):
            raise RuntimeError("feature workers disagree on model or preprocessing")
        return identities[0]

    def infer(
        self, items: list[dict[str, str]], model_id: str, timeout: float = 900
    ) -> TaskRecord:
        request = InferenceRequest(model_id=model_id, items=items)
        task_id = self.queue.submit(
            "embedding_batch", request.model_dump_json().encode()
        )
        job = self.queue.wait(task_id, timeout)
        if job is None:
            raise RuntimeError("feature job expired: " + task_id)
        if job["status"] == "failed":
            raise RuntimeError(job.get("error") or "feature inference failed")
        if job["status"] != "completed":
            raise TimeoutError("feature inference timed out: " + task_id)
        result = InferenceResult.model_validate(job["result"])
        if result.model_id != model_id or [x.id for x in result.items] != [
            x.id for x in request.items
        ]:
            raise RuntimeError("feature result does not match request")
        return job

    def close(self) -> None:
        self.queue.close()
