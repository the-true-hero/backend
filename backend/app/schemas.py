"""Public HTTP request, response and workflow result contracts."""

from typing import Annotated, Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator
from truehero.features import FeatureMetadata
from truehero.schemas import ImageID, ModelID


class DeleteImageRequest(BaseModel):
    id: ImageID = Field(validation_alias=AliasChoices("id", "image_id"))

    @model_validator(mode="before")
    @classmethod
    def legacy_image_id(cls, value):
        if isinstance(value, dict) and not value.get("id") and value.get("image_id"):
            return {**value, "id": value["image_id"]}
        return value


class DeleteBatchRequest(BaseModel):
    ids: Annotated[list[ImageID], Field(min_length=1, max_length=1000)]

    @field_validator("ids")
    @classmethod
    def unique_ids(cls, value):
        return list(dict.fromkeys(value))


class JobSubmission(BaseModel):
    job_id: str
    status: Literal["queued"]


class BatchSubmission(JobSubmission):
    images: int


class HTTPError(BaseModel):
    detail: str


class QueueError(BaseModel):
    error: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    framework: Literal["fastapi"]
    feature_transport: Literal["redis-streams"]
    feature_model_id: ModelID
    vector_backend: Literal["qdrant"]
    collection: str
    dimension: Literal[512]


class OptimizerError(BaseModel):
    error: str


class CollectionStats(BaseModel):
    collection: str
    images: int
    indexed_vectors: int
    optimizer_status: Union[str, OptimizerError]
    status: str


class MemoryMetrics(BaseModel):
    total_bytes: Optional[int]
    available_bytes: Optional[int]
    used_percent: Optional[float]


class HostMetrics(BaseModel):
    cpu_count: Optional[int]
    cpu_utilization_percent: Optional[float]
    load_average_1_5_15: Optional[list[float]]
    memory: Optional[MemoryMetrics]


class GPUMetrics(BaseModel):
    index: int
    name: str
    utilization_percent: Optional[float]
    memory_used_bytes: int
    memory_total_bytes: int
    temperature_c: Optional[float]
    power_watts: Optional[float]
    uuid: Optional[str] = None


class DeviceMetrics(BaseModel):
    sampled_at_unix: float
    host: HostMetrics
    gpus: list[GPUMetrics]
    gpu_available: bool
    gpu_error: Optional[str] = None


class WorkerMetrics(BaseModel):
    id: str
    role: str
    status: Literal["idle", "busy"]
    current_task: Optional[str]
    device: str
    host: str
    pid: int
    started: Optional[float]
    heartbeat: float
    telemetry: Optional[DeviceMetrics]
    metadata: Optional[FeatureMetadata] = None
    node: Optional[str] = None


class TaskCounts(BaseModel):
    queued: int
    running: int
    completed: int
    failed: int


class QueueMetrics(BaseModel):
    queue: Literal["redis-streams"]
    counts: TaskCounts
    completed_last_hour: int
    throughput_tasks_per_second: float
    queued_oldest_seconds: float
    recent_sample_size: int
    mean_duration_seconds: Optional[float]
    p50_duration_seconds: Optional[float]
    p95_duration_seconds: Optional[float]
    workers: list[WorkerMetrics]
    worker_threads_live: int
    worker_processes_live: int


class FeatureMetrics(FeatureMetadata):
    role: Literal["gpu_worker"]
    queue: QueueMetrics


class CollectionMetrics(BaseModel):
    name: str
    status: Optional[str]
    points: Optional[int]
    indexed_vectors: Optional[int]
    segments: Optional[int]


class VectorMetrics(BaseModel):
    role: Literal["vector_repository"]
    search_engine: Literal["Qdrant"]
    search_device: Literal["CPU"]
    collection: CollectionMetrics


class WorkflowMetrics(BaseModel):
    role: Literal["workflow_queue"]
    queue: QueueMetrics


class MetricsResponse(BaseModel):
    feature: FeatureMetrics
    vector: VectorMetrics
    user: WorkflowMetrics
    device: DeviceMetrics


class InferenceTiming(BaseModel):
    feature_worker_seconds: Optional[float]
    qdrant_write_seconds: Optional[float] = None
    qdrant_search_seconds: Optional[float] = None


class OperationTiming(InferenceTiming):
    vector_seconds: float


class LegacyOperationTiming(InferenceTiming):
    """Persisted jobs created before vector operations moved into backend."""

    vector_worker_seconds: Optional[float]


class AddResult(BaseModel):
    id: ImageID
    filename: str
    indexed: bool
    model_id: ModelID
    feature_reused: bool
    feature_source: Literal["index", "inference"]
    index_reused: bool
    already_present: bool
    timing: Union[OperationTiming, LegacyOperationTiming]


class BatchAddItem(BaseModel):
    id: ImageID
    model_id: ModelID
    already_present: bool
    indexed: bool
    feature_source: Literal["index", "inference"]
    feature_reused: bool
    index_reused: bool


class BatchAddResult(BaseModel):
    model_id: ModelID
    items: list[BatchAddItem]


class SearchMatch(BaseModel):
    id: Optional[ImageID]
    filename: Optional[str]
    score: Optional[float]


class SearchResult(BaseModel):
    results: list[SearchMatch]
    qdrant_search_seconds: Optional[float]
    timing: Union[OperationTiming, LegacyOperationTiming]


class VectorDeleteResult(BaseModel):
    id: ImageID
    deleted: bool
    qdrant_delete_seconds: Optional[float]


class DeleteResult(BaseModel):
    id: ImageID
    deleted: bool
    vector: VectorDeleteResult


class BatchDeleteResult(BaseModel):
    deleted_ids: int
    deleted_vector_ids: int
    deleted_s3_objects: int


WorkflowResult = Union[
    AddResult, BatchAddResult, SearchResult, DeleteResult, BatchDeleteResult
]


class WorkflowJob(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed"]
    result: Optional[WorkflowResult]
    error: Optional[str]
    created_at: float
    updated_at: float
    duration_seconds: Optional[float]
    worker_id: Optional[str]
