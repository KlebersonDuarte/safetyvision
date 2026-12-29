"""JSON response contracts for offline review."""

from datetime import datetime
from typing import Literal, TypedDict

Box = tuple[float, float, float, float]
Capability = Literal["ppe", "person_only"]


class ProblemBody(TypedDict):
    code: str
    message: str
    retryable: bool
    request_id: str


class Configuration(TypedDict):
    model_id: str
    runtime: str
    device: str
    confidence_min: float


class Applied(Configuration):
    revision: int
    policy_version: str
    preprocessing_version: str


class Model(TypedDict):
    model_id: str
    version: str
    artifact_digest: str
    class_map_version: str
    supported_runtimes: list[str]
    runtime_devices: dict[str, list[str]]
    runtime_digests: dict[str, str]
    loaded_runtime: str | None
    failed_runtime: str | None
    capability: Capability
    input_size: list[int]
    devices: list[str]
    reason: str | None
    loaded_device: str | None
    failed_device: str | None
    available: bool


class Readiness(TypedDict):
    ready: bool
    models: list[Model]
    defaults: Configuration
    limits: dict[str, int]
    gpu: str | None
    torch_version: str | None
    providers: list[str]
    busy_mode: str | None
    max_live_sources: int
    available_live_slots: int


class Detection(TypedDict):
    detection_id: int
    label: Literal["person", "helmet", "vest", "no_helmet", "no_vest"]
    score: float
    box: Box


class Assessment(TypedDict):
    state: Literal["detected", "not_detected", "inconclusive", "potentially_missing"]
    reason_code: str
    visibility: str
    region: Box
    evidence_ids: list[int]
    withheld_ids: list[int]


class Review(TypedDict):
    person_detection_id: int
    helmet: Assessment
    high_visibility_clothing: Assessment


class Counts(TypedDict):
    flagged_people: int
    possible_missing_items: int
    by_equipment: dict[str, dict[str, int]]


class Frame(TypedDict):
    run_id: str
    frame_index: int
    presentation_us: int
    config_revision: int
    width_px: int
    height_px: int
    capability: Capability
    people_count: int
    detections: list[Detection]
    reviews: list[Review] | None
    counts: Counts | None
    unassigned_ids: list[int]
    timings: dict[str, float]


class Media(TypedDict):
    kind: str
    format: str
    display_width_px: int
    display_height_px: int


class Result(TypedDict):
    run_id: str
    mode: str
    status: str
    started_at: datetime
    finished_at: datetime
    config: Applied
    model_version: str
    artifact_digest: str
    class_map_version: str
    provider: str
    media: Media
    frame: Frame
