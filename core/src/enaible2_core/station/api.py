"""The HTTP contract between the GUI, production-inference and production-training.

Shared by all three so a renamed field fails tests on both sides. The rules it
encodes (client ids, no start order, faults are not verdicts) are in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from enaible2_core.bundle.manifest import BundleInfo, ClassEntry
from enaible2_core.station.config import StationConfig

API_VERSION = 1

ShotKind = Literal["still", "shake"]
DecisionKind = Literal["accept", "reject", "need_more"]


class _Wire(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ErrorOut(_Wire):
    """Body of every non-2xx answer."""

    error_code: str
    detail: str
    retryable: bool = False


class BomLine(_Wire):
    class_id: int = Field(ge=0)
    qty: int = Field(gt=0)


class InspectionCreate(_Wire):
    inspection_id: str = Field(min_length=8, max_length=64)
    bag_id: str = Field(min_length=1, max_length=64)
    """The P number shown to the operator; stored in the log, not interpreted."""
    bom: list[BomLine] = Field(min_length=1)
    max_shots: int | None = Field(default=None, ge=1, le=100)
    """`None` means: from `[inspection]` of the station config."""

    @model_validator(mode="after")
    def _one_line_per_class(self) -> InspectionCreate:
        ids = [line.class_id for line in self.bom]
        if len(set(ids)) != len(ids):
            raise ValueError("a class appears twice in the BOM; merge the quantities")
        return self


class InspectionCreated(_Wire):
    inspection_id: str
    bundle_id: str
    max_shots: int
    unknown_classes: list[int] = Field(default_factory=list)
    """BOM classes the active model cannot recognise. Non-empty means the bag cannot be
    inspected with this model; the GUI shows it and does not start."""


class CountLine(_Wire):
    class_id: int
    part_number: str = ""
    description: str = ""
    expected: int
    actual: int
    """Count in the most probable occupancy `ĉ` of the pool."""
    missing: int = 0
    extra: int = 0


class DetectionOut(_Wire):
    box_xywh: tuple[float, float, float, float]
    superclass: str
    score: float
    class_id: int | None = None
    confidence: float | None = None
    p_valid: float | None = None


class ShotResult(_Wire):
    inspection_id: str
    shot_index: int
    kind: ShotKind
    decision: DecisionKind
    reason: str | None = None
    """`early-accept`, `final-accept`, `final-reject`, `count-failures`, or `None` while
    `need_more`."""
    confidence: float | None = None
    """`Q(c*)` after this shot; `None` while no shot had the right part count."""
    confidences: list[float | None] = Field(default_factory=list)
    accept_at: float
    final_at: float
    shots_used: int
    max_shots: int
    count_ok: bool
    """This shot showed as many parts as the BOM asks for."""
    n_detections: int
    count_lines: list[CountLine] = Field(default_factory=list)
    foreign: int = 0
    """Parts in `ĉ` that belong to no BOM line."""
    detections: list[DetectionOut] | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    image_stored: bool = False


class InspectionSummary(_Wire):
    inspection_id: str
    created_at: str
    """Wall clock of the workstation, for information only (`station.clock`)."""
    seq: int | None = None
    """Order of the inspection in the log; lists are sorted by it, never by the clock."""
    boot_seq: int | None = None
    bag_id: str
    bundle_id: str
    decision: DecisionKind | Literal["aborted", "fault"]
    reason: str | None = None
    shots_used: int
    confidence: float | None = None


TEACH_MAX_EXTENT_PX = 750
"""Largest AABB side a teach-in image may show. The classifier places the box unscaled on the
768 px reference canvas (`scaling="global"`) and cuts off what is larger; 18 px stay as margin
for segmentation spread. Roughly 33 mm part length at the station's scale."""


class CaptureOut(_Wire):
    capture_id: str
    class_id: int
    exemplar: int
    placement: int
    index: int
    kind: ShotKind
    n_detections: int
    """SAM3 instances found. The operator is told to re-place the part unless this is ≥ 1."""
    preview_url: str
    """JPG with the masks drawn in, served by the inference service."""
    max_extent_px: int = 0
    """Longest AABB side over all detections, in image pixels; 0 without detections. Above
    `TEACH_MAX_EXTENT_PX` the GUI deletes the image."""
    thumb_url: str = ""
    """Small lying JPG of the part at a fixed scale, no mask: a `TEACH_THUMB_PX` x 9/16
    window turned so that the part's long axis is horizontal. Parts compare by size in
    the GUI's lists. Shows the cut-out sprite the training uses (on a light grey
    ground) when there is one."""
    sprite_note: str = ""
    """Why this image yields no sprite for training (e.g. "two parts detected - not
    used"); empty when the sprite is used or not yet known. The operator sees exactly
    the cut-out training uses."""


TEACH_THUMB_PX = 900
"""Width of the `thumb_url` window in image pixels (height 9/16 of it): the same window for
every part, so a longer screw looks longer. A part within `TEACH_MAX_EXTENT_PX` per box side
can be longer lying diagonally; 900 px leaves room for that."""


def capture_fingerprint(capture_ids: Iterable[str]) -> str:
    """sha256 over the sorted capture ids of one class.

    Equal fingerprints mean the active model was trained on exactly the captures stored now.
    """
    return hashlib.sha256("\n".join(sorted(capture_ids)).encode("utf-8")).hexdigest()


class CaptureSetOut(_Wire):
    class_id: int
    n_images: int
    exemplars: dict[int, int] = Field(default_factory=dict)
    """exemplar → number of stored images."""
    n_with_detections: int = 0
    """Images with at least one SAM3 instance; training needs ≥ 1 per class."""
    fingerprint: str = ""
    """`capture_fingerprint` of the stored captures; empty without any."""
    captures: list[CaptureOut] = Field(default_factory=list)
    """The stored captures, by exemplar, placement and index. Only `GET /captures?class_id=`
    (one class) fills it; `/captures/sets` leaves it empty."""


class CaptureSetsOut(_Wire):
    """`GET /captures/sets`: every class with stored captures (`GET /captures` needs a
    `class_id` and answers one `CaptureSetOut`)."""

    sets: list[CaptureSetOut] = Field(default_factory=list)


class FactorySpriteOut(_Wire):
    """One sprite of the factory library (`<datasets>/assets/sprites/<class>/<id>.png`,
    round 0 of the corpus). The GUI shows it for a part without teaching captures."""

    sprite_id: str
    """File stem: the first 12 hex digits of the content hash; never reused."""
    class_id: int
    thumb_url: str
    """Small lying JPG at the fixed scale of `CaptureOut.thumb_url` (light grey ground)."""
    image_url: str
    """Large lying JPG for the full-screen view: a `TEACH_THUMB_PX` window at 1:1, same
    ground; the factory library has no photo to show instead."""


class FactorySpritesOut(_Wire):
    """`GET /sprites?class_id=`: the factory sprites of one class, clean ones (no QC
    violation) first; empty for a class without any or a station without the library."""

    class_id: int
    sprites: list[FactorySpriteOut] = Field(default_factory=list)


CAPTURES_EXPORT_MANIFEST = "manifest.json"
"""Last entry of `GET /captures/export.zip`: `CapturesExportManifest`."""


class CapturesExportInfo(_Wire):
    """`GET /captures/export/info`: what the export zip would contain now (for the space check)."""

    classes: int
    captures: int
    """Captures with a sidecar (`<capture_id>.json`); without one a capture does not exist."""
    files: int
    bytes: int
    """Total file size (images and sidecars)."""


class CapturesExportFile(_Wire):
    path: str
    """Path inside the zip, e.g. `captures/66/<capture_id>.jpg`."""
    bytes: int
    sha256: str
    """Hex, no prefix (as `sha256sum` prints it)."""


class CapturesExportManifest(_Wire):
    """`manifest.json`, the last entry of `GET /captures/export.zip`.

    The zip holds `export_info.json`, `captures/<class_id>/<capture_id>.jpg|.json`,
    `SHA256SUMS` and this manifest. Captures deleted during the export are listed in `skipped`.
    """

    service: Literal["inference"] = "inference"
    kind: Literal["captures"] = "captures"
    captures: int
    files: list[CapturesExportFile] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


CATALOG_MIRROR_MAX_BYTES = 16 * 1024 * 1024
"""Largest catalog copy `PUT /catalog/mirror` accepts (`413 too_large` above). The GUI
catalog is a few hundred kB."""

CATALOG_MIRROR_KEEP = 3
"""Number of distinct catalog copies the workstation keeps, newest by counter."""


class CatalogMirrorOut(_Wire):
    """The workstation's backup copy of the GUI catalog (`catalog.db`).

    Written with `PUT /catalog/mirror` (a self-contained SQLite file, at most
    `CATALOG_MIRROR_MAX_BYTES`), read with `GET /catalog/mirror` and `/catalog/mirror/info`.
    Copies failing `PRAGMA quick_check` are refused with `422 invalid_catalog`.
    """

    seq: int
    """Sequence number of the copy on the workstation (a counter, never the clock)."""
    bytes: int
    sha256: str
    """Hex, no prefix."""
    client_seq: int | None = None
    """Whatever the Jetson sent with the upload, e.g. a change counter of its catalog."""
    unchanged: bool = False
    """`True`: identical to the newest copy (sha256), nothing new stored; `seq` is that
    copy's number. Repeated uploads without changes therefore do not evict older copies."""
    received_wall: str = ""
    """Workstation wall clock at receipt, information only."""
    boot_seq: int | None = None
    mono_s: float | None = None


AUTO_ACTIVATION_REASON = "after training "
"""Prefix of the `activations.jsonl` reason when inference activated a job's candidate
by itself; the `job_id` follows."""


class AutoActivationOut(_Wire):
    """What inference activated by itself after the latest successful training job.

    Only candidates that were never active are activated, so a manual switch back sticks.
    """

    job_id: str
    bundle_id: str
    outcome: Literal["activated", "failed"]
    """`activated`: smoke test passed, the model inspects. `failed`: deep verification or
    smoke test failed; the previous model keeps inspecting, or none is active (first model)."""
    detail: str = ""
    """Human-readable sentence for display; with `failed`, includes the reason."""


class ModelsOut(_Wire):
    active_id: str | None
    factory_id: str | None
    bundles: list[BundleInfo]
    auto_activation: AutoActivationOut | None = None
    """Result of the automatic activation after the latest training; `None` if there was
    none."""
    previous_id: str | None = None
    """The model active before the current one (`Registry.previous_id`), so the GUI can mark
    it in the list; `None` if there is none. `POST /models/rollback` targets the same one."""


class ActivateIn(_Wire):
    reason: str = ""


class CatalogOut(_Wire):
    bundle_id: str
    classes: list[ClassEntry]


class ConfigOut(_Wire):
    config: StationConfig
    config_hash: str
    policy_source: Literal["fit", "manual", "shipped"] = "shipped"
    accept_at: float | None = None
    final_at: float | None = None
    synth_frr_final: float | None = None
    error: str | None = None
    """Why the stored file was rejected; the running config is then the last valid one."""


class PolicyPreviewOut(_Wire):
    """What a pool setting would do, on the shipped synthetic evidence. No state changes."""

    ok: bool
    error: str | None = None
    accept_at: float | None = None
    final_at: float | None = None
    synth_frr_accept: float | None = None
    synth_frr_final: float | None = None
    synth_far_accept: float | None = None
    synth_far_final: float | None = None


BLOCKED_BY_TRAINING = "training"
"""Value of `HealthOut.inspection_blocked` while training holds the GPU. The field is free
text rather than a `Literal` so a future reason does not break an older GUI, which
treats any unknown value like `training` (inspection blocked, traffic light orange)."""

TRAINING_RUNNING = "training_running"
"""`error_code` of `409` answers while training holds the GPU (`inspection_blocked`)."""

ServiceStatus = Literal["starting", "ready", "degraded", "error"]
"""Only these four: an older GUI refuses any other value. New facts go in new fields."""


class DiskOut(_Wire):
    """The workstation's data disk as the data log sees it (`station.disk`)."""

    free_gb: float
    level: Literal["ok", "low", "critical"] = "ok"
    db_gb: float | None = None
    images_gb: float | None = None
    captures_gb: float | None = None
    pruned_inspections: int = 0
    """Inspections deleted for space since the service started."""


class HealthOut(_Wire):
    service: Literal["inference", "training"]
    api_version: int = API_VERSION
    status: ServiceStatus
    ready: bool
    detail: str = ""
    bundle_id: str | None = None
    device: str | None = None
    config_error: str | None = None
    disk_free_gb: float | None = None
    peers: dict[str, bool] = Field(default_factory=dict)
    """Reachability of the services this one depends on, e.g. `{"training": true}`."""
    busy: str | None = None
    """What holds the GPU right now, e.g. `shot`; `None` when idle."""
    busy_s: float | None = None
    restarts: int = 0
    """Watchdog restarts recorded on this station (`log/watchdog.jsonl`)."""
    disk: DiskOut | None = None
    warnings: list[str] = Field(default_factory=list)
    """Notes for the technician that do not stop inspection, e.g. that the log database was
    corrupt and restored from a backup. Also included in `detail` (status `degraded`)."""
    inspection_blocked: str | None = None
    """Why inspection is impossible although the service is healthy, else `None`.

    `"training"`: a job holds the GPU and the model is unloaded. `status` is `starting`;
    inspections, captures, activation and rollback answer `409 training_running`.
    """
    auto_activation: AutoActivationOut | None = None
    """Same as `ModelsOut.auto_activation`."""


class PowerOffIn(_Wire):
    """`POST /station/poweroff`: the GUI's power-off button turns the workstation off too."""

    reason: str = ""


class PowerOffOut(_Wire):
    """`202`: the host powers off within seconds; without host support `503 poweroff_unavailable`.

    While a job is queued or running the workstation stays on and powers off after the job
    unless the station computer has asked for `/health` since.
    """

    accepted: bool
    detail: str = ""
    workstation: Literal["off", "stays_on"] = "off"
    """`off`: the workstation shuts down now. `stays_on`: only the Jetson goes off, the
    workstation keeps training."""


JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]


class JobCreate(_Wire):
    job_id: str = Field(min_length=8, max_length=64)
    new_classes: list[ClassEntry] = Field(min_length=1)
    base_bundle: str | None = None
    """`None`: the bundle active at job start."""


class StageState(_Wire):
    name: str
    title: str
    status: Literal["pending", "running", "done", "failed", "skipped"]
    started_at: str | None = None
    finished_at: str | None = None
    seconds: float | None = None
    detail: str | None = None
    """What the stage is doing right now, e.g. `waiting for inspection to release the GPU`."""


class JobState(_Wire):
    job_id: str
    status: JobStatus
    seq: int | None = None
    """Order of the job; `recent` is sorted by it, never by the clock."""
    new_classes: list[ClassEntry] = Field(default_factory=list)
    base_bundle: str | None = None
    stage: str | None = None
    stages: list[StageState] = Field(default_factory=list)
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    eta_s: float | None = None
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    detail: str | None = None
    """Current activity of the running stage, shown under the progress bar."""
    candidate_bundle_id: str | None = None
    gates: dict[str, bool] = Field(default_factory=dict)
    """Checks after training, `True` = unremarkable. None of them blocks the candidate."""
    metrics: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    """Readable warnings of the checks (pool fit edge/collapse, false accepts, FRR against
    the active bundle, recall of new classes, degraded classes). Shown, never blocking."""


class JobsOut(_Wire):
    current: JobState | None
    recent: list[JobState] = Field(default_factory=list)
