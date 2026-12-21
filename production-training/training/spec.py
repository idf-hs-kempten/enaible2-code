"""The job specification (job.json), frozen at creation, and the job's directory layout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from enaible2_core.bundle.io import atomic_write_text
from enaible2_core.bundle.manifest import ClassEntry, ClassTable

SPEC_FILE = "job.json"
DONE_MARKER = ".done.json"

SCHEMA_VERSION = 4  # jobs with an older schema are not resumed

STAGE_ORDER: tuple[str, ...] = (
    "preflight",
    "sprites",
    "corpus",
    "train",
    "synth_logits",
    "pool_fit",
    "evaluate",
    "bundle",
)


def seed_for(job_id: str) -> int:
    return int(hashlib.sha256(job_id.encode()).hexdigest()[:8], 16) % (2**31 - 1)


class BaseBundleRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    bundle_id: str
    classifier: str
    class_ids: tuple[int, ...] = ()
    classes: tuple[ClassEntry, ...] = ()
    arch: str = ""


SUPERCLASSES = ("screw", "washer", "nut")


class Sam3Spec(BaseModel):
    """The SAM3 detector used to annotate the corpus and referenced by the candidate."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    checkpoint: str
    sha256: str = ""  # filled in by the preflight if not known from the base bundle
    tag: str = ""
    operating_point: dict[str, dict[str, float]] = Field(default_factory=dict)  # per superclass
    resolution: int = 1008
    registry_path: str = ""  # relative to the registry root, if the checkpoint lives there

    def completed(self) -> Sam3Spec:
        """Fill in the core's default operating point if none is set."""
        if self.operating_point:
            return self
        from enaible2_core.sam3.defaults import DEFAULT_OPERATING_POINT

        point = {name: {"conf": conf, "nms": nms} for name, (conf, nms) in DEFAULT_OPERATING_POINT.items()}
        return self.model_copy(update={"operating_point": point})


class PoolTargets(BaseModel):
    """station.toml [pool] at job creation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    w_out: float = 0.01
    accept_target: float = 0.00025
    final_target: float = 0.0004
    accept_at: float | None = 0.9  # None: fit to accept_target
    final_at: float | None = 0.55  # None: fit to final_target


class CorpusParams(BaseModel):
    """station.toml [corpus] at job creation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    train_scenes: int = Field(default=50_000, ge=100)
    cal_scenes: int = Field(default=10_000, ge=100)
    half_life: float = 2.0
    floor: float = 0.3
    margin: float = 0.05
    budget: int = 10_000
    rerun_gap: float = 0.02
    rerun_min: int = 1000
    rebuild_share: float = 0.8


class JobSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = SCHEMA_VERSION
    job_id: str
    created_at: str
    new_classes: tuple[ClassEntry, ...]
    base: BaseBundleRef | None = None  # None for the first model
    seed: int
    corpus: CorpusParams = CorpusParams()
    epochs: int = Field(ge=1)
    anchor: BaseBundleRef | None = None  # factory bundle to continue from; None: ImageNet
    ema_decay: float | None = None  # if set, the EMA weights in <run>/ema are shipped
    sam3: Sam3Spec | None = None
    images_total: int = Field(ge=1)
    warn_class_drop: float = 0.05
    keep_bundles: int
    sam3_per_device: int = Field(default=4, ge=1)
    class_modes: dict[str, str] = Field(default_factory=dict)  # "new" or "reteach" per class
    superclasses: dict[str, str] = Field(default_factory=dict)  # screw/washer/nut per class
    pool: PoolTargets = PoolTargets()
    dropped_columns: tuple[int, ...] = ()  # base bundle columns without any image
    factory_sprites: str | None = None
    eval_bags: str | None = None  # optional real evaluation set
    fake: bool = False
    code_commit: str = "unknown"  # commit of train
    ptrain_commit: str = "unknown"
    core_commit: str = "unknown"

    @property
    def new_class_ids(self) -> tuple[int, ...]:
        """All classes of the job, new and retaught."""
        return tuple(entry.class_id for entry in self.new_classes)

    def mode(self, class_id: int) -> str:
        return self.class_modes.get(str(class_id), "new")

    @property
    def appended_class_ids(self) -> tuple[int, ...]:
        return tuple(c for c in self.new_class_ids if self.mode(c) == "new")

    @property
    def base_class_ids(self) -> tuple[int, ...]:
        return self.base.class_ids if self.base is not None else ()

    @property
    def class_order(self) -> tuple[int, ...]:
        """Base bundle columns (minus dropped ones), then new classes in ascending order."""
        dropped = set(self.dropped_columns)
        return (*(c for c in self.base_class_ids if c not in dropped), *sorted(self.appended_class_ids))

    def class_table(self) -> ClassTable:
        names = {entry.class_id: entry for entry in (self.base.classes if self.base else ())}
        names |= {entry.class_id: entry for entry in self.new_classes}
        order = self.class_order
        return ClassTable(class_ids=order, classes=tuple(names.get(c, ClassEntry(class_id=c)) for c in order))

    def save(self, job_dir: Path) -> Path:
        return atomic_write_text(job_dir / SPEC_FILE, self.model_dump_json(indent=2) + "\n")

    @classmethod
    def load(cls, job_dir: Path) -> JobSpec:
        return cls.model_validate_json((job_dir / SPEC_FILE).read_text(encoding="utf-8"))


class Layout:
    """Paths inside a job directory."""

    def __init__(self, job_dir: Path, corpus_store: Path | None = None) -> None:
        self.job_dir = job_dir
        self.corpus_store = corpus_store

    @property
    def logs(self) -> Path:
        return self.job_dir / "logs"

    @property
    def classes_file(self) -> Path:
        return self.job_dir / "classes.json"

    @property
    def sam3_file(self) -> Path:
        return self.job_dir / "sam3.json"

    def stage_dir(self, stage: str) -> Path:
        return self.job_dir / f"{STAGE_ORDER.index(stage) + 1:02d}-{stage}"

    def log_file(self, stage: str) -> Path:
        return self.logs / f"{STAGE_ORDER.index(stage) + 1:02d}-{stage}.log"

    def marker(self, stage: str) -> Path:
        return self.stage_dir(stage) / DONE_MARKER

    @property
    def captures_dir(self) -> Path:
        """The job's copy of the captures."""
        return self.job_dir / "captures"

    def captures_source(self, live: Path) -> Path:
        return self.captures_dir if self.captures_dir.is_dir() else live

    @property
    def preflight_report(self) -> Path:
        return self.stage_dir("preflight") / "report.json"

    @property
    def sprites_dir(self) -> Path:
        return self.stage_dir("sprites")

    @property
    def root(self) -> Path:
        """Asset tree passed to the train stages as --root."""
        return self.stage_dir("corpus") / "root"

    @property
    def overlay_datasets(self) -> Path:
        return self.root / "datasets"

    @property
    def corpus_result(self) -> Path:
        return self.stage_dir("corpus") / "result.json"

    def corpus_version(self) -> int:
        return int(read_json(self.corpus_result)["version"])  # type: ignore[call-overload]

    def corpus_dir(self, store: Path | None = None) -> Path:
        """The corpus version this job trains on."""
        root = store or self.corpus_store
        if root is None:
            raise ValueError("layout without a corpus store (Settings.corpus_dir)")
        return root / f"v{self.corpus_version()}"

    @property
    def train_run(self) -> Path:
        return self.stage_dir("train") / "run"

    @property
    def train_progress(self) -> Path:
        """Written by the training; used for the remaining time."""
        return self.stage_dir("train") / "progress.json"

    def model_run(self, spec: JobSpec) -> Path:
        return self.train_run / "ema" if spec.ema_decay else self.train_run

    @property
    def synth_prefix(self) -> Path:
        return self.stage_dir("synth_logits") / "synth"

    @property
    def synth_meta(self) -> Path:
        return self.synth_prefix.with_name(self.synth_prefix.name + "-meta.json")

    @property
    def pool_dir(self) -> Path:
        return self.stage_dir("pool_fit")

    def class_report(self, spec: JobSpec) -> Path:
        return self.model_run(spec) / "class_report.json"

    @property
    def base_class_report(self) -> Path:
        return self.stage_dir("evaluate") / "base-class-report.json"

    @property
    def gates_file(self) -> Path:
        return self.stage_dir("evaluate") / "gates.json"

    @property
    def metrics_file(self) -> Path:
        return self.stage_dir("evaluate") / "metrics.json"

    @property
    def bundle_result(self) -> Path:
        return self.stage_dir("bundle") / "result.json"


def read_json(path: Path) -> dict[str, object]:
    """A JSON object from a file, or {} if missing or unreadable."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}
