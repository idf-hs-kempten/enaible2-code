"""The bundle manifest: one directory, every file hashed, all of it tied to one set of weights.

    bundles/<YYYYmmdd-HHMMSS>_<hash8>/
        manifest.json        hashes, provenance, coupling
        classifier.pt        classifier blob with prototypes
        sam3.ref.json        SAM3 checkpoint (by sha256) and operating point
        pool_policy.json     thresholds as shipped
        evidence-synth.npz   calibration evidence for the on-device refit
        classes.json         column order, part number and description per class
        metrics.json         training metrics shown in the GUI

Later refits (`pool_policy.<cfg>.json`) are derived and not part of the manifest.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MANIFEST_SCHEMA_VERSION = 1

MANIFEST = "manifest.json"
CLASSIFIER = "classifier.pt"
SAM3_REF = "sam3.ref.json"
POOL_POLICY = "pool_policy.json"
EVIDENCE = "evidence-synth.npz"
CLASSES = "classes.json"
METRICS = "metrics.json"

REQUIRED_FILES = (CLASSIFIER, SAM3_REF, POOL_POLICY, EVIDENCE, CLASSES)


class ClassEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    class_id: int = Field(ge=0)
    part_number: str = ""
    """Part number exactly as displayed, e.g. `100-001`; consumers show
    it as is and prefix nothing. Never a key."""
    description: str = ""


class ClassTable(BaseModel):
    """`classes.json`: the model's output columns, in order, with display names."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    class_ids: tuple[int, ...]
    classes: tuple[ClassEntry, ...]

    def display(self, class_id: int) -> ClassEntry:
        for entry in self.classes:
            if entry.class_id == class_id:
                return entry
        return ClassEntry(class_id=class_id)


class SuperclassPoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    conf: float = Field(ge=0.0, le=1.0)
    nms: float = Field(ge=0.0, le=1.0)


class Sam3Ref(BaseModel):
    """`sam3.ref.json`: the detector is shared between bundles and referenced by hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint: str
    """Path relative to the registry root, e.g. `sam3/sam3.pt`."""
    sha256: str
    tag: str = ""
    operating_point: dict[str, SuperclassPoint]
    resolution: int = 1008


class Manifest(BaseModel):
    """Read tolerantly: a field a newer build adds must not make an older station or GUI
    call the bundle `invalid`. Writing is strict (`StrictManifest`, used by `build`)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = MANIFEST_SCHEMA_VERSION
    bundle_id: str
    created_at: str
    state_dict_sha256: str = Field(min_length=64)
    arch: str
    num_classes: int
    files: dict[str, str]
    """File name → `sha256:…` of every shipped file."""
    core_version: str = ""
    code_commits: dict[str, str] = Field(default_factory=dict)
    base_bundle: str | None = None
    """The bundle this one was extended from; `None` for the factory bundle."""
    job_id: str | None = None
    new_classes: tuple[int, ...] = ()
    capture_sets: dict[int, str] = Field(default_factory=dict)
    """Class → `station.api.capture_fingerprint` of the teaching captures this bundle was
    trained on. Empty for the factory bundle and bundles from before the field."""
    label: str = ""
    """Short human text shown in the GUI, e.g. `factory` or `+ class 78`."""
    notes: dict[str, Any] = Field(default_factory=dict)


class StrictManifest(Manifest):
    """The manifest as `build` writes it: an unknown field is a bug there, not a version."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class BundleInfo(BaseModel):
    """A bundle as the GUI sees it in the model list. Wire type: unknown fields are
    ignored so an older GUI can read a newer server's listing."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    bundle_id: str
    status: Literal["active", "candidate", "retired", "invalid"]
    factory: bool = False
    generation: int | None = None
    """Install order in this registry (1 = first). "Newest" means the highest generation,
    never the time in `bundle_id` (the station's clock is not trusted)."""
    manifest: Manifest | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def bundle_id_for(created_at: str, state_dict_sha256: str) -> str:
    """`20250101-120000_1a2b3c4d` from an ISO timestamp and the weights hash."""
    stamp = created_at.replace("-", "").replace(":", "")[:15].replace("T", "-")
    return f"{stamp}_{state_dict_sha256.removeprefix('sha256:')[:8]}"
