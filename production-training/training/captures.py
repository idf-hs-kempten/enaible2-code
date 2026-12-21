"""Read the teaching captures stored by production-inference (<class_id>/<capture_id>.jpg + .json)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
SPRITE_SUFFIX = ".sprite.png"


def is_capture_image(path: Path) -> bool:
    name = path.name
    return (
        path.suffix.lower() in IMAGE_SUFFIXES
        and not name.startswith(".")
        and not name.endswith(SPRITE_SUFFIX)
    )


@dataclass(frozen=True)
class Detection:
    box_xywh: tuple[float, float, float, float]
    score: float
    superclass: str
    mask: dict[str, Any] | None  # COCO RLE


@dataclass(frozen=True)
class Capture:
    capture_id: str
    class_id: int
    image: Path
    sidecar: Path
    exemplar: int = 0
    placement: int = 0
    index: int = 0
    kind: str = "still"
    width: int | None = None
    height: int | None = None
    detections: tuple[Detection, ...] = ()


@dataclass
class CaptureSet:
    class_id: int
    captures: list[Capture] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)

    @property
    def n_images(self) -> int:
        return len(self.captures)

    @property
    def n_with_detections(self) -> int:
        return sum(1 for capture in self.captures if capture.detections)

    @property
    def n_detections(self) -> int:
        return sum(len(capture.detections) for capture in self.captures)

    def problem(self, images_total: int) -> str | None:
        if self.n_images < images_total:
            return (
                f"class {self.class_id}: {self.n_images} captures, "
                f"{images_total} required ([teach] images_total)"
            )
        if self.n_with_detections == 0:
            return f"class {self.class_id}: no capture with a SAM3 detection"
        return None


def _box(raw: dict[str, Any]) -> tuple[float, float, float, float] | None:
    for key in ("box_xywh", "bbox", "box"):
        value = raw.get(key)
        if isinstance(value, list | tuple) and len(value) == 4:
            return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
    if "box_xyxy" in raw:
        x0, y0, x1, y1 = (float(v) for v in raw["box_xyxy"])
        return (x0, y0, x1 - x0, y1 - y0)
    return None


def _mask(raw: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("mask", "rle", "segmentation", "mask_rle"):
        value = raw.get(key)
        if isinstance(value, dict) and "counts" in value and "size" in value:
            return value
    return None


def parse_sidecar(sidecar: Path, image: Path, class_id: int) -> Capture:
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("sidecar is not an object")
    declared = payload.get("class_id", class_id)
    if int(declared) != class_id:
        raise ValueError(f"sidecar names class {declared} but is stored under {class_id}")
    detections = []
    for raw in payload.get("detections") or []:
        if not isinstance(raw, dict):
            continue
        box = _box(raw)
        if box is None:
            continue
        detections.append(
            Detection(
                box_xywh=box,
                score=float(raw.get("score", 0.0)),
                superclass=str(raw.get("superclass", raw.get("label", ""))),
                mask=_mask(raw),
            )
        )
    size = payload.get("image") if isinstance(payload.get("image"), dict) else payload
    return Capture(
        capture_id=str(payload.get("capture_id", sidecar.stem)),
        class_id=class_id,
        image=image,
        sidecar=sidecar,
        exemplar=int(payload.get("exemplar", 0)),
        placement=int(payload.get("placement", 0)),
        index=int(payload.get("index", 0)),
        kind=str(payload.get("kind", "still")),
        width=int(size["width"]) if size and "width" in size else None,
        height=int(size["height"]) if size and "height" in size else None,
        detections=tuple(detections),
    )


def load_class(captures_dir: Path, class_id: int) -> CaptureSet:
    """All captures of a class, sorted by name. Unreadable sidecars are listed, not raised."""
    directory = captures_dir / str(class_id)
    found = CaptureSet(class_id=class_id)
    if not directory.is_dir():
        return found
    for image in sorted(directory.iterdir()):
        if not is_capture_image(image):
            continue
        sidecar = image.with_suffix(".json")
        if not sidecar.is_file():
            found.unreadable.append(f"{image.name}: sidecar missing")
            continue
        try:
            found.captures.append(parse_sidecar(sidecar, image, class_id))
        except (OSError, ValueError, KeyError, TypeError) as error:
            found.unreadable.append(f"{image.name}: {error}")
    return found


SUPERCLASS_NAMES = {"screw": "screw", "washer": "washer", "nut": "nut"}


def majority_superclass(captures_dir: Path, class_id: int) -> str | None:
    """The superclass SAM3 detected most often. The cut-out reconstructs holes of washers and nuts."""
    counts: dict[str, int] = {}
    for capture in load_class(captures_dir, class_id).captures:
        for detection in capture.detections:
            name = SUPERCLASS_NAMES.get(detection.superclass.strip().lower())
            if name:
                counts[name] = counts.get(name, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else None


# A job trains on its own copy of the captures, made at creation. Teaching a class again
# while the job runs does not affect it; the model records the fingerprint it trained on.


def snapshot(source_dir: Path, target_dir: Path, class_ids: list[int] | tuple[int, ...]) -> None:
    """Copy image, sprite and sidecar of every complete capture, atomically via a temp dir."""
    tmp = target_dir.with_name(f".{target_dir.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for class_id in class_ids:
        source = source_dir / str(class_id)
        target = tmp / str(class_id)
        target.mkdir()
        if not source.is_dir():
            continue
        for image in sorted(source.iterdir()):
            if not is_capture_image(image):
                continue
            sidecar = image.with_suffix(".json")
            if not sidecar.is_file():
                continue
            shutil.copyfile(image, target / image.name)
            sprite = image.with_name(image.stem + SPRITE_SUFFIX)
            if sprite.is_file():
                shutil.copyfile(sprite, target / sprite.name)
            shutil.copyfile(sidecar, target / sidecar.name)
    shutil.rmtree(target_dir, ignore_errors=True)
    tmp.rename(target_dir)


def fingerprints(captures_dir: Path, class_ids: list[int] | tuple[int, ...]) -> dict[int, str]:
    """capture_fingerprint per class, computed the same way as production-inference."""
    from enaible2_core.station.api import capture_fingerprint

    out: dict[int, str] = {}
    for class_id in class_ids:
        directory = captures_dir / str(class_id)
        ids = [
            image.stem
            for image in (sorted(directory.iterdir()) if directory.is_dir() else [])
            if is_capture_image(image) and image.with_suffix(".json").is_file()
        ]
        if ids:
            out[class_id] = capture_fingerprint(ids)
    return out
