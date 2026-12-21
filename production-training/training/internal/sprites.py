"""Stage 2: collect the sprites of all classes with captures, with their teach-in round.

Each capture belongs to the round of the job it first appeared in (corpus rounds.json);
round 0 is the factory library. Captures without a usable sprite are cut here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from enaible2_core.bundle.io import atomic_write_text
from training import captures
from training.settings import Settings
from training.spec import JobSpec, Layout

LEDGER = "rounds.json"
MIN_SPRITES_NEW = 3  # usable cut-outs a new class needs
SOURCE_LIBRARY = "station-captures"
MIN_SCORE = 0.5


def read_ledger(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"next_round": 1, "captures": {}}
    return {"next_round": int(data.get("next_round", 1)), "captures": dict(data.get("captures", {}))}


def cut(image: Path, meta: dict[str, Any], superclass: str | None) -> tuple[bytes | None, str]:
    """Cut out the single confident detection of a capture, the same way inference does."""
    import cv2
    import numpy as np

    from enaible2_core.assets import cutout
    from enaible2_core.geometry import rle

    detections = list(meta.get("detections") or ())
    with_mask = [d for d in detections if d.get("mask")]
    if not with_mask:
        return None, "no_mask"
    if sum(1 for d in with_mask if float(d.get("score", 0.0)) >= MIN_SCORE) > 1:
        return None, "ambiguous"
    best = max(with_mask, key=lambda d: float(d.get("score", 0.0)))
    if float(best.get("score", 0.0)) < MIN_SCORE:
        return None, "uncertain"
    picture = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        return None, "cutout_failed"
    info = best["mask"]
    size = (int(info["size"][0]), int(info["size"][1]))
    if size != (picture.shape[0], picture.shape[1]):
        return None, "cutout_failed"
    name = superclass or captures.SUPERCLASS_NAMES.get(str(best.get("superclass", "")).lower(), "screw")
    cv2.setRNGSeed(12345)
    mask = cutout.largest_component(
        (np.asarray(rle.decode(str(info["counts"]), size)) > 0).astype(np.uint8) * 255
    )
    box = cutout.bbox_slice(mask, cutout.CROP_PADDING)
    if box is None:
        return None, "cutout_failed"
    sprite, _ = cutout.cut_object(np.ascontiguousarray(picture[box].copy()), mask[box].copy(), None, name)
    if sprite is None:
        return None, "cutout_failed"
    ok, encoded = cv2.imencode(".png", sprite)
    return (encoded.tobytes(), "ok") if ok else (None, "cutout_failed")


def sprite_of(image: Path, meta: dict[str, Any], superclass: str | None) -> tuple[bytes | None, str]:
    entry = meta.get("sprite")
    if entry is None or entry.get("reason") == "shake_image":
        return cut(image, meta, superclass)
    if entry.get("reason") != "ok":
        return None, str(entry.get("reason"))
    path = image.with_name(image.stem + captures.SPRITE_SUFFIX)
    try:
        data = path.read_bytes()
    except OSError:
        return cut(image, meta, superclass)
    if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
        return cut(image, meta, superclass)
    return data, "ok"


def record_of(data: bytes, class_id: int, meta: dict[str, Any], image: Path, round_: int) -> dict[str, Any]:
    import cv2
    import numpy as np
    from enaible2_train.datagen.qc import check

    sprite = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    digest = hashlib.sha256(data).hexdigest()
    return {
        "content_hash": digest,
        "class_id": class_id,
        "scene": f"station:{class_id}:{meta.get('exemplar', 'unknown')}",
        "file": f"{digest[:12]}.png",
        "source_library": SOURCE_LIBRARY,
        "original_path": image.name,
        "width": int(sprite.shape[1]),
        "height": int(sprite.shape[0]),
        "qc": asdict(check(cv2.cvtColor(sprite, cv2.COLOR_BGRA2RGBA))),
        "round": round_,
    }


def run(spec: JobSpec, layout: Layout, settings: Settings) -> int:
    source = layout.captures_source(settings.captures_dir)
    ledger_path = settings.corpus_dir / LEDGER
    ledger = read_ledger(ledger_path)
    known: dict[str, int] = {str(k): int(v) for k, v in ledger["captures"].items()}
    new_round = int(ledger["next_round"])
    assigned_new = False
    problems: list[str] = []
    for class_id in spec.new_class_ids:
        out = layout.sprites_dir / str(class_id)
        out.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        reasons: dict[str, int] = {}
        seen: set[str] = set()
        superclass = spec.superclasses.get(str(class_id))
        for capture in captures.load_class(source, class_id).captures:
            meta = json.loads(capture.sidecar.read_text(encoding="utf-8"))
            data, reason = sprite_of(capture.image, meta, superclass)
            reasons[reason] = reasons.get(reason, 0) + 1
            if data is None:
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            if capture.capture_id not in known:
                known[capture.capture_id] = new_round
                assigned_new = True
            (out / f"{digest[:12]}.png").write_bytes(data)
            records.append(record_of(data, class_id, meta, capture.image, known[capture.capture_id]))
        atomic_write_text(out / "records.json", json.dumps(records, indent=1) + "\n")
        rounds = sorted({int(r["round"]) for r in records})
        print(f"class {class_id}: {len(records)} sprites, rounds {rounds}, captures {reasons}", flush=True)
        if spec.mode(class_id) == "new" and len(records) < MIN_SPRITES_NEW:
            problems.append(
                f"class {class_id}: only {len(records)} usable cut-outs (at least {MIN_SPRITES_NEW}); "
                "add captures with exactly one part"
            )
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", flush=True)
        return 1
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "next_round": new_round + 1 if assigned_new else new_round,
        "captures": dict(sorted(known.items())),
    }
    atomic_write_text(ledger_path, json.dumps(payload, indent=1) + "\n")
    return 0
