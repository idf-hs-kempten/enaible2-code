"""The index of a corpus: stable ids, matching per scene, capping.

`annotation_id = scene_id * 1000 + 1 + t` for the truth row of instance `t` and
`+ 501 + t` for its SAM3 row, so ids survive across versions. Capping keeps the SAM3 rows
with the smallest `sha256(annotation_id)`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

PER_SCENE = 1000
TRUTH_OFFSET = 1
SAM3_OFFSET = 501
MAX_INSTANCES = SAM3_OFFSET - TRUTH_OFFSET
IOU_MATCH = 0.5
UNKNOWN_SUPERCLASS = "unknown"


def _box(values: Any) -> tuple[float, float, float, float]:
    x, y, width, height = (float(v) for v in values)
    return x, y, width, height


def iou(
    first: tuple[float, float, float, float], second: tuple[float, float, float, float]
) -> float:
    """IoU of two `xywh` boxes."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - intersection
    return float(intersection / union) if union > 0 else 0.0


def match(
    truth: list[dict[str, Any]], detections: list[dict[str, Any]], *, threshold: float = IOU_MATCH
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedy matching by descending IoU. Returns the pairs `(detection, truth, iou)`, the
    unused detections and the missed truth boxes.
    """
    candidates = []
    for d_index, detection in enumerate(detections):
        for t_index, entry in enumerate(truth):
            value = iou(_box(detection["box_xywh"]), _box(entry["bbox"]))
            if value >= threshold:
                candidates.append((value, d_index, t_index))
    candidates.sort(reverse=True)

    pairs: list[tuple[int, int, float]] = []
    used_detections: set[int] = set()
    used_truth: set[int] = set()
    for value, d_index, t_index in candidates:
        if d_index in used_detections or t_index in used_truth:
            continue
        used_detections.add(d_index)
        used_truth.add(t_index)
        pairs.append((d_index, t_index, value))

    spurious = [i for i in range(len(detections)) if i not in used_detections]
    missed = [i for i in range(len(truth)) if i not in used_truth]
    return pairs, spurious, missed


def truth_id(scene_id: int, index: int) -> int:
    return scene_id * PER_SCENE + TRUTH_OFFSET + index


def sam3_id(scene_id: int, index: int) -> int:
    return scene_id * PER_SCENE + SAM3_OFFSET + index


def rows_for_scene(
    described: Mapping[str, Any],
    detections: Sequence[Mapping[str, Any]],
    *,
    superclass_of: Mapping[int, str],
) -> list[dict[str, Any]]:
    """Truth and SAM3 rows of one scene; unmatched detections get no row."""
    scene_id = int(described["scene_id"])
    instances = list(described["instances"])
    if len(instances) > MAX_INSTANCES:
        raise ValueError(f"scene {scene_id}: {len(instances)} instances, at most {MAX_INSTANCES}")
    common = {
        "image_id": scene_id,
        "file_name": str(described["file_name"]),
        "capture_id": str(described["stem"]),
        "shot_index": 0,
        "article": "synthetic",
    }
    rows: list[dict[str, Any]] = []
    for t, instance in enumerate(instances):
        bbox = [float(v) for v in instance["bbox"]]
        class_id = int(instance["class_id"])
        rows.append(
            {
                "annotation_id": truth_id(scene_id, t),
                **common,
                "bbox": bbox,
                "area": float(bbox[2] * bbox[3]),
                "class_id": class_id,
                "superclass": superclass_of.get(class_id, UNKNOWN_SUPERCLASS),
                "mask_origin": "generator",
                "has_segmentation": False,
                "box_source": "truth",
                "iou": 1.0,
                "score": None,
            }
        )
    truth = [{"bbox": i["bbox"], "category_id": i["class_id"]} for i in instances]
    pairs, _, _ = match(truth, [dict(d) for d in detections])
    for d_index, t_index, value in sorted(pairs, key=lambda p: p[1]):
        detection = detections[d_index]
        bbox = [float(v) for v in detection["box_xywh"]]
        class_id = int(instances[t_index]["class_id"])
        rows.append(
            {
                "annotation_id": sam3_id(scene_id, t_index),
                **common,
                "bbox": bbox,
                "area": float(bbox[2] * bbox[3]),
                "class_id": class_id,
                "superclass": superclass_of.get(class_id, UNKNOWN_SUPERCLASS),
                "mask_origin": "sam3",
                "has_segmentation": False,
                "box_source": "sam3",
                "iou": round(value, 4),
                "score": float(detection.get("score", 0.0)),
            }
        )
    return rows


def counts(rows: Iterable[Mapping[str, Any]], source: str) -> Counter[int]:
    """Rows per class of one box source: `sam3` = matched crops, `truth` = placed parts."""
    return Counter(int(r["class_id"]) for r in rows if r["box_source"] == source)


def rank(annotation_id: int) -> int:
    return int.from_bytes(hashlib.sha256(f"cap|{annotation_id}".encode()).digest()[:8], "big")


def cap(rows: Sequence[dict[str, Any]], target: int) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """At most `target` SAM3 rows per class, lowest hash rank first; truth rows stay.

    Returns the rows and, per class, how many were dropped.
    """
    by_class: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if row["box_source"] == "sam3":
            by_class.setdefault(int(row["class_id"]), []).append(row)
    dropped_ids: set[int] = set()
    dropped: dict[int, int] = {}
    for class_id, members in by_class.items():
        if len(members) <= target:
            continue
        ordered = sorted(members, key=lambda r: rank(int(r["annotation_id"])))
        for row in ordered[target:]:
            dropped_ids.add(int(row["annotation_id"]))
        dropped[class_id] = len(members) - target
    kept = [r for r in rows if int(r["annotation_id"]) not in dropped_ids]
    return kept, dict(sorted(dropped.items()))


def index_text(rows: Iterable[Mapping[str, Any]]) -> str:
    """The index as JSONL sorted by `annotation_id`, byte-identical for the same content."""
    ordered = sorted(rows, key=lambda r: int(r["annotation_id"]))
    return "".join(json.dumps(dict(r), sort_keys=True) + "\n" for r in ordered)


def split_payload(stems: Iterable[str], *, name: str, content: str) -> dict[str, Any]:
    """A split file assigning every scene to `train`; `split_hash` covers the index content."""
    assignment = {stem: "train" for stem in sorted(stems)}
    digest = hashlib.sha256(
        json.dumps({"assignment": assignment, "content": content}, sort_keys=True).encode()
    ).hexdigest()
    return {
        "name": name,
        "strategy": "all-train",
        "grouping_key": "capture_id",
        "seed": 0,
        "dataset": "synthetic/corpus",
        "assignment": assignment,
        "statistics": {"captures": len(assignment)},
        "split_hash": "sha256:" + digest,
    }
