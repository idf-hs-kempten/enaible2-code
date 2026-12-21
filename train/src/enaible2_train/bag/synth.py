"""Synthetic bags from a corpus instance table, for calibrating the evidence pool.

Every scene is built to its content, so the true classes are the bill of materials and
every synthetic bag is correctly packed. Faulty cases come from `cases.build_cases`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from enaible2_train.bag.cases import Part, Shot, Unit

BOX_SOURCES = ("truth", "sam3")
"""The instance table lists each part up to twice: as the generator box and as the
SAM3 box matched to it."""


def read_units(path: Path, *, box_source: str = "truth") -> list[Unit]:
    """One unit per scene with the bill of materials from the true classes of one box source."""
    if box_source not in BOX_SOURCES:
        raise ValueError(f"unknown box source {box_source!r}, expected one of {BOX_SOURCES}")
    by_capture: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "box_source" not in row:
                raise ValueError(f"{path}:{number}: row without `box_source`")
            if row["box_source"] == box_source:
                by_capture[str(row["capture_id"])].append(row)

    units = []
    for capture, rows in sorted(by_capture.items()):
        parts = tuple(
            Part(instance_id=str(r["annotation_id"]), class_id=int(r["class_id"])) for r in rows
        )
        units.append(
            Unit(
                capture_id=capture,
                article=str(rows[0].get("article", "synth")),
                bom=dict(Counter(p.class_id for p in parts)),
                shots=(Shot(index=0, parts=parts),),
            )
        )
    return units
