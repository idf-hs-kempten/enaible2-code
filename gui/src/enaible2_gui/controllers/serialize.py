"""Helpers to convert domain models into plain dict/list structures for QML."""

from __future__ import annotations

from collections.abc import Mapping

from ..backend.models import Bag, Part


def retrain_pending(
    part: Part,
    active_bundle_id: str | None,
    active_new_classes: frozenset[int] | set[int] | None,
    *,
    fingerprint: str | None = None,
    active_capture_sets: Mapping[int, str] | None = None,
) -> bool:
    """Whether the part was re-taught and the active model does not include it yet.

    Compares the capture fingerprint on the workstation with the active bundle's
    `capture_sets`. Without fingerprints, the re-teach mark is cleared once a different
    bundle lists the class in `new_classes`.
    """
    if fingerprint is not None and active_capture_sets is not None:
        if not fingerprint:
            return bool(part.retaught_at) or part.retaught_base_bundle is not None
        return active_capture_sets.get(part.class_number) != fingerprint
    if not part.retaught_at and part.retaught_base_bundle is None:
        return False
    if not active_bundle_id or active_new_classes is None:
        return True
    if active_bundle_id == (part.retaught_base_bundle or ""):
        return True
    return part.class_number not in active_new_classes


def trained_of(part: Part, trained_classes: set[int] | None) -> bool | None:
    """Trained = the class is in the active model's catalog. ``None``: no catalog known."""
    if trained_classes is None:
        return None
    return part.class_number in trained_classes


def part_to_dict(
    p: Part,
    trained_classes: set[int] | None = None,
    active_bundle_id: str | None = None,
    active_new_classes: frozenset[int] | None = None,
    pending: bool | None = None,
) -> dict:
    """``pending``: ``StationState.retrain_pending`` when a station is known (fingerprint),
    otherwise the fallback rule from the ids alone."""
    trained = trained_of(p, trained_classes)
    return {
        "id": p.class_number,
        "part_number": p.part_number,
        "description": p.description,
        "updated": p.updated,
        "images": p.images,
        "instances": p.instances,
        "trained": trained,
        "trainedKnown": trained is not None,
        "retaughtAt": p.retaught_at,
        "retrainPending": retrain_pending(p, active_bundle_id, active_new_classes)
        if pending is None
        else pending,
    }


def bag_to_dict(
    b: Bag, parts: dict[int, Part] | None = None, trained_classes: set[int] | None = None
) -> dict:
    """``parts`` per line carry the class number as ``id`` (the part's key in QML)."""
    untrained: list[int] = []
    for line in b.parts:
        part = (parts or {}).get(line.class_number)
        if part is None or trained_of(part, trained_classes) is False:
            untrained.append(line.class_number)
    return {
        "id": b.id,
        "pNumber": b.p_number,
        "description": b.description,
        "updated": b.updated,
        "typeCount": b.type_count,
        "totalQty": b.total_qty,
        "parts": [{"id": p.class_number, "qty": p.qty} for p in b.parts],
        "untrained": untrained,
        "inspectable": not untrained and bool(b.parts),
    }
