"""Catalog of parts and bags for QML: lists and mutations."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..backend.interfaces import Repository
from ..backend.models import Bag, BagPart, Part
from ..backend.text import (
    P_NUMBER_MAX,
    clean_article_number,
    clean_text,
    parse_p_number,
    part_number_key,
    valid_article_number,
    valid_part_number,
)
from ..client.api import describe_error
from ..qt.dispatch import run_task
from ..qt.meta import Property, Slot
from ..services import StationState
from . import serialize


class CatalogController(QObject):
    changed = Signal()
    deleted = Signal(int)

    def __init__(
        self,
        repository: Repository,
        state: StationState | None = None,
        parent: QObject | None = None,
        *,
        delete_captures: Callable[[int], Any] | None = None,
    ) -> None:
        """``delete_captures(class_id)``: remove a part's teaching captures on the
        workstation (``DELETE /captures?class_id=``). Without it, deleting is local only."""
        super().__init__(parent)
        self._repo = repository
        self._state = state
        self._delete_captures = delete_captures
        self._deleting = False
        self._delete_error = ""
        self._revision = 0
        self._cache: dict[str, Any] = {}
        """Lists read per keystroke (search, part number check); cleared with every ``changed``."""
        if state is not None:
            state.snapshotChanged.connect(self._on_catalog)
        self._last_classes: tuple[object, ...] = self._catalog_key()

    def _trained(self) -> set[int] | None:
        return self._state.trained_classes if self._state is not None else None

    def _bundle(self) -> str | None:
        return self._state.active_bundle_id if self._state is not None else None

    def _new_classes(self) -> frozenset[int] | None:
        return self._state.active_new_classes if self._state is not None else None

    def _catalog_key(self) -> tuple[object, ...]:
        snap = self._state.snapshot if self._state is not None else None
        prints = (
            tuple((s.class_id, s.fingerprint, s.n_images) for s in snap.captures.sets)
            if snap is not None and snap.captures is not None
            else None
        )
        sets = snap.active_capture_sets if snap is not None else None
        return (self._trained(), self._bundle(), self._new_classes(), prints, sets)

    def _pending(self, part: Part) -> bool | None:
        return self._state.retrain_pending(part) if self._state is not None else None

    def _on_catalog(self) -> None:
        key = self._catalog_key()
        if key != self._last_classes:
            self._last_classes = key
            self._emit_changed()

    def _parts_map(self) -> dict[int, Part]:
        return {p.class_number: p for p in self._parts()}

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def _emit_changed(self) -> None:
        """Clear the cache *before* notifying: QML re-reads its bindings during the emit,
        ahead of ordinary slots, so clearing in a connected slot came too late."""
        self._revision += 1
        self._cache.clear()
        self.changed.emit()

    def reload(self) -> None:
        """Re-read the catalog, e.g. after it was restored from the workstation mirror."""
        self._emit_changed()

    def _cached(self, key: str, load: Any) -> Any:
        if key not in self._cache:
            self._cache[key] = load()
        return self._cache[key]

    def _parts(self) -> list[Part]:
        return self._cached("part_models", self._repo.list_parts)

    def _bags(self) -> list[Bag]:
        return self._cached("bag_models", self._repo.list_bags)

    @Property(int, notify=changed)
    def revision(self) -> int:
        """Counts catalog changes. QML bindings that look up via a slot
        (``getPart``/``getBag``) read it first so they re-evaluate after a save."""
        return self._revision

    @Property(list, notify=changed)
    def parts(self) -> list:
        trained = self._trained()
        return self._cached(
            "parts",
            lambda: [
                serialize.part_to_dict(p, trained, self._bundle(), self._new_classes(), self._pending(p))
                for p in self._parts()
            ],
        )

    @Property(list, notify=changed)
    def bags(self) -> list:
        parts, trained = self._parts_map(), self._trained()
        return self._cached("bags", lambda: [serialize.bag_to_dict(b, parts, trained) for b in self._bags()])

    @Slot(int, result="QVariant")
    def getPart(self, class_number: int) -> dict:
        part = self._repo.get_part(class_number)
        if not part:
            return {}
        return serialize.part_to_dict(
            part, self._trained(), self._bundle(), self._new_classes(), self._pending(part)
        )

    @Slot(str, result="QVariant")
    def getBag(self, bag_id: str) -> dict:
        bag = self._repo.get_bag(bag_id)
        return serialize.bag_to_dict(bag, self._parts_map(), self._trained()) if bag else {}

    @Slot(str, result=bool)
    def isPartNumberValid(self, part_number: str) -> bool:
        return valid_part_number(clean_text(part_number))

    @Slot(str, int, result=bool)
    def isPartNumberAvailable(self, part_number: str, except_class: int = -1) -> bool:
        """Valid and not used by another part (case and spacing do not matter)."""
        part_number = clean_text(part_number)
        key = part_number_key(part_number)
        return valid_part_number(part_number) and all(
            part_number_key(p.part_number) != key for p in self._parts() if p.class_number != except_class
        )

    @Slot(str, result=bool)
    def isArticleNumberValid(self, article_number: str) -> bool:
        return valid_article_number(clean_article_number(article_number))

    @Slot(str, result=bool)
    def isArticleNumberAvailable(self, article_number: str) -> bool:
        article_number = clean_article_number(article_number)
        return valid_article_number(article_number) and self._repo.get_bag(article_number) is None

    @Property(int, constant=True)
    def maxPNumber(self) -> int:
        return P_NUMBER_MAX

    @Slot("QVariant", result=bool)  # type: ignore[arg-type]
    def isPNumberAvailable(self, p_number: object) -> bool:
        number = parse_p_number(p_number)
        return number is not None and all(bag.p_number != number for bag in self._bags())

    def create_taught_part(
        self,
        part_number: str,
        description: str,
        class_number: int,
        images: int,
        instances: int,
        *,
        capture_session: str | None = None,
    ) -> int:
        """Store a part taught in the wizard (class number reserved at its start)."""
        self._repo.create_part(
            Part(
                class_number=class_number,
                part_number=clean_text(part_number),
                description=clean_text(description),
                updated=self._today(),
                images=images,
                instances=instances,
                trained=False,
                locally_edited=True,
            ),
            capture_session=capture_session,
        )
        self._emit_changed()
        return class_number

    def mark_retaught(
        self,
        class_number: int,
        images: int,
        instances: int,
        base_bundle: str | None = None,
        *,
        capture_session: str | None = None,
    ) -> bool:
        """Record a change to the part's training images. ``serialize.retrain_pending``
        compares capture fingerprints when available and falls back to the bundle ID."""
        part = self._repo.get_part(class_number)
        if part is None:
            return False
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._repo.upsert_part(
            part.model_copy(
                update={
                    "images": images,
                    "instances": instances,
                    "retaught_at": stamp,
                    "updated": self._today(),
                    # Keep the bundle of the moment the old images were deleted.
                    "retaught_base_bundle": base_bundle
                    if base_bundle is not None
                    else (part.retaught_base_bundle or ""),
                }
            ),
            capture_session=capture_session,
        )
        self._emit_changed()
        return True

    @Slot(str, "QVariant", str, "QVariantMap", result=str)  # type: ignore[arg-type]
    def createBag(self, article_number: str, p_number: object, description: str, parts: dict) -> str:
        """New bag under its article number; ``parts``: ``{class number: qty}``; the
        description is optional. Returns the article number, or ``""`` when an input is
        invalid or taken."""
        article_number, description = clean_article_number(article_number), clean_text(description)
        number = parse_p_number(p_number)
        bag_parts = self._bag_parts(parts)
        if not (
            self.isArticleNumberAvailable(article_number)
            and number is not None
            and self.isPNumberAvailable(number)
            and bag_parts
        ):
            return ""
        self._repo.upsert_bag(
            Bag(
                id=article_number,
                p_number=number,
                description=description,
                updated=self._today(),
                parts=bag_parts,
                locally_edited=True,
            )
        )
        self._emit_changed()
        return article_number

    @Slot(int, str, str, result=bool)
    def updatePart(self, class_number: int, part_number: str, description: str) -> bool:
        existing = self._repo.get_part(class_number)
        part_number, description = clean_text(part_number), clean_text(description)
        if existing is None or not self.isPartNumberAvailable(part_number, class_number):
            return False
        self._repo.upsert_part(
            existing.model_copy(
                update={
                    "part_number": part_number,
                    "description": description,
                    "updated": self._today(),
                    "locally_edited": True,
                }
            )
        )
        self._emit_changed()
        return True

    @Slot(str, str, "QVariantMap", result=bool)
    def updateBag(self, bag_id: str, description: str, parts: dict) -> bool:
        """Article number and P number are immutable; description (optional) and parts
        change."""
        existing = self._repo.get_bag(bag_id)
        description = clean_text(description)
        bag_parts = self._bag_parts(parts)
        if existing is None or not bag_parts:
            return False
        self._repo.upsert_bag(
            existing.model_copy(
                update={
                    "description": description,
                    "parts": bag_parts,
                    "updated": self._today(),
                    "locally_edited": True,
                }
            )
        )
        self._emit_changed()
        return True

    @Property(bool, notify=changed)
    def deleting(self) -> bool:
        return self._deleting

    @Property(str, notify=changed)
    def deleteError(self) -> str:
        return self._delete_error

    @Slot(int)
    def deletePart(self, class_number: int) -> None:
        """Delete a part, its captures on the workstation first. Every training includes
        every part with captures there, so a part whose captures stay would come back.
        ``deleted(class_number)`` on success; ``deleteError`` otherwise (the part stays)."""
        part = self._repo.get_part(class_number)
        if part is None or self._deleting:
            return
        if self._delete_captures is None:
            self._delete_local(class_number)
            return
        class_id, remove = part.class_number, self._delete_captures
        self._deleting, self._delete_error = True, ""
        self._emit_changed()

        def done(_: Any) -> None:
            self._deleting = False
            self._delete_local(class_number)

        def failed(exc: BaseException) -> None:
            self._deleting = False
            if getattr(exc, "error_code", "") == "training_running":
                self._delete_error = (
                    "A running training uses the images of this part. Delete it again after training."
                )
            else:
                self._delete_error = f"Captures on the workstation not deleted: {describe_error(exc)}"
            self._emit_changed()

        run_task(lambda: remove(class_id), done, failed)

    def _delete_local(self, class_number: int) -> None:
        self._repo.delete_part(class_number)
        self._emit_changed()
        self.deleted.emit(class_number)

    @Slot(str)
    def deleteBag(self, bag_id: str) -> None:
        self._repo.delete_bag(bag_id)
        self._emit_changed()

    def _bag_parts(self, parts: dict | None) -> list[BagPart]:
        """``{class number: qty}`` from QML (keys arrive as strings) → bag lines; empty
        when a quantity is not positive or a part is unknown."""
        lines = []
        for key, qty in (parts or {}).items():
            try:
                class_number, qty = int(key), int(qty)
            except (TypeError, ValueError):
                return []
            if qty <= 0 or self._repo.get_part(class_number) is None:
                return []
            lines.append(BagPart(class_number=class_number, qty=qty))
        return lines
