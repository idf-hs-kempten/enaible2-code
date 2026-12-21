"""In-process fake of production-inference and training for tests and development.

Fault injection and default scenarios are described in docs/ARCHITECTURE.md (Fake server).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

import httpx
import numpy as np
from enaible2_core.bag.policy import PoolSettings
from enaible2_core.bag.pool import EvidenceBuilder, OrderTooLargeError
from enaible2_core.bundle.manifest import BundleInfo, ClassEntry, Manifest
from enaible2_core.contracts.bag import BOM, BOMEntry
from enaible2_core.station.api import (
    CATALOG_MIRROR_KEEP,
    CATALOG_MIRROR_MAX_BYTES,
    TRAINING_RUNNING,
    AutoActivationOut,
    CaptureOut,
    CaptureSetOut,
    CaptureSetsOut,
    CatalogMirrorOut,
    CatalogOut,
    ConfigOut,
    CountLine,
    DiskOut,
    ErrorOut,
    FactorySpriteOut,
    FactorySpritesOut,
    HealthOut,
    InspectionCreate,
    InspectionCreated,
    InspectionSummary,
    JobCreate,
    JobsOut,
    JobState,
    ModelsOut,
    PolicyPreviewOut,
    PowerOffIn,
    PowerOffOut,
    ShotResult,
    StageState,
    capture_fingerprint,
)
from enaible2_core.station.config import StationConfig


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_classes() -> list[ClassEntry]:
    """The factory model knows every class of the shipped parts master."""
    path = Path(__file__).resolve().parents[1] / "data" / "parts_master.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        return [
            ClassEntry(
                class_id=int(p["class_number"]),
                part_number=str(p["part_number"]),
                description=str(p.get("description", "")),
            )
            for p in doc["parts"]
        ]
    except Exception:
        return [
            ClassEntry(class_id=i, part_number=f"100-{i:03d}", description=f"Part {i}") for i in range(10)
        ]


@dataclass
class ShotPlan:
    decision: str  # accept | reject | need_more
    reason: str | None = None
    missing: dict[int, int] = field(default_factory=dict)
    extra: dict[int, int] = field(default_factory=dict)
    foreign: int = 0


def default_decide(bag_id: str, shot_index: int, kind: str, max_shots: int, bom: list[Any]) -> ShotPlan:
    if bag_id.endswith("7"):
        if shot_index + 1 >= min(2, max_shots):
            return ShotPlan("reject", "final-reject", missing={bom[0].class_id: 1}, foreign=1)
        return ShotPlan("need_more")
    if shot_index + 1 >= min(2, max_shots):
        return ShotPlan("accept", "early-accept")
    return ShotPlan("need_more")


@dataclass
class _Session:
    body: InspectionCreate
    created: InspectionCreated
    created_at: str
    shots: dict[int, ShotResult] = field(default_factory=dict)
    decided: str | None = None
    reason: str | None = None
    aborted: bool = False


FAKE_WARNINGS = [
    "False accepts: 1 of 4480 on the holdout set",
    "100-001 (0) recognized worse: 97.0% → 88.0% on holdout (240 crops)",
]
"""Warnings the fake training service reports (like production-training's checks)."""


class FakeStation:
    def __init__(
        self,
        *,
        latency_s: float = 0.0,
        classes: list[ClassEntry] | None = None,
        config: StationConfig | None = None,
    ) -> None:
        self.lock = threading.RLock()
        self.latency_s = latency_s
        self.down = False
        self.status = "ready"
        self.training_online = True
        self.training_broken = False
        self.classes = classes if classes is not None else default_classes()
        self.config = config if config is not None else StationConfig()
        self.config_error: str | None = None
        self.sessions: dict[str, _Session] = {}
        self.log: list[InspectionSummary] = []
        self.captures: dict[str, tuple[CaptureOut, bytes]] = {}
        self.factory_sprites: dict[int, int] = {c.class_id: 3 for c in self.classes}
        """class → number of factory sprites (`GET /sprites`); like the station, a few
        classes have none."""
        for missing in sorted(self.factory_sprites)[-2:]:
            del self.factory_sprites[missing]
        self.decide: Callable[[str, int, str, int, list[Any]], ShotPlan] = default_decide
        self.capture_detections: Callable[[int, int], int] = lambda class_id, index: 1
        self.capture_extent: Callable[[int, int], int] = lambda class_id, index: 300
        self.smoke_fail: set[str] = set()
        self.requests: list[tuple[str, str]] = []
        self.shot_requests: list[tuple[str, int, bytes]] = []
        self._fail: list[tuple[str, Any]] = []
        self._timeout_shots = 0
        self.jobs: dict[str, JobState] = {}
        self.job_ticks: dict[str, int] = {}
        self.job_prints: dict[str, dict[int, str]] = {}
        """Fingerprints of the captures a job was created with (production-training freezes them)."""
        self.disk_level: str | None = "ok"
        self.restarts = 0
        self.poweroff_reasons: list[str] = []
        """``POST /station/poweroff`` only records the reason; nothing is switched off."""
        self.busy: str | None = None
        self.warnings: list[str] = []
        self.exclusive_training = True
        self.block_training = False
        self.auto_activate = False
        self.auto_activation: AutoActivationOut | None = None
        self.boot_seq = 1
        self.mirrors: list[tuple[CatalogMirrorOut, bytes]] = []
        """Catalog mirrors (``PUT/GET /catalog/mirror``), the newest ``CATALOG_MIRROR_KEEP``."""
        self.open_seq: int | None = None
        self._seq = 0
        self._job_seq = 0
        self._generation = 0
        factory = self._bundle("20260101-120000_00000001", "Factory model", factory=True)
        self.bundles: list[BundleInfo] = [factory]
        self.active_id: str | None = factory.bundle_id
        # (activated, previously active) like ``activations.jsonl``; gives ``previous_id``
        self.activations: list[tuple[str, str | None]] = []
        self.transport = httpx.MockTransport(self.handle)

    def fail_next(self, n: int = 1, error: Any = None, path_prefix: str = "") -> None:
        """``error``: an exception *class*/instance (transport) or an int (HTTP status)."""
        with self.lock:
            for _ in range(n):
                self._fail.append((path_prefix, error if error is not None else httpx.ConnectError))

    def timeout_after_processing(self, n: int = 1) -> None:
        with self.lock:
            self._timeout_shots += n

    def restart(self) -> None:
        with self.lock:
            self.sessions.clear()

    @staticmethod
    def _json(status: int, model: Any) -> httpx.Response:
        payload = model.model_dump(mode="json") if hasattr(model, "model_dump") else model
        return httpx.Response(status, json=payload)

    @classmethod
    def _error(cls, status: int, code: str, detail: str, retryable: bool = False) -> httpx.Response:
        return cls._json(status, ErrorOut(error_code=code, detail=detail, retryable=retryable))

    def _bundle(
        self,
        bundle_id: str,
        label: str,
        *,
        factory: bool = False,
        new_classes: tuple[int, ...] = (),
        status: str = "active",
        base: str | None = None,
        frr: float = 0.14,
        class_report: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
        capture_sets: dict[int, str] | None = None,
    ) -> BundleInfo:
        self._generation += 1
        # Keys as production-training (`training/gates.py`) writes them to `metrics.json`.
        metrics: dict[str, Any] = {
            "eval_bags_frr": frr,
            "eval_bags_false_accepts": 1.0,
            "eval_bags_negatives": 5000.0,
            "eval_bags_far_upper": 0.0009,
            "synth_frr_final": 0.08,
            "accept_at": 0.9,
            "final_at": 0.55,
        }
        if class_report is not None:
            metrics["class_report"] = class_report
        if warnings is not None:
            metrics["warnings"] = warnings
        manifest = Manifest(
            bundle_id=bundle_id,
            created_at=_now(),
            state_dict_sha256="0" * 56 + bundle_id[-8:],
            arch="convnext_base",
            num_classes=len(self.classes),
            files={},
            base_bundle=base,
            new_classes=new_classes,
            capture_sets=capture_sets or {},
            label=label,
        )
        return BundleInfo(
            bundle_id=bundle_id,
            status=status,  # type: ignore[arg-type]
            factory=factory,
            manifest=manifest,
            metrics=metrics,
            generation=self._generation,
        )

    def class_report(self, new_classes: list[ClassEntry], base: str | None) -> dict[str, Any]:
        """Like production-training's ``metrics["class_report"]``: the first known class
        got worse, the second better, the new classes have no ``before``."""
        new_ids = {c.class_id for c in new_classes}
        old = [c for c in self.classes if c.class_id not in new_ids][:3]
        rows: list[dict[str, Any]] = []
        for i, entry in enumerate(old):
            before, after = (0.97, 0.88) if i == 0 else ((0.9, 0.95) if i == 1 else (0.99, 0.99))
            rows.append(
                {
                    "class_id": entry.class_id,
                    "part_number": entry.part_number,
                    "description": entry.description,
                    "before": before,
                    "after": after,
                    "delta": round(after - before, 4),
                    "support": 120,
                }
            )
        for entry in new_classes:
            rows.append(
                {
                    "class_id": entry.class_id,
                    "part_number": entry.part_number,
                    "description": entry.description,
                    "before": None,
                    "after": 0.93,
                    "delta": None,
                    "support": 60,
                }
            )
        confusions = []
        if len(old) >= 2:
            confusions.append(
                {
                    "true_id": old[0].class_id,
                    "true_part_number": old[0].part_number,
                    "true_description": old[0].description,
                    "pred_id": old[1].class_id,
                    "pred_part_number": old[1].part_number,
                    "pred_description": old[1].description,
                    "count": 14,
                    "share": 0.12,
                }
            )
        return {
            "base_bundle": base,
            "sets": ["holdout-synthetic", "holdout-real"],
            "classes": rows,
            "degraded": [old[0].class_id] if old else [],
            "confusions": confusions,
        }

    def _class(self, class_id: int) -> ClassEntry:
        for entry in self.classes:
            if entry.class_id == class_id:
                return entry
        return ClassEntry(class_id=class_id)

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        with self.lock:
            self.requests.append((request.method, path))
            if self.down:
                raise httpx.ConnectError("fake: connection refused", request=request)
            for i, (prefix, error) in enumerate(self._fail):
                if path.startswith(prefix):
                    del self._fail[i]
                    if isinstance(error, int):
                        return self._error(error, f"http_{error}", "fake: injected", retryable=error >= 500)
                    if isinstance(error, type):
                        raise error("fake: injected", request=request)
                    raise error
        if self.latency_s:
            time.sleep(self.latency_s)
        for method, pattern, fn in self._routes():
            if method == request.method:
                m = re.fullmatch(pattern, path)
                if m:
                    with self.lock:
                        return fn(request, *m.groups())
        return self._error(404, "not_found", f"{request.method} {path}")

    def _routes(self) -> list[tuple[str, str, Callable[..., httpx.Response]]]:
        return [
            ("GET", r"/health", self._health),
            ("GET", r"/health/live", lambda r: httpx.Response(200, json={"live": True})),
            ("GET", r"/catalog", self._catalog),
            ("PUT", r"/catalog/mirror", self._put_mirror),
            ("GET", r"/catalog/mirror", self._get_mirror),
            ("GET", r"/catalog/mirror/info", self._mirror_info),
            ("GET", r"/config", self._get_config),
            ("PUT", r"/config", self._put_config),
            ("POST", r"/config/preview", self._preview),
            ("POST", r"/station/poweroff", self._poweroff),
            ("GET", r"/inspections", self._list_inspections),
            ("PUT", r"/inspections/([^/]+)", self._create_inspection),
            ("GET", r"/inspections/([^/]+)", self._get_inspection),
            ("PUT", r"/inspections/([^/]+)/shots/(\d+)", self._put_shot),
            ("POST", r"/inspections/([^/]+)/abort", self._abort),
            ("GET", r"/log/export\.zip", self._export),
            ("GET", r"/captures/sets", self._capture_sets),
            ("GET", r"/captures", self._list_captures),
            ("PUT", r"/captures/([^/]+)", self._put_capture),
            ("GET", r"/captures/([^/]+)/preview\.jpg", self._capture_preview),
            ("GET", r"/captures/([^/]+)/thumb\.jpg", self._capture_thumb),
            ("GET", r"/sprites", self._factory_sprites),
            ("GET", r"/sprites/(\d+)/([0-9a-f]{12})/(thumb|image)\.jpg", self._factory_sprite_image),
            ("DELETE", r"/captures", self._delete_class_captures),
            ("DELETE", r"/captures/([^/]+)", self._delete_capture),
            ("GET", r"/models", self._models),
            ("POST", r"/models/rollback", self._rollback),
            ("POST", r"/models/([^/]+)/activate", self._activate),
            ("GET", r"/training/health", self._training_health),
            ("GET", r"/training/jobs", self._jobs),
            ("PUT", r"/training/jobs/([^/]+)", self._create_job),
            ("GET", r"/training/jobs/([^/]+)", self._get_job),
            ("POST", r"/training/jobs/([^/]+)/cancel", self._cancel_job),
            ("POST", r"/training/jobs/([^/]+)/resume", self._resume_job),
            ("GET", r"/training/jobs/([^/]+)/log", self._job_log),
        ]

    def training_blocked(self) -> bool:
        """A job is queued or running and holds the GPU (or ``block_training``)."""
        if self.block_training:
            return True
        return self.exclusive_training and any(j.status in ("queued", "running") for j in self.jobs.values())

    def _training_refused(self) -> httpx.Response | None:
        if self.training_blocked():
            return self._error(409, TRAINING_RUNNING, "Training in progress. Inspection is paused.")
        return None

    def _health(self, request: httpx.Request) -> httpx.Response:
        blocked = self.training_blocked()
        status = "starting" if blocked else self.status
        if status == "ready" and self.warnings:
            status = "degraded"
        ready = status in ("ready", "degraded")
        detail = "fake" if ready else "Loading models"
        if blocked:
            detail = "Training in progress. Inspection paused and model unloaded."
        elif self.warnings:
            detail = "; ".join(self.warnings)
        return self._json(
            200,
            HealthOut(
                service="inference",
                status=status,  # type: ignore[arg-type]
                ready=ready,
                detail=detail,
                inspection_blocked="training" if blocked else None,
                warnings=list(self.warnings),
                auto_activation=self.auto_activation,
                bundle_id=self.active_id,
                device="cuda:0",
                config_error=self.config_error,
                disk_free_gb=812.5,
                peers={"training": self.training_online},
                busy=self.busy,
                busy_s=3.0 if self.busy else None,
                restarts=self.restarts,
                disk=None
                if self.disk_level is None
                else DiskOut(
                    free_gb={"ok": 812.5, "low": 18.0, "critical": 3.2}.get(self.disk_level, 812.5),
                    level=self.disk_level,  # type: ignore[arg-type]
                    db_gb=1.2,
                    images_gb=40.5,
                    captures_gb=3.1,
                ),
            ),
        )

    def _not_ready(self) -> httpx.Response | None:
        if self.status not in ("ready", "degraded"):
            return self._error(503, "starting", "Loading models", retryable=True)
        return None

    def _catalog(self, request: httpx.Request) -> httpx.Response:
        return self._json(200, CatalogOut(bundle_id=self.active_id or "", classes=self.classes))

    def _put_mirror(self, request: httpx.Request) -> httpx.Response:
        data = request.content
        if len(data) > CATALOG_MIRROR_MAX_BYTES:
            return self._error(413, "too_large", f"catalog larger than {CATALOG_MIRROR_MAX_BYTES} bytes")
        if not data:
            return self._error(422, "invalid_catalog", "empty body")
        raw_seq = request.url.params.get("client_seq")
        client_seq = int(raw_seq) if raw_seq is not None else None
        digest = hashlib.sha256(data).hexdigest()
        if self.mirrors and self.mirrors[-1][0].sha256 == digest:
            return self._json(200, self.mirrors[-1][0].model_copy(update={"unchanged": True}))
        problem = _sqlite_problem(data)
        if problem:
            return self._error(422, "invalid_catalog", problem)
        seq = (self.mirrors[-1][0].seq if self.mirrors else 0) + 1
        meta = CatalogMirrorOut(
            seq=seq,
            bytes=len(data),
            sha256=digest,
            client_seq=client_seq,
            received_wall=_now(),
            boot_seq=self.boot_seq,
        )
        self.mirrors = [*self.mirrors, (meta, data)][-CATALOG_MIRROR_KEEP:]
        return self._json(200, meta)

    def _mirror_info(self, request: httpx.Request) -> httpx.Response:
        if not self.mirrors:
            return self._error(404, "no_mirror", "no catalog mirror stored")
        return self._json(200, self.mirrors[-1][0])

    def _get_mirror(self, request: httpx.Request) -> httpx.Response:
        if not self.mirrors:
            return self._error(404, "no_mirror", "no catalog mirror stored")
        meta, data = self.mirrors[-1]
        headers = {"X-Mirror-Seq": str(meta.seq), "X-Mirror-Sha256": meta.sha256}
        return httpx.Response(200, content=data, headers=headers)

    def _config_out(self) -> ConfigOut:
        return ConfigOut(
            config=self.config,
            config_hash=self.config.config_hash(),
            policy_source="manual" if self.config.pool.manual else "fit",
            accept_at=self.config.pool.accept_at or 0.946701,
            final_at=self.config.pool.final_at or 0.851286,
            synth_frr_final=0.021,
            error=self.config_error,
        )

    def _get_config(self, request: httpx.Request) -> httpx.Response:
        return self._json(200, self._config_out())

    def _put_config(self, request: httpx.Request) -> httpx.Response:
        try:
            config = StationConfig.model_validate(json.loads(request.content))
        except Exception as exc:
            return self._error(422, "invalid_config", str(exc)[:300])
        if config.pool.w_out > 0.5:
            return self._error(
                409, "policy_refused", "Pool fit collapsed (FRR 100 %), previous settings stay active"
            )
        self.config = config
        return self._json(200, self._config_out())

    def _preview(self, request: httpx.Request) -> httpx.Response:
        try:
            pool = PoolSettings.model_validate(json.loads(request.content))
        except Exception as exc:
            return self._error(422, "invalid_pool", str(exc)[:300])
        if pool.w_out > 0.5:
            return self._json(200, PolicyPreviewOut(ok=False, error="Fit collapsed"))
        accept = pool.accept_at or 0.946701
        final = pool.final_at or 0.851286
        return self._json(
            200,
            PolicyPreviewOut(
                ok=True,
                accept_at=accept,
                final_at=final,
                synth_frr_accept=round(0.3 * accept, 4),
                synth_frr_final=round(0.02 + pool.w_out / 10, 4),
                synth_far_accept=pool.accept_target,
                synth_far_final=pool.final_target,
            ),
        )

    def _poweroff(self, request: httpx.Request) -> httpx.Response:
        body = PowerOffIn.model_validate(json.loads(request.content or b"{}"))
        self.poweroff_reasons.append(body.reason)
        if self.training_blocked():
            return self._json(
                202,
                PowerOffOut(
                    accepted=True,
                    workstation="stays_on",
                    detail="Training in progress. The workstation will shut down "
                    "when training succeeds (simulation)",
                ),
            )
        return self._json(202, PowerOffOut(accepted=True, detail="Workstation is shutting down (fake)"))

    def _create_inspection(self, request: httpx.Request, inspection_id: str) -> httpx.Response:
        if (resp := self._training_refused() or self._not_ready()) is not None:
            return resp
        try:
            body = InspectionCreate.model_validate(json.loads(request.content))
        except Exception as exc:
            return self._error(422, "invalid_inspection", str(exc)[:300])
        if body.inspection_id != inspection_id:
            return self._error(422, "id_mismatch", "inspection_id in path and body differ")
        existing = self.sessions.get(inspection_id)
        if existing is not None:
            return self._json(200, existing.created)
        known = {c.class_id for c in self.classes}
        unknown = sorted(line.class_id for line in body.bom if line.class_id not in known)
        if not unknown:
            try:
                EvidenceBuilder(
                    BOM(entries=tuple(BOMEntry(class_id=ln.class_id, quantity=ln.qty) for ln in body.bom)),
                    generator=np.random.default_rng(0),
                )
            except OrderTooLargeError as exc:
                return self._error(422, "order_too_large", str(exc))
        max_shots = body.max_shots or self.config.inspection.max_shots
        created = InspectionCreated(
            inspection_id=inspection_id,
            bundle_id=self.active_id or "",
            max_shots=max_shots,
            unknown_classes=unknown,
        )
        if not unknown:
            self.sessions[inspection_id] = _Session(body=body, created=created, created_at=_now())
        return self._json(201, created)

    def _count_lines(self, session: _Session, plan: ShotPlan) -> list[CountLine]:
        lines = []
        for line in session.body.bom:
            entry = self._class(line.class_id)
            missing = plan.missing.get(line.class_id, 0)
            extra = plan.extra.get(line.class_id, 0)
            lines.append(
                CountLine(
                    class_id=line.class_id,
                    part_number=entry.part_number,
                    description=entry.description,
                    expected=line.qty,
                    actual=line.qty - missing + extra,
                    missing=missing,
                    extra=extra,
                )
            )
        return lines

    def _put_shot(self, request: httpx.Request, inspection_id: str, index_s: str) -> httpx.Response:
        if (resp := self._training_refused() or self._not_ready()) is not None:
            return resp
        index = int(index_s)
        session = self.sessions.get(inspection_id)
        if session is None:
            return self._error(404, "unknown_inspection", "Unknown inspection (server restarted?)")
        content_type = request.headers.get("content-type", "")
        body = request.content
        kind = "still"
        m = re.search(rb'name="kind"\r\n\r\n([a-z]+)\r\n', body)
        if m:
            kind = m.group(1).decode()
        if "multipart/form-data" not in content_type or b'name="image"' not in body:
            return self._error(422, "no_image", "multipart field 'image' missing")
        img = re.search(rb'name="image".*?\r\n\r\n(.*)\r\n--', body, re.DOTALL)
        self.shot_requests.append((inspection_id, index, img.group(1) if img else b""))
        if index in session.shots:  # idempotent re-send
            return self._json(200, session.shots[index])
        if session.decided is not None or session.aborted:
            return self._error(409, "decided", f"Inspection already decided ({session.decided})")
        if index != len(session.shots):
            return self._error(409, "out_of_order", f"expected shot {len(session.shots)}, got {index}")
        max_shots = session.created.max_shots
        plan = self.decide(session.body.bag_id, index, kind, max_shots, session.body.bom)
        if plan.decision == "need_more" and index + 1 >= max_shots:
            plan = ShotPlan("reject", "final-reject")
        result = ShotResult(
            inspection_id=inspection_id,
            shot_index=index,
            kind=kind,  # type: ignore[arg-type]
            decision=plan.decision,  # type: ignore[arg-type]
            reason=plan.reason,
            confidence=0.97 if plan.decision == "accept" else 0.4,
            accept_at=0.946701,
            final_at=0.851286,
            shots_used=index + 1,
            max_shots=max_shots,
            count_ok=plan.decision == "accept",
            n_detections=sum(line.qty for line in session.body.bom),
            count_lines=self._count_lines(session, plan),
            foreign=plan.foreign,
        )
        session.shots[index] = result
        if plan.decision != "need_more":
            session.decided = plan.decision
            session.reason = plan.reason
            self._log(session)
        if self._timeout_shots > 0:
            self._timeout_shots -= 1
            raise httpx.ReadTimeout("fake: processed, answer lost", request=request)
        return self._json(200, result)

    def _log(self, session: _Session, decision: str | None = None) -> None:
        last = session.shots[max(session.shots)] if session.shots else None
        self._seq += 1
        self.log.insert(
            0,
            InspectionSummary(
                inspection_id=session.created.inspection_id,
                created_at=session.created_at,
                seq=self._seq,
                boot_seq=self.boot_seq,
                bag_id=session.body.bag_id,
                bundle_id=session.created.bundle_id,
                decision=decision or session.decided or "aborted",  # type: ignore[arg-type]
                reason=session.reason,
                shots_used=len(session.shots),
                confidence=last.confidence if last else None,
            ),
        )

    def _abort(self, request: httpx.Request, inspection_id: str) -> httpx.Response:
        session = self.sessions.get(inspection_id)
        if session is None:
            return self._error(404, "unknown_inspection", "Unknown inspection")
        if session.decided is None and not session.aborted:
            session.aborted = True
            try:
                session.reason = json.loads(request.content).get("reason")
            except Exception:
                session.reason = None
            self._log(session, "aborted")
        return httpx.Response(200, json={"ok": True})

    def _list_inspections(self, request: httpx.Request) -> httpx.Response:
        limit = int(request.url.params.get("limit", 50))
        offset = int(request.url.params.get("offset", 0))
        decision = request.url.params.get("decision")
        ordered = sorted(self.log, key=lambda s: s.seq or 0, reverse=True)
        items = [s for s in ordered if not decision or s.decision == decision]
        return httpx.Response(200, json=[s.model_dump(mode="json") for s in items[offset : offset + limit]])

    def _get_inspection(self, request: httpx.Request, inspection_id: str) -> httpx.Response:
        summary = next((s for s in self.log if s.inspection_id == inspection_id), None)
        session = self.sessions.get(inspection_id)
        if summary is None and session is None:
            return self._error(404, "unknown_inspection", "not in the log")
        doc: dict[str, Any] = summary.model_dump(mode="json") if summary else {}
        if session is not None:
            doc["bom"] = [line.model_dump() for line in session.body.bom]
            ordered = [s for _, s in sorted(session.shots.items())]
            # Like production-inference: logged shots are log rows, the deciding
            # ShotResult travels separately as `result`.
            doc["shots"] = [{"shot_index": s.shot_index, "kind": s.kind} for s in ordered]
            if ordered and ordered[-1].decision != "need_more":
                doc["result"] = ordered[-1].model_dump(mode="json")
        return httpx.Response(200, json=doc)

    def _export(self, request: httpx.Request) -> httpx.Response:
        since_seq = request.url.params.get("since_seq")
        rows = sorted(self.log, key=lambda s: s.seq or 0)
        if since_seq is not None:
            rows = [s for s in rows if (s.seq or 0) > int(since_seq)]
        seqs = [s.seq for s in rows if s.seq is not None]
        # Like production-inference: continue just before the first inspection still open
        # (``open_seq``, set by tests), else after the last exported one; null = no change.
        resume = max(seqs) if seqs else None
        if self.open_seq is not None and (resume is None or self.open_seq <= resume):
            resume = self.open_seq - 1
        info = {
            "workstation_wall": _now(),
            "boot_seq": self.boot_seq,
            "mono_s": round(time.monotonic(), 3),
            "since_seq": int(since_seq) if since_seq is not None else None,
            "seq_min": min(seqs) if seqs else None,
            "seq_max": max(seqs) if seqs else None,
            "resume_seq": resume,
            "inspections": len(rows),
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("inspections.jsonl", "".join(s.model_dump_json() + "\n" for s in rows))
            zf.writestr("export_info.json", json.dumps(info, indent=2))
            zf.writestr("README.txt", "fake export\n")
        return httpx.Response(200, content=buf.getvalue(), headers={"content-type": "application/zip"})

    def _put_capture(self, request: httpx.Request, capture_id: str) -> httpx.Response:
        if (resp := self._training_refused() or self._not_ready()) is not None:
            return resp
        if capture_id in self.captures:
            return self._json(200, self.captures[capture_id][0])
        body = request.content

        def field_value(name: str) -> str:
            m = re.search(rb'name="' + name.encode() + rb'"\r\n\r\n([^\r]*)\r\n', body)
            return m.group(1).decode() if m else ""

        try:
            class_id = int(field_value("class_id"))
            exemplar = int(field_value("exemplar"))
            placement = int(field_value("placement"))
            index = int(field_value("index"))
        except ValueError:
            return self._error(422, "invalid_capture", "class_id/exemplar/placement/index missing")
        kind = field_value("kind") or "still"
        m = re.search(rb"\xff\xd8.*\xff\xd9", body, re.DOTALL)
        jpeg = m.group(0) if m else b""
        out = CaptureOut(
            capture_id=capture_id,
            class_id=class_id,
            exemplar=exemplar,
            placement=placement,
            index=index,
            kind=kind,  # type: ignore[arg-type]
            n_detections=self.capture_detections(class_id, index),
            preview_url=f"/captures/{capture_id}/preview.jpg",
            max_extent_px=self.capture_extent(class_id, index),
            thumb_url=f"/captures/{capture_id}/thumb.jpg",
            sprite_note=_sprite_note(self.capture_detections(class_id, index)),
        )
        self.captures[capture_id] = (out, jpeg)
        return self._json(201, out)

    def _capture_preview(self, request: httpx.Request, capture_id: str) -> httpx.Response:
        item = self.captures.get(capture_id)
        if item is None:
            return self._error(404, "unknown_capture", capture_id)
        jpeg = item[1]
        try:
            from PIL import Image, ImageDraw

            with Image.open(io.BytesIO(jpeg)) as source:
                img = source.convert("RGB")
                w, h = img.size
                # Like production-inference `draw_preview`: red fill, red outline and box.
                box = (w * 0.4, h * 0.4, w * 0.6, h * 0.6)
                overlay = Image.new("RGB", img.size, (255, 0, 0))
                mask = Image.new("L", img.size, 0)
                ImageDraw.Draw(mask).ellipse(box, fill=140)
                img.paste(overlay, (0, 0), mask)
                draw = ImageDraw.Draw(img)
                draw.ellipse(box, outline=(255, 0, 0), width=4)
                draw.rectangle(box, outline=(255, 0, 0), width=3)
                out = io.BytesIO()
                img.save(out, "JPEG", quality=85)
                jpeg = out.getvalue()
        except Exception:
            pass
        return httpx.Response(200, content=jpeg, headers={"content-type": "image/jpeg"})

    def _capture_thumb(self, request: httpx.Request, capture_id: str) -> httpx.Response:
        """Centre cut-out of the upload, 320 × 180 (production-inference cuts around the part
        and turns it to lie flat)."""
        item = self.captures.get(capture_id)
        if item is None:
            return self._error(404, "unknown_capture", capture_id)
        jpeg = item[1]
        try:
            from PIL import Image

            with Image.open(io.BytesIO(jpeg)) as img:
                w, h = img.size
                cw, ch = w // 2, w * 9 // 32
                box = ((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)
                out = io.BytesIO()
                img.convert("RGB").crop(box).resize((320, 180)).save(out, "JPEG", quality=85)
                jpeg = out.getvalue()
        except Exception:
            pass
        return httpx.Response(200, content=jpeg, headers={"content-type": "image/jpeg"})

    def _factory_sprites(self, request: httpx.Request) -> httpx.Response:
        class_id = int(request.url.params["class_id"])
        ids = [f"{class_id:04d}{i:08x}" for i in range(self.factory_sprites.get(class_id, 0))]
        return self._json(
            200,
            FactorySpritesOut(
                class_id=class_id,
                sprites=[
                    FactorySpriteOut(
                        sprite_id=sid,
                        class_id=class_id,
                        thumb_url=f"/sprites/{class_id}/{sid}/thumb.jpg",
                        image_url=f"/sprites/{class_id}/{sid}/image.jpg",
                    )
                    for sid in ids
                ],
            ),
        )

    def _factory_sprite_image(
        self, request: httpx.Request, class_id: str, sprite_id: str, kind: str
    ) -> httpx.Response:
        """A grey bar on light grey, longer for a higher class (production-inference renders
        the sprite at the fixed scale of `thumb.jpg`, `image` the same window 1:1)."""
        if int(sprite_id[4:], 16) >= self.factory_sprites.get(int(class_id), 0):
            return self._error(404, "unknown_sprite", f"{class_id}/{sprite_id}")
        from PIL import Image, ImageDraw

        w, h = (320, 180) if kind == "thumb" else (900, 506)
        img = Image.new("RGB", (w, h), (236, 236, 236))
        length = w * (0.2 + 0.6 * (int(class_id) % 10) / 10)
        ImageDraw.Draw(img).rounded_rectangle(
            ((w - length) / 2, h * 0.42, (w + length) / 2, h * 0.58), radius=h * 0.05, fill=(110, 110, 100)
        )
        out = io.BytesIO()
        img.save(out, "JPEG", quality=85)
        return httpx.Response(200, content=out.getvalue(), headers={"content-type": "image/jpeg"})

    def _delete_capture(self, request: httpx.Request, capture_id: str) -> httpx.Response:
        if self.captures.pop(capture_id, None) is None:
            return self._error(404, "unknown_capture", capture_id)
        return httpx.Response(200, json={"ok": True})

    def _delete_class_captures(self, request: httpx.Request) -> httpx.Response:
        class_id = int(request.url.params["class_id"])
        job = self._current()
        if job is not None and class_id in {c.class_id for c in job.new_classes}:
            return self._error(
                409, "training_running", f"a training job currently uses the captures of class {class_id}"
            )
        for cid in [cid for cid, (c, _) in self.captures.items() if c.class_id == class_id]:
            del self.captures[cid]
        return self._json(200, CaptureSetOut(class_id=class_id, n_images=0))

    def add_captures(
        self, class_id: int, n: int | None = None, *, detections: int = 1, prefix: str = ""
    ) -> list[str]:
        """Test helper: ``n`` stored captures of a class (default ``teach.images_total``)."""
        ids = []
        for i in range(self.config.teach.images_total if n is None else n):
            cid = f"{prefix or 'cap'}{class_id}x{i:05d}".ljust(32, "0")
            self.captures[cid] = (
                CaptureOut(
                    capture_id=cid,
                    class_id=class_id,
                    exemplar=1,
                    placement=1,
                    index=i,
                    kind="still",
                    n_detections=detections,
                    preview_url=f"/captures/{cid}/preview.jpg",
                    thumb_url=f"/captures/{cid}/thumb.jpg",
                    sprite_note=_sprite_note(detections),
                ),
                b"",
            )
            ids.append(cid)
        return ids

    def capture_summary(self, class_id: int, *, with_captures: bool = False) -> CaptureSetOut:
        """Like production-inference: counts, images with a part, fingerprint of the ids;
        ``with_captures`` lists them (``GET /captures?class_id=``)."""
        items = [c for c, _ in self.captures.values() if c.class_id == class_id]
        exemplars: dict[int, int] = {}
        for c in items:
            exemplars[c.exemplar] = exemplars.get(c.exemplar, 0) + 1
        return CaptureSetOut(
            class_id=class_id,
            n_images=len(items),
            exemplars=exemplars,
            n_with_detections=sum(1 for c in items if c.n_detections > 0),
            fingerprint=capture_fingerprint([c.capture_id for c in items]) if items else "",
            captures=sorted(items, key=lambda c: (c.exemplar, c.placement, c.index)) if with_captures else [],
        )

    def _list_captures(self, request: httpx.Request) -> httpx.Response:
        return self._json(200, self.capture_summary(int(request.url.params["class_id"]), with_captures=True))

    def _capture_sets(self, request: httpx.Request) -> httpx.Response:
        ids = sorted({c.class_id for c, _ in self.captures.values()})
        return self._json(200, CaptureSetsOut(sets=[self.capture_summary(i) for i in ids]))

    def _models(self, request: httpx.Request) -> httpx.Response:
        factory = next((b.bundle_id for b in self.bundles if b.factory), None)
        return self._json(
            200,
            ModelsOut(
                active_id=self.active_id,
                factory_id=factory,
                bundles=self.bundles,
                auto_activation=self.auto_activation,
                previous_id=self._previous_id(),
            ),
        )

    def _previous_id(self) -> str | None:
        """Like ``Registry.previous_id``: the ``previous`` of the latest activation of the active
        model, if it still exists. Switching back is an activation itself."""
        ids = {b.bundle_id for b in self.bundles}
        for activated, previous in reversed(self.activations):
            if activated == self.active_id and previous and previous != activated and previous in ids:
                return previous
        return None

    def _switch(self, bundle_id: str) -> None:
        if self.active_id != bundle_id:
            self.activations.append((bundle_id, self.active_id))
        self._set_active(bundle_id)

    def _set_active(self, bundle_id: str) -> None:
        self.bundles = [
            b.model_copy(
                update={
                    "status": "active"
                    if b.bundle_id == bundle_id
                    else ("retired" if b.status == "active" else b.status)
                }
            )
            for b in self.bundles
        ]
        self.active_id = bundle_id
        bundle = next(b for b in self.bundles if b.bundle_id == bundle_id)
        if bundle.manifest is not None:
            known = {c.class_id for c in self.classes}
            for class_id in bundle.manifest.new_classes:
                if class_id not in known:
                    self.classes.append(
                        ClassEntry(
                            class_id=class_id,
                            part_number=f"900-{class_id:03d}",
                            description=f"New class {class_id}",
                        )
                    )

    def _activate(self, request: httpx.Request, bundle_id: str) -> httpx.Response:
        if (resp := self._training_refused()) is not None:
            return resp
        bundle = next((b for b in self.bundles if b.bundle_id == bundle_id), None)
        if bundle is None:
            return self._error(404, "unknown_bundle", bundle_id)
        if bundle_id in self.smoke_fail:
            return self._error(
                409,
                "smoke_test_failed",
                "Smoke test with the golden image failed, previous model stays active",
            )
        self._switch(bundle_id)
        return self._models(request)  # like production-inference: the new ModelsOut

    def _rollback(self, request: httpx.Request) -> httpx.Response:
        if (resp := self._training_refused()) is not None:
            return resp
        target = self._previous_id()
        if target is None:
            return self._error(409, "no_rollback_target", "no earlier bundle to roll back to")
        self._switch(target)
        return self._models(request)

    def _training_guard(self) -> httpx.Response | None:
        if not self.training_online:
            return self._error(503, "training_unreachable", "Training service unreachable", retryable=True)
        if self.training_broken:
            return self._error(
                502, "training_error", "training answered 500: Internal Server Error", retryable=True
            )
        return None

    def _training_health(self, request: httpx.Request) -> httpx.Response:
        if (resp := self._training_guard()) is not None:
            return resp
        return self._json(200, HealthOut(service="training", status="ready", ready=True, detail="fake"))

    STAGES: ClassVar[list[tuple[str, str]]] = [
        ("preflight", "Preflight"),
        ("captures", "Import captures"),
        ("cutout", "Cut-out"),
        ("corpus", "Build corpus"),
        ("sam3", "SAM3"),
        ("index", "Index"),
        ("train", "Training"),
        ("calibrate", "Calibration"),
        ("measure", "Measurement"),
        ("bundle", "Build bundle"),
    ]

    def _advance(self, job: JobState) -> JobState:
        if job.status != "running":
            return job
        ticks = self.job_ticks.get(job.job_id, 0) + 1
        self.job_ticks[job.job_id] = ticks
        n = len(self.STAGES)
        done = min(ticks, n)
        stages = [
            StageState(
                name=name,
                title=title,
                status="done" if i < done else ("running" if i == done else "pending"),  # type: ignore[arg-type]
                detail=f"Step {i + 1} of {n}" if i == done else None,
            )
            for i, (name, title) in enumerate(self.STAGES)
        ]
        update: dict[str, Any] = {
            "stages": stages,
            "progress": done / n,
            "eta_s": float((n - done) * 3600),
            "detail": f"{self.STAGES[min(done, n - 1)][1]} running",
            "stage": self.STAGES[min(done, n - 1)][0],
        }
        if done >= n:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            candidate = f"{stamp}_cafe{len(self.bundles):04d}"
            self.bundles.append(
                self._bundle(
                    candidate,
                    "+ classes " + ", ".join(str(c.class_id) for c in job.new_classes),
                    new_classes=tuple(c.class_id for c in job.new_classes),
                    status="candidate",
                    base=job.base_bundle,
                    frr=0.13,
                    class_report=self.class_report(list(job.new_classes), job.base_bundle),
                    warnings=FAKE_WARNINGS,
                    capture_sets=self.job_prints.get(job.job_id, {}),
                )
            )
            # Like production-training: checks only warn, the candidate is always built.
            update.update(
                status="succeeded",
                candidate_bundle_id=candidate,
                finished_at=_now(),
                eta_s=0.0,
                warnings=FAKE_WARNINGS,
            )
            if self.auto_activate:
                self._auto_activate(job.job_id, candidate)
        job = job.model_copy(update=update)
        self.jobs[job.job_id] = job
        return job

    def _auto_activate(self, job_id: str, candidate: str) -> None:
        """Like production-inference after a successful training run."""
        if candidate in self.smoke_fail:
            self.auto_activation = AutoActivationOut(
                job_id=job_id,
                bundle_id=candidate,
                outcome="failed",
                detail=f"New model from training {job_id} not activated: smoke test "
                "failed, the previous model keeps inspecting",
            )
            return
        self._switch(candidate)
        self.auto_activation = AutoActivationOut(
            job_id=job_id,
            bundle_id=candidate,
            outcome="activated",
            detail=f"New model from training {job_id} activated automatically (smoke test passed)",
        )

    def _current(self) -> JobState | None:
        for job in self.jobs.values():
            if job.status in ("queued", "running", "interrupted"):
                return job
        return None

    def _jobs(self, request: httpx.Request) -> httpx.Response:
        if (resp := self._training_guard()) is not None:
            return resp
        current = self._current()
        if current is not None:
            current = self._advance(current)
        recent = sorted(self.jobs.values(), key=lambda j: j.seq or 0, reverse=True)
        return self._json(
            200,
            JobsOut(current=current if current and current.status != "succeeded" else None, recent=recent),
        )

    def _create_job(self, request: httpx.Request, job_id: str) -> httpx.Response:
        if (resp := self._training_guard()) is not None:
            return resp
        if job_id in self.jobs:
            return self._json(200, self.jobs[job_id])
        body = JobCreate.model_validate(json.loads(request.content))
        if self._current() is not None:
            return self._error(409, "busy", "Training is already in progress.")
        # The inference check (``check_job``): enough images, at least one with a part.
        needed = self.config.teach.images_total
        short = []
        for entry in body.new_classes:
            found = self.capture_summary(entry.class_id)
            if found.n_images < needed:
                short.append(f"class {entry.class_id}: {found.n_images}/{needed} images")
            elif found.n_with_detections == 0:
                short.append(f"class {entry.class_id}: no image with a SAM3 detection")
        if short:
            return self._error(
                409, "captures_incomplete", "not enough teaching captures: " + "; ".join(short)
            )
        # production-training takes every earlier trained class with captures along and
        # freezes the captures; the candidate carries their fingerprints.
        requested = {c.class_id for c in body.new_classes}
        names = {c.class_id: c for c in self.classes}
        kept = [
            names[cid]
            for cid in sorted({c.class_id for c, _ in self.captures.values()} - requested)
            if cid in names and self.capture_summary(cid).n_with_detections > 0
        ]
        classes = [*body.new_classes, *kept]
        self.job_prints[job_id] = {c.class_id: self.capture_summary(c.class_id).fingerprint for c in classes}
        self._job_seq += 1
        job = JobState(
            job_id=job_id,
            seq=self._job_seq,
            status="running",
            new_classes=classes,
            base_bundle=body.base_bundle or self.active_id,
            created_at=_now(),
            started_at=_now(),
            stages=[StageState(name=n, title=t, status="pending") for n, t in self.STAGES],
        )
        self.jobs[job_id] = job
        return self._json(201, job)

    def _get_job(self, request: httpx.Request, job_id: str) -> httpx.Response:
        if (resp := self._training_guard()) is not None:
            return resp
        job = self.jobs.get(job_id)
        if job is None:
            return self._error(404, "unknown_job", job_id)
        return self._json(200, job)

    def _cancel_job(self, request: httpx.Request, job_id: str) -> httpx.Response:
        job = self.jobs.get(job_id)
        if job is None:
            return self._error(404, "unknown_job", job_id)
        job = job.model_copy(update={"status": "cancelled", "finished_at": _now()})
        self.jobs[job_id] = job
        return self._json(200, job)

    def _resume_job(self, request: httpx.Request, job_id: str) -> httpx.Response:
        job = self.jobs.get(job_id)
        if job is None:
            return self._error(404, "unknown_job", job_id)
        if job.status not in ("interrupted", "failed"):  # cancelled is final
            return self._error(409, "not_resumable", f"Status {job.status}")
        job = job.model_copy(update={"status": "running", "error": None})
        self.jobs[job_id] = job
        return self._json(200, job)

    def _job_log(self, request: httpx.Request, job_id: str) -> httpx.Response:
        job = self.jobs.get(job_id)
        if job is None:
            return self._error(404, "unknown_job", job_id)
        lines = [f"[{s.name}] {s.status}" for s in job.stages]
        return httpx.Response(200, text="\n".join(lines) + "\n")


def _sqlite_problem(data: bytes) -> str:
    """Like production-inference: ``quick_check`` on a copy and at least one table."""
    with tempfile.TemporaryDirectory(prefix="fake-mirror-") as tmp:
        probe = Path(tmp) / "probe.db"
        probe.write_bytes(data)
        try:
            conn = sqlite3.connect(str(probe))
            try:
                rows = conn.execute("PRAGMA quick_check").fetchall()
                tables = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
            finally:
                conn.close()
        except sqlite3.Error as exc:
            return f"not a SQLite database: {exc}"
    result = "; ".join(str(r[0]) for r in rows)
    if result != "ok":
        return f"quick_check: {result[:300]}"
    return "" if tables else "the database has no tables"


def _sprite_note(detections: int) -> str:
    """Like production-inference (``inference.sprites.REASON_TEXT``): why training will not
    use an image. Here only by the number of parts, not by score."""
    if detections == 0:
        return "No part detected"
    if detections > 1:
        return "Two parts detected – not used"
    return ""
