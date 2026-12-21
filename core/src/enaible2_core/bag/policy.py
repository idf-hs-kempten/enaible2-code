"""The pool policy as a file, and the refit the station runs on its own.

`PoolSettings` is what can be configured, `PoolPolicy` the content of `pool_policy.json`,
`EvidenceSet` the prior-free calibration evidence (`evidence-synth.npz`). Nothing is pickled.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from enaible2_core.bag import pool

POLICY_SCHEMA_VERSION = 1
EVIDENCE_SCHEMA_VERSION = 2
"""Schema 2 stores `ln PB(c*)` and the per-crop masses of a single-shot case (complete
evidence); folded evidence stays schema 1.
"""

EDGE_FACTORS = (2, 5)
"""The edge check refits at `w_out / 2` and `w_out / 5`."""
EDGE_JUMP = 0.05
"""More than five points of synthetic false rejection added means the collapse is near."""


def _hash_of(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(blob).hexdigest()


class PoolSettings(BaseModel):
    """The `[pool]` settings in station.toml.

    Thresholds are fixed by default and only checked against the targets. `None` means fit
    against the target (offline comparisons only).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    w_out: float = Field(default=pool.DEFAULT_W_OUT, gt=0.0, le=1.0)
    accept_target: float = Field(default=pool.DEFAULT_ACCEPT_TARGET, gt=0.0, lt=1.0)
    final_target: float = Field(default=pool.DEFAULT_FINAL_TARGET, gt=0.0, lt=1.0)
    accept_at: float | None = Field(default=pool.DEFAULT_ACCEPT_AT, ge=0.0, le=1.0)
    """Fixed threshold for early acceptance. `None`: fitted against `accept_target`."""
    final_at: float | None = Field(default=pool.DEFAULT_FINAL_AT, ge=0.0, le=1.0)
    """Fixed threshold after the last counted shot. `None`: fitted against `final_target`."""

    @model_validator(mode="after")
    def _overrides_are_ordered(self) -> PoolSettings:
        if (
            self.accept_at is not None
            and self.final_at is not None
            and self.final_at > self.accept_at
        ):
            raise ValueError(f"final_at {self.final_at} above accept_at {self.accept_at}")
        return self

    def config_hash(self) -> str:
        """Hash over the fields that change the thresholds. `max_shots` is not one of them."""
        return _hash_of(self.model_dump(mode="json"))

    @property
    def manual(self) -> bool:
        """Thresholds are given, not fitted (the default). The policy then carries
        `source="manual"`, whether the numbers are the defaults or custom ones."""
        return self.accept_at is not None or self.final_at is not None


class Sampling(BaseModel):
    """How candidates are drawn for the folded computation.

    The complete computation ignores everything here except `floor` and requires `gate` 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gate: float = 1.0
    floor: float = 1e-6
    top_k: int = pool.FOLDED_TOP_K
    n_samples: int = pool.FOLDED_N_SAMPLES
    seed: int = 42


class FitReport(BaseModel):
    """What the fit saw on the synthetic calibration set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_cases: int
    n_negative: int
    synth_frr_accept: float
    synth_frr_final: float
    synth_far_accept: float
    synth_far_final: float
    edge: list[dict[str, float]] = Field(default_factory=list)
    edge_near: bool = False


class PoolPolicy(BaseModel):
    """The content of `pool_policy.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = POLICY_SCHEMA_VERSION
    state_dict_sha256: str = Field(min_length=64)
    temperature: float = Field(gt=0.0)
    w_out: float = Field(gt=0.0, le=1.0)
    accept_target: float
    final_target: float
    accept_at: float = Field(ge=0.0, le=1.0)
    final_at: float = Field(ge=0.0, le=1.0)
    sampling: Sampling = Sampling()
    source: Literal["fit", "manual"] = "fit"
    config_hash: str
    fit: FitReport | None = None
    fitted_at: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> PoolPolicy:
        if self.schema_version > POLICY_SCHEMA_VERSION:
            raise ValueError(f"pool policy schema {self.schema_version} is newer than this code")
        pool.refuse_gate_with_prior(self.sampling.gate, self.w_out)
        if self.final_at > self.accept_at:
            raise ValueError(f"final_at {self.final_at} above accept_at {self.accept_at}")
        return self

    def rule(self, max_shots: int) -> pool.Policy:
        """The decision rule for a station taking up to `max_shots` pictures."""
        return pool.Policy(
            accept_at=self.accept_at,
            final_at=self.final_at,
            max_shots=max_shots,
        )

    def require_coupled(self, state_dict_sha256: str) -> None:
        if self.state_dict_sha256 != state_dict_sha256:
            raise CouplingError(
                f"pool policy was fitted for {self.state_dict_sha256[:12]}…, the classifier "
                f"is {state_dict_sha256[:12]}…; thresholds do not transfer between models"
            )

    def save(self, path: str | Path) -> Path:
        from enaible2_core.bundle.io import atomic_write_text

        return atomic_write_text(Path(path), self.model_dump_json(indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> PoolPolicy:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class CouplingError(ValueError):
    """Two artefacts that must belong to the same weights do not."""


@dataclass(frozen=True)
class EvidenceSet:
    """Prior-free evidence of labelled calibration cases, with its provenance."""

    cases: tuple[pool.Evidence, ...]
    labels: np.ndarray
    """1 correct, 0 faulty, parallel to `cases`."""
    state_dict_sha256: str
    temperature: float
    sampling: Sampling

    def __post_init__(self) -> None:
        if len(self.cases) != len(self.labels):
            raise ValueError(f"{len(self.cases)} cases for {len(self.labels)} labels")

    def final_confidences(self, w_out: float) -> np.ndarray:
        """`Q(c*)` after the last shot of each case; 0.0 where nothing was countable."""
        return np.array(
            [(pool.trace(case, w_out=w_out)[-1] or 0.0) for case in self.cases],
            dtype=np.float64,
        )

    def save(self, path: str | Path) -> Path:
        """Flat arrays with offsets in one `.npz`; complete evidence as schema 2.

        `Evidence.foreign` is not stored because it equals the folded contribution for one
        counted shot; multi-shot cases with foreign terms are refused.
        """
        kinds = {case.named is not None for case in self.cases if case.candidates is not None}
        if kinds == {True}:
            return self._save_complete(Path(path))
        if len(kinds) > 1:
            raise ValueError("complete and folded evidence in one set: build it with one method")
        n_cand, n_cols, n_shots, index = [], [], [], []
        cand_parts: list[np.ndarray] = []
        contrib_parts: list[np.ndarray] = []
        failed_parts: list[np.ndarray] = []
        gates = []
        for case in self.cases:
            shots = len(case.failed)
            n_shots.append(shots)
            failed_parts.append(np.asarray(case.failed, dtype=bool))
            if isinstance(case.gate, str):
                raise ValueError("an entropy-gated evidence set is not deployable")
            if case.foreign is not None and sum(p is not None for p in case.contributions) > 1:
                raise ValueError(
                    "a multi-shot case with consistent foreign terms cannot be stored: the "
                    "evidence file has no field for them and would replay it folded"
                )
            gates.append(float(case.gate))
            if case.candidates is None:
                n_cand.append(0)
                n_cols.append(0)
                index.append(-1)
                continue
            rows, cols = case.candidates.shape
            n_cand.append(rows)
            n_cols.append(cols)
            index.append(case.index)
            cand_parts.append(case.candidates.astype(np.int32).ravel())
            block = np.full((shots, rows), np.nan, dtype=np.float64)
            for k, part in enumerate(case.contributions):
                if part is not None:
                    block[k] = part
            contrib_parts.append(block.ravel())
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.int64(1),
                n_cand=np.asarray(n_cand, dtype=np.int64),
                n_cols=np.asarray(n_cols, dtype=np.int64),
                n_shots=np.asarray(n_shots, dtype=np.int64),
                index=np.asarray(index, dtype=np.int64),
                gate=np.asarray(gates, dtype=np.float64),
                candidates=np.concatenate(cand_parts) if cand_parts else np.zeros(0, np.int32),
                contributions=np.concatenate(contrib_parts)
                if contrib_parts
                else np.zeros(0, np.float64),
                failed=np.concatenate(failed_parts) if failed_parts else np.zeros(0, bool),
                labels=np.asarray(self.labels, dtype=np.int8),
                meta=self._meta(),
            )
            handle.flush()
        from enaible2_core.bundle.io import fsync_replace

        fsync_replace(tmp, target)
        return target

    def _meta(self) -> np.ndarray:
        return np.frombuffer(
            json.dumps(
                {
                    "state_dict_sha256": self.state_dict_sha256,
                    "temperature": self.temperature,
                    "sampling": self.sampling.model_dump(),
                }
            ).encode(),
            dtype=np.uint8,
        )

    def _save_complete(self, target: Path) -> Path:
        """Schema 2: per case the order `c*`, `ln PB(c*)` of its one counted shot and that
        shot's per-crop masses. Nothing else enters `Q_1(c*)`."""
        n_shots, counted_at, n_cols, n_crops, log_pb = [], [], [], [], []
        failed_parts: list[np.ndarray] = []
        target_parts: list[np.ndarray] = []
        mass_parts: list[np.ndarray] = []
        for case in self.cases:
            n_shots.append(len(case.failed))
            failed_parts.append(np.asarray(case.failed, dtype=bool))
            counted = [k for k, part in enumerate(case.contributions) if part is not None]
            if len(counted) > 1:
                raise ValueError(
                    "a multi-shot case cannot be stored: the evidence file holds calibration "
                    "cases, which are single shots"
                )
            if case.candidates is None or not counted:
                counted_at.append(-1)
                n_cols.append(0)
                n_crops.append(0)
                log_pb.append(np.nan)
                continue
            assert case.masses is not None
            part = case.contributions[counted[0]]
            assert part is not None
            counted_at.append(counted[0])
            n_cols.append(case.candidates.shape[1])
            n_crops.append(len(case.masses))
            log_pb.append(float(part[case.index]))
            target_parts.append(case.candidates[case.index].astype(np.int32))
            mass_parts.append(np.asarray(case.masses, dtype=np.float64).ravel())
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.int64(EVIDENCE_SCHEMA_VERSION),
                n_shots=np.asarray(n_shots, dtype=np.int64),
                counted_at=np.asarray(counted_at, dtype=np.int64),
                n_cols=np.asarray(n_cols, dtype=np.int64),
                n_crops=np.asarray(n_crops, dtype=np.int64),
                log_pb=np.asarray(log_pb, dtype=np.float64),
                target=np.concatenate(target_parts) if target_parts else np.zeros(0, np.int32),
                masses=np.concatenate(mass_parts) if mass_parts else np.zeros(0, np.float64),
                failed=np.concatenate(failed_parts) if failed_parts else np.zeros(0, bool),
                labels=np.asarray(self.labels, dtype=np.int8),
                meta=self._meta(),
            )
            handle.flush()
        from enaible2_core.bundle.io import fsync_replace

        fsync_replace(tmp, target)
        return target

    @classmethod
    def _load_complete(cls, data: Any) -> EvidenceSet:
        meta = json.loads(bytes(data["meta"]).decode())
        n_shots, counted_at = data["n_shots"], data["counted_at"]
        n_cols, n_crops, log_pb = data["n_cols"], data["n_crops"], data["log_pb"]
        target, masses, failed = data["target"], data["masses"], data["failed"]
        cases: list[pool.Evidence] = []
        t_at = m_at = f_at = 0
        for i in range(len(n_shots)):
            shots = int(n_shots[i])
            fails = tuple(bool(v) for v in failed[f_at : f_at + shots])
            f_at += shots
            at = int(counted_at[i])
            if at < 0:
                cases.append(pool.Evidence(None, -1, (None,) * shots, fails, 1.0))
                continue
            cols, crops = int(n_cols[i]), int(n_crops[i])
            row = target[t_at : t_at + cols].astype(np.int64).reshape(1, cols)
            t_at += cols
            mass = masses[m_at : m_at + 2 * crops].reshape(crops, 2).copy()
            m_at += 2 * crops
            parts = tuple(np.array([log_pb[i]]) if k == at else None for k in range(shots))
            cases.append(pool.Evidence(row, 0, parts, fails, 1.0, named=((),), masses=mass))
        return cls(
            cases=tuple(cases),
            labels=data["labels"].astype(np.int64),
            state_dict_sha256=str(meta["state_dict_sha256"]),
            temperature=float(meta["temperature"]),
            sampling=Sampling.model_validate(meta["sampling"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> EvidenceSet:
        with np.load(Path(path), allow_pickle=False) as data:
            version = int(data["schema_version"])
            if version > EVIDENCE_SCHEMA_VERSION:
                raise ValueError(f"evidence schema {version} is newer than this code")
            if version >= 2:
                return cls._load_complete(data)
            meta = json.loads(bytes(data["meta"]).decode())
            n_cand, n_cols = data["n_cand"], data["n_cols"]
            n_shots, index, gate = data["n_shots"], data["index"], data["gate"]
            cand, contrib, failed = data["candidates"], data["contributions"], data["failed"]
            labels = data["labels"].astype(np.int64)
        cases: list[pool.Evidence] = []
        c_at = k_at = f_at = 0
        for i in range(len(n_cand)):
            shots = int(n_shots[i])
            fails = tuple(bool(v) for v in failed[f_at : f_at + shots])
            f_at += shots
            rows, cols = int(n_cand[i]), int(n_cols[i])
            if rows == 0:
                cases.append(pool.Evidence(None, -1, (None,) * shots, fails, float(gate[i])))
                continue
            matrix = cand[c_at : c_at + rows * cols].astype(np.int64).reshape(rows, cols)
            c_at += rows * cols
            block = contrib[k_at : k_at + shots * rows].reshape(shots, rows)
            k_at += shots * rows
            parts = tuple(None if np.isnan(row).all() else row.copy() for row in block)
            cases.append(pool.Evidence(matrix, int(index[i]), parts, fails, float(gate[i])))
        return cls(
            cases=tuple(cases),
            labels=labels,
            state_dict_sha256=str(meta["state_dict_sha256"]),
            temperature=float(meta["temperature"]),
            sampling=Sampling.model_validate(meta["sampling"]),
        )


def _rates(confidence: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    """`(frr, far)` of one threshold on one labelled set."""
    positive = confidence[labels == 1]
    negative = confidence[labels == 0]
    frr = float((positive < threshold).mean()) if positive.size else 0.0
    far = float((negative >= threshold).mean()) if negative.size else 0.0
    return frr, far


def edge_check(
    evidence: EvidenceSet, settings: PoolSettings, reference: tuple[float, float]
) -> tuple[list[dict[str, float]], bool]:
    """Synthetic false rejection at `w_out / f`; a jump means the collapse edge is near."""
    rows: list[dict[str, float]] = []
    for factor in EDGE_FACTORS:
        w_out = settings.w_out / factor
        confidence = evidence.final_confidences(w_out)
        try:
            fitted = pool.fit_policy(
                confidence,
                evidence.labels,
                accept_target=settings.accept_target,
                final_target=settings.final_target,
            )
            frr_a, _ = _rates(confidence, evidence.labels, fitted.accept_at)
            frr_f, _ = _rates(confidence, evidence.labels, fitted.final_at)
        except ValueError:
            frr_a = frr_f = 1.0
        jump = max(frr_a - reference[0], frr_f - reference[1])
        rows.append(
            {"w_out": w_out, "frr_accept": frr_a, "frr_final": frr_f, "jump": round(jump, 4)}
        )
    return rows, any(r["jump"] > EDGE_JUMP for r in rows)


def refit(
    evidence: EvidenceSet,
    settings: PoolSettings,
    *,
    fitted_at: str = "",
    check_edge: bool = True,
    strict: bool = True,
) -> PoolPolicy:
    """Thresholds for `settings` on the shipped evidence (pure numpy, seconds).

    With `strict` a collapsed fit, or a near collapse with `check_edge`, raises `ValueError`
    and the station keeps its previous policy. Fixed thresholds are taken as given and only
    their synthetic rates are reported.
    """
    pool.refuse_gate_with_prior(evidence.sampling.gate, settings.w_out)
    confidence = evidence.final_confidences(settings.w_out)
    labels = evidence.labels
    fitted = pool.fit_policy(
        confidence,
        labels,
        accept_target=settings.accept_target,
        final_target=settings.final_target,
        allow_collapse=not strict,
    )
    accept_at = settings.accept_at if settings.accept_at is not None else fitted.accept_at
    final_at = settings.final_at if settings.final_at is not None else fitted.final_at
    if final_at > accept_at:
        raise ValueError(f"final_at {final_at} above accept_at {accept_at}")
    frr_a, far_a = _rates(confidence, labels, accept_at)
    frr_f, far_f = _rates(confidence, labels, final_at)
    if frr_f > pool.COLLAPSE_FRR and strict:
        raise ValueError(
            f"final_at {final_at:.6f} rejects {frr_f:.1%} of the correct calibration cases "
            f"(limit {pool.COLLAPSE_FRR:.0%}); these settings would reject nearly every bag"
        )
    edge: list[dict[str, float]] = []
    near = False
    if check_edge and not settings.manual:
        edge, near = edge_check(evidence, settings, (frr_a, frr_f))
        if near and strict:
            raise ValueError(
                f"w_out {settings.w_out:.4g} is close to the collapse edge for this model "
                f"(synthetic false rejection jumps by more than {EDGE_JUMP:.0%} at "
                f"w_out/{EDGE_FACTORS[0]} or w_out/{EDGE_FACTORS[1]}); choose a larger w_out"
            )
    return PoolPolicy(
        state_dict_sha256=evidence.state_dict_sha256,
        temperature=evidence.temperature,
        w_out=settings.w_out,
        accept_target=settings.accept_target,
        final_target=settings.final_target,
        accept_at=float(accept_at),
        final_at=float(final_at),
        sampling=evidence.sampling,
        source="manual" if settings.manual else "fit",
        config_hash=settings.config_hash(),
        fit=FitReport(
            n_cases=len(labels),
            n_negative=int((labels == 0).sum()),
            synth_frr_accept=frr_a,
            synth_frr_final=frr_f,
            synth_far_accept=far_a,
            synth_far_final=far_f,
            edge=edge,
            edge_near=near,
        ),
        fitted_at=fitted_at,
    )


def collapsed(policy: PoolPolicy) -> bool:
    """Do the fitted thresholds reject nearly every correct calibration case?"""
    return policy.fit is not None and policy.fit.synth_frr_final > pool.COLLAPSE_FRR


def above_target(policy: PoolPolicy) -> bool:
    """True if fixed thresholds accept more synthetic defective cases than the targets allow."""
    fit = policy.fit
    if fit is None:
        return False
    return (
        fit.synth_far_accept > policy.accept_target + 1e-12
        or fit.synth_far_final > policy.final_target + 1e-12
    )


def policy_path_for(bundle_dir: str | Path, settings: PoolSettings) -> Path:
    """Where the refit for `settings` lives inside a bundle. The shipped file is never overwritten."""
    digest = settings.config_hash().removeprefix("sha256:")[:16]
    return Path(bundle_dir) / f"pool_policy.{digest}.json"
