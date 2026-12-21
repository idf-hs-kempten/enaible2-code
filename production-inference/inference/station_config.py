"""station.toml on disk, and the pool policy for its `[pool]` section.

A missing file is created with defaults; an invalid one falls back to `station.toml.last-good`
and is reported as `config_error`. A bundle's shipped policy was fitted under one `[pool]`
setting; for another setting the policy is refitted from the bundle's synthetic evidence and
stored next to it, never over the shipped file.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from enaible2_core.bag.policy import EvidenceSet, PoolPolicy, PoolSettings, policy_path_for, refit
from enaible2_core.bundle import Bundle
from enaible2_core.bundle.io import atomic_write_text
from enaible2_core.station.config import StationConfig

logger = logging.getLogger(__name__)

LAST_GOOD_SUFFIX = ".last-good"

PolicySource = Literal["fit", "manual", "shipped"]


class ConfigStore:
    """The station config in use (`current`) and its file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.last_good = self.path.with_name(self.path.name + LAST_GOOD_SUFFIX)
        self.current = StationConfig()
        self.error: str | None = None
        """Why the file on disk is not used, or `None`."""

    def load(self) -> None:
        self.current, self.error = self._read()

    def _read(self) -> tuple[StationConfig, str | None]:
        if not self.path.exists():
            config = StationConfig()
            try:
                config.save(self.path)
                self._remember(config)
                logger.info("wrote default station config to %s", self.path)
            except OSError as error:
                logger.error("cannot write default station config %s: %s", self.path, error)
                return config, f"station.toml missing and not writable: {error}"
            return config, None
        try:
            config = StationConfig.load(self.path)
        except Exception as error:  # tomli, pydantic, OSError, UnicodeError …
            reason = f"{self.path.name} is invalid: {_short(error)}"
            logger.error("%s", reason)
            fallback = self._load_last_good()
            if fallback is None:
                return StationConfig(), reason + ", running on defaults"
            return fallback, reason + ", running on the last valid copy"
        try:
            self._remember(config)
        except OSError as error:
            logger.warning("cannot refresh %s: %s", self.last_good, error)
        return config, None

    def save(self, config: StationConfig) -> None:
        config.save(self.path)
        self._remember(config)
        self.current, self.error = config, None

    def _remember(self, config: StationConfig) -> None:
        from enaible2_core.station.config import HEADER

        text = HEADER + config.to_toml()
        try:
            if self.last_good.read_text(encoding="utf-8") == text:
                return
        except OSError:
            pass
        atomic_write_text(self.last_good, text)

    def _load_last_good(self) -> StationConfig | None:
        try:
            return StationConfig.load(self.last_good)
        except Exception as error:
            logger.error("last valid copy %s unusable: %s", self.last_good, _short(error))
            return None


def _short(error: BaseException) -> str:
    text = str(error).strip().splitlines()
    head = " ".join(text[:4]) if text else type(error).__name__
    return head[:500]


@dataclass(frozen=True)
class ActivePolicy:
    policy: PoolPolicy
    source: PolicySource
    path: Path | None


class PolicyResolver:
    """Finds or refits the policy for a bundle and pool settings. Caches evidence per bundle."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._evidence: dict[str, EvidenceSet] = {}

    def evidence(self, bundle: Bundle) -> EvidenceSet:
        with self._lock:
            found = self._evidence.get(bundle.bundle_id)
            if found is None:
                found = EvidenceSet.load(bundle.evidence_path)
                if found.state_dict_sha256 != bundle.manifest.state_dict_sha256:
                    raise ValueError("the bundle's evidence belongs to other weights")
                # One bundle at a time is enough; the next one replaces it.
                self._evidence = {bundle.bundle_id: found}
            return found

    def resolve(self, bundle: Bundle, settings: PoolSettings) -> ActivePolicy:
        """The policy for these settings. Raises `ValueError` when the refit is refused."""
        shipped = bundle.policy
        wanted = settings.config_hash()
        if shipped.config_hash == wanted:
            return ActivePolicy(shipped, "shipped", bundle.directory / "pool_policy.json")
        path = policy_path_for(bundle.directory, settings)
        if path.exists():
            try:
                stored = PoolPolicy.load(path)
                stored.require_coupled(bundle.manifest.state_dict_sha256)
                if stored.config_hash == wanted:
                    return ActivePolicy(stored, stored.source, path)
                logger.warning("%s was fitted for other settings; refitting", path.name)
            except Exception as error:
                logger.warning("stored refit %s unusable (%s); refitting", path.name, _short(error))
        fitted = refit(
            self.evidence(bundle),
            settings,
            fitted_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        try:
            fitted.save(path)
        except OSError as error:
            logger.warning("cannot store refit %s (%s); keeping it in memory", path, error)
            return ActivePolicy(fitted, fitted.source, None)
        logger.info(
            "refit for %s: accept_at=%.6f final_at=%.6f (synth FRR final %.3f) → %s",
            bundle.bundle_id,
            fitted.accept_at,
            fitted.final_at,
            fitted.fit.synth_frr_final if fitted.fit else float("nan"),
            path.name,
        )
        return ActivePolicy(fitted, fitted.source, path)

    def resolve_or_shipped(self, bundle: Bundle, settings: PoolSettings) -> tuple[ActivePolicy, str | None]:
        try:
            return self.resolve(bundle, settings), None
        except Exception as error:
            reason = (
                f"pool settings refused for {bundle.bundle_id}: {_short(error)}; using the shipped policy"
            )
            logger.error("%s", reason)
            return ActivePolicy(bundle.policy, "shipped", bundle.directory / "pool_policy.json"), reason

    def preview(self, bundle: Bundle, settings: PoolSettings) -> PoolPolicy:
        return refit(self.evidence(bundle), settings)
