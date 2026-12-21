"""API response models: the core contract plus a free-text detail per job and stage."""

from __future__ import annotations

from pydantic import Field

from enaible2_core.station.api import JobState, StageState


class StageStateOut(StageState):
    detail: str | None = None


class JobStateOut(JobState):
    stages: list[StageStateOut] = Field(default_factory=list)  # type: ignore[assignment]
    detail: str | None = None
