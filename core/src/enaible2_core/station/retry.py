"""Capped exponential backoff with jitter, independent of the transport.

Background links retry forever, user-facing calls within a deadline.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Backoff:
    initial_s: float = 0.5
    factor: float = 2.0
    max_s: float = 15.0
    jitter: float = 0.2
    """± fraction of each delay, so a dozen clients do not retry in lockstep."""

    def delays(self) -> Iterator[float]:
        delay = self.initial_s
        while True:
            spread = delay * self.jitter
            yield max(0.0, delay + random.uniform(-spread, spread))
            delay = min(self.max_s, delay * self.factor)


DEFAULT_BACKOFF = Backoff()


def retry(
    call: Callable[[], T],
    *,
    retry_on: tuple[type[BaseException], ...],
    deadline_s: float | None,
    backoff: Backoff = DEFAULT_BACKOFF,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Call until it succeeds, a non-retryable error escapes or the deadline passes (`None`: forever)."""
    start = clock()
    for attempt, delay in enumerate(backoff.delays(), start=1):
        try:
            return call()
        except retry_on as error:
            if should_stop is not None and should_stop():
                raise
            if deadline_s is not None and clock() - start + delay > deadline_s:
                raise
            if on_retry is not None:
                on_retry(attempt, error, delay)
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
