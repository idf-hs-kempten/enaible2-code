"""Presence trigger: dark pixel ratio on the tracked plate, hand detection, stillness.

See docs/ARCHITECTURE.md (Trigger) for plate tracking, calibration and the event rules.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..core.cache import atomic_write_text
from .frames import FrameBus

log = logging.getLogger(__name__)

STEP = 4
"""Every 4th pixel in both directions (calibration and measurement)."""
PLATE_FRACTION = 0.75
"""Calibration: plate = green brighter than this share of the 99th percentile."""
JOINT = 4
"""Coarse search: width of the dark band (joint) checked on each side of the frame, samples."""
EDGE_MARGIN = 24
"""Edge search reaches this far beyond the coarse frame (samples, ~10 % of the plate height)."""
EDGE_STEP = 2
"""Edge search: every 2nd column and row."""
EDGE_MIN_POINTS = 10
"""An edge needs at least this many points after outlier rejection."""
EDGE_INSET = 10
"""The window lies this many samples inside the fitted edges (40 px, tilt and bevel)."""
COARSE_INSET = 0.03
"""Window in the coarse frame (edges disturbed): inset by this share of its size."""
WIDTH_RANGE = (0.95, 1.04)
HEIGHT_RANGE = (0.70, 1.04)
"""Plausible size of the found plate relative to the calibrated one (the height shrinks at
the stops in the dark image border)."""
MIN_PLATE_SHARE = 0.25
"""Calibration: the plate spans at least this share of the image height and width."""
MAX_CALIBRATION_DARK_PCT = 2.0
"""Calibration: the found plate must be empty, at most this share dark."""
UNCLEAR_LOG_COUNT = 100
"""Measurements (10 s) with a bright plate but disturbed edges before one log line."""
MIN_LEVEL = 20
"""A darker "plate" is no plate (lens cap, light off): calibrating on it is impossible."""
DRIFT_ALPHA = 0.02
DRIFT_EVERY = 10
"""Measurements between two drift steps of ``level`` (≈ 1 s at 0.1 s)."""
CALIBRATION_WAIT_S = 3.0
"""The button gives up when no fresh frame comes for this long."""
ERROR_REPORT_INTERVAL_S = 60.0
AUTO_CALIBRATION_RETRY_S = 1.0
"""Without a calibration, try again at most this often (until the plate is empty)."""

BAG_RANGE = (0.1, 5.0)
HAND_RANGE = (30.0, 95.0)


class TriggerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Thresholds:
    """The two values the user may change (Settings → System)."""

    bag_pct: float = 0.5
    hand_pct: float = 50.0

    @property
    def off_pct(self) -> float:
        """Bag counts as removed below half the bag threshold (hysteresis, fixed)."""
        return self.bag_pct / 2

    def error(self) -> str:
        """Empty when valid, else the reason (shown in the GUI)."""
        lo, hi = BAG_RANGE
        if not (math.isfinite(self.bag_pct) and lo <= self.bag_pct <= hi):
            return f"Bag threshold must be between {lo:g} and {hi:g} %."
        lo, hi = HAND_RANGE
        if not (math.isfinite(self.hand_pct) and lo <= self.hand_pct <= hi):
            return f"Hand threshold must be between {lo:g} and {hi:g} %."
        return ""


@dataclass(frozen=True)
class Calibration:
    level: float
    """Median green value of the empty plate."""
    plate: tuple[int, int]
    """Height and width of the plate in full-resolution pixels (from the fitted edges)."""
    shape: tuple[int, int]
    """Image height and width it belongs to."""
    at: str = ""
    """Local time of the calibration (ISO, seconds)."""
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    """Where the plate lay at calibration, ``y0, y1, x0, x1`` in full pixels (log and display only)."""

    @property
    def threshold(self) -> int:
        """Pixels darker than this count as dark (half the plate level)."""
        return max(1, int(self.level) // 2)

    @property
    def size(self) -> tuple[int, int]:
        """Plate size in samples (every ``STEP``-th pixel)."""
        return self.plate[0] // STEP, self.plate[1] // STEP

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "plate": list(self.plate),
            "shape": list(self.shape),
            "box": list(self.box),
            "at": self.at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Calibration:
        """Raises ``KeyError``/``ValueError`` for an invalid or older calibration (without
        ``plate``): it is taken again on the empty plate."""
        plate = tuple(int(v) for v in raw["plate"])
        shape = tuple(int(v) for v in raw["shape"])
        box = tuple(int(v) for v in raw.get("box", (0, 0, 0, 0)))
        level = float(raw["level"])
        if len(plate) != 2 or len(shape) != 2 or len(box) != 4 or not MIN_LEVEL <= level <= 255:
            raise ValueError("invalid calibration")
        h, w = plate
        if not (MIN_PLATE_SHARE * shape[0] <= h <= shape[0] and MIN_PLATE_SHARE * shape[1] <= w <= shape[1]):
            raise ValueError("plate size does not fit the image")
        return cls(
            level, (h, w), (shape[0], shape[1]), str(raw.get("at", "")), (box[0], box[1], box[2], box[3])
        )


def small_green(rgb: np.ndarray) -> np.ndarray:
    """Green channel, every ``STEP``-th pixel (a view, no copy)."""
    return rgb[::STEP, ::STEP, 1]


def plate_median(green: np.ndarray) -> int:
    """Median of a uint8 array via its histogram (no sort)."""
    hist = np.bincount(green.ravel(), minlength=256)
    return int(np.searchsorted(np.cumsum(hist), (green.size + 1) // 2))


Line = tuple[float, float]
"""``k, d``: top/bottom edge ``y = k·x + d``, left/right edge ``x = k·y + d``."""


@dataclass(frozen=True)
class Plate:
    """The plate in one measurement (samples)."""

    y0: int
    x0: int
    """Corner of the coarse frame; the mask arrays start here."""
    size: tuple[int, int]
    edges: tuple[Line, Line, Line, Line] | None
    """Top, bottom, left, right; ``None`` when disturbed (bag over the edge, hand)."""

    @property
    def found(self) -> bool:
        return self.edges is not None

    @property
    def tilt_deg(self) -> float:
        return math.degrees(math.atan(self.edges[0][0])) if self.edges is not None else math.nan

    def window(self) -> np.ndarray:
        """Measuring window as a mask over the coarse frame (``size``)."""
        h, w = self.size
        if self.edges is None:
            iy, ix = round(COARSE_INSET * h), round(COARSE_INSET * w)
            mask = np.zeros((h, w), bool)
            mask[iy : h - iy, ix : w - ix] = True
            return mask
        yy, xx = np.ogrid[self.y0 : self.y0 + h, self.x0 : self.x0 + w]
        top, bottom, left, right = self.edges
        i = EDGE_INSET
        return (
            (yy > top[0] * xx + top[1] + i)
            & (yy < bottom[0] * xx + bottom[1] - i)
            & (xx > left[0] * yy + left[1] + i)
            & (xx < right[0] * yy + right[1] - i)
        )

    def full_box(self) -> tuple[int, int, int, int]:
        """Coarse frame ``y0, y1, x0, x1`` in full pixels."""
        h, w = self.size
        return self.y0 * STEP, (self.y0 + h) * STEP, self.x0 * STEP, (self.x0 + w) * STEP


def _best_offset(profile: np.ndarray, size: int, band: int) -> int:
    """Offset where ``size`` values are bright and the ``band`` values on each side dark."""
    n = len(profile)
    a = np.arange(band, n - size - band + 1)
    if len(a) == 0:
        return max(0, (n - size) // 2)
    c = np.concatenate(([0.0], np.cumsum(profile, dtype=np.float64)))
    inside = (c[a + size] - c[a]) / size
    before = (c[a] - c[a - band]) / band
    after = (c[a + size + band] - c[a + size]) / band
    return int(a[int(np.argmax(inside - np.maximum(before, after)))])


def _coarse(lit: np.ndarray, size: tuple[int, int]) -> tuple[int, int]:
    h, w = size
    y0 = _best_offset(lit.mean(axis=1), h, JOINT)
    x0 = _best_offset(lit[y0 : y0 + h].mean(axis=0), w, JOINT)
    return y0, x0


def _first_dark(block: np.ndarray) -> np.ndarray:
    """Per column of ``block`` (rows run outwards from the centre): index of the first two
    dark samples in a row; NaN when there are none."""
    dark = ~block
    pair = dark[:-1] & dark[1:]
    idx = np.argmax(pair, axis=0).astype(np.float64)
    idx[~pair.any(axis=0)] = np.nan
    return idx


def _fit(pos: np.ndarray, at: np.ndarray) -> Line | None:
    ok = np.isfinite(pos)
    pos, at = pos[ok], at[ok].astype(np.float64)
    for _ in range(3):
        if len(pos) < EDGE_MIN_POINTS:
            return None
        k, d = np.polyfit(at, pos, 1)
        res = np.abs(pos - (k * at + d))
        keep = res <= max(2.0, float(np.percentile(res, 70)))
        pos, at = pos[keep], at[keep]
    if len(pos) < EDGE_MIN_POINTS:
        return None
    return float(k), float(d)


def _edges(
    lit: np.ndarray, y0: int, x0: int, size: tuple[int, int], margin: int
) -> tuple[Line, Line, Line, Line] | None:
    """Four edge lines, searched from the frame centre outwards."""
    hi, wi = lit.shape
    h, w = size
    yc, xc = y0 + h // 2, x0 + w // 2
    if not (0 < yc < hi - 1 and 0 < xc < wi - 1):
        return None
    cols = np.arange(max(0, x0 + w // 14), min(wi, x0 + w - w // 14), EDGE_STEP)
    rows = np.arange(max(0, y0 + h // 8), min(hi, y0 + h - h // 8), EDGE_STEP)
    if len(cols) < EDGE_MIN_POINTS or len(rows) < EDGE_MIN_POINTS:
        return None
    top = yc - _first_dark(lit[max(0, y0 - margin) : yc + 1, cols][::-1])
    bottom = yc + _first_dark(lit[yc : min(hi, y0 + h + margin), cols])
    left = xc - _first_dark(lit[rows, max(0, x0 - margin) : xc + 1][:, ::-1].T)
    right = xc + _first_dark(lit[rows, xc : min(wi, x0 + w + margin)].T)
    lines = (_fit(top, cols), _fit(bottom, cols), _fit(left, rows), _fit(right, rows))
    if any(line is None for line in lines):
        return None
    return lines  # type: ignore[return-value]


def _span(edges: tuple[Line, Line, Line, Line], yc: float, xc: float) -> tuple[float, float]:
    """Height and width between the lines through the centre."""
    top, bottom, left, right = edges
    height = (bottom[0] * xc + bottom[1]) - (top[0] * xc + top[1])
    width = (right[0] * yc + right[1]) - (left[0] * yc + left[1])
    return height, width


def locate_plate(green: np.ndarray, limit: int, size: tuple[int, int]) -> Plate:
    """The plate of calibrated ``size`` (samples) in ``green`` (samples)."""
    h, w = size
    if green.shape[0] < h + 2 * JOINT or green.shape[1] < w + 2 * JOINT:
        raise TriggerError("Image smaller than the calibrated plate")
    lit = green >= limit  # exactly not dark
    y0, x0 = _coarse(lit, size)
    edges = _edges(lit, y0, x0, size, EDGE_MARGIN)
    if edges is not None:
        ph, pw = _span(edges, y0 + h / 2, x0 + w / 2)
        if not (
            HEIGHT_RANGE[0] * h <= ph <= HEIGHT_RANGE[1] * h
            and WIDTH_RANGE[0] * w <= pw <= WIDTH_RANGE[1] * w
        ):
            edges = None
    return Plate(y0, x0, size, edges)


def calibrate(rgb: np.ndarray, at: str = "") -> Calibration:
    """Find the empty plate, its brightness and its size in one frame."""
    green = small_green(rgb)
    hi, wi = green.shape
    p99 = float(np.percentile(green, 99))
    if p99 < MIN_LEVEL:
        raise TriggerError(f"Image too dark (brightest pixels {p99:.0f})")
    bright = green > PLATE_FRACTION * p99
    ys, xs = np.nonzero(bright)
    if len(ys) < 16:
        raise TriggerError("No bright plate in the image")
    level0 = plate_median(green[bright])
    ry0, ry1 = (int(v) for v in np.percentile(ys, (2, 98)))
    rx0, rx1 = (int(v) for v in np.percentile(xs, (2, 98)))
    rough = (max(1, ry1 - ry0), max(1, rx1 - rx0))
    margin = max(EDGE_MARGIN, rough[0] // 6)
    edges = _edges(green >= max(1, level0 // 2), ry0, rx0, rough, margin)
    if edges is None:
        raise TriggerError("Plate edges not found – empty the bag tray and clean the plate")
    ph, pw = _span(edges, ry0 + rough[0] / 2, rx0 + rough[1] / 2)
    if not (MIN_PLATE_SHARE * hi <= ph <= hi and MIN_PLATE_SHARE * wi <= pw <= wi):
        raise TriggerError(f"Implausible plate size ({ph * STEP:.0f} × {pw * STEP:.0f} px)")
    size = (round(ph), round(pw))
    # The found plate, measured like every later measurement: it must be empty.
    plate = locate_plate(green, max(1, level0 // 2), size)
    if not plate.found:
        raise TriggerError("Plate not found reliably – empty the bag tray and clean the plate")
    window = green[plate.y0 : plate.y0 + size[0], plate.x0 : plate.x0 + size[1]][plate.window()]
    level = plate_median(window)
    if level < MIN_LEVEL:
        raise TriggerError(f"Plate too dark (brightness {level})")
    dark = 100.0 * np.count_nonzero(window < max(1, level // 2)) / max(window.size, 1)
    if dark > MAX_CALIBRATION_DARK_PCT:
        raise TriggerError(f"Plate not empty ({dark:.1f} % dark) – remove the bag")
    return Calibration(
        float(level), (size[0] * STEP, size[1] * STEP), (rgb.shape[0], rgb.shape[1]), at, plate.full_box()
    )


@dataclass(frozen=True)
class Measurement:
    """Dark mask in plate coordinates (``Plate.size``) and the window it counts in."""

    dark: np.ndarray
    window: np.ndarray
    plate: Plate


def measure(rgb: np.ndarray, cal: Calibration) -> Measurement:
    """One measurement on a full frame (``TriggerWorker``); see ``measure_small``."""
    return measure_small(small_green(rgb), cal)


def measure_small(green: np.ndarray, cal: Calibration) -> Measurement:
    """Locate the plate in ``green`` (samples) and take its dark mask."""
    plate = locate_plate(green, cal.threshold, cal.size)
    h, w = cal.size
    crop = green[plate.y0 : plate.y0 + h, plate.x0 : plate.x0 + w]
    return Measurement(crop < cal.threshold, plate.window(), plate)


@dataclass(frozen=True)
class Reading:
    """One measurement for the live display."""

    state: str
    """empty | unclear | waiting | hand | motion | ready | inspecting | stale | uncalibrated

    ``unclear``: no bag detected, but the plate edges are not found, so it cannot count as
    empty either (plate pushed far, hand at the edge)."""
    dark_pct: float = math.nan
    delta_pct: float = math.nan
    hand_pct: float = math.nan
    """D before the start, N during an inspection."""
    level: float = math.nan
    events: tuple[str, ...] = ()
    plate_found: bool | None = None
    """Edges of the plate found in this measurement (``None``: no measurement)."""
    tilt_deg: float = math.nan


class TriggerLogic:
    """State of the trigger, fed with one dark mask per measurement."""

    def __init__(
        self,
        thresholds: Thresholds,
        *,
        still_delta_pct: float = 1.0,
        start_count: int = 5,
        abort_count: int = 3,
        empty_count: int = 3,
    ) -> None:
        self.thresholds = thresholds
        self.still_delta_pct = still_delta_pct
        self.start_count = start_count
        self.abort_count = abort_count
        self.empty_count = empty_count
        self.present = False
        self.ready = False
        self.inspecting = False
        self.since_present = 0
        """Measurements since the bag was detected (for the log)."""
        self._prev: float | None = None
        self._still = 0
        self._below = 0
        self._hand = 0
        self._hand_sent = False
        self._mask: np.ndarray | None = None
        self._ref: np.ndarray | None = None

    def invalidate(self) -> None:
        """New calibration: ΔD and the inspection reference restart from the next mask."""
        self._prev = None
        self._ref = None
        self._mask = None

    def start_inspection(self) -> None:
        """Reference for N: the last measurement before the start."""
        self.inspecting = True
        self._ref = self._mask
        self._hand = 0
        self._hand_sent = False

    def end_inspection(self) -> None:
        """A new start needs ``start_count`` fresh "hand gone" measurements."""
        self.inspecting = False
        self._ref = None
        self._still = 0
        self.ready = False

    def update(self, dark: np.ndarray, window: np.ndarray | None = None, found: bool = True) -> Reading:
        """One measurement: ``dark`` mask, the ``window`` it counts in (all of it when
        ``None``) and whether the plate edges were ``found`` (only then can it be empty)."""
        t = self.thresholds
        if window is not None:
            dark = dark & window
            n = max(int(np.count_nonzero(window)), 1)
        else:
            n = max(dark.size, 1)
        d = 100.0 * np.count_nonzero(dark) / n
        delta = abs(d - self._prev) if self._prev is not None else math.nan
        events: list[str] = []
        if not self.present:
            if d > t.bag_pct:
                self.present = True
                self.ready = False
                self.since_present = 0
                self._still = self._below = 0
                events.append("present")
        else:
            self.since_present += 1
            self._below = self._below + 1 if found and d < t.off_pct else 0
            if self._below >= self.empty_count:
                self.present = False
                self.ready = False
                self.inspecting = False
                self._ref = None
                events.append("gone")
        hand = d
        if self.present and self.inspecting:
            if self._ref is None or self._ref.shape != dark.shape:
                self._ref = dark
            hand = 100.0 * np.count_nonzero(dark & ~self._ref) / n
            self._hand = self._hand + 1 if hand > t.hand_pct else 0
            if self._hand >= self.abort_count and not self._hand_sent:
                self._hand_sent = True
                events.append("hand")
        elif self.present:
            ok = d < t.hand_pct and delta < self.still_delta_pct  # nan (first measurement) is not still
            self._still = self._still + 1 if ok else 0
            if self._still >= self.start_count:
                if not self.ready:
                    self.ready = True
                    events.append("ready")
            else:
                self.ready = False
        self._mask = dark
        self._prev = d
        return Reading(self._state(d, delta, found), d, delta, hand, events=tuple(events), plate_found=found)

    def _state(self, d: float, delta: float, found: bool) -> str:
        if not self.present:
            return "empty" if found else "unclear"
        if self.inspecting:
            return "inspecting"
        if self.ready:
            return "ready"
        if d >= self.thresholds.hand_pct:
            return "hand"
        if not delta < self.still_delta_pct:
            return "motion"
        return "waiting"


class TriggerStore:
    """trigger.json in the state dir: GUI-set thresholds and the calibration.

    Missing or unreadable falls back to the TOML thresholds and a fresh calibration.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.thresholds: Thresholds | None = None
        self.calibration: Calibration | None = None
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning(
                "Trigger: %s not readable, using defaults and a new calibration", self.path, exc_info=True
            )
            return
        if not isinstance(raw, dict):
            log.warning("Trigger: %s has an unknown format", self.path)
            return
        thr = raw.get("thresholds")
        if isinstance(thr, dict):
            try:
                cand = Thresholds(float(thr["bag_pct"]), float(thr["hand_pct"]))
            except (KeyError, TypeError, ValueError):
                cand = None
            if cand is not None and not cand.error():
                self.thresholds = cand
            else:
                log.warning("Trigger: stored thresholds %s invalid, using the TOML values", thr)
        cal = raw.get("calibration")
        if isinstance(cal, dict):
            try:
                self.calibration = Calibration.from_dict(cal)
            except (KeyError, TypeError, ValueError):
                log.warning("Trigger: stored calibration %s invalid, calibrating again", cal)

    def save(self, *, thresholds: Thresholds | None = None, calibration: Calibration | None = None) -> str:
        with self._lock:
            next_thresholds = thresholds if thresholds is not None else self.thresholds
            next_calibration = calibration if calibration is not None else self.calibration
            data: dict[str, Any] = {}
            if next_thresholds is not None:
                data["thresholds"] = {
                    "bag_pct": next_thresholds.bag_pct,
                    "hand_pct": next_thresholds.hand_pct,
                }
            if next_calibration is not None:
                data["calibration"] = next_calibration.to_dict()
            if self.path is not None:
                try:
                    atomic_write_text(self.path, json.dumps(data, indent=2) + "\n")
                except OSError:
                    log.exception("Trigger: %s not writable", self.path)
                    return "Trigger settings could not be saved."
            self.thresholds, self.calibration = next_thresholds, next_calibration
            return ""


# A nonempty error can accompany an active calibration when persistence fails.
CalibrationDone = Callable[[Calibration | None, str], None]


class TriggerWorker(threading.Thread):
    def __init__(
        self,
        bus: FrameBus,
        *,
        default_thresholds: Thresholds,
        store: TriggerStore,
        poll_interval_s: float = 0.1,
        stale_frame_s: float = 2.0,
        still_delta_pct: float = 1.0,
        start_count: int = 5,
        abort_count: int = 3,
        empty_count: int = 3,
        on_event: Callable[[str], None] | None = None,
        on_reading: Callable[[Reading], None] | None = None,
    ) -> None:
        super().__init__(name="trigger", daemon=True)
        self._bus = bus
        self._interval = poll_interval_s
        self._stale = stale_frame_s
        self.default_thresholds = default_thresholds
        self.store = store
        self.logic = TriggerLogic(
            store.thresholds or default_thresholds,
            still_delta_pct=still_delta_pct,
            start_count=start_count,
            abort_count=abort_count,
            empty_count=empty_count,
        )
        self._calibration = store.calibration
        self._on_event = on_event
        self._on_reading = on_reading
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._live = threading.Event()
        self._pending: CalibrationDone | None = None
        self._pending_since = 0.0
        self._last_seq = 0
        self._drift_n = 0
        self._unclear_n = 0
        self._last_notice = "calibrated"  # only a change is reported
        self._next_auto_calibration = 0.0
        self._error_reported_at = float("-inf")

    def stop(self) -> None:
        self._stop_event.set()

    def set_live(self, live: bool) -> None:
        """Readings go to ``on_reading`` only while the System tab shows them."""
        if live:
            self._live.set()
        else:
            self._live.clear()

    @property
    def thresholds(self) -> Thresholds:
        with self._lock:
            return self.logic.thresholds

    @property
    def calibration(self) -> Calibration | None:
        with self._lock:
            return self._calibration

    def set_thresholds(self, thresholds: Thresholds) -> str:
        """Apply and store; returns the error text instead when invalid."""
        error = thresholds.error()
        if error:
            return error
        error = self.store.save(thresholds=thresholds)
        if error:
            return error
        with self._lock:
            old = self.logic.thresholds
            self.logic.thresholds = thresholds
        log.info(
            "Trigger: thresholds changed bag %.2f → %.2f %%, hand %.1f → %.1f %%",
            old.bag_pct,
            thresholds.bag_pct,
            old.hand_pct,
            thresholds.hand_pct,
        )
        return ""

    def request_calibration(self, done: CalibrationDone) -> None:
        """Calibrate on the next fresh frame, whatever lies on the plate."""
        with self._lock:
            previous, self._pending = self._pending, done
            self._pending_since = time.monotonic()
        if previous is not None:
            previous(None, "Replaced by a new calibration")

    def start_inspection(self) -> None:
        with self._lock:
            self.logic.start_inspection()

    def end_inspection(self) -> None:
        with self._lock:
            self.logic.end_inspection()

    def run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self.step()
            except Exception:
                log.exception("Trigger failed")

    def step(self) -> Reading | None:
        """One measurement on the newest frame (public for tests)."""
        frame = self._bus.latest()
        now = time.monotonic()
        if frame is None or now - frame.ts_mono > self._stale:
            self._expire_pending(now)
            return self._report(Reading("stale"))  # camera hangs: no trigger on an old picture
        if frame.seq == self._last_seq:
            return None
        self._last_seq = frame.seq
        with self._lock:
            pending, self._pending = self._pending, None
            cal = self._calibration
        if pending is not None or cal is None or cal.shape != frame.rgb.shape[:2]:
            if pending is None and now < self._next_auto_calibration:
                return self._report(Reading("uncalibrated"))
            cal = self._calibrate(frame.rgb, pending, cal)
            if cal is None:
                self._next_auto_calibration = now + AUTO_CALIBRATION_RETRY_S
                self._notice("uncalibrated")
                return self._report(Reading("uncalibrated"))
        try:
            m = measure(frame.rgb, cal)
        except TriggerError as exc:  # the image no longer fits the calibration
            log.warning("Trigger: %s; calibrating again", exc)
            with self._lock:
                if self._calibration is cal:
                    self._calibration = None
            return self._report(Reading("uncalibrated"))
        self._notice("calibrated")
        with self._lock:
            reading = self.logic.update(m.dark, m.window, m.plate.found)
            since = self.logic.since_present
            if self.logic.present or not m.plate.found:
                self._drift_n = 0
            elif reading.delta_pct < self.logic.still_delta_pct:
                # Slow lighting drift, only while the plate is found, empty and still.
                self._drift_n += 1
                if self._drift_n % DRIFT_EVERY == 0 and self._calibration is cal:
                    green = small_green(frame.rgb)
                    h, w = cal.size
                    crop = green[m.plate.y0 : m.plate.y0 + h, m.plate.x0 : m.plate.x0 + w]
                    level = cal.level + DRIFT_ALPHA * (plate_median(crop[m.window]) - cal.level)
                    self._calibration = cal = replace(cal, level=level)
        reading = replace(reading, level=cal.level, tilt_deg=m.plate.tilt_deg)
        self._watch_unclear(reading, m.plate)
        for event in reading.events:
            self._log_event(event, reading, since)
            self._emit(event)
        return self._report(reading)

    def _emit(self, event: str) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                log.exception("Trigger callback failed")

    def _notice(self, notice: str) -> None:
        """``uncalibrated``/``calibrated`` once per change (home page: "Trigger not ready")."""
        if notice != self._last_notice:
            self._last_notice = notice
            self._emit(notice)

    def _watch_unclear(self, reading: Reading, plate: Plate) -> None:
        """One log line when the plate stays bright but its edges are not found: then it
        never counts as empty, and the home page asks to take the bag off."""
        if reading.plate_found or not reading.dark_pct < self.logic.thresholds.off_pct:
            self._unclear_n = 0
            return
        self._unclear_n += 1
        if self._unclear_n == UNCLEAR_LOG_COUNT:
            log.warning(
                "Trigger: plate bright (D %.2f %%), but edges not found for %d measurements "
                "(coarse y %d–%d x %d–%d); clean the plate",
                reading.dark_pct,
                self._unclear_n,
                *plate.full_box(),
            )

    def _calibrate(
        self, rgb: np.ndarray, pending: CalibrationDone | None, old: Calibration | None
    ) -> Calibration | None:
        at = datetime.now().isoformat(timespec="seconds")
        try:
            cal = calibrate(rgb, at)
        except TriggerError as exc:
            if pending is not None:
                pending(None, str(exc))
            now = time.monotonic()
            if pending is not None or now - self._error_reported_at >= ERROR_REPORT_INTERVAL_S:
                # Report it: waiting silently looks like a dead trigger.
                self._error_reported_at = now
                log.warning("Trigger: calibration not possible: %s; no bag will be detected", exc)
            if pending is not None and old is not None and old.shape == rgb.shape[:2]:
                log.info("Trigger: previous calibration stays active")
            return old if old is not None and old.shape == rgb.shape[:2] else None
        if pending is not None:
            reason = "on request"
        elif old is None:
            reason = "no valid calibration stored"
        else:
            reason = f"image size {old.shape} → {cal.shape}"
        with self._lock:
            self._calibration = cal
            self.logic.invalidate()
        save_error = self.store.save(calibration=cal)
        log.info(
            "Trigger calibrated (%s): brightness %.0f, dark limit %d, plate %d × %d px at y %d–%d x %d–%d",
            reason,
            cal.level,
            cal.threshold,
            *cal.plate,
            *cal.box,
        )
        if pending is not None:
            pending(cal, save_error)
        return cal

    def _expire_pending(self, now: float) -> None:
        with self._lock:
            pending = self._pending
            if pending is None or now - self._pending_since < CALIBRATION_WAIT_S:
                return
            self._pending = None
        pending(None, "No camera image")

    def _log_event(self, event: str, r: Reading, since: int) -> None:
        if event == "present":
            log.info("Trigger: bag detected (D %.2f %%)", r.dark_pct)
        elif event == "ready":
            log.info(
                "Trigger: hand gone, bag still after %d measurements (D %.2f %%, ΔD %.2f)",
                since,
                r.dark_pct,
                r.delta_pct,
            )
        elif event == "hand":
            log.info("Trigger: hand in view during the inspection (N %.1f %%)", r.hand_pct)
        elif event == "gone":
            log.info("Trigger: bag removed (D %.2f %%)", r.dark_pct)

    def _report(self, reading: Reading) -> Reading:
        if self._on_reading is not None and self._live.is_set():
            try:
                self._on_reading(reading)
            except Exception:
                log.exception("Trigger display failed")

        return reading
