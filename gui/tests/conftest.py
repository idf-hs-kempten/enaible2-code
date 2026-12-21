import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("BPS_CONFIG_FILE", "")  # never read /etc/enaible2/gui.toml in tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enaible2_core.station.retry import Backoff

from enaible2_gui.client.api import StationClient
from enaible2_gui.client.fake_server import FakeStation

FAST = Backoff(initial_s=0.001, factor=1.0, max_s=0.001, jitter=0.0)

SYSTEM_TRIGGER_STUB = (
    'property bool triggerAvailable: true; property string triggerState: "Empty"; '
    'property string triggerDark: "0.00"; property string triggerHand: "0.0"; '
    'property string triggerDelta: "0.00"; property string triggerLevel: "212"; '
    'property string triggerPlate: "found, tilt 0.3°"; '
    'property string triggerCalibratedAt: "–"; property string bagThreshold: "0.5"; '
    'property string handThreshold: "50"; property string bagDefault: "0.5"; '
    'property string handDefault: "50"; property string triggerMessage: ""; '
    "property bool triggerMessageIsError: false; property bool calibrating: false; "
    "property bool live: false; function setTriggerLive(on) { live = on } "
    "function saveTriggerThresholds(bag, hand) {} function calibrateTrigger() {}"
)
"""QML stub of the trigger part of ``SystemController`` (Settings → System)."""


@pytest.fixture
def fake() -> FakeStation:
    return FakeStation()


@pytest.fixture
def client(fake: FakeStation) -> StationClient:
    return StationClient("http://station", transport=fake.transport)


class ListFrames:
    def __init__(self, clock=None) -> None:
        self.clock = clock
        self.times: list[float] = []
        self.fail_after: int | None = None

    def grab_fresh(self, timeout_s: float) -> np.ndarray:
        from enaible2_gui.core.sequencer import CameraFault

        if self.fail_after is not None and len(self.times) >= self.fail_after:
            raise CameraFault("simulated")
        self.times.append(self.clock.now() if self.clock else 0.0)
        return np.full((32, 32, 3), 128, dtype=np.uint8)


class RecordingShaker:
    def __init__(self, clock=None) -> None:
        self.clock = clock
        self.events: list[tuple[str, float]] = []
        self.on_state = False

    def on(self) -> None:
        self.on_state = True
        self.events.append(("on", self.clock.now() if self.clock else 0.0))

    def off(self) -> None:
        if self.on_state:
            self.events.append(("off", self.clock.now() if self.clock else 0.0))
        self.on_state = False


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    yield app


def process_until(predicate, timeout: float = 5.0) -> bool:
    import time

    from PySide6.QtCore import QCoreApplication

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    QCoreApplication.processEvents()
    return predicate()


def review_all(cap) -> None:
    assert process_until(lambda: not cap.running, 10)
    while cap.reviewing:
        capture_id = cap.reviewItem["id"]
        cap.confirm(capture_id)
        assert cap.reviewItem.get("id") != capture_id, (
            "an image cannot be confirmed without an available preview"
        )
