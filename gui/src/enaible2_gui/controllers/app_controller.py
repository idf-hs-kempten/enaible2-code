"""Application controller: window sizing, settings password, power off."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QGuiApplication

from ..client.api import StationError
from ..config import AppConfig
from ..core.password import PasswordStore
from ..qt.dispatch import post, run_task
from ..qt.meta import Property, Slot

if TYPE_CHECKING:
    from ..services import Station

log = logging.getLogger(__name__)

# Non-root poweroff through logind; deploy/install.sh grants the GUI user the polkit
# actions. --ignore-inhibitors (not --check-inhibitors=no): systemd 245 on JetPack 5.
POWEROFF_CMD = ("systemctl", "poweroff", "--no-wall", "--ignore-inhibitors")
STATION_ENV = "ENAIBLE2_STATION"
"""Set by enaible2-gui.service only; without it "Power off" just quits. systemd's own
``INVOCATION_ID`` is no sign of the station: desktop sessions pass it on to every terminal."""
EXIT_MAINTENANCE = 64  # enaible2-gui.service: RestartPreventExitStatus

POWEROFF_TIMEOUT_S = 3.0
"""Read timeout for ``POST /station/poweroff``."""
MONITOR_WAIT_S = 3.0
"""Longest wait for a running health request to finish."""
ANSWER_SHOW_S = 2.0
"""How long the workstation's answer stays on screen before the Jetson powers off."""

PLAN_TEXT = {
    "both": (
        "Jetson and workstation will be powered off.",
        "Running inspections are canceled. The Jetson wakes the workstation the next time it is switched on.",
    ),
    "jetson_training": (
        "Only the Jetson will be powered off. The workstation keeps training and powers itself "
        "off when training succeeds.",
        "If training fails or is canceled, the workstation stays on. The Jetson shows the "
        "training status the next time it is switched on.",
    ),
    "jetson": (
        "Only the Jetson will be powered off. The workstation stays on.",
        "Running inspections are canceled.",
    ),
}

ANSWER_TEXT = {
    "off": "The workstation is shutting down.",
    "stays_on": "Only the Jetson goes off. The workstation keeps training and powers itself off "
    "when training succeeds.",
}


def release_stamp_path() -> Path:
    """``<prefix>/RELEASE.json`` next to the venv (written by ``deploy/install.sh``)."""
    return Path(sys.prefix).resolve().parent / "RELEASE.json"


def read_release_version(path: Path | None = None) -> str:
    """The release this station computer was installed from (install.sh stamp), or ""."""
    try:
        data = json.loads((path or release_stamp_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    version = data.get("version") if isinstance(data, dict) else None
    return str(version)[:64] if version else ""


class AppController(QObject):
    changed = Signal()
    passwordChecked = Signal(int, bool)
    passwordChanged = Signal(int, str)
    noticesChanged = Signal()
    powerChanged = Signal()

    def __init__(
        self,
        config: AppConfig,
        passwords: PasswordStore | None = None,
        parent: QObject | None = None,
        *,
        station: Station | None = None,
        notices: list[str] | None = None,
        on_dismiss: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._station = station
        self._notices = list(notices or [])
        self._on_dismiss = on_dismiss
        self._password_request = 0
        self._passwords = passwords or PasswordStore(
            config.state_path / "gui_state.json", config.settings_password
        )
        self._powering_off = False
        self._power_detail = ""
        self._power_error = ""
        self._power_thread: threading.Thread | None = None
        self._monitor_paused = False
        self._plan_key: tuple[str, bool] = ("", False)
        if station is not None and getattr(station, "state", None) is not None:
            self._plan_key = self._plan()
            station.state.snapshotChanged.connect(self._on_snapshot)

    @Property(list, notify=noticesChanged)
    def notices(self) -> list:
        """Startup notices (invalid gui.toml, rebuilt catalog), shown in a banner at the
        bottom until someone confirms them."""
        return list(self._notices)

    @Slot()
    def dismissNotices(self) -> None:
        """Hide the notices; the catalog notice is also cleared in the database. An invalid
        gui.toml reports itself again at the next start."""
        if self._on_dismiss is not None:
            try:
                self._on_dismiss()
            except Exception:
                log.exception("Could not clear the notice")
        self._notices = []
        self.noticesChanged.emit()

    def replace_notice(self, old: str, new: str) -> None:
        """Swap the catalog notice (mirror restored / not restored); a new text reappears
        even if the old one was already confirmed. GUI thread."""
        notices = [n for n in self._notices if n != old] if old else list(self._notices)
        if new and new not in notices:
            index = self._notices.index(old) if old and old in self._notices else len(notices)
            notices.insert(index, new)
        if notices != self._notices:
            self._notices = notices
            self.noticesChanged.emit()

    @Property(str, constant=True)
    def title(self) -> str:
        return "Bag Inspection"

    @Property(int, constant=True)
    def screenWidth(self) -> int:
        return self._config.screen_width

    @Property(int, constant=True)
    def screenHeight(self) -> int:
        return self._config.screen_height

    @Property(bool, constant=True)
    def fullscreen(self) -> bool:
        return self._config.fullscreen

    @Property(bool, constant=True)
    def testMode(self) -> bool:
        """Show the buttons to start and cancel by hand: the dummy camera has no trigger."""
        return self._config.backend == "fake" or self._camera_simulated()

    def _camera_simulated(self) -> bool:
        return getattr(getattr(self._station, "state", None), "camera_kind", "") == "dummy"

    @Property(str, constant=True)
    def simulation(self) -> str:
        """What is simulated, for the permanent banner; empty on a real station."""
        state = getattr(self._station, "state", None)
        mocked = getattr(state, "gpio_kind", "") == "mock" and not getattr(state, "gpio_fault", "")
        parts = [
            name
            for name, simulated in (
                ("results", self._config.backend == "fake"),
                ("camera", self._camera_simulated()),
                ("shaker and traffic light", mocked),
            )
            if simulated
        ]
        return "SIMULATION: " + ", ".join(parts) if parts else ""

    @Property(str, constant=True)
    def startPage(self) -> str:
        return self._config.start_page

    @Slot(str, result=bool)
    def checkPassword(self, password: str) -> bool:
        return self._passwords.check(password)

    @Slot(str, result=int)
    def checkPasswordAsync(self, password: str) -> int:
        """Verify off the GUI thread; the request id lets a closed dialog ignore the result."""
        self._password_request += 1
        request = self._password_request

        def done(accepted: bool) -> None:
            self.passwordChecked.emit(request, accepted)

        def failed(exc: BaseException) -> None:
            log.error("Password check failed: %s", exc)
            done(False)

        run_task(lambda: self._passwords.check(password), done, failed)
        return request

    @Slot(str, str, str, result=str)
    def changePassword(self, old: str, new: str, repeat: str) -> str:
        """Returns an error text, or ``""`` when the password was changed."""
        if new != repeat:
            return "The new passwords do not match."
        return self._passwords.change(old, new)

    @Slot(str, str, str, result=int)
    def changePasswordAsync(self, old: str, new: str, repeat: str) -> int:
        """Check and hash passwords off the GUI thread, including persistence."""
        self._password_request += 1
        request = self._password_request

        def done(error: str) -> None:
            self.passwordChanged.emit(request, error)

        def failed(exc: BaseException) -> None:
            log.error("Password change failed: %s", exc)
            done("Could not change the password. Please try again.")

        run_task(lambda: self.changePassword(old, new, repeat), done, failed)
        return request

    @Property(str, constant=True)
    def version(self) -> str:
        from .. import __version__

        return __version__

    @Property(str, constant=True)
    def releaseVersion(self) -> str:
        return read_release_version()

    @Slot()
    def quitForMaintenance(self) -> None:
        """Called from protected settings; keep GNOME and the workstation running."""
        if self._powering_off:
            return
        log.info("UI quit for maintenance; automatic restart suppressed")
        QGuiApplication.exit(EXIT_MAINTENANCE)

    def _switches_workstation(self) -> bool:
        return (
            self._station is not None
            and self._config.backend == "remote"
            and self._config.power.shutdown_workstation
        )

    def _plan(self) -> tuple[str, bool]:
        """(mode, workstation currently unreachable) for the confirmation dialog."""
        if not self._switches_workstation():
            return "jetson", False
        state = getattr(self._station, "state", None)
        snap = state.snapshot if state is not None else None
        if snap is None:
            return "both", False
        job = snap.training_job if snap.inspection_blocked else None
        training = bool(snap.inspection_blocked) or (job is not None and job.status in ("queued", "running"))
        return ("jetson_training" if training else "both"), snap.connection == "offline"

    def _on_snapshot(self) -> None:
        key = self._plan()
        if key != self._plan_key:
            self._plan_key = key
            self.powerChanged.emit()

    @Property(dict, notify=powerChanged)  # type: ignore[arg-type]
    def powerPlan(self) -> dict:
        """What "Power off" switches off now: ``mode`` (``both`` | ``jetson_training`` |
        ``jetson``), ``title`` (which device goes off and which not), ``detail``."""
        mode, offline = self._plan()
        title, detail = PLAN_TEXT[mode]
        if offline and mode == "both":
            detail += " The workstation is not responding; it is probably off already."
        return {"mode": mode, "title": title, "detail": detail}

    @Property(bool, notify=powerChanged)  # type: ignore[arg-type]
    def poweringOff(self) -> bool:
        return self._powering_off

    def is_powering_off(self) -> bool:
        return self._powering_off

    @Property(str, notify=powerChanged)  # type: ignore[arg-type]
    def powerOffDetail(self) -> str:
        return self._power_detail

    @Property(str, notify=powerChanged)  # type: ignore[arg-type]
    def powerOffError(self) -> str:
        return self._power_error

    @Slot()
    def dismissPowerOffError(self) -> None:
        self._power_error = ""
        self.powerChanged.emit()

    @Slot()
    def shutdown(self) -> None:
        """Power off the workstation, then this computer; returns at once.

        On the station the poweroff stops the service with SIGTERM. Elsewhere, and with the
        fake backend, the GUI only quits.
        """
        if self._powering_off:
            return
        if self._config.backend == "fake" or os.environ.get(STATION_ENV) != "1":
            QGuiApplication.quit()
            return
        mode, _offline = self._plan()
        self._powering_off = True
        self._power_error = ""
        self._power_detail = PLAN_TEXT[mode][0]
        station = self._station
        waker = getattr(station, "waker", None) if station is not None else None
        if waker is not None:
            waker.suppress()  # do not wake it again while the Jetson shuts down
        self.powerChanged.emit()
        log.warning("Power off requested (%s)", mode)
        self._power_thread = threading.Thread(target=self._power_work, name="poweroff", daemon=True)
        self._power_thread.start()

    def wait_power_thread(self, timeout_s: float) -> bool:
        """For tests: ``True`` once the power-off thread has finished."""
        thread = self._power_thread
        if thread is not None:
            thread.join(timeout_s)
        return thread is None or not thread.is_alive()

    def _power_work(self) -> None:
        """Background thread: notify the workstation, then power off the Jetson."""
        try:
            if self._switches_workstation():
                self._poweroff_workstation()
            error = self._poweroff_jetson()
        except Exception as exc:  # never get stuck half powered off
            log.exception("Power off failed")
            error = f"Power off failed: {exc}"
        if error:
            post(lambda: self._power_failed(error))

    def _poweroff_workstation(self) -> None:
        """``POST /station/poweroff``, best effort: the Jetson powers off in any case. An
        unreachable workstation is usually off already. The health monitor is paused first."""
        station = self._station
        assert station is not None
        monitor = getattr(station, "monitor", None)
        if monitor is not None:
            self._monitor_paused = True
            if not monitor.pause_and_wait(MONITOR_WAIT_S):
                log.warning("Health request still running; the workstation has a 15 s grace period")
        try:
            answer = station.client.poweroff_station(
                "Power off at the Jetson", read_timeout_s=POWEROFF_TIMEOUT_S
            )
        except StationError as exc:
            log.warning("Workstation not reachable: %s", exc)
            return
        log.warning("Workstation: %s (%s)", answer.workstation, answer.detail or "-")
        text = ANSWER_TEXT.get(answer.workstation, answer.detail)
        post(lambda: self._set_power_detail(text))
        time.sleep(ANSWER_SHOW_S)

    def _poweroff_jetson(self) -> str:
        log.warning("Jetson: %s", " ".join(POWEROFF_CMD))
        try:
            result = subprocess.run(POWEROFF_CMD, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.error("Power off failed: %s", exc)
            return f"Power off failed: {exc}"
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip() or f"exit code {result.returncode}"
            log.error("Power off failed: %s", detail)
            return f"Power off failed: {detail}"
        return ""

    def _set_power_detail(self, text: str) -> None:
        if self._powering_off:
            self._power_detail = text
            self.powerChanged.emit()

    def _power_failed(self, error: str) -> None:
        """The Jetson did not power off: show the error and resume normal operation with
        monitor and Wake-on-LAN. The next health request clears a "Jetson powering off" state
        on the workstation, so it stays on."""
        station = self._station
        if station is not None:
            monitor = getattr(station, "monitor", None)
            if monitor is not None and self._monitor_paused:
                monitor.resume()
            waker = getattr(station, "waker", None)
            if waker is not None:
                waker.resume()
        self._monitor_paused = False
        self._powering_off = False
        self._power_detail = ""
        self._power_error = error + " The station keeps running."
        self.powerChanged.emit()


class EmergencyController(QObject):
    """Emergency screen with an orange light when the UI cannot start.

    Staying on this screen avoids a restart loop with lamps off, which would look like
    "ready".
    """

    def __init__(self, detail: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._detail = detail

    @Property(str, constant=True)
    def detail(self) -> str:
        return self._detail

    @Slot()
    def retry(self) -> None:
        log.warning("Emergency screen: restart requested")
        QGuiApplication.exit(0)
