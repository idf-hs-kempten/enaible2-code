"""`POST /station/poweroff`: hand a shutdown request to the host.

The container writes `request.json` into `power_dir`, a tmpfs bind mount watched by a systemd
path unit on the host. Being a tmpfs, a request cannot survive the shutdown it caused.
Without the directory the request is refused with `503 poweroff_unavailable`.

If a job is queued or running, only the GUI host shuts down. The workstation records the
request in `jetson-off.json` and defers shutdown until training and activation succeed.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from enaible2_core.bundle.io import atomic_write_text
from enaible2_core.station.api import PowerOffOut

logger = logging.getLogger("enaible.power")

REQUEST_FILE = "request.json"
JETSON_OFF_FILE = "jetson-off.json"

STAYS_ON_DETAIL = (
    "Only the Jetson powers off. The workstation keeps training and powers itself off after "
    "a successful training; otherwise it stays on."
)


class PowerUnavailable(Exception):
    """`503 poweroff_unavailable`: the directory is missing or not writable."""


def _body(reason: str) -> str:
    # Wall time for humans reading the journal only; nothing is decided by it.
    body = {"reason": reason[:200], "wall_time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return json.dumps(body, ensure_ascii=False) + "\n"


def _write(power_dir: Path, name: str, reason: str) -> None:
    if not power_dir.is_dir():
        raise PowerUnavailable(f"workstation power-off is not set up ({power_dir} is missing)")
    try:
        atomic_write_text(power_dir / name, _body(reason))
    except OSError as error:
        raise PowerUnavailable(f"cannot write the request: {error}") from error


def request_poweroff(power_dir: Path, reason: str) -> PowerOffOut:
    """Ask the host to power off."""
    _write(power_dir, REQUEST_FILE, reason)
    logger.warning("workstation power-off requested: %s", reason or "(no reason)")
    return PowerOffOut(accepted=True, detail="workstation is shutting down", workstation="off")


def note_jetson_off(power_dir: Path, reason: str) -> PowerOffOut:
    """Record that the GUI host powered off during training."""
    _write(power_dir, JETSON_OFF_FILE, reason)
    logger.warning("Jetson powers off, the workstation keeps training: %s", reason or "(no reason)")
    return PowerOffOut(accepted=True, detail=STAYS_ON_DETAIL, workstation="stays_on")


def jetson_off_pending(power_dir: Path) -> bool:
    return (power_dir / JETSON_OFF_FILE).is_file()


def jetson_back(power_dir: Path) -> bool:
    """Remove the GUI host's power-off note. `True` if there was one."""
    try:
        (power_dir / JETSON_OFF_FILE).unlink()
    except FileNotFoundError:
        return False
    except OSError as error:
        logger.warning("cannot remove %s: %s", JETSON_OFF_FILE, error)
        return False
    logger.warning("the GUI host is back, the workstation stays on after training")
    return True


def poweroff_after_training(power_dir: Path, job_id: str) -> None:
    """Sync to disk and ask the host to power off; consumes the GUI host's note."""
    os.sync()
    _write(power_dir, REQUEST_FILE, f"after training {job_id}: Jetson is off")
    (power_dir / JETSON_OFF_FILE).unlink(missing_ok=True)
    logger.warning("training %s succeeded and the GUI host is off, the workstation shuts down", job_id)
