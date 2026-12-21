"""Hand the GNOME session over to the supervised GUI with touch protection.

Without the touch guard the GUI still starts after GUARD_WAIT_S and shows a notice.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

EXTENSION = "enaible2-touch-guard@enaible2.local"
GUARD_WAIT_S = 90.0
"""How long the service waits for the session handoff; below TimeoutStartSec=120 of the unit,
which also has to cover the GUI's own start until READY."""


def session_file() -> Path:
    return Path.home() / ".local/state/enaible2-desktop-session/session.json"


def session_environment(environ: dict[str, str]) -> dict[str, str]:
    """Pass the actual GDM display/cookie to systemd (not necessarily :0/.Xauthority)."""
    if not environ.get("DISPLAY") or environ.get("XDG_SESSION_TYPE", "x11") != "x11":
        raise RuntimeError("The inspection software needs a GNOME X11 session with DISPLAY.")
    authority = environ.get("XAUTHORITY") or str(Path.home() / ".Xauthority")
    if not Path(authority).is_file():
        raise RuntimeError(f"X11 authority file missing: {authority}")
    result = {"DISPLAY": environ["DISPLAY"], "XAUTHORITY": authority, "BPS_FULLSCREEN": "true"}
    for name in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        if environ.get(name):
            result[name] = environ[name]
    return result


def enable_touch_guard() -> None:
    # JetPack images ship with disable-user-extensions=true; GNOME then loads no listed extension
    # at all (state INITIALIZED), and `gnome-extensions enable` does not change that switch.
    subprocess.run(
        ["gsettings", "set", "org.gnome.shell", "disable-user-extensions", "false"],
        check=True,
        timeout=10,
        capture_output=True,
    )
    subprocess.run(["gnome-extensions", "enable", EXTENSION], check=True, timeout=10, capture_output=True)
    # Confirm that the extension actually loaded, including its JS code and gesture hooks.
    for _ in range(50):
        result = subprocess.run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.gnome.Shell",
                "--object-path",
                "/org/enaible2/TouchGuard",
                "--method",
                "org.enaible2.TouchGuard.Ready",
            ],
            check=False,
            timeout=3,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip() == "(true,)":
            return
        time.sleep(0.2)
    raise RuntimeError("GNOME touch guard could not be loaded. Log in to GNOME again.")


def process_started(pid: int) -> str:
    # /proc stat fields after the final ')' start at field 3; starttime is field 22.
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def touch_guard_ready() -> bool:
    try:
        enable_touch_guard()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Touch guard not active, the GUI starts without it: {exc}", file=sys.stderr, flush=True)
        return False
    return True


def read_session(path: Path) -> dict[str, str] | None:
    """Ignore incomplete or stale handoffs, including after logout/reboot."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("environment"), dict):
            return None
        pid = data["pid"]
        if type(pid) is not int or pid <= 1:
            return None
        # Linux start time distinguishes a stale file from a reused process ID.
        if process_started(pid) != data["started"]:
            return None
        guard = "ok" if data.get("touch_guard", True) is True else "missing"
        return {**session_environment(data["environment"]), "BPS_TOUCH_GUARD": guard}
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError):
        return None


def serve_session(path: Path) -> None:
    environment = session_environment(dict(os.environ))
    guard = touch_guard_ready()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(".new")
    started = process_started(os.getpid())

    def stop(*_args: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        temporary.write_text(
            json.dumps(
                {"pid": os.getpid(), "started": started, "environment": environment, "touch_guard": guard}
            ),
            encoding="utf-8",
        )
        temporary.chmod(0o600)
        temporary.replace(path)
        # GNOME stays alive independently. Only the handoff belongs to this helper.
        while True:
            time.sleep(3600)
    finally:
        path.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def run_gui(path: Path, executable: str, wait_s: float = GUARD_WAIT_S) -> None:
    deadline = time.monotonic() + wait_s
    while (environment := read_session(path)) is None:
        if time.monotonic() >= deadline:
            # No handoff (helper not started, GNOME slow or broken): the unit's DISPLAY/XAUTHORITY.
            print("No GNOME session with touch guard, the GUI starts without it", file=sys.stderr, flush=True)
            environment = {"BPS_TOUCH_GUARD": "missing"}
            break
        time.sleep(0.2)
    # exec preserves the service main PID, watchdog and GPIO shutdown behavior.
    os.execve(executable, [executable], {**os.environ, **environment})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("session", "run"))
    parser.add_argument("--executable", default="")
    args = parser.parse_args()
    if args.mode == "session":
        serve_session(session_file())
    elif args.executable:
        run_gui(session_file(), args.executable)
    else:
        parser.error("run needs --executable")


if __name__ == "__main__":
    main()
