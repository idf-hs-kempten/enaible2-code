from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
requires_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="These commands exercise the Linux Jetson installer"
)


@requires_linux
@pytest.mark.parametrize("script", ["install.sh", "build_wheelhouse.sh"])
def test_scripts_parse(script):
    subprocess.run(["bash", "-n", str(DEPLOY / script)], check=True)


def _release_version(path: Path) -> str:
    snippet = 'eval "$(sed -n "/^release_version()/,/^}/p" "$0")"; release_version "$1"'
    return subprocess.run(
        ["bash", "-c", snippet, str(DEPLOY / "install.sh"), str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@requires_linux
def test_release_version_reads_the_release_stamp(tmp_path):
    stamp = tmp_path / "RELEASE.json"
    assert _release_version(stamp) == ""  # missing: "unknown"
    stamp.write_text(
        json.dumps(
            {
                "version": "1.2.0",
                "created_at": "2025-01-01T10:00:00+00:00",
                "commits": {"gui": "abc"},
            },
            indent=2,
        )
    )
    assert _release_version(stamp) == "1.2.0"
    stamp.write_text('{\n  "version": "1.0/../../x y"\n}')
    assert _release_version(stamp) == "1.0....xy"  # only file-name-safe characters


def test_own_wheels_are_always_reinstalled_and_checked():
    text = (DEPLOY / "install.sh").read_text(encoding="utf-8")
    assert "--force-reinstall --no-deps" in text
    assert 'GUI_TOML_MODE="${GUI_TOML_MODE:-keep}"' in text
    assert "KIOSK=1\n" in text and "--no-kiosk) KIOSK=0" in text  # kiosk is the default
    # The stamp is written only after the installed files were verified.
    assert text.index("files match the bundle") < text.index('mv -f "$STAMP.new" "$STAMP"')


def _gui_toml_step(tmp_path: Path, mode: str, prev_release: str) -> str:
    text = (DEPLOY / "install.sh").read_text(encoding="utf-8")
    start = text.index('echo "== Configuration ($GUI_TOML_MODE)"')
    end = text.index("\nfi\n", start) + len("\nfi\n")
    script = "set -euo pipefail\n" + text[start:end]
    env = {
        "PATH": "/usr/bin:/bin",
        "GUI_TOML_MODE": mode,
        "PREV_RELEASE": prev_release,
        "CONFIG": str(tmp_path / "config" / "gui.toml"),
        "USER_NAME": subprocess.run(["id", "-un"], capture_output=True, text=True, check=True).stdout.strip(),
    }
    names = " ".join(env)
    return subprocess.run(
        ["bash", "-c", f"export {names}; {script}"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@requires_linux
def test_gui_toml_replace_keeps_one_backup_and_keep_leaves_it(tmp_path):
    (tmp_path / "deploy").mkdir()
    (tmp_path / "config").mkdir()
    shipped = "[server]\nhealth_interval_s = 1.0\n[power]\nwake_interval_s = 1.0\n"
    (tmp_path / "deploy" / "gui.toml").write_text(shipped)
    config = tmp_path / "config" / "gui.toml"
    local = "[server]\nhealth_interval_s = 2.0\n[power]\nwake_interval_s = 60.0\n"
    config.write_text(local)
    (tmp_path / "config" / "gui.toml.bak-old").write_text("older backup")

    out = _gui_toml_step(tmp_path, "replace", "")
    assert config.read_text() == shipped
    backups = sorted(p.name for p in (tmp_path / "config").glob("gui.toml.bak-*"))
    assert backups == ["gui.toml.bak-unknown"]  # no previous release stamp
    assert (tmp_path / "config" / "gui.toml.bak-unknown").read_text() == local
    assert "-wake_interval_s = 60.0" in out and "+wake_interval_s = 1.0" in out

    # Same content again: nothing to back up, the previous backup stays.
    _gui_toml_step(tmp_path, "replace", "1.2.0")
    assert sorted(p.name for p in (tmp_path / "config").glob("gui.toml.bak-*")) == ["gui.toml.bak-unknown"]

    # keep (the default): the station's file stays.
    config.write_text(local)
    out = _gui_toml_step(tmp_path, "keep", "1.2.0")
    assert config.read_text() == local and "differs from the bundle" in out
