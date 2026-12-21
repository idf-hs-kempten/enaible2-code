#!/usr/bin/env python3
"""Install reversible GNOME touch protection; preserve desktop and keyboard access."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import enaible2_gui

EXTENSION = "enaible2-touch-guard@enaible2.local"
BACKUP = "var/lib/enaible2-desktop-guard"
OLD_BACKUP = "var/lib/enaible2-kiosk"
ASSETS = Path(enaible2_gui.__file__).parent / "desktop/touch-guard"


def restore(root: Path, backup_name: str = BACKUP) -> None:
    backup = root / backup_name
    manifest_file = backup / "originals.json"
    if not manifest_file.exists():
        raise RuntimeError("No backup of this kiosk configuration found.")
    for name, existed in json.loads(manifest_file.read_text()).items():
        target = root / name
        if existed:
            shutil.copy2(backup / "files" / name, target)
        else:
            target.unlink(missing_ok=True)
    manifest_file.unlink()


def configure(root: Path, prefix: PurePosixPath, home: PurePosixPath) -> None:
    # Desktop Entry Exec and systemd have their own quoting rules; use simple paths.
    for path in (prefix, home):
        if not path.is_absolute() or any(c in str(path) for c in " \t\n\r\"'\\`$%"):
            raise ValueError("Installation and user paths must be absolute and without special characters.")
    launcher = f"{prefix}/venv/bin/python -m enaible2_gui.tools.desktop_session"
    autostart = f"{str(home).lstrip('/')}/.config/autostart/enaible2-desktop-session.desktop"
    # JetPack's power-mode indicator shows "Caution - Hot surface. Do not touch." over the
    # GUI from about 70 °C. A user entry with the same name and Hidden=true keeps it from
    # starting for this user only; the kernel's hot-surface-alert stays active.
    indicator = f"{str(home).lstrip('/')}/.config/autostart/nvpmodel_indicator.desktop"
    files = {
        f"usr/share/gnome-shell/extensions/{EXTENSION}/{name}": (ASSETS / name).read_text(encoding="utf-8")
        for name in ("metadata.json", "extension.js")
    }
    files.update(
        {
            autostart: (
                "[Desktop Entry]\nType=Application\nName=enaible2 touch guard\n"
                f"Exec={launcher} session\nX-GNOME-Autostart-enabled=true\nNoDisplay=true\n"
            ),
            indicator: "[Desktop Entry]\nType=Application\nName=nvpmodel indicator\nHidden=true\n",
            "etc/systemd/system/enaible2-gui.service.d/kiosk.conf": (
                "[Service]\nExecStart=\n"
                f"ExecStart={launcher} run --executable {prefix}/venv/bin/enaible2-gui\n"
            ),
            "usr/share/applications/enaible2-gui.desktop": (
                "[Desktop Entry]\nType=Application\nName=Start inspection software\n"
                "Comment=Start the inspection software again after maintenance\n"
                "Exec=pkexec /bin/systemctl start enaible2-gui.service\nTerminal=false\nCategories=Utility;\n"
            ),
        }
    )
    # Migrate an installation of the earlier bare-X11 kiosk back to its desktop.
    if (root / OLD_BACKUP / "originals.json").exists():
        restore(root, OLD_BACKUP)
    backup = root / BACKUP
    backup.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest_file = backup / "originals.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    for name in files:
        if name not in manifest:
            target = root / name
            manifest[name] = target.exists()
            if target.exists():
                saved = backup / "files" / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, saved)
    temporary_manifest = manifest_file.with_suffix(".new")
    temporary_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    temporary_manifest.replace(manifest_file)
    for name, content in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".enaible2-new")
        temporary.write_text(content, encoding="utf-8")
        temporary.chmod(0o644)
        temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user")
    parser.add_argument("--prefix", type=PurePosixPath)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error("Please run as root (sudo).")
    if args.restore:
        backup = BACKUP if (Path("/") / BACKUP / "originals.json").exists() else OLD_BACKUP
        restore(Path("/"), backup)
    elif args.user and args.prefix:
        import pwd

        account = pwd.getpwnam(args.user)
        version = subprocess.run(
            ["gnome-shell", "--version"], check=True, capture_output=True, text=True
        ).stdout
        supported = json.loads((ASSETS / "metadata.json").read_text(encoding="utf-8"))["shell-version"]
        if not any(f" {v}." in version or version.strip().endswith(f" {v}") for v in supported):
            parser.error(f"GNOME version not supported: {version.strip()}")
        configure(Path("/"), args.prefix, PurePosixPath(account.pw_dir))
    else:
        parser.error("--user and --prefix, or --restore, required")
    subprocess.run(["systemctl", "daemon-reload"], check=True)
    print("Touch guard prepared. Log in to GNOME again or reboot the Jetson.")


if __name__ == "__main__":
    main()
