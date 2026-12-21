#!/usr/bin/env bash
# Offline installation of the enaible2 GUI on the Jetson (run as root, no network needed).
#
#     sudo bash deploy/install.sh [--user <name>] [--prefix <dir>] [--skip-spinnaker]
#                                 [--keep-gui-toml | --replace-gui-toml] [--no-kiosk]
#
# Run from the bundle built by deploy/build_wheelhouse.sh (the directory that contains
# wheelhouse/, deploy/, SHA256SUMS and optionally spinnaker/, pyspin38/, RELEASE.json).
# Idempotent: running it again reinstalls the GUI of this bundle and keeps the local state
# (catalog, password, logs).
#
# Our own wheels (enaible2-gui, enaible2-core) are force-reinstalled on every run, even with
# an unchanged version number, and every installed file is compared with the wheel before the
# release stamp is written to <prefix>/RELEASE.json (shown under Settings → Overview).
#
# Catalog: the GUI imports parts_master.json/packages_bom.json only at its very first start;
# afterwards only the catalog edited in the GUI counts and no update touches it. A fresh
# catalog from the catalog files needs a new installation with an empty state directory.
#
# Kiosk (default): touch guard for the GNOME session (deploy/configure_kiosk.py), so nobody
# leaves the inspection software by touch. --no-kiosk only for development devices.
#
# Camera: the FLIR Spinnaker SDK is installed from spinnaker/ if the bundle has it (otherwise
# install it yourself, or pass --skip-spinnaker). Without PySpin the camera shows as a fault.
#
# Everything lives under ~/enaible2 of the GUI user (--user, default: the user calling sudo):
#     releases/          delivered bundles (owned by the user)
#     app/venv/          the GUI (owned by root)
#     app/python310/     bundled CPython 3.10, only if the system has none (JetPack 5)
#     app/pyspin38/      camera bridge, only if PySpin does not load in the venv (JetPack 5)
#     config/gui.toml    configuration; see GUI_TOML_MODE below
#
# JetPack 6 (Ubuntu 22.04): system python3.10, PySpin cp310 in the GUI process.
# JetPack 5 (Ubuntu 20.04): bundled python3.10 for the GUI; FLIR ships PySpin there only for
# CPython 3.8, so the camera runs in a bridge process under /usr/bin/python3.8.
set -euo pipefail

USER_NAME="${SUDO_USER:-station}"
[ "$USER_NAME" = root ] && USER_NAME=station
PREFIX=""
SKIP_SPINNAKER=0
# Handling of ~/enaible2/config/gui.toml:
#   keep     (default) an existing file stays unchanged; a missing one is created from the
#            bundle (deploy/gui.toml).
#   replace  the file is replaced by the bundle's version; the previous one is kept exactly
#            once as gui.toml.bak-<previous release> for comparison.
GUI_TOML_MODE="${GUI_TOML_MODE:-keep}"
KIOSK=1
while [ $# -gt 0 ]; do
    case "$1" in
        --user) USER_NAME="$2"; shift 2 ;;
        --prefix) PREFIX="$2"; shift 2 ;;
        --skip-spinnaker) SKIP_SPINNAKER=1; shift ;;
        --keep-gui-toml) GUI_TOML_MODE=keep; shift ;;
        --replace-gui-toml) GUI_TOML_MODE=replace; shift ;;
        --kiosk) KIOSK=1; shift ;;   # default
        --no-kiosk) KIOSK=0; shift ;;
        *) echo "Unknown option $1"; exit 2 ;;
    esac
done

case "$GUI_TOML_MODE" in
    replace|keep) ;;
    *) echo "GUI_TOML_MODE must be replace or keep, not '$GUI_TOML_MODE'"; exit 2 ;;
esac
[ "$(id -u)" -eq 0 ] || { echo "Please run as root (sudo)."; exit 1; }
BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE"
[ -d wheelhouse ] || { echo "wheelhouse/ missing: run install.sh from the bundle"; exit 1; }
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6)"
[ -n "$HOME_DIR" ] || { echo "User $USER_NAME does not exist"; exit 1; }
BASE="$HOME_DIR/enaible2"
PREFIX="${PREFIX:-$BASE/app}"
CONFIG="$BASE/config/gui.toml"
STAMP="$PREFIX/RELEASE.json"

# "version" from a RELEASE.json (one key per line); empty if there is none. Only characters
# that are safe in a file name.
release_version() {
    [ -f "$1" ] || return 0
    sed -nE 's/^ *"version": *"([^"]*)".*/\1/p' "$1" | head -1 | tr -cd 'A-Za-z0-9._-'
}
NEW_RELEASE="$(release_version RELEASE.json)"
PREV_RELEASE="$(release_version "$STAMP")"
echo "== User $USER_NAME, installing under $BASE"
echo "Release: ${NEW_RELEASE:-unknown (bundle without RELEASE.json)}, installed so far: ${PREV_RELEASE:-unknown}"

echo "== Checksums"
if [ -f SHA256SUMS ]; then sha256sum --quiet -c SHA256SUMS; else echo "WARNING: no SHA256SUMS"; fi

UBUNTU="$(. /etc/os-release && echo "${VERSION_ID:-}")"
echo "== Ubuntu $UBUNTU"

echo "== Python 3.10"
PY=""
for candidate in python3.10 python3; do
    if command -v "$candidate" >/dev/null \
        && "$candidate" -c 'import sys, ensurepip; assert sys.version_info[:2] == (3, 10)' 2>/dev/null; then
        PY="$(command -v "$candidate")"
        break
    fi
done
if [ -z "$PY" ]; then
    # JetPack 5 (Ubuntu 20.04) has Python 3.8: use the bundled CPython 3.10.
    bundled="$(ls -d python/cpython-3.10.*-linux-aarch64-gnu 2>/dev/null | head -1 || true)"
    [ -n "$bundled" ] || { echo "No Python 3.10 on the system and none in the bundle (python/)"; exit 1; }
    mkdir -p "$PREFIX"
    if ! cmp -s "$bundled/bin/python3.10" "$PREFIX/python310/bin/python3.10"; then
        rm -rf "$PREFIX/python310.new"
        cp -a "$bundled" "$PREFIX/python310.new"
        rm -rf "$PREFIX/python310"
        mv "$PREFIX/python310.new" "$PREFIX/python310"
        rm -rf "$PREFIX/venv"   # points to the replaced interpreter
    fi
    chown -R root:root "$PREFIX/python310"
    PY="$PREFIX/python310/bin/python3.10"
fi
echo "Python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"

if [ "$SKIP_SPINNAKER" -eq 0 ]; then
    echo "== Spinnaker SDK (arm64 .deb)"
    installed="$(dpkg-query -W -f='${Version}' spinnaker 2>/dev/null || true)"
    archive="$(ls spinnaker/spinnaker-*-arm64-pkg."$UBUNTU".tar.gz 2>/dev/null | head -1 || true)"
    if [ -z "$archive" ]; then
        echo "No Spinnaker package for Ubuntu $UBUNTU in the bundle: skipped" \
            "(installed: ${installed:-none}; install the SDK from Teledyne FLIR yourself)"
        SKIP_SPINNAKER=1
    else
        bundled_version="$(basename "$archive" | sed -E 's/^spinnaker-([0-9.]+)-arm64.*/\1/')"
        if [ "$installed" = "$bundled_version" ]; then
            echo "Spinnaker $installed is already installed: skipped"
            SKIP_SPINNAKER=1
        fi
    fi
fi
if [ "$SKIP_SPINNAKER" -eq 0 ]; then
    tmp="$(mktemp -d)"
    tar -xzf "$archive" -C "$tmp"
    sdk="$(find "$tmp" -maxdepth 1 -type d -name 'spinnaker-*' | head -1)"
    # Same order as the vendor's install_spinnaker_arm.sh, non-interactive.
    for p in libgentl libspinnaker libspinnaker-dev libspinnaker-c libspinnaker-c-dev \
             libspinvideo libspinvideo-dev libspinvideo-c libspinvideo-c-dev spinnaker; do
        deb="$(ls "$sdk"/${p}_*.deb 2>/dev/null | head -1 || true)"
        [ -n "$deb" ] && dpkg -i "$deb"
    done
    rm -rf "$tmp"
fi

echo "== Groups and udev"
groupadd -f gpio
groupadd -f flirimaging
for g in gpio flirimaging video plugdev; do usermod -aG "$g" "$USER_NAME" || true; done
install -m 0644 deploy/99-enaible2-gpio.rules /etc/udev/rules.d/99-enaible2-gpio.rules
install -m 0644 deploy/40-flir-spinnaker.rules /etc/udev/rules.d/40-flir-spinnaker.rules
udevadm control --reload-rules && udevadm trigger || true

echo "== Power-off from the GUI (polkit)"
mkdir -p /etc/polkit-1/localauthority/50-local.d
sed -e "s|@USER@|$USER_NAME|g" deploy/50-enaible2-poweroff.pkla \
    > /etc/polkit-1/localauthority/50-local.d/50-enaible2-poweroff.pkla
if [ -d /etc/polkit-1/rules.d ]; then
    sed -e "s|@USER@|$USER_NAME|g" deploy/50-enaible2-poweroff.rules \
        > /etc/polkit-1/rules.d/50-enaible2-poweroff.rules
fi

echo "== Python environment $PREFIX/venv (offline)"
mkdir -p "$BASE/releases" "$BASE/config" "$PREFIX"
chown "$USER_NAME:" "$BASE" "$BASE/releases" "$BASE/config"
[ -x "$PREFIX/venv/bin/python" ] || "$PY" -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/python" -m pip install --no-index --find-links wheelhouse --upgrade pip || true
# First bring all dependencies to the state of the wheelhouse ...
PACKAGES=("enaible2-gui[jetson]" enaible2-core)
compgen -G "wheelhouse/spinnaker_python-*.whl" >/dev/null && PACKAGES+=(spinnaker-python)
"$PREFIX/venv/bin/python" -m pip install --no-index --find-links wheelhouse --upgrade "${PACKAGES[@]}"
# ... then always reinstall our own wheels, whatever their version number (see header).
# --no-deps: the step above took care of the dependencies.
OWN_WHEELS=()
for name in enaible2_gui enaible2_core; do
    found=(wheelhouse/"$name"-*.whl)
    if [ "${#found[@]}" -ne 1 ] || [ ! -f "${found[0]}" ]; then
        echo "The wheelhouse must contain exactly one $name-*.whl, found: ${found[*]}"; exit 1
    fi
    OWN_WHEELS+=("${found[0]}")
done
"$PREFIX/venv/bin/python" -m pip install --no-index --find-links wheelhouse --force-reinstall --no-deps \
    "${OWN_WHEELS[@]}"
"$PREFIX/venv/bin/python" -c "import enaible2_gui, enaible2_core, PySide6; print('Import OK')"

echo "== Verifying installed files against the bundle"
# Every file in the wheels' RECORD must be in the venv with the same sha256. If not, the
# installation stops before the release stamp is written, so the overview never shows a
# release whose code is not installed.
"$PREFIX/venv/bin/python" - "${OWN_WHEELS[@]}" <<'PY'
import base64, csv, hashlib, io, sys, sysconfig, zipfile
from pathlib import Path

site = Path(sysconfig.get_paths()["purelib"])
failed = False
for wheel in sys.argv[1:]:
    checked, bad = 0, []
    with zipfile.ZipFile(wheel) as zf:
        record = next(n for n in zf.namelist() if n.count("/") == 1 and n.endswith(".dist-info/RECORD"))
        for row in csv.reader(io.TextIOWrapper(zf.open(record), encoding="utf-8")):
            if len(row) < 2 or not row[1] or row[0].split("/", 1)[0].endswith(".data"):
                continue  # RECORD itself (no hash) and .data files (scripts) outside site-packages
            algo, _, want = row[1].partition("=")
            try:
                got = base64.urlsafe_b64encode(hashlib.new(algo, (site / row[0]).read_bytes()).digest())
            except OSError:
                bad.append(row[0] + " (missing)")
                continue
            checked += 1
            if got.rstrip(b"=").decode() != want:
                bad.append(row[0])
    name = Path(wheel).name
    if bad or not checked:
        failed = True
        print(f"ERROR: {name}: {len(bad)} file(s) differ, e.g. {bad[:5]}")
    else:
        print(f"{name}: {checked} files match the bundle")
sys.exit(1 if failed else 0)
PY
"$PREFIX/venv/bin/python" -c "import Jetson.GPIO; print('Jetson.GPIO OK')" || echo "WARNING: Jetson.GPIO cannot be imported"
ldconfig -p | grep 'libxcb-cursor.so.0' >/dev/null \
    || echo "WARNING: libxcb-cursor0 missing: Qt starts without a window (apt install libxcb-cursor0)"

echo "== Camera"
if "$PREFIX/venv/bin/python" -c "import PySpin" 2>/dev/null; then
    echo "PySpin loads in the GUI process"
    rm -rf "$PREFIX/pyspin38"
elif ! compgen -G "pyspin38/*.whl" >/dev/null; then
    echo "WARNING: PySpin is not installed: the GUI shows a camera fault (orange) until it is."
    echo "  Install the Spinnaker SDK and the spinnaker-python wheel from Teledyne FLIR, then:"
    echo "  $PREFIX/venv/bin/python -m pip install <spinnaker_python-...whl>"
else
    why="$("$PREFIX/venv/bin/python" -c "import PySpin" 2>&1 | tail -1 || true)"
    echo "PySpin does not load in the GUI process ($why): camera bridge under python3.8"
    [ -x /usr/bin/python3.8 ] || { echo "/usr/bin/python3.8 missing: no camera without it"; exit 1; }
    rm -rf "$PREFIX/pyspin38.new"
    mkdir -p "$PREFIX/pyspin38.new"
    for wheel in pyspin38/*.whl; do
        /usr/bin/python3.8 -m zipfile -e "$wheel" "$PREFIX/pyspin38.new"
    done
    rm -rf "$PREFIX/pyspin38"
    mv "$PREFIX/pyspin38.new" "$PREFIX/pyspin38"
    chown -R root:root "$PREFIX/pyspin38"
    PYTHONPATH="$PREFIX/pyspin38" PYTHONNOUSERSITE=1 /usr/bin/python3.8 -s -c \
        "import PySpin; s = PySpin.System.GetInstance(); c = s.GetCameras(); print('Bridge: PySpin OK, cameras:', c.GetSize()); c.Clear(); s.ReleaseInstance()" \
        || echo "WARNING: PySpin does not load under python3.8 either"
fi

echo "== Release stamp $STAMP"
# Only after the verification above; atomic, so the GUI never reads half a file.
if [ -n "$NEW_RELEASE" ]; then
    install -m 0644 -o root -g root RELEASE.json "$STAMP.new"
    mv -f "$STAMP.new" "$STAMP"
    echo "Release $NEW_RELEASE"
else
    # A bundle without RELEASE.json: better "unknown" in the overview than the version of
    # a release whose code is no longer installed.
    rm -f "$STAMP"
    echo "NOTE: bundle without RELEASE.json: the overview shows 'release unknown'"
fi

echo "== Maintenance tools ($PREFIX/bin)"
# enaible2-export (captures and inspection log to a USB stick) and enaible2-config
# (workstation station.toml through the API), see docs/DEPLOYMENT.md. They run with the venv's
# Python (tomli for gui.toml).
install -d -m 0755 -o root -g root "$PREFIX/bin"
install -m 0644 -o root -g root deploy/enaible2_cli.py "$PREFIX/bin/enaible2_cli.py"  # shared by both
for tool in export config; do
    sed "1s|.*|#!$PREFIX/venv/bin/python|" "deploy/enaible2_$tool.py" > "$PREFIX/bin/enaible2-$tool.new"
    chmod 0755 "$PREFIX/bin/enaible2-$tool.new"
    mv -f "$PREFIX/bin/enaible2-$tool.new" "$PREFIX/bin/enaible2-$tool"
done

echo "== Configuration ($GUI_TOML_MODE)"
if [ "$GUI_TOML_MODE" = replace ]; then
    if [ -f "$CONFIG" ] && ! cmp -s deploy/gui.toml "$CONFIG"; then
        backup="$CONFIG.bak-${PREV_RELEASE:-unknown}"
        # Exactly one backup: the version that applied until now.
        rm -f "$CONFIG".bak-*
        install -m 0644 -o "$USER_NAME" "$CONFIG" "$backup"
        echo "$CONFIG is replaced by the bundle's version; the previous one is in $backup."
        echo "Differences (old → new):"
        diff -u "$backup" deploy/gui.toml | head -80 || true
    fi
    install -m 0644 -o "$USER_NAME" deploy/gui.toml "$CONFIG.new"
    mv -f "$CONFIG.new" "$CONFIG"
else
    [ -f "$CONFIG" ] || install -m 0644 -o "$USER_NAME" deploy/gui.toml "$CONFIG"
    cmp -s deploy/gui.toml "$CONFIG" || echo "NOTE: $CONFIG differs from the bundle's deploy/gui.toml (kept)."
fi
echo "$CONFIG: $(grep -E '^url' "$CONFIG" || echo 'url missing')"
if grep -qE '^url *= *"http://(localhost|127\.0\.0\.1)' "$CONFIG"; then
    echo "NOTE: [server] url points to localhost. Set it to the workstation's address"
    echo "  (e.g. http://10.0.0.2:8000 on a direct cable link)."
fi

echo "== systemd"
sed -e "s|@USER@|$USER_NAME|g" -e "s|@HOME@|$HOME_DIR|g" -e "s|@PREFIX@|$PREFIX|g" -e "s|@CONFIG@|$CONFIG|g" \
    deploy/enaible2-gui.service > /etc/systemd/system/enaible2-gui.service
install -m 0644 deploy/enaible2-usbfs.service /etc/systemd/system/enaible2-usbfs.service
if [ "$KIOSK" -eq 1 ]; then
    echo "== GNOME touch guard, desktop and keyboard maintenance stay available (active after a new login)"
    "$PREFIX/venv/bin/python" deploy/configure_kiosk.py --user "$USER_NAME" --prefix "$PREFIX" || {
        echo "ERROR: touch guard not set up (see above). On a device without a GNOME session"
        echo "  (development) install with --no-kiosk."
        exit 1
    }
fi
systemctl daemon-reload
systemctl enable enaible2-usbfs.service enaible2-gui.service
systemctl restart enaible2-usbfs.service
systemctl --no-block restart enaible2-gui.service || true

echo "Done. Status: systemctl status enaible2-gui · log: journalctl -u enaible2-gui -f"
echo "Check the server URL: $CONFIG ([server] url)."
if [ "$KIOSK" -eq 1 ]; then
    echo "To activate the touch guard, log in to GNOME again or reboot. Desktop, Alt+Tab and SSH stay available."
fi
exit 0
