#!/usr/bin/env bash
# Build the offline installation bundle for the Jetson (aarch64, CPython 3.10; JetPack 5 and 6).
# Run on an ONLINE machine (any architecture, needs uv; PYTHON=... selects a pip) from the gui
# checkout:
#
#     bash deploy/build_wheelhouse.sh [OUT_DIR]      (default: dist/jetson-bundle)
#
# The FLIR Spinnaker SDK and its Python wheel are not redistributed with this project. Download
# them from Teledyne FLIR and point the build at them (all optional; without them the bundle
# installs without camera support and the camera shows as a fault until PySpin is installed):
#
#     SPINNAKER_WHEEL=<spinnaker_python-...-cp310-cp310-linux_aarch64.whl>
#     SPINNAKER_WHEEL_CP38=<spinnaker_python-...-cp38-cp38-linux_aarch64.whl>   (JetPack 5 bridge)
#     SPINNAKER_SDK_DIR=<dir with spinnaker-<version>-arm64-pkg.<20.04|22.04>.tar.gz>
#
# Result (copy the whole directory to the Jetson, e.g. on a USB stick):
#     OUT_DIR/wheelhouse/*.whl   all Python wheels, aarch64/cp310 (enaible2-core, enaible2-gui,
#                                Jetson.GPIO, spinnaker_python if given)
#     OUT_DIR/python/            standalone CPython 3.10 aarch64 (uv), used when the Jetson has
#                                no system python3.10 (JetPack 5)
#     OUT_DIR/pyspin38/          camera bridge for JetPack 5: cp38 PySpin + numpy wheels
#                                (only with SPINNAKER_WHEEL_CP38; see hardware/pyspin_device.py)
#     OUT_DIR/spinnaker/         Spinnaker SDK arm64 archives (only with SPINNAKER_SDK_DIR)
#     OUT_DIR/deploy/            install.sh, systemd units, udev rules, gui.toml
#     OUT_DIR/RELEASE.json       only with RELEASE_JSON=<file>: release stamp that install.sh
#                                copies to <prefix>/RELEASE.json (shown in Settings → Overview)
#     OUT_DIR/SHA256SUMS         checked by install.sh before anything is copied
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE="${ENAIBLE2_CORE:-$HERE/../core}"
OUT="${1:-$HERE/dist/jetson-bundle}"
RELEASE_JSON="${RELEASE_JSON:-}"
SPINNAKER_WHEEL="${SPINNAKER_WHEEL:-}"
SPINNAKER_WHEEL_CP38="${SPINNAKER_WHEEL_CP38:-}"
SPINNAKER_SDK_DIR="${SPINNAKER_SDK_DIR:-}"
for f in "$RELEASE_JSON" "$SPINNAKER_WHEEL" "$SPINNAKER_WHEEL_CP38"; do
    [ -z "$f" ] || [ -f "$f" ] || { echo "File not found: $f"; exit 1; }
done
[ -z "$SPINNAKER_SDK_DIR" ] || [ -d "$SPINNAKER_SDK_DIR" ] || { echo "Directory not found: $SPINNAKER_SDK_DIR"; exit 1; }
PLATFORM=(--platform manylinux2014_aarch64 --platform manylinux_2_28_aarch64
          --platform manylinux_2_31_aarch64 --platform linux_aarch64)

command -v uv >/dev/null || { echo "uv is missing (https://docs.astral.sh/uv/)"; exit 1; }
[ -d "$CORE" ] || { echo "enaible2-core not found: $CORE (set ENAIBLE2_CORE)"; exit 1; }

# pip for `pip download`/`pip wheel`: PYTHON if given, otherwise a throwaway CPython 3.10
# venv from uv, so the build host needs neither a system pip nor a system Python 3.10.
if [ -z "${PYTHON:-}" ]; then
    PIP_ENV="$(mktemp -d)"
    trap 'rm -rf "$PIP_ENV"' EXIT
    uv venv --quiet --seed --python 3.10 "$PIP_ENV"
    PYTHON="$PIP_ENV/bin/python"
fi
"$PYTHON" -m pip --version >/dev/null || { echo "$PYTHON has no pip"; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/wheelhouse" "$OUT/spinnaker" "$OUT/deploy" "$OUT/python" "$OUT/pyspin38"

echo "== Building wheels: enaible2-core and enaible2-gui"
uv build --wheel --out-dir "$OUT/wheelhouse" "$CORE"
uv build --wheel --out-dir "$OUT/wheelhouse" "$HERE"

echo "== Downloading dependencies for aarch64/cp310 (binary wheels only)"
# Pins from uv.lock; enaible2-core comes from the local wheel, not from PyPI.
uv export --frozen --no-dev --no-hashes --no-emit-project \
    --no-emit-package enaible2-core --no-emit-package jetson-gpio \
    --extra jetson -o "$OUT/requirements.txt" --project "$HERE"
"$PYTHON" -m pip download --only-binary=:all: "${PLATFORM[@]}" \
    --python-version 3.10 --implementation cp --abi cp310 --abi abi3 --abi none \
    -r "$OUT/requirements.txt" -d "$OUT/wheelhouse"
# Jetson.GPIO ships only as sdist → build its pure-Python wheel here (pinned by uv.lock).
GPIO_VERSION="$(awk '/^name = "jetson-gpio"/{getline; gsub(/[^0-9.]/,""); print; exit}' "$HERE/uv.lock")"
"$PYTHON" -m pip wheel --no-deps -w "$OUT/wheelhouse" "Jetson.GPIO==${GPIO_VERSION}"

echo "== Spinnaker (optional, provided by the user)"
if [ -n "$SPINNAKER_WHEEL" ]; then
    cp "$SPINNAKER_WHEEL" "$OUT/wheelhouse/"
else
    echo "SPINNAKER_WHEEL not set: no PySpin in the bundle"
fi
if [ -n "$SPINNAKER_SDK_DIR" ]; then
    cp "$SPINNAKER_SDK_DIR"/spinnaker-*-arm64-pkg.*.tar.gz "$OUT/spinnaker/"
else
    echo "SPINNAKER_SDK_DIR not set: install the Spinnaker SDK on the Jetson yourself"
fi

echo "== CPython 3.10 aarch64 (for Jetsons without a system Python 3.10, e.g. JetPack 5)"
uv python install --quiet --no-bin --install-dir "$OUT/python" cpython-3.10-linux-aarch64-gnu
# uv adds a link without patch version next to it; install.sh uses the directory itself.
find "$OUT/python" -mindepth 1 -maxdepth 1 -type l -delete
find "$OUT/python" -mindepth 1 -maxdepth 1 -name '.*' -exec rm -rf {} +
ls "$OUT/python"/cpython-3.10.*-linux-aarch64-gnu/bin/python3.10 >/dev/null

if [ -n "$SPINNAKER_WHEEL_CP38" ]; then
    echo "== Camera bridge for JetPack 5: PySpin cp38 + numpy"
    cp "$SPINNAKER_WHEEL_CP38" "$OUT/pyspin38/"
    "$PYTHON" -m pip download --only-binary=:all: "${PLATFORM[@]}" \
        --python-version 3.8 --implementation cp --abi cp38 --abi abi3 --abi none \
        --no-deps -d "$OUT/pyspin38" "numpy==1.24.4"
fi

echo "== Deploy files"
# Versioned files only: leftovers (backups, drafts) do not belong in the bundle. A source
# archive has no git index and no leftovers, so there the patterns are enough.
(
    cd "$HERE"
    patterns=('deploy/*.sh' 'deploy/*.service' 'deploy/*.rules' 'deploy/*.pkla' 'deploy/*.py')
    mapfile -d '' -t files < <(git ls-files -z -- "${patterns[@]}" 2>/dev/null || true)
    if [ "${#files[@]}" -eq 0 ]; then
        # shellcheck disable=SC2206  # the patterns are meant to expand
        files=(${patterns[@]})
    fi
    cp -t "$OUT/deploy/" "${files[@]}"
)
uv run --project "$HERE" python -m enaible2_gui.export_config --output-dir "$OUT/deploy"
sums=(wheelhouse spinnaker deploy python pyspin38)
if [ -n "$RELEASE_JSON" ]; then
    cp "$RELEASE_JSON" "$OUT/RELEASE.json"
    sums+=(RELEASE.json)
fi

(cd "$OUT" && find "${sums[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "Done: $OUT ($(ls "$OUT/wheelhouse" | wc -l) wheels)"
