"""Camera abstraction: FLIR via PySpin on the station, a dummy camera elsewhere.

Frames are RGB throughout. Only `CameraWorker` calls open, grab and close.
"""

from __future__ import annotations

import json
import logging
import os
import random
import select
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .pyspin_device import CameraError, IncompleteFrameError

__all__ = [
    "BridgeCamera",
    "CameraBase",
    "CameraError",
    "CameraParams",
    "DummyCamera",
    "IncompleteFrameError",
    "PySpinCamera",
    "UnavailableCamera",
    "create_camera",
]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraParams:
    """What ``StationConfig.camera`` sets on the device."""

    exposure_us: float = 700.0
    gain: float = 0.0
    fps: float = 30.0
    grab_timeout_ms: int = 1000

    @classmethod
    def from_station(cls, camera: Any) -> CameraParams:
        return cls(
            exposure_us=float(camera.exposure_us),
            gain=float(camera.gain),
            fps=float(camera.fps),
            grab_timeout_ms=int(camera.grab_timeout_ms),
        )


class CameraBase(ABC):
    """A continuously streaming camera."""

    kind: str = "base"
    self_interrupting: bool = False
    """``True``: a hung driver call ends by itself (bridge process killed, pure Python).
    ``False``: it may block forever inside the driver (PySpin in this process)."""

    @abstractmethod
    def open(self, params: CameraParams) -> None:
        """Connect, configure and start streaming. Raises ``CameraError``."""

    @abstractmethod
    def grab(self, timeout_ms: int) -> np.ndarray:
        """One RGB frame (HxWx3 uint8). Raises ``CameraError``/``IncompleteFrameError``."""

    @abstractmethod
    def close(self) -> None:
        """Full teardown. Idempotent, never raises."""

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind}


_H, _W = 768, 1024


def default_dummy_image_dir() -> Path | None:
    """``production-inference/data/real_bag_images`` next to this repo, if present."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "production-inference" / "data" / "real_bag_images"
        if candidate.is_dir():
            return candidate
    return None


class DummyCamera(CameraBase):
    """Development camera: an empty plate, or a bag while "present" (from an image folder,
    or a dark rectangle). `fail_next_open` and `unplug` exercise the reconnect path.
    """

    kind = "dummy"
    self_interrupting = True

    def __init__(self, image_dir: str | Path | None = None, *, max_images: int = 200) -> None:
        folder = Path(image_dir) if image_dir else default_dummy_image_dir()
        self._paths: list[Path] = []
        if folder is not None and folder.is_dir():
            self._paths = sorted(
                p for pattern in ("*.png", "*.jpg", "*/*.png", "*/*.jpg") for p in folder.glob(pattern)
            )[:max_images]
        self._lock = threading.Lock()
        self._present = False
        self._bag: np.ndarray | None = None
        self._params = CameraParams()
        self._last_grab = 0.0
        self._open = False
        self._rng = np.random.default_rng()
        self._plate = self._build_plate()
        self.unplugged = False
        self.fail_next_open = 0

    def _build_plate(self) -> np.ndarray:
        img = np.full((_H, _W, 3), 40, dtype=np.uint8)
        img[_H // 6 : _H * 5 // 6, _W // 6 : _W * 5 // 6] = 215
        return img

    def _load_bag(self) -> np.ndarray:
        if self._paths:
            from PIL import Image

            path = random.choice(self._paths)
            try:
                with Image.open(path) as image:
                    return np.asarray(image.convert("RGB"))
            except Exception:
                log.warning("Dummy image %s is not readable", path, exc_info=True)
        img = self._plate.copy()
        img[_H // 3 : _H * 2 // 3, _W // 3 : _W * 2 // 3] = 90
        return img

    def set_object_present(self, present: bool) -> None:
        with self._lock:
            if present and not self._present:
                self._bag = None  # a new bag each time one is placed
            self._present = present

    def open(self, params: CameraParams) -> None:
        if self.fail_next_open > 0:
            self.fail_next_open -= 1
            raise CameraError("Dummy: open failed (simulated)")
        if self.unplugged:
            raise CameraError("Dummy: no camera connected (simulated)")
        self._params = params
        self._last_grab = time.monotonic()
        self._open = True

    def grab(self, timeout_ms: int) -> np.ndarray:
        if not self._open or self.unplugged:
            raise CameraError("Dummy: camera disconnected (simulated)")
        period = 1.0 / max(self._params.fps, 1.0)
        wait = self._last_grab + period - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_grab = time.monotonic()
        with self._lock:
            present = self._present
            if present and self._bag is None:
                self._bag = self._load_bag()
            bag = self._bag
        if present and bag is not None:
            return bag
        noise = self._rng.integers(-6, 7, size=(1, 1, 3), dtype=np.int16)
        return np.clip(self._plate.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def close(self) -> None:
        self._open = False

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "model": "DummyCamera",
            "images": len(self._paths),
            "fps": self._params.fps,
        }


class PySpinCamera(CameraBase):
    """FLIR camera over PySpin in this process (``pyspin_device.PySpinDevice``)."""

    kind = "pyspin"

    def __init__(self, serial: str = "", pixel_format: str = "BayerRG8") -> None:
        from .pyspin_device import PySpinDevice

        self._device = PySpinDevice(serial=serial, pixel_format=pixel_format)

    def open(self, params: CameraParams) -> None:
        self._device.open(params.exposure_us, params.gain, params.fps)

    def grab(self, timeout_ms: int) -> np.ndarray:
        return self._device.grab(timeout_ms)

    def close(self) -> None:
        self._device.close()

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, **self._device.describe()}


BRIDGE_SCRIPT = Path(__file__).with_name("pyspin_device.py")
# Opening enumerates USB and configures the camera; a frame is ~9 MB through the pipe.
BRIDGE_OPEN_TIMEOUT_S = 30.0
BRIDGE_GRAB_MARGIN_S = 5.0
BRIDGE_QUIT_TIMEOUT_S = 3.0


def default_bridge_site() -> Path:
    """``<prefix>/pyspin38`` next to the GUI's venv (``install.sh`` unpacks it there)."""
    return Path(sys.prefix).resolve().parent / "pyspin38"


class BridgeCamera(CameraBase):
    """FLIR camera in a python3.8 bridge process. Every `open` starts a fresh process, so a
    hung SDK call is killed and the worker reconnects.
    """

    kind = "pyspin-bridge"
    self_interrupting = True  # a hung bridge is killed after its timeout (_call)

    def __init__(
        self,
        python: str,
        site_dir: str | Path,
        *,
        serial: str = "",
        pixel_format: str = "BayerRG8",
        script: str | Path = BRIDGE_SCRIPT,
        open_timeout_s: float = BRIDGE_OPEN_TIMEOUT_S,
    ) -> None:
        self._python = python
        self._site_dir = str(site_dir)
        self._serial = serial
        self._pixel_format = pixel_format
        self._script = str(script)
        self._open_timeout_s = open_timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._buffer = b""
        self._info: dict[str, Any] = {}

    # -- process
    def _start(self) -> subprocess.Popen[bytes]:
        env = dict(os.environ)
        # Only the bridge's own packages: never the GUI venv's cp310 wheels.
        env["PYTHONPATH"] = self._site_dir
        env["PYTHONNOUSERSITE"] = "1"
        env.pop("PYTHONHOME", None)
        try:
            proc = subprocess.Popen(
                [self._python, "-u", "-s", self._script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                close_fds=True,
            )
        except OSError as exc:
            raise CameraError(f"Camera bridge cannot start ({self._python}): {exc}") from exc
        threading.Thread(
            target=self._pump_stderr, args=(proc,), name="camera-bridge-log", daemon=True
        ).start()
        self._buffer = b""
        return proc

    @staticmethod
    def _pump_stderr(proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        for line in iter(proc.stderr.readline, b""):
            text = line.decode("utf-8", "replace").rstrip()
            if text:
                log.info("Camera bridge: %s", text)

    def _read_exact(self, n: int, deadline: float) -> bytes:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        fd = proc.stdout.fileno()
        chunks = [self._buffer[:n]]
        got = len(chunks[0])
        self._buffer = self._buffer[n:]
        while got < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError
            chunk = os.read(fd, min(n - got, 1 << 20))
            if not chunk:
                raise EOFError
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def _read_line(self, deadline: float) -> bytes:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        fd = proc.stdout.fileno()
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line

    def _call(self, request: dict[str, Any], timeout_s: float) -> tuple[dict[str, Any], bytes]:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise CameraError("Camera bridge is not running")
        deadline = time.monotonic() + timeout_s
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
            proc.stdin.flush()
            answer = json.loads(self._read_line(deadline).decode("utf-8"))
            payload = self._read_exact(int(answer.get("nbytes", 0)), deadline) if answer.get("ok") else b""
        except TimeoutError:
            self._kill()
            raise CameraError(
                f"Camera bridge not responding ({request.get('op')}, {timeout_s:.0f} s)"
            ) from None
        except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
            code = proc.poll()
            self._kill()
            raise CameraError(f"Camera bridge exited (code {code}): {exc or type(exc).__name__}") from None
        if not answer.get("ok"):
            error = str(answer.get("error", "unknown error"))
            raise IncompleteFrameError(error) if answer.get("incomplete") else CameraError(error)
        return answer, payload

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(timeout=BRIDGE_QUIT_TIMEOUT_S)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    # -- CameraBase
    def open(self, params: CameraParams) -> None:
        self.close()
        self._proc = self._start()
        answer, _ = self._call(
            {
                "op": "open",
                "serial": self._serial,
                "pixel_format": self._pixel_format,
                "exposure_us": params.exposure_us,
                "gain": params.gain,
                "fps": params.fps,
            },
            self._open_timeout_s,
        )
        self._info = dict(answer.get("describe") or {})

    def grab(self, timeout_ms: int) -> np.ndarray:
        answer, payload = self._call(
            {"op": "grab", "timeout_ms": int(timeout_ms)}, timeout_ms / 1000 + BRIDGE_GRAB_MARGIN_S
        )
        shape = tuple(int(v) for v in answer["shape"])
        return np.frombuffer(payload, dtype=np.uint8).reshape(shape)

    def close(self) -> None:
        """Ends the bridge process (SDK teardown first, then kill). Never raises."""
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                self._call({"op": "close"}, BRIDGE_QUIT_TIMEOUT_S)
                assert proc.stdin is not None
                proc.stdin.write(b'{"op": "quit"}\n')
                proc.stdin.flush()
                proc.wait(timeout=BRIDGE_QUIT_TIMEOUT_S)
            except Exception:
                pass
        self._kill()

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "python": self._python, **self._info}


class UnavailableCamera(CameraBase):
    """Stands in when the camera stack is missing; every ``open`` fails with the reason."""

    kind = "pyspin"
    self_interrupting = True

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def open(self, params: CameraParams) -> None:
        raise CameraError(self.reason)

    def grab(self, timeout_ms: int) -> np.ndarray:
        raise CameraError(self.reason)

    def close(self) -> None:
        pass


def pyspin_importable() -> tuple[bool, str]:
    try:
        import PySpin  # noqa: F401
    except ImportError as exc:
        # A missing libSpinnaker.so.N also lands here: binding installed, SDK not.
        return False, str(exc)
    return True, ""


def _pyspin_camera_count() -> int:
    try:
        import PySpin

        system = PySpin.System.GetInstance()
        cams = system.GetCameras()
        n = int(cams.GetSize())
        cams.Clear()
        system.ReleaseInstance()
        return n
    except Exception:
        log.exception("PySpin camera probe failed")
        return 0


def bridge_available(python: str, site_dir: str | Path) -> tuple[bool, str]:
    """The bridge can run: the interpreter exists and the unpacked cp38 PySpin is there."""
    if not os.access(python, os.X_OK):
        return False, f"{python} is missing"
    site = Path(site_dir)
    if not (site / "PySpin.py").is_file() and not (site / "PySpin").is_dir():
        return False, f"PySpin for the bridge is missing in {site}"
    return True, ""


def create_camera(
    backend: str,
    *,
    serial: str = "",
    pixel_format: str = "BayerRG8",
    dummy_image_dir: str = "",
    bridge_python: str = "/usr/bin/python3.8",
    bridge_site_dir: str = "",
) -> CameraBase:
    """Pick the camera implementation.

    `auto`: PySpin in-process if it imports, the python3.8 bridge on a Jetson where it does
    not, the dummy camera on other machines. On a Jetson a missing SDK is a camera fault,
    never a dummy, so no inspection runs on fake images.
    """
    import platform

    site_dir = bridge_site_dir or str(default_bridge_site())
    kind = backend
    if kind == "auto":
        ok, why = pyspin_importable()
        on_jetson = platform.machine() == "aarch64"
        bridge_ok, bridge_why = (
            bridge_available(bridge_python, site_dir) if on_jetson and not ok else (False, "")
        )
        if ok and (on_jetson or _pyspin_camera_count() > 0):
            kind = "pyspin"
        elif bridge_ok:
            log.info("PySpin not importable here (%s); using the camera bridge (%s)", why, bridge_python)
            kind = "bridge"
        elif on_jetson:
            why = f"{why}; bridge: {bridge_why}" if bridge_why else why
            log.error("PySpin not importable (%s); install the Spinnaker SDK and spinnaker-python", why)
            return UnavailableCamera(f"PySpin not available: {why}")
        else:
            kind = "dummy"
            log.warning("No FLIR camera/PySpin (%s); using the dummy camera", why or "0 cameras")
    if kind == "pyspin":
        try:
            return PySpinCamera(serial=serial, pixel_format=pixel_format)
        except ImportError as exc:
            return UnavailableCamera(f"PySpin not available: {exc}")
    if kind == "bridge":
        return BridgeCamera(bridge_python, site_dir, serial=serial, pixel_format=pixel_format)
    return DummyCamera(dummy_image_dir or None)
