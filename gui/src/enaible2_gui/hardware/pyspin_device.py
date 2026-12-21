"""FLIR camera over PySpin, in-process or as a bridge process under CPython 3.8.

On JetPack 5 PySpin only exists for CPython 3.8, so this module must stay 3.8
compatible and import only the standard library, numpy and PySpin. Bridge protocol:
one JSON request line, one JSON answer line; a successful grab is followed by the raw
RGB frame bytes.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """The camera cannot deliver frames (not found, unplugged, timeout)."""


class IncompleteFrameError(CameraError):
    """One corrupt frame (USB glitch); skipped, not a connection loss."""


class PySpinDevice:
    """Continuous acquisition with newest-only buffers and fixed exposure, gain and white
    balance. Frames are debayered by Spinnaker and returned as RGB.
    """

    def __init__(self, serial: str = "", pixel_format: str = "BayerRG8") -> None:
        import PySpin

        self._PySpin = PySpin
        self._serial = serial.strip()
        self._pixel_format = pixel_format
        self._system: Any = None
        self._cam_list: Any = None
        self._cam: Any = None
        self._processor: Any = None
        self._acquiring = False

    def open(self, exposure_us: float, gain: float, fps: float) -> None:
        PySpin = self._PySpin
        try:
            self._system = PySpin.System.GetInstance()
            self._cam_list = self._system.GetCameras()
            if self._cam_list.GetSize() == 0:
                raise CameraError("No FLIR camera found")
            if self._serial:
                self._cam = self._cam_list.GetBySerial(self._serial)
                if self._cam is None or not self._cam.IsValid():
                    raise CameraError(f"Camera with serial number {self._serial} not found")
            else:
                self._cam = self._cam_list.GetByIndex(0)
            self._cam.Init()
            self._configure(exposure_us, gain, fps)
            self._processor = PySpin.ImageProcessor()
            try:
                self._processor.SetColorProcessing(PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
            except Exception:
                log.debug("Cannot set the color processing algorithm", exc_info=True)
            self._cam.BeginAcquisition()
            self._acquiring = True
        except CameraError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise CameraError(f"Camera initialization failed: {exc}") from exc

    def _set_enum(self, name: str, entry: str, nodemap: Any = None) -> None:
        PySpin = self._PySpin
        nm = nodemap if nodemap is not None else self._cam.GetNodeMap()
        node = PySpin.CEnumerationPtr(nm.GetNode(name))
        if not PySpin.IsWritable(node):
            log.warning("Camera node %s is not writable", name)
            return
        entry_node = node.GetEntryByName(entry)
        if entry_node is None or not PySpin.IsReadable(entry_node):
            log.warning("Camera node %s: entry %s not available", name, entry)
            return
        node.SetIntValue(entry_node.GetValue())

    def _configure(self, exposure_us: float, gain: float, fps: float) -> None:
        PySpin = self._PySpin
        cam = self._cam
        self._set_enum("StreamBufferHandlingMode", "NewestOnly", cam.GetTLStreamNodeMap())
        try:
            self._set_enum("PixelFormat", self._pixel_format)
        except Exception:
            log.warning("Cannot set PixelFormat %s; using the default format", self._pixel_format)
        cam.ExposureAuto.SetValue(PySpin.ExposureAuto_Off)
        exposure = min(max(exposure_us, cam.ExposureTime.GetMin()), cam.ExposureTime.GetMax())
        cam.ExposureTime.SetValue(exposure)
        cam.GainAuto.SetValue(PySpin.GainAuto_Off)
        cam.Gain.SetValue(min(max(gain, cam.Gain.GetMin()), cam.Gain.GetMax()))
        try:
            cam.BalanceWhiteAuto.SetValue(PySpin.BalanceWhiteAuto_Off)
        except Exception as exc:
            raise CameraError(f"Cannot switch off auto white balance: {exc}") from exc
        try:
            cam.AcquisitionFrameRateEnable.SetValue(True)
            cam.AcquisitionFrameRate.SetValue(fps)
        except Exception:
            # Not fatal here (no video is recorded); the grab timeout still applies.
            log.warning("Cannot set frame rate %.1f", fps, exc_info=True)
        cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
        log.info(
            "Camera configured: exposure=%.1f us, gain=%.2f dB",
            float(cam.ExposureTime.GetValue()),
            float(cam.Gain.GetValue()),
        )

    def grab(self, timeout_ms: int) -> np.ndarray:
        PySpin = self._PySpin
        if self._cam is None:
            raise CameraError("Camera not open")
        try:
            image = self._cam.GetNextImage(timeout_ms)
        except PySpin.SpinnakerException as exc:
            raise CameraError(f"GetNextImage failed: {exc}") from exc
        try:
            if image.IsIncomplete():
                raise IncompleteFrameError(f"Incomplete image (status {image.GetImageStatus()})")
            converted = self._processor.Convert(image, PySpin.PixelFormat_RGB8)
            arr = np.array(converted.GetNDArray(), copy=True)
        except PySpin.SpinnakerException as exc:
            raise IncompleteFrameError(f"Conversion failed: {exc}") from exc
        finally:
            with contextlib.suppress(Exception):
                image.Release()
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        return arr

    def close(self) -> None:
        """Teardown in Spinnaker's mandatory order; never raises."""
        cam, self._cam = self._cam, None
        if cam is not None:
            if self._acquiring:
                with contextlib.suppress(Exception):
                    cam.EndAcquisition()
                self._acquiring = False
            with contextlib.suppress(Exception):
                cam.DeInit()
            del cam
        if self._cam_list is not None:
            with contextlib.suppress(Exception):
                self._cam_list.Clear()
            self._cam_list = None
        if self._system is not None:
            with contextlib.suppress(Exception):
                self._system.ReleaseInstance()
            self._system = None

    def describe(self) -> dict:
        info = {}  # type: dict
        try:
            PySpin = self._PySpin
            nodemap = self._cam.GetTLDeviceNodeMap()
            for key, node_name in (("model", "DeviceModelName"), ("serial", "DeviceSerialNumber")):
                node = PySpin.CStringPtr(nodemap.GetNode(node_name))
                if PySpin.IsReadable(node):
                    info[key] = node.GetValue()
            info["exposure_us"] = float(self._cam.ExposureTime.GetValue())
            info["gain_db"] = float(self._cam.Gain.GetValue())
        except Exception:
            log.debug("describe() incomplete", exc_info=True)
        return info


def serve(stdin: Any, stdout: Any) -> None:
    """Answer requests until ``quit`` or end of input. One device, one request at a time."""
    device = None  # type: Any

    def reply(message: dict, payload: bytes = b"") -> None:
        stdout.write(json.dumps(message).encode("utf-8") + b"\n")
        if payload:
            stdout.write(payload)
        stdout.flush()

    for raw in iter(stdin.readline, b""):
        try:
            request = json.loads(raw.decode("utf-8"))
            op = request.get("op")
        except ValueError:
            reply({"ok": False, "error": "unreadable request", "incomplete": False})
            continue
        try:
            if op == "open":
                if device is not None:
                    device.close()
                device = PySpinDevice(request.get("serial", ""), request.get("pixel_format", "BayerRG8"))
                device.open(float(request["exposure_us"]), float(request["gain"]), float(request["fps"]))
                reply({"ok": True, "describe": device.describe()})
            elif op == "grab":
                if device is None:
                    raise CameraError("Camera not open")
                frame = np.ascontiguousarray(device.grab(int(request["timeout_ms"])), dtype=np.uint8)
                reply({"ok": True, "shape": list(frame.shape), "nbytes": int(frame.nbytes)}, frame.tobytes())
            elif op == "close":
                if device is not None:
                    device.close()
                device = None
                reply({"ok": True})
            elif op == "quit":
                break
            else:
                reply({"ok": False, "error": f"unknown command {op!r}", "incomplete": False})
        except IncompleteFrameError as exc:
            reply({"ok": False, "error": str(exc), "incomplete": True})
        except Exception as exc:
            reply({"ok": False, "error": str(exc) or type(exc).__name__, "incomplete": False})
    if device is not None:
        device.close()


def main() -> None:
    # The protocol owns the original stdout; fd 1 goes to stderr so that nothing the
    # SDK or a stray print writes can corrupt a frame.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    logging.basicConfig(
        stream=sys.stderr,
        level=os.environ.get("BPS_BRIDGE_LOG_LEVEL", "INFO"),
        format="%(levelname)s %(message)s",
    )
    serve(sys.stdin.buffer, protocol)


if __name__ == "__main__":
    main()
