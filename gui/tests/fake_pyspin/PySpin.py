import os
import sys
import time

import numpy as np

MODES = set(filter(None, os.environ.get("FAKE_PYSPIN", "").split(",")))

ExposureAuto_Off = GainAuto_Off = BalanceWhiteAuto_Off = 0
AcquisitionMode_Continuous = 0
PixelFormat_RGB8 = 1
SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR = 2


class SpinnakerException(Exception):
    pass


class _Value:
    def __init__(self, value=0.0, lo=0.0, hi=1e6):
        self.value, self.lo, self.hi = value, lo, hi

    def SetValue(self, value):
        self.value = value

    def GetValue(self):
        return self.value

    def GetMin(self):
        return self.lo

    def GetMax(self):
        return self.hi


class _Node:
    def __init__(self, value=""):
        self._value = value

    def GetValue(self):
        return self._value

    def GetEntryByName(self, name):
        return _Node(1)

    def SetIntValue(self, value):
        pass


class _NodeMap:
    def GetNode(self, name):
        return _Node({"DeviceModelName": "Fake BFS", "DeviceSerialNumber": "4711"}.get(name, ""))


def CEnumerationPtr(node):
    return node


def CStringPtr(node):
    return node


def IsWritable(node):
    return True


def IsReadable(node):
    return True


class _Image:
    def __init__(self, n, incomplete):
        self.n, self.incomplete = n, incomplete

    def IsIncomplete(self):
        return self.incomplete

    def GetImageStatus(self):
        return 7

    def GetNDArray(self):
        frame = np.zeros((6, 8, 3), dtype=np.uint8)
        frame[..., 0] = self.n % 256
        frame[..., 1] = np.arange(8, dtype=np.uint8)
        return frame

    def Release(self):
        pass


class _Camera:
    def __init__(self):
        self.ExposureTime = _Value(700.0, 10.0, 30000.0)
        self.Gain = _Value(0.0, 0.0, 24.0)
        self.ExposureAuto = self.GainAuto = self.BalanceWhiteAuto = _Value()
        self.AcquisitionFrameRateEnable = self.AcquisitionFrameRate = self.AcquisitionMode = _Value()
        self.frames = 0

    def IsValid(self):
        return True

    def Init(self):
        if "noisy" in MODES:
            print("Spinnaker: Init on stdout, must not disturb the protocol")
            sys.stdout.flush()

    def GetNodeMap(self):
        return _NodeMap()

    GetTLStreamNodeMap = GetTLDeviceNodeMap = GetNodeMap

    def BeginAcquisition(self):
        pass

    def EndAcquisition(self):
        pass

    def DeInit(self):
        pass

    def GetNextImage(self, timeout_ms):
        self.frames += 1
        if "crash" in MODES:
            os._exit(3)
        if "hang" in MODES:
            time.sleep(3600)
        return _Image(self.frames, "incomplete" in MODES and self.frames % 2 == 0)


class _CameraList:
    def __init__(self):
        self.cams = [] if "none" in MODES else [_Camera()]

    def GetSize(self):
        return len(self.cams)

    def GetByIndex(self, i):
        return self.cams[i]

    def GetBySerial(self, serial):
        return self.cams[0] if self.cams and serial == "4711" else None

    def Clear(self):
        self.cams = []


class System:
    @staticmethod
    def GetInstance():
        return System()

    def GetCameras(self):
        return _CameraList()

    def ReleaseInstance(self):
        pass


class ImageProcessor:
    def SetColorProcessing(self, algorithm):
        pass

    def Convert(self, image, pixel_format):
        return image
