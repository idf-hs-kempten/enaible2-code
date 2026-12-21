"""``image://camera/live``: the newest camera frame for the live view in QML."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider

from ..hardware.frames import FrameBus


class CameraImageProvider(QQuickImageProvider):
    def __init__(self, bus: FrameBus, max_width: int = 960) -> None:
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._bus = bus
        self._max_width = max_width

    def requestImage(self, id: str, size: QSize, requested: QSize) -> QImage:
        frame = self._bus.latest()
        if frame is None:
            img = QImage(640, 400, QImage.Format.Format_RGB888)
            img.fill(0x0E1116)
            return img
        rgb = frame.rgb
        step = max(1, rgb.shape[1] // self._max_width)
        small = np.ascontiguousarray(rgb[::step, ::step, :3])
        h, w = small.shape[:2]
        img = QImage(small.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        if size is not None:
            size.setWidth(w)
            size.setHeight(h)
        return img
