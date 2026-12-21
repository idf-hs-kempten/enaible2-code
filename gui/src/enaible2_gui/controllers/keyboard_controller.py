"""On-screen keyboard: decides whether the Qt Virtual Keyboard is enabled."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import shiboken6
from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtGui import QGuiApplication, QSinglePointEvent, QTouchEvent
from PySide6.QtQuick import QQuickItem, QQuickWindow

from ..config import AppConfig
from ..qt.meta import Property, Slot


def has_physical_keyboard() -> bool:
    """Whether a hardware keyboard is attached (Linux: /proc/bus/input/devices).

    Other platforms are assumed to have one.
    """
    devices = Path("/proc/bus/input/devices")
    if not devices.exists():
        return True
    try:
        text = devices.read_text(errors="ignore")
    except OSError:
        return True
    return any("Handlers=" in block and "kbd" in block for block in text.split("\n\n"))


def resolve_keyboard_enabled(config: AppConfig) -> bool:
    """Whether the on-screen keyboard is enabled, decided once at startup."""
    mode = config.virtual_keyboard
    if mode == "always":
        return True
    if mode == "never":
        return False
    # A kiosk needs touch input even when a service keyboard is connected or
    # Linux reports a power-button/input device with a kbd handler.
    return config.fullscreen or not has_physical_keyboard()


class KeyboardController(QObject):
    def __init__(self, config: AppConfig, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._enabled = resolve_keyboard_enabled(config)
        self._docks: dict[int, QQuickItem] = {}
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._dismiss)

    @staticmethod
    def _editable(item) -> bool:
        return (
            isinstance(item, QQuickItem)
            and bool(item.flags() & QQuickItem.Flag.ItemAcceptsInputMethod)
            and item.isEnabled()
            and item.isVisible()
            and not item.property("readOnly")
        )

    @Slot(QObject)
    def showFor(self, field: QObject) -> None:
        # The receiving QML field owns opening; never infer it from an earlier
        # pointer position or the platform's potentially delayed focusObject.
        if self._enabled and self._editable(field) and cast(QQuickItem, field).hasActiveFocus():
            self._hide_timer.stop()
            QGuiApplication.inputMethod().show()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not isinstance(watched, QQuickWindow) or event.type() not in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
            QEvent.Type.TouchBegin,
        ):
            return False
        self._hide_timer.stop()
        pointer = cast(QSinglePointEvent, event) if event.type() != QEvent.Type.TouchBegin else None
        point = cast(QTouchEvent, event).points()[0].position() if pointer is None else pointer.position()
        dock = self._dock_of(watched)
        if dock and dock.isVisible() and dock.contains(dock.mapFromScene(point)):
            return False

        def contains_input(item):
            if not item.isVisible() or not item.isEnabled():
                return False
            contains = item.contains(item.mapFromScene(point))
            if item.clip() and not contains:
                return False
            return (contains and (self._editable(item) or item.property("keepKeyboardOpen") is True)) or any(
                contains_input(child) for child in item.childItems()
            )

        # Submit buttons can retain the current input's focus and keyboard.
        # Other outside presses dismiss; field-local handlers open the keyboard.
        if not contains_input(watched.contentItem()):
            self._hide_timer.start(0)
        return False

    def _dock_of(self, window: QQuickWindow) -> QQuickItem | None:
        """The keyboard dock, looked up once per window (a recursive search per press)."""
        dock = self._docks.get(id(window))
        if dock is None or not shiboken6.isValid(dock):
            dock = window.findChild(QQuickItem, "virtualKeyboardDock")
            if dock is not None:
                self._docks[id(window)] = dock
        return dock

    def _dismiss(self) -> None:
        window = QGuiApplication.focusWindow()
        field = window.activeFocusItem() if isinstance(window, QQuickWindow) else None
        if field is not None and self._editable(field):
            field.setFocus(False)
        QGuiApplication.inputMethod().hide()

    @Property(bool, constant=True)
    def enabled(self) -> bool:
        return self._enabled
