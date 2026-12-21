"""Application bootstrap: logging, station services, controllers, QML.

Exit codes: 0 normal quit, 1 smoke run with QML errors, 2 startup error in the smoke
run, 3 camera driver hung.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import sys
from pathlib import Path

from PySide6.QtCore import Q_ARG, QMetaObject, QThreadPool, QTimer, QUrl
from PySide6.QtGui import QFont, QGuiApplication, QIcon
from PySide6.QtQml import QQmlApplicationEngine

from .backend.services import SqliteRepository, open_catalog
from .config import AppConfig, load_app_config
from .controllers import (
    AppController,
    CaptureController,
    CatalogController,
    HomeController,
    KeyboardController,
    ModelsController,
    PartImagesController,
    StatusController,
    SystemController,
    TrainingController,
)
from .controllers.app_controller import EmergencyController, read_release_version
from .controllers.home_controller import make_runner_factory
from .controllers.notice_controller import NoticeController
from .core.catalog_mirror import CatalogMirror, MirrorStatus, PreparedRestore
from .fonts import register_fonts
from .logging_setup import add_fault_handler, install_exception_hooks, setup_logging
from .qt.camera_image import CameraImageProvider
from .qt.dispatch import init_dispatcher, post
from .services import Station

UI_DIR = Path(__file__).parent / "ui"
MAIN_QML = UI_DIR / "Main.qml"
EMERGENCY_QML = UI_DIR / "Emergency.qml"
APP_ICON = UI_DIR / "assets" / "app-icon.svg"

SMOKE_PAGES: list[tuple[str, dict[str, object]]] = [
    ("pages/SettingsPage.qml", {}),
    ("pages/NewPartWizard.qml", {}),
    ("pages/NewPartWizard.qml", {"addPartId": 0}),  # add images to class 0
    ("pages/NewBagWizard.qml", {}),
]

log = logging.getLogger("enaible2_gui")


def sd_notify(message: str) -> None:
    """Minimal systemd notify (READY=1, WATCHDOG=1); no-op outside systemd."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr or sys.platform == "win32":  # Windows: no AF_UNIX in the socket module
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.connect(addr)
            sock.sendall(message.encode())
    except OSError:
        pass


def build_station(config: AppConfig) -> Station:
    if config.backend == "fake":
        from enaible2_core.station.config import StationConfig

        from .client.fake_server import FakeStation

        fake = FakeStation(
            latency_s=0.0 if config.smoke else 0.4,
            config=StationConfig.load(config.station_config_file)
            if config.station_config_file
            else config.station,
        )
        fake.auto_activate = True  # like production-inference after a training run
        log.warning("Fake backend active - no real inspection")
        return Station(config, transport=fake.transport, fake=fake)
    return Station(config)


def start_watchdog_ping() -> QTimer | None:
    """``WATCHDOG=1`` from the Qt event loop: a hung loop lets systemd restart the GUI."""
    watchdog_usec = int(os.environ.get("WATCHDOG_USEC", "0") or 0)
    if not watchdog_usec:
        return None
    ping = QTimer()
    ping.timeout.connect(lambda: sd_notify("WATCHDOG=1"))
    ping.start(max(1000, watchdog_usec // 2000))
    return ping


def run_emergency(app: QGuiApplication, config: AppConfig, detail: str) -> int:
    """Show the emergency screen with an orange light instead of exiting into a restart loop."""
    from .hardware.gpio import create_gpio, install_safety_hooks

    log.critical("Emergency screen: %s", detail)
    if config.smoke:
        print(f"Startup failed: {detail}", file=sys.stderr)
        return 2
    gpio = create_gpio(config.gpio)
    install_safety_hooks(gpio)
    gpio.all_off()

    def lamp() -> None:
        gpio.set("orange", True)
        gpio.retry_failed()

    lamp()
    lamp_timer = QTimer()
    lamp_timer.timeout.connect(lamp)
    lamp_timer.start(1000)
    emergency = EmergencyController(detail)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("emergency", emergency)
    engine.load(QUrl.fromLocalFile(str(EMERGENCY_QML)))
    if not engine.rootObjects():
        # Keep running anyway: an orange light without a window beats a dark traffic light.
        log.critical("Emergency screen failed to load as well")
    ping = start_watchdog_ping()
    sd_notify("READY=1")
    try:
        return app.exec()
    finally:
        lamp_timer.stop()
        if ping is not None:
            ping.stop()
        del engine
        gpio.cleanup()


def run(argv: list[str] | None = None) -> int:
    config, config_warnings = load_app_config()
    if config.smoke and not config.state_dir:
        # The smoke run visits the re-teach wizard (which deletes captures and marks the
        # part locally); keep that away from a real catalog.
        import atexit
        import shutil
        import tempfile

        config.state_dir = tempfile.mkdtemp(prefix="enaible2-gui-smoke-")
        atexit.register(shutil.rmtree, config.state_dir, ignore_errors=True)
    setup_logging(config.log_dir, config.log_level)
    install_exception_hooks()
    log.info("Starting enaible2-gui, configuration: %s", config.describe())
    for text in config_warnings:
        log.error("Configuration: %s", text)
    argv = list(sys.argv if argv is None else argv)

    os.environ["QT_IM_MODULE"] = "qtvirtualkeyboard"
    os.environ["QT_VIRTUALKEYBOARD_DESKTOP_DISABLE"] = "1"
    os.environ.setdefault("QT_VIRTUALKEYBOARD_STYLE", "bpslight")

    app = QGuiApplication(argv)
    init_dispatcher()
    register_fonts()
    app.setFont(QFont("Inter"))
    app.setApplicationName("enaible2-gui")
    app.setOrganizationName("enaible2")
    app.setWindowIcon(QIcon(str(APP_ICON)))

    # SIGTERM (systemd stop) / SIGINT: quit the event loop cleanly. The GPIO safety
    # handlers installed later switch all outputs off first and chain to these.
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    wake = QTimer()
    wake.start(250)  # lets Python run signal handlers while Qt's loop runs
    wake.timeout.connect(lambda: None)

    station: Station | None = None
    try:
        return _run_ui(app, config, config_warnings)
    except _StartupError as exc:
        station = exc.station
        detail = exc.detail
    except Exception as exc:
        log.exception("Startup failed")
        detail = f"{type(exc).__name__}: {exc}"
    if station is not None:
        try:
            station.stop()
        except Exception:
            log.exception("Station services not stopped after the startup error")
    return run_emergency(app, config, detail)


class _StartupError(Exception):
    def __init__(self, detail: str, station: Station | None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.station = station


def _run_ui(app: QGuiApplication, config: AppConfig, config_warnings: list[str]) -> int:
    station: Station | None = None
    try:
        station = build_station(config)
        repository = open_catalog(
            config.db_file, catalog_dir=config.data_dir, restore_from_mirror=config.backup.mirror
        )
    except Exception as exc:
        log.exception("Startup failed")
        raise _StartupError(f"{type(exc).__name__}: {exc}", station) from exc
    try:
        return _show_ui(app, config, config_warnings, station, repository)
    except _StartupError:
        raise
    except Exception as exc:
        log.exception("Startup failed")
        raise _StartupError(f"{type(exc).__name__}: {exc}", station) from exc


def start_catalog_mirror(
    config: AppConfig,
    station: Station,
    repository: SqliteRepository,
    app_ctrl: AppController,
    catalog_ctrl: CatalogController,
    status_ctrl: StatusController,
) -> CatalogMirror | None:
    """Catalog mirror on the workstation: upload after changes and periodically, restore after
    a corrupt catalog. Runs in its own thread; only swapping in the restored file and updating
    the display happen on the GUI thread."""
    if not config.backup.mirror:
        return None

    def on_restore(prepared: PreparedRestore) -> None:
        def apply() -> None:
            if mirror.apply_restore(repository, prepared):
                catalog_ctrl.reload()

        post(apply)

    def on_status(status: MirrorStatus) -> None:
        row = status.overview()
        post(lambda: status_ctrl.set_mirror(row))

    mirror = CatalogMirror(
        repository.path,
        station.client,
        config.state_path,
        debounce_s=config.backup.mirror_debounce_s,
        interval_s=config.backup.mirror_interval_s,
        on_status=on_status,
        on_notice=lambda old, new: post(lambda: app_ctrl.replace_notice(old, new)),
        on_restore=on_restore,
    )
    status_ctrl.set_mirror(mirror.status.overview())
    repository.add_change_listener(mirror.notify_changed)
    station.add_shutdown_hook(mirror.stop)
    mirror.start()
    return mirror


def _show_ui(
    app: QGuiApplication,
    config: AppConfig,
    config_warnings: list[str],
    station: Station,
    repository: SqliteRepository,
) -> int:
    notices = list(config_warnings)
    if repository.notice():
        notices.append(repository.notice())
    app_ctrl = AppController(config, station=station, notices=notices, on_dismiss=repository.clear_notice)

    def delete_captures(class_id: int) -> None:
        station.client.delete_class_captures(class_id)
        station.monitor.refresh(catalog=False, config=False, captures=True)

    catalog_ctrl = CatalogController(repository, station.state, delete_captures=delete_captures)
    home_ctrl = HomeController(
        repository,
        station.state,
        runner_factory=make_runner_factory(station),
        set_lights=station.hardware.lights.light.request,
        startup_grace_s=config.server.startup_grace_s,
        fault_hold_s=config.server.fault_hold_s,
        on_inspection=station.hardware.set_inspecting,
    )
    catalog_ctrl.changed.connect(home_ctrl.refresh)
    # "Shutting down ...": home page switches to poweroff (lights off, no inspection).
    app_ctrl.powerChanged.connect(lambda: home_ctrl.set_powering_off(app_ctrl.is_powering_off()))
    training_ctrl = TrainingController(station, repository)
    capture_ctrl = CaptureController(station, catalog_ctrl)
    status_ctrl = StatusController(station)
    models_ctrl = ModelsController(station)
    system_ctrl = SystemController(station)
    part_images_ctrl = PartImagesController(station, catalog_ctrl)
    keyboard_ctrl = KeyboardController(config)
    notice_ctrl = NoticeController(
        station,
        config.state_path,
        jetson_version=read_release_version(),
        touch_guard=os.environ.get("BPS_TOUCH_GUARD", ""),
    )

    def on_crash(text: str) -> None:
        post(lambda: home_ctrl.report_fault(text))

    add_fault_handler(on_crash)

    def cleanup() -> None:
        log.info("Quitting: outputs off, stopping threads")
        try:
            home_ctrl.shutdown()
            station.hardware.outputs_off()
            capture_ctrl.shutdown()
            QThreadPool.globalInstance().waitForDone(3000)
        except Exception:
            log.exception("Error while quitting")
        finally:
            try:
                station.stop()
            except Exception:
                log.exception("Station services could not be stopped")

    app.aboutToQuit.connect(cleanup)

    engine = QQmlApplicationEngine()
    engine.addImportPath(str(UI_DIR))
    engine.addImageProvider("camera", CameraImageProvider(station.hardware.bus))
    ctx = engine.rootContext()
    for name, obj in (
        ("app", app_ctrl),
        ("home", home_ctrl),
        ("catalog", catalog_ctrl),
        ("training", training_ctrl),
        ("capture", capture_ctrl),
        ("keyboard", keyboard_ctrl),
        ("status", status_ctrl),
        ("models", models_ctrl),
        ("system", system_ctrl),
        ("partImages", part_images_ctrl),
        ("stationNotices", notice_ctrl),
    ):
        ctx.setContextProperty(name, obj)

    warnings: list[str] = []
    engine.warnings.connect(lambda errs: warnings.extend(str(e.toString()) for e in errs))

    station.start()
    start_catalog_mirror(config, station, repository, app_ctrl, catalog_ctrl, status_ctrl)
    engine.load(QUrl.fromLocalFile(str(MAIN_QML)))
    if not engine.rootObjects():
        log.critical("QML failed to load:\n  %s", "\n  ".join(warnings))
        app.aboutToQuit.disconnect(cleanup)
        raise _StartupError(
            "User interface failed to load: " + ("; ".join(warnings[:3]) or "unknown"), station
        )

    root = engine.rootObjects()[0]
    # Only the window's presses matter for dismissing the keyboard; an application-wide
    # filter ran Python for every Qt event (timers, paints) and slowed typing.
    root.installEventFilter(keyboard_ctrl)

    ping = start_watchdog_ping()  # noqa: F841 (keeps the timer alive)
    sd_notify("READY=1")

    if config.smoke:
        pages = list(SMOKE_PAGES)

        def visit() -> None:
            if pages:
                page, props = pages.pop(0)
                url = QUrl.fromLocalFile(str(UI_DIR / page)).toString()
                # The stubs only list a bytes member name; PySide needs a str here.
                QMetaObject.invokeMethod(  # type: ignore[call-overload]
                    root, "smokeVisit", Q_ARG("QVariant", url), Q_ARG("QVariant", props)
                )
                QTimer.singleShot(400, visit)
            else:
                QTimer.singleShot(300, app.quit)

        QTimer.singleShot(800, visit)
        code = app.exec()
        size = f"{root.property('width')}x{root.property('height')}"
        del engine
        if warnings:
            print("QML warnings:", *warnings, sep="\n  ", file=sys.stderr)
            return 1
        print(f"Smoke OK: window {size}, state {home_ctrl.state}, no QML errors.")
        return code

    code = app.exec()
    del engine
    return code


def main() -> None:
    sys.exit(run())
