import json
from types import SimpleNamespace

import pytest
import shiboken6
from enaible2_core.bundle.manifest import BundleInfo
from enaible2_core.station.api import DiskOut, HealthOut
from enaible2_core.station.config import ShakerSettings, StationConfig

from conftest import process_until
from enaible2_gui.client.fake_server import FAKE_WARNINGS, FakeStation
from enaible2_gui.controllers.settings_controllers import (
    bundle_to_dict,
    busy_text,
    newest_candidate,
    parse_class_report,
    workstation_disk,
)
from enaible2_gui.hardware.gpio import MockGpio
from enaible2_gui.qt.dispatch import init_dispatcher


@pytest.fixture
def station(qapp, tmp_path):
    from enaible2_gui.config import AppConfig
    from enaible2_gui.services import Station

    init_dispatcher()
    fake = FakeStation()
    fake.config = StationConfig(shaker=ShakerSettings(duration_s=0.05, capture_window_s=0.1, settle_s=0.05))
    cfg = AppConfig(
        state_dir=str(tmp_path / "state"),
        backend="fake",
        camera={"backend": "dummy", "dummy_image_dir": str(tmp_path)},
        gpio={"backend": "mock"},
        server={"health_interval_s": 0.05},
    )
    st = Station(cfg, transport=fake.transport, gpio=MockGpio())
    st.fake = fake
    st.owned = []
    st.start()
    assert process_until(lambda: st.state.snapshot.ready, 5)
    yield st
    # Controllers go on the GUI thread, before the station: a cyclic GC run on a worker
    # thread must never be the one to destroy a QObject (with its QTimer).
    process_until(lambda: False, 0.2)
    for obj in st.owned:
        shiboken6.delete(obj)
    st.stop()


def own(station, obj):
    station.owned.append(obj)
    return obj


def health(**kw) -> HealthOut:
    return HealthOut(service="inference", status="ready", ready=True, **kw)


@pytest.mark.parametrize(
    ("level", "ok", "warn", "text"),
    [
        ("ok", True, False, None),
        ("low", False, True, "Disk space low – older log data is being deleted"),
        ("critical", False, False, "Disk space critical – images are no longer stored"),
    ],
)
def test_workstation_disk_by_level(level, ok, warn, text):
    row = workstation_disk(health(disk_free_gb=99.0, disk=DiskOut(free_gb=12.3, level=level, db_gb=1.5)))
    assert (row["ok"], row["warn"]) == (ok, warn)
    assert "12 GB free" in row["detail"] and "DB 1.5 GB" in row["detail"]
    if text:
        assert row["detail"].startswith(text)
    else:
        assert "Speicher" not in row["detail"]


def test_workstation_disk_old_server_and_absent():
    row = workstation_disk(health(disk_free_gb=812.5))
    assert row["ok"] and row["detail"] == "812 GB free"  # older server: only disk_free_gb
    assert workstation_disk(health()) is None
    assert workstation_disk(None) is None


def test_busy_text():
    assert busy_text(health()) == ""
    assert busy_text(health(busy="shot", busy_s=4.2)) == " · busy: image (4 s)"
    assert busy_text(health(busy="new")) == " · busy: new"


def test_overview_rows_follow_health(station):
    from enaible2_gui.controllers import StatusController

    status = own(station, StatusController(station))
    rows = {r["label"]: r for r in status.items}
    assert rows["Workstation disk"]["ok"] and "Watchdog" not in rows
    station.fake.disk_level = "critical"
    station.fake.restarts = 2
    station.fake.busy = "policy swap"
    assert process_until(lambda: any(r["label"] == "Watchdog" for r in status.items), 5)
    rows = {r["label"]: r for r in status.items}
    ws = rows["Workstation disk"]
    assert not ws["ok"] and not ws["warn"] and "Disk space critical" in ws["detail"]
    assert rows["Watchdog"]["detail"] == "Restarts by watchdog: 2"
    assert "busy: calibration" in rows["Inference"]["detail"]
    station.fake.disk_level = None  # server without DiskOut
    assert process_until(lambda: station.state.snapshot.health.disk is None, 5)
    ws = next(r for r in status.items if r["label"] == "Workstation disk")
    assert ws["ok"] and ws["detail"] == "812 GB free"


def _bundle(bundle_id, status="candidate", generation=None, metrics=None):
    return BundleInfo(bundle_id=bundle_id, status=status, generation=generation, metrics=metrics or {})


def test_newest_candidate_by_generation_not_list_order():
    bundles = [
        _bundle("20270101-000000_bbbbbbbb", generation=3),  # clock ahead, installed earlier
        _bundle("20260101-000000_aaaaaaaa", generation=5),
        _bundle("20260601-000000_cccccccc", status="active", generation=9),
    ]
    assert newest_candidate(bundles).bundle_id == "20260101-000000_aaaaaaaa"
    old = [_bundle("a" * 8), _bundle("b" * 8)]  # older server: no generation → list order
    assert newest_candidate(old).bundle_id == "b" * 8
    assert newest_candidate([_bundle("c" * 8, status="active")]) is None


def test_bundle_dict_marks_only_the_previous_model():
    previous = bundle_to_dict(_bundle("p" * 8, status="retired", generation=1), "a" * 8, None, "p" * 8)
    other = bundle_to_dict(_bundle("o" * 8, status="retired", generation=2), "a" * 8, None, "p" * 8)
    active = bundle_to_dict(_bundle("a" * 8, status="active", generation=3), "a" * 8, None, "a" * 8)
    older_server = bundle_to_dict(_bundle("p" * 8, status="retired", generation=1), "a" * 8, None)
    assert previous["previous"] and not other["previous"]
    assert not active["previous"], "the active model is never marked as the way back"
    assert not older_server["previous"]


def test_models_list_newest_first_with_the_previous_marked(station):
    from enaible2_gui.controllers import ModelsController

    fake = station.fake
    factory = fake.active_id
    first = "20261001-120000_cafe0001"
    second = "20261002-120000_cafe0002"
    third = "20261003-120000_cafe0003"
    for bundle_id in (first, second, third):
        fake.bundles.append(fake._bundle(bundle_id, bundle_id, status="candidate"))
    models = own(station, ModelsController(station))
    models.refresh()
    assert process_until(lambda: len(models.bundles) == 4, 5)
    assert [b["id"] for b in models.bundles] == [third, second, first, factory]
    assert not any(b["previous"] for b in models.bundles), "nothing activated yet"

    def marked() -> list[str]:
        return [b["id"] for b in models.bundles if b["previous"]]

    for bundle_id in (first, second):
        models.activate(bundle_id)
        assert process_until(lambda bundle_id=bundle_id: models.active.get("id") == bundle_id, 5)
    assert marked() == [first]
    # Back to the marked one: now the model just left is marked, the two alternate.
    models.activate(first)
    assert process_until(lambda: models.active.get("id") == first, 5)
    assert marked() == [second]
    # Activation order, not install order: from first to the factory, first is the way back.
    models.activate(factory)
    assert process_until(lambda: models.active.get("id") == factory, 5)
    assert marked() == [first]
    assert [b["id"] for b in models.bundles] == [third, second, first, factory]


def test_bundle_dict_number_and_report():
    fake = FakeStation()
    classes = fake.classes[:2]
    raw = fake.class_report(
        [SimpleNamespace(class_id=500, part_number="100-999", description="New")], "20260101-120000_00000001"
    )
    d = bundle_to_dict(_bundle("x" * 8, generation=7, metrics={"frr": 0.1, "class_report": raw}), None, None)
    assert d["number"] == "No. 7" and d["generation"] == 7
    assert [m["key"] for m in d["metrics"]] == ["frr"]  # the report is not a metric row
    assert d["hasReport"] and d["degradedCount"] == 1
    assert d["degradedNames"] == [f"{classes[0].part_number} {classes[0].description}"]
    old = bundle_to_dict(_bundle("y" * 8, metrics={"frr": 0.1}), None, None)
    assert old["number"] == "" and not old["hasReport"] and old["report"] == {}
    assert old["warnings"] == []


def test_bundle_dict_carries_training_warnings():
    d = bundle_to_dict(
        _bundle("w" * 8, metrics={"frr": 0.1, "warnings": ["evidence pool fit close to the edge", 3]}),
        None,
        None,
    )
    assert d["warnings"] == ["evidence pool fit close to the edge"]
    assert [m["key"] for m in d["metrics"]] == ["frr"]


def test_class_report_sections_and_sorting():
    report = parse_class_report(
        {
            "base_bundle": "B",
            "sets": ["synth-holdout", "real"],
            "classes": [
                {
                    "class_id": 1,
                    "part_number": "11",
                    "description": "A",
                    "before": 0.97,
                    "after": 0.90,
                    "delta": -0.07,
                },
                {
                    "class_id": 2,
                    "part_number": "22",
                    "description": "B",
                    "before": 0.95,
                    "after": 0.80,
                    "delta": -0.15,
                },
                {
                    "class_id": 3,
                    "part_number": "33",
                    "description": "C",
                    "before": 0.80,
                    "after": 0.90,
                    "delta": 0.10,
                },
                {
                    "class_id": 4,
                    "part_number": "44",
                    "description": "D",
                    "before": None,
                    "after": 0.91,
                    "delta": None,
                },
                {
                    "class_id": 5,
                    "part_number": "55",
                    "description": "E",
                    "before": 0.99,
                    "after": 0.99,
                    "delta": 0.0,
                },
                {"class_id": "broken"},
                "broken",
            ],
            "degraded": [1, 2],
            "confusions": [
                {
                    "true_id": 2,
                    "true_part_number": "PN-22",
                    "true_description": "B",
                    "pred_id": 1,
                    "pred_part_number": "PN-11",
                    "pred_description": "A",
                    "count": 12,
                    "share": 0.12,
                },
                "broken",
            ],
        }
    )
    assert [r["classId"] for r in report["worse"]] == [2, 1]  # by delta, worst first
    assert report["worse"][0]["before"] == "95 %" and report["worse"][0]["after"] == "80 %"
    assert report["worse"][0]["delta"] == "−15 pts"
    assert [r["classId"] for r in report["better"]] == [4, 3]  # new first, unchanged left out
    assert report["better"][0]["isNew"] and report["better"][0]["after"] == "91 %"
    assert report["confusions"] == [{"text": "PN-22 B → PN-11 A", "share": "12 %", "count": 12}]
    assert report["sets"] == "synth-holdout, real" and report["degradedCount"] == 2
    json.dumps(report)  # plain data for QML


@pytest.mark.parametrize(
    "raw",
    [None, {}, {"classes": "x"}, {"classes": []}, {"classes": [{"part_number": "1"}]}, [1, 2], "report"],
)
def test_missing_or_partial_class_report_gives_no_button(raw):
    assert parse_class_report(raw) is None


def test_class_report_without_degraded_list_or_delta():
    report = parse_class_report({"classes": [{"class_id": 1, "before": 0.5, "after": 0.7}]})
    assert report["degradedCount"] == 0 and report["better"][0]["delta"] == "+20 pts"
    assert report["confusions"] == [] and report["baseBundle"] == ""


def test_training_candidate_has_report_and_degraded_warning(station, tmp_path):
    from enaible2_gui.backend.models import Part
    from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
    from enaible2_gui.controllers import ModelsController, TrainingController

    repo = SqliteRepository(tmp_path / "c.db")
    repo.create_part(Part(class_number=90, part_number="100-999", description="New", images=42))
    station.fake.add_captures(90)
    station.monitor.refresh()  # the wizard does this when it finishes
    assert process_until(
        lambda: (station.state.capture_set(90) or SimpleNamespace(n_images=0)).n_images > 0, 5
    )
    training = own(station, TrainingController(station, repo))
    training.start()
    assert process_until(lambda: training.job.get("status") == "running", 5)
    for _ in range(14):
        training.poll()
        process_until(lambda: not training._polling, 5)
    assert training.job["status"] == "succeeded"
    assert training.job["degradedCount"] == 1 and len(training.job["degradedNames"]) == 1
    # Warnings never block, they are shown; the degraded class appears once (badge and names),
    # not again as a warning line.
    assert training.job["warnings"] == [w for w in FAKE_WARNINGS if "recognized worse" not in w]
    assert len(training.job["warnings"]) == len(FAKE_WARNINGS) - 1
    models = own(station, ModelsController(station))
    models.refresh()
    assert process_until(lambda: len(models.bundles) == 2, 5)
    cand = models.candidate
    assert cand["id"] == training.job["candidate"] and cand["number"] == "No. 2"
    assert cand["hasReport"] and cand["degradedCount"] == 1
    assert cand["warnings"] == FAKE_WARNINGS
    assert any(r["isNew"] and r["classId"] == 90 for r in cand["report"]["better"])
    assert models.comparison and "Factory model" not in cand["label"]
    repo._conn.close()


def test_training_offline_banner_not_doubled(station, tmp_path):
    from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
    from enaible2_gui.controllers import TrainingController

    repo = SqliteRepository(tmp_path / "c.db")
    training = own(station, TrainingController(station, repo))
    station.fake.training_online = False
    training.poll()
    assert process_until(lambda: not training.online, 5)
    assert training.offlineText == "Training service offline"
    station.fake.training_online = True
    station.fake.down = True
    training.poll()
    assert process_until(
        lambda: training.offlineText.startswith(
            "Training service offline: No connection to the inference service"
        ),
        5,
    )
    assert training.offlineText.count("Training service offline") == 1
    station.fake.down = False
    # Answers with 5xx: one plain sentence, the technical reply only in the log.
    station.fake.training_broken = True
    training.poll()
    assert process_until(lambda: "reports an error" in training.offlineText, 5)
    assert "500" not in training.offlineText and "training_error" not in training.offlineText
    station.fake.training_broken = False
    repo._conn.close()


QML_HARNESS = b"""
import QtQuick
import QtQuick.Controls.Basic
import Bps
import "dialogs" as Dialogs
import "pages/settings" as Settings
ApplicationWindow {
    id: window
    visible: true; width: 1366; height: 768
    property real keyboardInset: 0
    property var bundles: []
    QtObject { id: models; property var bundles: window.bundles
        property var active: window.bundles.length ? window.bundles[0] : ({})
        property var candidate: window.bundles.length > 1 ? window.bundles[1] : ({})
        property var comparison: [{ key: "frr", candidate: "1 %", active: "2 %" }]
        property string message: ""; property bool messageIsError: false; property bool busy: false
        function refresh() {} function activate(id) {} }
    Settings.ModelsTab { anchors.fill: parent }
    Dialogs.ClassReportDialog { id: report; objectName: "reportDialog" }
    function show(b) { report.openFor(b); }
}
"""


def test_class_report_dialog_and_models_tab_load(qapp):
    from pathlib import Path

    import shiboken6
    from PySide6.QtCore import Q_ARG, QMetaObject, QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtTest import QTest

    ui = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"
    fake = FakeStation()
    raw = fake.class_report([SimpleNamespace(class_id=500, part_number="100-999", description="New")], "base")
    active = bundle_to_dict(
        _bundle("a" * 8, status="active", generation=1, metrics={"frr": 0.02}), "a" * 8, None
    )
    cand = bundle_to_dict(
        _bundle("c" * 8, generation=2, metrics={"frr": 0.01, "class_report": raw, "warnings": FAKE_WARNINGS}),
        "a" * 8,
        None,
    )
    engine = QQmlApplicationEngine()
    engine.addImportPath(str(ui))
    warnings: list[str] = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.loadData(QML_HARNESS, QUrl.fromLocalFile(str(ui / "report-test.qml")))
    assert engine.rootObjects(), warnings
    window = engine.rootObjects()[0]
    window.setProperty("bundles", [active, cand])
    QTest.qWait(50)
    QMetaObject.invokeMethod(window, "show", Q_ARG("QVariant", cand))
    QTest.qWait(50)
    dialog = window.findChild(QObject, "reportDialog")
    assert dialog is not None and dialog.property("opened")
    assert len(dialog.property("worse")) == 1 and len(dialog.property("confusions")) == 1
    window.close()
    shiboken6.delete(engine)
    assert warnings == []


def test_a_lost_answer_to_a_training_start_says_it_may_have_started(station, tmp_path):
    from enaible2_gui.backend.models import Part
    from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
    from enaible2_gui.client.api import TransportError
    from enaible2_gui.controllers import TrainingController

    repo = SqliteRepository(tmp_path / "c.db")
    repo.create_part(Part(class_number=90, part_number="100-999", description="New", images=42))
    station.fake.add_captures(90)
    station.monitor.refresh()
    assert process_until(
        lambda: (station.state.capture_set(90) or SimpleNamespace(n_images=0)).n_images > 0, 5
    )
    created = station.client.create_job

    def lost_answer(body):
        created(body)  # the workstation accepted the job ...
        raise TransportError("read timeout")  # ... but the answer never arrived

    station.client.create_job = lost_answer
    training = own(station, TrainingController(station, repo))
    training.start()
    assert process_until(lambda: not training._busy, 5)
    assert "may have started" in training.message
    assert process_until(lambda: training.job.get("status") == "running", 5), "the job list shows it"
    repo._conn.close()
