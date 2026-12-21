import io
from pathlib import Path
from types import SimpleNamespace

import shiboken6
from PySide6.QtCore import Q_ARG, QMetaObject, QObject, QPointF, Qt, QUrl
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest

from conftest import process_until
from enaible2_gui.backend.models import Part
from enaible2_gui.backend.services import SqliteRepository
from enaible2_gui.client.api import StationClient
from enaible2_gui.client.fake_server import FakeStation
from enaible2_gui.controllers import CatalogController, PartImagesController
from enaible2_gui.qt.dispatch import init_dispatcher

UI = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"

HARNESS = b"""
import QtQuick
import QtQuick.Controls.Basic
import Bps
import "dialogs" as Dialogs
ApplicationWindow {
    id: window
    visible: true; width: 1366; height: 768
    property real keyboardInset: 0
    property string query: ""
    readonly property string firstPart: catalog.parts.length ? catalog.parts[0].description : ""
    Dialogs.PartDetailDialog { id: part; objectName: "partDialog" }
    SearchField { objectName: "search"; x: 20; y: 20; width: 400; onEdited: function (v) { window.query = v; } }
    function openPart(id) { part.openFor(id); }
}
"""


def _station(tmp_path):
    init_dispatcher()
    fake = FakeStation()
    sets: dict[int, object] = {}
    return SimpleNamespace(
        fake=fake,
        client=StationClient("http://station", transport=fake.transport),
        cfg=SimpleNamespace(state_path=tmp_path / "state"),
        state=SimpleNamespace(capture_set=lambda c: sets.get(c), sets=sets, active_bundle_id="B1"),
        monitor=None,
    )


def _jpeg() -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (400, 300), (90, 90, 90)).save(out, "JPEG")
    return out.getvalue()


def _load(context: dict[str, QObject]) -> tuple[QQmlApplicationEngine, QObject, list[str]]:
    engine = QQmlApplicationEngine()
    engine.addImportPath(str(UI))
    for name, obj in context.items():
        engine.rootContext().setContextProperty(name, obj)
    warnings: list[str] = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.loadData(HARNESS, QUrl.fromLocalFile(str(UI / "feedback-test.qml")))
    assert engine.rootObjects(), warnings
    return engine, engine.rootObjects()[0], warnings


def test_part_detail_shows_saved_values(qapp, tmp_path):
    repo = SqliteRepository(tmp_path / "c.db")
    repo.create_part(Part(class_number=90, part_number="900-001", description="Old", images=3))
    catalog = CatalogController(repo)
    images = PartImagesController(_station(tmp_path))
    engine, window, warnings = _load({"catalog": catalog, "partImages": images})
    QMetaObject.invokeMethod(window, "openPart", Q_ARG("QVariant", 90))
    QTest.qWait(50)
    dialog = window.findChild(QObject, "partDialog")
    assert dialog.property("title") == "Old"
    assert catalog.updatePart(90, "900-002", "New")
    QTest.qWait(50)
    assert dialog.property("title") == "New"
    assert dialog.property("subtitle") == "900-002"
    dialog.setProperty("editing", True)
    dialog.setProperty("editPartNumber", "900-002")
    dialog.setProperty("editDescription", "")
    save = next(
        item
        for item in window.findChildren(QQuickItem)
        if item.property("text") == "Save" and item.metaObject().className().startswith("AppButton")
    )
    assert save.property("enabled")
    QTest.qWait(20)
    QTest.mouseClick(
        window, Qt.LeftButton, pos=save.mapToScene(QPointF(save.width() / 2, save.height() / 2)).toPoint()
    )
    assert not dialog.property("editing")
    assert repo.get_part(90).description == ""
    assert dialog.property("title") == "900-002" and dialog.property("subtitle") == ""
    window.close()
    shiboken6.delete(engine)
    repo._conn.close()
    assert warnings == []


def test_search_field_clear_button(qapp, tmp_path):
    repo = SqliteRepository(tmp_path / "c.db")
    catalog = CatalogController(repo)
    images = PartImagesController(_station(tmp_path))
    engine, window, warnings = _load({"catalog": catalog, "partImages": images})
    search = window.findChild(QObject, "search")
    clear = window.findChild(QQuickItem, "searchClear")
    assert not clear.isVisible()
    search.setProperty("text", "M3")
    QTest.qWait(20)
    assert clear.isVisible() and window.property("query") == "M3"
    assert clear.width() >= 44 and clear.height() >= 44
    center = clear.mapToScene(QPointF(clear.width() / 2, clear.height() / 2)).toPoint()
    QTest.mouseClick(window, Qt.LeftButton, Qt.NoModifier, center)
    QTest.qWait(20)
    assert search.property("text") == "" and window.property("query") == ""
    assert not clear.isVisible()
    search.setProperty("text", "M3")
    clear.forceActiveFocus()
    QTest.keyClick(window, Qt.Key_Space)
    assert search.property("text") == "" and window.property("query") == ""
    assert not clear.isVisible()
    window.close()
    shiboken6.delete(engine)
    repo._conn.close()
    assert warnings == []


def test_part_images_real_pictures_and_single_delete(qapp, tmp_path):
    station = _station(tmp_path)
    for i in range(3):
        station.client.put_capture(
            f"c{i}".ljust(32, "0"), _jpeg(), class_id=90, exemplar=1, placement=1, index=i, kind="still"
        )
    repo = SqliteRepository(tmp_path / "c.db")
    repo.create_part(Part(class_number=90, part_number="900-001", description="Part", images=3))
    images = PartImagesController(station, CatalogController(repo))
    images.load(90)
    assert process_until(lambda: len(images.items) == 3 and all(i["thumb"] for i in images.items), 5)
    first = images.items[0]
    # The large view never shows the cut-out in place of the full image (it flickered).
    assert first["label"] == "Sample 1 · placement 1 · image 1" and first["source"] == ""
    assert Path(QUrl(first["thumb"]).toLocalFile()).stat().st_size > 0
    images.fetchPreview(first["id"])
    assert process_until(lambda: images.items[0]["preview"], 5)
    assert images.items[0]["source"] == images.items[0]["preview"]
    # the parts list gets one picture per part (keyed by the capture set's fingerprint)
    station.state.sets[90] = station.fake.capture_summary(90)
    assert images.listThumb(90) == ""
    assert process_until(lambda: images.listThumb(90) != "", 5)
    # one image goes, the part and the other images stay
    images.deleteImage(first["id"])
    assert process_until(lambda: len(images.items) == 2 and not images.deleting, 5)
    assert first["id"] not in station.fake.captures and len(station.fake.captures) == 2
    assert not Path(QUrl(first["thumb"]).toLocalFile()).exists()
    marked = repo.get_part(90)
    assert marked.images == 2 and marked.retaught_at and marked.retaught_base_bundle == "B1"
    repo._conn.close()


def test_catalog_list_in_qml_follows_changes(qapp, tmp_path):
    repo = SqliteRepository(tmp_path / "c.db")
    catalog = CatalogController(repo)
    images = PartImagesController(_station(tmp_path))
    engine, window, warnings = _load({"catalog": catalog, "partImages": images})
    first = repo.list_parts()[0]
    assert window.property("firstPart") == first.description
    assert catalog.updatePart(first.class_number, first.part_number, "Changed")
    QTest.qWait(20)
    assert window.property("firstPart") == "Changed"
    window.close()
    shiboken6.delete(engine)
    repo._conn.close()
    assert warnings == []


def test_thumbnail_cache_is_atomic_validated_and_pruned(qapp, tmp_path):
    from enaible2_gui.core.cache import atomic_write_bytes, cached_jpeg_ok, is_jpeg

    station = _station(tmp_path)
    ids = [f"t{i}".ljust(32, "0") for i in range(2)]
    for i, cid in enumerate(ids):
        station.client.put_capture(cid, _jpeg(), class_id=91, exemplar=1, placement=1, index=i, kind="still")
    folder = tmp_path / "state" / "part-images"
    (folder / "91").mkdir(parents=True)
    truncated = folder / "91" / f"{ids[0]}.thumb.jpg"
    truncated.write_bytes(_jpeg()[:100])  # power loss in the middle of a non-atomic write
    orphan = folder / "91" / f"{'gone'.ljust(32, '0')}.thumb.jpg"
    orphan.write_bytes(_jpeg())
    other_class = folder / "92" / f"{'keep'.ljust(32, '0')}.thumb.jpg"
    atomic_write_bytes(other_class, _jpeg())
    (folder / "old-flat-layout.thumb.jpg").write_bytes(_jpeg())
    (folder / "91" / f".{ids[1]}.thumb.jpg.x1.tmp").write_bytes(b"half")
    assert not cached_jpeg_ok(truncated) and cached_jpeg_ok(other_class) and not is_jpeg(b"\xff\xd8xx")

    images = PartImagesController(station)
    assert not (folder / "old-flat-layout.thumb.jpg").exists(), "a flat layout is only a cache and is cleared"
    assert not list(folder.glob("91/*.tmp"))
    images.load(91)
    assert process_until(lambda: len(images.items) == 2 and all(i["thumb"] for i in images.items), 5)
    assert cached_jpeg_ok(truncated), "fetched again instead of showing a broken file"
    assert not orphan.exists(), "its capture is gone on the workstation"
    assert other_class.exists(), "another class is not proven orphaned by this list"


def test_a_broken_download_is_not_cached(qapp, tmp_path, monkeypatch):
    station = _station(tmp_path)
    cid = "b0".ljust(32, "0")
    station.client.put_capture(cid, _jpeg(), class_id=93, exemplar=1, placement=1, index=0, kind="still")
    monkeypatch.setattr(station.client, "get_bytes", lambda url: _jpeg()[:50])
    images = PartImagesController(station)
    images.load(93)
    assert process_until(lambda: len(images.items) == 1, 5)
    process_until(lambda: False, 0.3)
    assert images.items[0]["thumb"] == ""
    assert not (tmp_path / "state" / "part-images" / "93" / f"{cid}.thumb.jpg").exists()


def test_an_image_the_training_does_not_use_says_why(qapp, tmp_path):
    station = _station(tmp_path)
    station.fake.add_captures(93, 1, detections=2, prefix="two")
    station.fake.add_captures(93, 1, detections=1, prefix="one")
    images = PartImagesController(station)
    images.load(93)
    assert process_until(lambda: len(images.items) == 2, 5)
    notes = {item["id"][:3]: item["note"] for item in images.items}
    assert notes == {"two": "Two parts detected – not used", "one": ""}


def test_a_part_without_captures_shows_factory_sprites(qapp, tmp_path):
    station = _station(tmp_path)
    station.fake.factory_sprites[94] = 3
    station.state.sets[94] = station.fake.capture_summary(94)  # known: no captures
    images = PartImagesController(station)
    assert images.listThumb(94) == ""
    assert process_until(lambda: images.listThumb(94) != "", 5)
    assert "/part-images/factory/94-" in images.listThumb(94)

    images.load(94)
    assert process_until(lambda: len(images.items) == 3 and all(i["thumb"] for i in images.items), 5)
    assert images.factory and images.items[0]["label"] == "Factory image 1"
    images.prefetchPreviews([i["id"] for i in images.items])
    assert process_until(lambda: all(i["source"] for i in images.items), 5)
    images.deleteImage(images.items[0]["id"])
    assert not images.deleting and len(images.items) == 3

    # The part gets captures: they win, in the list as well.
    station.client.put_capture(
        "n0".ljust(32, "0"), _jpeg(), class_id=94, exemplar=1, placement=1, index=0, kind="still"
    )
    station.state.sets[94] = station.fake.capture_summary(94)
    assert process_until(lambda: "/part-images/94/" in images.listThumb(94), 5)
    images.load(94)
    assert process_until(lambda: len(images.items) == 1 and not images.factory, 5)


def test_full_images_load_one_at_a_time_the_asked_one_first(qapp, tmp_path, monkeypatch):
    station = _station(tmp_path)
    ids = station.fake.add_captures(95, 4)
    order: list[str] = []
    real = station.client.get_bytes

    def logged(url: str) -> bytes:
        if url.endswith("preview.jpg"):
            order.append(url.split("/")[2])
        return real(url)

    monkeypatch.setattr(station.client, "get_bytes", logged)
    for cid in ids:
        station.fake.captures[cid] = (station.fake.captures[cid][0], _jpeg())
    images = PartImagesController(station)
    images.load(95)
    assert process_until(lambda: len(images.items) == 4, 5)
    images.prefetchPreviews(ids[:3])
    images.fetchPreview(ids[3])  # on screen: jumps the queue behind the one running
    assert process_until(lambda: all(i["source"] for i in images.items), 5)
    assert order[0] == ids[0] and order[1] == ids[3] and sorted(order) == sorted(ids)


def test_a_failed_list_picture_is_asked_for_again(qapp, tmp_path, monkeypatch):
    import enaible2_gui.controllers.part_images_controller as module

    station = _station(tmp_path)
    station.client.put_capture(
        "r0".ljust(32, "0"), _jpeg(), class_id=96, exemplar=1, placement=1, index=0, kind="still"
    )
    station.state.sets[96] = station.fake.capture_summary(96)
    real = station.client.list_captures
    calls = {"n": 0}

    def flaky(class_id: int):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("workstation busy")
        return real(class_id)

    monkeypatch.setattr(station.client, "list_captures", flaky)
    monkeypatch.setattr(module, "LIST_RETRY_S", 0.2)
    images = PartImagesController(station)
    revision = images.thumbsRevision
    assert images.listThumb(96) == ""
    # the controller pokes QML (thumbsRevision) after the pause; QML then asks again
    assert process_until(lambda: images.thumbsRevision > revision, 5)
    images.listThumb(96)
    assert process_until(lambda: images.listThumb(96) != "", 5)


VIEWER = b"""
import QtQuick
import QtQuick.Controls.Basic
import Bps
ApplicationWindow {
    visible: true; width: 1366; height: 768
    property alias viewer: viewer
    ImageViewer { id: viewer; objectName: "viewer" }
}
"""


def test_viewer_keeps_the_image_until_the_next_one_is_ready(qapp, tmp_path):
    from PIL import Image

    files = []
    for name, colour in (("a", (200, 0, 0)), ("b", (0, 200, 0))):
        path = tmp_path / f"{name}.jpg"
        Image.new("RGB", (800, 600), colour).save(path, "JPEG")
        files.append(QUrl.fromLocalFile(str(path)).toString())
    engine = QQmlApplicationEngine()
    engine.addImportPath(str(UI))
    warnings: list[str] = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.loadData(VIEWER, QUrl.fromLocalFile(str(UI / "viewer-test.qml")))
    window = engine.rootObjects()[0]
    viewer = window.findChild(QObject, "viewer")
    viewer.setProperty("canDelete", True)
    deleted = []
    viewer.deleteRequested.connect(lambda index, image: deleted.append(index))
    delete = viewer.findChild(QQuickItem, "viewerDelete")

    def shown() -> str:
        item = next(i for i in viewer.findChildren(QQuickItem) if i.objectName() == "viewerImage")
        return item.property("source").toString() if item.isVisible() else ""

    def busy() -> bool:
        return next(i for i in viewer.findChildren(QObject) if i.objectName() == "viewerBusy").property(
            "running"
        )

    images = [{"source": files[0], "label": "1"}, {"source": "", "label": "2"}]
    QMetaObject.invokeMethod(viewer, "openAt", Q_ARG("QVariant", images), Q_ARG("QVariant", 0))
    assert process_until(lambda: shown() == files[0] and not busy(), 5)
    assert delete.property("enabled")

    viewer.setProperty("index", 1)  # not downloaded yet: the first stays, busy sign on
    process_until(lambda: False, 0.2)
    assert shown() == files[0] and busy()
    assert not delete.property("enabled")
    point = delete.mapToScene(QPointF(delete.width() / 2, delete.height() / 2)).toPoint()
    QTest.mouseClick(window, Qt.LeftButton, pos=point)
    assert deleted == []
    images[1]["source"] = files[1]
    viewer.setProperty("images", images)
    assert process_until(lambda: shown() == files[1] and not busy(), 5)
    assert delete.property("enabled")
    QTest.mouseClick(window, Qt.LeftButton, pos=point)
    assert deleted == [1]

    # Opened again on another set: nothing of the old one, black until it is there.
    QMetaObject.invokeMethod(viewer, "close")
    QMetaObject.invokeMethod(
        viewer, "openAt", Q_ARG("QVariant", [{"source": "", "label": "x"}]), Q_ARG("QVariant", 0)
    )
    process_until(lambda: False, 0.2)
    assert shown() == "" and busy()
    viewer.setProperty("images", [{"source": "", "label": "x", "previewFailed": True}])
    failed = next(i for i in viewer.findChildren(QQuickItem) if i.objectName() == "viewerFailed")
    assert process_until(lambda: failed.isVisible() and not busy(), 5)
    window.close()
    shiboken6.delete(engine)
    assert warnings == []
