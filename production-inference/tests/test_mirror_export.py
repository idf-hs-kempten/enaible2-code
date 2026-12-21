"""Catalog mirror and the export of teach-in captures."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from enaible2_core.station.api import (
    CATALOG_MIRROR_KEEP,
    CapturesExportInfo,
    CapturesExportManifest,
    CatalogMirrorOut,
)
from tests.test_api import error, put_capture


def catalog_bytes(parts: int = 1) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "catalog.db"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE parts (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        conn.executemany("INSERT INTO parts VALUES (?, ?)", [(f"K{i:03d}", "{}") for i in range(parts)])
        conn.commit()
        conn.close()
        return path.read_bytes()


# ------------------------------------------------------------------ catalog mirror


def test_catalog_mirror_round_trip_and_unchanged(make_client: Any, station: Path) -> None:
    client = make_client()
    error(client.get("/catalog/mirror"), 404, "no_mirror")
    error(client.get("/catalog/mirror/info"), 404, "no_mirror")
    data = catalog_bytes()
    first = CatalogMirrorOut.model_validate(
        client.put("/catalog/mirror", content=data, params={"client_seq": 7}).json()
    )
    assert first.seq == 1 and first.client_seq == 7 and not first.unchanged
    assert first.sha256 == hashlib.sha256(data).hexdigest() and first.bytes == len(data)
    again = CatalogMirrorOut.model_validate(client.put("/catalog/mirror", content=data).json())
    assert again.unchanged and again.seq == 1, "same bytes: nothing new stored"
    got = client.get("/catalog/mirror")
    assert got.status_code == 200 and got.content == data
    assert got.headers["x-mirror-seq"] == "1" and got.headers["x-mirror-sha256"] == first.sha256
    assert CatalogMirrorOut.model_validate(client.get("/catalog/mirror/info").json()).seq == 1
    mirror = station / "data" / "catalog-mirror"
    assert sorted(p.name for p in mirror.iterdir()) == ["000001.db", "000001.json"]


def test_catalog_mirror_keeps_the_newest_by_counter(make_client: Any, station: Path) -> None:
    client = make_client()
    for n in range(1, CATALOG_MIRROR_KEEP + 3):
        assert client.put("/catalog/mirror", content=catalog_bytes(n)).json()["seq"] == n
    mirror = station / "data" / "catalog-mirror"
    newest = CATALOG_MIRROR_KEEP + 2
    kept = sorted(p.name for p in mirror.glob("*.db"))
    assert kept == [f"{n:06d}.db" for n in range(newest - CATALOG_MIRROR_KEEP + 1, newest + 1)]
    assert client.get("/catalog/mirror").content == catalog_bytes(newest)


def test_catalog_mirror_refuses_what_is_no_database(make_client: Any, station: Path) -> None:
    client = make_client()
    error(client.put("/catalog/mirror", content=b""), 422, "invalid_catalog")
    error(client.put("/catalog/mirror", content=b"not a database" * 100), 422, "invalid_catalog")
    broken = bytearray(catalog_bytes(200))
    broken[4096 + 8 : 4096 + 200] = b"\xff" * 192  # destroy a page
    error(client.put("/catalog/mirror", content=bytes(broken)), 422, "invalid_catalog")
    from enaible2_core.station.api import CATALOG_MIRROR_MAX_BYTES

    error(client.put("/catalog/mirror", content=b"\0" * (CATALOG_MIRROR_MAX_BYTES + 1)), 413, "too_large")
    mirror = station / "data" / "catalog-mirror"
    assert not mirror.exists() or not list(mirror.iterdir()), "no leftovers, no copy"


def test_a_corrupt_or_half_written_mirror_is_never_served(make_client: Any, station: Path) -> None:
    client = make_client()
    good = catalog_bytes(1)
    assert client.put("/catalog/mirror", content=good).json()["seq"] == 1
    assert client.put("/catalog/mirror", content=catalog_bytes(2)).json()["seq"] == 2
    mirror = station / "data" / "catalog-mirror"
    # Bit rot in the newest: size matches, sha256 does not -> the older one is served.
    data = bytearray((mirror / "000002.db").read_bytes())
    data[-1] ^= 0xFF
    (mirror / "000002.db").write_bytes(bytes(data))
    assert client.get("/catalog/mirror").content == good
    # Power loss after linking, before the sidecar: never served, number used up.
    (mirror / "000003.db").write_bytes(catalog_bytes(3))
    assert client.get("/catalog/mirror/info").json()["seq"] == 1
    assert client.put("/catalog/mirror", content=catalog_bytes(4)).json()["seq"] == 4
    assert not (mirror / "000003.db").exists(), "leftover without sidecar removed on the next store"


# ------------------------------------------------------------------ captures export


def test_captures_export_streams_every_capture_with_a_manifest(make_client: Any, station: Path) -> None:
    client = make_client()
    for i, (capture_id, class_id) in enumerate((("cap-b", 91), ("cap-a", 91), ("cap-c", 90))):
        assert put_capture(client, capture_id, class_id=class_id, index=i).status_code == 200
    captures = station / "data" / "captures"
    (captures / "90" / "orphan.jpg").write_bytes(b"no sidecar")  # leftover of a power loss
    info = CapturesExportInfo.model_validate(client.get("/captures/export/info").json())
    assert (info.classes, info.captures, info.files) == (2, 3, 6)
    on_disk = sum(p.stat().st_size for p in captures.rglob("cap-*"))
    assert info.bytes == on_disk

    response = client.get("/captures/export.zip")
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert archive.testzip() is None
    names = archive.namelist()
    assert names[0] == "export_info.json" and names[-2:] == ["SHA256SUMS", "manifest.json"]
    assert names[1:-2] == [
        "captures/90/cap-c.json",
        "captures/90/cap-c.jpg",
        "captures/91/cap-a.json",
        "captures/91/cap-a.jpg",
        "captures/91/cap-b.json",
        "captures/91/cap-b.jpg",
    ], "by class and id, sidecar before image, no orphan image"
    manifest = CapturesExportManifest.model_validate_json(archive.read("manifest.json"))
    assert manifest.captures == 3 and manifest.skipped == []
    for entry in manifest.files:
        data = archive.read(entry.path)
        assert hashlib.sha256(data).hexdigest() == entry.sha256 and len(data) == entry.bytes
        assert data == (captures / entry.path.split("/", 1)[1]).read_bytes(), "the original, unchanged"
    sums = archive.read("SHA256SUMS").decode().splitlines()
    assert sums[0] == f"{manifest.files[0].sha256}  {manifest.files[0].path}"
    head = json.loads(archive.read("export_info.json"))
    assert head["kind"] == "captures" and head["captures"] == 3 and "boot_seq" in head
    assert archive.getinfo("captures/90/cap-c.jpg").compress_type == zipfile.ZIP_STORED


def test_captures_deleted_during_the_export_are_listed_as_skipped(make_client: Any, station: Path) -> None:
    client = make_client()
    assert put_capture(client, "cap-x", class_id=90).status_code == 200
    assert put_capture(client, "cap-y", class_id=90, index=1).status_code == 200
    stream = client.app.state.service.teach_in.export()
    first = next(stream)  # export_info.json; the listing is fixed
    assert client.delete("/captures/cap-x").status_code == 204
    body = first + b"".join(stream)
    archive = zipfile.ZipFile(io.BytesIO(body))
    manifest = CapturesExportManifest.model_validate_json(archive.read("manifest.json"))
    assert manifest.captures == 1 and manifest.skipped == ["captures/90/cap-x"]
    assert "captures/90/cap-y.jpg" in archive.namelist()


def test_an_empty_station_exports_an_empty_but_valid_zip(make_client: Any) -> None:
    client = make_client()
    assert client.get("/captures/export/info").json() == {"classes": 0, "captures": 0, "files": 0, "bytes": 0}
    archive = zipfile.ZipFile(io.BytesIO(client.get("/captures/export.zip").content))
    assert archive.testzip() is None
    assert CapturesExportManifest.model_validate_json(archive.read("manifest.json")).files == []
