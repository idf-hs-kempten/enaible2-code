"""`GET /captures/export.zip`: all teach-in captures as a stream.

    export_info.json
    captures/<class_id>/<capture_id>.json   sidecar, before its image
    captures/<class_id>/<capture_id>.jpg    the stored original
    SHA256SUMS
    manifest.json

No lock is taken. Each capture is read completely before it is written, so the manifest
hashes match the zip; captures deleted meanwhile are listed under `skipped`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

from enaible2_core.station.api import (
    CAPTURES_EXPORT_MANIFEST,
    CapturesExportFile,
    CapturesExportInfo,
    CapturesExportManifest,
)
from inference.clock import StationClock
from inference.datalog import _Sink

logger = logging.getLogger(__name__)

PREFIX = "captures"


def listing(root: Path) -> list[tuple[int, str, Path]]:
    """`(class_id, capture_id, class folder)` of all captures, in a fixed order."""
    found: list[tuple[int, str, Path]] = []
    if not root.is_dir():
        return found
    for folder in root.iterdir():
        if not (folder.is_dir() and folder.name.isdigit()):
            continue  # deletion attics (.deleted-*) and foreign entries are not captures
        try:
            names = [p.stem for p in folder.iterdir() if p.suffix == ".json" and not p.name.startswith(".")]
        except OSError as error:
            logger.warning("captures export: cannot list %s: %s", folder, error)
            continue
        found.extend((int(folder.name), stem, folder) for stem in names)
    found.sort(key=lambda item: (item[0], item[1]))
    return found


def info(root: Path) -> CapturesExportInfo:
    """Counts and size, for the free-space check before an export."""
    items = listing(root)
    files = total = 0
    for _class_id, capture_id, folder in items:
        for name in (f"{capture_id}.json", f"{capture_id}.jpg"):
            try:
                total += (folder / name).stat().st_size
                files += 1
            except OSError:
                continue
    return CapturesExportInfo(
        classes=len({item[0] for item in items}), captures=len(items), files=files, bytes=total
    )


def _entry(name: str, mtime: float, *, compress: bool) -> zipfile.ZipInfo:
    stamp = time.localtime(max(mtime, 315532800.0))  # zip cannot store dates before 1980
    entry = zipfile.ZipInfo(name, date_time=stamp[:6])
    entry.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    entry.external_attr = 0o644 << 16
    return entry


def stream(root: Path, clock: StationClock) -> Iterator[bytes]:
    """The zip as a byte stream; listing and `export_info.json` happen now, the rest lazily."""
    items = listing(root)
    stamp = clock.stamp()
    head = {
        "service": "inference",
        "kind": "captures",
        "workstation_wall": stamp.wall,
        "boot_seq": stamp.boot_seq,
        "mono_s": stamp.mono_s,
        "classes": len({item[0] for item in items}),
        "captures": len(items),
        "manifest": CAPTURES_EXPORT_MANIFEST,
    }
    return _stream(items, head)


def _stream(items: list[tuple[int, str, Path]], head: dict[str, object]) -> Iterator[bytes]:
    sink = _Sink()
    files: list[CapturesExportFile] = []
    skipped: list[str] = []
    exported = 0
    with zipfile.ZipFile(sink, mode="w", allowZip64=True) as archive:
        archive.writestr(
            _entry("export_info.json", time.time(), compress=True),
            json.dumps(head, indent=2, ensure_ascii=False) + "\n",
        )
        yield sink.take()
        for class_id, capture_id, folder in items:
            parts: list[tuple[str, bytes, float]] = []
            try:
                for name in (f"{capture_id}.json", f"{capture_id}.jpg"):
                    path = folder / name
                    data = path.read_bytes()
                    parts.append((f"{PREFIX}/{class_id}/{name}", data, path.stat().st_mtime))
            except OSError as error:
                logger.warning("captures export: %s/%s skipped (%s)", class_id, capture_id, error)
                skipped.append(f"{PREFIX}/{class_id}/{capture_id}")
                continue
            for arcname, data, mtime in parts:
                archive.writestr(_entry(arcname, mtime, compress=arcname.endswith(".json")), data)
                files.append(
                    CapturesExportFile(path=arcname, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                )
            exported += 1
            yield sink.take()
        sums = "".join(f"{f.sha256}  {f.path}\n" for f in files)
        archive.writestr(_entry("SHA256SUMS", time.time(), compress=True), sums)
        manifest = CapturesExportManifest(captures=exported, files=files, skipped=skipped)
        archive.writestr(
            _entry(CAPTURES_EXPORT_MANIFEST, time.time(), compress=True),
            manifest.model_dump_json(indent=1) + "\n",
        )
    yield sink.take()
    logger.info("captures export: %d captures, %d files, %d skipped", exported, len(files), len(skipped))


__all__ = ["info", "listing", "stream"]
