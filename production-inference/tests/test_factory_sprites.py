"""Factory sprites for the GUI: `GET /sprites?class_id=` and the rendered JPGs."""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from enaible2_core.station.api import FactorySpritesOut


def write_sprite(folder: Path, sprite_id: str, size: tuple[int, int] = (60, 200)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.paste((120, 120, 120, 255), (10, 10, size[0] - 10, size[1] - 10))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    (folder / f"{sprite_id}.png").write_bytes(buffer.getvalue())


def library(station: Path) -> Path:
    sprites = station / "assets" / "sprites"
    write_sprite(sprites / "5", "aaaaaaaaaaaa")
    write_sprite(sprites / "5", "bbbbbbbbbbbb")
    write_sprite(sprites / "5", "cccccccccccc")
    records = [
        {"class_id": 5, "file": "5/aaaaaaaaaaaa.png", "qc": {"violations": ["2 components"]}},
        {"class_id": 5, "file": "5/bbbbbbbbbbbb.png", "qc": {"violations": []}},
        {"class_id": 5, "file": "5/dddddddddddd.png", "qc": {"violations": []}},  # file missing
    ]
    (sprites.parent / "sprites.records.json").write_text(json.dumps(records), encoding="utf-8")
    return sprites


def test_lists_clean_sprites_first_and_renders_both_sizes(make_client, station: Path) -> None:
    client = make_client(sprites_dir=library(station))

    listed = FactorySpritesOut.model_validate(client.get("/sprites", params={"class_id": 5}).json())
    # Clean before flagged; without a record (cccc…) by name after them; missing files are not listed.
    assert [s.sprite_id for s in listed.sprites] == ["bbbbbbbbbbbb", "aaaaaaaaaaaa", "cccccccccccc"]

    first = listed.sprites[0]
    thumb = client.get(first.thumb_url)
    large = client.get(first.image_url)
    assert thumb.status_code == 200 and large.status_code == 200
    assert Image.open(io.BytesIO(thumb.content)).size == (320, 180)
    assert Image.open(io.BytesIO(large.content)).size == (900, 506)
    assert client.get(first.thumb_url).content == thumb.content  # from the cache


def test_class_without_sprites_and_bad_requests(make_client, station: Path) -> None:
    client = make_client(sprites_dir=library(station))

    assert client.get("/sprites", params={"class_id": 7}).json()["sprites"] == []
    assert client.get("/sprites/5/../thumb.jpg").status_code == 404
    assert client.get("/sprites/5/bbbbbbbbbbbb/other.jpg").status_code == 404
    assert client.get("/sprites/5/dddddddddddd/thumb.jpg").status_code == 404


def test_station_without_library(make_client, station: Path) -> None:
    client = make_client(sprites_dir=station / "missing")
    assert client.get("/sprites", params={"class_id": 5}).json() == {"class_id": 5, "sprites": []}
