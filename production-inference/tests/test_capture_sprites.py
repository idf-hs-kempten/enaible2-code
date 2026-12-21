"""The sprite of a teach-in capture is cut when the capture is stored."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from enaible2_core.station.api import CaptureOut, CaptureSetOut
from inference.sprites import AMBIGUOUS, REASON_TEXT, SPRITE_SUFFIX, thumbnail
from tests.test_api import put_capture


def _part_image() -> bytes:
    image = Image.new("RGB", (320, 200), (215, 215, 215))
    ImageDraw.Draw(image).rectangle((100, 85, 220, 115), fill=(40, 45, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _sidecar(station: Path, capture_id: str) -> dict[str, Any]:
    return json.loads((station / "data" / "captures" / "90" / f"{capture_id}.json").read_text())


def test_a_capture_with_one_part_gets_its_sprite_and_the_thumbnail_shows_it(
    make_client: Any, station: Path, controller: Any
) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2]
    controller.mask_rect = (83, 118, 98, 223)
    out = CaptureOut.model_validate(put_capture(client, "cap-s1", image=_part_image()).json())
    assert out.sprite_note == ""
    entry = _sidecar(station, "cap-s1")["sprite"]
    png = (station / "data" / "captures" / "90" / f"cap-s1{SPRITE_SUFFIX}").read_bytes()
    assert entry["reason"] == "ok" and entry["sha256"] == hashlib.sha256(png).hexdigest()
    assert entry["superclass"] == "screw" and entry["width"] > 0
    thumb = client.get(out.thumb_url)
    assert thumb.status_code == 200
    assert thumb.content == thumbnail(png, side_px=900), "the thumbnail is the sprite"
    assert client.delete("/captures/cap-s1").status_code == 204
    assert not (station / "data" / "captures" / "90" / f"cap-s1{SPRITE_SUFFIX}").exists()


def test_two_confident_parts_give_no_sprite_and_say_why(
    make_client: Any, station: Path, controller: Any
) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2, 3]
    out = CaptureOut.model_validate(put_capture(client, "cap-s2", image=_part_image()).json())
    assert out.sprite_note == REASON_TEXT[AMBIGUOUS]
    assert _sidecar(station, "cap-s2")["sprite"] == {"reason": AMBIGUOUS}
    listed = CaptureSetOut.model_validate(client.get("/captures", params={"class_id": 90}).json())
    assert listed.captures[0].sprite_note == REASON_TEXT[AMBIGUOUS]
    assert client.get(out.thumb_url).status_code == 200, "without a sprite: the photo around the part"


def test_a_capture_without_a_sprite_gets_one_when_its_thumbnail_is_asked_for(
    make_client: Any, station: Path, controller: Any
) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2]
    controller.mask_rect = (83, 118, 98, 223)
    put_capture(client, "cap-s3", image=_part_image())
    folder = station / "data" / "captures" / "90"
    sidecar = _sidecar(station, "cap-s3")
    expected = (folder / f"cap-s3{SPRITE_SUFFIX}").read_bytes()
    # no sprite file, no sidecar entry
    del sidecar["sprite"]
    (folder / "cap-s3.json").write_text(json.dumps(sidecar))
    (folder / f"cap-s3{SPRITE_SUFFIX}").unlink()
    assert client.get("/captures/cap-s3/thumb.jpg").status_code == 200
    assert _sidecar(station, "cap-s3")["sprite"]["reason"] == "ok"
    assert (folder / f"cap-s3{SPRITE_SUFFIX}").read_bytes() == expected, "same bytes as at capture time"


def test_a_shake_image_gives_a_sprite_like_a_still(make_client: Any, station: Path, controller: Any) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2]
    controller.mask_rect = (83, 118, 98, 223)
    response = client.put(
        "/captures/cap-s4",
        files={"image": ("c.jpg", _part_image(), "image/jpeg")},
        data={"class_id": 90, "exemplar": 0, "placement": 0, "index": 1, "kind": "shake"},
    )
    out = CaptureOut.model_validate(response.json())
    assert out.kind == "shake" and out.sprite_note == ""
    assert _sidecar(station, "cap-s4")["sprite"]["reason"] == "ok"
