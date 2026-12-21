"""The activation smoke test: configured image, newest capture, or a synthetic blank image."""

from __future__ import annotations

from typing import Any

from enaible2_core.station.api import ErrorOut, ModelsOut
from tests.conftest import encode_jpg
from tests.test_api import put_capture


def _other(client: Any) -> tuple[str, str]:
    models = ModelsOut.model_validate(client.get("/models").json())
    assert models.active_id is not None
    return models.active_id, next(b.bundle_id for b in models.bundles if b.bundle_id != models.active_id)


def test_without_image_or_capture_a_blank_image_only_checks_the_pipeline_runs(
    make_client: Any, controller: Any
) -> None:
    client = make_client(smoke_image=None)
    _first, other = _other(client)
    controller.fail_smoke = True  # the candidate finds nothing: fine on a blank image
    response = client.post(f"/models/{other}/activate", json={})
    assert response.status_code == 200, response.text
    assert controller.probes == 1, "detector and classifier were run once"


def test_a_failing_probe_on_the_blank_image_rolls_back(make_client: Any, controller: Any) -> None:
    client = make_client(smoke_image=None)
    first, other = _other(client)
    controller.fail_analyse = True
    response = client.post(f"/models/{other}/activate", json={})
    assert response.status_code == 409
    assert ErrorOut.model_validate(response.json()).error_code == "smoke_test_failed"
    assert ModelsOut.model_validate(client.get("/models").json()).active_id == first


def test_the_newest_capture_with_a_detection_is_the_smoke_image(make_client: Any, controller: Any) -> None:
    client = make_client(smoke_image=None)
    first, other = _other(client)
    controller.scenario = lambda _img: [2]
    assert put_capture(client, "cap-old", image=encode_jpg(colour=(1, 2, 3))).status_code == 200
    assert put_capture(client, "cap-new", index=1, image=encode_jpg(colour=(200, 0, 0))).status_code == 200
    controller.scenario = lambda _img: []
    assert put_capture(client, "cap-empty", index=2).status_code == 200  # no detection: skipped

    seen: list[tuple[int, int, int]] = []

    def scenario(image: Any) -> list[int]:
        seen.append(image.getpixel((10, 10)))
        return []

    controller.scenario = scenario
    response = client.post(f"/models/{other}/activate", json={})
    assert response.status_code == 409
    assert "capture cap-new" in ErrorOut.model_validate(response.json()).detail
    assert seen and seen[-1][0] > 150, "the red image of cap-new was used"
    assert ModelsOut.model_validate(client.get("/models").json()).active_id == first


def test_a_configured_smoke_image_must_show_a_part(make_client: Any, controller: Any, tmp_path: Any) -> None:
    image = tmp_path / "bag.jpg"
    image.write_bytes(encode_jpg())
    client = make_client(smoke_image=image)
    _first, other = _other(client)
    controller.fail_smoke = True
    response = client.post(f"/models/{other}/activate", json={})
    assert response.status_code == 409
    assert "no instance on" in ErrorOut.model_validate(response.json()).detail
    assert controller.probes == 0
