"""The GUI's real client against this server, through every route it uses.

Skipped when `gui/` is not next to this project.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from enaible2_core.station.api import InspectionCreate
from tests.conftest import encode_jpg

GUI_SRC = Path(__file__).resolve().parents[2] / "gui" / "src"
if not GUI_SRC.is_dir():
    pytest.skip("gui not beside this repository", allow_module_level=True)
sys.path.insert(0, str(GUI_SRC))
client_api = pytest.importorskip("enaible2_gui.client.api")


@pytest.fixture
def gui(make_client: Any) -> Any:
    server = make_client()
    return client_api.StationClient("http://testserver", transport=server._transport)


def _inspect(gui: Any, bom: list[dict[str, int]], max_shots: int = 3) -> list[Any]:
    inspection_id = uuid.uuid4().hex
    created = gui.create_inspection(
        InspectionCreate(inspection_id=inspection_id, bag_id="P0001", bom=bom, max_shots=max_shots)
    )
    assert created.inspection_id == inspection_id and not created.unknown_classes
    results = []
    for index in range(max_shots):
        result = gui.put_shot(inspection_id, index, "still" if index == 0 else "shake", encode_jpg())
        results.append(result)
        # A repeat of the same shot after a lost answer returns the stored result.
        assert gui.put_shot(inspection_id, index, "still", encode_jpg()).decision == result.decision
        if result.decision != "need_more":
            break
    return results


def test_status_catalog_config(gui: Any) -> None:
    health = gui.health()
    assert health.ready and health.service == "inference"
    assert gui.health_live()
    catalog = gui.catalog()
    assert [c.class_id for c in catalog.classes] == [2, 3, 5, 7]
    config = gui.get_config()
    preview = gui.preview_policy(config.config.pool)
    assert preview.ok
    stored = gui.put_config(config.config)
    assert stored.config == config.config


def test_inspection_round_trip(gui: Any) -> None:
    results = _inspect(gui, [{"class_id": 2, "qty": 2}, {"class_id": 3, "qty": 1}])
    assert results[-1].decision in {"accept", "reject", "need_more"}
    summaries = gui.list_inspections(limit=10)
    assert summaries and summaries[0].bag_id == "P0001"
    detail = gui.get_inspection(summaries[0].inspection_id)
    assert isinstance(detail, dict)


def test_unknown_inspection_is_an_api_error_not_a_verdict(gui: Any) -> None:
    with pytest.raises(client_api.ApiError) as raised:
        gui.put_shot(uuid.uuid4().hex, 0, "still", encode_jpg())
    assert raised.value.status == 404
    assert raised.value.error_code == "unknown_inspection"


def test_abort(gui: Any) -> None:
    inspection_id = uuid.uuid4().hex
    gui.create_inspection(
        InspectionCreate(inspection_id=inspection_id, bag_id="P2", bom=[{"class_id": 2, "qty": 1}])
    )
    gui.abort_inspection(inspection_id, "camera failed")


def test_captures(gui: Any) -> None:
    capture_id = uuid.uuid4().hex
    out = gui.put_capture(
        capture_id, encode_jpg(), class_id=78, exemplar=1, placement=1, index=0, kind="still"
    )
    assert out.capture_id == capture_id
    assert gui.get_bytes(out.preview_url)[:2] == b"\xff\xd8"
    held = gui.list_captures(78)
    assert (held.n_images, held.exemplars) == (1, {1: 1})
    gui.delete_capture(capture_id)
    gui.delete_capture(capture_id)  # idempotent


def test_models_and_training_offline(gui: Any) -> None:
    models = gui.models()
    assert models.active_id and models.bundles
    with pytest.raises(client_api.StationError):
        gui.training_health()


def test_export(gui: Any, tmp_path: Path) -> None:
    _inspect(gui, [{"class_id": 2, "qty": 1}], max_shots=1)
    target = tmp_path / "export.zip"
    written = gui.export_log(target, images=True)
    assert written > 0 and target.read_bytes()[:2] == b"PK"


def test_a_lost_deciding_answer_is_recovered_from_the_detail(gui: Any) -> None:
    results = _inspect(gui, [{"class_id": 2, "qty": 1}], max_shots=1)
    assert results[-1].decision != "need_more"
    summaries = gui.list_inspections(limit=1)
    detail = gui.get_inspection(summaries[0].inspection_id)
    assert detail["result"]["decision"] == results[-1].decision


def test_reteach_deletes_all_captures_of_a_class(make_client: Any) -> None:
    import httpx

    idle = httpx.MockTransport(lambda _r: httpx.Response(200, json={"current": None, "recent": []}))
    server = make_client(transport=idle)  # without an answer from training the delete is 503
    for i in range(3):
        files = {"image": ("c.jpg", encode_jpg(), "image/jpeg")}
        data = {"class_id": "2", "exemplar": "1", "placement": "1", "index": str(i), "kind": "still"}
        assert server.put(f"/captures/cap{i:05d}xx", files=files, data=data).status_code == 200
    assert server.get("/captures", params={"class_id": 2}).json()["n_images"] == 3
    response = server.delete("/captures", params={"class_id": 2})
    assert response.status_code == 200 and response.json()["n_images"] == 0
    assert server.delete("/captures", params={"class_id": 2}).json()["n_images"] == 0


def test_poweroff_from_the_gui(make_client: Any, tmp_path: Path) -> None:
    power = tmp_path / "power"
    power.mkdir()
    server = make_client(power_dir=power)
    gui = client_api.StationClient("http://testserver", transport=server._transport)
    assert gui.poweroff_station("power off from the GUI").accepted
    assert (power / "request.json").is_file()
    # Without the host side the GUI gets an error, not a false "accepted".
    missing = make_client(power_dir=tmp_path / "missing")
    gui = client_api.StationClient("http://testserver", transport=missing._transport)
    with pytest.raises(client_api.ApiError) as raised:
        gui.poweroff_station()
    assert raised.value.error_code == "poweroff_unavailable"
