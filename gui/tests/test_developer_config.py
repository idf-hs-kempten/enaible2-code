import pytest
from enaible2_core.station.config import StationConfig
from pydantic import ValidationError

from enaible2_gui.app import build_station
from enaible2_gui.config import APPLICATION_CONFIG_FILE, AppConfig
from enaible2_gui.export_config import export_config


def test_shipped_station_config():
    cfg = AppConfig(_env_file=None).station
    assert cfg.inspection.max_shots == 11
    assert cfg.teach.images_total == 42
    assert cfg.inspection.auto_trigger
    assert cfg.pool.w_out == 0.01
    assert cfg.pool.accept_target == 0.00025
    assert cfg.pool.final_target == 0.0004
    assert (cfg.pool.accept_at, cfg.pool.final_at) == (0.9, 0.55)


def test_fake_loads_developer_file(tmp_path, monkeypatch):
    path = tmp_path / "station.toml"
    path.write_text("[inspection]\nshake_cycles = 3\nimages_during_shake = 2\n", encoding="utf-8")
    monkeypatch.setattr("enaible2_gui.app.Station", lambda cfg, **kwargs: kwargs["fake"])
    cfg = AppConfig(backend="fake", station_config_file=str(path), _env_file=None)
    fake = build_station(cfg)
    assert fake.config.inspection.max_shots == 10


@pytest.mark.parametrize("contents", [None, "[inspection]\nshake_cycles = -1\n"])
def test_fake_rejects_missing_or_invalid_file(tmp_path, contents):
    path = tmp_path / "station.toml"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    cfg = AppConfig(backend="fake", station_config_file=str(path), _env_file=None)
    with pytest.raises((FileNotFoundError, ValidationError)):
        build_station(cfg)


def test_remote_does_not_load_local_station_file(tmp_path, monkeypatch):
    sentinel = object()
    monkeypatch.setattr("enaible2_gui.app.Station", lambda cfg: sentinel)
    cfg = AppConfig(backend="remote", station_config_file=str(tmp_path / "absent.toml"), _env_file=None)
    assert build_station(cfg) is sentinel


def test_central_config_and_export_ignore_local_environment(tmp_path, monkeypatch):
    import tomli

    monkeypatch.setenv("BPS_BACKEND", "fake")
    monkeypatch.setenv("BPS_STATION__POOL__W_OUT", "0.2")
    gui, station = export_config(APPLICATION_CONFIG_FILE, tmp_path)
    local = tomli.loads(gui.read_text(encoding="utf-8"))
    assert local["backend"] == "remote"
    assert local["fullscreen"] is True  # station kiosk; the developer file stays windowed
    assert local["settings_password"] == "0000"
    assert "station" not in local
    assert local["trigger"]["bag_pct"] == 0.5 and local["trigger"]["hand_pct"] == 50
    exported = StationConfig.load(station)
    assert exported.pool.w_out == 0.01
    assert (exported.pool.accept_at, exported.pool.final_at) == (0.9, 0.55)
    assert exported.pool.accept_target == 0.00025
    assert exported.pool.final_target == 0.0004


def test_central_file_selects_local_and_station_values(tmp_path, monkeypatch):
    path = tmp_path / "application.toml"
    path.write_text("[trigger]\nbag_pct = 1.5\n[station.pool]\nw_out = 0.1\n", encoding="utf-8")
    monkeypatch.setenv("BPS_CONFIG_FILE", str(path))
    cfg = AppConfig(_env_file=None)
    assert cfg.trigger.bag_pct == 1.5
    assert cfg.station.pool.w_out == 0.1


def test_central_file_documents_all_config_fields():
    import tomli

    data = tomli.loads(APPLICATION_CONFIG_FILE.read_text(encoding="utf-8"))
    assert set(data) == set(AppConfig.model_fields) - {"station_config_file"}
    station = data["station"]
    for name, field in StationConfig.model_fields.items():
        assert name in station
        if hasattr(field.annotation, "model_fields"):
            assert set(station[name]) == set(field.annotation.model_fields)


def test_shipped_gui_toml_polls_and_wakes_every_second(tmp_path):
    import tomli

    gui, _ = export_config(APPLICATION_CONFIG_FILE, tmp_path)
    data = tomli.loads(gui.read_text(encoding="utf-8"))
    assert data["server"]["health_interval_s"] == 1.0
    assert data["power"]["wake_interval_s"] == 1.0


def test_release_stamp(tmp_path):
    from enaible2_gui.controllers.app_controller import read_release_version

    stamp = tmp_path / "RELEASE.json"
    assert read_release_version(stamp) == ""  # missing: "release unknown"
    stamp.write_text('{"version": "1.2.0", "commits": {}}', encoding="utf-8")
    assert read_release_version(stamp) == "1.2.0"
    stamp.write_text("broken", encoding="utf-8")
    assert read_release_version(stamp) == ""
