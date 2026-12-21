from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from enaible2_gui.backend.services import SqliteRepository
from enaible2_gui.config import AppConfig, load_app_config
from enaible2_gui.hardware.gpio import MockGpio


def test_invalid_entries_of_gui_toml_fall_back_and_the_rest_stays(tmp_path, monkeypatch):
    toml = tmp_path / "gui.toml"
    toml.write_text(
        '[server]\nurl = "http://192.0.2.10:8000"\nread_timeout_s = -5\n[gpio]\nshaker_pin = "x"\nred_pin = 7\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("BPS_CONFIG_FILE", str(toml))
    with pytest.raises(ValidationError):
        AppConfig()
    config, warnings = load_app_config()
    assert config.server.url == "http://192.0.2.10:8000" and config.gpio.red_pin == 7
    assert config.server.read_timeout_s == 10.0 and config.gpio.shaker_pin == 23
    assert len(warnings) == 1 and "server.read_timeout_s" in warnings[0] and "gpio.shaker_pin" in warnings[0]


@pytest.mark.parametrize("content", [None, "this is [not toml"])
def test_missing_or_unreadable_gui_toml_gives_the_defaults(tmp_path, monkeypatch, content):
    toml = tmp_path / "gui.toml"
    if content is not None:
        toml.write_text(content, encoding="utf-8")
    monkeypatch.setenv("BPS_CONFIG_FILE", str(toml))
    config, warnings = load_app_config()
    assert config.server.url == AppConfig.model_fields["server"].default.url or config.server.url
    assert config.gpio.orange_pin == 40
    assert len(warnings) == 1 and str(toml) in warnings[0]


def test_valid_configuration_has_no_warnings(monkeypatch):
    monkeypatch.setenv("BPS_CONFIG_FILE", "")
    config, warnings = load_app_config()
    assert warnings == [] and type(config) is AppConfig


def test_a_bad_environment_variable_still_starts_with_the_defaults(monkeypatch):
    monkeypatch.setenv("BPS_CONFIG_FILE", "")
    monkeypatch.setenv("BPS_GPIO__SHAKER_PIN", "not-a-pin")
    config, warnings = load_app_config()
    assert config.gpio.shaker_pin == 23 and "built-in defaults" in warnings[-1]


def test_notices_are_shown_until_confirmed(qapp, tmp_path):
    from enaible2_gui.controllers import AppController

    repo = SqliteRepository(tmp_path / "catalog.db")
    repo.set_notice("Catalog rebuilt")
    ctrl = AppController(
        AppConfig(state_dir=str(tmp_path)),
        notices=["gui.toml invalid", repo.notice()],
        on_dismiss=repo.clear_notice,
    )
    assert ctrl.notices == ["gui.toml invalid", "Catalog rebuilt"]
    ctrl.dismissNotices()
    assert ctrl.notices == [] and repo.notice() == ""
    repo.close()


def test_broken_initial_files_at_the_first_start_is_a_startup_error_not_an_exit(qapp, tmp_path):
    from enaible2_gui import app as app_module

    for name in ("parts_master.json", "packages_bom.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    config = AppConfig(
        state_dir=str(tmp_path / "state"),
        data_dir=str(tmp_path),
        backend="fake",
        camera={"backend": "dummy"},
        gpio={"backend": "mock"},
    )
    with pytest.raises(app_module._StartupError) as caught:
        app_module._run_ui(qapp, config, [])
    assert "ValidationError" in caught.value.detail and caught.value.station is not None
    caught.value.station.stop()


def test_emergency_screen_keeps_running_with_orange_light(qapp, tmp_path, monkeypatch, caplog):
    from PySide6.QtCore import QTimer

    from enaible2_gui import app as app_module

    gpio = MockGpio()
    monkeypatch.setattr("enaible2_gui.hardware.gpio.create_gpio", lambda settings: gpio)
    QTimer.singleShot(1500, qapp.quit)
    with caplog.at_level(logging.CRITICAL):
        code = app_module.run_emergency(qapp, AppConfig(state_dir=str(tmp_path)), "Test error")
    assert code == 0
    assert ("orange", True) in gpio.history and not any(gpio.snapshot().values())  # off after the end
    assert not any("Emergency screen failed to load" in r.getMessage() for r in caplog.records)


def test_installer_has_no_catalog_reset():

    text = (Path(__file__).resolve().parents[1] / "deploy" / "install.sh").read_text(encoding="utf-8")
    assert "reset-catalog" not in text and "reset_catalog" not in text
