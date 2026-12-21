from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, DEPLOY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(DEPLOY))  # the tools import enaible2_cli from their own folder
export_tool = _load("enaible2_export")
config_tool = _load("enaible2_config")


@pytest.fixture(autouse=True)
def mock_sync_without_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(export_tool.os, "sync"):
        # The Jetson flushes the USB filesystem. These tests check the export contents.
        monkeypatch.setattr(export_tool.os, "sync", lambda: None, raising=False)


def captures_zip(*, tamper: bool = False) -> bytes:
    files = {"captures/90/c1.json": b'{"capture_id": "c1"}\n', "captures/90/c1.jpg": b"\xff\xd8image\xff\xd9"}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("export_info.json", json.dumps({"kind": "captures", "captures": 1}))
        listed = []
        for name, data in files.items():
            archive.writestr(name, data)
            digest = hashlib.sha256(data if not tamper else data + b"x").hexdigest()
            listed.append({"path": name, "bytes": len(data), "sha256": digest})
        archive.writestr("SHA256SUMS", "".join(f"{f['sha256']}  {f['path']}\n" for f in listed))
        archive.writestr("manifest.json", json.dumps({"captures": 1, "files": listed, "skipped": []}))
    return out.getvalue()


def log_zip(inspections: int = 2) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        info = {"inspections": inspections, "shots": 3, "seq_first": 1, "seq_last": 2, "resume_seq": 2}
        archive.writestr("export_info.json", json.dumps(info))
        archive.writestr("inspections.csv", 'id,seq,reason\na,1,"two\nlines"\nb,2,\n')
        archive.writestr("shots.jsonl", "{}\n{}\n{}\n")
        archive.writestr("images/000000/1_P1_a_0.jpg", b"image")
    return out.getvalue()


class Station:
    def __init__(self) -> None:
        self.captures = captures_zip()
        self.log = log_zip()
        self.config: dict[str, Any] = {
            "schema_version": 1,
            "pool": {
                "w_out": 0.01,
                "accept_target": 0.00025,
                "final_target": 0.0004,
                "accept_at": 0.9,
                "final_at": 0.55,
            },
            "inspection": {
                "shake_cycles": 2,
                "images_during_shake": 4,
                "auto_trigger": True,
                "trigger_delay_s": 2.0,
                "result_hold_s": 0.0,
            },
            "log": {"quota_gb": 1000.0, "keep_inspections": 5000},
        }
        self.blocked: str | None = None
        self.puts: list[dict[str, Any]] = []
        self.previews: list[dict[str, Any]] = []
        self.log_queries: list[str] = []
        self.refuse_pool = False

    def route(self, method: str, path: str, body: bytes) -> tuple[int, str, bytes]:
        def js(status: int, value: Any) -> tuple[int, str, bytes]:
            return status, "application/json", json.dumps(value).encode()

        bare, _, query = path.partition("?")
        if method == "GET" and bare == "/health":
            return js(
                200,
                {
                    "status": "ready",
                    "detail": "ok",
                    "inspection_blocked": self.blocked,
                    "disk": {"images_gb": 0.001, "db_gb": 0.0001},
                },
            )
        if method == "GET" and bare == "/captures/export/info":
            return js(200, {"classes": 1, "captures": 1, "files": 2, "bytes": 1000})
        if method == "GET" and bare == "/captures/export.zip":
            return 200, "application/zip", self.captures
        if method == "GET" and bare == "/log/export.zip":
            self.log_queries.append(query)
            return 200, "application/zip", self.log
        if method == "GET" and bare == "/config":
            return js(200, self._out())
        if method == "POST" and bare == "/config/preview":
            pool = json.loads(body)
            self.previews.append(pool)
            if self.refuse_pool and pool.get("accept_at") is not None:
                return js(200, {"ok": False, "error": "manual thresholds reject nearly everything"})
            at = pool.get("accept_at") or 0.367
            return js(
                200,
                {
                    "ok": True,
                    "accept_at": at,
                    "final_at": pool.get("final_at") or 0.091,
                    "synth_frr_accept": 0.5,
                    "synth_frr_final": 0.37,
                    "synth_far_accept": 0.0002,
                    "synth_far_final": 0.0004,
                },
            )
        if method == "PUT" and bare == "/config":
            new = json.loads(body)
            if self.blocked and new["pool"] != self.config["pool"]:
                return js(409, {"error_code": "training_running", "detail": "Training running"})
            self.puts.append(new)
            self.config = new
            return js(200, self._out())
        return js(404, {"error_code": "not_found", "detail": path})

    def _out(self) -> dict[str, Any]:
        pool = self.config["pool"]
        manual = pool.get("accept_at") is not None
        return {
            "config": self.config,
            "config_hash": "sha256:" + "0" * 64,
            "policy_source": "manual" if manual else "shipped",
            "accept_at": pool.get("accept_at") or 0.367,
            "final_at": pool.get("final_at") or 0.091,
            "synth_frr_final": 0.37,
        }


@pytest.fixture
def station() -> Iterator[tuple[Station, str]]:
    state = Station()

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            status, kind, data = state.route(self.command, self.path, self.rfile.read(length))
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = _answer

        def log_message(self, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_export_writes_verified_zips_into_a_new_counted_folder(
    station: tuple[Station, str], tmp_path: Path
) -> None:
    state, url = station
    stick = tmp_path / "stick"
    stick.mkdir()
    args = ["--url", url, "--any-target", str(stick)]
    assert export_tool.main(args) == 0
    assert export_tool.main(args) == 0
    folders = sorted(p.name for p in stick.iterdir())
    assert folders == ["enaible2-export-unknown-1", "enaible2-export-unknown-2"], "counter, not clock"
    folder = stick / folders[0]
    assert sorted(p.name for p in folder.iterdir()) == [
        "EXPORT.json",
        "SHA256SUMS",
        "captures.zip",
        "log.zip",
    ]
    summary = json.loads((folder / "EXPORT.json").read_text())
    assert summary["files"]["captures.zip"]["captures"] == 1
    assert summary["files"]["log.zip"]["inspections"] == 2 and summary["files"]["log.zip"]["resume_seq"] == 2
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    assert state.log_queries == ["images=true", "images=true"]


def test_export_since_seq_and_only(station: tuple[Station, str], tmp_path: Path) -> None:
    state, url = station
    assert (
        export_tool.main(["--url", url, "--any-target", "--only", "log", "--since-seq", "41", str(tmp_path)])
        == 0
    )
    folder = next(tmp_path.glob("enaible2-export-*"))
    assert not (folder / "captures.zip").exists() and (folder / "log.zip").is_file()
    assert state.log_queries == ["images=true&since_seq=41"]


def test_a_manifest_mismatch_fails_verification_and_leaves_part_files(
    station: tuple[Station, str], tmp_path: Path
) -> None:
    state, url = station
    state.captures = captures_zip(tamper=True)
    assert export_tool.main(["--url", url, "--any-target", "--only", "captures", str(tmp_path)]) == 4
    folder = next(tmp_path.glob("enaible2-export-*"))
    assert [p.name for p in folder.iterdir()] == ["captures.zip.part"], "never renamed as finished"


def test_a_log_with_missing_rows_fails_verification(station: tuple[Station, str], tmp_path: Path) -> None:
    state, url = station
    state.log = log_zip(inspections=5)
    assert export_tool.main(["--url", url, "--any-target", "--only", "log", str(tmp_path)]) == 4


def test_not_enough_space_writes_nothing(
    station: tuple[Station, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _state, url = station
    monkeypatch.setattr(export_tool, "free_bytes", lambda _p: 1000)
    assert export_tool.main(["--url", url, "--any-target", str(tmp_path)]) == 3
    assert list(tmp_path.iterdir()) == []


def test_the_target_must_be_a_removable_medium(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(export_tool, "mount_point", lambda _p: Path("/"))
    with pytest.raises(export_tool.Abort, match=r"Jetson.s system storage"):
        export_tool.check_target(tmp_path, any_target=False)
    point = tmp_path / "media"
    point.mkdir()
    monkeypatch.setattr(export_tool, "mount_point", lambda _p: point)
    monkeypatch.setattr(export_tool, "mount_device", lambda _p: "/dev/mmcblk0p1")
    monkeypatch.setattr(export_tool, "removable", lambda _d: False)
    with pytest.raises(export_tool.Abort, match="not a removable medium"):
        export_tool.check_target(point, any_target=False)
    monkeypatch.setattr(export_tool, "removable", lambda _d: True)
    assert export_tool.check_target(point, any_target=False) == point


def test_removable_reads_sysfs(tmp_path: Path) -> None:
    block = tmp_path / "block"
    (block / "sdb" / "sdb1").mkdir(parents=True)
    (block / "sdb" / "removable").write_text("1\n")
    (block / "mmcblk0" / "mmcblk0p1").mkdir(parents=True)
    (block / "mmcblk0" / "removable").write_text("0\n")
    assert export_tool.removable("/dev/sdb1", block)
    assert not export_tool.removable("/dev/mmcblk0p1", block)


def test_server_url_comes_from_gui_toml(tmp_path: Path) -> None:
    toml = tmp_path / "gui.toml"
    toml.write_text('[camera]\nurl = "wrong"\n[server]\nurl = "http://10.0.0.2:8000/" # comment\n')
    assert export_tool.server_url(None, toml) == "http://10.0.0.2:8000"
    assert config_tool.server_url("http://x:1/", toml) == "http://x:1"


def test_config_show_prints_sections_and_thresholds(
    station: tuple[Station, str], capsys: pytest.CaptureFixture[str]
) -> None:
    _state, url = station
    assert config_tool.main(["--url", url, "show", "pool"]) == 0
    out = capsys.readouterr().out
    assert "[pool]" in out and "accept_at = 0.9" in out and "[log]" not in out
    assert "accept_at 0.9, final_at 0.55" in out and "source manual" in out


def test_config_preview_changes_nothing(
    station: tuple[Station, str], capsys: pytest.CaptureFixture[str]
) -> None:
    state, url = station
    assert config_tool.main(["--url", url, "preview", "pool.accept_at=0,4", "pool.final_at=0.1"]) == 0
    out = capsys.readouterr().out
    assert "pool.accept_at: 0.9 → 0.4" in out and "FRR final" in out
    assert state.puts == [] and state.previews[-1]["accept_at"] == 0.4


def test_only_ema_decay_may_be_empty() -> None:
    config = {"training": {"ema_decay": 0.999}, "pool": {"accept_at": 0.9}}
    new, changes = config_tool.apply(config, ["training.ema_decay=none"])
    assert new["training"]["ema_decay"] is None and changes == [("training.ema_decay", 0.999, None)]
    back, _ = config_tool.apply(new, ["training.ema_decay=0.99"])
    assert back["training"]["ema_decay"] == 0.99
    with pytest.raises(config_tool.Abort):
        config_tool.apply(config, ["pool.accept_at=none"])


def test_config_set_puts_the_whole_config(station: tuple[Station, str]) -> None:
    state, url = station
    assert (
        config_tool.main(["--url", url, "set", "--yes", "pool.accept_at=0.4", "inspection.shake_cycles=3"])
        == 0
    )
    sent = state.puts[-1]
    assert sent["pool"]["accept_at"] == 0.4 and sent["pool"]["final_at"] == 0.55
    assert sent["inspection"]["shake_cycles"] == 3 and isinstance(sent["inspection"]["shake_cycles"], int)
    assert sent["log"] == {"quota_gb": 1000.0, "keep_inspections": 5000}, "other sections unchanged"
    # Thresholds are fixed: an empty value is rejected.
    puts = len(state.puts)
    assert config_tool.main(["--url", url, "set", "--yes", "pool.accept_at="]) == 1
    assert len(state.puts) == puts


def test_config_refuses_pool_changes_during_training(station: tuple[Station, str]) -> None:
    state, url = station
    state.blocked = "training"
    assert config_tool.main(["--url", url, "set", "--yes", "pool.accept_at=0.4"]) == 3
    assert state.puts == []
    assert config_tool.main(["--url", url, "set", "--yes", "log.quota_gb=800"]) == 0, (
        "other sections are allowed"
    )


def test_config_refuses_what_the_preview_refuses_and_bad_input(station: tuple[Station, str]) -> None:
    state, url = station
    state.refuse_pool = True
    assert config_tool.main(["--url", url, "set", "--yes", "pool.accept_at=0.99"]) == 3
    assert config_tool.main(["--url", url, "set", "--yes", "pool.nonsense=1"]) == 1
    assert config_tool.main(["--url", url, "set", "--yes", "camera.gain=1"]) == 1
    assert config_tool.main(["--url", url, "set", "--yes", "inspection.shake_cycles=two"]) == 1
    assert config_tool.main(["--url", url, "set", "--yes", "inspection.auto_trigger="]) == 1
    assert state.puts == []


def test_config_set_asks_before_writing(
    station: tuple[Station, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = station
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert config_tool.main(["--url", url, "set", "log.quota_gb=800"]) == 3
    assert state.puts == []
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert config_tool.main(["--url", url, "set", "log.quota_gb=800"]) == 0
    assert state.puts[-1]["log"]["quota_gb"] == 800.0
