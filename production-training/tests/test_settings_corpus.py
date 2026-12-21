from __future__ import annotations

from pathlib import Path

import pytest

from training.settings import Settings


def test_fake_stages_keep_their_corpus_apart(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PTRAIN_STATION_ROOT", str(tmp_path))
    monkeypatch.delenv("PTRAIN_CORPUS_DIR", raising=False)
    monkeypatch.delenv("PTRAIN_FAKE_STAGES", raising=False)
    assert Settings.from_env().corpus_dir == tmp_path / "corpus"
    monkeypatch.setenv("PTRAIN_FAKE_STAGES", "1")
    assert Settings.from_env().corpus_dir == tmp_path / "corpus-fake"
    monkeypatch.setenv("PTRAIN_CORPUS_DIR", str(tmp_path / "elsewhere"))
    assert Settings.from_env().corpus_dir == tmp_path / "elsewhere"
