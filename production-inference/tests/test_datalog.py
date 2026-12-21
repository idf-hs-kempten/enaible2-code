"""Data log: image policy, quota janitor, schema, and the replay script on a logged DB."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from enaible2_core.bag.policy import PoolSettings
from enaible2_core.bundle import Registry
from enaible2_core.station.api import InspectionCreate
from enaible2_core.station.config import LogSettings
from inference.datalog import SCHEMA_VERSION, DataLog, _Export
from inference.pipeline import DetectedInstance, ShotAnalysis, calibrated
from inference.session import InspectionSession, Snapshot
from tests.conftest import encode_jpg
from tests.test_api import create, shot


def _rows(log: DataLog, since_seq: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspections in export order and their shots."""
    export = _Export(log, since=None, until=None, since_seq=since_seq)
    try:
        inspections = [row for page in export.inspection_pages() for row in page]
        shots = [row for page in export.shot_pages() for row in page]
    finally:
        export.close()
    return inspections, shots


def _info(log: DataLog, since_seq: int | None = None) -> dict[str, Any]:
    export = _Export(log, since=None, until=None, since_seq=since_seq)
    try:
        return export.info({"since_seq": since_seq})
    finally:
        export.close()


def _snapshot(registry_root: Path) -> Snapshot:
    bundle = Registry(registry_root).active()
    assert bundle is not None
    return Snapshot(
        bundle_id=bundle.bundle_id,
        state_dict_sha256=bundle.manifest.state_dict_sha256,
        class_table=bundle.classes,
        model_class_ids=tuple(bundle.classes.class_ids),
        policy=bundle.policy,
        policy_source="shipped",
        settings=PoolSettings(),
        config_hash="sha256:test",
    )


def _analysis(class_ids: tuple[int, ...], seen: list[int]) -> ShotAnalysis:
    logits = np.full((len(seen), len(class_ids)), -4.0, dtype=np.float32)
    for row, c in enumerate(seen):
        logits[row, class_ids.index(c)] = 6.0
    return ShotAnalysis(
        detections=[DetectedInstance("screw", (1.0, 1.0, 2.0, 2.0), 0.9) for _ in seen],
        class_ids=class_ids,
        logits=logits,
        probabilities=calibrated(logits, 1.0),
        temperature=1.0,
    )


def _session(snapshot: Snapshot, inspection_id: str, seen: list[int]) -> InspectionSession:
    request = InspectionCreate(inspection_id=inspection_id, bag_id="P1", bom=[{"class_id": 2, "qty": 2}])
    session = InspectionSession(request, snapshot, max_shots=1)
    _result, record = session.add_shot(0, "still", _analysis(snapshot.model_class_ids, seen))
    session.images[0] = encode_jpg() + b"\0" * 1000
    session.record = record  # type: ignore[attr-defined]
    return session


def test_schema_version_and_idempotent_migration(tmp_path: Path) -> None:
    log = DataLog(tmp_path)
    log.close()
    again = DataLog(tmp_path)
    assert again.healthy
    conn = sqlite3.connect(tmp_path / "inspections.db")
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == str(
        SCHEMA_VERSION
    )
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_image_policy(tmp_path: Path, registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    reject = _session(snap, "insp-reject", [2])  # count failure with max_shots=1 → reject
    assert reject.final_state == "reject"
    log.start(reject)
    assert log.finish(reject, LogSettings(ok_image_sample_rate=0.0))
    accept = _session(snap, "insp-accept", [2, 2])
    assert accept.final_state == "accept"
    log.start(accept)
    assert not log.finish(accept, LogSettings(ok_image_sample_rate=0.0)), "OK images are sampled"
    accept2 = _session(snap, "insp-accept2", [2, 2])
    log.start(accept2)
    assert log.finish(accept2, LogSettings(ok_image_sample_rate=1.0))
    low_disk = _session(snap, "insp-reject2", [2])
    log.start(low_disk)
    assert not log.finish(low_disk, LogSettings(min_free_gb=1e9)), "no images below min_free_gb"
    assert log.detail("insp-reject2")["decision"] == "reject", "values are still logged"


def test_quota_deletes_accepted_first(tmp_path: Path, registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    order = ["insp-a001", "insp-r001", "insp-a002", "insp-r002"]
    for inspection_id in order:
        seen = [2, 2] if inspection_id.startswith("insp-a") else [2]
        session = _session(snap, inspection_id, seen)
        log.start(session)
        log.shot(session.record)  # type: ignore[attr-defined]
        log.finish(session, LogSettings(ok_image_sample_rate=1.0))
    size = log.images_bytes()
    one = size // 4
    removed = log.enforce_quota(LogSettings(quota_gb=(2 * one + 1) / 1e9))
    assert removed == 2
    kept = {r["inspection_id"] for r in _images(tmp_path)}
    assert kept == {"insp-r001", "insp-r002"}, "accepted images go first"
    log.enforce_quota(LogSettings(quota_gb=(one + 1) / 1e9))
    assert {r["inspection_id"] for r in _images(tmp_path)} == {"insp-r002"}, "then the oldest others"
    files = list((tmp_path / "images").rglob("*.jpg"))
    assert len(files) == 1


def _images(root: Path) -> list[Any]:
    conn = sqlite3.connect(root / "inspections.db")
    conn.row_factory = sqlite3.Row
    return list(conn.execute("SELECT inspection_id FROM shots WHERE image_path IS NOT NULL"))


def test_logging_failure_never_fails_the_inspection(make_client: Any, controller: Any) -> None:
    client = make_client()
    service = client.app.state.service
    create(client)
    service.datalog._conn.close()  # simulate a broken database handle
    service.datalog._conn = None
    service.datalog.db_path = Path("/proc/definitely/not/writable.db")
    response = shot(client, "insp-0001", 0)
    assert response.status_code == 200
    assert client.get("/health").json()["status"] == "degraded"


def test_session_expiry_is_logged_as_aborted(make_client: Any) -> None:
    client = make_client()
    service = client.app.state.service
    create(client)
    import time

    assert service.inspections.expire(now=time.monotonic() + 10 * service.settings.session_ttl_s) == 1
    assert client.get("/inspections/insp-0001").json()["decision"] == "aborted"


@pytest.fixture
def logged_db(make_client: Any, controller: Any) -> tuple[Path, Path]:
    client = make_client()
    scenarios = {"ok": [2, 2, 3], "wrong": [2, 2, 5], "short": [2, 3]}
    for n, (name, seen) in enumerate(scenarios.items()):
        controller.scenario = lambda _img, seen=seen: seen
        create(client, f"insp-{name}-{n}", max_shots=3)
        for k in range(3):
            if shot(client, f"insp-{name}-{n}", k).status_code != 200:
                break
    settings = client.app.state.service.settings
    return settings.log_dir / "inspections.db", settings.models_dir


def test_replay_reproduces_logged_decisions(logged_db: tuple[Path, Path], capsys: Any) -> None:
    import json

    from scripts import replay_log

    db, registry = logged_db
    assert replay_log.main([str(db), "--json", "--truth", "correct"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["setting"] == "as logged"
    assert rows[0]["changed_vs_log"] == 0 and rows[0]["cases"] == 3
    assert rows[0]["accept_rate"] == pytest.approx(1 / 3)
    assert rows[0]["frr"] == pytest.approx(2 / 3)

    assert replay_log.main([str(db), "--json", "--registry", str(registry), "--w-out", "0.05", "1.0"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 3
    assert replay_log.main([str(db), "--json", "--accept-at", "0.99999", "--final-at", "0.0"]) == 0
    manual = [json.loads(line) for line in capsys.readouterr().out.splitlines()][1]
    assert manual["reasons"].get("final-accept", 0) >= 1
    assert replay_log.main([str(db), "--json", "--any-shot"]) == 0
    logged = json.loads(capsys.readouterr().out.splitlines()[0])
    assert logged["changed_vs_log"] == 0, "stills only, with or without the option, on stills"


# ------------------------------------------------------------------ order by counters


def test_v1_database_is_migrated_and_numbered(tmp_path: Path, registry_template: Path) -> None:
    from inference.datalog import _MIGRATIONS

    db = tmp_path / "inspections.db"
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    for statement in _MIGRATIONS[1]:
        conn.execute(statement)
    conn.execute("INSERT INTO meta VALUES('schema_version', '1')")
    # Logged in this order; the clock jumped back before the third, and two share a time.
    rows = [("insp-b", "2025-05-02T10:00:00"), ("insp-c", "2025-05-02T10:00:00"), ("insp-a", "2025-05-01")]
    for inspection_id, created in rows:
        conn.execute(
            "INSERT INTO inspections (id, created_at, bag_id, bom, bundle_id, decision) "
            "VALUES (?, ?, 'P', '[]', 'b', 'reject')",
            (inspection_id, created),
        )
        conn.execute(
            "INSERT INTO shots (inspection_id, shot_index, kind, created_at, count_ok, n_detections, "
            "failed, evidence, detections) VALUES (?, 0, 'still', ?, 1, 0, 0, '{}', '[]')",
            (inspection_id, created),
        )
    assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 0
    conn.close()

    log = DataLog(tmp_path)
    assert log.healthy
    listed = log.list_rows()
    # created_at, ties by rowid: a (earliest clock), then b before c (inserted first)
    assert [(r["id"], r["seq"]) for r in listed] == [("insp-c", 3), ("insp-b", 2), ("insp-a", 1)]
    check = sqlite3.connect(db)
    assert check.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    assert check.execute("SELECT value FROM meta WHERE key='inspections_seq'").fetchone()[0] == "3"
    assert sorted(r[0] for r in check.execute("SELECT seq FROM shots")) == [1, 2, 3]
    assert check.execute("PRAGMA auto_vacuum").fetchone()[0] == 2, "converted by the one VACUUM"
    check.close()

    snap = _snapshot(registry_template)
    session = _session(snap, "insp-new", [2])
    log.start(session)
    row = log.list_rows(limit=1)[0]
    assert row["id"] == "insp-new" and row["seq"] == 4 and row["boot_seq"] >= 1
    assert row["early_accept_only_on_stills"] == 1


def test_order_follows_seq_when_the_clock_goes_backwards(tmp_path: Path, registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    clocks = ["2025-03-29T12:00:00", "2025-03-29T13:00:00", "2020-01-01T00:00:00"]  # RTC reset
    for n, wall in enumerate(clocks):
        session = _session(snap, f"insp-000{n}", [2])
        session.created_at = wall
        log.start(session)
        log.shot(session.record)  # type: ignore[attr-defined]
        log.finish(session, LogSettings())
    assert [r["id"] for r in log.list_rows()] == ["insp-0002", "insp-0001", "insp-0000"]
    inspections, _shots = _rows(log)
    assert [r["id"] for r in inspections] == ["insp-0000", "insp-0001", "insp-0002"]
    assert [r["id"] for r in _rows(log, since_seq=1)[0]] == ["insp-0001", "insp-0002"]
    # A restarted (interrupted) inspection is inserted anew and is then the newest.
    log.mark_interrupted()
    again = _session(snap, "insp-open", [2])
    log.start(again)
    log.mark_interrupted()
    log.start(_session(snap, "insp-open", [2]))
    assert log.list_rows(limit=1)[0]["seq"] == 5


# ------------------------------------------------------------------ disk guard


def _fill(log: DataLog, snap: Snapshot, names: list[str]) -> None:
    for inspection_id in names:
        seen = [2, 2] if "-a" in inspection_id else [2]  # accept / reject (count failure)
        session = _session(snap, inspection_id, seen)
        log.start(session)
        log.shot(session.record)  # type: ignore[attr-defined]
        assert log.finish(session, LogSettings(ok_image_sample_rate=1.0))


def test_low_disk_deletes_ok_images_then_nok(
    tmp_path: Path, registry_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference import datalog

    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    _fill(log, snap, ["insp-a001", "insp-r001", "insp-a002", "insp-r002", "insp-a003", "insp-r003"])
    size = log.images_bytes() / 6 / 1e9
    full = log.images_bytes() / 1e9
    # The fake disk has 10 GB plus whatever the images do not occupy.
    monkeypatch.setattr(datalog, "free_gb", lambda _path: 10.0 + full - log.images_bytes() / 1e9)
    settings = LogSettings(
        min_free_gb=10.0 + 0.5 * size, target_free_gb=10.0 + 3.5 * size, keep_inspections=0
    )
    assert log.enforce_quota(settings) == 4
    kept = {r["inspection_id"] for r in _images(tmp_path)}
    assert kept == {"insp-r002", "insp-r003"}, "accepted images first, then the oldest others"
    assert len(list((tmp_path / "images").rglob("*.jpg"))) == 2
    assert log.prune(settings) == 0, "free space is back: no values deleted"
    assert len(log.list_rows()) == 6


def test_prune_deletes_oldest_inspections_accepted_first(
    tmp_path: Path, registry_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference import datalog

    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    names = [f"insp-{'a' if n % 2 == 0 else 'r'}{n:03d}" for n in range(30)]
    _fill(log, snap, names)
    with log._lock:  # make the rows weigh something, so the file visibly shrinks
        log._db().execute("UPDATE shots SET detections=?", ("[" + "0," * 20_000 + "0]",))
        log._db().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    before = log.db_bytes()
    monkeypatch.setattr(datalog, "PRUNE_BLOCK", 5)
    # One GB free per inspection gone: 20 free now, below min 25; target 33.
    monkeypatch.setattr(datalog, "free_gb", lambda _path: 50.0 - len(log.list_rows(limit=1000)))
    settings = LogSettings(min_free_gb=25, target_free_gb=33, keep_inspections=10, critical_free_gb=5)
    assert log.prune(settings) == 15
    assert log.pruned_inspections == 15
    left = {r["id"] for r in log.list_rows(limit=1000)}
    newest = set(names[20:])
    assert newest <= left, "the newest keep_inspections are never deleted"
    older_rejects = [n for n in names[:20] if "-r" in n]
    assert left - newest == set(older_rejects[5:]), "all old accepts, then the oldest rejects"
    assert len(list((tmp_path / "images").rglob("*.jpg"))) == 15, "their images went with them"
    assert log.db_bytes() < before * 0.7, "incremental_vacuum returned the pages"


def test_db_quota_prunes_down_to_keep(tmp_path: Path, registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    _fill(log, snap, [f"insp-a{n:03d}" for n in range(8)])
    open_session = _session(snap, "insp-open", [2])
    log.start(open_session)
    settings = LogSettings(db_quota_gb=1e-9, min_free_gb=0.0, keep_inspections=3)
    assert log.prune(settings) == 6
    assert [r["id"] for r in log.list_rows()] == ["insp-open", "insp-a007", "insp-a006"]
    assert log.healthy


def test_health_reports_disk_levels(make_client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from enaible2_core.station.api import HealthOut

    client = make_client()
    service = client.app.state.service
    create(client)
    shot(client, "insp-0001", 0)
    service.disk_pass()
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.status == "ready" and health.disk is not None and health.disk.level == "ok"
    assert health.disk.db_gb is not None and health.disk.images_gb is not None
    assert health.disk.captures_gb == 0.0

    import app.service

    monkeypatch.setattr(app.service, "free_gb", lambda _path: 3.0)
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.status == "degraded" and health.disk is not None and health.disk.level == "critical"
    assert "storage critical" in health.detail
    monkeypatch.setattr(app.service, "free_gb", lambda _path: 15.0)
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.disk is not None and health.disk.level == "low" and health.status == "degraded"


def test_data_log_recovers_after_a_failure(make_client: Any, controller: Any) -> None:
    client = make_client()
    service = client.app.state.service
    create(client)
    original = service.datalog.db_path
    service.datalog._conn.close()
    service.datalog._conn = None
    service.datalog.db_path = Path("/proc/definitely/not/writable.db")
    assert shot(client, "insp-0001", 0).status_code == 200
    assert client.get("/health").json()["status"] == "degraded"
    service.datalog.db_path = original  # the disk is back
    create(client, "insp-0002")
    assert service.datalog.healthy
    assert client.get("/health").json()["status"] == "ready"


def test_resume_seq_exports_an_open_inspection_again(tmp_path: Path, registry_template: Path) -> None:
    # "Since the last export" must not lose an inspection that was still running then.
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    done = _session(snap, "insp-done", [2])
    log.start(done)
    log.finish(done, LogSettings())
    log.start(_session(snap, "insp-open", [2]))
    assert _info(log)["resume_seq"] == 1
    assert _info(log, since_seq=2)["resume_seq"] == 2
    finished = _rows(log, since_seq=0)[0]
    assert [r["id"] for r in finished] == ["insp-done", "insp-open"]


def test_evidence_json_keeps_every_kind_of_evidence() -> None:
    import json

    from enaible2_core.bag import pool
    from enaible2_core.contracts import BBox
    from enaible2_core.contracts.bag import BOM, BagObservation, BOMEntry
    from enaible2_core.contracts.instances import ClassifiedInstance
    from inference.session import evidence_from_json, evidence_to_json

    ids = (1, 2, 3, 4)

    def obs(*rows: tuple[float, ...]) -> BagObservation:
        return BagObservation(
            capture_id="c",
            shot_index=0,
            image_id="i",
            instances=tuple(
                ClassifiedInstance(bbox=BBox(x1=0, y1=0, x2=1, y2=1), source="t", probs=r, class_ids=ids)
                for r in rows
            ),
        )

    bom = BOM(entries=(BOMEntry(class_id=1, quantity=1), BOMEntry(class_id=2, quantity=1)))
    one, as_3, as_4 = (0.94, 0.02, 0.02, 0.02), (0.02, 0.1, 0.86, 0.02), (0.02, 0.1, 0.02, 0.86)
    shots = [obs(one, as_3), obs(one, as_4)]
    # Complete evidence (the default): the layer sums over all hypotheses and the
    # written-out hypotheses survive the log, for every prior; NaN and -inf too.
    full = pool.evidence(shots, bom, generator=np.random.default_rng(0))
    assert full.layers is not None and full.named is not None and full.foreign is None
    back = evidence_from_json(json.loads(json.dumps(evidence_to_json(full), allow_nan=False)))
    assert back.named == full.named and back.layers is not None
    for w_out in (1.0, 1 / 100):
        assert pool.trace(back, w_out=w_out) == pool.trace(full, w_out=w_out)
        assert pool.explain(back, bom.class_ids, w_out=w_out) == pool.explain(
            full, bom.class_ids, w_out=w_out
        )
    impossible = pool.evidence(
        [obs((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))] * 2, bom, generator=np.random.default_rng(0)
    )
    logged = json.loads(json.dumps(evidence_to_json(impossible), allow_nan=False))
    assert pool.trace(evidence_from_json(logged)) == pool.trace(impossible)
    # Folded evidence without the newer fields replays as it ran.
    found = pool.evidence(shots, bom, generator=np.random.default_rng(0), method="folded")
    assert found.foreign is not None
    logged = evidence_to_json(found)
    for key in ("named", "masses", "layers"):
        del logged[key]
    back = evidence_from_json(json.loads(json.dumps(logged)))
    assert back.named is None
    assert pool.trace(back) == pytest.approx(pool.trace(found), rel=1e-12)
    assert pool.trace(back, repeat_prior=True) == pytest.approx(
        pool.trace(found, repeat_prior=True), rel=1e-12
    )
    # A log entry without "foreign" replays folded per shot, as it ran.
    old = dict(logged)
    del old["foreign"]
    folded = pool.evidence(
        [obs(one, as_3), obs(one, as_4)], bom, generator=np.random.default_rng(0), consistent_foreign=False
    )
    assert pool.trace(evidence_from_json(old)) == pytest.approx(pool.trace(folded), rel=1e-12)


def test_session_samples_with_the_policy_settings(
    registry_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from enaible2_core.bag import pool

    snap = _snapshot(registry_template)
    sampling = snap.policy.sampling.model_copy(update={"n_samples": 1_234, "top_k": 7})
    snap.policy = snap.policy.model_copy(update={"sampling": sampling})
    seen: dict[str, Any] = {}
    real = pool.EvidenceBuilder

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(pool, "EvidenceBuilder", spy)
    _session(snap, "sampling", [2, 2])
    assert seen["n_samples"] == 1_234
    assert seen["top_k"] == 7
    assert seen["gate"] == sampling.gate
    assert seen["floor"] == sampling.floor


def _open_session(snapshot: Snapshot, inspection_id: str) -> InspectionSession:
    request = InspectionCreate(
        inspection_id=inspection_id, bag_id="P1", bom=[{"class_id": 2, "qty": 2}, {"class_id": 3, "qty": 1}]
    )
    return InspectionSession(request, snapshot, max_shots=6)


# Shake shots cannot accept early, so the session stays open over all of them. Mixed
# reads, one count failure, and a foreign part (class 5) keep candidates growing.
SHOTS = [[2, 2, 3], [2, 3, 3], [2, 2], [2, 5, 3], [2, 2, 3]]


def _batch_value(snapshot: Snapshot, inspection_id: str, observations: list[Any]) -> float | None:
    from enaible2_core.bag import pool
    from inference.session import generator_for

    sampling = snapshot.policy.sampling
    found = pool.evidence(
        observations,
        _open_session(snapshot, inspection_id).bom,
        generator=generator_for(sampling.seed, inspection_id),
        gate=sampling.gate,
        floor=sampling.floor,
        top_k=sampling.top_k,
        n_samples=sampling.n_samples,
    )
    return pool.trace(found, w_out=snapshot.policy.w_out)[-1]


def test_cached_pool_equals_the_batch_computation(registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    session = _open_session(snap, "cache-equal")
    for index, seen in enumerate(SHOTS):
        session.add_shot(index, "shake", _analysis(snap.model_class_ids, seen))
        assert session.values[-1] == _batch_value(snap, "cache-equal", session.observations)


def test_a_failed_shot_does_not_poison_the_cache(
    registry_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from enaible2_core.bag import pool

    snap = _snapshot(registry_template)
    session = _open_session(snap, "cache-heal")
    session.add_shot(0, "shake", _analysis(snap.model_class_ids, SHOTS[0]))
    real = pool.explain

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("explain failed")

    monkeypatch.setattr(pool, "explain", boom)
    with pytest.raises(RuntimeError, match="explain failed"):
        session.add_shot(1, "shake", _analysis(snap.model_class_ids, SHOTS[1]))
    monkeypatch.setattr(pool, "explain", real)
    assert len(session.observations) == 1
    for index in range(1, len(SHOTS)):
        session.add_shot(index, "shake", _analysis(snap.model_class_ids, SHOTS[index]))
        assert session.values[-1] == _batch_value(snap, "cache-heal", session.observations)


def test_a_broken_builder_is_rebuilt(registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    session = _open_session(snap, "cache-broken")
    session.add_shot(0, "shake", _analysis(snap.model_class_ids, SHOTS[0]))
    assert session._evidence is not None
    session._evidence.broken = True
    session.add_shot(1, "shake", _analysis(snap.model_class_ids, SHOTS[1]))
    assert session.values[-1] == _batch_value(snap, "cache-broken", session.observations)


@pytest.mark.parametrize("how", ["decision", "aborted", "fault"])
def test_closing_releases_the_cache(registry_template: Path, how: str) -> None:
    snap = _snapshot(registry_template)
    if how == "decision":
        session = _session(snap, "cache-close", [2, 2])
        assert session.closed
    else:
        session = _open_session(snap, "cache-close")
        session.add_shot(0, "shake", _analysis(snap.model_class_ids, SHOTS[0]))
        assert session._evidence is not None
        session.final_state = how
    assert session._evidence is None


def _image_paths(root: Path) -> list[str]:
    conn = sqlite3.connect(root / "inspections.db")
    return [r[0] for r in conn.execute("SELECT image_path FROM shots WHERE image_path IS NOT NULL")]


def test_image_name_is_counter_bag_id_without_date(
    tmp_path: Path, registry_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The wall clock may jump back to 1970: folder and name go by `seq` only.
    import inference.datalog as datalog
    import inference.session as session_module

    monkeypatch.setattr(session_module, "now_iso", lambda: "1970-01-01T00:00:00.000+00:00")
    monkeypatch.setattr(datalog, "now_iso", lambda: "1970-01-01T00:00:00.000+00:00")
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    session = _session(snap, "insp-name", [2])
    log.start(session)
    log.shot(session.record)  # type: ignore[attr-defined]
    assert log.finish(session, LogSettings())
    assert _image_paths(tmp_path) == ["images/0000000-0000999/0000001_P1_insp-name_0.jpg"]
    assert (tmp_path / "images" / "0000000-0000999" / "0000001_P1_insp-name_0.jpg").is_file()


def test_restarted_inspection_gets_a_new_counter_in_its_image_name(
    tmp_path: Path, registry_template: Path
) -> None:
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    log.start(_session(snap, "insp-again", [2]))
    assert log.mark_interrupted() == 1
    session = _session(snap, "insp-again", [2])
    assert log.start(session) == "restarted"
    log.shot(session.record)  # type: ignore[attr-defined]
    assert log.finish(session, LogSettings())
    assert _image_paths(tmp_path) == ["images/0000000-0000999/0000002_P1_insp-again_0.jpg"]


def test_old_dated_image_paths_are_still_exported(tmp_path: Path, registry_template: Path) -> None:
    import io
    import zipfile

    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    session = _session(snap, "insp-old", [2])
    log.start(session)
    log.shot(session.record)  # type: ignore[attr-defined]
    log.finish(session, LogSettings())
    # An image path in another layout (dated folder, no counter) is exported as stored.
    old = tmp_path / "images" / "2025" / "01" / "30" / "insp-old_0.jpg"
    old.parent.mkdir(parents=True)
    (tmp_path / _image_paths(tmp_path)[0]).rename(old)
    conn = sqlite3.connect(tmp_path / "inspections.db")
    with conn:
        conn.execute("UPDATE shots SET image_path=?", ("images/2025/01/30/insp-old_0.jpg",))
    names = zipfile.ZipFile(io.BytesIO(b"".join(log.export_zip()))).namelist()
    assert "images/2025/01/30/insp-old_0.jpg" in names


def test_name_part_keeps_file_names_safe() -> None:
    from inference.datalog import _name_part

    assert _name_part("P7") == "P7"
    assert _name_part("P 7/../x") == "P-7-x"
    assert _name_part("///") == "x"


# ------------------------------------------------------------------ export without the lock


def test_export_streams_pages_without_holding_the_writer_lock(
    tmp_path: Path, registry_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import json
    import threading
    import zipfile

    from inference import datalog

    monkeypatch.setattr(datalog, "EXPORT_PAGE_INSPECTIONS", 2)
    monkeypatch.setattr(datalog, "EXPORT_PAGE_SHOTS", 2)
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    names = [f"insp-a{n:03d}" for n in range(7)]
    _fill(log, snap, names)
    stream = log.export_zip()
    chunks = [next(stream)]

    # Mid-export: another thread gets `_lock` at once and logs an inspection.
    got: list[bool] = []

    def writer() -> None:
        got.append(log._lock.acquire(timeout=1.0))
        log._lock.release()
        later = _session(snap, "insp-during-export", [2])
        log.start(later)
        log.shot(later.record)  # type: ignore[attr-defined]

    thread = threading.Thread(target=writer)
    thread.start()
    thread.join(timeout=5)
    assert got == [True] and log.healthy
    chunks += list(stream)

    archive = zipfile.ZipFile(io.BytesIO(b"".join(chunks)))
    assert archive.namelist()[:3] == ["export_info.json", "inspections.csv", "shots.jsonl"]
    info = json.loads(archive.read("export_info.json"))
    assert (info["inspections"], info["shots"], info["seq_last"]) == (7, 7, 7)
    shots = [json.loads(line) for line in archive.read("shots.jsonl").decode().splitlines()]
    assert [s["inspection_id"] for s in shots] == names, "seq order, nothing after the summary"
    rows = archive.read("inspections.csv").decode().splitlines()
    assert len(rows) == 1 + 7 and rows[0].startswith("id,created_at")
    assert sum(1 for n in archive.namelist() if n.endswith(".jpg")) == 7
    assert _info(log, since_seq=7)["inspections"] == 1  # the one logged meanwhile


# ------------------------------------------------------------------ corrupt database at start


def _logged(directory: Path, snap: Snapshot, names: list[str]) -> DataLog:
    log = DataLog(directory)
    _fill(log, snap, names)
    return log


def _backup(source: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True)
    src = sqlite3.connect(source)
    dst = sqlite3.connect(target_dir / "inspections.db")
    with dst:
        src.backup(dst)
    src.close()
    dst.close()


def _smash(db: Path) -> None:
    data = bytearray(db.read_bytes())
    assert len(data) > 4096
    for offset in range(4096, len(data), 4096):
        data[offset + 8 : offset + 200] = b"\xff" * 192
    db.write_bytes(bytes(data))


def test_a_corrupt_log_is_moved_aside_and_the_newest_good_backup_restored(
    tmp_path: Path, registry_template: Path
) -> None:
    from inference.datalog import SEQ_GAP

    snap = _snapshot(registry_template)
    log_dir, backups = tmp_path / "log", tmp_path / "backup"
    log = _logged(log_dir, snap, ["insp-a000", "insp-a001"])
    _backup(log.db_path, backups / "000001_2025-01-01")
    _fill(log, snap, ["insp-a002"])
    _backup(log.db_path, backups / "000002_2025-01-02")
    (backups / "000003_2025-01-03").mkdir()
    (backups / "000003_2025-01-03" / "inspections.db").write_bytes(b"not a database at all")
    (backups / ".incoming-000004_2025-01-04").mkdir()  # a backup in progress: never a source
    _fill(log, snap, ["insp-a003"])
    log.close()
    _smash(log.db_path)

    again = DataLog(log_dir, backup_dir=backups)
    assert again.healthy, again.last_error
    assert {r["id"] for r in again.list_rows()} == {"insp-a000", "insp-a001", "insp-a002"}
    aside = sorted(p.name for p in log_dir.glob("inspections.db.corrupt-*"))
    # quick_check checkpoints the WAL on close (as every open does); -wal/-shm that remain
    # anyway move along under the same name.
    assert aside == ["inspections.db.corrupt-1", "inspections.db.corrupt-1.json"]
    assert len(again.warnings) == 1 and "000002_2025-01-02" in again.warnings[0]
    session = _session(snap, "insp-after", [2])
    again.start(session)
    row = again.list_rows(limit=1)[0]
    assert row["id"] == "insp-after" and row["seq"] > SEQ_GAP, "no seq of the lost time is reused"
    assert not list(log_dir.glob(".inspections.db.restore.tmp*"))


def test_only_complete_backups_are_restored(tmp_path: Path, registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    log_dir, backups = tmp_path / "log", tmp_path / "backup"
    log = _logged(log_dir, snap, ["insp-b000"])
    _backup(log.db_path, backups / "000001_2025-01-01")  # no failure marker: usable
    _fill(log, snap, ["insp-b001"])
    _backup(log.db_path, backups / "000002_2025-01-02")
    (backups / "000002_2025-01-02" / "COMPLETE.json").write_text("{}\n")
    _fill(log, snap, ["insp-b002"])
    _backup(log.db_path, backups / "000003_2025-01-03")
    (backups / "000003_2025-01-03" / "FAILED.txt").write_text("captures not backed up\n")
    _backup(log.db_path, backups / ".incoming-000004_2025-01-04")
    (backups / "000005_2025-01-05").mkdir()
    (backups / "000005_2025-01-05" / "COMPLETE.json").write_text("{}\n")  # without inspections.db
    log.close()
    _smash(log.db_path)

    again = DataLog(log_dir, backup_dir=backups)
    assert {r["id"] for r in again.list_rows()} == {"insp-b000", "insp-b001"}
    assert "000002_2025-01-02" in again.warnings[0]
    again.close()

    # Without the newer one, the older backup is used.
    shutil.rmtree(backups / "000002_2025-01-02")
    _smash(again.db_path)
    third = DataLog(log_dir, backup_dir=backups)
    assert {r["id"] for r in third.list_rows()} == {"insp-b000"}


def test_without_backup_a_corrupt_log_starts_empty_and_says_so(tmp_path: Path) -> None:
    (tmp_path / "inspections.db").write_bytes(b"\0" * 100 + b"garbage" * 500)
    log = DataLog(tmp_path, backup_dir=tmp_path / "no-backups")
    assert log.healthy and log.list_rows() == []
    assert (tmp_path / "inspections.db.corrupt-1").read_bytes().endswith(b"garbage")
    assert "no backup" in log.warnings[0]
    # A second corruption gets the next number; the note of the first stays.
    log.close()
    (tmp_path / "inspections.db").write_bytes(b"broken again" * 400)
    log = DataLog(tmp_path)
    assert len(log.warnings) == 2 and (tmp_path / "inspections.db.corrupt-2").exists()
    # Acknowledged: notes removed, warnings gone (the files themselves stay).
    log.close()
    (tmp_path / "inspections.db.corrupt-1.json").unlink()
    (tmp_path / "inspections.db.corrupt-2.json").unlink()
    assert DataLog(tmp_path).warnings == []
    assert (tmp_path / "inspections.db.corrupt-1").exists()


def test_sidecars_without_their_database_are_never_applied(tmp_path: Path) -> None:
    # Power loss while moving aside: main file gone, WAL still there.
    (tmp_path / "inspections.db.corrupt-1").write_bytes(b"x")
    (tmp_path / "inspections.db-wal").write_bytes(b"stale wal")
    log = DataLog(tmp_path)
    assert log.healthy
    assert (tmp_path / "inspections.db.corrupt-1-wal").read_bytes() == b"stale wal"


def test_other_open_errors_move_nothing(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "inspections.db")
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO meta VALUES('schema_version', '99')")
    conn.commit()
    conn.close()
    log = DataLog(tmp_path)
    assert not log.healthy and "newer than this code" in str(log.last_error)
    assert not list(tmp_path.glob("inspections.db.corrupt-*"))
    assert log.warnings == []


def test_health_shows_the_recovery_and_inspections_wait_for_the_check(
    make_client: Any, station: Path
) -> None:
    from enaible2_core.station.api import HealthOut

    log_dir = station / "data" / "log"
    log_dir.mkdir(parents=True)
    (log_dir / "inspections.db").write_bytes(b"definitely not sqlite" * 300)
    client = make_client()
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.status == "degraded" and len(health.warnings) == 1
    assert "corrupt" in health.detail
    create(client)


# ------------------------------------------------------------------ leftovers at start


def test_orphan_images_of_a_crashed_finish_are_removed_and_nothing_else(
    tmp_path: Path, registry_template: Path
) -> None:
    snap = _snapshot(registry_template)
    log = DataLog(tmp_path)
    _fill(log, snap, ["insp-a000"])
    kept = _image_paths(tmp_path)
    crashed = _session(snap, "insp-crash", [2])
    log.start(crashed)
    log.shot(crashed.record)  # type: ignore[attr-defined]
    written = log._write_images(crashed)  # images written, then power loss before the UPDATE
    assert written
    orphan = tmp_path / next(iter(written.values()))[0]
    stranger = orphan.with_name("0000099_P1_insp-gone_0.jpg")  # seq without a row: kept
    stranger.write_bytes(b"x")
    wrong_id = orphan.with_name(orphan.name.replace("insp-crash", "insp-other"))  # id does not match
    wrong_id.write_bytes(b"x")
    dated = tmp_path / "images" / "2025" / "01" / "30" / "insp-old_0.jpg"  # not a counter name: kept
    dated.parent.mkdir(parents=True)
    dated.write_bytes(b"x")
    temp = orphan.with_name(f".{orphan.name}.7.0123abcd.tmp")
    temp.write_bytes(b"half")
    log.close()

    again = DataLog(tmp_path)
    assert again.interrupted_at_start == 1
    assert not orphan.exists() and not temp.exists()
    assert stranger.exists() and wrong_id.exists() and dated.exists()
    assert _image_paths(tmp_path) == kept
    assert all((tmp_path / p).exists() for p in kept)


def test_images_of_inspections_open_at_backup_time_stay(tmp_path: Path, registry_template: Path) -> None:
    snap = _snapshot(registry_template)
    log_dir, backups = tmp_path / "log", tmp_path / "backup"
    log = DataLog(log_dir)
    session = _session(snap, "insp-open-at-backup", [2])
    log.start(session)
    log.shot(session.record)  # type: ignore[attr-defined]
    _backup(log.db_path, backups / "000001_2025-01-01")
    log.finish(session, LogSettings())  # after the backup: image and outcome only in the original
    detail = log.detail("insp-open-at-backup")
    assert detail is not None
    image = log_dir / detail["shots"][0]["image_path"]
    log.close()
    _smash(log.db_path)
    again = DataLog(log_dir, backup_dir=backups)
    row = again.detail("insp-open-at-backup")
    assert row is not None and (row["decision"], row["reason"]) == ("fault", "restored")
    assert image.exists(), "its outcome is in the file moved aside"


def test_start_removes_only_provable_leftovers(make_client: Any, station: Path) -> None:
    captures = station / "data" / "captures"
    (captures / "90").mkdir(parents=True)
    (captures / "90" / "c1.jpg").write_bytes(b"jpg")
    (captures / "90" / "c1.json").write_text("{}")
    (captures / "90" / "orphan.jpg").write_bytes(b"jpg")  # image without sidecar: kept
    temp_capture = captures / "90" / ".c2.json.7.0123abcd.tmp"
    temp_capture.write_text("half")
    attic = captures / ".deleted-91-1234"
    attic.mkdir()
    (attic / "x.jpg").write_bytes(b"jpg")
    config = station / "config"
    config.mkdir(parents=True)
    temp_config = config / ".station.toml.1.89abcdef.tmp"
    temp_config.write_text("half")
    old_previews = station / "data" / "cache" / "previews"
    old_previews.mkdir(parents=True)
    (old_previews / "a.jpg").write_bytes(b"x")
    incoming = station / "models" / "bundles" / ".incoming-half"
    incoming.mkdir()
    not_ours = config / "notes.tmp"  # not an atomic_write_bytes name: kept
    not_ours.write_text("x")

    client = make_client()
    service = client.app.state.service
    import time

    deadline = time.monotonic() + 5
    while attic.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert service.datalog.started.is_set()
    assert not temp_capture.exists() and not temp_config.exists()
    assert not attic.exists() and not old_previews.exists() and not incoming.exists()
    assert (captures / "90" / "c1.json").exists() and (captures / "90" / "orphan.jpg").exists()
    assert not_ours.exists()
