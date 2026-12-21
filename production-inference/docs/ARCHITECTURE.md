# Architecture

The service evaluates each image against the bag's bill of materials. It combines
evidence across images and reports missing, extra or unexpected parts. It runs
unattended in Docker on the GPU workstation.

```
GUI host                              Workstation
 GUI ── HTTP :8000 ───────────────►   production-inference   GPU work, data log, config, registry
  camera, shaker, traffic light        └─ /training/* proxy ─► production-training :8100
                                       volumes /station/{config,models,data}
```

The GUI communicates only with this service. Services can start in any order.
Clients retry and servers report their state through `/health`. The shared API
contract lives in `enaible2_core.station.api`.

## Modules

`inference/` holds the building blocks (pipeline, session, data log, captures, watchdog),
`app/` the running service:

| Module | Job |
|---|---|
| `app/server.py` | HTTP routes, a thin adapter |
| `app/service.py` | wires the parts together, background threads, `/health`, config, catalog |
| `app/model_host.py` | the model on the GPU: load, unload for training, activate, roll back, smoke test |
| `app/inspections.py` | open inspections, shots, reading the data log |
| `app/teach_in.py` | teach-in captures, part images, capture export |
| `app/after_training.py` | automatic model activation and shutdown after training |
| `app/gpu_share.py`, `app/training_proxy.py`, `app/power.py` | GPU locks shared with training, its API, power-off requests |

## One shot

1. SAM3 (`inference/detector.py`) with checkpoint, operating point and resolution
   from the bundle's `sam3.ref.json`. The checkpoint hash is checked, and a load with more
   than 2 % missing parameters is refused.
2. Crops with `enaible2_core.geometry.extract`, using the crop spec derived from the
   checkpoint, exactly as in training.
3. Classifier (`inference/classifier.py`) in fp32. The optional Mahalanobis crop
   confidence (`p_valid`) is logged but never used in a decision.
4. Calibration: `softmax(logits / T)` with the temperature of the pool policy.
5. The evidence pool (`inference/session.py`) combines predictions across shots.
   The default computation (`enaible2_core.bag.complete`) evaluates every hypothesis.
   Larger orders use the folded computation with sampled candidates. If neither
   method fits, inspection creation fails with `422 order_too_large`. The session
   stores `Q(c*)` for each shot as it arrives. `pool.rule_step` decides whether to
   accept the bag, reject it or request another shot.

Steps 1 to 4 run under `gpu_lock`; the pool runs outside it.

## Decision rule

A bag is accepted early once `Q >= accept_at` on a still whose own part count is right.
Frames taken while shaking count as evidence but never accept early. A shot with the wrong
part count adds nothing to `Q`. There is no early reject: after `max_shots` the result is
`count-failures` if no shot showed the right part count, `final-accept` if
`Q >= final_at`, otherwise `final-reject`. The thresholds are fixed per station (`[pool]` in
`station.toml`). Transport and hardware problems are faults (`503`, `aborted`/`fault`),
never a reject.

## State

| State | Where | Lifetime |
|---|---|---|
| Inspections in progress | process memory | lost on restart; the GUI starts again |
| Data log | `/station/data/log/inspections.db` and images | images under a quota, rows until disk or `db_quota_gb` demands |
| Boot counter | `/station/data/boot.json` | permanent |
| Watchdog journal | `/station/data/log/watchdog.jsonl` | permanent, one line per restart |
| Station config | `/station/config/station.toml` and `.last-good` | permanent |
| Models | `/station/models`: bundles, `active` symlink, activation log | permanent |
| Teach-in captures | `/station/data/captures/<class_id>/` | until deleted by the operator |

All writes are atomic (temp file, fsync, rename, fsync of the directory). Writes from the
GUI carry client ids and are idempotent.

The sprite of a teach-in capture is cut when the capture is stored, with the same cut-out
code the training corpus uses (`enaible2_core.assets.cutout`), and written before the sidecar. The GUI thumbnail shows that
sprite; training uses the same file (hash checked).

## Ordering without a clock

The workstation clock can drift or jump backward. Decisions use sequence numbers. Every
inspection and shot row gets `seq` from a counter in the log, plus `boot_seq` and `mono_s`.
Lists, export and deletion go by `seq`; `created_at` is for information only.
`GET /log/export.zip?since_seq=N` exports what came after N.

## Data log

One SQLite database in WAL mode with `synchronous=FULL`: an inspection the GUI has shown
must survive a power cut. Writes go through one connection under `DataLog._lock`, held only
for short statements. Reads and exports use their own connections and read page by page,
so they never block inspections or WAL checkpoints. Data-log errors never fail an
inspection; they show up as `degraded` until the next write succeeds.

Images are kept for every reject, fault and abort, and for a share of accepts. The disk
guard deletes accepted images first, then other images, then the oldest finished
inspections, until the quotas and free-space limits hold again. Teach-in captures are never
deleted automatically.

At start `PRAGMA quick_check` checks the file. A corrupt database is moved aside (never
deleted), the newest usable backup from `PROD_BACKUP_DIR` is restored, and the counters
jump past everything known so numbers are never reused. A warning stays in `/health` until
the operator removes the note file.

## Start without a model

A fresh station has an empty registry. `/health` reports the missing model; captures, the
training proxy, the exports and the catalog mirror work. With `PROD_SAM3_CHECKPOINT` set,
SAM3 is loaded alone so the first parts can be segmented. After the first successful
training job, the service tries to activate the candidate.

## Exclusive training

The station has one GPU. The loader thread checks every second, without waiting, whether
training holds `training.lock` (`app/gpu_share.py`, `enaible2_core.station.gpu`).

- When training starts, the pipeline is unloaded between two shots, `inference.lock` is
  released and open inspections are closed as `aborted`/`training`.
- While training runs, nothing loads. `/health` reports `inspection_blocked: "training"`;
  inspections, captures, activation and rollback answer `409 training_running`.
- When training ends, inference reloads the model. It tries to activate the latest
  successful job's candidate if it has never been active. If the smoke test fails,
  the current model stays active. Automatic shutdown requires a pending request,
  successful activation and [host support](CONFIGURATION.md#environment-variables).

A failed load is retried with backoff and never switches to another model; `/health` shows
the reason until someone activates another model in the GUI.

## Locks

Every lock has a rank. A thread holding a lock only takes locks of higher rank, which rules
out deadlocks. `tests/test_locks.py` checks this on every API path.

| Rank | Lock | Protects |
|---|---|---|
| 1 | `admin_lock` | loading, unloading, activation, rollback, `PUT /config` |
| 2 | flock `gpu/inference.lock` | the GPU against training |
| 3 | flock `models/.lock` | registry changes (also used by training) |
| 4 | `gpu_lock` | all GPU work |
| 5 | `sessions_lock` | the table of open inspections |
| 6 | `session.lock` | one inspection |
| 7 | `DataLog._lock` | the write connection |
| 8 | `captures.lock`, render slots, policy cache, watchdog, `GpuShare._guard` | their own object |

`inference.lock` is only taken under `admin_lock` and never with waiting, and it is held for
as long as a model is loaded. Inference only tests `training.lock`. Training is the only
side that waits, and only for `inference.lock` while holding `training.lock`, so there is no
deadlock between the processes either.

Never under a lock: HTTP calls, data-log image files, exports, the catalog mirror. A shot
waiting for `gpu_lock` counts against its deadline.

## Watchdog

Every stretch of GPU work runs inside `watchdog.busy()`, and the background threads send a
heartbeat. GPU work past its limit (`PROD_STALL_*`) or a dead or silent thread ends the
process with exit code 70, since a hung CUDA call cannot be canceled. Docker restarts it.
`/health/live` answers 503 from that moment.

## Model activation

The service verifies the bundle and runs a smoke test in a second pipeline.
It uses `PROD_SMOKE_IMAGE` if configured, then falls back to the newest capture
with a detection or a blank image. A blank image only checks that the detector
and classifier run.

On success the service switches `active` atomically and replaces the running pipeline.
A failure or crash during the test leaves `active` unchanged. Once the registry logs a
rejection, automatic activation skips that bundle.

## Tests

`pytest` covers every route against the core models with a fake pipeline and a small real
registry, plus the data log, disk guard, watchdog, replay, config, lock order, exclusive
training and the start without a model. `scripts/replay_log.py` replays logged decisions
under other settings from the stored evidence.
