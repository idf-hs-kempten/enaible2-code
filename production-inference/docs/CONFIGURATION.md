# Configuration

Two layers:

| Layer | Where | Who changes it | Effect |
|---|---|---|---|
| Environment (`PROD_*`) | compose file | whoever deploys | paths, GPU, limits; needs a container restart |
| `station.toml` | `/station/config/station.toml` | `PUT /config` or by hand | pool, shot sequence, teach-in, log quota; `PUT /config` applies at once, a change by hand after a restart of the service |

Neither layer can crash the service. An unparsable env value falls back to its default,
an invalid `station.toml` falls back to the last valid copy; both are reported in
`GET /health` as `config_error` (status `degraded`).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PROD_STATION_ROOT` | `/station` | Root of the station volume. The paths below default to subdirectories of it. |
| `PROD_CONFIG_PATH` | `<root>/config/station.toml` | The station config file. |
| `PROD_MODELS_DIR` | `<root>/models` | Model registry root (`bundles/`, `sam3/`, `active`, `factory`, `activations.jsonl`). |
| `PROD_CAPTURES_DIR` | `<root>/data/captures` | Teach-in captures, `<class_id>/<capture_id>.{jpg,json,sprite.png}`; read by production-training. |
| `PROD_LOG_DIR` | `<root>/data/log` | Data log: `inspections.db` (SQLite, WAL) and its images. |
| `PROD_CACHE_DIR` | `<root>/data/cache` | Generated files that may be deleted any time (capture previews, rendered sprites). |
| `PROD_POWER_DIR` | `<root>/power` | Handshake with the host for `POST /station/poweroff`: the service writes `request.json` there and a host unit powers the workstation off (use a tmpfs so a request never survives a reboot). While a training job is queued or running it writes `jetson-off.json` instead; `request.json` follows after a successful job whose candidate was activated. Missing directory → `503 poweroff_unavailable`. The host unit and the mount are not part of this repository; `compose.yaml` mounts no power directory. |
| `PROD_GPU_DIR` | `<root>/gpu` | GPU locks shared with production-training (`training.lock`, `inference.lock`), ideally a tmpfs mounted into both containers. Without it inference loads without coordinating with training and `/health` lists it in `warnings`. |
| `PROD_BACKUP_DIR` | `<root>/backup` | Read-only backups of the data log (`<NNNNNN>_<date>/inspections.db`). A corrupt `inspections.db` at start is moved aside as `inspections.db.corrupt-<N>` and the newest usable backup restored (never one with `FAILED.txt` or `.incoming-*`); without a backup a new file is created. A note stays in `/health.warnings` until `inspections.db.corrupt-<N>.json` is removed. |
| `PROD_CATALOG_MIRROR_DIR` | `<root>/data/catalog-mirror` | Copies of the GUI catalog (`PUT /catalog/mirror`): `<NNNNNN>.db` + `<NNNNNN>.json`, the newest 3. |
| `PROD_SPRITES_DIR` | `<root>/assets/sprites` | Optional, read-only factory sprites for `GET /sprites` (`<class_id>/<id>.png`, `sprites.records.json` next to the directory). Missing → empty lists. |
| `PROD_SAM3_CHECKPOINT` | unset | SAM3 checkpoint used to segment teach-in captures while no bundle is active (fresh station). Without it captures need an active model. |
| `PROD_SMOKE_IMAGE` | unset | Image for the activation smoke test; must show at least one part. Unset: the newest capture with a detection, else a synthetic blank image (only checks that the pipeline runs). |
| `PROD_DEVICE` | `cuda` | `cuda`, `cuda:N` or `cpu`. Usually the GPU is chosen with `NVIDIA_VISIBLE_DEVICES` and this stays `cuda`. |
| `PROD_ALLOW_CPU` | `0` | CUDA requested but unavailable: `0` → status `error`, retried with backoff; `1` → serve from the CPU, status `degraded`. |
| `PROD_TRAINING_URL` | `http://training:8100` | production-training, target of the `/training/*` proxy and of the `peers.training` probe. `off`/empty disables it. |
| `PROD_TRAINING_TIMEOUT_S` | `5` | Read timeout of proxied calls. |
| `PROD_TRAINING_SLOW_TIMEOUT_S` | `30` | Read timeout of `PUT /training/jobs/{id}`, `…/cancel` and `…/log`. |
| `PROD_PEER_POLL_S` | `10` | How often the service checks in the background whether training is reachable. `/health` reports the latest result. |
| `PROD_LOG_LEVEL` | `INFO` | Python log level. Logs go to stdout. |
| `PROD_STATION_VERSION` | image build arg `STATION_VERSION` | Shown in `/health.detail`. |
| `PROD_MAX_UPLOAD_MB` | `30` | Upload limit per image → `413 too_large`. |
| `PROD_SHOT_DEADLINE_S` | `30` | Deadline of one shot including the wait for the GPU → `503 timeout` (retryable; a repeat returns the result). |
| `PROD_CAPTURE_DEADLINE_S` | `60` | Longest wait for the GPU when storing a capture. |
| `PROD_SESSION_TTL_S` | `600` | An inspection untouched this long is dropped and logged as `aborted` (`expired`). A new inspection also closes all older open ones (`superseded`). |
| `PROD_JANITOR_INTERVAL_S` | `300` | Interval of the disk guard. |
| `PROD_STALL_SHOT_S` | `120` | Watchdog: GPU work of one shot running longer ends the process (exit 70). |
| `PROD_STALL_CAPTURE_S` | `180` | Watchdog limit of the detection for one capture. |
| `PROD_STALL_ADMIN_S` | `900` | Watchdog limit of model/policy swap, smoke test, one load attempt, and the start phase. |
| `PROD_STALL_THREAD_S` | `300` | A background thread silent this long, or dead, ends the process. |
| `PROD_WATCHDOG_INTERVAL_S` | `5` | How often the watchdog checks. |
| `PROD_SAM3_COMPILE` | `0` | `torch.compile` for SAM3 (slow first shot). |
| `PROD_SAM3_MAX_MISSING_FRACTION` | `0.02` | SAM3 load is refused if more than this fraction of parameters is missing from the checkpoint. |
| `PROD_VERIFY_SAM3_HASH` | `1` | Check the SAM3 checkpoint's SHA-256 against the bundle's `sam3.ref.json` at every load. |
| `PROD_CROSS_CATEGORY_NMS` | `0` | Additional mask-IoU NMS across SAM3 superclasses. Leave off unless the bundle was evaluated with it. |
| `PROD_CLASSIFIER_BATCH_SIZE` | `32` | Crops per classifier forward. |
| `PROD_CONF_SCORE_ENABLED` | `1` | Mahalanobis crop confidence (`p_valid`); observational only. |

Set in the image: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`,
`TORCH_HOME=/app/.torch` (empty), `HF_HOME=/app/.hf`, `ENAIBLE2_SAM3_SRC` (the SAM3
source fetched at build time). Nothing is downloaded at runtime.

The SAM3 checkpoint, operating point and resolution of a model come from the bundle's
`sam3.ref.json`; the classifier from the bundle.

## station.toml

Schema: `enaible2_core.station.config.StationConfig`. Every section rejects unknown keys
(retired keys are ignored). A missing file is created with the defaults on first start.

### `[pool]`: the bag decision

| Key | Default | Meaning |
|---|---|---|
| `w_out` | `0.01` | Prior factor per foreign part and foreign class: `P(c) ∝ w_out ** n_out(c) * M(c)`. 1.0 weighs every class alike. |
| `accept_at` | `0.9` | Fixed threshold for the early accept: `Q(c*)` after a counted still. |
| `final_at` | `0.55` | Fixed threshold after the last counted shot; ≤ `accept_at`. Above 0.5, so an accepted bag always has the ordered occupancy as the most probable one. |
| `accept_target` | `0.00025` | Target false accept rate for early decisions. Training warns when the measured rate on synthetic data exceeds this target. |
| `final_target` | `0.0004` | Target false accept rate for final decisions. |

`accept_at = "none"` or `final_at = "none"` fits the threshold against its target instead
(offline comparisons only).

Tune `w_out`, `accept_at` and `final_at` together on your data with `scripts/replay_log.py`.
Only still images can trigger early acceptance.

### `[inspection]`: how one bag is photographed

| Key | Default | Meaning |
|---|---|---|
| `shake_cycles` | `2` | Shake cycles after the first still. |
| `images_during_shake` | `4` | Frames taken during each shake (a still follows each shake). |
| `auto_trigger` | `true` | The GUI starts when a bag is detected on the plate. |
| `trigger_delay_s` | `2.0` | Wait after detection. |
| `result_hold_s` | `0.0` | 0 keeps the result until the bag is removed. |

`max_shots = 1 + shake_cycles * (images_during_shake + 1)` (defaults: 11), unless
`PUT /inspections` names `max_shots` itself.

### `[teach]`: capturing a new part

`exemplars` (3), `placements` (2), `shake_cycles` (2), `images_during_shake` (2).
`images_total = exemplars * placements * (1 + shake_cycles * (images_during_shake + 1))`
(defaults: 42). `PUT /training/jobs/{id}` is refused with `409 captures_incomplete` while
a new class has fewer captures than `images_total`, or none with a SAM3 detection.
`GET /captures/sets` reports each class's fingerprint, which the GUI compares with
`capture_sets` in the active bundle's manifest. `DELETE /captures?class_id=` answers
`409 training_running` while a job uses the class and `503 training_unreachable` while
training cannot tell.

### `[shaker]`, `[camera]`

Used by the GUI. The service only uses `camera.jpg_quality` (95): the JPEG quality of
captures re-encoded from a non-JPEG upload.

### `[log]`: data log

| Key | Default | Meaning |
|---|---|---|
| `quota_gb` | `1000` | Images beyond this are deleted: accepted inspections first, oldest `seq` first. |
| `ok_image_sample_rate` | `1.0` | Share of accepted inspections whose images are kept (deterministic per id). Other outcomes are always kept. |
| `min_free_gb` | `20` | Below this free space no image is written and old images, then old inspections, are deleted until `target_free_gb` is free. |
| `target_free_gb` | `40` | Deleting for space stops here. |
| `critical_free_gb` | `5` | Level `critical` in `/health`. Inspection goes on. |
| `db_quota_gb` | `20` | `inspections.db` beyond this loses its oldest inspections, accepted first. |
| `keep_inspections` | `5000` | The newest inspections are never deleted for space. |

### `[training]`, `[corpus]`

Read by production-training; the inference service only serves them.

## Pool policy resolution

A bundle ships `pool_policy.json`, made under one `[pool]` setting (its `config_hash`).
When the station's `[pool]` differs:

1. `pool_policy.<hash16>.json` in the bundle directory is used if present and coupled to
   the bundle's weights;
2. otherwise the policy is refitted from the bundle's `evidence-synth.npz`
   (`enaible2_core.bag.policy.refit`, numpy only, well under a second) and stored there.
   Fixed thresholds are kept and only measured (`source = "manual"`).
3. The refit is refused if the thresholds would reject nearly every correct
   synthetic case.

On `PUT /config` a refused refit answers `409 policy_refused`; the previous config stays.
At start or activation a refused refit falls back to the shipped policy and sets
`config_error`. `POST /config/preview` runs the same fit without changing anything.
