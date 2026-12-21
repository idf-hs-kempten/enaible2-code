# HTTP API

The API uses plain HTTP without authentication. Any client that can reach port 8000
can change settings, switch models, delete captures and request a workstation shutdown.
Use `BIND_IP` in `.env` to bind the API to a trusted station network.

| Route | Purpose |
|---|---|
| `GET /health/live` | process alive, 503 once the watchdog tripped (Docker healthcheck) |
| `GET /health` | `HealthOut`: starting / ready / degraded / error, bundle, device, config error, disk, peers, `inspection_blocked` (`"training"`), `auto_activation`; each request also cancels a pending `jetson-off.json` |
| `GET /catalog` | classes of the active bundle with part number and description |
| `GET/PUT /config`, `POST /config/preview` | station.toml; a changed `[pool]` is refitted (409 `policy_refused` if refused) |
| `PUT /inspections/{id}` | create (idempotent); `unknown_classes` if the model lacks a class in the bill of materials (BOM); `422 order_too_large` if the BOM has too many parts or part types for the bag decision (orders of up to 17 parts pass this size check) |
| `PUT /inspections/{id}/shots/{k}` | multipart `image` + `kind` → `ShotResult`; idempotent per `(id, k)`, `?detections=true` |
| `POST /inspections/{id}/abort` | `{"reason": "...", "fault": false}` |
| `GET /inspections`, `GET /inspections/{id}`, `GET /log/export.zip` | data log |
| `PUT/DELETE /captures/{id}`, `GET/DELETE /captures?class_id=`, `GET /captures/sets`, `GET /captures/{id}/preview.jpg`, `GET /captures/{id}/thumb.jpg` | teach-in captures; `sets` lists every class with its fingerprint; `thumb` shows the cut-out part |
| `GET /sprites?class_id=`, `GET /sprites/{class_id}/{sprite_id}/{kind}.jpg` | optional factory sprites (`PROD_SPRITES_DIR`): ids of one class and the pictures, `kind` = `thumb` or `image` |
| `GET /captures/export.zip`, `GET /captures/export/info` | all teach-in captures (originals + sidecars) as a stream with `SHA256SUMS` and `manifest.json`; `info` for the space check. No lock, also while training |
| `PUT /catalog/mirror`, `GET /catalog/mirror[/info]` | mirror of the GUI catalog (`CatalogMirrorOut`): body = SQLite file (≤ 16 MB, checked with `quick_check`, else `422 invalid_catalog`); the newest 3 are kept. Also while training |
| `GET /models`, `POST /models/{id}/activate`, `POST /models/rollback` | registry, smoke test, hot swap |
| `/training/health`, `/training/jobs[/{id}[/cancel\|/resume\|/log]]` | proxy to production-training |
| `POST /station/poweroff` | `{"reason": "..."}` → 202 `PowerOffOut`; without training `workstation="off"` (the host powers off), with a queued or running job `"stays_on"`. 503 `poweroff_unavailable` without the host side (`PROD_POWER_DIR`) |

Every non-2xx answer is an `ErrorOut` (`error_code`, `detail`, `retryable`).

Training has exclusive access to the GPU. When training holds `training.lock`,
inference unloads its model between shots, releases `inference.lock` and reports
`inspection_blocked: "training"`. New inspections, further shots, new captures,
activation and rollback return `409 training_running`. The data log, catalog mirror,
training proxy and capture management remain available. Deleting captures used by
a job is restricted.

After training, inference reloads the model and checks the latest successful job
for a [candidate to activate](DEPLOYMENT.md#5-models-activation-and-rollback).

Request and response models: `enaible2_core.station.api`.
