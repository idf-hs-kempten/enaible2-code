# Deployment

Docker runs production-inference alongside production-training on the GPU workstation
and restarts it automatically. The services can start in either order. The GUI connects
on port 8000 and checks `GET /health` for the current state.

The HTTP API assumes a trusted station network. It uses plain HTTP and accepts
administrative requests without application-level authentication. Keep the
default loopback binding for local use. For a separate station computer, bind
to the station-facing interface and restrict port 8000 to that computer using
network isolation or firewall rules.

## 1. Build (online, once)

Before building, [verify GPU access](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)
on the workstation. Both commands should list your GPU. The training service requires
driver version 580 or newer.

```bash
nvidia-smi
docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi
```

Build from the repository root.

```bash
cd production-inference
docker build --build-context core=../core \
    --build-arg STATION_VERSION=1.0.0 -t enaible2-inference:1.0.0 .
# or, from the repository root: STATION_VERSION=1.0.0 docker compose build
docker save enaible2-inference:1.0.0 | gzip > enaible2-inference-1.0.0.tar.gz   # for an offline host
```

- Base `nvidia/cuda:12.8.1-base-ubuntu24.04`, Python 3.12; all Python packages from
  `uv.lock`, torch 2.8.0 / torchvision 0.23.0 cu128. The host needs a recent NVIDIA
  driver and the NVIDIA container toolkit.
- The SAM3 source is cloned at build time at the commit the core is tested with
  (`core/scripts/fetch_sam3.sh`); `ENAIBLE2_SAM3_SRC` points at it. SAM3 is licensed by
  Meta under the SAM License. Weights are not included: download a checkpoint
  (e.g. `facebook/sam3` on Hugging Face) or use your fine-tuned one.
- Runs as user `station` (uid/gid 10001 in the image; compose sets `STATION_UID` /
  `STATION_GID`). Healthcheck: `/health/live`, 503 once the watchdog decided to end the
  process.

Nothing is fetched at runtime (`HF_HUB_OFFLINE=1`, empty `TORCH_HOME`, the classifier is
built with `weights=None`, SAM3 with `load_from_HF=False`).

## 2. Volumes

| Mount | Content |
|---|---|
| `/station/config` | `station.toml` (written with defaults on first start), `station.toml.last-good` |
| `/station/models` | the model registry (below), shared with production-training |
| `/station/data` | `captures/` (shared with training), `log/`, `cache/` |
| `/station/power` | optional tmpfs for the power-off handshake (`request.json`, `jetson-off.json`) |
| `/station/gpu` | tmpfs with the GPU locks, shared with training (`training.lock`, `inference.lock`) |

All of them must be writable by the container user (`STATION_UID`/`STATION_GID`).

Registry layout:

```
/station/models/
    bundles/<YYYYmmdd-HHMMSS>_<hash8>/   manifest.json classifier.pt sam3.ref.json
                                         pool_policy.json evidence-synth.npz classes.json metrics.json
    sam3/<checkpoint>.pt
    active -> bundles/<id>               (repaired at start if missing or dangling)
    factory                              id of the fallback bundle (optional)
    activations.jsonl
```

## 3. First start

On a fresh station, put `sam3.pt` in `<root>/weights/` and set
`SAM3_CHECKPOINT=/station/weights/sam3.pt` in `.env`. With an empty registry, `/health`
reports `status: "error"`, `ready: false` and `no model installed yet`. Docker checks
`/health/live`, so the container can still be healthy. Once `detail` includes
`captures are segmented with SAM3 only`, teach parts in the GUI and start training.
If the first model fails the activation test, inspection remains unavailable.

To use a model trained elsewhere, build a registry from its files.

```bash
uv run --no-sync python scripts/build_dev_registry.py --root /station/models \
    --classifier classifier.pt --evidence evidence-synth.npz --sam3 sam3.pt --classes classes.json
```

Then, from the repository root (`compose.yaml`, settings in `.env`, see README.md):

```bash
STATION_VERSION=1.0.0 docker compose up -d
docker compose logs -f inference
```

Expected in the log: `SAM3 …: N/N parameters loaded, 0 missing`, `classifier …`, and
`serving <bundle> on cuda (policy …, accept_at=…, final_at=…)`.

## 4. Verification

```bash
curl -s http://<workstation-ip>:8000/health/live                      # {"ok":true}
curl -s http://<workstation-ip>:8000/health | python3 -m json.tool    # status, bundle_id, device
curl -s http://<workstation-ip>:8000/catalog | head -c 300            # classes with part numbers
curl -s http://<workstation-ip>:8000/config  | python3 -m json.tool   # config + accept_at/final_at
# one inspection with an image of your own:
curl -s -X PUT http://<workstation-ip>:8000/inspections/check-0001 -H 'content-type: application/json' \
     -d '{"inspection_id":"check-0001","bag_id":"BAG-001","bom":[{"class_id":1,"qty":2}]}'
curl -s -X PUT http://<workstation-ip>:8000/inspections/check-0001/shots/0 -F image=@bag.jpg -F kind=still
```

`/health.status`: `starting` (loading, data log being checked, or training has the GPU),
`error` (no model or a failed load, with the reason in `detail`), `degraded` (serving, but: CPU, config error, data-log
error, low disk, warnings), `ready`.

## 5. Models: activation and rollback

The training service installs candidate bundles in `/station/models/bundles/`.
Inference tries to activate the latest successful job's candidate if it has never
been active. You can also activate a bundle in the GUI.

- `POST /models/{bundle_id}/activate` → deep verification (every file hash, weights
  hash, SAM3 hash), a smoke test in a second pipeline (image: `PROD_SMOKE_IMAGE`, else the
  newest capture with a detection, else a blank image), then an atomic switch of `active`
  and a swap of the running pipeline without restart. If the test fails, `active` remains unchanged
  and the service returns `409 smoke_test_failed`.
- `POST /models/rollback` reactivates the previously active bundle (same smoke test).
- Inspections running during a switch get `409 bundle_changed`; the GUI starts them again.
- If the active bundle cannot be loaded, `/health` reports `error` and loading is retried
  with backoff until someone activates another model; only a missing or dangling
  `active` link is repaired automatically.

The same operations exist in `enaible2_core.bundle.Registry`.

## 6. Troubleshooting

| Symptom | Cause / action |
|---|---|
| `error`, `CUDA requested but not available` | Driver / container toolkit / `NVIDIA_VISIBLE_DEVICES`. `PROD_ALLOW_CPU=1` serves (slowly) meanwhile. |
| `error`, `no model installed yet` | Empty registry. Set `PROD_SAM3_CHECKPOINT` to teach parts, or install a bundle. |
| `error`, `SAM3 checkpoint … does not match the bundle` | Wrong or damaged `sam3/*.pt`; restore it (hash in `sam3.ref.json`). |
| `error`, `model … cannot be loaded … no automatic switch` | The active bundle does not load; reason in `detail`. Fix the cause (it keeps retrying) or activate another model. |
| `degraded`, `configuration error` | `station.toml` invalid (last valid copy in use), a refit was refused, or a `PROD_*` value unparsable. |
| `degraded`, `data log: …` | SQLite or image write failed (disk?). Inspections continue. |
| `degraded`, `data log database was corrupt …` (`warnings`) | Moved aside as `inspections.db.corrupt-<N>`, newest backup restored or a new log started. Check the disk; acknowledge by deleting `inspections.db.corrupt-<N>.json`. |
| `starting`, `data log database is being checked` | `PRAGMA quick_check` at start; inspections answer `503 not_ready` meanwhile. |
| `degraded`, `only N GB free` / `storage critical` | Below `[log].min_free_gb` / `critical_free_gb`. See `disk` in `/health`; captures are never deleted automatically. |
| `/health.restarts` > 0 | The watchdog ended the process; reasons in `/station/data/log/watchdog.jsonl`. |
| Shots answer `503 timeout` | GPU busy longer than `PROD_SHOT_DEADLINE_S`. The GUI repeats the request. |
| `starting`, `Inspection not possible – training is running` | A training job has the GPU; inspection, captures and activation answer `409 training_running` until it ends. If this persists without a job, a stale process holds `training.lock`; restart the host. |
| `degraded`, `GPU locks missing` (`warnings`) | The GPU lock directory is not mounted. Inspection works, training cannot coordinate. |
| `error`, `inference.lock is held by another process` | A second inference service on the same lock directory. Stop it. |
| `/training/*` → `503 training_unreachable` | production-training down or `PROD_TRAINING_URL` wrong. Inspection is unaffected. |
| Replay the log under other settings | `python scripts/replay_log.py /station/data/log/inspections.db --registry /station/models --w-out 0.05 0.02 --truth correct` |
| Export | `GET /log/export.zip?since_seq=<last exported seq>&images=true`; teach-in captures: `GET /captures/export.zip` (with `SHA256SUMS`/`manifest.json`). |
