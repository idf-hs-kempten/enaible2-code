# Configuration

Two sources:

- **Environment (`PTRAIN_*`)**: how the container is set up. Set in the compose file.
- **`station.toml`** (`/station/config/station.toml`): read at every job start and frozen
  into the job (`work/jobs/<id>/job.json`), so a resumed job keeps its numbers. If the file
  is missing or invalid, the defaults apply and `/health` reports `config_error`.

## Environment

### Paths

All paths default to locations under `PTRAIN_STATION_ROOT`. You can override each path independently.

| Variable | Default | Meaning |
|---|---|---|
| `PTRAIN_STATION_ROOT` | `/station` | Root of the station volumes |
| `PTRAIN_CONFIG_FILE` | `<root>/config/station.toml` | Station configuration (read only) |
| `PTRAIN_MODELS_DIR` | `<root>/models` | Bundle registry shared with inference; candidates are installed here |
| `PTRAIN_CAPTURES_DIR` | `<root>/data/captures` | Teaching captures written by inference (read only) |
| `PTRAIN_DATASETS_DIR` | `<root>/datasets` | Backgrounds and optional datasets, see [DATASETS.md](DATASETS.md) |
| `PTRAIN_CORPUS_DIR` | `<root>/corpus` (`<root>/corpus-fake` with `PTRAIN_FAKE_STAGES=1`) | Persistent synthetic corpus (`v<N>/`, `current`, `rounds.json`) |
| `PTRAIN_WORK_DIR` | `<root>/work` | Jobs (`jobs/`) and state (`state/`) |
| `PTRAIN_CACHE_DIR` | `<root>/cache` | `torch`, `huggingface`, `xdg` caches |
| `PTRAIN_SAM3_CHECKPOINT` | – | SAM3 weights when no active bundle provides them (`[sam3] checkpoint` wins) |
| `PTRAIN_STAGE_ROOT` | `/opt/train` | Root of `train/` (`conf/`); working directory of the ML stages |
| `PTRAIN_STAGE_PYTHON` | `<stage root>/.venv/bin/python` | Interpreter of the `train` environment; every stage runs in it |

### GPU

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_VISIBLE_DEVICES` | compose: `0` | The station GPU; inside the container it is `cuda:0` |
| `PTRAIN_CUDA_DEVICES` | – | Only if the container sees several GPUs: the one to use |
| `PTRAIN_GPU_LOCK_DIR` | `<root>/gpu` | GPU locks shared with inference (`training.lock`, `inference.lock`). A job holds both from start to end; without the directory a real job fails |
| `PTRAIN_GPU_LOCK_WAIT_S` | `900` | How long a job waits for inference to release the GPU |
| `PTRAIN_SAM3_PARALLEL` | `4` | SAM3 shards on the GPU during the corpus update (about 7 GiB each); fewer on out-of-memory |
| `PTRAIN_DATAGEN_WORKERS` | `16` | Scene-rendering processes (about 0.85 GB RAM each); `0` = the default |

### Limits

| Variable | Default | Meaning |
|---|---|---|
| `PTRAIN_MIN_FREE_GB` | `60` | Preflight: free space under `work/` |
| `PTRAIN_STAGE_MIN_FREE_GB` | `15` | Disk guard before and during every stage: finished jobs are stripped to their reports first; if that is not enough the job is paused (`interrupted`) |
| `PTRAIN_DISK_CHECK_S` | `60` | Interval of the disk guard during a stage |
| `PTRAIN_STALL_S` | `1800` | A stage whose log and work directory stay unchanged this long is stopped; resumed automatically once, failed the second time. `corpus` and `train` get twice the value |
| `PTRAIN_STALL_<STAGE>_S` | | Per stage, e.g. `PTRAIN_STALL_TRAIN_S=7200`; `0` disables it |
| `PTRAIN_TIMEOUT_<STAGE>_S` | 1–72 h | Timeout per stage (emergency brake, not a forecast) |
| `PTRAIN_JOB_BUDGET_S` | `43200` | Job duration shown on a GPU other than the reference GPU until a stage has been measured |
| `PTRAIN_REFERENCE_GPU` | `RTX 5090` | Part of the GPU name the stage defaults were measured on |
| `PTRAIN_KEEP_JOB_DIRS` | `5` | Newest job directories kept complete; older ones keep logs and reports |
| `PTRAIN_KEEP_CANDIDATES` | `3` | Never-activated candidates kept in the registry |
| `PTRAIN_CORPUS_KEEP_VERSIONS` | `2` | Corpus versions kept after a success (plus any a pending job trains on) |
| `PTRAIN_KILL_GRACE_S` | `20` | Cancel: SIGTERM to the process group, SIGKILL after this many seconds |
| `PTRAIN_CANCEL_WAIT_S` | `3` | How long `POST /jobs/{id}/cancel` waits before answering |

### Development

| Variable | Default | Meaning |
|---|---|---|
| `PTRAIN_FAKE_STAGES` | `0` | `1`: fast stand-ins for the ML stages; a valid candidate bundle is still built. Their corpus goes to `<root>/corpus-fake`; their bundles land in the registry like real ones, so use a separate station root for them |
| `PTRAIN_FAKE_STAGE_SECONDS` | `0.2` | Duration of each stand-in |
| `PTRAIN_CORPUS_SCENES` | – | Test runs only: `<train>,<cal>` scenes instead of `[corpus]` |
| `PTRAIN_TRAIN_OVERRIDES` | – | Space-separated Hydra overrides for training (e.g. `data.num_workers=8`) |
| `PTRAIN_HOST`, `PTRAIN_PORT` | `0.0.0.0`, `8100` | HTTP listener |
| `PTRAIN_LOG_LEVEL` | `INFO` | Service log level |
| `ENAIBLE_CODE_COMMIT`, `PTRAIN_CODE_COMMIT`, `ENAIBLE_CORE_COMMIT` | `unknown` | Code states of `train`, this service and `core`, recorded in every candidate bundle |

## `station.toml` and `training.toml`

`station.toml` holds the sections shared with inference (`[teach]`, `[pool]`, `[corpus]`,
`[training]`); its schema is `enaible2_core.station.config.StationConfig`. From
`[training]` the service takes:

| Key | Default | Meaning |
|---|---|---|
| `anchor_epochs` | `5` | Epochs when the job continues from the factory bundle (`models/factory`); more than the recipe's warmup (1) or exactly 1 |
| `epochs` | `8` | Epochs when starting from ImageNet. The preflight check accepts 1 or a value above the 4 warmup epochs. |
| `ema_decay` | `0.999` | EMA of the weights; the averaged model is shipped. `"none"`: the raw weights |

`training.toml` sits next to it and is read only by this service. Both files are
optional; missing values use the defaults.

## The training recipe

The recipe (backbone, resolution, augmentation, optimizer) is the Hydra configuration of
`train/` (`conf/experiment/station-full.yaml`, `station-anchor.yaml`). The service sets
only what belongs to the job: columns, corpus version, evaluation sets, epochs, EMA and
the output directory. Further changes go through `PTRAIN_TRAIN_OVERRIDES` or into the
experiment files.

### `[sam3]`: detector without a bundle

These settings apply until a bundle becomes active. Training then uses that bundle's SAM3 reference.

```toml
[sam3]
checkpoint = "/station/models/sam3/sam3.pt"
resolution = 1008
# optional, per superclass (defaults: enaible2_core.sam3.defaults.DEFAULT_OPERATING_POINT)
[sam3.operating_point.screw]
conf = 0.68
nms = 0.49
```

If you set `operating_point`, give all three superclasses (`screw`, `washer`, `nut`). The
defaults reflect our fine-tuned SAM3 checkpoint. Tune them for your checkpoint.
