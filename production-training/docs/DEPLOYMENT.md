# Deployment

production-training runs on the workstation next to production-inference and uses the
same GPU. Jobs that start from ImageNet need network access on the first run unless
you [cache the weights](DATASETS.md#bootstrap-the-first-model) in advance.

## Build

From the directory that contains `core/`, `train/` and `production-training/`:

```bash
cd production-training
C=$(git rev-parse HEAD)
docker build -t enaible2-training:dev \
    --build-context core=../core --build-context train=../train \
    --build-arg ENAIBLE_CODE_COMMIT=$C --build-arg PTRAIN_CODE_COMMIT=$C \
    --build-arg ENAIBLE_CORE_COMMIT=$C .
```

The image is based on CUDA 12.8, but torch in the stage environment (`train/uv.lock`, torch
2.14) brings its own CUDA 13.0 libraries, so the host needs NVIDIA driver 580 or newer.
It contains two environments: `/opt/train/.venv` with the ML
pipeline (`train/`: torch, Lightning, Hydra), in which every stage runs as a subprocess,
and `/opt/production-training/.venv` with the service, which does not load torch. The
build imports every stage module in the stage environment, so an incomplete `train/`
fails the build. The SAM3 source is cloned at the pinned commit (`ENAIBLE2_SAM3_SRC`);
SAM3 weights are not included.

## Volumes

| Host | Container | Mode |
|---|---|---|
| `<root>/config` | `/station/config` | ro |
| `<root>/models` | `/station/models` | rw (registry, shared with inference) |
| `<root>/data/captures` | `/station/data/captures` | ro |
| `<root>/datasets` | `/station/datasets` | ro, see [DATASETS.md](DATASETS.md) |
| `<root>/corpus` | `/station/corpus` | rw |
| `<root>/work` | `/station/work` | rw (jobs, state, `stage-outputs/`) |
| `<root>/cache` | `/station/cache` | rw (`TORCH_HOME`) |
| `<root>/weights` | `/station/weights` | ro (SAM3 checkpoint until the first model) |
| `/run/enaible2/gpu` | `/station/gpu` | rw, tmpfs shared with inference; recreated at boot by tmpfiles.d (README) |

The SAM3 checkpoint must be readable inside the container: `<root>/weights/sam3.pt`
with `SAM3_CHECKPOINT=/station/weights/sam3.pt` in `.env`. The first job copies it into the
registry (`models/sam3/`); later bundles reference that copy.

## Run

From the repository root, together with inference (`compose.yaml`):

```bash
docker compose up -d
docker compose exec training python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8100/health').read().decode())"
```

Port 8100 is not published; inference forwards `/training/*` to it. `TRAINING_SHM` sets
`shm_size`, at least 8 GB (data loader workers pass batches through `/dev/shm`).

## Expected duration

A job with about 70 classes (50,000 training scenes) takes a few hours on an RTX
5090-class GPU when it continues from a factory bundle (`anchor_epochs`, default 5), and
longer when it trains from ImageNet (`epochs`, default 8). The GUI estimates the remaining
time from `training/stages.py`, previous runs and the current job's progress.
On other GPUs the first estimate uses `PTRAIN_JOB_BUDGET_S` until the first stage
has been measured.
