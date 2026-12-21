# production-training

The training service builds a classifier from teach-in images and saves it in the
model registry as a candidate. The inference service tries to activate the latest
successful job's candidate automatically. Review the [quality checks](docs/ARCHITECTURE.md#checks)
before use. You can activate a model or roll back to the previous one in the GUI.

The service queues jobs, manages GPU access and tracks progress. It runs one job at
a time and can resume after a restart. Each ML stage runs in a separate process
using the [training pipeline](../train) environment.

```
preflight ─► sprites ─► corpus update (synthetic scenes + SAM3) ─► training
          ─► synthetic logits ─► evidence-pool fit ─► checks ─► bundle
```

Each job starts from the factory model if available, or from ImageNet weights.
For the [first run](docs/DATASETS.md#bootstrap-the-first-model), capture at least
two part types and take a few photos of the empty plate.

## Requirements

- Linux with an NVIDIA GPU and driver 580 or newer: the training environment
  (`train/uv.lock`, torch 2.14) brings CUDA 13.0 libraries. A full job takes several hours.
- Python 3.12 and [uv](https://docs.astral.sh/uv/), or Docker.
- SAM3 source (`../core/scripts/fetch_sam3.sh`) and weights (`sam3.pt`).
  [Request access](../README.md#requirements) before downloading the weights.
- The `../train` environment for local GPU jobs. Run `uv sync` in that directory.

## Quick start

```bash
../core/scripts/fetch_sam3.sh
(cd ../train && uv sync)
uv sync
PTRAIN_STATION_ROOT=/tmp/station PTRAIN_SAM3_CHECKPOINT=/path/to/sam3.pt \
PTRAIN_STAGE_ROOT=$(realpath ../train) \
    uv run --no-sync python -m app.server
```

Set `PTRAIN_FAKE_STAGES=1` to test the service or GUI without a GPU. Use a separate
station root because the simulated stages also write bundles to the model registry.

The GUI submits jobs through the inference service. To run both services together,
use `compose.yaml` in the repository root.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): jobs, stages, GPU sharing, remaining time, checks
- [docs/DATASETS.md](docs/DATASETS.md): data layout and training the first model
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): environment variables, `station.toml`, `training.toml`
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): Docker image and operation

## Tests

```bash
uv run --no-sync pytest            # no GPU, no data, no torch needed
uv run --no-sync ruff check . && uv run --no-sync mypy
```

## License

GPL-3.0-only, see [LICENSE](LICENSE). SAM3 is licensed separately by Meta under the SAM
License.
Third-party components and their licenses are listed in [NOTICE](../NOTICE).
