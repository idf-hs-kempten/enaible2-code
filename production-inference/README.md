# production-inference

The inspection service runs on a GPU workstation. It combines images from the GUI
to check the contents of each bag against its bill of materials.

```
shot (JPEG) ─► SAM3 ─► crops ─► ConvNeXt classifier ─► softmax(logits / T)
            ─► evidence pool over all shots so far ─► accept | reject | need more
```

It also stores the teach-in captures recorded in the GUI, keeps a log of every inspection,
manages the model registry and forwards `/training/*` to production-training.

## Requirements

- Linux with an NVIDIA GPU (CUDA 12.8) for production use; CPU works for development.
- Python 3.12 and [uv](https://docs.astral.sh/uv/), or Docker.
- SAM3 source (`../core/scripts/fetch_sam3.sh`) and weights (`sam3.pt`).
  [Request access](../README.md#requirements) before downloading the weights.

On a fresh installation, set `PROD_SAM3_CHECKPOINT` to enable teach-in.
The service tries to activate the first trained model automatically.

## Quick start

```bash
../core/scripts/fetch_sam3.sh
uv sync --extra local
PROD_STATION_ROOT=/tmp/station PROD_SAM3_CHECKPOINT=/path/to/sam3.pt \
    uv run --no-sync uvicorn --factory app.server:app_factory --port 8000
curl localhost:8000/health
```

To run the whole workstation side (inference and training) use `compose.yaml` in the
repository root.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): stages, decision rule, state, robustness
- [docs/API.md](docs/API.md): HTTP routes
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): environment variables and `station.toml`
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): Docker images and operation

## Tests

```bash
uv run --no-sync pytest            # no GPU, no data needed
uv run --no-sync ruff check . && uv run --no-sync mypy
```

## License

GPL-3.0-only, see [LICENSE](LICENSE). SAM3 is licensed separately by Meta under the SAM
License.
Third-party components and their licenses are listed in [NOTICE](../NOTICE).
