# core

`enaible2-core` defines the data formats, algorithms and APIs shared by the GUI,
inference and training.

| Module | Contents |
|---|---|
| `station` | HTTP contract between GUI, inference and training; `station.toml`; GPU locks, clock, disk helpers |
| `bundle` | model bundle format and the registry (install, activate, roll back) |
| `bag` | bag decisions using the evidence pool and its decision rules |
| `geometry` | crop extraction, padding to the canvas, channel assembly, COCO RLE |
| `contracts` | types that cross a pipeline stage boundary |
| `modelspec`, `artifacts` | model specification, checkpoint blob, artifact naming |
| `calibration` | temperature scaling |
| `assets` | sprite library records; cut-out of a part from a capture (`cutout`, needs OpenCV) |
| `sam3` | wrapper around Meta's SAM3 detector (optional extra) |

Most modules have their own `README.md`. Design notes are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Requirements

- Python 3.10+ and [uv](https://docs.astral.sh/uv/).
- The base package requires only `pydantic`, `numpy` and `tomli`.
  The `local` extra adds PyTorch and torchvision. The `sam3` extra adds detector
  dependencies. The GUI needs neither extra. Inference and training install OpenCV
  for `assets.cutout`.

## SAM3

SAM3 is not part of this package. `scripts/fetch_sam3.sh` clones
[facebookresearch/sam3](https://github.com/facebookresearch/sam3) at the tested commit into
`third_party/sam3`; `ENAIBLE2_SAM3_SRC` points elsewhere. The weights are downloaded
separately from [Hugging Face](https://huggingface.co/facebook/sam3). SAM3 code and weights
are licensed by Meta under the SAM License.

## Development

```bash
scripts/fetch_sam3.sh
uv sync --extra local --extra sam3
uv run --no-sync pytest
uv run --no-sync ruff check . && uv run --no-sync mypy
```

Always sync with both extras: a plain `uv sync` removes them from the environment.

## License

GPL-3.0-only, see [LICENSE](LICENSE).
Third-party components and their licenses are listed in [NOTICE](../NOTICE).
