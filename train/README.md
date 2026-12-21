# train

The training pipeline (`enaible2_train`) combines part cutouts with photos of the empty
plate to generate training images. It trains the classifier and calibrates the evidence
pool that combines predictions across images.

| Stage | Module | What it does |
|---|---|---|
| corpus update | `enaible2_train.corpus.station` | keeps a persistent synthetic corpus balanced per class and teach-in round; renders new scenes and annotates them with SAM3 (`enaible2_train.data.sam3_infer`) |
| training | `enaible2_train.training.run` | trains a torchvision ConvNeXt (Hydra configuration in `conf/`), from ImageNet or from an existing classifier |
| synthetic logits | `enaible2_train.bag.synth_logits` | logits of the trained model on the calibration corpus |
| pool fit | `enaible2_train.bag.policy_fit` | temperature, evidence and thresholds of the evidence pool (`enaible2_core.bag`) |
| class report | `enaible2_train.evaluation.class_report` | recall per class and confusions of any classifier blob |

The training service checks sprite quality with `enaible2_train.datagen.qc`.
Both services use `enaible2_core.assets.cutout` to extract sprites from captures.
See the [pipeline design](docs/ARCHITECTURE.md) for details.

## How production-training uses it

[`../production-training`](../production-training) runs every stage as a subprocess,
`python -m enaible2_train.<module> …`, with this project's virtual environment and this
directory as the working directory (Hydra reads `conf/` from here). The exact command lines
are in `production-training/training/commands.py`. Without a factory model,
training starts from ImageNet (`+experiment=station-full`). With one, it reuses the factory
weights and maps classifier head rows by class ID (`+experiment=station-anchor`).

The corpus update requires a SAM3 checkpoint and these files under `--root`.

```
datasets/assets/
    sprites.records.json   sprite records (enaible2_core.assets.SpriteRecord), with teach-in round
    sprites/<file>         sprite PNGs with alpha channel, `file` as recorded
    backgrounds/*.jpg      photos of the empty plate (no manifest needed)
```

If you omit `--operating-point`, the detector uses the defaults from `core`.
Without a labeled evaluation set, the synthetic calibration split (`synth-holdout`)
determines the best epoch and the pool fit reports only synthetic results.

## Running a stage on your own data

This example requires Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU.

```bash
../core/scripts/fetch_sam3.sh
uv sync

# Corpus: 2,000 training and 500 calibration scenes for classes 3, 1 and 7.
uv run python -m enaible2_train.corpus.station --store /data/corpus --root /data/job \
    --classes 3 1 7 --superclass 3=screw --superclass 1=washer --superclass 7=nut \
    --train 2000 --cal 500 --seed 0 --sam3-checkpoint /models/sam3.pt --result result.json

# Training from ImageNet on version v1 of that corpus.
V=/data/corpus/v1
uv run python -m enaible2_train.training.run +experiment=station-full \
    data.class_ids=[3,1,7] data.dataset=$V/index/train data.split=$V/splits/train \
    paths.images=$V/images eval_sets.0.dataset=$V/index/cal \
    eval_sets.0.split=$V/splits/cal eval_sets.0.split_part=train hydra.run.dir=/data/run
```

`python -m <module> --help` lists the options of the other stages.

## Configuration

The training is configured with Hydra: `conf/config.yaml` and its groups, and the two
station experiments `conf/experiment/station-full.yaml` and `station-anchor.yaml`. Every
key is validated (`enaible2_train.training.config`); an unknown key is an error. The
recipe values (learning rate, augmentation, grayscale input, 384 px canvas) were tuned on
the original station setup; re-tune them on your own data.

Environment:

| Variable | Meaning |
|---|---|
| `ENAIBLE_DATASETS` | root that relative dataset and split names resolve against (default `datasets`) |
| `ENAIBLE_OFFLINE=1` | never download; ImageNet weights must already be in `$TORCH_HOME/hub/checkpoints/` |
| `ENAIBLE_PROGRESS_FILE` | JSON file for training progress (epochs and steps) |
| `ENAIBLE_CODE_COMMIT` | code state recorded with the crop prototypes |
| `STATION_JOB_DIR` | job directory whose `classes.json` names the classes in reports |
| `ENAIBLE2_SAM3_SRC` | SAM3 source checkout (default: `../core/third_party/sam3`) |

Without `ENAIBLE_OFFLINE`, torchvision downloads the ImageNet weights on first use.

## Tests

```bash
uv run pytest            # CPU only, no data needed
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

## License

GPL-3.0-only, see [LICENSE](LICENSE). SAM3 is licensed separately by Meta under the SAM
License.
Third-party components and their licenses are listed in [NOTICE](../NOTICE).
