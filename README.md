# EnAIble2

EnAIble2 checks bags of small parts such as screws, washers and nuts against a bill of
materials. A shaker redistributes the parts while a camera takes a series of images.
The system detects and classifies parts across those images, decides whether to accept
the bag and shows the expected and detected counts for each part type.

This reference implementation emerged from a research project. The software is
provided without ongoing maintenance. Expect to adapt the setup to your parts,
camera and lighting.

<p align="center">
  <img src="docs/station.png" width="380"
       alt="The inspection station: a white housing with the bag tray, a traffic light and a touch screen, and a frame with the lighting above">
</p>

<p align="center">
  <img src="docs/gui.png" width="720"
       alt="The touch UI after an inspection with sample data: green traffic light, BAG OK, and for each of the three part types 4 expected and 4 found">
</p>

## How it fits together

```
  Station computer (e.g. Jetson)            GPU workstation (Docker)

  ┌───────────────────────┐   HTTP :8000   ┌──────────────────────┐
  │ gui                   │ ─────────────► │ production-inference │
  │ touch UI, camera,     │                │ inspection, captures │
  │ shaker, traffic light │                │ model registry       │
  └───────────────────────┘                └──────────┬───────────┘
                                                      │ forwards /training/*
                                           ┌──────────▼───────────┐
                                           │ production-training  │
                                           │ job queue, GPU lock  │
                                           └──────────┬───────────┘
                                                      │ runs stages of
                                           ┌──────────▼───────────┐
                                           │ train                │
                                           │ ML pipeline          │
                                           └──────────────────────┘

  All Python projects share core (HTTP contract, model bundles, bag decision).
```

| Directory | Contents |
|---|---|
| [core](core/) | Shared library: HTTP contract, model bundles and registry, bag decision, crop geometry |
| [production-inference](production-inference/) | Inspection service: SAM3 detection, classification, bag decision, captures |
| [production-training](production-training/) | Training service: job API and queue, GPU lock, progress, candidate bundles |
| [train](train/) | ML pipeline run by the training service: corpus update, training, pool fit, class report |
| [gui](gui/) | Touch UI for operators and technicians |

Each project's README covers setup. See its `docs/ARCHITECTURE.md` for design details.

## Requirements

- **Workstation** — Linux with systemd, Docker with the NVIDIA Container Toolkit and
  one shared [NVIDIA GPU](production-inference/docs/DEPLOYMENT.md#1-build-online-once)
  with driver 580 or newer. Inference uses CUDA 12.8 and training uses CUDA 13.0.
  Both services use Python 3.12 outside Docker.
- **Reference hardware** — NVIDIA RTX 5090 and a 16-core CPU. By default, training
  requires [60 GB of free space](production-training/docs/CONFIGURATION.md#limits)
  on the volume containing `work/`.
- **Station computer** — Python 3.10, [uv](https://docs.astral.sh/uv/) and
  [just](https://github.com/casey/just). See the [GUI requirements](gui/README.md#requirements)
  for camera, shaker and traffic light hardware.
- **SAM3 weights** — Request access to [`sam3.pt`](https://huggingface.co/facebook/sam3)
  with a Hugging Face account, share your contact details and accept the SAM License.
  You can run the demo while you wait for Meta's approval. Docker fetches the SAM3 source
  during the build.

The repository includes no training data or trained models. Use the station to capture
your own parts and train the first model.

## Getting started

### Try the UI

The demo simulates the hardware and backend on x86-64 Windows and Linux. It requires no GPU.

```bash
cd gui
uv sync
just run
```

### Start the workstation

Run these commands from the repository root on the workstation. Use the IDs of the
account that owns `STATION_ROOT`. Create the directories as that user to avoid
root-owned mounts. The API has no authentication or TLS. Set `BIND_IP`
to an address on a trusted network, such as a direct link to the station.

```bash
cp .env.example .env
# Edit .env to set STATION_ROOT, STATION_UID (id -u), STATION_GID (id -g) and BIND_IP.
set -a && . ./.env && set +a
mkdir -p "$STATION_ROOT"/{config,models,data/captures,datasets/backgrounds,corpus,work,cache/home,weights}
cp /path/to/sam3.pt "$STATION_ROOT/weights/"
# Recreate the shared GPU lock directory at boot.
echo "d /run/enaible2/gpu 0770 $STATION_UID $STATION_GID -" | sudo tee /etc/tmpfiles.d/enaible2.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/enaible2.conf
docker compose build
docker compose up -d
```

Once the service starts, check its status.

```bash
curl -sS "http://${BIND_IP}:8000/health"
```

On a fresh installation, expect `status: "error"` with `no model installed yet`.
You can capture images as soon as SAM3 loads.

### Train the first model

1. Save a few [photos of the empty plate](production-training/docs/DATASETS.md#backgrounds-required)
   in `$STATION_ROOT/datasets/backgrounds/`.
2. [Install the GUI](gui/docs/DEPLOYMENT.md) on the station computer and connect it to
   `http://<workstation>:8000`. The `just run-remote` command simulates the hardware
   and disables teach-in.
3. Teach the station to recognize each part type. Training requires at least two types.
4. Select **Settings → Training → Start training**. The first run starts from ImageNet
   weights and takes several hours. The station tries to activate the new model
   automatically. The smoke test checks that the pipeline runs. Review any
   [quality warnings](production-training/docs/ARCHITECTURE.md#checks) before use.

## Limits

We tuned the training settings, decision thresholds and SAM3 operating point for our parts and
lighting. At our camera scale, the [teach-in size limit](gui/docs/ARCHITECTURE.md#teach-in)
is about 33 mm.

The [decision algorithm](core/docs/ARCHITECTURE.md#folded-computation) supports any mix
of up to 17 parts. Larger orders can fit if they have few distinct types, such as
40 parts of 4 types or 28 parts of 7 types. The station refuses orders that exceed
the computational limit.

Measure accuracy on your own station with fresh bags of known contents. Count both
incorrectly packed bags that pass and correctly packed bags that fail.

- By default, the same [synthetic data](train/docs/ARCHITECTURE.md#what-the-synthetic-data-can-show)
  serves for model selection, calibration, threshold checks and class reports.
  Training and calibration scenes share part images and backgrounds, so these results
  may overestimate performance on new bags.
- With [real evaluation bags](production-training/docs/DATASETS.md#eval_bags-optional),
  model selection and reporting still use the same bags. Calibration still uses
  synthetic data.
- Both evaluations use known part locations. Only a full inspection tests how missed,
  merged or split detections affect the result.

## Model files

Only load bundles and checkpoints from trusted sources. PyTorch loads these files with
`weights_only=False`, so a malicious file can execute arbitrary code. Bundle hashes
detect accidental corruption but cannot establish authenticity.

## Development

Keep the five uv projects side by side so their relative paths to `core` resolve.
Each project's README lists development commands.

## License

GPL-3.0-only, see [LICENSE](LICENSE). Third-party components and their licenses are
listed in [NOTICE](NOTICE). SAM3 is licensed by Meta under the SAM License and is not
included.
