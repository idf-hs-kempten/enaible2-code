# Datasets and bootstrap

The service reads these datasets from `PTRAIN_DATASETS_DIR` (`/station/datasets` in Docker,
mounted read-only). It reads teach-in captures separately.

```
datasets/
  backgrounds/          required: photos of the empty plate (PNG or JPEG)
  factory_sprites/      optional: a sprite library (records.json + images)
  eval_bags/            optional: a labeled evaluation set of real bags
```

## `backgrounds/` (required)

Photographs of the empty inspection plate, taken with the station camera under the
normal lighting. Synthetic scenes are composed by placing cut-out parts on them. The
usable area is the largest bright region (gray level above 110). A handful of images
(different positions of the plate, slight lighting changes) is enough; more variety helps.

Use SpinView from the Spinnaker SDK to save raw images. The GUI only saves teach-in captures.

1. Stop the GUI, which holds the camera: `sudo systemctl stop enaible2-gui`.
2. In SpinView, set the station's camera values from `station.toml` `[camera]` (defaults:
   exposure 700 µs, gain 0) and save a few images of the empty plate as PNG or JPEG.
3. Start the GUI again: `sudo systemctl start enaible2-gui`.

Copy the files to `backgrounds/`. The preflight check requires at least one `.png`,
`.jpg` or `.jpeg` file. Extensions are case-insensitive.

## `factory_sprites/` (optional)

A sprite library in the `enaible2_core.assets.SpriteRecord` format: `records.json` (a list
of records with `class_id`, `file`, `content_hash`, `qc` …) and the PNG files with alpha
channel, `file` relative to the directory. These sprites are teach-in round 0; the
station's own captures add newer rounds. Without the directory only the station's capture
sprites are used.

## `eval_bags/` (optional)

Photographs of real bags with known contents for model selection and
diagnostic false-reject and false-accept measurements.

```
eval_bags/
  images/               the bag photographs
  instances.jsonl       one line per part: annotation_id, capture_id, shot_index,
                        file_name (relative to images/), bbox [x, y, w, h], class_id
  units.jsonl           one line per bag: capture_id, bom {"<class_id>": quantity}
```

Training uses all real bags in a single validation split (`splits/eval-bags.json`).
It selects the best epoch and reports decision metrics on that same split. Evaluation
uses annotated crops and simulates packing errors. To measure end-to-end performance,
including SAM3 detection, inspect fresh bags with known contents at the station.

Without `eval_bags/`, training uses the synthetic holdout for selection and reporting
and skips the false rejection rate (FRR) comparison with the active model.

## The job's asset tree

The stages of `train/` read their inputs under one tree. Each job builds it from links,
without touching the volume: `<job>/03-corpus/root/datasets/assets/` with `backgrounds`,
`sprites/factory` (if present), `sprites/station` (the capture sprites of the job) and
the merged `sprites.records.json`.

## Bootstrap: the first model

A fresh installation has no bundle, no corpus and no factory sprites. To train the first
model:

1. Download the SAM3 weights (`sam3.pt` from Hugging Face `facebook/sam3`, after Meta has
   approved your access request) and set
   `[sam3] checkpoint` in `training.toml` (or `PTRAIN_SAM3_CHECKPOINT`).
2. Put empty-plate photos into `datasets/backgrounds/`.
3. Capture each part type in the GUI, one part per image. Training requires SAM3
   detections for at least two part types.
4. Start training with all the classes you taught. On first use, torchvision downloads
   the ConvNeXt-Base ImageNet weights to `$TORCH_HOME/hub/checkpoints/`. For offline
   use, place `convnext_base-6075fbad.pth` there in advance.

The first job builds the corpus, trains the classifier, copies the SAM3 checkpoint
to `models/sam3/` and installs a candidate bundle. The inference service tries to
activate the candidate after a smoke test. Use **Models** in the GUI to switch back.

Later jobs update the corpus and preserve the active bundle's class order, appending
new classes. The [starting weights](ARCHITECTURE.md#starting-weights) come from the
factory bundle or ImageNet.

## Factory bundle

To reuse a proven model as the starting point for future jobs, mark it as the
factory bundle. The registry stores its ID in `models/factory`. Training maps the
classifier head by class ID and runs for `[training] anchor_epochs`. Without a
factory bundle, each job starts from ImageNet and runs for `[training] epochs`.
