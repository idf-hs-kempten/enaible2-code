# Architecture

`production-training` runs each stage in a separate process. Stages exchange files on disk.

```
corpus.station  ->  training.run  ->  bag.synth_logits  ->  bag.policy_fit
                                   \->  evaluation.class_report
```

## Corpus update (`corpus.station`)

The station reuses a synthetic corpus across jobs. Each update replaces scenes to
maintain the target size and balance classes and teach-in rounds. SAM3 processes only
new scenes.

`corpus.planning` compares the requested classes and the sprite library with the current
corpus. It identifies new classes, missing teach-in rounds, removed classes and scenes
that use retired sprites. `corpus.station` applies the plan.

Targets: `T = S * m / N` instances per class (S scenes, m counted instances per scene,
N classes). Training counts SAM3 matches, calibration counts placed instances, because
the pool fit calibrates on generator boxes. Per round `T_cg = T * p_g` with
`p_g = floor/G + (1 - floor) * w_g / sum(w)` and `w_g = 0.5^(g / half_life)`, g = 0 being
the newest round.

Per split (train, cal):

1. Delete scenes with deleted classes or retired sprites.
2. Add new classes as a rebuild would: `f * S` scenes with at least one added part.
3. Retaught classes: swap scenes of surplus rounds for scenes with the new round. If steps
   2 and 3 need `rebuild_share * S` new scenes or more, the corpus is rebuilt from scratch.
4. Make room with probability proportional to `1 - (1 - q)^b` (b = scene size), sparing
   scenes of groups in deficit.
5. Fill groups short by more than `max(1 % T_cg, 2 sqrt(T_cg))` (within a per-job budget),
   then restore the size.
6. Render and run SAM3 for both splits in one batch.
7. Run a second round only for gaps above `max(rerun_gap * T_cg, 2 sqrt(T_cg))` with at
   least `rerun_min` scenes; smaller gaps are left to the next job.
8. Cap training rows at `T_cg` SAM3 rows per (class, round) by stable hash rank.
   Calibration is not capped, since a scene is a whole bag.

Training weights random draws by the inverse of each class's SAM3 hit rate. This
compensates for classes that SAM3 detects less often.

Every version lives in its own directory `v<N>`; kept scenes are hard links to the
previous version, and `current` is switched atomically at the end. An aborted job leaves
the published version untouched. Files are therefore never written in place.

### Matching SAM3 boxes to parts (`corpus.index`)

The generator records each part's box and class. To assign classes to SAM3 boxes,
the index sorts pairs with intersection over union (IoU) of at least 0.5 by descending
IoU. It accepts matches greedily, using each box and part at most once. Matching
ignores the SAM3 superclass (screw, washer or nut).

Training uses the matched SAM3 boxes. A box without a part gets no row, so the classifier
never sees false detections as a class of their own; a part without a box is missing in
training and lowers the hit rate of its class.

### What the synthetic data can show

The `train` and `cal` splits contain different scenes but share sprites and backgrounds.
The pipeline uses `cal` for temperature scaling, threshold checks and class reports.
It also selects the best epoch on `cal` unless real validation bags are available.
The pool fit uses the generator's boxes, so it excludes SAM3 detection errors.
Measure error rates at the station with separate bags of known contents.

## Training (`training.run`)

Hydra composes the configuration from `conf/` and `training.config` validates it.
The `station-full` experiment starts from ImageNet. The `station-anchor` experiment
starts from the factory classifier and maps head rows by class ID.

The first entry of `eval_sets` is the validation set and selects the best epoch. Outputs
in `hydra.run.dir`:

| File | Content |
|---|---|
| `<arch>-classifier-<mode>.pt` | core blob: spec, weights, crop prototypes |
| `class_report.json`, `evaluation.md`, `confusion.csv` | per-class results |
| `predictions.jsonl`, `logits.npy`, `evaluation.json` | per-crop results of the validation set |
| `ema/` | the same for the averaged weights, if `model.ema_decay` is set |
| `checkpoints/last.ckpt`, `best.ckpt` | Lightning checkpoints |
| `summary.json` | metrics as `eval/<set>/<metric>`, selection, timing; written last |

Crop prototypes give inference a confidence per crop: the Mahalanobis distance (tied
covariance) of the crop's features to the nearest class mean. Means are fitted on the
training crops without augmentation, the quantile reference on the validation set. The
blob stores means projected with the Cholesky factor of the precision (`x @ L`), so
inference only computes Euclidean distances.

## Pool fit (`bag.synth_logits`, `bag.policy_fit`)

`synth_logits` computes raw logits of the new blob on the calibration split. The parts placed
in each synthetic scene define the bill of materials for a correctly packed bag. Faulty bags are constructed (`bag.cases`): per bag up to
`faulty_per_bag` cases with a missing part, a miscount, a substitute or an extra part.
A fault is drawn once per bag and applied to all its photographs, borrowed parts come
from the same set of bags, and a bag that cannot carry a fault yields none.

`policy_fit` then:

1. fits the temperature on the synthetic logits (1, with a warning, when the classifier makes
   no mistake on them);
2. computes the prior-free evidence of every case (`enaible2_core.bag.pool`) and saves it
   as `evidence-synth.npz`, so the station can refit thresholds quickly;
3. sets the thresholds through the core's `refit`. Fixed thresholds are the default and
   are only measured; `--fit-thresholds` fits them with an edge check;
4. measures on a real evaluation set if one is given (`--real-run`, `--units`,
   `--real-instances`). Real bag metrics do not affect the pool fit.

`pool_fit_report.json` is always written, `pool_policy.json` only when the fit holds.

## Class report (`evaluation.class_report`)

`production-training` compares the candidate with the active model per class. Both sides
use this format:

```
{
  "schema_version": 1,
  "source": {"kind": "training" | "blob", ...},
  "class_ids": [...],
  "classes": {"<id>": {"part_number", "description"}},
  "sets": {
    "<set>": {
      "instances": N,
      "unseen_classes": [...], "unseen_instances": n,
      "per_class": {"<id>": {"recall": r, "support": s}},
      "confusions": [{"true_id", "pred_id", "count", "share"}]
    }
  }
}
```

A class without support in a set is left out of `per_class`. `share` is relative to the
true class's crops; at most 25 confusions are listed.

## Memory of data loader workers

Forked workers copy the parent's memory pages as soon as CPython writes a reference
count, so an index of many Python dicts slowly gets copied into every worker. Rows and
masks are therefore packed into NumPy buffers (`PackedRows`, `PackedMasks`), and
`ForkSafeDataLoader` freezes the garbage collector while workers start.
