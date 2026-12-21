# Architecture

## API

production-inference forwards `/training/*` to this service unchanged. The API schemas are in
`enaible2_core.station.api`.

```
GET  /health                       always 200; status ready, degraded, starting or error
GET  /health/live                  200, or 503 if the runner thread is dead or hung
GET  /jobs                         current job and recent jobs
PUT  /jobs/{job_id}                create a job (idempotent by id)
GET  /jobs/{job_id}                job state
POST /jobs/{job_id}/cancel
POST /jobs/{job_id}/resume
GET  /jobs/{job_id}/log?tail=N     stage logs as plain text
```

The service also starts without a registry, datasets or GPU and reports what is missing
in `/health`.

## Jobs

The runner processes one job at a time. A partial unique index in SQLite enforces
a single active job. A file lock prevents a second runner on the same volume.

States: `queued → running → succeeded | failed | cancelled`. A restart, a shutdown or a
full disk moves a running job to `interrupted`. Resume puts `interrupted` and `failed`
jobs back to `queued`. Jobs written by an older schema version are not resumed.

Everything a job needs is frozen into `job.json` at creation: classes, base bundle,
anchor, seed, corpus size, epochs, SAM3 checkpoint and pool targets. A resumed job keeps
its numbers even if `station.toml` changed. The job also trains on its own copy of the
captures, so teaching a class again while it runs does not affect it.

```
work/jobs/<job_id>/
    job.json
    classes.json        names of all columns, for the reports
    sam3.json           SAM3 checkpoint, sha256 and operating point
    captures/           copy of the captures
    logs/00-events.log  what the runner did and why
    logs/<nn>-<stage>.log
    01-preflight/  02-sprites/  03-corpus/  04-train/
    05-synth_logits/  06-pool_fit/  07-evaluate/  08-bundle/
```

## Stages and resume

A stage is done when its `.done.json` marker exists and its outputs are readable. The
checks open JSON, JSON lines, ZIP directories and `.npy` headers without loading a model.
The marker is written after `os.sync()`, so a power cut never leaves a marker without
data.

On start the runner finds the first stage that is not done, clears that directory and
everything after it, and continues. Training is the exception: its directory survives
and it resumes from `checkpoints/last.ckpt`.

The ML stages (corpus update, training, synthetic logits, pool fit, class report) are
modules of `train/` and run as subprocesses in its environment. The bookkeeping stages
(preflight, sprites, asset tree, checks, bundle) run as `python -m training.internal`.
Every stage runs in its own process group, so a cancel reaches all children: SIGTERM,
then SIGKILL after a grace period.

## GPU

Inference and training share one GPU and never use it at the same time. Before the first
stage the runner takes `training.lock`, then `inference.lock` in the shared lock
directory (`enaible2_core.station.gpu`), polling so that heartbeat and cancel keep
working. Inference unloads its model when it sees `training.lock`. Every stage process
inherits both descriptors, so the GPU stays claimed as long as any process of the job
lives, even if the service dies. After `PTRAIN_GPU_LOCK_WAIT_S` the job fails with a
message saying which lock is still held.

## Starting weights

If the registry has a factory bundle, every job continues from it with
`[training] anchor_epochs` (the head is mapped by class id). Otherwise the job trains
from ImageNet with `[training] epochs`. The currently active bundle is never used as
starting point.

On a fresh installation, the first job trains only the requested classes and loads
SAM3 from `[sam3] checkpoint` or `PTRAIN_SAM3_CHECKPOINT`.

## Asset tree

`train/` reads its inputs under one root. Each job builds it from symlinks, leaving the
datasets volume untouched:

```
<job>/03-corpus/root/datasets/
    assets/
        backgrounds -> <datasets>/backgrounds
        sprites/factory -> <datasets>/factory_sprites     optional, teach-in round 0
        sprites/station -> <job>/02-sprites               capture sprites per class
        sprites.records.json                              factory and station records
    splits/eval-bags.json                                 only with an evaluation set
```

Each capture belongs to the teach-in round of the job it first appeared in
(`corpus/rounds.json`). The corpus update weighs newer rounds more.

## Self-healing

- Stall: a stage whose log and work directory stay unchanged for `PTRAIN_STALL_S` is
  stopped. The first time the job is resumed automatically; the second time it fails.
  The counter is stored, so a restart does not reset it.
- Disk: checked before and during every stage. Finished jobs are stripped to their
  reports first, oldest first. If that is not enough, the job is paused as `interrupted`.
- Heartbeat: `/health/live` answers 503 after 60 s without a runner heartbeat. If that
  lasts for two checks 15 s apart, the service exits with code 70 and `restart: always`
  starts it again (Docker does not restart a container only because it is unhealthy).
  The running job then becomes `interrupted`.

## Remaining time

The GUI shows an approximate remaining duration, preferring too long over too short.

- Each stage has one or more parts with a default duration (`training/stages.py`).
  Training has two parts, the epochs and the fixed work after them, so changing the
  number of epochs only affects one of them.
- Estimate: the default, or the slowest of the last five plausible measurements if that
  is slower. A measurement is plausible within a factor of 2 of the default; resumed
  stages are not measured.
- On a GPU other than `PTRAIN_REFERENCE_GPU`, while nothing has been measured, the
  defaults are scaled up to `PTRAIN_JOB_BUDGET_S`.
- During training the progress file counts (epochs done, current step, epoch durations).
  A stage running over its estimate keeps a remaining time that grows with the elapsed
  time. The shown end moves later at once, but earlier only in steps of 15 minutes.

## Checks

Quality warnings do not block installation or activation. The inference service
tries to activate the latest successful job's candidate if it has never been active.
It verifies bundle integrity and runs the pipeline on a sample image. This smoke
test does not measure recognition accuracy. Review the report before using the model
for inspections. The GUI supports manual activation and rollback.

| Check | Warns when |
|---|---|
| `pool_fit` | thresholds collapsed, fixed thresholds miss the synthetic false-accept targets, or fitted thresholds sit near the edge |
| `calibration` | the classifier makes no mistake on the calibration crops, so its temperature cannot be fitted and 1 is used |
| `zero_false_accepts` | a false accept on a measured negative set |
| `frr_regression` | the false rejection rate (FRR) exceeds the active model's rate by more than 3 percentage points |
| `new_class_recall` | a taught class has a recall below 85 % on its worst set |

If the evaluation set or the active model's FRR is missing, the report records a
note. It also warns if the best checkpoint was unreadable and the job used the
last epoch instead.

The class report compares the candidate with the base bundle per class, both evaluated
on the job's sets. For each class the set with the largest loss counts. A class is
degraded when it loses more than `[training] warn_class_drop` with at least 20 crops on
both sides.
