# core: design notes

This guide covers the bag decision, service contracts, GPU sharing and model registry.
Each package has a `README.md` with a module overview.

## Bag decision: the evidence pool

Notation: `n` parts on the plate, `m` classes in the bill of materials (BOM), `c` an
occupancy (counts per class), `c*` the ordered one, `K` the number of counted captures.

### Per capture

Each crop has a class posterior. `build` projects it onto the BOM classes plus one foreign
column. A dynamic program (DP) over the crops gives `Pr_k(c)`, the probability that capture `k` shows the
counts `c` (Poisson-multinomial, `poisson.py`).

### Prior and multiplicity

The prior treats every part as independently some class: each BOM class with weight 1,
each foreign class with `w_out`:

    P(c) ∝ w_out ** n_out(c) * M(c),    M(c) = n! / prod_j c_j!

`Pr_k(c)` already sums over the `M(c)` assignments of crops to classes, so it is a
posterior and carries `M(c)` itself. The likelihood of a capture is `Pr_k(c) / M(c)`, and
after `K` captures

    Q_K(c) ∝ w_out ** n_out(c) * prod_k Pr_k(c) / M(c) ** (K - 1)

With one counted capture the divisor is 1, so single-capture calibration data stays valid.
Penalizing count deviations would bias the prior toward `c*` and make the station
more likely to accept defective bags. The model omits that penalty.

### Count gate

A capture counts only if it shows as many parts as the BOM. Other captures add nothing and
cannot accept. If no capture counts, the bag is rejected with `count-failures`.

### Complete computation (default, `complete.py`)

Hypotheses are layered by the number `r` of foreign parts:

    r = 0    c          W = M ** (1-K) * prod_k PB_k(c)
    r = 1    (c, X)     W = w_out * M ** (1-K) * prod_k PB_k(c, X)
    r >= 2   (c, r)     W = w_out ** r * M ** (1-K) * prod_k PBfold_k(c, r)

    Q_K(c*) = W(c*) / sum of W over all hypotheses

For one foreign part, the computation keeps the same class `X` across captures.
For two or more, it retains only the count. Layers 0 and 1 are exact. Layer 2+
bounds the remaining probability mass from above. As a result, `Q` is exact after
one capture and never exceeds the exact value on subsequent captures.

The DP state is the count vector of crops assigned to BOM classes, ordered in levels by
the number of parts. One pass per capture yields all layers. The number of states is
`C(n + m, m)`: typical orders take well under 1 ms, 18 parts in 6 classes about 0.1 s per
capture. Above `MAX_STATES` the pool uses the folded computation.

The evidence keeps, per capture, the prior-free layer sums and the weight of `c*`. That is
enough to compute `Q(c*)` for any `w_out`, so the prior can be changed on the device
without recomputing anything. After one capture the layer sums have a closed form
(Poisson-binomial in the foreign masses), so single-shot calibration needs no tables.

### Folded computation

`folded` samples candidate occupancies from every capture and normalizes over them. It
folds all foreign classes into one column, which is exact for one capture but adds cross
terms over several captures (the same part read as a different foreign class each time).
For candidates with one foreign part the consistent form `sum_X prod_k L_k(c_X)` is
computed instead; with two or more it stays folded, which only adds weight to the
alternatives. `folded` is used for large orders and for a gate below 1.

Each sampled hypothesis needs its own DP table. If some did not fit, leaving them out would
raise `Q(c*)` up to a false OK, so an order whose largest possible table exceeds
`DEFAULT_MAX_BOX` (160,000 states, about 5 s per capture) is refused before the first
capture with `OrderTooLargeError`. Every order of up to 17 parts passes. Larger ones pass
if they have few part types: 40 parts of 4 types or 28 of 7 do, 20 of 20 or 30 of 10 do not.

### Decision rule

`accept_at` applies after every counted capture and has to be nearly conclusive.
`final_at` applies after the last capture. It is above 0.5, so an accepted bag always has
`c*` as its most probable occupancy. Both are fixed by default and checked against target
false-accept rates on synthetic calibration data after each training run.

### Calibration caveat

The pool treats the classifier posteriors as probabilities. It is exact arithmetic on
inputs that may be miscalibrated, so the temperature the pool was fitted under is part of
the policy.

It also treats the captures of one bag as independent. They are correlated (a jammed part
stays jammed), so the confidence after several captures is too high by an amount that has
to be measured.

## Station contract (`station/api.py`)

- The GUI chooses `inspection_id`, `capture_id` and `job_id` and repeats a request with the
  same id after any error; the server answers a repeat with the stored result.
- Services can start in any order. Clients retry with backoff while servers start.
- Transport errors, `5xx` and unknown inspections are faults, never verdicts. Only
  `ShotResult.decision == "reject"` rejects a bag.
- Inspections live in the inference process. After a restart the server answers `404
  unknown_inspection` and the GUI starts again from shot 0.

## One GPU (`station/gpu.py`)

Both locks live in a tmpfs directory shared by the two containers.

1. Training takes `training.lock`, then `inference.lock`. It polls with `try_lock` instead
   of blocking, waits at most 15 minutes for `inference.lock` and passes both descriptors
   to its stage processes.
2. Inference checks every second whether `training.lock` is held (`is_held`). If so it
   unloads between two captures and releases `inference.lock`.
3. Inference loads only with `inference.lock` held and `training.lock` free.

Only training waits while holding a lock, always in the same order, so there is no
deadlock, and the kernel releases the lock of a dead holder. A flock belongs to the open
file description shared by every process that inherited it, so `release` closes its own
descriptor instead of calling `LOCK_UN`, which would release the lock for running stages too.

## Model registry (`bundle/registry.py`)

Installation renames a completed staging directory. Activation renames a symlink.
Both operations are atomic. The registry orders bundles by installation sequence
because the station clock may be wrong. Inference and training take the same file
lock for every change. They verify hashes and load weights before taking the lock.

Boot repair only restores a missing or dangling `active` link. A bundle that exists but
fails to load is reported and left active; switching models is a decision for a person.
