# bundle

The model bundle format and the registry that installs, activates and rolls back bundles.
Training builds bundles, production-inference activates and loads them. Torch is only
needed by `Registry.open(deep=True)`, which recomputes the weight hash.

## Bundle

```
bundles/<YYYYmmdd-HHMMSS>_<hash8>/
    manifest.json  classifier.pt  sam3.ref.json  pool_policy.json
    evidence-synth.npz  classes.json  metrics.json
```

`<hash8>` comes from the classifier's `state_dict_sha256`. `build_bundle` checks that the
policy belongs to the weights, the evidence to the policy and the class table to the model
before anything can be installed. Every shipped file is hashed in the manifest. Refits
written later (`pool_policy.<hash16>.json`) are derived and not part of it.

## Registry

```
<root>/bundles/<id>/   active -> bundles/<id>   factory   activations.jsonl   .lock
```

- Installing and activating are atomic renames; a power cut leaves the old or the new state.
- Bundles are ordered by install generation, not by the clock.
- Status is `candidate`, `active`, `retired` or `invalid`; the `active` link is authoritative.
- `activate(..., smoke_test=...)` restores the previous bundle if the smoke test fails.
  `rollback()` reactivates `previous_id()`.
- `ensure_active` (boot repair) restores only a missing or dangling `active` link. A bundle
  that fails to load is reported, not replaced.
- `prune(keep, keep_candidates=...)` never deletes the active or the factory bundle.
- The registry verifies files before acquiring the exclusive lock on `.lock` for each change.
