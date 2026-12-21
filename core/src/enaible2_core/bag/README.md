# bag

The evidence pool combines class probabilities across images to evaluate a bag.

| Module | Contents |
|---|---|
| `pool` | the evidence pool the station runs: evidence, confidence `Q(c*)`, decision rule |
| `complete` | the default computation over all occupancy hypotheses, without sampling |
| `policy` | pool settings, the policy file and its refit from calibration evidence |
| `poisson`, `build` | the Poisson-multinomial DP and the matrix it runs on |

The pool accepts `ClassifiedInstance` objects from any classifier. Training checks
the configured thresholds on calibration data and can optionally fit new thresholds.

The pool computes `Q(c*)`, the probability that a bag holds exactly the ordered parts. The
derivation, the cost and the sampled computation for large orders are described in
[docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

Classes outside the bill of materials (BOM) count as foreign. Grouping them limits
the number of states while retaining evidence of unexpected parts.

The pool treats posteriors as probabilities, so a result is only as good as the
calibration of the classifier.
