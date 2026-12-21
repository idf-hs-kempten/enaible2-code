# calibration

The station uses NumPy to calibrate classifier logits without loading PyTorch.
The pool policy stores the fitted temperature.

- `fit_temperature(logits, targets) -> (temperature, ended_on_a_bound)` minimizes the
  negative log-likelihood over `b = 1/T`. This convex optimization uses float64
  Newton steps within a bisection bracket.
- `softmax(logits, temperature=1.0)` is the row-wise softmax the pool uses.
- `TEMPERATURE_BOUNDS = (0.01, 100)`. A fit that ends on a bound is reported, not clipped.

Invalid input (NaN or inf logits, targets outside the columns, mismatched lengths) raises
`ValueError`.
