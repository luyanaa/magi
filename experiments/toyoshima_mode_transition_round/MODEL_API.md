# Core API for the frozen mode-transition model

`density.py` and `background.py` are NumPy/SciPy-only mathematical primitives. Callers own folds, animal/record/transition weights, source-only cross-fitting, model tuning, scoring, and statuses for their fold cells. No function here reads experimental files or fits target-derived shared parameters.

## Weighted conditional density

```python
from density import WeightedScaler, prepare_joint, fit_prepared

shared_y = WeightedScaler.fit(source_Y, source_transition_weights)
prepared = prepare_joint(source_X, source_Y, source_transition_weights, y_scaler=shared_y)
model = fit_prepared(prepared, eta=0.25)
distribution = model.conditional(raw_X, shift=None)
log_q = distribution.logpdf(raw_Y)       # raw-coordinate joint log density, shape (rows,)
point = distribution.mean                # exact conditional mixture mean, shape (rows, 2)
intervals = distribution.marginal_interval(0.90)  # shape (rows, 2, 2)
```

- `WeightedScaler.fit(values, weights)` uses weighted population means/variances. A coordinate with exactly zero weighted variance keeps the coordinate with scale `1`; no feature or output is dropped. Weights must be finite and positive; they are normalized internally.
- `prepare_joint(X, Y, weights, y_scaler=None)` fits `X`'s source-only scaler and either fits `Y`'s scaler from those source rows or uses the explicitly supplied shared scaler. For `Mb`/`Mt`, fit one output scaler from their common source `Y`/weights and pass that same object to both calls. Pass `source-only` residual `Y` and its own fitted scaler for `P`.
- `fit_prepared(prepared, eta)` only accepts the frozen eta grid `{0.05, 0.10, 0.25, 0.50, 1.00}`. It executes all eight weighted k-means++ `PCG64` seeds `0..7`, hard weighted initialization, and up to 500 complete weighted shrinkage-EM updates. Finite SPD cap iterates remain eligible. It selects maximum source-weighted standardized joint log likelihood, exact ties to the lowest seed. The log-likelihood is only a start-ranking rule; this is not ordinary monotone ML-EM or a global-optimum claim. Failure of every start raises `DensityError(status="gmm_no_valid_start")` with per-start context; there is no alternate-K, diagonal, jitter, dropped-coordinate, or point fallback.
- `ConditionalGMM.conditional(X, shift=None)` takes raw input coordinates and computes the analytic Gaussian conditioning formula. `shift`, if provided, is a raw-output additive offset (vector `(2,)` or row matrix `(n,2)`), suitable for scoring `Y = shift + error`; it has unit Jacobian.
- `ConditionalMixture.weights` has shape `(n,2)`, `.means` has shape `(n,2,2)` in raw output units, and `.covariances` has shape `(2,2,2)` in raw units, shared across rows. Its component conditional covariance is computed once per component per `conditional` call, not once per row. `.mean` returns the exact mixture mean. `.logpdf(Y)` uses Cholesky/log determinants and log-sum-exp, subtracts the output scaler log-Jacobian, and returns raw-coordinate log density without exponentiating the density. `.marginal_interval(level)` returns deterministic central marginal intervals via Gaussian CDF and fixed 64-step bisection between the frozen `min(mu-10 sd)` / `max(mu+10 sd)` bounds; rows, coordinates and both endpoints are evaluated in batches at each fixed bisection step.
- `ConditionalGMM.to_json_dict()` returns JSON-compatible finite model parameters, source scalers, and all-start diagnostics; it contains no training rows and needs no pickle. `ConditionalGMM.from_json_dict(payload)` restores that parameter object without reading or fitting data. Serialize with `json.dumps(model.to_json_dict(), allow_nan=False)`.
- `DensityError.status` and `.context` retain failure class and diagnostics for caller cell accounting.

## Source-only background observer

```python
from background import fit_background, prefix_background

nuisance = fit_background(source_record_states, source_record_weights)
g = prefix_background(nuisance, target_record_states, prefix_counts)
```

- `source_record_states` is a sequence of raw `(L_r,2)` arrays; each record needs at least two finite states. `source_record_weights` has one positive finite weight per record and must sum to one within `1e-12`. Callers set weights to `1/(D_s R_a)`; states within a record are equally weighted. `fit_background` computes `mu`, within sample covariance `W` (`ddof=1`), between-record population covariance `V`, `q=sum(w_r/L_r)`, and `B=PSDclip(V-qW)` in the protocol's raw two-coordinate units.
- `prefix_background` takes one-based prefix counts (each includes the current state) and returns a `(number_of_origins,2)` matrix. It fits nothing from target input. Each output uses only `target_record_states[:count]`; finite checks and cumulative sums stop at the largest requested prefix, so an unused future suffix cannot affect an earlier observer. Its source-only gain is `B(B+W/n)^+`, using only the fixed 64-epsilon PSD roundoff allowance and the strict `3*eps*lambda_max` pseudoinverse cutoff. There is no jitter or dimension deletion. `B=0` and null-space directions return the source mean through the prescribed formula.
- `BackgroundNuisance.to_json_dict()` is a finite JSON-compatible moment/diagnostic representation; `BackgroundNuisance.from_json_dict(payload)` restores it without reading source records or refitting. `BackgroundError.status` and `.context` describe failures; invalid source or prefix cells must remain explicit in the caller's ledger.
