# Toyoshima pattern-window experiment card

## Frozen question
Within a fixed finite Gaussian ridge family, does the history of the first three independently fitted PCA modes improve prediction of a future six-dimensional window summary over the **full instantaneous neural vector plus a strong nominal clock**?

This is a prospectively frozen reanalysis of exposed records, not a blind-animal study. It makes no claim about physical Markov insufficiency, causal control/mechanism, physical closure, behavior, cross-record transfer, or population generalization. The processed ratio already includes upstream median filtering/filling, detrending, and per-trace mean/SD scaling with unknown temporal support. Raw YFP/CFP and new acquisition are out of scope.

## Four contrasts, fixed in advance
Report exactly these four contrasts separately: record6/H10, record6/H30, record4/H10, record4/H30. For each, the primary result is the **equal-cycle mean of paired per-cycle normalized joint-NLL differences** (history minus baseline; negative is better). Also report median paired cycle difference, paired ES cycle summaries, and separate lower-is-better improvement counts/actual denominators for NLL and ES. Disclose all four directions and calibration support/fit diagnostics even if mixed. Do not select a winning record or horizon, pool records/horizons, compute significance tests, or treat cycles/frames as independent animals. ES is complementary, not a veto or unified scientific acceptance gate.

## Records and clocks
- Primary sample6: animal6, all 83 literal channels, 6000 frames, exact rate 5.708529939465131 Hz; analysis phase uses manifest-rounded first/half-period 171.256 frames.
- Independent refit sample4: animal4, all 58 literal channels, 6000 frames, exact rate 5.7136388215399005 Hz (not ideal 5.714285714285714); analysis phase uses rounded 171.409-frame fields. No channel matching, dropping, substitution, or parameter transfer. Each record independently fits all transforms, PCA, selection, coefficients, and covariance.
- Use the stored nominal input `u_nom` unchanged. Analysis phase follows the old Schedule convention at origin t: `2π(t-first_frame_rounded)/(2*half_period_frames_rounded)`. The 9 clock columns are stored `u_nom(t)`, then sin/cos harmonics 1–4 in ascending harmonic order. These are nominal schedule features, not measured stimulus delivery.
- Independently validate stored trial half-cycle intervals with exact `rate_hz × manifest seconds`; sample4 has one-frame interval differences at indices 20/21. Full-cycle edges remain the frozen preflight edges from `floor(first_rounded + 2*k*half_period_rounded)`. The distinct clocks are retained and never used to rebuild stored input.
- H10 = ceil(10×exact rate) = 58 frames; H30 = floor(30×exact rate+0.5) = 171 frames for both records. Realized durations: sample6 10.1602340033 s / 29.9551726650 s; sample4 10.1511491733 s / 29.9283880800 s.

## Target and predictor definitions
For a fit stage, fit per-channel PCA mean and population SD only on every frame in `[edge0, edge_k)` for the coefficient-fit cycles `[0,k)`, excluding pre-stimulus frames. A prior frame may still provide legal causal history. Replace PCA channel scales `<1e-6` by 1 but retain channels. Fit standardized covariance with ddof=0 using NumPy symmetric `eigh`; save top 3 actual eigenvectors/eigenvalues, orient each by making its largest-absolute-loading (first-index tie) positive. Do not reject or canonicalize eigenvalue spectral ties: save the signed `V` readout and acknowledge possible basis rotation/nonuniqueness, with no cross-fit biological correspondence. Require at least 3 nonconstant training channels and all top-3 eigenvalues >1e-12; otherwise fail that fold without padding or shrinking.

Transform `z_t=((Y_t-mu)/scale)@V`. For each origin t and H, target `M_t` is the three coordinate means followed by three population SDs (ddof=0) across `[t+1,t+H+1)`. The current frame is excluded. Use stable two-pass window statistics; retain a true zero SD exactly and never floor observed target SDs. Fit six target means/scales (ddof=0) from common legal coefficient-fit target rows only; scales `<1e-6` become 1. Both groups share the target normalization; all selection/scoring is in that normalized six-dimensional space.

Baseline features are `[full Y_t, clock_9(t)]`. Experimental features append `z` at delays `[6,29,57,114,171]` frames (nearest frames to `[1,5,10,20,30]` seconds), 3 coordinates per delay, 15 extra dimensions. Inherit the inspected regression scaler rule: fit population SD on common legal coefficient-fit origins only, with scale `<=1e-12` set to 1. The intercept is unpenalized.

## Chronology and selection
Each stage's legal origins are stride-1 integers `t >= max(stage_start, lag_max)`, `t+H < stage_stop`, and t must itself be in the stage. Every future target window is fully inside its designated fit/calibration/validation/test block. Causal past may precede a block; there is no origin at `stage_start-1`. Models share origins within an H; H10/H30 need not share them.

| Outer fold | Inner coefficient fit | Inner calibration | Inner validation | Final coefficient fit | Final calibration | Test |
|---|---|---|---|---|---|---|
| 1 | cycles `[0,6)` | `[6,8)` | `[8,10)` | `[0,8)` | `[8,10)` | `[10,12)` |
| 2 | `[0,8)` | `[8,10)` | `[10,12)` | `[0,10)` | `[10,12)` | `[12,17)` |

For each record × fold × horizon × group, select from lambdas `[1e-4,1e-3,1e-2,0.1,1,10,100,1000,10000]` by minimum **mean per-origin** inner-validation normalized joint Gaussian NLL; exact ties choose larger lambda. Refit PCA and every scaler on the final fit block after selection. Use a multioutput ridge objective `mean squared vector error + lambda * ||standardized non-intercept coefficients||²`.

Covariance comes only from separate calibration residuals: center residuals, ddof=1 sample covariance, `0.9*S + 0.1*diag(S) + 1e-6*I6`; no calibration mean correction/refit. Check finite and symmetry at `100*float64_eps*max(1,FrobeniusNorm)`, then successful Cholesky, with no adaptive jitter, eigenvalue floor, or pseudoinverse. Save all nine candidate statuses/losses and final model arrays.

## Scoring and diagnostics
Primary score: normalized six-dimensional joint Gaussian NLL. Complementary ES uses one fixed PCG64-generated 128×6 standard-normal matrix shared across both groups and all origins for each record/fold/H; seed `20261112 + sample_id*10000 + one_based_fold*100 + one_based_horizon`. Record the NumPy version. Use the unbiased off-diagonal U-statistic pair term and do not clamp finite-sample ES, even if slightly negative. Also report six analytic normalized marginal Gaussian CRPS values, empirical 50/80/90% chi-square(6) ellipsoid coverage, and analytic per-origin negative raw-SD support probabilities. Gaussian predictions/draws are never clipped.

Attribute each forecast to its origin cycle (`edge_c <= t < edge_(c+1)`). Count a boundary-crossing target when its exclusive end exceeds the next edge. The within-cycle sensitivity subset uses the same frozen predictions where target end is at/before the cycle edge; no refit or re-selection. Report per-cycle mean metrics and paired history-minus-baseline deltas, then equal-cycle mean and median. Preserve all seven planned cycle statuses/supports. Unsupported cycle/quadrant/subset is `unsupported_no_origins` with null metrics; distinguish it from numerical failure. If partial, only valid-subset summaries are descriptive and show actual denominators.

Phase diagnostics use neutral uniform Q1–Q4 origin-phase bins, no behavior/fast-rise/recovery labels. Compute cycle×quadrant means/counts first, then equal-cycle summaries across available cells and explicit missing bins; save pure-subset phase counts. H171 within-cycle support has no Q3 origins and only 2–5 Q4 origins per test fold, so it is not an unbiased “cleaner” replication. No iid-frame or cycle p-values, bootstrap, or population CI from two animals.

## Failure behavior, provenance, and gates
Any nonfinite input/target/prediction/residual/covariance/score fails its affected fold; preserve traceback and never drop rows/channels. Only an expected ridge `LinAlgError` marks that lambda `failed_linear_solve` with null serialized NLL; other exceptions fail the fold. All candidates invalid or selected final refit failure means fold failure, never fallback to a runner-up. If either model group fails, comparison is not estimable. JSON is strict (`allow_nan=false`); internal infinity never serializes. Continue other prespecified folds/record without animal replacement.

Save per-origin targets, predictions, scores, sufficient replay parameters, and raw-byte SHA-256 identities for signal, labels, stored input, trials, manifest, and dependency code. Phase 1 is metadata/header/labels/stored-input/hash only plus synthetic checks. **No neural numeric payload decode, real PCA, target, fit, or score before explicit Gate1 release.** The release manifest pins protocol/code hashes and narrow synthetic evidence. After Gate1, run sample6 once then independent sample4 once. Gate2 review establishes numerical replay correctness. These are two technical gates, not a unified scientific acceptance gate.
