# Independent finite-score reference probe

Purpose: validate only the requested synthetic scoring edge cases; this is not a model review or data analysis. No real `Y`, fitting, source outcome/cache inspection, network access, or biological inference. Durable probe: `reference_scoring_edges.py`.

## Exact reference math

**Energy score.** For forecast law `F` and target `y`, `ES(F,y)=E|X−y|−½E|X−X′|`, with independent `X,X′~F`. A weighted Gaussian mixture with weights `w_k` and one draw `X_k` per component has the usual weighted V-statistic `Σ_k w_k|X_k−y|−½Σ_{k,l}w_kw_l|X_k−X_l|`. Its diagonal terms are identically zero, so its expectation exceeds the true energy score by

`½Σ_k w_k² E|ε_k−ε_k′|`, where `ε_k,ε_k′` are independent within-component noise draws.

For one component `N(0,1)` and `y=0`, true CRPS is `(√2−1)/√π = 0.2336949773`, but the one-draw V-statistic expectation is `E|ε|=√(2/π)=0.7978845608`; the difference is `1/√π=0.5641895835`. An unbiased expectation estimator uses independent stratified draw sets `X_k^A`, `X_l^B` and cross distances, including component-index diagonal pairs:

`Σ_k w_k |X_k^A−y| − ½Σ_{k,l}w_kw_l|X_k^A−X_l^B|`.

**Finite ensemble.** For `M` iid Uniform(0,1) forecast draws and an independent Uniform target, NumPy `method="linear"` (type-7) quantiles satisfy `E[Q(p)]=(1+(M−1)p)/(M+1)`, from the expected uniform order statistics. Thus expected coverage of the nominal `[Q(.05),Q(.95)]` interval is exactly `.90·(M−1)/(M+1)`, not `.90`. At `M=16` this is `0.7941176471`. In contrast, with `r=# {draw < target}` and independent `U~Uniform(0,1)`, randomized rank PIT `(r+U)/(M+1)` is exactly Uniform(0,1): the target rank among `M+1` continuous exchangeable values is uniform on `{0,…,M}`.

**Gaussian-moment ellipse.** A chi-square ellipsoid built from a multimodal mixture’s mean and covariance is not an exact mixture prediction region: chi-square nominal coverage is exact under the corresponding multivariate Gaussian law, not a general mixture. Its actual coverage is the mixture-weighted sum of each component’s probability inside that common ellipsoid and need not equal the nominal level. No extra computation was needed for this point.

## Bounded synthetic run

Exact command: `./.venv/bin/python experiments/toyoshima_closure_pilot_round/review/reference_scoring_edges.py`  
Exit: `0` (`all_checks_pass: true`)  
Seed: `20261112`; NumPy `2.4.6`, SciPy `1.17.1` in the existing repository `.venv`.

- Three-component 1D Gaussian mixture, 50,000 replicate pairs: exact ES `0.3375794467`; predicted diagonal V-statistic bias `0.1946454063`; expected biased V score `0.5322248531`. Observed V mean `0.5312014058` (MC SE `0.0012571540`); independent cross-set mean `0.3351400570` (MC SE `0.0014407616`), including `i=j` cross-component-index distances. Both matched their analytic expectations within 6 MC SE. One-component closed-form identity passed.
- `M=16`, 100,000 independent Uniform ensemble/target replicates: expected type-7 5–95% interval coverage `0.7941176471`; observed `0.79552` (MC SE `0.0012786509`). Randomized-rank PIT ten-bin frequencies were `[0.09850, 0.10037, 0.09987, 0.10065, 0.09951, 0.10092, 0.10001, 0.10054, 0.09946, 0.10017]` (max absolute deviation `0.00150` from `0.1`). Both checks passed their bounded 6-SE tolerances.

These are seeded synthetic mathematical checks, not iid-frame or biological evidence and not the full Gate 1 release review.
