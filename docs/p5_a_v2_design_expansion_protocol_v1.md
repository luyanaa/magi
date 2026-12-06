# P5-A-v2 design-expansion protocol v1

_Status: independent protocol review approved; expansion/resource benchmark and confirmatory execution remain unauthorized._

---

## Protocol status and boundaries

| Field | Value |
| --- | --- |
| Protocol version | v1 |
| Review state | Independent protocol review approved (reviewed content SHA-256 `3b3a48a61b7bbd8e7d60b0092e33c0d0e91ae83487f02cf2d796b4e9451a97e2`); execution unauthorized |
| Expansion simulations authorized | No |
| Resource benchmark authorized | No |
| Confirmatory sample size selected | No |
| Confirmatory execution | HOLD; not authorized |
| Pilot retraining, new paths, or N4SID refits | Out of scope |
| Full P5-A claim/power | Not assessed here; separate three-contrast claim/power review required |

P5-A-v2 pilot and saved-array inference repair are complete. The repair result review approved the saved-array analysis. The separate design review recommended an expansion rather than selecting `(16,32)` or declaring that no grid can qualify. The legacy `(16,32)` cell remains an unapproved candidate only. P5-B, P5-C, G4, 192D, and MAGI remain gated.

This protocol expands the **design uncertainty and decision analysis**, not the R/T grid. It re-evaluates the existing 30 cells only. If none qualifies, report no qualifying cell on this frozen grid; do not add larger cells during execution. Any expanded grid requires a versioned protocol amendment, new independent review, and separate simulation authorization.

## Reviewed inputs and estimands

Use only the completed pilot arrays and reviewed derivative; do not generate new process paths or refit N4SID.

- Frozen v2 protocol: [`p5_a_v2_protocol.json`](../results/blocker_b/p5_a_v2_protocol.json), SHA-256 `95e0928f9a8ce5d08c4d7d0618641e6bd216d21a993ad9a6284c3b426dd10535`.
- Repaired result: [`p5_a_v2_inference_repair_v1_result.json`](../results/blocker_b/p5_a_v2_inference_repair_v1_result.json), SHA-256 `440f71b78ba2dab3dd0c04703e923286f078d6bc0eb949f019de977737b83f80`.
- Saved arrays: [`p5_a_v2_inference_repair_v1_arrays.npz`](../results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz), SHA-256 `385d218d17810e485c88b660197a6aa41d107a51a46d4718b543b0a3b3b13090`.
- Method reference: [`p5_a_v2_inference_repair.md`](p5_a_v2_inference_repair.md), SHA-256 `c095860066a6f7ade0fbbe899429516a146c17912bd1cd0dbc83a7fdd7d1acfb`; estimator implementation `tools/p5_a_v2_inference_repair.py`, SHA-256 `f7d27f2d2ffd4c8ee68c46b9e67b16cd18d8d4a05cf2fe0141c2968481e63099`.

The two design outcomes are the N4SID N=32 history-gain contrast and the N4-to-N32 gap-reduction contrast. The original precision reference remains fixed at `delta_ref = 0.07875613491316606`; the half-width target remains `0.25 * delta_ref` for both contrasts. It is not re-estimated or selected from the expansion results.

For each two-outcome study, use $D_{rtb}=\mu+a_r+p_t+i_{rt}+c_{tb}+e_{rtb}$, where $a_r$ is training-bundle variation, $p_t$ test-path variation, $i_{rt}$ bundle-by-path interaction, $c_{tb}$ a path-by-batch effect shared across bundles, and $e_{rtb}$ bundle-specific residual variation. Conditional on the outer covariance set, the five zero-mean Gaussian components are mutually independent and independent across their indexed units; each has a full 2×2 cross-contrast covariance. This additive decomposition is a planning approximation, not an exact identity for Energy Score randomness. For $R$ bundles, $T$ paths, and $B=8$ batches,

$$\operatorname{Cov}(\bar D)=\frac{\Sigma_a}{R}+\frac{\Sigma_p}{T}+\frac{\Sigma_i}{RT}+\frac{\Sigma_c}{TB}+\frac{\Sigma_e}{RTB}.$$

This protocol evaluates inference validity and precision planning for the two N4SID contrasts only. The full P5-A joint claim requires positive lower bounds for all three primary contrasts, one of which is the Oracle history-gain contrast; its path-only feasibility gate remains separate. This protocol does not estimate the probability of that full claim; a selected cell is only a precision-planning candidate until a separate claim/power assessment covers all three contrasts and the Oracle gate.

Coverage validity and precision sufficiency are separate gates; neither can compensate for the other. No monotonic improvement in coverage or precision with increasing R or T is assumed.

## Coverage target and interval procedure

**Protocol choice: joint simultaneous coverage for the two N4SID contrasts.** The coverage simulations set the centered mean vector to $\mu=(0,0)$ and test whether both intervals cover zero. The percentile procedure is translation-equivariant, so this assesses interval coverage at the true centered values; it is a centered coverage-calibration check, not power or the probability that the three P5-A lower bounds are positive. Marginal coverage for each contrast is reported but is not the release gate.

For each synthetic study, draw 5,000 corrected crossed-bootstrap resamples independently. Use the same resampling table for both contrasts and both PSD treatments. Compute each contrast's percentile endpoints along the bootstrap-replicate axis (`axis=0`) with NumPy `quantile(..., method="linear")`; the intervals $I_k=[L_k,U_k]$ are closed at both endpoints. Use two-sided 97.5% marginal intervals at quantiles 0.0125 and 0.9875; Bonferroni across the two contrasts gives a simultaneous 95% interval family. Define the joint coverage indicator

$$C_{RT}=\mathbf{1}\{0\in I_1\ \text{and}\ 0\in I_2\}.$$

The synthetic sample's true contrast values are zero; coverage is the event that zero is inside both closed intervals. The procedure being calibrated is the randomized finite-5,000-bootstrap algorithm, including independently generated bootstrap resampling tables for each inner study. The Monte Carlo bounds quantify this simulation's success probability, not claim power under an alternative.

For precision, define the joint attainment indicator

$$P_{RT}=\mathbf{1}\{h_1\leq0.25\,\delta_{ref}\ \text{and}\ h_2\leq0.25\,\delta_{ref}\},$$

where each $h_k=(U_k-L_k)/2$ uses the same closed 97.5% marginal interval endpoints. The target attainment probability remains 0.90.

## Outer covariance-uncertainty propagation

Use the saved 12 training bundles, 32 test paths, and 8 common Monte Carlo batches. The outer resample is an uncertainty calculation over these observed clusters, not 1,000 new independent bundles.

1. Generate 1,000 deterministic outer resamples. Independently resample bundle IDs and test-path IDs with replacement. For each sampled test-path draw, resample its batch IDs once and reuse those indices across every sampled bundle and both contrast outcomes.
2. Re-estimate the full five 2×2 component covariance matrices jointly for each outer resample using the balanced approximate random-effects/method-of-moments estimator frozen in the linked method reference and implementation. Preserve off-diagonal cross-contrast covariance; never estimate the contrasts separately or substitute an estimator.
3. For each raw covariance matrix $A$, use float64 and symmetrize as $(A+A^T)/2$. The primary positive-part projection is $Q\operatorname{diag}(\max(\lambda_j,0))Q^T$. The fixed sensitivity projection is $A+sI$, with $s=\max(0,-\lambda_{min}(A))$. Symmetrize each projected result. Factor each matrix by eigendecomposition as $F=Q\operatorname{diag}(\sqrt{\max(\lambda_j,0)})$ and generate effects as $ZF^T$. Fail on non-finite values or a minimum eigenvalue below $-10^{-10}$ before factorization; clip only remaining negative roundoff to zero. Do not add jitter. Record all raw/projected eigenvalues and Frobenius changes. Both projection treatments must pass; the sensitivity treatment cannot choose a different cell.
4. For each R/T cell and projection treatment, calculate the largest eigenvalue of its projected 2×2 predicted mean covariance. Sort outer draws by `(largest_eigenvalue, outer_index)` ascending; ties are broken by `outer_index`. Split this fixed order into ten equal rank deciles of 100 draws each. Retain each full five-component covariance draw within its decile.
5. For every cell, decile, and projection treatment, run 5,000 inner studies. Each inner study independently draws one outer covariance set uniformly with replacement from that decile, then draws the full crossed random-effects data with shared $c_{tb}$ and bundle-specific $e_{rtb}$. Draw independent bootstrap weights for each inner study. Construct intervals and indicators exactly as specified above. All ten deciles must pass; this defines robustness only over the fixed outer ensemble below.

The outer robustness target is the finite, seed-fixed ensemble of 1,000 resamples and its deterministic rank deciles. Each decile's gate is the average success probability over its 100 outer members, sampled uniformly with replacement; it does not require success for every covariance matrix in that decile. No Monte Carlo confidence claim is made about the outer ensemble's decile cutpoints, and results do not generalize beyond this fixed empirical-bootstrap target or establish adequacy beyond the observed 12 bundles and 32 paths. Do not call these resamples new independent clusters or a population-level covariance confidence set. If any outer component estimate, PSD projection, interval draw, or required result record is non-finite, non-estimable, or missing, the overall result is **inconclusive**; do not drop it, replace it, generate more draws, or count it as an ordinary coverage/precision failure.

## Frozen grid and release rule

The v1 grid is the Cartesian product

- `R = {12, 16, 20, 24, 28, 32}` training bundles;
- `T = {32, 40, 48, 56, 64}` test paths;
- `B = 8` common Monte Carlo batches.

For each cell, decile, and each PSD treatment, let $S_C$ and $S_P$ be the successes among $M=5{,}000$ inner studies. Compute one-sided exact-binomial lower bounds

$$L(S,M;\alpha)=\operatorname{Beta}^{-1}(\alpha;S,M-S+1),$$

with $L=0$ when $S=0$. The release requirements are:

1. **Joint coverage:** $L(S_C,M;\alpha_{MC})\geq0.95$.
2. **Joint precision attainment:** $L(S_P,M;\alpha_{MC})\geq0.90$.
3. Both requirements pass in all ten outer deciles and under both PSD treatments.

There are `30 cells × 10 deciles × 2 outcomes × 2 PSD treatments = 1,200` one-sided Monte Carlo bounds. Set the familywise Monte Carlo error budget to 0.05 and use the Bonferroni value `alpha_MC = 0.05 / 1,200` for every bound. This controls Monte Carlo error across the frozen grid, uncertainty strata, outcomes, and projection treatments; it is separate from the Bonferroni interval construction for the two statistical contrasts. Any added grid cell, interval method, or decision endpoint increases the comparison family and requires a reviewed amendment before simulation.

The precision-planning candidate qualifies only if joint coverage and joint precision requirements pass in all ten deciles and under both PSD treatments; the separate gates do not compensate for each other. Among qualifying cells, identify the minimum `R*T`, breaking ties by smaller `R` and then smaller `T`. If no cell qualifies, report **no qualifying design on the v1 grid**. Do not select a larger cell post hoc, relax a threshold, change uncertainty strata, or rerun until a cell passes. Report per-contrast marginal coverage and precision diagnostics descriptively, plus joint indicators, outer covariance outputs, decile summaries, and every cell failure; descriptive diagnostics add no decision endpoints. A selected cell is not a confirmatory sample size and does not establish probability of the full P5-A joint claim; a separate three-contrast claim/power review is mandatory before that interpretation.

## Simulation budget, seeds, and stopping

The fixed maximum workload is 1,000 outer resamples; 30 cells; 10 uncertainty deciles; 5,000 inner studies per cell/decile/projection; and 5,000 crossed-bootstrap replicates per inner study. This is 3,000,000 synthetic study datasets and at most 15,000,000,000 bootstrap resample evaluations across both projection treatments. Process each cell/decile/projection in 50 chunks of 100 consecutive inner indices, for 30,000 fixed-size chunks total; do not materialize the full simulation tensor or write pilot-sized intermediate arrays. If this workload cannot complete within the resource gate below, report infeasible/incomplete and seek a reviewed amendment without reducing counts or changing methods.

### Runtime environment and capacity gate

The nominated environment is CPU-only Darwin 27.0.0 (arm64) with CPython 3.11.15, NumPy 2.4.6, SciPy 1.17.1, and Apple Accelerate BLAS/LAPACK. Use six worker processes, one native math-library thread per worker (`VECLIB_MAXIMUM_THREADS=1`), peak RSS at or below 6 GiB, and combined transient scratch plus complete run ledger at or below 8 GiB; require at least 8 GiB free scratch space before launch. The hard run limit is 24 hours. Record a software/platform/thread configuration digest, excluding hostname, user, and path identifiers.

After independent protocol approval and separate user authorization, perform a deterministic resource-only benchmark with the production runner, serializer, chunk size, six-worker schedule, and exact environment/configuration intended for the statistical run. Re-estimate the 1,000 outer covariance resamples from the saved arrays and compute all 30-cell/two-projection rank deciles, then process six concurrent 100-study chunks at the maximum R/T cell, one for each combination of deciles `{0,4,9}` and both PSD treatments, with 5,000 bootstrap replicates per study. Use the separate resource-only key namespace `(4,...)` defined below; discard outer and inner statistical outputs and exclude coverage/precision results from statistical outputs and denominators. The 1,000 benchmark outer resamples and 600 benchmark inner studies are resource-only work, not part of the statistical workload, and their outputs are never reused. Exercise the production `.npy` chunk serializer and fixed-shape outer/output-manifest serializer with schema-sized records. Record runner SHA-256, configuration digest, outer-stage time, six-chunk wave time, fixed setup/manifest serialization time, peak RSS, transient scratch high-water, and serialized bytes per completed chunk. The statistical run is allowed only if its runner hash and resource configuration exactly match the benchmark; any change invalidates the benchmark and requires repeating it.


Project the full run conservatively: 30,000 chunks require 5,000 six-chunk waves. Double `(measured outer-stage time + 5,000 × measured six-chunk wave time + measured fixed setup/manifest serialization time)`; the result must not exceed 24 hours. Double the measured peak RSS; it must not exceed 6 GiB. Double `(30,000 × maximum benchmark chunk bytes + complete outer/output manifest bytes + measured transient scratch high-water)`; the result must not exceed 8 GiB. The benchmark must use the production fixed-width NumPy structured-array ledger rows and atomic chunk publication so these projections include serialization and temporary-write costs. If any projected limit fails or cannot be measured, stop before statistical simulation and submit a reviewed budget/environment amendment; do not lower replication counts.

Use NumPy `PCG64` with `SeedSequence(entropy=20500623)` and fixed, disjoint spawn-key namespaces:

- `(1, outer_index)` for the 1,000 cluster/batch outer resamples;
- `(2, decile_index, inner_index)` for selecting an outer-draw rank within each decile and generating the maximum-size two-outcome standard-normal arrays; use the same base draws across cells and both PSD treatments, slicing to each cell's R/T dimensions.
- `(3, decile_index, inner_index, bootstrap_index)` for one corrected crossed-bootstrap index table per bootstrap replicate and inner study. Generate maximum-size uniform index arrays, map each value to the required cell size, and share the table across both outcomes, cells, and PSD treatments; bootstrap tables are independent between inner studies.
- `(4, 0, outer_index)` for the 1,000 resource-only outer resamples;
- `(4, 1, decile_index, projection_index, inner_index)` for benchmark decile selection and standard-normal arrays, with `projection_index=0` for positive-part and `1` for minimum diagonal loading;
- `(4, 2, decile_index, projection_index, inner_index, bootstrap_index)` for benchmark crossed-bootstrap index tables. Benchmark `decile_index` is `{0,4,9}` and each chunk's `inner_index` is `0–99`.

Grid order is ascending `R`, then ascending `T`; `outer_index`, `decile_index`, `inner_index`, and `bootstrap_index` are zero-based. No seed rerolls, result-dependent seed changes, new paths, or confirmatory seed generation. The run is fixed-size with **no data-dependent early stopping**. An interrupted run may resume only from its deterministic completed-index ledger; it may not add replications or change the frozen familywise error budget.

### RNG draw order

Construct each generator as `np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=20500623, spawn_key=key)))`; use float64 C-order arrays. For each outer stream, call `integers(12, size=12)`, then `integers(32, size=32)`, then `integers(8, size=(32, 8))` for bundle, path, and shared batch indices. For each inner stream, draw the outer-decile rank with `integers(100)` first, then standard-normal arrays in this order and shape: training bundle `(32, 2)`, test path `(64, 2)`, bundle-by-path `(32, 64, 2)`, shared path-by-batch `(64, 8, 2)`, bundle-specific residual `(32, 64, 8, 2)`. Slice prefixes for each cell and transform each outcome pair by its component covariance factor.

For each inner study and bootstrap replicate, draw independent uniform arrays in this order with `Generator.random`: bundle `(32,)`, path `(64,)`, batch `(64, 8)`. Map each value to an index with `floor(u*n)` for the target R, T, or B=8. Share the resulting resampling table across both outcomes, cells, and PSD treatments; use an independent table for each bootstrap replicate and inner study.

### Run ledger and resume

Use ledger schema `p5_a_v2_design_expansion_run_ledger_v1`. Store an outer-ensemble manifest with protocol SHA-256, input-source hashes, runner SHA-256, software/platform/thread configuration digest, entropy/spawn keys, all 1,000 outer indices, covariance outputs, sorted rank keys, and decile boundaries. Each 100-study chunk is one fixed-width NumPy structured-array `.npy`, committed atomically, with packed `align=False` rows in this order: `inner_index:uint16`, `selected_outer_index:uint16`, `L1:float64`, `U1:float64`, `L2:float64`, `U2:float64`, `coverage_1:uint8`, `coverage_2:uint8`, `joint_coverage:uint8`, `precision_1:uint8`, `precision_2:uint8`, `joint_precision:uint8`, `status:uint8`. Status `0` means complete with indicator fields in `{0,1}`; status `1` means non-finite/non-estimable and is inconclusive, with endpoint fields set to NaN and indicator fields to `255`. A status-1 row invalidates the entire run and is never included in a denominator. The run manifest binds every chunk to the protocol/input/runner/environment hashes. Store per-cell/decile/projection summaries with `M`, `S_C`, `S_P`, marginal diagnostics, and exact-binomial bounds.
The run manifest also records the passing resource-benchmark report SHA-256 and the projected runtime, peak RSS, and combined scratch/ledger size; missing or mismatched benchmark evidence blocks execution.


Resume only fully committed chunks whose exact key `(protocol_hash, source_hashes, runner_hash, environment_digest, entropy, projection, R, T, decile, inner_start, inner_stop)` matches, with `inner_start` inclusive and `inner_stop` exclusive; the 50 ranges per cell/decile/projection are `[0,100), [100,200), …, [4900,5000)`. Publish chunks atomically with no-clobber semantics. Ignore and rerun any incomplete temporary chunk using the same deterministic inner indices and spawn keys; preserve committed chunks and never count a chunk twice, add indices, change seeds, or alter denominators. A mismatched protocol/source/runner/environment hash invalidates both resume and the resource benchmark; rerun the benchmark after any runner or resource-setting change, and obtain a reviewed protocol amendment if statistical methods or workload change.

## Review and authorization sequence

```mermaid
flowchart TB
    accTitle: Design Expansion Approval Gates
    accDescr: Protocol review must finish before separately authorized simulations. Results are independently reviewed before a design decision, and confirmatory execution needs another explicit authorization.

    protocol[Freeze protocol v1] --> review{Independent protocol review approved?}
    review -->|No| revise[Revise and resubmit protocol]
    revise --> review
    review -->|Yes| authorization[Separate user authorization for expansion and resource benchmark]
    authorization --> benchmark[Pass fixed resource-only benchmark]
    benchmark --> run[Run only the frozen design simulation]
    run --> result_review[Independent result review]
    result_review --> decision[Precision-design decision]
    decision --> claim_power[Separate three-contrast claim/power assessment]
    claim_power --> confirmatory[Separate confirmatory authorization]
```

Independent protocol approval is not execution authorization. After the approved protocol and separate user authorization, pass the resource gate, then run the fixed design simulation. Obtain independent result review before the study owner selects or rejects a precision-planning candidate. A separate claim/power assessment of all three P5-A primary contrasts is required before treating that candidate as supporting the joint P5-A claim. Any confirmatory sample size still requires separate explicit authorization. Until then, confirmatory remains HOLD and all P5-B/P5-C/G4/192D/MAGI gates remain closed.
