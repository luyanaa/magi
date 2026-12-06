# P5-A-v2 inference repair appendix

## Status and separation

This is a transparent, post hoc repair of the inference implementation for the completed P5-A-v2 pilot. It is not the original predeclared analysis. The original frozen protocol, runner, result JSON, NPZ, and their hashes remain unchanged. The repaired implementation reads only saved `energy_score_batches`; it does not generate paths or refit N4SID.

The 36/36 successful fits and saved Energy Score/contrast point estimates remain valid descriptive pilot evidence. The original crossed-bootstrap intervals and `joint_pass=true` are not accepted as inferential stage gates. The stored `(R,T)=(20,56)` choice is not accepted as a confirmatory design. Confirmatory remains HOLD and unauthorized.

The repair implementation is `tools/p5_a_v2_inference_repair.py`. It writes only `results/blocker_b/p5_a_v2_inference_repair_v1_result.json` and `results/blocker_b/p5_a_v2_inference_repair_v1_arrays.npz`, and only after (1) a separate independent-review manifest matches the exact implementation, documentation, and test hashes and (2) explicit reanalysis authorization. Output publication uses atomic no-clobber links, including against concurrent writers. No real reanalysis is authorized by this appendix.

## Shared-batch crossed bootstrap

For each bootstrap replicate, independently resample training bundle clusters and test-path clusters. For each sampled test-path draw, resample its Monte Carlo batch IDs once, then use those batch indices for every sampled bundle and every paired metric. Reuse the same row/path/batch draw across current/history conditions, N4/N16/N32, and the two primary contrasts. Repeated draws of a path may receive separate within-path batch resamples, but each such path draw uses the same batch IDs across bundles.

This preserves the forecast-normal batches shared across bundles and paired conditions. Oracle history-gain scores are constant across the bundle axis; duplicating them across any number of bundles must leave their Monte Carlo contribution unchanged. The row resample therefore cannot manufacture independent Oracle batch observations.

The separate Oracle feasibility gate remains the original test-path bootstrap of path-level contrasts averaged over origins and score batches. It does not resample Oracle values through the bundle axis. Its stored lower bound remains the precision reference; it is not interchangeable with the repaired crossed-bootstrap interval for `delta_history_oracle`.

The repaired crossed bootstrap reuses the original `32_010_000 + replicate` seed and consumes the bundle and path draws before generating the corrected shared-batch table. Its path indices therefore match the original gate bootstrap replicate-by-replicate. Batch indices are regenerated with the corrected common-batch shape; repaired metric draws are not represented as reproductions of the old intervals.

## Precision variance model

For the two vector outcomes—N32 history gain and N4-to-N32 gap reduction—use the balanced approximate random-effects model

$$D_{rtb}=\mu+a_r+p_t+i_{rt}+c_{tb}+e_{rtb},$$

where $a_r$ is training-bundle variation, $p_t$ is test-path variation, $i_{rt}$ is bundle-by-path interaction, $c_{tb}$ is a path-by-batch Monte Carlo effect shared across bundles, and $e_{rtb}$ is bundle-specific residual Monte Carlo variation. Each component is a full 2×2 covariance matrix; off-diagonal terms retain covariance between the primary contrasts. The additive decomposition is a planning approximation, not an exact identity for Energy Score randomness.

Under independent components, the covariance of the R×T×B grand mean is

$$\operatorname{Var}(\bar D)=\frac{\Sigma_a}{R}+\frac{\Sigma_p}{T}+\frac{\Sigma_i}{RT}+\frac{\Sigma_c}{TB}+\frac{\Sigma_e}{RTB}.$$

In particular, the shared path×batch term does not shrink as $1/R$. The balanced method-of-moments estimator uses the following multivariate mean-square covariance matrices, each with the standard balanced ANOVA scaling:

- $MS_R=TB\,\mathrm{Cov}(\bar D_{r..})$;
- $MS_T=RB\,\mathrm{Cov}(\bar D_{.t.})$;
- $MS_{RT}=B\,\mathrm{Cov}(\bar D_{rt.}-\bar D_{r..}-\bar D_{.t.}+\bar D_{...})$;
- $MS_{TB}=R\,\mathrm{Cov}(\bar D_{.tb}-\bar D_{.t.})$;
- $MS_E$ is the residual sum-of-products divided by $T(R-1)(B-1)$ after removing the grand, bundle, path, bundle×path, and shared path×batch terms.

The raw components are $\Sigma_e=MS_E$, $\Sigma_i=(MS_{RT}-MS_E)/B$, $\Sigma_c=(MS_{TB}-MS_E)/R$, $\Sigma_a=(MS_R-MS_{RT})/(TB)$, and $\Sigma_p=(MS_T-MS_{RT}-MS_{TB}+MS_E)/(RB)$. Shared MC is estimated explicitly; it is not separately added again to a path component.

The precision simulation generates $c_{tb}$ once per test path/batch and broadcasts it across R bundles; $e_{rtb}$ is generated independently by bundle/path/batch. All grid cells use the existing fixed R/T grids and the stored Oracle path-gate lower bound as $\delta_{ref}$. Variance-component estimation uncertainty is plug-in and is not propagated; this is recorded as a planning limitation.

Each grid record reports its projected-component `predicted_mean_covariance`, making the $1/(TB)$ shared-batch contribution and cross-contrast covariance explicit at every R/T cell.

## PSD and grid-rule diagnostics

Report each raw component covariance, eigenvalues before projection, projected eigenvalues, Frobenius change, and relative change. The primary PSD treatment is componentwise nearest-PSD positive-part projection. Minimum diagonal loading is a conservative projection sensitivity. Re-run the same planning streams under both so changes in candidate grid cells are visible; do not choose a larger cell post hoc.

Reproduce the legacy 95% Wilson rule exactly: the lower Wilson bound for both-contrast half-width attainment at $0.25\delta_{ref}$ must be at least 0.90, and each null-coverage Wilson interval must contain 0.95. Also report 90% and 99% Wilson-level sensitivities and the signed distance from 0.95 to the nearest interval edge. A Wilson interval containing 0.95 is a compatibility check, not evidence that coverage is at least 0.95. Report all 30 predeclared grid cells. Any returned cell is a planning candidate only, not an authorized confirmatory sample size.
For context, the original `(20,56)` second null-coverage estimate was `0.944`, with 95% Wilson interval upper endpoint `0.950038794`—only `0.000038794` above the inclusion boundary. The repaired report must expose the interval endpoints and confidence-level sensitivity; it must not treat this boundary crossing as robust coverage evidence.

## Review and execution gate

Synthetic tests cover synchronized batch resampling, Oracle-duplication invariance, shared versus independent MC scaling, cross-outcome covariance, variance-component recovery, PSD projections, and Wilson-boundary sensitivity. An independent read-only reviewer must approve the exact implementation, appendix, and tests before real-array inference is run.

Only after that review and separate explicit authorization may the script recompute intervals and the precision grid. It verifies hashes for the frozen input artifacts and refuses to overwrite existing repair outputs. The new derivative records source hashes, old-versus-repaired interval endpoints, variance/PSD diagnostics, and grid-selection sensitivity. It does not alter the original result or authorize confirmatory fitting.
