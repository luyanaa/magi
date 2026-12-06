# H_mean Gate 1 preparation — not a completion disposition

This is a prepared independent reference/checklist, not a Gate 1 completion or a real-data result. H_mean remains subject to Main's later explicit Gate 1 release after Fast's final family implementation and CLI proof. No real cohort response values, features, fits, predictions, or scores were read or run here.

Frozen design source: `mean/protocol.json` (SHA-256 `a3c7cf2827b31cdca28233a8bf60843042cf3cf4df93b86d17fe7bf5449921c9`). The independent synthetic-only implementation is `review/gate1_mean_ridge_reference.py`; it imports no producer or prior-experiment code.

## Independent weighted-ridge numerical reference

Frozen target: for the source-only OOF rows and weights normalized to sum 1, compute weighted population feature means/SDs and residual-output means/SDs; exact zero SD maps to 1 and the coordinate remains. In standardized coordinates, minimize

`sum_i w_i ||u_z,i - b0 - beta^T x_z,i||^2 + 0.1 ||beta||_F^2`,

with the intercept unpenalized and the same `lambda=0.1` for both B-only and B+d. The reference constructs augmented weighted least squares

`A_aug = [diag(sqrt(w)) [1, X_z]; sqrt(0.1) [0, I_p]]`,

`U_aug = [diag(sqrt(w)) U_z; 0]`,

then independently solves the equivalent KKT normal equations with penalty `diag(0, 0.1 I_p)`. This explicitly leaves the intercept unpenalized. Coefficients/predictions are returned after undoing weighted residual-output scaling; correction is added to the exact common old full-P mean. The reference also exposes raw per-row `MSE2=||Y-m||^2/2`.

Synthetic-only probe was run against this standalone script (no producer, data loader, or real inputs): 9 rows with nonuniform weights summing to 1, three retained features including one exactly constant column, and two outputs. Augmented-WLS/KKT max coefficient difference was `4.44e-16`, KKT gradient infinity norm `4.44e-16`, weighted raw residual sums were `[6.55e-17, 1.41e-16]`, the exact zero-SD output scale was `1` with zero prediction error, and the standardized objective was `0.22443092223591332`. Constant dimensions are detected by exact equality, not a small-variance threshold, and retained with scale 1. This is only a numeric reference probe, not a producer comparison or Gate 1 disposition.

## Source-P / OOF lineage checklist for the later Gate 1 audit

- [ ] Bind the final producer/CLI proof to the exact frozen `mean/protocol.json` SHA and source-code identity. Do not score held targets in Gate 1; no real-data execution without Main's release.
- [ ] Only after explicit Main authorization for a dataset read, verify SHA-256 over each complete `.npy` file (header plus body) against the frozen source plan before loading array payload; mismatch stops. This preparation did not load any real payload.
- [ ] For each outer held physical animal `h`, reconstruct `S=AN_group\\{h}` by removing every record of `h` in both AN; fit only same-AN donors. The held mean anchor is the exact old selected full-P model and analytic `m_P=g+rho*d+E_P[e|B]`; do not reselect/refit it, use `g+rho*d`, or substitute another baseline.
- [ ] For every source animal `a∈S`, independently build its OOF baseline as `Ppolicy(S\\{a})`. Its rho/eta LOAO selection is wholly inside `S\\{a}`: evaluate all 25 frozen candidates `rho∈{0,0.25,0.5,0.75,1}` × `eta∈{0.05,0.10,0.25,0.50,1.00}`; for each inner validation `v`, fit each candidate only on `S\\{a,v}`, with training G cross-fit inside that pool and validation-v G fitted without v. Apply the old raw-coordinate NLL2 aggregation and failure rules; exact candidate tie order is larger eta then larger rho, and each fit's start is old maximum source joint likelihood with lower seed on a tie. Fit the selected policy on `S\\{a}` and use it to predict a. Do not reuse outer-S residuals, rho/eta, G fits, scalers, or model selection for a's own residual.
- [ ] Audit feature/data boundary separately from donor fitting: a is excluded from its own baseline/G moments/hyperselection, but its already-observed prefix may be passed through that donor-only fitted G to form its prediction row (`g,d,B`). No `Y_a` or target/future suffix can enter that prediction's fitted quantities/features. Held animal h is likewise not a donor; its own observed prefix is allowed only as target input after source models are fixed.
- [ ] Require a complete OOF residual stack over every `a∈S`; if any nested P prediction fails/incomplete, builder must return `rows=None` and neither ridge arm may train. No partial-stack fallback or reweighting.
- [ ] Confirm OOF residual rows/weights are common to B-only and B+d; source weights are `1/(D_s R_a T_r)` and normalized to one over the source stack. Scalers use source OOF rows only. Apply the independent WLS/KKT reference to the fixed synthetic fixture and compare the producer's synthetic ridge output, including fixed lambda, standardized coefficients/intercept, inverse scaling, and predictions.
- [ ] Keep the P anchor identity distinct from new nested P-policy fits. Recompute the old `_fit_job` identity for pure old-cache loads and verify ordered actual `source_records`, immutable old code/input/model/hyperparameter fields, selected rho/eta and model family from the key; never infer family from the serialized top-level `model` field or filename. New selector/orchestration hash belongs in selection/receipt metadata, not pure-fit key. Old root remains read-only; no old-cell refit.
- [ ] Prior Gate B evidence is `experiments/toyoshima_mode_transition_round/review/phase_b_review.json`, property `fit_cache_cv_and_starts.selected_outer_json_cache_references`; it records 19 selected outer P cache references with cache path/key, selected rho/eta, and ordered source records. Those references contain no per-cache-file SHA-256 field; do not claim byte-level anchor verification from a nonexistent digest or refit old cells to manufacture one. Preserve/check the exact selected identities and parameters by read-only cache/job-key lineage.
- [ ] Preserve the complete registered support and failure accounting: 17 animals, 19 animal×AN units, 19 joint records, all 1,176 rows; record 23 remains AN0/R1/T54 and record 24 remains unsupported for missing RIMR. Any missing required pair makes the full contrast unavailable; never drop rows or renormalize weights.
- [ ] Check only the registered MSE2 contrasts (B+d vs old P, B+d vs B-only, B-only vs old P) on identical rows/weights and preserve separate status/failure ledgers. No p/CI/bootstrap/permutation/equivalence/threshold/global PASS or effect veto.
- [ ] Gate 1 remains incomplete until Main explicitly requests the audit after Fast's final stable H_mean implementation/CLI proof; keep H_shape and all quad-only work out of this gate.
