# Toyoshima closure pilot — independent review notes

Scope: technical evidence only; Cards A, B, C remain separate hypotheses, not a combined scientific pass/fail. This note records pre-score checks and reference math; it does not authorize reading target metrics, fitting, or accessing raw movies. Sources: `experiments/toyoshima_closure_direction_review/EXPERIMENT_CARDS.zh-CN.md`, `evidence.json`, and `experiments/toyoshima_observable_state/data_contract/contract.json`.

## Gate 1 — implementation + focused synthetic/train-only proof, before heldout scoring

- [ ] **Source/panel/clock:** sample 6 / animal 6; current configured signal is all 83 literal rows by 6000 frames, labels map row-for-row. Use per-record nominal `fps`, onset, period, stored stimulus and frame-index trials; nominal 30 s half-switch / 60 s full cycle only. `τ=1/fps`; `L=ceil(fps·60)+1=344` for the supplied sample-6 clock. No inferred global clock, measured delivery, record-3 substitution, dropped rows, or physical-input claim.
- [ ] **Causal eligibility and chronology:** train-only transforms/encoder/rank/hyperparameter selection; forward-chaining contiguous nominal cycles, never random frames. Every training target is strictly before its fold cutoff—including both `i+1` and `i+2` for direct joint fits. Heldout past context is allowed; heldout future is not used for fitting/selection or teacher forcing. State explicitly that upstream whole-trace detrend/normalization/filtering leaves this retrospective processed-signal prediction, not online/causal prediction.
- [ ] **State and one-step law:** retain the entire 83-vector history buffer and nominal phase; each sampled/predicted new `Y` deterministically shifts the buffer and advances phase using that record’s schedule. Verify boundaries, frame indexing, and phase update against stored trial intervals. No sparse-delay substitute or latent-label claim.
- [ ] **Baselines and output law:** phase/schedule-only, current-observation/phase, persistence, then regularized all-83 ARX/filtered-LDS precede optional richer models. Any compressed history decodes all 83 outputs and is fit on training data only. Check observable-space predictive distributions/calibration and freerun multi-horizon rollouts; do not report latent posterior-mean jumps as generic innovations. Covariance/support failure is “not estimable,” not silent channel loss or an undisclosed numerical rescue.
- [ ] **Direct versus composed two-frame law:** independently fit direct `q₂(y₁,y₂|S_i,φ_i,u_{i+1:i+2})` over the 166 new observation coordinates. Compare on identical heldout origins against the composed *joint* law below; both target frames obey train cutoff. Endpoint-only `y₂` comparison is explicitly weaker. Joint-score chain evaluation may condition on observed target `y₁`; free simulation must sample `y₁` from the model.
- [ ] **Score support:** score the 83 new coordinates (one-step) or 166 new coordinates (two-step), not the full buffer containing deterministic repeated lags. Use full joint density only when its covariance/support is defensible; pair multivariate proper scores with per-channel CRPS/PIT and joint calibration/coverage. Cycle/origin dependence is not iid-frame replication; do not use heldout outcomes to choose model, seed, rank, or mixture size.
- [ ] **Card C prior scoring:** inspect that the return observation and every subsequent recovery-frame observation are scored from the pre-assimilation prior paths/weights before that same `Y_obs` updates them. Then and only then normalize posterior weights and append `Y_obs`; same-observation posterior-reweighted scores or posterior reconstructions are leakage/trivial recovery, not predictive evidence.

### Independent reference equations

For a proper Gaussian observable forecast `z ∈ R^d`, `q(z)=N(μ,Σ)`, the log density and negative log score are

`log q(z) = -½[d log(2π) + log|Σ| + (z−μ)ᵀΣ⁻¹(z−μ)]`,  `NLL = −log q(z)`.

For `Σ=LLᵀ`, compute `log|Σ|=2Σ_j log L_jj` and the quadratic term by triangular solve `L v=z−μ`, `vᵀv`; do not form an inverse. Any regularization needed for a valid covariance must be declared and used consistently, not silently clipped/fallbacked. A direct two-step Gaussian, if estimable, is over `z=[y₁;y₂] ∈ R^166`.

Let `S_i=(B_i,φ_i)` with `B_i=(Y_{i−L+1},…,Y_i)`. For each candidate first observation,

`S_{i+1}(y₁) = (shift(B_i,y₁), φ_nom,i+1)`,

where `shift` drops the oldest 83-vector and appends `y₁`; phase is updated from the actual nominal per-record schedule. The composed joint density is

`q_comp(y₁,y₂|S_i,u_{i+1:i+2}) = q₁(y₁|S_i,u_{i+1}) · q₁(y₂|S_{i+1}(y₁),u_{i+2})`.

Thus its heldout joint log score is the sum of those two conditional log densities. This use of observed `y₁` is only a chain-rule scoring calculation; for a rollout, draw `y₁ ~ q₁(·|S_i,u_{i+1})`, shift/advance phase, then draw `y₂` from the updated one-step law. Integrating out `y₁` yields only an endpoint marginal, not this joint law.

Useful linear-Gaussian check: if `Y₁|S ~ N(m₁,V₁)` and `Y₂|S,Y₁=y₁ ~ N(a+H y₁,V₂)` with fixed phase/input and homoscedastic second-step noise, then the composed joint is Gaussian with

`E[(Y₁,Y₂)] = (m₁, a+H m₁)`,

`Cov[(Y₁,Y₂)] = [[V₁, V₁Hᵀ], [HV₁, HV₁Hᵀ+V₂]]`.

This is a reference special case, not an assumption for nonlinear/mixture kernels; there the composed joint generally requires integration or sampled paths. Conditional means do not generally compose by evaluating the next mean at the previous mean.

For Card C, let `π_t(ds)` be the filtering belief at the last observed frame. During masked frames, propagate complete histories only from the frozen kernel: draw `Y_{j+1}^(ℓ) ~ q₁(·|S_j^(ℓ),u_{j+1})`, then `S_{j+1}^(ℓ)=shift/phase-update(S_j^(ℓ),Y_{j+1}^(ℓ))`. At the return frame and each subsequent recovery frame `r`, first score `Y_r^obs` from the pre-assimilation prior paths/weights. For normalized prior weights `w_ℓ^-`, the particle predictive log score is

`log p̂(Y_r^obs | history) = logsumexp_ℓ(log w_ℓ^- + log q₁(Y_r^obs | B_ℓ^-,φ_ℓ^-,u_r))`.

Only after recording that score, update `log w_ℓ^+ = log w_ℓ^- + log q₁(Y_r^obs | B_ℓ^-,φ_ℓ^-,u_r) − log p̂(Y_r^obs | history)`, normalize, and append the newly observed `Y_r^obs` to each path before propagating toward the next recovery frame. Thus later frames use the previous observations in their prior belief but never use the current target to construct its own forecast. Do not backfill masked frames from truth, point-impute a single state, use post-return observations to smooth, or score with same-`Y_r` posterior-reweighted weights/reconstructed state. For particle methods, report `ESS=1/Σ_ℓ(w_ℓ^+)²` and any degeneracy; it is algorithmic evidence, not biological failure.

## Gate 2 — after Cards A→B→C actual runs

Independent checks are narrow and use saved sufficient data/means/covariances/receipts; do not refit or rerun broad suites.

- [ ] Verify source/parameter identity, frozen Card-A parameters for C, sample-6 all-83 panel, split/cutoff and schedule/phase receipts, heldout-origin alignment, and one-/two-frame target dimensions. Confirm no response-based eligibility or post-outcome tuning.
- [ ] Recompute selected saved Gaussian scores from target vectors and means/covariances using the equations above; check direct/composed joint-law dimensions and common origins, sample/free-rollout distinction, calibration evidence, and supported nominal half/full-cycle boundaries.
- [ ] Card B: check phase-only comparison and generated-observation full-vector statistics (e.g. PSD/cross-correlation, phase-conditional mean/variance, cycle persistence) against saved definitions. Treat these as descriptive; do not infer latent component ontology, new-input transfer, or behavior F1 without actual labels/inputs.
- [ ] Card C: check 5 s/10 s full-vector mask geometry using this record’s fps and frozen parameters. For the return and every recovery frame, verify saved scores are prior predictive `logsumexp(log w_prior + log q(Y_obs|B_prior))` before the same observation updates weights or is appended; reject same-observation posterior-reweighted scores/reconstruction as leakage. Check no truth fill/smoother, proper normalization/append, saved ESS/degeneracy, and matched-point recovery scores against persistence/ARX/filtered-LDS. Keep the retrospective-preprocessing leakage caveat.
- [ ] Interpret `H_historygain` only as finite predictive gain against specified baselines; it is not `H_suff(m,H)`, Markov sufficiency, a white-innovation certificate, mechanism, or topology. A non-rejection is not equivalence. If a check reveals a genuine defect, rerun only that narrow check after the fix; do not re-confirm already known failures.
