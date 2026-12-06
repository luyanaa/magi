# MAGI finite-lag spectral–diffusion closure audit

The closure audit is an analysis-only diagnostic. It does not change MAGI training, existing SDE trajectories, `component_forecast`, or checkpoint formats. It reuses MAGI's manifest-backed `SpeciesSignalDataset`, fixed-basis `FixedComponentProjector`, and the existing TDE-RICA basis loader.

## Data and projection contract

- Ladder calcium recordings use `(channels, frames)` arrays, optional `calcium_mask` and `calcium_ids`, and `manifest.csv` metadata (`data/species_dataset.py`).
- The reviewed Toyoshima basis stores `coeffEmbed2` as `(K, embed_width, channels)` and has an exact companion channel order. The current profile records `K=14`, `embed_width=300`, and `177` channels; these values are not species-universal.
- `--space ladder` resolves both sample IDs through the manifest, requires distinct subjects and identical manifest `dt_s`, aligns named channels and masks to the basis order, then projects both recordings using their **shared fully observed neuron subset**. This gives train and test the same projection coordinates. It rejects a common subset whose basis projection rank is below `K`.
- Ladder output records sample provenance, frame count, `dt_s`, per-recording observed-channel count, shared projection channels/names, and projection rank. The CLI does not infer that the frozen basis is independent of either recording.
- Existing MAGI window-level SDE steps are not equivalent to frame-level TDE occurrence steps. Audit `dt_s` is the frame clock; do not reuse `latent_dt` or `seq_seconds` without an explicit clock mapping.

## What stage 1 tests

For frozen TDE-RICA occurrences `z_t`, fit the one-step model on training recordings:

```text
z[t+1] = K z[t] + b + xi[t],       Cov(xi[t]) = Q1.
```

At each requested lag `k`, compare the semigroup predictions `K^k`, `sum_j K^j b`, and `Q_k = sum_j K^j Q1 (K^j)^T` against held-out affine fits and centered residual covariance. This tests a discrete-time affine/constant-diffusion null model. It does not establish a continuous generator, a non-constant `G(z)`, or a full Markov kernel.

Held-out history probes compare mean and diagonal-Gaussian variance predictions conditioned on the current occurrence alone versus recent observed history. The variance probe includes recent squared increments. Its block-bootstrap interval is descriptive, not a validated significance test; neither probe is a formal Markov test.

Run the audit before considering training losses. Do not use its output as a hard closure loss before checking residual identifiability, observation noise, and domain shift.

## Run: precomputed occurrence matrices `(T,K)`

```bash
python tools/audit_tderica_closure.py \
  --space occurrence \
  --train /path/to/training_occurrences.npy \
  --test /path/to/heldout_occurrences.npy \
  --dt-s 0.5 --lags 1 2 4 8 --history 4 \
  --output results/closure/occurrence_audit.json
```

## Run: manifest-backed C. elegans ladder recordings

```bash
python tools/audit_tderica_closure.py \
  --space ladder \
  --data-root /path/to/data_ladder/c_elegans_unified \
  --train-sample-id hf_activity__Nejatbakhsh2020__worm0 \
  --test-sample-id hf_activity__Nejatbakhsh2020__worm1 \
  --basis /path/to/test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat \
  --channel-order configs/data/c_elegans_toyoshima_component_channel_order.txt \
  --lags 1 2 4 --history 3 \
  --output results/closure/nejatbakhsh_fixed_basis.json
```

Ladder mode reads `dt_s` (or derives it from manifest `rate_hz`); do not pass `--dt-s`. The example is an **external-study transfer probe**: Nejatbakhsh2020 recordings projected onto the reviewed Toyoshima basis. It is not same-cohort calibration, and the CLI does not certify basis-source independence or preprocessing compatibility. Treat cross-source differences as exploratory.

## Run: direct finite calcium arrays `(C,T)`

```bash
python tools/audit_tderica_closure.py \
  --space calcium \
  --train /path/to/train_calcium.npy \
  --test /path/to/test_calcium.npy \
  --basis /path/to/frozen_coeff.mat \
  --channel-order configs/data/c_elegans_toyoshima_component_channel_order.txt \
  --dt-s <manifest-frame-interval> \
  --output results/closure/calcium_audit.json
```

This lower-level array mode requires the exact basis channel count/order and finite values. It does not read manifest masks; use `--space ladder` for MAGI ladder data with named channels or partial-channel masks.


## C0 feasibility gate: blocked before basis fitting

Run the data-only audit with `conda run -n spice python tools/audit_c0_data_feasibility.py`. The reproducible report is `results/closure/c0/c0_data_feasibility.json`; it hashes the mounted inputs and the split/projection code, groups by manifest `subject`, keeps every repeat with its animal, and records trial-edge fit/calibration/test supports for widths 30/60/120/300 and horizons 8/21/30/41.

The primary stratum is salt, anesthesia 0, 30 s onset, and 30 s switching period. The first two numeric animals (subjects 1 and 2) each have only 8 ordered channels shared by their Individual/LOAO pair: 8/50 (16.0%) for subject 1 and 8/60 (13.3%) for subject 2. No fold meets the frozen prefit gates (at least 32 shared channels and at least 50% target-channel coverage); C0.1/C0.2 therefore ran zero RICA fits. Rank, Gram conditioning, optimizer status, and projection residual remain unmeasured—not passed. Do not widen the channel set, change protocol strata, or retry a favorable subset to force a C0v1 fit; any single-source selection belongs in a separate, prefit-frozen branch such as C0v2.1 below.

C0 freezes K=14, seed 42, widths 30/120 for any future first smoke, and engineering postfit gates `rank(C)=14`, `cond(CCᵀ)≤1e8`, and relative normal-equation residual `≤1e-8`. The channel thresholds are screening criteria, not biological optima. The audit split is chronological at the nearest stimulus-trial edges: 60% test boundary and 20% calibration of the pretest prefix; windows remain unshuffled. The forward TDE window is timestamped at its right edge `t=i+L-1`, with raw support `[t-L+1,t]` and forecast target `t+h`.

The source inputs are present at `../cleandata_smoothened2/`: 24 `*_ratio.csv` traces, 24 matching channel-name files, and the stimulation workbook. The workbook contains timing/animal metadata, not calcium traces; C0 verifies all 24 workbook rows against the manifest and exactly reproduces all 24 canonical calcium arrays, ordered channel IDs, and masks from the source ratios with the documented ingestion steps. The directory name `cleandata_smoothened2` indicates processed input, but its upstream smoothing implementation and filter timing are unavailable, so causal smoothing remains unverified. Any future score is **processed-calcium forecasting**, not strict online prediction, biological closure, or causal generalization. The workbook confirms samples 23/24 both have anesthesia=0; the older corpus-plan note claiming different anesthesia was incorrect. Keep C0.3/C0.4, Gaussian/null work, stochastic realization, KDA/rSLDS, and real assimilation on HOLD.

## C0v1 interpretation and separate C0v2.1 pilot

### Preserved C0v1 decision

The original report remains `blocked_no_two_prefit_eligible_same_protocol_subjects`. C0.1/C0.2 were not run; C0.3/C0.4 and C0.5/C0.6 remain HOLD. The 8-channel strict all-source intersection describes the subject 1/2 comparison only; it does not claim every animal pair shares only 8 channels. Eight channels do not prove that a K=14 RICA basis is rank-impossible in a time-delay feature space. C0v1 ran no RICA fits, so component rank, Gram conditioning, and projection residual remain unmeasured.

The separate best-single-source screening counts below are user-supplied. They use each target's fit-valid-channel count as the denominator and do not replace the strict C0v1 all-source intersection:

| Target subject | Best source | Shared / target fit-valid channels |
|---:|---:|---:|
| 1 | 6 | 42 / 50 |
| 2 | 3 | 49 / 60 |
| 3 | 5 (tie-break among 5/6/7) | 54 / 91 |
| 4 | 3 | 49 / 58 |
| 5 | 3 | 54 / 66 |
| 6 | 3 | 54 / 83 |
| 7 | 3 | 54 / 71 |
| 8 | 6 | 45 / 53 |

The user-supplied exhaustive strict-intersection enumeration reports 36/56 eligible target/source combinations for one source, 15/168 for two, 0/280 for three, 0/280 for four, and 0/232 for five through seven. For two sources, subject 1's best intersection is 31 channels; subject 2's sources 3+5 yield 36. Strict intersections are monotone non-increasing when sources are added. These subset counts are distinct from the best single-source counts and were not generated by the C0v1 report.

The 24/24 source-ratio-to-array/mask/ordered-ID reconstructions and 24/24 workbook timing reconciliations do not erase the separate Subject 21 trial-aligned split failure. The source-array and timing checks passed; the Subject 21 split could not be formed. Do not treat that split issue as an ingestion or timing-reconciliation failure.

The analyzed values are processed calcium. Upstream smoothing provenance and filter causality remain unknown, so the online-prediction claim stays blocked; report any permitted endpoint as processed-calcium forecasting. The validation layers remain separate: (1) observation/channel alignment, (2) representation transfer, then (3) dynamical closure. C0v1 failed its strict observation-alignment screen; it did not test the later layers.

### C0v2.1: frozen single-source branch

`results/closure/c0/c0v2_1_source_manifest.json` freezes source selection before any RICA fit or score, without changing the C0v1 report. It covers eight targets and 56 same-protocol target/source candidates. For each target, select the non-target source with the most fit-prefix shared channels among candidates passing the frozen ≥32-channel and ≥50%-of-target-fit-valid-channel gates; break ties by numerically smallest source Subject ID. The frozen choices are 1→6, 2→3, 3→5, 4→3, 5→3, 6→3, 7→3, and 8→6.

The paired Individual and single-source RICA fits use the same lexically ordered matched channel names, frozen fit prefixes, K=14, seed 42, and widths 30/120. Values are unchanged; there is no normalization, calibration/test use, prediction score, or training-window-count equalization. The Individual basis uses target fit-prefix amplitudes; the single-source basis objective uses source amplitudes only. Target channel layout and fit-prefix observability still determine the matched map, so this is target-layout-informed held-out-animal transfer, not fully inductive zero-shot transfer.

Postfit diagnostics cover K=14 component rank, `cond(CCᵀ)≤1e8`, the `≤1e-8` normal-equation relative residual, TDE-RICA `project` agreement with direct least squares, and fit-prefix projection-energy retention. Energy retention is a linear projection-energy proxy, not mutual information. Individual/transfer row-space principal angles are descriptive only; no acceptance threshold was frozen. C0.3/C0.4 and C0.5/C0.6 remain HOLD.

The completed audit status is `completed_all_fit_attempts_passed_numeric_and_optimizer_gates`: 32/32 fits succeeded, all 32 returned rank 14, all optimizer results reported success, all Gram condition numbers were 5.51–20.97 (gate ≤1e8), and all normal-equation relative residuals were 7.10e-16–3.89e-15 (gate ≤1e-8). TDE-RICA `project` agreed with direct least squares for every fit and paired target-fit projection. All 32 basis files and 16 target/width paired diagnostics are recorded. Calibration/test values were not loaded; no test score or prediction model was computed.

Fit-prefix projection-energy retention was 0.510–0.739 (mean 0.628) for the Individual bases on target fit prefixes, 0.591–0.726 (mean 0.655) for single-source bases on their own source fit prefixes, and 0.134–0.411 (mean 0.239) when the single-source bases were projected onto target fit prefixes. These are linear projection-energy proxies, not mutual information. Across the 16 paired comparisons, maximum principal angles were 86.71°–89.67° (mean 88.26°); no acceptance threshold was frozen, so these remain descriptive rather than pass/fail evidence. Source/target training-window-count ratios ranged from 0.509 to 2.580 because counts were not equalized. C0.3/C0.4 and C0.5/C0.6 remain HOLD.

### C0v2.1 transfer interpretation

Re-aggregating the 16 target/width pairs gives Individual versus single-source target-fit-prefix energy retention of 0.647 versus 0.282 at width 30, and 0.609 versus 0.195 at width 120. Single-source retention is lower in all 16 pairs. Excluding target subject 1, the target-averaged values remain 0.623 (Individual) versus 0.228 (single-source). Single-source retention is also lower at width 120 than width 30 for all eight targets.

The mean squared-cosine subspace overlap is 0.333 at width 30 and 0.222 at width 120; overall mean 0.278, range 0.169–0.414. Mean maximum principal angle is 88.00° at width 30 and 88.52° at width 120. A near-90° maximum angle does not imply every direction is orthogonal: report the complete 14-angle spectrum and \(S=K^{-1}\sum_k\cos^2\theta_k\). C0v2.1 records both per target/width; it does not establish zero shared directions.

The Individual basis is fitted on a target animal's fit prefix and evaluated on that same prefix; the single-source basis is fitted on source amplitudes and evaluated on the target prefix. Thus the observed gap combines the Individual in-sample advantage with any transfer loss. The source basis retains 0.591–0.726 energy on its own source fit prefix (mean 0.655) but averages 0.239 on target fit prefixes. That is evidence of source-to-target distribution change under this representation, not proof that the cause is an across-animal manifold difference rather than temporal drift, finite-sample fitting, or preprocessing.

For target 1/source 6, `dt` is 0.2426317 s versus 0.1751764 s (27.8% relative difference). TDE width \(L\) contains \(L\) samples but spans \((L-1)dt\) between its first and last sample: the width-30 supports are 7.036 s versus 5.080 s; width-120 supports are 28.873 s versus 20.846 s. The earlier \(Ldt\) figures are frame-duration approximations, not the elapsed first-to-last support used by `delayembed`. Selected target/source pairs 2–8 differ in `dt` by at most 0.213%, so they are the near-rate control stratum. The lower width-120 energy does not establish less stable long-time dynamics: K remains 14 while the delay feature dimension grows fourfold, and the original fit sizes were unequal.

Blocker A now separates (1) numerical basis feasibility, established across the frozen fits, from (2) controlled fit-prefix representation transfer, which shows a descriptive projection-energy penalty, and (3) dynamical portability, still untested. All 400/400 fold/seed paired \(\Delta R\) scores are positive (0 zero, 0 negative; 350 from targets 2–8 and 50 from target 1; minimum 0.0969713, mean 0.2387649, maximum 0.4766857; exactly 50 scores per target). These are repeated, highly correlated fits, not independent animals, and do not support a significance level. Unlike C0v2.1, C0v2.1b evaluates target RICA on held-out fit-prefix blocks after window equalization and an \(L-1\) frame embargo; target 1 remains positive after physical-lag matching, while targets 2–8 differ in `dt` by at most 0.213%. Supported paper wording: **“TDE-RICA bases are numerically feasible and exhibit a consistent held-out source-to-target projection-energy penalty under controlled single-source transfer. This penalty is not explained solely by unequal training-window counts, in-sample evaluation, or the identified physical-time mismatch. However, it does not exclude a shared neural manifold under more general alignment or observation mappings, and dynamical portability remains untested.”** No transfer threshold or p-value was set; this is not a closure-theorem validation.

### C0v2.1b: frozen controlled generalization protocol

`results/closure/c0/c0v2_1b_protocol_v2.json` is the authoritative prefit manifest (SHA-256 `32f025fbcbefb776aed223141eb40c9289109ab486b6e49f18c9d5c2db0a3e33`). The earlier `c0v2_1b_protocol.json` is preserved with its digest but was superseded before any C0v2.1b fit or score, to make seed-stability and full angle-spectrum/\(S\) reporting explicit; it was never run. The v2 manifest reuses the eight C0v2.1 source choices and ordered shared channels.
Although the frozen manifest field is named `c0v1_report_sha256`, it hashes `results/closure/c0/c0_data_feasibility.json` (schema `magi_c0_data_feasibility_v1`), whose status field records the preserved C0v1 blocker. This is the C0.0 feasibility record, not a new C0v1 fit result.

For each target and width (30/120), five chronological contiguous folds hold out one block of the target fit prefix at a time. Scored TDE windows must lie wholly within that held-out block. Target training excludes the \(L-1\) raw frames on either side of the held-out block, preventing overlap of train and held-out TDE support. Each permitted training segment is divided into non-overlapping time blocks; a deterministic evenly spaced selection uses the same number of source and target blocks in every fold. A target frame-grid block has \(2L\) frames and yields \(L+1\) windows. Subject 1/source 6 uses source blocks of `source support frames + L` and linearly interpolates source samples onto the target's native physical lag grid, yielding the same feature coordinates and effective window count. Subjects 2–8 use native frame-index lags; their source/target `dt` differences are bounded by 0.25%.

Five optimizer seeds (42–46) are frozen. Every Individual/source held-out basis pair stores all 14 principal angles and \(S=14^{-1}\sum_k\cos^2\theta_k\); seed stability compares all seed pairs within each fold for Individual bases and across source bases. Each target/width also has 20 source-fit-prefix common-phase Fourier-surrogate RICA nulls, which preserve the multichannel cross-periodogram but can alter local nonstationarity and create circular-edge discontinuities, and 100 Haar rank-14 random-subspace projection draws in the matched feature coordinates. These nulls and subspace summaries are descriptive, not inferential tests.

The primary paired quantity is \(\Delta R_j=\operatorname{mean}_{fold,seed}(R_{\mathrm{Individual},j}-R_{\mathrm{single\ source},j})\) on the same held-out target fit-prefix windows; positive values mean additional source-to-target projection loss. Average \(\Delta R_j\) equally over target animals 2–8 and report target 1 separately. The frozen numeric gates are rank 14, Gram condition number \(\le 10^8\), normal-equation relative residual \(\le 10^{-8}\), direct-projection agreement, and optimizer success. No \(\Delta R\) or angle pass/fail threshold was set; no p-values are planned. Calibration/test values, scores, and prediction models are excluded. The frozen design calls for 800 RICA fits; C0.3/C0.4 remain HOLD, and these results do not authorize downstream branches.

### C0v2.1b observed fit-prefix results

`results/closure/c0/c0v2_1b_generalization_audit.json` (SHA-256 `a41d6a614df706acecc17ac518db641e8383506ff96d4f19fd128db28671aa59`; sidecar `c0v2_1b_generalization_audit.json.sha256`) records `completed_all_frozen_attempts_passed_numeric_gates`. All 800 attempts succeeded and passed the rank-14, Gram, residual, direct-projection, and optimizer gates: 80 single-source fits, 400 Individual fits, and 320 covariance-preserving phase-null fits. All 800 basis files and hashes are present. The 16 target/width results each contain 25 paired fold/seed scores, full 14-angle spectra, 20 phase-null fits, 100 random-subspace draws, and seed-stability comparisons. No calibration/test values or scores were loaded or computed, and no prediction model was fitted.

Across targets 2–8, the equal-weight target means are (fold and seed repeats are not independent animals):

| Width \(L\) | Individual \(R\) | Single-source \(R\) | Mean \(\Delta R\) | Target-level \(\Delta R\) range |
|---|---:|---:|---:|---:|
| 30 | 0.4991 | 0.2453 | 0.2538 | 0.2219–0.2911 |
| 120 | 0.3677 | 0.1276 | 0.2401 | 0.1879–0.2947 |

Every one of the 14 target-2–8/width means is positive. Target 1 is reported separately on the matched physical lag grid: width 30 has Individual/source \(R=0.5689/0.3601\) and \(\Delta R=0.2088\); width 120 has \(R=0.3801/0.2265\) and \(\Delta R=0.1536\). The matched first-to-last supports are 7.036 s and 28.873 s, respectively, despite the 27.8% source/target `dt` difference.

For targets 2–8, mean \(S\) is 0.2695 at width 30 and 0.1261 at width 120. Across the 200 paired fold/seed spectra per width (all eight targets), maximum principal angles range 84.00°–89.99° and 87.17°–89.99°; all 14-angle spectra remain in the report. Mean seed-pair overlap \(S\), averaged across target pairs, is 0.9990/0.9830 for Individual and 0.9944/0.9963 for single-source bases at widths 30/120. One lower-stability case should be retained for the supplement: target 2, width 120, Individual mean seed-overlap \(S=0.8992\) across 50 comparisons (median 0.9998; minimum 0.3664, fold 1, seeds 42/45). This supports sign repeatability across seeds but does not show that initialization has no effect. Pooled covariance-preserving-null mean energy is 0.2577/0.1424 and random-subspace mean energy is 0.00943/0.00236. These are descriptive summaries, not significance tests or acceptance thresholds.

The fit process emitted `RuntimeWarning: overflow encountered in cosh` from TDE-RICA `_rica.py:209`. All recorded final objectives and gradient norms are finite for all 800 attempts; the warning is retained as a numerical caveat, with no retries. The positive \(\Delta R\) values describe a source-transfer projection-energy penalty under this frozen matched-channel fit-prefix design; they do not establish shared-manifold nonexistence or dynamical non-portability. C0.3/C0.4 remain HOLD.

### Latent-coordinate alignment invariance

For a full-row-rank source basis \(B_s\in\mathbb R^{14\times d}\), its feature-space projector is
\[
P_s=B_s^\top(B_sB_s^\top)^{-1}B_s.
\]
For any invertible latent-coordinate transform \(A\in GL(14)\),
\[
P_{AB_s}=(AB_s)^\top\!\left[A(B_sB_s^\top)A^\top\right]^{-1}(AB_s)
=B_s^\top(B_sB_s^\top)^{-1}B_s=P_s.
\]
Thus a rotation, permutation, rescaling, or general invertible Procrustes map on the 14 latent coordinates can improve coordinate correspondence but cannot change the row space or its projection-energy retention. This result assumes rank 14, as required by the audit gates. Reducing the observed transfer gap requires changing the selected feature-space subspace or observation map, e.g. an animal-specific observation operator, an input-space transform, a shared/individual subspace decomposition, or a multiview representation. A common nonlinear manifold need not be the same linear subspace in the original animal-specific TDE coordinates.


### Separate future branches

Prioritized sequence: **C0v2.1c** is complete. **C0v2.2** is frozen and completed (1,200/1,200 fits; all 750 held-out score rows passed). **C0v3 execution and reproducibility audit are complete**, with 11 optimizer-gate failures retained and all-gates status still false. **C0v3.1** completed 700 frozen optimizer attempts; saved-basis recovery verified 699/700 bases, rescored 3,475/3,500 test rows, and left four optimizer failures plus one unavailable basis ineligible. No retries; no rank passes the migration gate. C0.3/C0.4 remain HOLD; this ordering does not authorize them.

The C0v2.1c prefit protocol is frozen at `results/closure/c0/c0v2_1c_protocol.json` (SHA-256 `ecc10a568e02425fe6302fa90bba15fb5fba12e0b6dd0d7fb5c4b9e4a68cfcff`). It reuses the C0v2.1b held-out fit-prefix folds, equalized source/target training windows, target-1 physical-lag mapping, and archived RICA/phase-null bases; it specifies 16 source plus 80 fold-specific target rank-14 PCA fits, no new RICA fits, and raw plus target-training-mean-centered projection scores.

### C0v2.1c observed representation-control results

`results/closure/c0/c0v2_1c_representation_control_audit.json` (SHA-256 `1b7addd540679efc1ec3fbcd12ffaceac40d42a43bfb6d4044c70be1e3590cfd`) records `completed_all_pca_and_projection_gates_passed`. The run completed 96/96 rank-14 PCA fits (16 source, 80 fold-specific target), retained 96 hashed PCA bases (inventory SHA-256 `3b3a6f4802b87ea555143c9784025286f3b4338f048e77764267758c181f8e20`), and produced all 16 target/width results. It exactly reproduced all 400 C0v2.1b RICA score pairs and 320 pooled covariance-null scores; all 2,560 raw/centered projection metrics matched direct least squares. The run reverified all 800 frozen C0v2.1b basis hashes. No RICA was refit, and no calibration/test values, calibration/test scores, or prediction models were used.

Across targets 2–8 (seven animals; target means give equal weight to each target), \(\Delta R\) is target-PCA minus source-PCA for PCA and target-RICA minus source-RICA for RICA:

| Width \(L\) | Raw \(\Delta R_\mathrm{PCA}\) mean [target range] | Raw \(\Delta R_\mathrm{RICA}\) mean [target range] | Target-mean-centered \(\Delta R_\mathrm{PCA}\) mean [target range] | Target-mean-centered \(\Delta R_\mathrm{RICA}\) mean [target range] | Centered RICA-minus-PCA gap |
|---|---:|---:|---:|---:|---:|
| 30 | 0.2111 [0.1643–0.2826] | 0.2538 [0.2219–0.2911] | 0.2258 [0.1671–0.2905] | 0.3018 [0.2591–0.3366] | 0.0760 |
| 120 | 0.1681 [0.1192–0.2437] | 0.2401 [0.1879–0.2947] | 0.2032 [0.1651–0.2698] | 0.3719 [0.3080–0.4915] | 0.1688 |

The raw RICA gaps reproduce C0v2.1b. Target 1 remains separate on its matched physical-lag grid: width 30 raw/centered \(\Delta R_\mathrm{PCA}=0.1438/0.1576\) and \(\Delta R_\mathrm{RICA}=0.2088/0.2554\); width 120 values are 0.0999/0.1004 and 0.1536/0.2389. Positive PCA gaps show that the transfer penalty is also present in the second-order control; the larger RICA-minus-PCA gaps are descriptive differences, not a causal decomposition or a test of shared-manifold existence. Mean-centering uses each fold's target-training mean for every evaluated basis. Fold/seed values are repeated, correlated measures, not independent animals; no p-values or acceptance thresholds were set.

Numerical maintenance remains separate from sealed C0v2.1b/c results. TDE-RICA is version 0.1.1: `_rica.py` now evaluates `log(cosh(M))` with clipped `logaddexp` through \(|M|\leq20\) and the `|M|-\log 2` asymptote above 20; the objective gradient uses the existing `tanh` derivative helper. Focused regressions cover safe-range equivalence, finite extreme inputs/objectives, finite-difference gradients, and a synthetic `RICA.fit` smoke (5 passed). No C0v2.1b/c manifest, report, or biological fit was regenerated. Original and maintenance-source SHA-256 values and the maintenance test environment are in `results/reproducibility/ENVIRONMENT.txt`; the sealed runtime-warning record remains unchanged. The reconstruction-residual square is unchanged and can still overflow for sufficiently large residuals.

The historical project-suite caveat remains: ordinary repository-root pytest collection previously failed because the C0 `spice` environment lacked `torch` and root `__init__.py` imported it. The targeted C0v2.1/C0v2.1b/C0v2.1c suite passed 12 tests with `--noconftest --import-mode=importlib` and a lightweight package bootstrap; this is not a full-suite result. The earlier six C0v2.1b invariant functions ran directly, and `py_compile` passed. This workaround is independent of RICA numerical maintenance.


### C0v2.2 frozen two-source pooling protocol

`results/closure/c0/c0v2_2_pooling_protocol.json` (SHA-256 `726f8245c8bd765423548e791bba61ea8009406643859478d09ae3788a319308`) is the authoritative prefit freeze. It screens 168 unordered source pairs and retains 15 eligible pools across targets 2, 4, 5, 7, and 8; target subjects 1, 3, and 6 have no eligible two-source pool. Each comparison fixes rank 14 and one sorted three-way fit-valid channel intersection across source A, source B, pooled, and target-individual arms. Channel counts are 32–42; only 9 channels are common across all 15 pools, so the result is not a single globally fixed observation-space comparison.

The five chronological target folds use a width−1 raw-frame embargo. For each target/pair/width, the largest even common block count \(q\) is used: each solo-source and target-fold fit gets \(q\) blocks, while the pooled fit gets \(q/2\) from each source. A \(2L\)-frame block yields \(L+1\) delay windows, so all four arms have \(q(L+1)\) windows within each comparison. Width 30 uses 434, 744, or 1,116 windows depending on data support; width 120 uses 242 or 726. The protocol stores each pair's exact blocks and budget.

The primary contrast is held-out fit-prefix projection-energy retention \(R_\mathrm{pool}-\mathrm{mean}(R_A,R_B)\), averaged over folds/seeds within pool, pools within target, then targets equally. Raw activity is primary; target-training-mean-centered scores and pool-versus-each-solo contrasts are descriptive secondary measures. The metric is a projection-energy proxy, not mutual information; repeated folds, seeds, and pairs do not support p-values. Frame-grid TDE is used without physical-time interpolation; the maximum triad sampling-interval difference is 0.002126.

The final prefit freeze records TDE-RICA 0.1.1 source hashes as implementation provenance only; numerical maintenance did not change rank, channels, windows, seeds, contrasts, or aggregation. It supersedes unexecuted preflight protocol hash `cc72554cb275a8352faa378b048322d4c0a74493b38edfa9636e91dd724e81e8`; that attempt failed before producing fit bases or an audit report. The corrected prefit passed. Input, runner, and prior-artifact hashes were checked before fitting and reverified afterward, along with the protocol/report sidecars. No calibration/test values or scores, prediction models, or previous bases were used.

### C0v2.2 observed pooling results

`results/closure/c0/c0v2_2_pooling_audit.json` (SHA-256 `67850a5cd6d542316c0c72b41e277258d91d84a0813bc190a2b8bc8070551cc4`; bound to protocol SHA-256 `726f8245c8bd765423548e791bba61ea8009406643859478d09ae3788a319308`) records `completed_all_fits_and_transfer_scores_passed`: 1,200/1,200 fits, 30 pool×width results, and 750 held-out fold/seed rows. The 1,200 hashed basis files have inventory SHA-256 `633045429eb1d0d4747682b57a92befffe055c905caafa33a46578ea54957a47`. Independent validation checked all basis hashes, rank-14 dimensions/channels, optimizer and numerical gates, and matched training-window counts; all 6,000 raw/centered held-out score metrics agreed with direct least squares, and all 1,500 stored raw/centered primary contrasts were recomputed. Maximum Gram condition number was 164.497; maximum normal-equation relative residual was \(1.11\times10^{-14}\). Frozen C0v2.1b/c artifacts and input hashes were reverified unchanged.

| Width \(L\) | Raw primary \(\Delta R\), target-equal mean [target range] | Centered secondary \(\Delta R\), target-equal mean [target range] | Positive target means | Positive pool means |
|---|---:|---:|---:|---:|
| 30 | 0.0389 [0.0151–0.0510] | 0.0397 [0.0155–0.0521] | 5/5 | 14/15 |
| 120 | 0.0151 [−0.0217–0.0303] | 0.0080 [−0.0702–0.0378] | 4/5 | 14/15 |

Target-level raw means, averaging eligible source-pair pools within target:

| Target | Eligible pools | \(L=30\) \(\Delta R\) | \(L=120\) \(\Delta R\) |
|---|---:|---:|---:|
| 2 | 4 | 0.0325 | 0.0240 |
| 4 | 3 | 0.0151 | 0.0297 |
| 5 | 5 | 0.0481 | 0.0303 |
| 7 | 2 | 0.0510 | 0.0131 |
| 8 | 1 | 0.0478 | −0.0217 |

Each width has 375 paired fold/seed raw contrasts: positive in 320/375 at \(L=30\) and 290/375 at \(L=120\). Pooling also does not consistently beat each solo source: pool-minus-source-A was positive in 339/375 and 250/375 rows, and pool-minus-source-B in 250/375 and 285/375 rows, respectively. At target 8/\(L=120\), the only eligible pool (sources 3+6; \(q=2\), 242 windows) is below both solo sources on average; its raw and centered primary contrasts are −0.0217 and −0.0702. These repeated fold/seed rows are descriptive, not independent replicates.

C0v3 execution and reproducibility auditing are closed, not the scientific acceptance gate: the frozen audit still records optimizer failures and `all_gates_passed=false`. C0v3.1's postfit recovery completed from saved bases with zero optimizer reruns; four optimizer failures and one unavailable basis remain ineligible. Its H2 equal-target algebraic gate is false for every tested rank at both widths. C0.3/C0.4 remain HOLD.

## C0v3 masked-union audit closure and post-audit supplement

The authoritative prefit protocol is `results/closure/c0/c0v3_masked_union_protocol.json` (SHA-256 `2ea49e702746fe410617ddc52e99c0517261b2807995fffbcb3ae731880f1360`). The frozen audit is `results/closure/c0/c0v3_masked_union_audit.json` (SHA-256 `5958a06c0ef05ea1f6739c4201ab1fd44580bd7cae749ec2363114dce5b3cce0`), status `completed_with_fit_or_score_failures`.

Execution and provenance are complete: all 1,890 fit attempts finished, all 1,890 stored basis hashes were independently reverified, and the nine previously missing bases were restored only after exact pre-crash hash matches. The audit contains 1,879 downstream-eligible attempts and 11 ineligible attempts, all failing only `optimizer_success` at the frozen `max_iter=2000` limit; rank/conditioning gates passed for those fits. The held-out inventory is 9,395 scored rows plus 55 `fit_not_eligible` rows (9,450 planned), alongside 420 calibration-selection scores and 42 frozen source choices. Target-test values did not drive fitting or source selection. The 11 optimizer failures are not causally attributed to residual overflow.

The separate `results/closure/c0/c0v3_post_audit_supplement.json` (SHA-256 `cf1a6f8d049cc00caafdd70c55688f2459927b695ff2a21b8aeeaaae4b0c74eb`) is marked `post_hoc_exploratory=true`. Its read-only generator verifies the frozen protocol, audit, runner/recovery code, raw-input and TDE-RICA hashes, and all 1,890 basis hashes; it does not refit, reselect sources, retry failures, or impute missing scores. The historical basis-inventory digest remains cited as a ledger value rather than falsely reconstructed; the supplement records a second inventory digest with an explicit serialization algorithm.

The shared/added decomposition uses one projection onto the full frozen target-evaluation coordinates, reconstructs once, then partitions the reconstructed coordinates into \(E_t\cap I\) and \(E_t\setminus I\). This is an additive coordinate-energy decomposition, not separate subspace projections or causal contribution. Across all 2,050 eligible correct-identity pooled fit-fold rows, recomputed total \(R\) agrees with the frozen score to numerical precision and shared plus added energy equals total \(R\). Equal-target means are:

| Regime | Width | Fixed intersection \(R=R_s+R_a\) | Masked union \(R=R_s+R_a\) | Matched-budget union \(R=R_s+R_a\) |
|---|---:|---:|---:|---:|
| No-target fit | 30 | 0.19605 = 0.19594 + 0.00011 | 0.15320 = 0.05914 + 0.09405 | 0.02194 = 0.00327 + 0.01867 |
| No-target fit | 120 | 0.11227 = 0.11214 + 0.00013 | 0.02808 = 0.00467 + 0.02341 | 0.00494 = 0.00088 + 0.00406 |
| Finite calibration | 30 | 0.23033 = 0.23018 + 0.00014 | 0.28714 = 0.14124 + 0.14590 | 0.03774 = 0.00953 + 0.02821 |
| Finite calibration | 120 | 0.14290 = 0.14272 + 0.00018 | 0.14906 = 0.08031 + 0.06875 | 0.01616 = 0.00783 + 0.00833 |

Here \(R_s\) and \(R_a\) are the shared- and added-coordinate portions of the same projected reconstruction, with the same full target-input denominator. Added neurons account for 50.1% of raw target-frame input energy on average (target range 39.3–62.3%), but that coverage is not itself loss contribution. Observed-scalar counts in the supplement are fit-input coverage; unobserved IDs are never counted as measured zeros.

All target×seed fit eligibility and gate reasons are retained in the supplement. The principal width-30 matched-budget no-target contrast has complete-case equal-target mean \(-0.0442\); its algebraic missing-score bound is \([-0.0457, 0.0114]\). The finite-calibration matched-budget pool-minus-frozen-selected-single contrast is separately reported: complete-case mean \(-0.0238\), algebraic bound \([-0.0314, 0.1972]\). For no-target correct-minus-shuffled identity, the complete-case mean is \(+0.0009\) with bound \([-0.0284, 0.0573]\). These are descriptive worst-case sensitivity bounds using \(R\in[0,1]\) and the observed paired comparator, not confidence intervals; calibration scores are not a no-calibration selection result. C0.3/C0.4 remain HOLD.

### C0v3.1 frozen mechanism-isolation design

The sidecar-bound protocol `results/closure/c0/c0v3_1_mechanism_isolation_protocol.json` (SHA-256 `a76e6972b70bc4785125fd8f86b12de15414932e732891583572caac1decbac2`) remains `frozen_for_execution`, with `prefit_freeze_complete=true` and `fit_authorized=true`. Frozen runner `tools/run_c0v3_1_mechanism_isolation.py` SHA-256: `9b92bd1c92d849e68cc5c03737be7322310e8adbbf0e1483ac3f40d9e42f09d3`. The first invocation stopped at preflight because the supplement hash was missing from `frozen_parent`; no fits started. The corrected run completed 700 optimizer attempts, then the runner raised `KeyError('width_frames')` while building postfit rank diagnostics from the target/source pair. Its raw audit was retained. The optimizer mixing matrix \(W\) was not serialized before this exception; actual per-animal losses and data-gradient norms are unavailable.

Recovery completed with zero optimizer retries and no `max_iter` change. Of 700 new attempts (70 H1 normalized and 630 H2 non-rank-14), 696 optimizers returned `success=true` and four `success=false`; 70 H1 unweighted references and 210 rank-14 H2 references were reused. Of the 700 new attempts, 699 saved bases were hash-verified and one was unavailable at its stored path (`c0v3_1_h2_k18_t6_w120_pooled_source_A_plus_B_s44`); it remains ineligible. Overall, 695/700 fits passed downstream eligibility; all 3,500 fit-fold score rows are accounted for (3,475 `scored`, 25 `fit_not_eligible`). The unavailable-basis attempt's rank/component diagnostics are unobserved; its closed gate flags mean “not verified,” not measured rank or component failure. `all_fit_and_score_gates_passed=false`. Recovery script SHA-256: `5cffd0bae8c939354f542b855bbcc60534ad7e7ca16f0d3130a47723d20e6b32`.

H1 first pairs the existing native-budget masked-union no-target fit objective with
\[
\alpha_a=\frac{N}{A N_a},\qquad
\mathcal L=\frac12\sum_a\alpha_a\sum_{\Omega_a}(X_a-W_aM_a)^2
+\lambda\sum\log\cosh M,
\]
where \(N_a\) counts observed training scalars for animal \(a\), \(N=\sum_aN_a\), and \(A\) is the number of contributing animals. This equalizes aggregate scalar weight and preserves total reconstruction weight, but does not guarantee equal realized residual loss or equal W/M data-gradient contributions. Per-animal counts and \(\alpha_a\) are recorded; the original run did not persist optimizer mixing \(W\), so actual per-animal losses and gradients are unavailable. No transfer failure or gain is attributed causally to scalar-count imbalance. The native-budget H1 contrast is descriptive because delay windows overlap.

The migration gate is no-target calibration-free, correct-identity, and exactly matched-budget: pooled \(R\) must exceed the average of the two single-source \(R\) values, with an equal-target algebraic lower bound above zero at each width; all seven targets remain in the denominator. C0v3's matched-budget schedule has equal animal \(N_a\), so \(\alpha_a=1\) and H1 is identical to the unweighted objective there; no strict-budget normalization refits are performed. The existing matched-budget means are \(-0.0442\) at width 30 and \(-0.0107\) at width 120. The lower-bound rule is deterministic, not a statistical guarantee; same-fold results do not independently confirm rank choice. Calibration-selected scores remain separate and cannot choose or rescue the primary arm.

H2 varies rank 7/10/14/18 at fixed \(\lambda=0.001\) in the correct-identity matched-budget arm, pairing each pooled fit with single-source fits at the same rank. Changing rank also changes parameterization and regularization scale, so this is not a pure causal capacity test. The design does not test rank×coverage and cannot attribute native masked-union negative transfer to a rank-14 bottleneck; that interaction requires a separately frozen factorial follow-up. No rank is selected as “best,” and C0.3/C0.4 remain HOLD.


### C0v3.1 recovered outcomes

Sidecar-verified recovered audit: `results/closure/c0/c0v3_1_mechanism_isolation_recovered_audit.json` (SHA-256 `108cebcbd5049ec4ef3a2d16c34f5aeaccaef5a83b6e3c3d3427ef0635676312`); pre-recovery raw audit SHA-256 `519856c7b3d27d270ba49c56466284c5e2dfcbb5a3ebee93a7fe56d6004e0817`. All target-test folds were rescored only after the optimizer attempts completed; no target-test values were used for fitting or rank selection. The report contains 70 per-target/seed H1 effects and 280 same-rank H2 effects, including explicit missing-fold bounds.

H1 native masked-union normalized-minus-unweighted target-equal contrasts were small and positive; all 35 target/seed cells were complete at each width:

| Width | Equal-target contrast |
|---:|---:|
| 30 | +0.00162 |
| 120 | +0.00161 |

These are descriptive test-fold differences, not evidence that animal losses or gradients were equalized and not a causal attribution to scalar-count balancing. The windows overlap. Strict matched-budget H1 equals the unweighted objective (\(\alpha_a=1\)); no normalization refits were run. Its rank-14 pooled-minus-mean-single contrast retains the C0v3 values: width 30 bound \([-0.0457,\,+0.0114]\) with 33/35 complete seed cells; width 120 \(-0.0107\) with 35/35 complete cells.

H2 contrasts compare pooled \(R\) with the mean of the two same-rank single-source \(R\) values. Bounds use \(R\in[0,1]\) for missing score rows and retain all seven targets; they are deterministic sensitivity bounds, not confidence intervals.

| Rank | Width | Equal-target algebraic bound | Complete-case mean | Complete seed cells |
|---:|---:|---:|---:|---:|
| 7 | 30 | [−0.0625, −0.0339] | −0.0621 | 34/35 |
| 7 | 120 | [−0.0216, −0.0216] | −0.0216 | 35/35 |
| 10 | 30 | [−0.0524, −0.0524] | −0.0524 | 35/35 |
| 10 | 120 | [−0.0170, −0.0170] | −0.0170 | 35/35 |
| 14 | 30 | [−0.0457, +0.0114] | −0.0442 | 33/35 |
| 14 | 120 | [−0.0107, −0.0107] | −0.0107 | 35/35 |
| 18 | 30 | [−0.0418, +0.0439] | −0.0403 | 32/35 |
| 18 | 120 | [−0.0082, +0.0204] | −0.0081 | 34/35 |

No rank's lower bound exceeds zero at both widths; no rank qualifies for migration. Repeated seeds/folds are not independent replicates, so no p-values or confidence claims are made. Fixed-\(\lambda\) rank changes also alter parameterization and regularization scale; these results do not establish that rank 14 caused native masked-union negative transfer. Rank×coverage was not tested. C0.3/C0.4 remain HOLD.
## Toyoshima raw-time cross-worm program

The Toyoshima-specific path is separate from the equal-`dt_s` ladder audit above. It splits each supplied raw recording at the nearest valid stimulus-trial edge before creating any 300-frame delay windows, projects train/test windows independently, and aligns continuous stimulus paths from each delay window's right edge. The physical lag grid defaults to 2, 5, 10, and 20 seconds; a lag is scored only when each recording's native integer-frame lag and the source/target lag difference are each within 3% of the requested duration.

Run the default two-recording 2×2 within/cross audit on both basis modes:

```bash
PYTHONPYCACHEPREFIX=/tmp/toyoshima_pycache OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./.venv/bin/python tools/audit_toyoshima_transfer.py \
  --basis-mode both \
  --source-sample-id toyoshima_salt__1 \
  --target-sample-id toyoshima_salt__2 \
  --output results/toyoshima_cross_worm_audit.json
```

`all_cohort_reference` uses the frozen all-24 basis and is descriptive because evaluated subjects contributed to its fit.
`train_only_non_target` fits TDE-RICA on non-target chronological prefixes and excludes every recording for both pair subjects. It runs the greedy clean shared-channel selection and RICA decomposition on the selected training recordings; the unused all-sample occurrence/reconstruction expansion is omitted.
The output records basis/profile/manifest hashes, TDE-RICA revision and source-module hashes, explicit `select_subset(n_samples_select=10)` configuration, excluded subjects, train-prefix lengths, selected recordings/cells, source-file hashes, mask-file presence and finite-channel retention policy, projection channels/rank/condition, per-record requested-lag errors, computed transition-frame envelopes, split frame ranges, run configuration (including bootstrap draws and control knots), and stimulus/trial provenance.
In `--basis-mode both`, frozen and train-only basis runs use the same exact ordered shared-channel list for each pair or source/target cell within a target fold, separating basis representation from channel-set changes.
The `Q_i → j` versus `Q_j → j` NLL gap uses identical target transitions and control paths. The within-subject state-only versus state-plus-history gain is separate. Both models use the same random-Fourier feature count and continuous-control path; the history-free model fits a nonlinear conditional increment mean and state-dependent covariance.
All NLLs are teacher-forced one-step predictions of the projected increment `z[t+tau] - z[t]` from the observed current state and recorded stimulus path, not free runs.

Observed smoke only: samples 1/2 at 5 s with 16 RFF features and zero bootstrap draws scored in both pair basis modes; both used the same ordered 9-channel projection (rank 14), and per-target transition hashes matched. The two-subject grouped `--basis-mode both` smoke scored all four source/target cells per basis. These are path checks, not cohort estimates; no confidence intervals were computed, and the full 21-subject matrix was not run.

To run the subject-grouped matrix across all 21 manifest subjects:

```bash
PYTHONPYCACHEPREFIX=/tmp/toyoshima_pycache OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./.venv/bin/python tools/audit_toyoshima_subject_matrix.py \
  --basis-mode both \
  --output results/toyoshima_subject_transfer_matrix.json
```

This matrix pools repeated recording rows within manifest `subject`, bootstraps stimulus-trial blocks, and stores each pair's shared-channel projection and conditioning. Train-only folds are target-specific and exclude every recording for that target subject; source training prefixes may contribute to that fold. The basis can differ across target columns, so operator-transfer gaps are comparable within a target column, not as one common-coordinate matrix across columns. Rank-deficient pairs remain explicitly unscored rather than being silently dropped. `--max-subjects 2 --basis-mode reference --lags-s 5 --bootstrap-draws 0` is a bounded smoke configuration; it does not replace the full-cohort run.
Diagonal cells reuse the same per-recording native lags on both sides; repeated-record clock spread alone does not trigger between-subject lag rejection. Cross-subject cells use the maximum source/target recording-pair lag difference.

Both CLIs treat supplied per-record preprocessing as pre-split. The cleaned ratio CSVs are available, but the upstream cleaning/normalization implementation is not documented, so these audits do not reconstruct or claim it is causal. Results are observational finite-lag conditional-NLL diagnostics: no causal salt effect, formal Markov test, or infinitesimal diffusion tensor is claimed. The subject matrix with `--basis-mode both` performs one TDE-RICA clean-subset fit per target fold and is substantially more expensive than the two-recording pilot.

## Interpretation limits and next validation

- The legacy ladder/occurrence lag-operator comparison tests affine conditional means only; the Toyoshima RFF audit adds nonlinear finite-lag Gaussian transition models but is still not a full-kernel or Markov test.
- Observation noise and unobserved external controls are not separated by these audits. Toyoshima conditions on its recorded continuous stimulus path; other unobserved controls can still confound cross-subject differences.
- A basis fitted across animals or frames can leak cohort information. Verify basis provenance separately; a subject-disjoint transition split alone does not establish leakage-free basis generalization.
- No infinitesimal generator or `Gamma` estimate is claimed. Frame-level occurrence results are not automatically an SDE claim about MAGI's slower latent state.
Higher-dimensional use is through the frozen basis dimension `K`, not raw neuron count. The affine audit fits vector-valued maps and covariance matrices without a 2D oscillator assumption; Toyoshima fits a `K`-dimensional conditional Gaussian. Cost and sample requirements grow with `K`; check projection rank and conditioning.

Recommended follow-ups before model changes: observation-noise and camera-rate sensitivity, source-stratified and leave-subject-out validation, neuron-subset sensitivity, and matched fixed-projection comparisons against MAGI ODE/SDE paths. Any differentiable closure objective requires a separately aligned state and explicit ablation; it is outside this analysis-only integration.

## Stochastic KDA reference kernel

`core/stochastic_kda.py` implements `SpectralStochasticKDA`, a finite-step
spectral-coordinate transition, not the decoder's Kimi Delta Attention.
`BrainMoEPINN` now exposes it as an opt-in SDE transition branch:

```json
{
  "features": {
    "transition_mode": "sde",
    "spectral_transition_mode": "stochastic_kda",
    "spectral_dim": 14,
    "spectral_decay": 0.7,
    "noise_mode": "off"
  }
}
```

The mode requires `1 <= spectral_dim <= min(latent_dim, 64)`, SDE mode, and
`noise_mode="off"`. At each substep, a trainable row-orthonormal projection
maps the MAGI latent into the low-dimensional KDA state. This bridge is a
synthetic integration seam; it is not fitted to or aligned with TDE-RICA
occurrences. The orthogonal latent complement retains the existing Euler mean
update. The current low-rank-plus-diagonal diffusion rate is projected exactly
into the KDA coordinates and factored there, without constructing a
latent-dimension-square covariance.

The stochastic draw is lifted only into the learned bridge. The orthogonal
complement receives the deterministic Euler mean and no stochastic increment;
therefore its generated variance and bridge/complement cross-covariance are
zero, even when the original full-latent diffusion has nonzero values there.
This is a different joint-kernel assumption, not a full-latent SDE transition.
`tests/test_stochastic_kda_convergence.py` checks the missing cross-covariance
against the corresponding full linear-OU target. The bridge remains synthetic
and non-TDE-RICA; it is not an identified MAGI/Toyoshima coordinate map.

`SpectralStochasticKDA` computes an integrated finite-step covariance
`transition_covariance = Q_h` and, when `sample_transition=True`, draws once
from that covariance. Do not apply another `sqrt(h)` or multiply `Q_h` by
`h`. The model exposes `spectral_transition_state_sequence`,
`spectral_transition_mean_sequence`, and
`spectral_transition_covariance_sequence`; these index all
`forecast_steps * latent_substeps_per_window` internal transitions. It does
not emit legacy `transition_factor_sequence`/`transition_diag_std_sequence`
in this mode, because those fields describe per-unit-time rates. Training and
free-run validation use the integrated-covariance KDA diagnostic instead.

`dt` remains each forecast-window duration and is divided across the requested
substeps; per-sample clocks and rank-3 window/substep controls follow the
existing `forward_modalities` contract. `spectral_decay` is a fixed
nonnegative inverse-time constant. For linear diagonal OU drift and constant
Gaussian diffusion, the kernel computes the exact finite-step mean and
covariance. The MAGI drift and state-conditioned diffusion are locally frozen,
so nonlinear steps are an exponential-Euler/local-diffusion approximation,
not an exact nonlinear SDE semigroup.

With `spectral_transition_mode="off"`, the existing ODE/SDE module graph,
factor outputs, and checkpoint keys remain unchanged; old checkpoints
strict-load in that mode. An older ODE/SDE checkpoint can warm-start KDA mode:
shared weights are restored, and missing transition, bridge, or KDA decay
state keeps its model initialization. The standard optimizer path creates
empty slots for new trainable parameters and drops KDA-only slots when loading
into a non-KDA mode. DeepSpeed restore remains engine-managed and was not
exercised here. The synthetic bridge does not establish a biological
coordinate map, G1 scale consistency, free-run fidelity, or calibration.

Run the data-free positive/negative control audit:

```bash
.venv/bin/python tools/audit_stochastic_kda_scale.py \
  --seed 123 --sample-count 8192
```

It independently evaluates a direct coarse OU kernel and two composed fine
kernels, checks nonlinear local-frozen drift refinement against an independent
RK4 reference, and tests non-Gaussian innovations and reused fine-step noise as
negative controls. It accesses no biological data and performs no training.

Run the state-dependent weak/strong convergence, covariance-rate recovery, and
full-latent covariance checks without biological data or parameter fitting:

```bash
KDA_CONVERGENCE_REPORT=1 .venv/bin/python -m pytest -q -s \
  tests/test_stochastic_kda_convergence.py
```

The tests compare KDA step refinements against an exact Itô-transform SDE
solution, reporting paired Monte Carlo standard errors and 95% intervals for
weak observables and terminal-time (endpoint) strong error. The fitted weak
second-moment bias intervals must exclude zero and remain separated across
refinements; a separate check recovers the left-endpoint state-dependent
covariance rate from the integrated finite-step covariance.

## Conditional-transition model ladder (within-recording closure comparison)

The ladder asks how much of the finite-lag conditional transition density
each model structure explains on one recording, and separates two questions
that are easy to conflate (analysis-only; no training changes):

```
M0 affine Gaussian AR          affine conditional mean, constant covariance
M1 state-dependent diffusion   RFF mean, z-dependent covariance
M2 history-conditional GMM     conditional Gaussian mixture of linear experts
M3 causal rSLDS                switching affine dynamics, causal mode filter,
                               GPB1 moment-matched multi-step composition
M4 switching + z-dependent diffusion per mode (variance heads)

Q0  = p(delta | z, u)                       nested RFF conditional Gaussian
QH  = p(delta | z, u, history)              + past states
QS  = p(delta | z, u, pi)                   + causally filtered mode beliefs
QHS = p(delta | z, u, pi, history)          + both
```

The Q factorial uses a nested design: one fixed RFF basis on the state block
`[z, u, tau]` (identical weights across quadrants for a given seed), with
history and mode conditioners entering as standardized linear columns plus
`pi x z` interactions. The joint-RFF variant (conditioners concatenated before
the kernel) is reported separately as a bandwidth-confounded sensitivity
check.

Gains are cross-validated proper-scoring-rule differences on *identical*
held-out transitions (`NLL(left) - NLL(right)`, positive = right model
better): `delta_history = Q0 - QH`, `delta_modes = Q0 - QS`,
`delta_history_given_modes = QS - QHS` (residual history information after
conditioning on causal modes), with trial-block bootstrap intervals. All
models carry one scalar covariance scale fitted on an independent calibration
segment (closed form for single Gaussians, coarse+fine grid for mixtures).
The switching filter is causal by construction (only observations up to the
current transition end) and its EM uses joint `(state, increment)` k-means
initialization with restarts, keeping the best training log evidence.

```bash
PYTHONPYCACHEPREFIX=/tmp/toyoshima_pycache OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./.venv/bin/python tools/audit_closure_model_ladder.py \
  --data-root "/path/to/data_ladder/c_elegans_unified" \
  --sample-id toyoshima_salt__1 \
  --lags-s 2 5 10 \
  --seeds 42 542 1042 \
  --basis-mode reference \
  --output results/closure/toyoshima_sample1_model_ladder.json
```

v2 additions: `M0H_affine_history` (the deterministic low-capacity history
control), phase-conditioned quadrants `QP_*`/`QPH_*` for two conditioners
(`phase`: sin/cos of the salt phase; `phase_time`: plus the elapsed-frame
fraction; both computable at the prediction moment), per-trial-block mean
gains inside every contrast summary, multi-seed runs (the first seed keeps
per-transition arrays; the rest are stored under `seed_runs` as summaries),
and `--basis-mode train-only-non-target`, which fits TDE-RICA on the other
recordings' training prefixes (excluding this subject) instead of using the
frozen all-cohort basis.

Leakage contracts enforced by tests: the mode features consumed by
`QS/QHS` for a tau-transition are the filter belief at the transition
*start* (only observations <= t), and the prediction/NLL is bit-identical
when observations after t are corrupted; occurrence timestamps are the ends
of their delay windows, so `z_t` never contains future frames. Phase
conditioning is a near-null control: the salt-phase columns (std ~0.71) are
~85% reconstructible from the state block's RFF expansion (R^2 0.82/0.89;
only 2-3% from the raw `[current, control_path, tau]` span), the fitted model
gives them small weights, and `delta_phase` is -0.04 nats / -5e-5 MSE at
2 s (-0.19 at 5 s; +0.42 nats / -0.0003 MSE at 10 s).  (An earlier build
read unprefixed manifest columns, which made the phase columns constant and
`delta_phase` exactly zero; fixed to read
`stimulus_period_frames`/`source_stimulus_period_frames`.)

Limits: teacher-forced finite-lag conditional NLL (not free runs); the GPB1
composition is a deterministic approximation of the switching mixture; the
frozen cohort basis is descriptive for its member recordings; EM converges to
local optima on some realizations (restarts + reported `responsibility_entropy`
are the guard); a positive `delta_history_given_modes` is evidence of residual
history information, not proof of non-Markovianity or of a specific
mechanism.

### Observed pilot and confirmation (toyoshima_salt__1, 2026-10)

Single recording, 50 channels -> 14 components, train/calibration/test =
2843/742/2415 raw frames, ridge selected per variant on the calibration
segment, trial-block bootstrap (250 draws).

**Pilot (v1, reference basis, seed 42):**

| tau | delta_history (NLL / MSE) | delta_modes (NLL / MSE) | delta_history_given_modes (NLL / MSE) |
|---|---|---|---|
| 2 s | +1.65 [-0.08, +2.77] / +0.00020 | +0.42 [-0.84, +1.57] / +0.00017 | +0.60 [+0.17, +1.35] / +0.00009 |
| 5 s | +1.71 [+0.30, +2.60] / +0.00221 | -3.20 [-4.62, -2.30] / +0.00135 | +2.29 [+1.57, +3.27] / +0.00054 |
| 10 s | +3.09 [+1.60, +4.72] / +0.00584 | -2.37 [-4.08, -1.34] / -0.00494 | +1.46 [+0.56, +2.87] / +0.00448 |

**Confirmation (v2, four controls; 3 RFF seeds for the reference basis, 1
seed for the train-only basis):**

| contrast | basis | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| delta_history (nested, seed 42) | reference | +1.65 / +0.00020 | +1.71 / +0.00221 | +3.09 / +0.00584 |
| delta_history (per-seed NLL) | reference | +1.65/+1.65/+0.33 | +1.71/+0.93/**-6.04** | +3.09/+1.19/**-0.40** |
| delta_history_affine (deterministic) | reference | +2.66 / +0.00030 | -0.76 / +0.00081 | -0.93 / +0.00374 |
| delta_history_given_modes | reference | +0.60 / +0.00009 | +2.29 / +0.00054 | +1.46 / +0.00448 |
| delta_modes | reference | +0.42 / +0.00017 | -3.20 / +0.00135 | -2.37 / -0.00494 |
| delta_history | train-only | +0.92 / +0.00127 | -0.72 / -0.00035 | +0.25 / +0.00142 |
| delta_history_affine | train-only | +1.88 / +0.00164 | -0.36 / -0.00044 | -0.92 / -0.00337 |
| delta_history_given_modes | train-only | +2.32 / +0.00174 | -1.44 / -0.00090 | +2.92 / +0.01523 |
| delta_modes | train-only | -5.62 / -0.00338 | -2.98 / -0.00254 | -6.14 / -0.01730 |

Per-trial-block sign counts (NLL / MSE, of ~18 blocks): reference
delta_history 16/18, 14/18, 15/17 and 15/18, 18/18, 16/17; affine
delta_history 16/18, 5/18, 5/17 and 18/18, 15/18, 15/17;
delta_history_given_modes 12/18, 16/18, 14/17 and 14/18, 15/18, 17/17;
train-only delta_history_given_modes 18/18, 4/18, 13/17 and 17/18, 7/18,
17/17.

Readings:

1. **Statistically robust at tau = 2 s, but projection-induced.** History
   improves held-out prediction under every control: the affine low-capacity
   model (deterministic across seeds, MSE gain 18/18 blocks), the nested RFF
   model (positive in all three seeds), the train-only basis (16-18/18
   blocks in both metrics), and 12/12 animal-seed cells across six animals.
   The projection-memory null below reproduces (and exceeds) this gain with a
   known-Markov source, so the 2 s effect is consistent with delay-
   compression memory and does not require extra biological memory.
2. **Basis-dependent at tau = 5 s.** The frozen-basis evidence (18/18 MSE
   blocks) does not survive the train-only basis (7-9/18 blocks, negative
   gains) and the RFF NLL gain flips sign for seed 1042. The 5 s history
   claim from the pilot is therefore withdrawn pending more recordings.
3. **At tau = 10 s the residual-after-modes quantity survives both bases**
   (delta_history_given_modes: NLL CI excludes zero in both; MSE blocks
   17/17 in both), while plain delta_history and the affine control disagree
   between bases (affine MSE +0.00374 reference vs -0.00337 train-only).
4. **Discrete modes are ruled out as the explanation at 5-10 s in both
   bases**: delta_modes is NLL-negative everywhere and its blocks are
   2/18-2/17; the causal 4-state rSLDS is not absorbing the history signal.
5. **Phase conditioning is a near-null control** (see the corrected note
   above): `delta_phase` is ~0 at 2-5 s and `delta_history_given_phase`
   equals `delta_history` to within 0.02 nats, so the history gain is not a
   stimulus-phase artifact; the phase+elapsed-time variant is trend-shaped
   and hurts, so it is reported but not used as the primary control.
6. The train-only basis selects 10 of 21 recordings' clean subsets, projects
   this recording through 11 shared channels, and yields uniformly weaker
   models (M0 MSE 0.022 vs 0.012 at 10 s; M3/M4 blow up) -- representation
   quality dominates the absolute numbers, but the relative 2 s history
   gain and the 10 s residual-after-modes gain survive it.

These remain finite-lag predictive-sufficiency statements on one recording:
they do not establish Markovian closure failure, an infinitesimal generator
relation, or a specific biological mechanism, and the 5 s scale needs more
recordings before any claim.

### Projection-induced memory null (Markov VAR(1) through the same pipeline)

`tools/audit_projection_memory_null.py` generates a known-Markov process --
`X_{t+1} = A X_t + eps`, Yule-Walker-fitted to the recording's raw calcium
(spectral radius 0.995; real ACF@1 0.899 vs null draws 0.894/0.896) -- and
runs it through the same TDE-RICA projection, split, stimulus control path
and Q0/QH/QS/QHS ladder.  At each width the basis is refit on the real
training prefix and shared by the real and null sources, so the comparison
is basis-matched; the frozen all-cohort basis is additionally evaluated at
width 300.

tau = 2 s, MSE gains (nested delta_history / affine delta_history):

| width | real | null draw 0 | null draw 1 |
|---|---|---|---|
| 30 (refit) | +0.0224 / +0.0260 | +0.0443 / +0.0665 | +0.0434 / +0.0624 |
| 60 (refit) | +0.0137 / +0.0225 | +0.0382 / +0.0480 | +0.0394 / +0.0474 |
| 120 (refit) | +0.0074 / +0.0167 | +0.0085 / +0.0323 | +0.0326 / +0.0393 |
| 300 (refit) | +0.0034 / +0.0080 | +0.0047 / +0.0159 | +0.0119 / +0.0141 |
| 300 (frozen) | +0.0002 / +0.0003 | +0.0006 / +0.0005 | +0.0000 / +0.0002 |

Readings: the null produces history gain at **every** width, equal to or
larger than the real data's, so the 2 s history gain is consistent with
projection-induced memory -- the delay compression is not a sufficient
Markov state even for a Markov source, and no additional biological memory
is required to explain the measured effect.  Both real and null gains shrink
monotonically as the window widens (30 -> 300), identifying window length /
compression as the mechanism.  At widths 30-120 the null gain *exceeds* the
real gain, so there is no positive evidence of extra memory beyond the
projection effect.  The null's 5/10 s rows are mixed and are not claimed.
Caveats: the null is Gaussian, stationary and stimulus-independent (the
stimulus enters only as the recorded control path), and it is calibrated on
the full trace as a generator, not as an inference target.

### Cross-animal 2 s replication (frozen basis, two seeds)

Five further Toyoshima recordings (samples 2-6; 58-91 shared channels, all
rank 14; sample 3 uses a shorter trial-aligned split), same protocol:

| sample | nested dH NLL (s42/s542) | nested dH MSE (s42/s542) | affine dH MSE | blocks dH MSE pos |
|---|---|---|---|---|
| 2 | +6.31 / -2.87 | +0.00056 / +0.00031 | +0.00001 | 12/13 |
| 3 | -2.54 / -2.19 | +0.00016 / +0.00034 | +0.00044 | 5/6 |
| 4 | +3.82 / +34.91 | +0.00017 / +0.00060 | -0.00003 | 6/13 |
| 5 | -2.03 / -12.31 | +0.00032 / +0.00059 | +0.00035 | 11/13 |
| 6 | +28.95 / +17.12 | +0.00075 / +0.00053 | +0.00065 | 13/13 |

MSE delta_history is positive in all 12 animal-seed cells (magnitudes
4e-5..7.5e-4); the affine control is positive in 5 of 6 animals; NLL signs
flip across seeds and animals.  The sign therefore replicates across
animals, but combined with the projection-memory null this consistency does
not discriminate biological memory from the delay-compression effect.

### Analytic projection-memory oracle (Gaussian VAR(1) x least-squares TDE-RICA)

`tools/analytic_projection_oracle.py` computes, directly from the fitted
source `F, Q` and the least-squares projector `C_m`, without any simulation:
the projected autocovariance `R_Z(k)` (filter representation
`Z_t = sum_d B_d X_{t-d}`, no `mN x mN` matrices), the Gaussian Markov defect
(raw Frobenius and whitened `R_Z(0)^-1/2 (.) R_Z(0)^-1/2`), the oracle gains
`dMSE = tr(Sigma0 - SigmaH)` and `dNLL = 0.5 logdet(Sigma0/SigmaH) =
I(Z_{t+tau}; H | Z_t)`, the strong-lumpability defect
`||C_m S|_ker C_m|| / ||C_m S||`, and the linear retention
`tr(Omega0' R_Z(0)^-1 Omega0)/tr(Sigma_X)`.

Validation: (i) the identity `m=1` case (a Markov projection) returns
`dNLL = dMSE = 0` exactly, Markov defect `0`, retention `1`; (ii) analytic
`R_Z` matches an independent brute-force block-covariance implementation to
`3e-15` worst-case relative error over 60 `(C, m, K)` combinations;
(iii) on a fast-mixing random VAR the analytic autocovariance matches pooled
stationary draws to 3.6%, and the analytic conditional gains match the
empirical conditional gains from pooled draws to <1% (0.4550 vs 0.4591
dMSE, 0.1693 vs 0.1690 dNLL).  The conditional-block assembly was found to
carry an inverted block-transpose during this round (settled against a
simulated sample covariance of the stacked history: 1.1% vs 28% error);
after the fix the tau = 5/10 s oracle numbers shift by up to ~20%, and all
numbers below are post-fix.

In addition to `R_Z(k)`, the Markov defects, `dMSE`, `dNLL`, lumpability and
retention, the tool now reports the **innovation-normalized memory spectrum**
`rho_j` (partial canonical correlations of future vs extra history given
`Z_t`, with `I = -1/2 sum log(1 - rho_j^2)` under a declared regularization
of the near-singular conditional history covariance), conditional-covariance
audits (min eigenvalue / condition number of `Sigma0` and `SigmaH_hist`,
Schur-complement PSD check, floor-scale sweep), and the **analytic rank-r
history curve**: MSE-optimal directions from
`cross^T cross v = sigma^2 SigmaH_hist v`, NLL-optimal directions from
`cross SigmaH_hist^-1 cross^T v = rho^2 Sigma0 v`, with `r*(eps)` thresholds
and principal angles between the two subspaces.

tau = 2 s, tau-spaced three-lag history (matching the ladder's protocol):

| width | retention | lumpability | Markov defect (raw / whitened) | oracle dMSE | normalized | oracle dNLL | rho (top3) | r*(5% MSE / NLL) |
|---|---|---|---|---|---|---|---|---|
| 30 | 0.473 | 0.277 | 0.0064 / 0.0577 | 0.0655 | 0.496 | 5.11 | 0.81 / 0.80 / 0.79 | 13 / 13 |
| 60 | 0.394 | 0.206 | 0.0023 / 0.0300 | 0.0464 | 0.605 | 6.31 | 0.88 / 0.86 / 0.85 | 11 / 13 |
| 120 | 0.324 | 0.146 | 0.0013 / 0.0125 | 0.0275 | 0.726 | 8.00 | 0.95 / 0.91 / 0.89 | 10 / 13 |
| 300 (refit) | 0.231 | 0.104 | 0.0005 / 0.0048 | 0.0120 | 0.783 | 9.34 | 0.96 / 0.92 / 0.92 | 9 / 13 |
| 300 (frozen) | 0.206 | 0.086 | 0.0003 / 0.0040 | 0.00027 | 0.718 | 6.79 | 0.93 / 0.91 / 0.89 | 8 / 12 |

`r*` is out of the effective rank 14 (= target dimension); `min eig Sigma0`
falls from 2.6e-3 (width 30) to 4.2e-5 (width 300) and 1.2e-6 (frozen), which
is why the canonical spectrum and the NLL values need the declared
regularization (the sweep is in the JSON; the MSE curve is unaffected at
`reg/stable = 1.000`).

Readings:

1. **Oracle vs simulated (corrected statement).** The oracle MSE gain exceeds
   the simulated finite-capacity estimates in most refit conditions (e.g.
   width 30: 0.065 vs 0.022-0.044; width 60: 0.046 vs 0.014-0.039), but not
   in every configuration: at width 300 (frozen) the null draw #1 simulates
   0.0006 against an oracle of 0.00027.  The oracle is the population-optimal
   gain of the specified Gaussian model, not a per-draw upper bound; in the
   tiny-gain regime the finite-sample estimates fluctuate around it.
2. **Absolute gain falls, normalized deficit rises.** Absolute oracle dMSE
   decreases with width (0.065 -> 0.012) while the fraction of the
   conditional variance removable by history increases (0.496 -> 0.783); the
   canonical correlations rise towards 1 (0.81 -> 0.96).  Retention falls
   over the same sweep (0.47 -> 0.21), so the width trend is a joint change
   of window and projector, not an isolated window-length effect.
3. **No exact linear Markov closure at any width.** The strong lumpability
   defect (0.28 -> 0.086) never vanishes and the whitened Gaussian Markov
   defect is small but nonzero (0.058 -> 0.004): discarded directions always
   re-enter the retained coordinates.  For the fitted Gaussian null, the
   positive `I(Z_{t+tau}; H | Z_t)` at 2-10 s is therefore an exact
   finite-time Markov-insufficiency statement *for that model*; it is not a
   statement about the animal's latent dynamics or about
   `L_X Phi` / `Gamma_X`.
4. **A3 first curve (analytic).** Capturing 95% of the history-explained MSE
   needs `r*(5%) = 8-13` of the 14 effective directions at 2 s (and 5-13 at
   5-10 s): a *few* extra linear states are not enough under this null at the
   2 s horizon, and the MSE- and NLL-optimal subspaces are close but not
   identical (principal angles in the JSON).  These are regularized lower
   bounds on the best linear summary, obtained without training any model.
5. **NLL ill-conditioning.** `min eig Sigma0` ~ 1e-4-1e-6 at widths >= 120
   makes the conditional information numerically delicate: a finite-draw
   empirical oracle at width 300 gave 27 nats against the analytic 6.8.
   MSE is the robust A2 quantity; NLL contrasts at wide windows inherit this
   ill-conditioning.

### Numerical audit of the near-singular conditioning

`covariance_audit` (in the JSON per width/variant/lag) reports: the raw
joint `[Z_t, H, Y]` covariance min/max eigenvalue and its relative scale,
whether it is PSD *before* any repair, the Cholesky jitter escalations, the
min eigenvalue of `SigmaH_hist` under both routes, and dMSE/dNLL from three
routes (subtraction, PSD-clipped, joint-Cholesky) with their relative
changes.  Findings on this recording:

* all 15 (width, variant, lag) joint covariances are **PSD before any
  repair** (worst relative min eigenvalue 3.7e-7) with **zero jitter
  escalations**;
* the subtraction route and the joint-Cholesky route agree to **1e-10-1e-9
  relative** in dMSE and dNLL, so no cancellation-limited conclusion
  survives from the earlier Schur-complement construction;
* the indefiniteness that motivated the earlier PSD-clipping repair
  (min eigenvalue -18.8) was traced to **assembly bugs** -- an inverted
  block-transpose in the history covariance and a transposed future block in
  the joint assembly -- not to rounding.  Both are fixed; the exact
  joint-Cholesky route is now the reference and the clipping repair was
  removed.  The previously reported numbers are unchanged (verified to
  1e-9).
* independent stress check beyond the identity case: a near-deterministic
  VAR (noise scale 1e-6) at `embed_width=2` has a PSD joint (relative min
  eigenvalue 1.8e-3), zero escalations, and the analytic Cholesky route
  matches conditional gains estimated from pooled draws to 1.3e-3 (dMSE)
  and 1.5e-3 (dNLL).

Only the *spectrum* still needs the declared regularization of
`SigmaH_hist` (it inverts that block); the floor-scale sweep in the JSON
quantifies its sensitivity (frozen@300, 2 s: I falls from 6.79 nats at
lambda = 0 to 4.90 at lambda = 1e-2), while the MSE curve is unaffected
(`reg/stable = 1.000`).

### A3 dual normalization and spectral gaps

The rank curve now reports both denominators requested for interpretation:
`mse_gain / total history gain` (the effective rank of the history
structure) and `mse_gain / tr Sigma0 = mse_gain / MSE(Q0)` (how much of the
state-only prediction risk the summary removes).  At tau = 2 s:

| case | total history gain | / MSE(Q0) | r=1 (/ MSE(Q0)) | r=8 | r*(5%) |
|---|---|---|---|---|---|
| width 30 | 0.0655 | 0.496 | 0.149 (0.074) | 0.742 (0.368) | 13 |
| 300 frozen | 0.000271 | 0.718 | 0.304 (0.218) | 0.961 (0.690) | 8 |

So the tiny-looking absolute gain at frozen@300 (0.00027) still removes
**72% of the state-only conditional variance**; the absolute size is small
only because `tr Sigma0` is small.  This is why both fractions must be
reported: `r*(5%) = 8` measures the effective rank of the history
structure, not 8 missing dynamical degrees of freedom.

Spectral gaps qualify the earlier subspace-angle claim: the MSE-side gap
`sigma1/sigma2` is 1.30 (width 30) / 1.42 (frozen@300), but the *canonical*
top gap is tiny (rho1 - rho2 = 0.0013 and 0.026 respectively), i.e., the top
canonical directions are nearly degenerate.  The large rank-1 principal
angles (81.5 deg and 86.8 deg) are therefore **near-degeneracy artifacts**
and must not be read as two stable, independent information channels; the
angles at higher ranks (r=4-8) are the meaningful comparison.

### A3b: joint multi-horizon predictive-state oracle

`joint_history_analysis` stacks the futures `Y+ = [Z_{t+tau1}; Z_{t+tau2};
Z_{t+tau3}]` (default 2/5/10 s) against the common history and builds the
conditional blocks `S = Cov(H|Z_t)`, `T = Cov(Y+|Z_t)`,
`C = Cov(Y+,H|Z_t)` from the same joint covariance (Cholesky route, single
consistent regularization, no subtraction).  With the pre-declared horizon
weight matrix `W = diag(w_j I)`:

* weighted MSE spectrum: `C' W C v = sigma^2 S v`; the rank-r summary is
  `Psi_r(H) = V_r' S^-1/2 (H - E[H|Z_t])` with `dMSE^(r) = sum_{j<=r}
  sigma_j^2`;
* joint Gaussian information: `C S^-1 C' u = rho^2 T u`, reported alongside
  the logdet value (the stacked-future NLL is a joint-distribution quantity,
  not the sum of per-horizon NLLs);
* per-horizon residual curves for the common summary, the S-whitened
  spectral-cluster angles between horizons, and a declared covariance
  perturbation (relative Frobenius 1e-4) for subspace stability;
* the pre-registered constraint `r*_joint(all horizons) >= max_j r*_j`
  (a common summary cannot beat the best single-horizon summary on that
  horizon) is checked numerically.

Validation: identity `m=1` gives zero information and zero weighted gain;
a single-horizon call reproduces A3a (rank-fraction curves equal to six
decimals; total gains differ by ~2e-5 from the declared regularization);
all joint covariances are PSD with zero jitter escalations; and the
pre-registered inequality holds on every width/variant tested.

tau = 2/5/10 s, common history (spaced at the largest horizon):

| width:variant | weighted MSE | joint I (nats) | r* weighted (5%) | all-horizons (5%) | max single r* | per-horizon r* (2/5/10 s) |
|---|---|---|---|---|---|---|
| 30:refit | 0.0049 | 0.40 | 8 | 9 | 9 | 9 / 8 / 5 |
| 60:refit | 0.0521 | 3.29 | 10 | 11 | 10 | 10 / 10 / 8 |
| 120:refit | 0.0913 | 5.89 | 10 | 12 | 10 | 9 / 9 / 10 |
| 300:refit | 0.0592 | 6.16 | 9 | 11 | 9 | 9 / 8 / 8 |
| 300:frozen | 0.0017 | 4.83 | 7 | 9 | 7 | 7 / 7 / 6 |

Readings: the weighted-optimal common dimension is essentially the largest
single-horizon dimension (e.g. 10 vs 10 at width 60; 7 vs 7 frozen), i.e.
the three horizons largely share their history directions (cluster angles
1-23 deg, growing with the horizon gap); requiring *every* horizon to keep
95% of its own explainable gain costs only +1-2 dimensions over the weighted
optimum; and the weighted criterion can sacrifice a horizon, which the
per-horizon columns expose.  These are regularized lower bounds for a
*fixed-horizon* summary; recursive, autonomously updating state (A3c) is not
implied by them.

Perturbation stability (declared relative Frobenius 1e-4 on the joint
covariance) splits cleanly and must be reported with any A3b number:

| width:variant | total MSE change | joint I change | r* base -> perturbed |
|---|---|---|---|
| 30 / 60 / 120 (refit) | 1e-4 - 7e-4 | 4e-4 - 1.6e-2 | unchanged |
| 300 (refit) | 4.8e-2 | 2.9e-1 | 9 -> 8 |
| 300 (frozen) | 5.0e-2 | 2.6e-1 | 7 -> 6 |

The narrow-window bases are numerically identifiable; the wide-window bases
are not: their conditional structures are near-singular, so a 1e-4 relative
covariance perturbation moves the information values by ~25% and shifts the
minimal rank by one.  A3b conclusions at `m >= 300` must therefore be quoted
with this sensitivity, and the rank claims at narrow windows are the
defensible ones.

Units for those columns (avoid mixing quantities in the paper): the
`joint_information_relative_change` field is **dimensionless**, i.e.
`|I_perturbed - I_base| / I_base`: 0.294 = 29.4% for 300-refit
(|6.157 - 4.347| nats = 1.81 nats) and 0.263 = 26.3% for 300-frozen
(|4.835 - 3.561| = 1.27 nats).  The `total_mse_relative_change` field is the
same kind of ratio (4.8e-2 / 5.0e-2).  Neither field is an absolute change
in nats; absolute changes must be quoted separately with their denominator.

### Contract checks (one conditioning set) and the A3a-vs-A3b comparison

`joint_contract_checks` verifies, for the *same* `Z_t`, `H` and
regularization: `I(Y+;H|Z_t) >= max_j I(Y_j;H|Z_t)` (chain rule),
`dMSE_joint = sum_j w_j dMSE_j` (weighted-objective identity), and that the
per-horizon totals match the A3a route under the same `H`:

| width:variant | I joint | I marginals (2/5/10 s) | chain rule | dMSE identity | cross-route rel. diff |
|---|---|---|---|---|---|
| 30:refit | 0.395 | 0.301 / 0.095 / 0.019 | holds (+0.094) | exact (0.0) | 7e-6 |
| 60:refit | 3.293 | 2.786 / 1.752 / 0.520 | holds | exact | 4e-5 |
| 120:refit | 5.893 | 4.151 / 3.997 / 3.367 | holds | exact | 1e-4 |
| 300:refit | 6.157 | 4.926 / 4.289 / 3.703 | holds | exact | 9e-5 |
| 300:frozen | 4.835 | 3.914 / 3.679 / 3.519 | holds | exact | 8e-5 |

These numbers also resolve an apparent inconsistency with the earlier A3a
table: the A3a values (e.g. 5.11 nats at width 30, 2 s) used the tau-spaced
history `H = (8, 16, 24)` frames, while A3b conditions on the *common*
history spaced at the largest horizon, `H = (41, 82, 123)` frames -- a much
coarser conditioning set for the 2 s horizon, hence the smaller marginal
(0.301 nats) and the smaller weighted MSE total.  The two tables are not
comparable across conditioning sets; the chain rule and the MSE identity are
verified *within* each set, and the time-index mapping (requested seconds ->
frames -> actual seconds, with the rounding rule) is stored per variant in
`time_index_map`.

### A3b history-scale sweep (resolution x coverage x mechanism)

`tools/audit_history_scale_sweep.py` runs the A3b oracle over nine history
schemes at every width (refit on the training prefix, plus the frozen basis
at 300), for two sources: the fitted `var1` (dynamics + window overlap) and
`white` (`F = 0` with the matched stationary covariance and the same
projector: pure delay-window overlap).  Every cell records `I_joint`,
`r*(5%)`, the all-horizons rank, per-horizon marginals, the contract
checks, the perturbation stability and the window-overlap ratios
`O(m,h) = max(0, m-h)/m` (also for the target windows, `O(m, h+tau)`).

tau = 2/5/10 s; `I_joint` in nats and weighted `r*(5%)`, format
`var1 I / r* | white I / r*`:

| width | fine (8,16,24) | medium (21,42,63) | coarse (41,82,123) | nonunif A (8,16,123) | nonunif B (8,41,123) |
|---|---|---|---|---|---|
| 30 | 6.17 / 13 \| 1.61 / 18 | 3.33 / 12 \| 0.78 / 11 | 0.40 / 8 \| **0.00 / 1** | 5.89 / 13 \| 1.27 / 17 | 5.13 / 12 \| 0.87 / 12 |
| 60 | 7.34 / 12 \| 1.57 / 13 | 6.35 / 12 \| 2.66 / 16 | 3.29 / 10 \| 0.95 / 10 | 6.81 / 11 \| 1.29 / 11 | 7.08 / 11 \| 1.43 / 14 |
| 120 | 8.64 / 10 \| 1.30 / 6 | 7.11 / 10 \| 1.78 / 10 | 5.89 / 10 \| 2.29 / 10 | 8.52 / 10 \| 1.08 / 6 | 8.86 / 10 \| 1.43 / 8 |
| 300 | 9.95 / 9 \| 1.04 / 5 | 7.89 / 9 \| 1.45 / 6 | 6.16 / 9 \| 1.50 / 7 | 10.21 / 9 \| 1.19 / 6 | 10.45 / 9 \| 1.45 / 6 |
| 300:frozen | 7.09 / 7 \| 0.43 / 4 | 5.71 / 7 \| 0.78 / 4 | 4.83 / 7 \| 1.09 / 5 | 7.67 / 7 \| 0.81 / 5 | 7.80 / 7 \| 1.01 / 5 |

Nested-history contract (`H0 subset H1 subset H2`, exact Gaussian oracle):
information and weighted optimal risk are **monotone in all 10
width x source cases** (e.g. width 30 var1: 0.395 -> 5.13 -> 6.42 nats;
white: 0.00 -> 0.87 -> 1.76), which is the strong check that the
conditioning sets, the joint Cholesky and the regularization are aligned.

Readings:

1. **The overlap mechanism is isolated exactly.**  With `F = 0` the projected
   process is a finite moving average; history offsets beyond the window
   share no raw samples and contribute **exactly zero** information
   (width 30, coarse: `I = 0.0000`, `r* = 1`), while every offset with
   `O(m,h) > 0` contributes (fine: 1.6 nats at width 30).  The coarse scheme
   is only overlap-free when `h >= m`, so at widths 60-300 the coarse white
   cells are nonzero (0.95-2.29 nats) precisely according to `O(m,h)`.
2. **Dynamics and overlap are separable in trend.**  At a fixed scheme,
   `var1` information *grows* with width (fine: 6.2 -> 9.9 nats) because
   wider windows carry more dynamical history, while `white` information
   *shrinks* (1.6 -> 1.0) as the near offsets become almost fully overlapped
   (`O -> 1`); the two mechanisms therefore have opposite width trends and
   must not be summed as causal contributions.  Caveat: the white-noise
   process is a finite moving average whose autocovariance vanishes for
   `|k| >= m`, but the *information* it induces is not a monotone function
   of the overlap ratio in general -- the declining trend reported here is a
   property of this projector family, not a theorem derivable from `O(m,h)`.
3. **Near-history information needs more dimensions** (the "case A" pattern):
   at width 30 the fine scheme needs `r*(5%) = 13` against 8 for the coarse
   scheme, and the white-noise mechanism needs even more (18) -- fast,
   overlap-driven directions are harder to compress than slow dynamical
   ones.  At fixed scheme, `r*` falls with width (fine: 13 -> 9).
4. **Concentration matters at fixed coverage**: with the same three sample
   points and the same farthest offset, moving the points nearer
   (8,16,123) yields more information than (41,82,123) at every width
   (5.9-10.2 vs 0.4-6.2 nats), i.e. the effective history is dominated by
   the nearest offset, not by the covered span.
5. Perturbation stability and the `m >= 300` caveat from the previous
   section carry over unchanged to every cell.

Subspace rotation: two different comparisons must be distinguished, and
only the second one is a statement about predictive content.

(a) *Per-scheme whitened coefficient subspaces* (the `*_subspace_rotation`
blocks): each scheme whitens its own history, so identical coordinates do
**not** denote identical random variables.  These angles (mean 22-60 deg,
up to 87 deg) are **coordinate-dependent and must not be read as predictive
rotation** -- they are reported for completeness only.

(b) *Hilbert-space geometry* (`*_hilbert_geometry`), the contract-correct
comparison: with `V` S-orthonormal,

```
G_AB = V_A^T Cov(H_A, H_B | Z_t) V_B,
```

whose singular values are exactly the canonical correlations between the two
summary *sets of random variables*, and the future-space rotation uses the
principal angles of `C_A V_A` vs `C_B V_B` in the common target space with
metric `Cov(Y+|Z_t)`.  Both are invariant under any invertible
reparameterization of either history vector (verified as a contract in
`tests/test_history_geometry_contract.py` on a synthetic system, including
the exact `Z`-preserving transform `X -> T X`).

`var1`, history-space canonical mean angle | future-space mean/max angle,
`cos^2` overlap:

| width | fine vs medium | fine vs coarse | medium vs coarse | nonunif A vs C |
|---|---|---|---|---|
| 30 | 50.7 \| 7.8/62.8, 0.93 | 79.6 \| 3.2/9.0, 0.995 | 65.6 \| 3.1/15.9, 0.99 | 76.4 \| 3.3/9.5, 0.995 |
| 60 | 35.6 \| 2.5/14.7, 0.99 | 48.5 \| 5.7/24.9, 0.98 | 42.1 \| 4.9/25.6, 0.98 | 49.5 \| 8.3/33.0, 0.95 |
| 120 | 29.0 \| 1.7/8.5, 0.997 | 43.4 \| 2.9/10.0, 0.995 | 35.1 \| 1.7/5.1, 0.998 | 44.1 \| 2.9/10.2, 0.995 |
| 300 | 23.3 \| 0.8/4.0, 0.999 | 36.1 \| 1.7/7.8, 0.998 | 28.1 \| 1.1/4.4, 0.999 | 34.4 \| 1.6/8.0, 0.998 |
| 300:frozen | 21.8 \| 0.8/2.9, 1.000 | 33.9 \| 2.3/10.3, 0.995 | 25.7 \| 1.7/7.9, 0.997 | 29.2 \| 1.5/5.9, 0.998 |

Reading: the summary *variables* differ strongly across history scales
(history canonical mean angles 22-80 deg, minimum canonical correlation
0.05-0.85), but the *predictive directions in the common future space* are
nearly identical (mean 0.8-9.9 deg, `cos^2` overlap 0.92-1.000; the few
larger angles are individual matched directions, e.g. one direction at
62.8 deg in width-30 fine vs medium, and the unmatched extra dimensions
reported per pair).  **The earlier 60-87 deg "rotation" was therefore a
coordinate-identification artefact, not predictive rotation**: case C is
largely rejected, case B (constant predictive directions, different
information strength) is confirmed, and case A (dimension grows as the
history gets nearer) survives at narrow widths.  A3c may therefore reuse a
single set of predictive directions across history scales and horizons; the
open problems are the *dimension* and the causal update, not the directions.

Boundary definition (no history signal): when the history carries no
predictive signal (`F = 0` with all offsets beyond the window, e.g. width 30
coarse) the relative residual threshold has a zero denominator; `r*` is
defined as **0** and `no_history_signal` is set, instead of the
search-from-1 artefact 1 (the exposed subspace basis is then `n x 0`).  The
white-noise control therefore provides a clean A3c boundary: with no
predictive memory the algorithm must not be forced to retain a spurious
memory state.

Per-horizon residuals at `r*` (gain fraction of each horizon's own
explainable gain) are recorded per cell: `var1` keeps 0.89-0.99 of every
horizon (so the weighted optimum sacrifices at most ~0.11 of the 2 s
horizon, consistent with the A3b reading), while the `white` source keeps
**0.000** on the 10 s horizon (offsets beyond the window cannot predict a
future that shares no raw samples with them) -- a further exact check of the
overlap mechanism.

## A3c: covariance-driven Gaussian innovations realization (C1-C4, analytic)

`tools/audit_innovations_realization.py` builds the recursive innovations form

```
s_{t+1} = A s_t + K nu_t,   Z_t = C s_t + nu_t,   nu_t ~ N(0, Omega)
```

from the exact projected autocovariance `R_Z(k)` only (no Monte Carlo), and
verifies the closed-form contracts

```
Rhat_Z(0) = C P C^T + Omega,   Rhat_Z(k) = C A^{k-1}(A P C^T + K Omega),
P = A P A^T + K Omega K^T,
```

with the relative error `E_R(n)`, the multi-horizon conditional prediction
error `E_pred(n)` against the finite-past oracle, and the innovation
diagnostics `E_innov(n)` (calibration against the exact one-step innovation
covariance, whiteness, `Omega` PSD margin).  The state is the **multi-step
predictor state** `a_t = M P_t`, `M = Cov(F_t, P_t) Cov(P_t)^{-1}` (its first
block is exactly the optimal one-step predictor, so the innovations are white
by construction) -- a plain Hankel truncation or a raw past/future CCA does
not give this: the CCA variant was implemented first and produced innovations
correlated with the past (whiteness residual 0.66), which the predictor-state
construction removes.

Two implementation conventions are worth recording because both produced
large spurious errors before being fixed: `R_Z(k) = Cov(Z_{t+k}, Z_t)` is
asymmetric for `k >= 1` and must not be symmetrized, and the block indexing
is `Cov(Z_{t+r}, Z_{t+c}) = R_Z(r - c)` (not `c - r`).

Results (futures 2/5/10 s -> frames 8/21/41; thresholds `E_R <= 1e-3`,
`E_pred <= 1e-2`, `E_innov <= 1e-2`):

| environment | finite-past convergence | Hankel rank | predictor rank (McMillan degree) | minimal acceptable n | E_R | E_pred | E_innov | rho(A) |
|---|---|---|---|---|---|---|---|---|
| identity_markov | exact at p >= 8 | 8 (true 4) | **4** | **4** | 2.4e-12 | 2.0e-12 | 3.0e-15 | 0.800 |
| white_ma (m=12) | still drifting at p=128 | 43 | **41** | **40** | 2.5e-4 | 1.6e-4 | 1.6e-15 | 0.463 |
| var1_delay (m=30, 50 cells) | still drifting at p=128 | 414 at 32x32 | **411** | 448 (full rank) | 2.2e-3 | 2.9e-3 | 3.7e-10 | 0.995 |

Readings:

1. **The identity Markov environment is recovered exactly**: order 4 = the
   true state dimension, `rho(A) = 0.800` = the true `rho(F)`, covariance and
   multi-horizon predictions at machine precision.  This validates the whole
   chain (Riccati-free Lyapunov construction, closed-form covariances,
   contracts).
2. **The white-noise MA environment has a nontrivial realization order**:
   ~41-43 despite the original process having no memory, and its finite-past
   oracle needs a *long* past (the innovation trace is still drifting at
   p=128) -- the projection's moving-average memory is long compared with the
   window `m = 12`.
3. **The data-calibrated surrogate passes only at the full predictor rank**,
   and the `(p, f)` window matters as much as `n`
   (`results/closure/innovations_scaling_256_64.json`): at `(128, 32)` the
   best error is `E_R = 2.2e-3` (not passed); at `(256, 64)` the same
   pipeline reaches `E_R = 1.6e-4`, `E_pred = 4.1e-4`, `E_innov = 3.6e-10`
   at `n = 896 = f * components`, i.e. it **passes** the pre-registered gate
   at the full predictor rank.  The McMillan-degree estimate is stable
   (411 -> 413) and the finite-past innovation trace converges slowly
   (0.000318 at p=64, 0.000295 at p=128, 0.000282 at p=256, still drifting
   at 4.6% between the last two), consistent with `rho(A) = 0.995`
   persistence; the passing order (896) exceeds the degree estimate (413)
   because the truncation error dominates until the full rank is kept.
   This is an order-convergence diagnostic, not a minimal-order claim.
4. **`r*(H_sampled)` and `n_pred` are different objects** (see
   `results/closure/finite_history_null_vs_realization.json`): the
   white-noise coarse history is a finite-history information null
   (`I = 0.0000`, `r* = 0`) yet its recursive realization order is 41; the
   identity environment has `r* = 0` for every history scheme yet
   `n_pred = 4`.  A zero finite-history rank never implies a zero-order
   realization.
5. C5 (Monte Carlo autonomous free-run with generated innovations, ACF and
   long-run stability) is the remaining stage; the analytic contracts above
   are its preconditions and are met for the two synthetic environments.

### C5a/C5b: autonomous generation and held-out causal filtering

C5 splits the free-run verification into two independent tests (the
innovations of an autonomous run are white *by construction*, so they cannot
validate the realization):

* **C5a autonomous generation** -- trajectories from the model's own
  innovations, with the two errors separated: `E_model` (analytic
  realization vs target `R_Z`) and `E_sampling` (Monte Carlo vs analytic),
  the latter with a pre-registered tolerance = three standard errors of the
  pooled autocovariance over independent trajectories.  Stationary
  initialization `a_0 ~ N(0, P)` plus an explicit burn-in.
* **C5b held-out causal filtering** in three modes: (1) internal state
  known (algebraic self-consistency), (2) internal state unknown, model's
  own trajectories, filter initialized independently (causal
  recoverability; the error must propagate as `e_{t+1} = (A - K C) e_t`),
  (3) internal state unknown, independent target trajectories (model
  mismatch).  Modes 2 and 3 never read the generator's internal state.

**Canonical invertibility is a separate contract from autonomous
stability**: the filter is `a_hat_{t+1} = (A - K C) a_hat_t + K Z_t`, so a
realization must satisfy both `rho(A) < 1` (autonomous generation) and
`rho(A - K C) < 1` (causal innovation recovery).  Robustness is reported as
two H-infinity norms on an **adaptively refined frequency grid** (coarse
sweep plus local refinement around the peaks, 1664 evaluations, so a
finite-grid maximum is not quoted as a strict supremum):

```
gamma_causal = sup_omega ||C (e^{i w} I - (A - K C))^{-1} K||_2     (observation -> predicted output)
gamma_nu     = sup_omega ||I - C (e^{i w} I - (A - K C))^{-1} K||_2 (observation -> recovered innovation)
```

These are worst-case `l2` gains: a *stationary* disturbance concentrated in
the peak band is amplified too, not only transients.  `gamma_causal` and
`1/(1 - rho(A - KC))` are different objects (different input/output
directions and scales), so a ratio below one is not attributable to
non-normality alone.

**Orientation contract** (`direction_asymmetry`): a reversed delay window
preserves `R_Z(0)` but maps `R_Z(k) -> R_Z(k)^T` for `k >= 1`, so

```
D(k) = ||R_Z(k) - R_Z(k)^T||_F / ||R_Z(k)||_F
```

identifies the time orientation from second-order statistics alone (1.98 for
the identity environment, 1.56 for the white-MA one).  Every C5b run now
first checks that the held-out reference matches the analytic `R_Z(k)` at
all positive lags (aggregate relative error; 5-6% at 16 x 6000 frames), and
the mismatch sweep reports `E_C5b(delta)` for pre-registered perturbations
of `(F, Sigma)` in the reference while the filter is left unchanged.

Protocol: 16 independent trajectories x 6000 frames, burn-in 2000.

| environment | n | rho(A) | rho(A-KC) | gamma_causal | gamma_nu | E_model | E_sampling (tol) | mode1 | mode2 | mode3 | pred 8/21/41 (mode3) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| identity_markov | 4 | 0.800 | **0.000** | 1.38 | 2.06 | 2.4e-12 | 2.8e-2 (1.3e-1) | 4.8e-3 | 4.8e-3 | 5.6e-3 | 1.003 / 1.003 / 1.003 (mode3 1.004 / 1.007 / 1.007) |
| white_ma | 40 | 0.490 | **0.9914** | 30.7 | 31.4 | 2.5e-4 | 3.4e-2 (1.2e-1) | 6.3e-3 | 6.3e-3 | **6.2e-3** | 1.010 / 1.011 / 1.011 (mode3 1.002 / 1.005 / 1.005) |
| white_ma | 4 | 0.816 | 0.960 | 5.2 | 5.8 | 4.8e-1 | 3.5e-2 | 7.4e-3 | 7.4e-3 | 4.2e-1 | 1.076 / -- / -- |

Mismatch sensitivity `E_C5b(delta)` (reference from a perturbed process, the
filter unchanged; `delta` relative on `(F, Sigma)`):

| environment | delta | `nu` autocorr | Omega rel.err | pred8 |
|---|---|---|---|---|
| identity | 1e-4 / 1e-3 / 1e-2 | 1.85e-2 / 1.85e-2 / 1.90e-2 | 1.4e-2 / 1.6e-2 / 5.7e-2 | 1.015 / 1.014 / 1.015 |
| white_ma | 1e-4 / 1e-3 / 1e-2 | 1.44e-2 / 1.45e-2 / 1.47e-2 | 1.2e-2 / 1.2e-2 / 1.1e-2 | 0.976 / 0.975 / 0.975 |

Both environments stay inside the acceptance band up to `delta = 1e-2`: the
tested perturbation directions and magnitudes do not excite a catastrophic
mismatch response -- which is *not* a proof that steady-state mismatch is
never amplified, since a disturbance concentrated in the peak band would be.

Readings:

1. **Both synthetic environments pass C5a and all three C5b modes** at their
   accepted orders.  The white-noise MA needs `n = 40` (not 4): the
   `r* = 3` finite-history summary is nowhere near the recursive order.
2. `rho(A - KC)` is the diagnostic that separates the two stabilities:
   `0.000` for the identity (one-step exact recovery), `0.9914` for the MA
   (near-critical causal inverse, amplification factor `1/(1-rho) ~ 116`).
3. **An earlier C5b failure of the MA environment was a bug in the
   held-out reference generator, not a model defect**: the reference used a
   reversed delay window, which preserves `R_Z(0)` but corrupts every lag
   `>= 1` (53% at lag 1) and was then amplified by the near-critical
   inverse into an apparent 3.6x whiteness failure.  With the orientation
   fixed the same model passes (`nu` autocorrelation 1.0e-2).  This is the
   practical value of the `rho(A - KC)` contract: it tells you in advance
   how sensitive the causal test is, and it is why mode 2 (own
   trajectories, unknown state) must be checked before blaming the model.
4. The data-calibrated surrogate's accepted realization
   (`(p,f) = (256,64)`, `n = 896`) is causally stable but only marginally:
   `rho(A - K C) = 0.9950` (amplification `~200`), while the *rejected*
   orders below it have `rho(A - K C) = 1.09` and `1.13` -- i.e. they pass
   the output-covariance gate at `E_R = 0.71-0.95` and would have been
   rejected anyway, but the contract now rejects them for the right reason.
   Any C5b test on the surrogate must be read against that near-critical
   amplification.
5. The spectral-factorization hypothesis is **refuted** for these models
   (the stabilizing Riccati solution reproduces the same `K, Omega`), and
   the frequency-resolved spectral error of the MA model is <= 1e-3 across
   the whole band (mean 2e-4), so the aggregate `E_R` was not hiding a
   low-power-band mismatch either.

### A3c on the data-calibrated surrogate: order scan, C5, robustness

`results/closure/innovations_surrogate_c5_16x6000.json` and
`innovations_surrogate_scan_400_500.json` (`(p,f) = (256,64)`, oracle
history `p = 512` for C5, 50 channels, `m = 30`).

Local order scan (analytic criteria plus the dual-stability contract):

| n_requested | n_effective | rho(A-KC) | gamma_causal | gamma_nu | E_R | E_pred |
|---|---|---|---|---|---|---|
| 128 | 128 | 0.9991 | 40.3 | 40.0 | 1.7e-1 | 1.3e-1 |
| 384 | 384 | **1.0001** (p=512) / 0.9983 (p=256) | 101.6 | 102.0 | 7.4e-4 | 5.6e-4 |
| 392 | 392 | 0.9983 | 89.5 | 89.9 | 2.1e-4 | 4.3e-4 |
| 400 | 400 | 0.9964 | 78.7 | 79.0 | 1.6e-4 | 4.2e-4 |
| 408 | 408 | 0.9962 | 87.8 | 88.2 | 1.6e-4 | 4.2e-4 |
| 411-413 | 411-413 | 0.9950 | 75.3 | 75.6 | 1.6e-4 | 4.1e-4 |
| >= 414 | capped at 413 | 0.9950 | 75.3 | 75.6 | 1.6e-4 | 4.1e-4 |

* **`n_requested`, `n_effective` and the exact minimal order are three
  different objects** and are now all reported.  The numerical rank of the
  predictor covariance is *threshold-dependent*: 137 / 391 / 413 / 416 at
  relative thresholds 1e-6 / 1e-8 / 1e-10 / 1e-12, with a factor-4.7 drop at
  the 1e-10 cut (spectrum window 409-416: 3.9e-9, 3.9e-9, 1.1e-9, 2.5e-10,
  5.4e-11, 7.7e-12, ...).  There is **no sharp cliff at 413**, so 413 is a
  protocol-dependent numerical rank, not a proven McMillan degree.
* The analytic gate alone would accept **384** (`E_R = 7.4e-4`), but its
  causal inverse is unstable at `(p,f) = (256,64)` with `p = 512`
  (`rho(A - K C) = 1.0001`) and the C5b blow-up confirms it (mode 2/3
  `nu` autocorrelation 249 / 155, `pred8` 10.0 / 6.5).  The dual-stability
  contract is what rejects it, so the **lowest accepted order is 413**.
* High-power C5 at `n = 413` (16 x 6000 frames, oracle history 512):

| quantity | mode1 (known state) | mode2 (own traj.) | mode3 (target traj.) |
|---|---|---|---|
| `Cov(nu, Z_{t-k})` | 1.5e-4 | 1.5e-4 | 1.7e-4 |
| `nu` autocorrelation | 1.4e-2 | 1.4e-2 | 1.5e-2 |
| `Omega` relative error | 1.2e-2 | 1.2e-2 | 1.4e-2 |
| pred 8 / 41 frames | 0.764 / 0.986 | 0.764 / 0.986 | 0.756 / 0.969 |

  with `E_model = 2.3e-4`, `E_sampling = 1.2e-1` (tolerance 1.75; the
  process is strongly autocorrelated, so 16 independent trajectories are
  the statistical unit and 96000 frames are *not* 96000 independent
  samples).  **The surrogate therefore passes C1-C4, the dual-stability
  contract and the high-power C5a/C5b at `n = 413`** -- with the caveats
  that 413 is not a proven minimal order and that the orientation check
  (0.090) and the sampling error are near their floors.
* `pred8 = 0.756 < 1` is admissible and is now documented as such: the
  recursive filter uses a strictly larger information set
  (`oracle_history_frames = 512`, `filter_warmup_frames = 2000`, and the
  filter's state accumulates the whole history), while the finite-past
  oracle at `p = 512` is still slightly above the infinite-past optimum
  (innovation trace 2.95e-4 / 2.82e-4 / 2.77e-4 at `p = 128 / 256 / 512`).
  Equal information sets would make 1 the theoretical floor.
* The stabilizing Riccati repair fails at this conditioning
  (`dare_failed`); the model is already causally stable, so no repair is
  required, but the DARE's numerical failure at this scale is recorded.

### Three state-complexity concepts and the methodology principle

| concept | definition | identity | white_ma | surrogate |
|---|---|---|---|---|
| `r_predictive` | finite-history predictive-summary rank `r*(5%)` | 0 | 0-3 | 8-13 (A3b) |
| `n_generative` | order reproducing the output statistics (C1-C4) | 4 | 40 | 413 |
| `n_causal` | order also passing the causal-innovation contract (C5b) | 4 | 40 | **400** (392 rejected; 411/413 accepted) |

They measure different objects: the white-MA finite-history summary needs
0-3 directions, its generative realization needs 40, and the same 40 passes
the causal contract; for the surrogate the two higher levels coincide at 413
only after the dual-stability contract rejects 384.  The methodology
principle this yields:

```
marginal covariance  =>/=>  directed temporal covariance  =>/=>  validated causal prediction
```

Each arrow means "does not follow from the previous level": `R_Z(0)` is
orientation-blind (the reversed-window bug), and matching `R_Z(k)` does not
imply a stable causal inverse (the surrogate's 384 order).  For a
non-degenerate purely non-deterministic stationary Gaussian process the full
directed covariance sequence *does* determine the canonical innovations
representation up to state coordinates, so the real limitations are the
finite covariance window, the finite-order approximation, numerical
conditioning and the recursive implementation.

### Resolution: the multi-horizon prediction ratio

`tools/audit_prediction_risk_curve.py` computes the analytic finite-past risk
`R_p(tau) = tr Cov(Z_{t+tau} | Z_{t-p+1:t})` from `R_Z` alone
(`results/closure/surrogate_prediction_risk_curve.json`):

| p | R_p(8) | R_p(21) | R_p(41) | ratio to p=512 |
|---|---|---|---|---|
| 128 | 0.04750 | 0.32382 | 0.84304 | 1.055 / 1.028 / 1.003 |
| 256 | 0.04575 | 0.31751 | 0.84107 | 1.017 / 1.008 / 1.001 |
| 384 | 0.04521 | 0.31578 | 0.84059 | 1.005 / 1.002 / 1.000 |
| 512 | 0.04501 | 0.31510 | 0.84040 | 1.000 / 1.000 / 1.000 |

An apparent 24% "better than optimal" prediction ratio at `tau = 8`
(`pred8 = 0.756`) was traced to a **conditioning-set mismatch in the scoring
code**, not to a leak or an indexing error in the predictor:

* the C5b predictor is post-observation, `Zhat_{t+h|t} = C A^{h-1} a_{t+1}`
  (it uses `nu_t`, hence `Z_t`), while the oracle used for scoring
  conditioned on `Z_{t-1..t-p}` (the *pre-observation* set of `a_t`);
* one extra observation is worth `R_p(h-1)/R_p(h) = 0.0348/0.0458 = 0.76` at
  `h = 8` -- exactly the observed ratio, and the model's empirical risk at
  horizon `h` mapped onto `R_p(h-1)` for `h = 8, 9, 10` continuously;
* `finite_past_oracle(..., include_current=True)` now supplies the matching
  post-observation oracle, and the ratios become
  `1.005 / 1.002 / 1.005` (own trajectories) and
  `0.995 / 0.989 / 0.987` (held-out target, `n = 413`), i.e. within ~1.3% of
  the finite-past optimum -- the small deficit is consistent with the
  filter's strictly larger information set, bounded by the same risk curve
  at ~1.7%;
* the time-index convention is now pinned by
  `tests/test_innovations_time_index.py`: state timestamp, the deterministic
  impulse (`A=0.6, C=1, K=0.4`, `a_t=0`, `nu_t=1` -> `0.4 / 0.24 / 0.144`;
  the wrong exponent gives 0.24 at the first forecast), the analytic
  horizon-risk identity
  `Sigma_h = Omega + sum_{j=0}^{h-2} C A^j K Omega K^T (A^j)^T C^T`
  (with `R(0) = 0`, `R(1) = tr Omega`, `R(2) = tr(Omega + C K Omega K^T C^T)`)
  checked empirically to 5% on the model's own trajectories, and
  future-data invariance.

Note: the innovation term of the multi-horizon predictor carries `A^{h-1}`
(not `A^h`) under the convention `a_t = prediction state before Z_t`; an
earlier change to `A^h` was reverted.  The finite-past risk curve also does
not *prove* that the infinite past is only ~1.7% better (near-unit-root
systems can have long convergence tails); the post-observation identity
above is the cheaper and stronger check, and it is now in the test suite.

### Analytic C5b pre-screen and the 410 -> 411 causal threshold

`analytic_innovation_prescreen` writes the recovered innovation as a causal
filter of the observations, `nu_hat_t = sum_{j>=0} L_j Z_{t-j}` with
`L_0 = I`, `L_j = -C F_c^{j-1} K`, so the *target* covariances alone give

```
Cov(nu_hat_t, Z_{t-k}) = sum_{j>=0} L_j R_Z(k - j),
Cov(nu_hat)            = sum_{j,j'} L_j R_Z(j - j') L_{j'}^T,
```

with the impulse response truncated when `||L_J|| <= 1e-3 ||L_0||`
(`results/closure/surrogate_analytic_prescreen.json`).  Because
`rho(F_c) ~ 0.995`, the neglected tail contributes ~0.7 in operator norm, so
these numbers are *upper bounds*; they are still comparable across orders
(similar tails) and they cost no Monte Carlo.

| n | rho(A-KC) | terms | whiteness max | Omega rel.err | gamma_nu | E_R |
|---|---|---|---|---|---|---|
| 384 | 0.9983 | 2373 | 2.4e+1 | 7.3e+2 | 102.0 | 7.4e-4 |
| 392 | 0.9983 | 1916 | 2.1e+1 | 6.7e+2 | 89.9 | 2.1e-4 |
| 400 | 0.9964 | 1044 | 2.8e+1 | 7.6e+2 | 79.0 | 1.6e-4 |
| 404-410 | 0.9962-0.9966 | 1014-1383 | 2.7-2.8e+1 | 8.0-8.3e+2 | 76-94 | 1.6e-4 |
| **411-413** | 0.9950 | **498** | **4.8-5.0e-1** | **2.66** | 75-76 | 1.6e-4 |

There is a **sharp causal threshold between 410 and 411**: the pre-screen
whiteness drops by ~50x and the innovation-covariance error from ~800 to
2.7, while the *output-covariance* error `E_R` is unchanged (1.6e-4) from 400
upwards.  This is the anticipated separation between the order needed to
reproduce the output statistics and the order needed for a well-conditioned
causal innovation filter; the empirical C5b run for 392 / 400 / 411 decides
whether it survives Monte Carlo.  The pre-screen is a screen only, never a
substitute for the held-out reference acceptance.

### Order boundary: the lowest fully accepted order is 400, not 413

High-power C5b (16 x 6000 frames, matched post-observation oracle at
`p = 512`) for the pre-screened candidates
(`results/closure/innovations_surrogate_c5_392_400_411.json`):

| n | rho(A-KC) | mode2 whiteness | mode3 whiteness | Omega (mode3) | pred8 (mode3) | verdict |
|---|---|---|---|---|---|---|
| 392 | **1.0000** | 8.0e+1 | 1.1e+2 | 1.1e+2 | 4.82 | **rejected** |
| **400** | 0.9981 | 1.47e-2 | 1.85e-2 | 2.16e-2 | 0.996 | **accepted** |
| 411 | 0.9973 | 1.39e-2 | 1.47e-2 | 1.37e-2 | 0.995 | accepted |
| 413 | 0.9973 | 1.44e-2 | 1.47e-2 | 1.37e-2 | 0.995 | accepted |

* The lowest order with full acceptance under this protocol is therefore
  **400**, not 413.  `392` is rejected by the *causal-inverse* contract
  (`rho(A - K C) = 1.0000` at the `p = 512` construction, versus 0.9983 at
  `p = 256`), i.e. its rejection flips with the construction window -- the
  protocol sensitivity the dual-stability contract exists to expose.
* The analytic pre-screen predicted a sharp threshold between 410 and 411
  (whiteness 2.7e+1 -> 4.8e-1, `Omega` error 8e+2 -> 2.7).  **That prediction
  did not survive the empirical test**: `n = 400` passes C5b.  The
  pre-screen's impulse response was truncated at `||L_J|| <= 1e-3 ||L_0||`,
  and with `rho(F_c) ~ 0.995` the neglected tail contributes ~0.7 in operator
  norm, so its absolute levels are upper bounds and its apparent threshold
  was a truncation artefact.  It is retained as a cheap screen only.
* The three accepted orders agree to within their Monte Carlo floors
  (whiteness 1.4-1.9e-2, `Omega` 1.4-2.2e-2, pred8 0.995-0.996), so within
  400-413 the causal acceptance is flat; nothing suggests a further sharp
  boundary above 400 that has been tested.
* **Warm-up sensitivity** (`innovations_surrogate_c5_warmup4000.json`):
  doubling the burn-in to 4000 frames leaves `n = 400` accepted
  (whiteness 1.9e-2 / 2.2e-2, pred8 0.992) and leaves `n = 392` rejected
  (1.7e+2 / 1.0e+2), so 392's failure is not an un-forgotten initial
  condition -- consistent with `rho(A - K C) = 1.0000`, under which the
  filter error does not decay at all.

### R1/R2 causal robustness of the accepted realization

`tools/audit_causal_robustness.py` (`results/closure/causal_robustness_400.json`,
order 400, `(p_fit, f_fit) = (256, 64)`, 8 x 4000 frames, burn-in 1000,
input energy `epsilon^2 = 0.01` per sample).  With the model fixed and the
observations perturbed by `Z^delta = Z + delta`, the paired difference of
the recovered innovation is *exactly*

```
Delta nu_t = delta_t - sum_{j>=1} C F_c^{j-1} K delta_{t-j},
H_nu(z)    = I - C (zI - F_c)^{-1} K.
```

Two contracts run first:

* **impulse-response orientation**: with a single non-zero `delta_0 = v`,
  `Delta nu_0 = v` and `Delta nu_j = -C F_c^{j-1} K v`; measured maximum
  absolute error `3.4e-12`;
* **frequency/time consistency**: predicted vs measured gain
  `79.020 / 79.034` (peak), `2.666 / 2.666` (off-peak), relative difference
  `0.000`.  The peak sits at `omega = pi` (the Nyquist boundary, recorded as
  `peak_at_boundary`), so the reported `gamma_nu = 79.0` is a grid-and-
  refinement estimate with the maximum at the search boundary.

Four equal-energy perturbations (R1 gain and R2 prediction damage
`D_h = E||Delta Zhat_{t+h}||^2 / E||Z_{t+h} - Zhat_{t+h}||^2`, targets from
the clean trajectory):

| group | R1 gain | Omega-whitened gain | D_8 | D_21 | D_41 |
|---|---|---|---|---|---|
| peak-aligned (omega*, v*) | **79.03** (= gamma_nu 79.02) | 2.0e+4 | 1.3e+4 | 5.8e+3 | 7.9e+2 |
| peak frequency, random direction | 18.07 | 5.1e+3 | 8.5e+2 | 4.6e+2 | 8.7e+1 |
| off-peak (omega*+pi/2) | **2.67** (= sigma_max there) | 5.0e+2 | 3.2e+1 | 6.4 | 6.9e-1 |
| broadband | 6.23 | 1.6e+3 | 1.4e+2 | 5.3e+1 | 1.1e+1 |

Readings:

1. **R1 is exact**: the measured gain matches `sigma_max(H_nu(e^{i w}))` to
   three decimals for both narrowband groups, so the frequency-response
   prediction, the perturbation construction and the filter implementation
   are mutually consistent.
2. **The sensitivity is strongly frequency- and direction-selective**: 30x
   between the peak band and the off-peak band, and 4.4x between the optimal
   and a random direction *at the same peak frequency*.
3. **R2 shows the damage is horizon-dependent**: the peak-aligned
   perturbation inflates the 8-frame prediction change by a factor 1.3e+4
   relative to the clean prediction error, but only 7.9e+2 at 41 frames --
   i.e. this band acts on fast state correction far more than on slow
   prediction.  The ordering of the four groups is identical at all three
   horizons.
4. **Caveat on the whitened gain**: whitening the innovation by `Omega`
   raises the peak gain from 79 to 2.0e+4, so the worst-case direction is
   largely a small-`Omega`-scale direction; robustness statements that matter
   for a downstream observer should be quoted in whitened units as well.
5. Parameter mismatch in `(F, Q)` or in the projection is a **third**
   perturbation mechanism and is not described by the additive `gamma_nu`;
   it remains a separate sensitivity experiment (`c5-mismatch` sweeps).

## Real A3: predictive states on real data (sample 1, train-only)

`tools/audit_real_a3.py` (`results/closure/real_a3_sample1.json`).  Protocol:
the TDE-RICA basis is fitted on the **training prefix only** (2814 frames,
50 shared channels, 14 components); models are fitted on the train frames
and scored on the held-out calibration+test frames (3099); past window 32
frames; horizons 8 / 21 / 41 frames (2 / 5 / 10 s).

**Null comparability audit (required before any mechanism claim).**  The
"projection null" (data-calibrated Gaussian null: VAR(1) on the raw calcium
+ train projector) can be scored two ways, and they answer different
questions:

* `null_analytic_risk` -- the null's own analytic conditional risk on *its
  own* process (this is what an earlier table reported);
* `null_oracle_on_real` -- the *same* null regression applied to the real
  held-out occurrence (the only variant comparable with the empirical
  risks on the same target).

| h | real current | real history | null oracle on real | null analytic (own process) | G_real | G_null | dG |
|---|---|---|---|---|---|---|---|
| 8 | 0.04208 | 0.01927 | 0.30515 | 0.04165 | 0.542 | 0.685 | **-0.143** |
| 21 | 0.04934 | 0.03298 | 0.73190 | 0.31951 | 0.331 | 0.406 | **-0.075** |
| 41 | 0.06035 | 0.05187 | 0.40660 | 0.83654 | 0.140 | 0.094 | **+0.047** |

Readings (correcting an earlier claim):

1. **The history gain is real but not larger than the projection null's**:
   `G_real = 0.54 / 0.33 / 0.14` versus `G_null = 0.69 / 0.41 / 0.09`, i.e.
   `dG = -0.14 / -0.07 / +0.05`.  The projection-induced-memory mechanism
   already accounts for a history gain of this size, so the data does **not**
   require additional biological memory beyond the projection null at these
   horizons.  The earlier statement that the real gain "far exceeds" the null
   was based on the *incomparable* variant and is withdrawn.
2. **The absolute levels are not comparable**: `tr R_Z(0)` is 1.4319 for the
   null, 0.2181 for the real train segment and 0.0698 for the real held-out
   segment, i.e. the null's output variance is 6.6x / 20x larger.  The null's
   large long-horizon risks (0.32 / 0.84) are therefore mostly a *variance
   scale* effect, not evidence about the mechanism.  The analytic sanity
   bound `0 <= R_null(h) <= tr R_Z(0)` holds at every horizon.
3. **Train/held-out variance shift**: the real held-out variance is 3x
   smaller than the train variance (0.0698 vs 0.2181), so every absolute
   risk comparison on this recording should be read as a *relative* gain
   within the held-out segment.
4. **The covariance-driven recursive state cannot be built from the raw
   train covariance**: `rho(A) = 1.63 - 2.45` at every tested order (4-64)
   and every relative ridge (1e-12 - 1e-2), while the same construction on
   exact analytic covariances gave 0.46 - 0.80.  The recursive-state row of
   the comparison is **open**; the next step is the finite-sample control
   (run the same empirical estimator on null-generated 2814-frame
   trajectories) and then a stable VAR(p) baseline, not more orders.

### Level 2: finite-sample Gaussian realization audit and the null variance mismatch

`tools/audit_finite_sample_realization.py`
(`results/closure/finite_sample_realization_audit.json`).  Level 1 (exact
analytic covariance) gave `rho(A) = 0.46-0.80`; Level 3 (real empirical
covariance) gave 1.63-2.45.  Level 2 generates independent Gaussian-null
trajectories of the *same* length as the real training segment (2814
frames), pushed through the *same* estimator, Hankel window and realization
constructor:

| construction | order | jitter | P(rho > 1) | rho median | rho max |
|---|---|---|---|---|---|
| per-lag block-Toeplitz | 4-64 | 1e-9 / 1e-6 | **0.000** | 0.999-1.000 | 1.000 |
| Gram (history window) | 4 | 1e-9 / 1e-6 | 1.000 | 1.05 | 1.13-1.15 |
| Gram | 16 | | 1.000 | 1.21 | 1.39 |
| Gram | 32 | | 1.000 | 1.53 | 2.31 |
| Gram | 64 | | 1.000 | 3.95 | 7.10 |

Readings:

1. **Finite sampling alone pushes the per-lag construction to the stability
   boundary** (`rho = 0.999-1.000` at 2814 frames, versus 0.46-0.80 with
   exact covariances), but it does **not** reproduce the real-data failure
   (1.63-2.45).  So the real failure is not explained by sample length
   alone: the real empirical covariance differs structurally from this
   Gaussian null.
2. The **Gram (PSD) construction is worse**, not better: its history
   covariance is PSD by construction, but the shifted cross blocks still
   come from the per-lag estimates, so the assembled system is inconsistent
   and the realization is unstable at every order.  PSD-ness of one block
   does not by itself make the shift realization stable.

**Null variance mismatch (why the null is not a matched statistical null):**

| quantity | value |
|---|---|
| raw calcium train trace-variance | 65.43 |
| fitted VAR(1) stationary trace-variance (full) | 49.66 |
| fitted VAR(1) noise trace-variance (shared) | 9.76 |
| analytic projected variance of the null, `tr R_Z^null(0)` | **2.037** |
| real training projected variance, `tr R_Z(0)` | **0.218** |
| VAR(1) spectral radius (full / shared) | 0.9954 / 0.9962 |

The raw variance is reproduced to 24%, but the **projection step** is not:
the null retains 4.1% of the raw variance while the real data retains 0.33%
-- a 12x difference in the projected/raw ratio, driven by the fitted VAR's
near-unit-root correlation being summed over the 30-frame delay window.  The
null therefore has a different marginal variance *and* a different temporal
distribution from the real occurrence, so it cannot serve as a matched
biological null; it remains a valid *constructive* counterexample for
projection-induced memory.

Resulting paper wording: *real neural occurrences exhibit substantial
history-dependent predictability, but the present Gaussian projection null
does not establish predictive memory beyond projection-induced effects;
differences in marginal variance and temporal distribution limit mechanistic
attribution.*

### Projection-convention audit (Real A3 prerequisite)

Three checks, run before any Real A3 absolute number is quoted:

1. **The training basis defines the window orientation.**  TDE-RICA's
   `delayembed` builds `out[:, p, :] = tcrs[p : T - dim_embed + p + 1]`,
   i.e. the window row at ``t`` is ``[x_t, x_{t+1}, ..., x_{t+m-1}]``
   (**forward**), so the fitted block ``P_p`` pairs with ``x_{t+p}``.  The
   real-data projection helpers in `audit_real_a3.py`,
   `audit_real_var_state.py` and `audit_finite_sample_realization.py` used a
   **reversed** window (`[:, ::-1]`) and therefore do not match the training
   basis; they must be switched to the forward window before the affected
   numbers are re-accepted.
2. **The empirical projection identity holds exactly.**  With the actual
   window matrix ``W`` and the same centering,
   ``tr(B Cov(W) B^T) = tr Cov(W B)`` to ``1.3e-16`` (forward) and ``2.6e-16``
   (reversed).  The earlier 10x conflict between the analytic decomposition
   (2.178) and the directly measured ``tr R_Z(0)`` (0.218) is therefore a
   bug in the *Toeplitz-based decomposition code* (`empirical_projection_split`
   in `audit_real_var_state.py`), **not** a projection-convention problem.
   The claim that "95% of the real projected variance comes from
   cross-time terms" is suspended until that code is fixed.
3. **P2 split into two contracts (as recommended).**
   *P2_exact_gram* -- with the *same* window matrix, sample range and
   centering, ``V_block = sum_{a,b} tr(P_a^T G_ab P_b)`` equals the direct
   ``tr Cov(W P)`` to ``1.25e-16`` (Check B), and the design matrix equals the
   production projection elementwise (Check A, 0.0).  The exact algebraic
   identity therefore holds; my earlier 9.6x was an artifact of using
   *different* sample ranges and centerings per delay pair.
   *P2_stationary_toeplitz* -- replacing the window Gram blocks with per-lag
   estimates ``R_X(a-b)`` (Check C) adds ``Delta_total = +2.141`` (9.67x of
   ``V_direct = 0.2215``), spread over *all* short and medium lags (largest
   at |a-b| = 1-8, ~0.16 each, decaying to ~0.001 at 29; Gram symmetry error
   0.0).  Matching the centering (window-level instead of global) removes
   ~83% of it (residual 1.70x), so the mismatch is dominated by the
   *centering/sample-range convention* of the per-lag estimator, with a
   residual attributable to the stationary approximation itself.  The fix is
   to define the Toeplitz estimator consistently and then treat the remainder
   as a statistical (not algebraic) difference.

4. **The P2 identity implementation is verified on a minimal synthetic case**
   (`m=3, N=2, K=4`, random projector: relative difference 1.4e-3, the
   residual being the per-slice centering) but **fails on the real projector**
   (delay-major block partition reconstructs 2.36 against a directly measured
   0.2215, i.e. ~9.6x).  Source inspection confirms the projector is
   delay-major by construction (`shared_basis_projection` builds
   `selected.transpose(1, 2, 0).reshape(-1, K)`, so the row index is
   `delay * n_shared + channel`), so the remaining suspects are the raw
   matrix fed to the reconstruction (channel subset/order) or the projector's
   own construction, not the layout.  Until this is closed, neither the 10x
   decomposition conflict nor the 13% oracle mismatch can be attributed, and
   the Real A3 absolute numbers stay provisional.  The decisive next step is
   a minimal real-data reproduction that rebuilds the design matrix exactly as
   `shared_basis_projection` does and checks it against the fitted projector
   elementwise (P1's true numeric form).
4. **The analytic null does not yet match a forward-window simulation**: 13%
   systematic mismatch in ``R_Z(k)`` for ``k = 0..12`` (the reversed-window
   simulation is 105% off, so the analytic side is closer to the forward
   convention but not exact).  Absolute null numbers (2.037, 1.43, the 9.5x
   retention ratio) must not be quoted until this is resolved; the null's
   *relative* role in ``G_null`` / ``Delta G`` is also affected.

Status of the Real A3 / VAR results: they are valid **under the current
(reversed-window) occurrence definition** and are reported as such; after the
orientation fix they must be re-verified rather than re-derived by
assumption.  The planned order is: (i) fix the projection orientation and the
decomposition code, (ii) re-run the VAR(16) comparison on the corrected
occurrence, (iii) only then run structure-aware subspace identification.

## Scope and checks

```text
data/species_dataset.py                    Preserve ID/value alignment when unknown channels are dropped
diagnostics/spectral_closure_audit.py      NumPy finite-lag and history diagnostics
diagnostics/toyoshima_transfer.py          Raw-time splits, physical lags, conditional NLL, and support diagnostics
diagnostics/closure_model_ladder.py        Conditional-transition ladder: M0-M4, Q0/QH/QS/QHS, causal filter, GPB1
tools/audit_tderica_closure.py              Occurrence, calcium, and manifest-backed ladder CLI
tools/audit_toyoshima_transfer.py           Pairwise reference/train-only 2×2 comparison
tools/audit_toyoshima_subject_matrix.py     Subject-grouped reference/target-held-out matrix
tools/audit_closure_model_ladder.py         Within-recording ladder CLI (ridge selection, NLL + MSE gains)
tools/audit_projection_memory_null.py       VAR(1) projection-memory null with TDE-RICA width sweep
tools/analytic_projection_oracle.py        Analytic Gaussian VAR(1) x TDE-RICA oracle (R_Z, Markov
                                           defect, lumpability, oracle gains, retention,
                                           innovation spectrum, A3a/A3b history oracles)
tests/test_component_forecast.py            Regression for named-channel alignment
tests/test_spectral_closure_audit.py        Synthetic closure controls and input checks
tests/test_spectral_closure_adapter.py      Manifest, mask, shared-projection contract
tests/test_toyoshima_transfer.py            Raw split, lag/input, pooling, conditional-NLL contracts
tests/test_closure_model_ladder.py          Ladder causality, mixture/history/mode contracts, shared-test-set digest
docs/spectral_diffusion_closure_integration.md
```

```bash
PYTHONPYCACHEPREFIX=/tmp/toyoshima_pycache OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./.venv/bin/python -m pytest -q \
  tests/test_toyoshima_transfer.py \
  tests/test_spectral_closure_audit.py \
  tests/test_spectral_closure_adapter.py \
  tests/test_component_forecast.py \
  tests/test_closure_model_ladder.py
```

## Blocker B: Toyoshima G3 generation benchmark

The G3 benchmark is a **B-G** test: it asks whether a directly fitted
stochastic generator reproduces held-out latent-state distributions and
free-run statistics. It does not establish projected Markov closure (B-P),
causal/online state recoverability (B-C), or robustness to distribution shift
(B-D). In particular, exactness of a linear OU generator does not imply that
its delay-projected process is Markov. C5 below measures a covariance
decomposition, not closure or causality.

### Benchmarks and score boundaries

`tools/train_toyoshima_spectral_kda.py --mode fit` fits two benchmarks to the
frozen 14-dimensional projected occurrence:

- `finite_h`: separate kernels at 2, 5, and 10 seconds. The finite-h ladder
  includes the affine Gaussian, OU-KDA, nonlinear state-dependent-diffusion
  KDA, and history-conditioned diagnostic families, plus the non-diagonal-A
  linear Gaussian control.
- `shared_generator`: one generator per seed and model, fitted jointly across
  2/5/10 seconds and integrated unchanged at each evaluation horizon. It
  includes OU-KDA, nonlinear KDA, and the non-diagonal-A linear Gaussian
  control. M3 is finite-h only: its history coordinate does not have the same
  physical meaning across horizons.

`tools/eval_toyoshima_spectral_kda.py` loads frozen checkpoints and the frozen
protocol; it does not refit the projection. Test predictive fidelity,
calibration, and free-run scores use the test split only. Calibration fits
are frozen on the calibration split. Reports retain model/horizon/animal
separately; do not collapse them into a composite score. Overlapping delay
windows are not independent replicates: uncertainty is aggregated by
animal/trial blocks.

### Distinct deferred gates

- **C1 (B-C, online adaptation)** is separate from free-run generation.
  Before claiming stable observation-driven recovery, report
  `rho(A)`, `rho(A-KC)`, causal and innovation-channel gains, and held-out
  innovation whiteness/calibration. `K` is the observation-update gain;
  a KDA transition delta is not an innovations gain. None of these quantities
  is implied by a G3 free-run score.
  The scoped SSI q48 example has `rho(A-KC)=1.0079` and observation-update
  identity residual `2.2e-16`; its `V^2/U^2 ≈ 128` applies only to those
  covariances, lag, and split. The identity residual does not establish
  stability or generalize the ratio.
- **C2 (linear prediction reference)** compares analytical post-observation
  risk with independent empirical prediction risk at horizons 1, 8, 21, and
  41, and reports the finite-past oracle gap. Nonlinear KDA uses conditional
  Monte Carlo, not a linear-Gaussian risk formula.
- **C4 (state dimension)** distinguishes predictive order
  `r_predictive*`, generative realization order `n_generative`, and causally
  recoverable order `n_causal`. Current G3 does not estimate these orders;
  neither `r_predictive*` nor a surrogate realization degree identifies KDA
  memory dimension.

### C3 Gaussian covariance controls

C3 separates three references. **L0** is the analytic stationary Gaussian
VAR(1)/OU covariance, pushed through the frozen delay projection; its scope is
the fitted first-order Gaussian null, not a biological generative model.
**L1** repeats independent finite-sample Gaussian simulations matched to the
projected series lengths, sampling clock, split sizes, controls, trial
intervals, frozen projection, and fit/calibration procedure; it reports
covariance-error intervals. Simulations use the common fully observed channel
set used by the frozen pair projection; they do not fabricate split-specific
missingness. For the test split, L1 reads frozen stimulus/trial metadata only;
it never loads observed test outcomes. **L2** is the actual Toyoshima data.
The previous `finite_sample_realization_audit.json` is not matched L1
evidence.

The analytic projection calculation uses the forward, delay-major window
layout of `project_delay_windows`. Its block-covariance identity is tested
against an independently assembled finite-lag oracle. This synthetic algebra
check does not retroactively validate the older Real A3 Toeplitz/null
decomposition: the centering/sample-range mismatch and the reported
forward-window null mismatch in the earlier audit remain unresolved.

### C5 covariance drift decomposition

For each test animal, test-trial interval position, and lag, compare the
generated covariance `R_gen`, frozen training covariance `R_train`, and
test covariance `R_test` using

```text
U = R_gen - R_train
V = R_train - R_test
R_gen - R_test = U + V
||R_gen - R_test||_F^2
  = ||U||_F^2 + ||V||_F^2 + 2 <U, V>_F
```

Reports preserve the covariance matrices, `U`, `V`, the cross term, and the
identity residual. Each projected occurrence is assigned to the raw interval
containing its TDE right-edge timestamp. Its historical 300-frame window and
observed initial history may include past frames from an earlier interval;
free-run targets and covariance-pair endpoints remain within one interval.
Pair counts are explicit; lags without within-interval pairs remain unscored.
The free-run report records requested and actual rollout lengths, and lists
interval blocks too short for that common rollout in `excluded_trial_blocks`.
The loaded data expose interval positions but not native trial IDs or
condition labels; reports mark condition unavailable and do not invent
assignments. This is distributional drift evidence, not causal recovery.

### Provenance and execution

`prepare-only` validates the G3.0 gate and writes `protocol.json`,
`data_provenance.json`, and `basis_provenance.json` before fitting. The
protocol records the frozen projection, split and trial intervals, model
families, benchmark definitions, claim boundaries, and C3/C5 contracts.
Upstream calcium preprocessing is not independently verified by these
artifacts.

Run each stage in a single process with BLAS threads capped:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
./.venv/bin/python tools/train_toyoshima_spectral_kda.py \
  --mode prepare-only --output-dir results/blocker_b/g3
./.venv/bin/python tools/train_toyoshima_spectral_kda.py \
  --mode fit --output-dir results/blocker_b/g3
./.venv/bin/python tools/eval_toyoshima_spectral_kda.py \
  --protocol results/blocker_b/g3/protocol.json
```

The completed cohort run passed the G3.0 gate with protocol SHA-256
`d98441378ffa7b34e82ad4526a356a1569ff8d9045775451593a0428085aaf4a`:
two animals, three seeds, 2/5/10-second horizons, and 108 fitted checkpoints.
Evaluation wrote all three reports, 144 scale-audit entries, and reported
`loaded_train_or_calibration_arrays: false`. C3 L1 scored 12 independent
replicates and did not load observed test outcomes. All 144 free-run records
were scored; common rollout lengths were 10, 6, and 2 steps at 2, 5, and 10
seconds. Across these records, 2,256 trial-block trajectories were scored and
624 too-short interval blocks were explicitly excluded. C5 aggregates scored
for both benchmarks at lag steps 0–10, 0–6, and 0–2 for 2, 5, and 10 seconds;
longer lags have no within-interval support and remain unscored.

The fit stage writes per-model checkpoints; evaluation writes
`per_subject_metrics.json`, `scale_audit.json`, and `aggregate_report.json`.
Each stage refuses to overwrite its expected existing artifacts unless
`--overwrite` is passed; use that option only for intentional replacement.
The G3 pipeline is single-process and does not require DeepSpeed; preserve the
separate DeepSpeed restore gate for G4.

## N2-0: H3a finite-circulant Gaussian prediction oracle

N2-0 computes exact linear-Gaussian prediction risks from the frozen H3a
empirical spectrum and the frozen matrix applied under the legacy channel-major
E1 window convention. It adds no Monte Carlo, VAR, rSLDS, or KDA fit. The
accepted projector and spectrum were reconstructed deterministically from the
original training prefix because their numeric arrays were not archived; both
reconstructed arrays matched their accepted SHA-256 identities before use:

- Projector bytes: `0f7f93dfe191fd9b04d4a1601abd57a52d4c380183e5dfccb036e98eadcd7694`.
- Spectrum: `5912ae930c18e9e2e5ca7a98cc3f8755ecceb7fb78a8003a8a782ad027e109d8`.

The contract is `N=6000`, 50 raw channels, width `L=30`, `D=14`, occurrence
history offsets `q=0…32`, and horizons `h={8,21,30,41}`. The frozen matrix's
TDE-RICA fit/project rows are delay-major; all values in the original N2-0
archive instead use the legacy channel-major E1 application. For that legacy
map, `P_a = projector[a::30, :].T` and
`Z_t = sum_a P_a X_{t-29+a}`. For `h<30`, the known part uses taps
`a=0…29-h` and `Y_{t,h}=Z_{t+h}-K_{t,h}`; for `h>=30`, `K=0`. The finite
circular lag covariance is evaluated only on `[-102,102]`, using
`Gamma_X(l)=N^-1 sum_k Q_k exp(+i 2 pi k l/N)`.

The synthesizer's interior second moments are `S_k + 1e-12 I`; its real-part
conversion at DC and Nyquist makes those endpoint moments
`0.5 Re(S_k + 1e-12 I)`. Consequently, the effective
`tr Gamma_Z(0)=0.22115059400233505`, while the archived G13 nominal
full-endpoint contraction is `0.22115088038122097` (difference
`-2.863788859e-7`). Risks below use the effective synthesizer covariance,
not the nominal G13 endpoint convention.

H3a trajectories are zero-mean: the spectrum uses the demeaned training
prefix and the synthesizer does not add the empirical channel mean. The
previous report wording that a “fixed mean affects intercepts only” was
incorrect and has been corrected; the covariance-risk values are unchanged.

For the legacy channel-major map, let `R0=tr Cov(Y_h | Z_t)` and
`R32=tr Cov(Y_h | Z_t,…,Z_{t-32})`; `Delta=R0-R32`, `G=Delta/R0`, with
primary rank cutoff `rtol=1e-10`:

| h | R0 | R32 | Delta | G | Raw-history risk |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0089568234 | 0.0051520365 | 0.0038047868 | 0.4247919920 | 0.0021622498 |
| 21 | 0.0346806982 | 0.0215073552 | 0.0131733430 | 0.3798465329 | 0.0090694656 |
| 30 | 0.0678219863 | 0.0422295936 | 0.0255923927 | 0.3773465522 | 0.0168011629 |
| 41 | 0.0891099213 | 0.0608562109 | 0.0282537104 | 0.3170658213 | 0.0234787994 |

Raw-history risk conditions on all 30 frames `X_{t-29:t}`. The
multi-horizon target stacks `[Y_8;Y_21;Y_30;Y_41]`; its 56 predictive-summary
eigenvalues are archived in descending order for both the summed and
per-horizon-mean losses. The summed gain is `0.0708242326`, the horizon-mean
gain is `0.0177060581`, and `r_epsilon` is `7`, `13`, and `30` for
`epsilon=0.10`, `0.05`, and `0.01`. The leading five horizon-mean eigenvalues
are `0.0111262710`, `0.0023224245`, `0.0009553375`, `0.0005141063`, and
`0.0004738106`. This is a finite-horizon linear predictive-summary rank, not
an autonomous state-space realization order.

All primary validation gates passed for the legacy applied map: projection
residual `2.44e-15`; maximum `Z=K+Y` residual `2.61e-15`; lag-transpose
residual `6.66e-16`; primary direct-vs-FWL gain error at most `1.29e-10`; and
single-/multi-horizon joint covariance PSD and pseudoinverse column-space
checks passed. These gates validate internal algebra for the applied map, not
its equality to the delay-major TDE-RICA fit/project convention. The IID-white
control has exactly zero future-only gain at all four horizons. Full future
windows at `h=30,41` match `Gamma_Z(0)`.

Rank-cutoff sensitivity is recorded in the JSON. `rtol=1e-10` and `1e-12`
produce the same primary risks and retain rank 462 for `Sigma_FF`.
`rtol=1e-8` truncates that rank to 428; risks remain ordered, but its
independently truncated Schur/FWL gains differ from direct risk differences
by up to `2.10e-4`. The reported oracle therefore uses `rtol=1e-10`.

Run:

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
./.venv/bin/python tools/n2_0_gaussian_prediction_oracle.py \
  --data-root "/Users/yanlu/Google Drive/マイドライブ/data_ladder/c_elegans_unified" \
  --sample-id toyoshima_salt__1 --width 30 --history 32 --seed 42 \
  --rica-max-iter 2000 --outdir results/closure/n2
```

The full numerical report, validation residuals, pseudoinverse sensitivity,
provenance, and eigenvalues are in
`results/closure/n2/n2_0_h3a_gaussian_prediction_oracle.json`.
`results/closure/n2/n2_0_h3a_gaussian_prediction_oracle_arrays.npz` stores
the `[-102,102]` lag covariance blocks, legacy channel-major application taps,
horizon risks, and predictive eigenvalues. H3b artifacts retain their original
values; both H3a/H3b Monte Carlo values are scoped to the same legacy map.

### N2-0 supplementary audit (read-only)

`tools/audit_n2_0_supplementary.py` audits the existing H3a spectrum and N2-0
NPZ/JSON for that same legacy map; it generates no trajectories and does not refit the projector.
The empirical spectrum is rank 1 at all 3,001 rFFT bins at relative cutoffs
`1e-8`, `1e-10`, and `1e-12` (maximum second/top eigenvalue ratio
`8.8e-16`). The effective generator spectrum, including its prescribed
`1e-12 I` jitter and realified endpoints, is rank 1 at 3,000 bins and rank 50
at one jitter-dominated bin; this does not indicate 50 material spectral modes.

The predictive ranks `r_epsilon={7,13,30}` are unchanged across all three
pseudoinverse cutoffs. For each of those ranks, the target- and history-side
predictive subspaces differ by at most `3.1e-6` degrees of principal angle.
However, `rank(Sigma_FF)` is 428 at `rtol=1e-8` versus 462 at
`rtol=1e-10` and `1e-12`; at `1e-8`, the multi-horizon direct gain
(`0.0702663268`) differs from the predictive-eigenvalue sum
(`0.0708242326`) by `5.58e-4`. At `1e-10` and `1e-12`, the direct/eigenvalue
difference is `3.28e-10`. Keep `rtol=1e-10` as primary.

Recalculation from the archived lag blocks and legacy projector taps reproduces
all NPZ and JSON risk and predictive-eigenvalue arrays exactly (maximum
absolute error `0.0`). This establishes reproducibility for the legacy
channel-major applied map only; it does not test canonical TDE-RICA row-order
fidelity. Full checks are in
`results/closure/n2/n2_0_supplementary_audit.json`.

### N2-0b: history-only conditioning from the archived covariance

`tools/audit_n2_0b_history_only_gaussian_oracle.py` uses only the existing
N2-0 lag covariance and channel-major application taps. It adds
`R_H=tr Cov(Y_h | Z_{t-1},…,Z_{t-32})` alongside
`R_C=tr Cov(Y_h | Z_t)` and `R_CH=tr Cov(Y_h | Z_t,…,Z_{t-32})`. All values
remain for the legacy applied map, with `rtol=1e-10`; no sampling, refit, or
spectrum estimate is used.

| h | R_C | R_H | R_CH | E1-compatible `R_C-R_H` | nested `R_C-R_CH` | `R_H-R_CH` |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.0089568234 | 0.0055713521 | 0.0051520365 | 0.0033854713 | 0.0038047868 | 0.0004193156 |
| 21 | 0.0346806982 | 0.0228443413 | 0.0215073552 | 0.0118363569 | 0.0131733430 | 0.0013369861 |
| 30 | 0.0678219863 | 0.0445570525 | 0.0422295936 | 0.0232649339 | 0.0255923927 | 0.0023274588 |
| 41 | 0.0891099213 | 0.0627737299 | 0.0608562109 | 0.0263361914 | 0.0282537104 | 0.0019175190 |

For every horizon, `R_C-R_H = (R_C-R_CH) - (R_H-R_CH)` held with zero
floating-point residual; both nested increments were nonnegative. `R_C` and
`R_CH` reproduce N2-0's `R0` and `R32` exactly. N2-0's original nested gain
therefore is not the E1-compatible gain: the conditioning sets differ. N2-1's
finite-sample E1 statistic remains current-only `{Z_t}` versus history-only
`{Z_{t-1},…,Z_{t-32}}` and is unchanged. Full diagnostics are in
`results/closure/n2/n2_0b_history_only_gaussian_oracle.json`.

### H4-P0: confirmed row-order mismatch in the 50×30 control

`tools/audit_h4_p0_projection_identity.py` performs only a deterministic audit
of the single-sample, train-only 50-neuron, 30-frame fit. TDE-RICA's
`delayembed` forms forward windows `E[t,p,n]=X[t+p,n]`; its C-order reshape
flattens `(delay,channel)` delay-major for this `S=1` case. The current E1,
H2, and H3 applications flatten `(channel,delay)` channel-major without the
row permutation. This is a confirmed map mismatch, not an unresolved layout.

The exact reconstructed training input has shape `2814×1500` and SHA-256
`c396239cee676da6c36fe6669f8d365c3b92c56f421fdf35aad8e29215bf44ea`.
The original optimizer occurrences were discarded and are absent from the
archives; the audit does not refit or claim to recover them. `W_D B` versus
`W_C B_C` closes to `6.0e-15` train and `2.9e-15` test, but applying the
unpermuted matrix produces materially different outputs. The frozen
delay-major versus legacy channel-major covariance traces are `2.3522168765`
versus `0.2211505940`; E4 `D` is `-0.2921080118` versus the archived legacy
`0.5628503588`. Existing N2-0/H3a/H3b risk, rank, and Monte Carlo values
remain preserved as legacy-map controls; canonical interpretation is withheld.
Full diagnostics are in
`results/closure/h4/h4_p0_projection_identity.json`.

The original 300-frame MAT basis is the primary Toyoshima/gKDR-GMM
paper-alignment reference, not the separate 50×30 train-only RICA control.
The source file is
`../test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat`
(SHA-256 `afedb959a31aaeb1884efb2b9db77c65d745d43ebcd2666e82615887dbaac8ec`;
Drive view:
https://drive.google.com/file/d/16_shVWCL3t54-Z7_9Nf5Zy1dTxHAWVhd/view).
Its inventoried arrays are `coeffEmbed2` `(14,300,177)`, `compEmbed2`
`(5701,24,14)`, `tcrsN3` `(6000,177,24)`, and `strNamesOrdered` `(177,1)`
cell; the unrelated raw-file variables are structs and are excluded from the
selective load. The identity audit uses the upstream TDE-RICA
`delayembed`/least-squares `project` semantics; no basis refit or Monte Carlo
is authorized. H4 refits remain HOLD until any future optimizer log records
`success`, `status`, `message`, `nit`, final objective, gradient norm, random
seed, and input matrix SHA-256.

### Original-basis deterministic real-data audit

`tools/audit_original_tderica_mat_basis.py` selectively loaded the reviewed MAT
arrays and reconstructed the forward-window least-squares projections. Its
`delayembed`/`project` cross-checks agree with the FFT/Gram calculation to at
most `2.5e-15`; `coeffEmbed2` has full rank on the current sample's ordered
50-neuron subset (rank 14, basis condition `3.108`). The subset uses identical
ordered channels in raw `X`, coefficients, Gram matrix, and projection taps.

The current `toyoshima_salt__1` has the same 50 ordered names, 6,000 frames,
and 4.12147 Hz as its closest MAT candidate (sample index 21, `idxAnimal=1`),
but raw identity is not exact: relative Frobenius difference `1.6433e-5`,
RMSE `1.6431e-5`, maximum absolute difference `4.946e-4`. The archived
`compEmbed2` comparison is reported without forcing equality: the candidate
sample's full-basis relative Frobenius residual is `2.9891e-4`; the all-sample
global residual is `0.11283` across 1,596,280 finite pairs. Do not claim exact
raw-cohort identity or transfer these local metrics to exact MAT data.

Coordinate alignment is not established: the current manifest has no source
frame-index base or recording ID, and the MAT arrays contain no stimulus or
timestamps. The local sample has 48 valid contiguous event intervals and the
same frame count/rate as its closest MAT candidate; those facts do not establish
stimulus/time identity.

Potential subject overlap remains unresolved: the local source sample ID is
`1`, and the closest MAT candidate has `idxAnimal=1`; the raw recording match
is not exact. Do not treat the comparison as subject-disjoint or independent-
cohort validation.

The local width-300 E1 uses train `[0,2843)`, reserved calibration
`[2843,3585)`, test `[3585,6000)`, ridge `1e-6`, no intercept, 2,471 common
training rows, and 1,993 common test origins. It preserves the existing
current-only `{Z_t}` versus history-only `{Z_{t-1},…,Z_{t-32}}` scoring and
future-only target definition; no bootstrap was run.

| h | `R_current` | `R_history32` | relative gain |
|---:|---:|---:|---:|
| 8 | 0.0003028710 | 0.0001391893 | 0.540434 |
| 21 | 0.0021705324 | 0.0012969661 | 0.402466 |
| 30 | 0.0045419516 | 0.0032604149 | 0.282156 |
| 41 | 0.0086538482 | 0.0072498025 | 0.162245 |

The exact Gaussian oracle uses a deterministic raw training-prefix
periodogram in an H3a-style finite-circulant zero-mean model; it runs no
trajectory generation, bootstrap, or Monte Carlo. Conditioning sets are
`R_C={Z_t}`, `R_H={Z_{t-1},…,Z_{t-32}}`, and
`R_CH={Z_t,Z_{t-1},…,Z_{t-32}}`.

| h | `R_C` | `R_H` | `R_CH` |
|---:|---:|---:|---:|
| 8 | 0.0001247633 | 0.0000341539 | 0.0000307500 |
| 21 | 0.0008146977 | 0.0002435161 | 0.0002261332 |
| 30 | 0.0016129915 | 0.0005285690 | 0.0004983442 |
| 41 | 0.0028747598 | 0.0010284306 | 0.0009816796 |

These risks are exact conditional-covariance calculations under that estimated
Gaussian model, not empirical trajectory risks or the legacy 50×30 H3a
spectrum. Original-basis E4 occurrence support is unavailable under the
frozen definition: all stimulus trials are at most 124 frames, shorter than
the 300-frame embedding, leaving zero within-trial occurrences. The E4 window
and cycle definitions were not changed. Full diagnostics:
`results/closure/toyoshima_original_basis_identity.json` and
`results/closure/toyoshima_original_basis_real_metrics.json`.
N2-1 sampling, canonical Monte Carlo, H4 refits/H4-1/H4-2, and real
assimilation remain HOLD.



### N2-1: legacy 50×30 H3a Gaussian protocol (HOLD)

`results/closure/n2/n2_1_e1_protocol.json` records the legacy 50×30
channel-major N2-1 protocol only. It chooses neither Monte Carlo `B` nor
acceptance criteria, and generates no Gaussian trajectories or bootstrap
draws. Its H3a finite-circulant Gaussian and frozen projector describe that
specific applied-map control; they are not the original 300-frame MAT basis.
N2-1 sampling, canonical Monte Carlo, real assimilation, H4 refits, H4-1, and
H4-2 remain HOLD. Completing the original-basis source and projection audit
does not authorize the legacy 50×30 N2-1 experiment or canonical Monte Carlo.

The projection-axis mismatch is confirmed: for this `S=1` fit,
`shared_basis_projection` and TDE-RICA's `project` use delay-major rows, while
E1/H2/H3 application sites flatten the same windows channel-major without the
row permutation. N2-1 freezes that legacy convention for comparability; its
numbers must not be read as canonical TDE-RICA projection fidelity or as
original-basis results. The 2,814×1,500 train-only refit is not an optimizer
output archive: `_fit_single_recording_basis` discards the original
occurrences, and its L-BFGS-B path records `nit` without checking
`result.success`. No refit was launched. Any future H4 refit is gated on a log
with `success`, `status`, `message`, `nit`, final objective, gradient norm,
random seed, and input matrix SHA-256.

Use the same trial-boundary split as E1: train `[0,2843)` (2,843 frames),
reserved calibration `[2843,3585)` (742 frames), and test `[3585,6000)`
(2,415 frames). Project each segment independently. The fixed width-30
projector yields 2,814 train and 2,386 test occurrences. Current-only inputs
are `Z_t`; history32 inputs are `[Z_{t-1},…,Z_{t-32}]` in that order, with
`Z_t` excluded. Both designs use training rows `32…2772` (2,741 rows) and
test origins `82…2344` (2,263 origins) for every horizon `{8,21,30,41}`.
The calibration segment is not used: ridge is fixed at `1e-6`, no intercept,
no cross-validation, and no standardization.

Fit current-only and history32 predictors separately for the full, observed,
and future-only target components. The primary comparison scores the
future-only component: for target `Z_{t+h}`, raw terms at indices
`<=t+29` are observed and terms `>t+29` are future-only. Predictors use
occurrences only; raw calcium constructs targets but is not a predictor.
Score each origin by the sum of squared errors over 14 components, then
average over the common test origins; report
`Delta=R_current-R_history` and `1-R_history/R_current`. Negative gains are
valid. Preserve per-origin losses. The existing paired non-circular
block-bootstrap settings (blocks 64/128/256, 2,000 resamples, seed `42+h`)
are frozen as secondary within-trace uncertainty, not as a substitute for
the later across-trajectory Gaussian distribution.

The archived target-component E1 gains `+0.0839`, `-0.0357`, `-0.0565`, and
`-0.0983` at horizons 8, 21, 30, and 41 are results for the legacy 50×30
channel-major application only. The N2-1 synthetic comparison remains
unexecuted and on HOLD. If later resumed, it must use the aligned
current/history training support above; do not mix in the legacy self-review
current-only rows `32…2294` or the older P0 rows `15…2772`.

Claim scope: for this Toyoshima sample, this frozen H3a spectrum, this legacy
50×30 channel-major map, and these horizons, the deterministic Gaussian oracle
quantifies finite-past future-only predictability under the applied map.
History gain alone does not establish nonstationarity or plasticity. This is
not a universal stationary-Gaussian theorem or an assertion that the animal
is Gaussian. The row-order mismatch is confirmed; none of these legacy results
establishes fidelity to the original 300-frame MAT basis. The original basis
is the primary paper-alignment reference; its deterministic source/projection
and local width-300 E1/Gaussian results are above. Exact raw identity to the
MAT sample is not established, and original-basis E4 lacks within-trial
support. None of the legacy 50×30 results is a canonical original-basis result.
