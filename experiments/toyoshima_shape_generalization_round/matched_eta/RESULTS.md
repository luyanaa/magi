# Matched-eta Card A — observed results

## Run and support

The frozen Card A run completed on the existing processed cohort after the separate Main release. It scored all 1,176 registered rows in 19 `animal|AN` units across 17 physical animals, with status `scored`, no missing rows, and the original total target weight of 1.0. Rows remained assigned to their AN-specific unit; physical animals 15 and 17 remain represented in both AN strata. The run used the frozen processed-input identity `b6d5cfe7cd179c25a65746dd6fbe93e17bca0da408d8371c2dc0329e592a9536`.

Execution was 2026-11-05 06:36:22Z–06:36:29Z (7 seconds; Python exit 0). The real release receipt is `real_release_receipt.json`; the separate process/capture receipt is `../receipts/matched_eta_real_20261105T063428Z_process_receipt.json`. The run command used `.venv/bin/python -B -m experiments.toyoshima_shape_generalization_round.matched_eta --real-run --release-receipt experiments/toyoshima_shape_generalization_round/matched_eta/real_release_receipt.json`, with `PYTHONDONTWRITEBYTECODE=1` and all OMP/BLAS/VECLIB/NUMEXPR thread variables set to `1`. Stdout and stderr were separately captured outside the result directory; stderr was empty.

Before and after the run, `matched_eta.py` hashed to `bf543162ad26105961c4a2f7ca8d340a38f82f0343037eb6fc722e40fe769548` and `__main__.py` to `ade10ad7be1489f118835c417b4d76b35e037c11b9c4b681a227cefa499bb918`. The output pins the inherited baseline, mean, and shape dependencies and the old selector artifacts.

## Fits and numerical result

The fixed original full-P mean was shared by both shape arms. Recomputed original means, original X0 scores, and original X1 scores matched the frozen H_shape values exactly across every row (maximum absolute differences all `0.0`). Every reconstructed source stack passed ordered-source, RMS, feature-scaler, and output-scale verification; there were no source-stack or new-fit failures.

| Quantity | Weighted NLL2 / count |
| --- | ---: |
| Original X0 | 0.43547634879817254 |
| Original X1 at its original eta | 0.4252203260042626 |
| Matched X1 at source-selected X0 eta | 0.4351004473876157 |

Arm values are `math.fsum(weight × row NLL)/math.fsum(weight)` from the saved rows. Recorded contrasts use the frozen rowwise weighted-loss calculation; tiny differences in the last floating-point digits are reflected by the decomposition residual below.

The primary contrast is `L(matched X1) − L(X0) = −0.00037590141055685223` (available; fixed weight sum 1.0). The frozen finite-policy decomposition is:

- `delta_original = L(old X1 eta1) − L(X0) = −0.010256022793909914`;
- `delta_matched_eta = L(new X1 eta0) − L(X0) = −0.00037590141055685223`;
- `selector_policy_increment = L(old X1 eta1) − L(new X1 eta0) = −0.009880121383353091`;
- decomposition residual: `2.949029909160572e−17`.

There were 13 eta0-required X1 fits, all 13 fresh in this process; 6 X1 models were reused by exact identity. There were 0 existing new-cache X1 reuses, 0 new X0 fits, 0 inner-eta fits, 0 new pure-P fits, and 0 failures. Eta was read from the pinned source-only selector (including `2|0: eta0=0.05`), not transcribed into the runner.

## AN-stratum descriptions

These are weighted descriptive summaries grouped by the row's `animal|AN` unit. Each row uses its original `1/(17 × units-for-animal × rows-in-unit)` weight. The reported within-stratum NLLs divide the weighted sum by that stratum's fixed mass; this is descriptive only. No rows were dropped, no outlier veto was applied, and the global primary retained all original weights.

| Target AN | Units | Rows | Original weight mass | X0 NLL2 | Original X1 NLL2 | Matched X1 NLL2 | Original X1 − X0 | Matched X1 − X0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11 | 720 | 10/17 | 0.6074700505732987 | 0.5802990326491386 | 0.5958714479065200 | −0.027171017924160067 | −0.011598602666778647 |
| 1 | 8 | 456 | 7/17 | 0.18977106054799234 | 0.20367931651158253 | 0.20542758950346662 | +0.013908255963590220 | +0.015656528955474286 |

The overall matched contrast is therefore small and combines an AN0 gain with an AN1 loss; neither stratum is a veto or a selection rule.

## Interpretation boundary

This is an incremental `d`-in-error-shape comparison conditional on the unchanged P mean, which already uses `d`; it is not a d-free forecast comparison, a history-causality result, or a conditional-mutual-information estimate. The matched-eta policy is finite and control-anchored, not proof of optimal common regularization. Equal eta does not imply equal capacity or identical clustering. The selector increment is an arithmetic policy decomposition, not unique mechanistic attribution.

For historical context, Main aggregated immutable `mode_transition_round/results.json` `row_scores` by rows within record, records within AN unit, units within physical animal, then across 17 animals using the original weights. That native full-P reference is NLL2 `0.41850060344543255`. The prior frozen H_shape X1 and X0 values were `0.4252203260042626` and `0.43547634879817254`, respectively. Thus prior X1 improved over X0 but did not beat native full-P; the present matched X1 (`0.4351004473876157`) also does not beat it. Native P's component error means, defined after centering each component by the full conditional mean `m_P(x)`, need only satisfy `\sum_k\gamma_k(x)\tilde{\mu}_k(x)=0`; this statement does not assert zero raw-`Y` component means. The forced zero-component-mean K2 E family additionally sets every centered component-error mean to zero, so it is not a general shape extension of P. This is a legacy benchmark boundary, not a new density experiment or a global science PASS.

No p-values, intervals, bootstrap/permutation tests, equivalence claims, or population-level inference were performed.

## Immutable run artifacts

All files are under `experiments/toyoshima_shape_generalization_round/matched_eta/real_run/` and have `artifact_mode=real_run`:

| Artifact | SHA-256 |
| --- | --- |
| `artifact_manifest.json` | `54430fb37fe51f4865bf08163bca9aa353c1a129c2eb3aeb7304b24af1e5a57b` |
| `results.json` | `c2c3dba6e0ba79c422b300255deb19af887aa5bd35122caf41bfbb641f305139` |
| `fits.json` | `d3e69cb0fe51ae62245f015ed73f1f860865afceff4f8583b0f1b9f334fe1e74` |
| `numerics.npz` | `1d628d8eca28e21b7de0b0d66babd79731be941f941c0a140a07356f374e6568` |

Release receipt SHA-256: `e40abf3db191f0dc75a839675cbc1a00a721a598dca90a98333ec7b5f7a88b4e`. Process receipt SHA-256: `e469e81b43084f016115b04a110b6e69b6c895b7e2df8430fb9c1a64fe41b3d9`. Independent Gate2 attempt 3 closed Card A technical/numerical replay with no discrepancy and zero failures; this is not a scientific PASS. Card B's separate real run and independent Gate3 numeric replay are also complete; see [`transport/RESULTS.zh-CN.md`](../transport/RESULTS.zh-CN.md) and [Main's technical disposition](../review/gate3_main_disposition.json). Both card closures are technical only, with no unified scientific PASS.