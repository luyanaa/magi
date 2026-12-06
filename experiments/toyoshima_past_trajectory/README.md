# Existing-signal past-trajectory experiment

This is an exploratory, retrospective prediction analysis on the same already-exposed primary20 cohort as the prior Toyoshima experiment. It compares a two-cycle history feature (`m`, `z = r - m`) with level-only, recent-only, donor-target-mean and persistence predictors. It is not a blinded or independent replication and does not identify causal dynamics, intrinsic F, physical gain/noise mechanism or transfer to new stimuli. Stored Y has whole-series detrending and per-trace full-series mean/std normalization, so early windows depend on future samples; exact median/fill/filter temporal support and edge handling remain unknown.

## Contents

- `CARD.md`, `protocol.json`: frozen question, rival explanations, cohort, exact split, models, contrasts, support, weighting and claim limits.
- `result_schema.json`: exact output contract; fields use `record_id`, `channel`, and `lag_cycles` consistently.
- `pure_core.py`, `test_pure_core.py`: small pure numerical core and focused boundary tests.
- `prepare_source_hash_receipt.py`, `pre_score_source_hash_receipt.json`: programmatic primary20 source-identity/hash binding created before new feature statistics.
- `produce.py`: streamed producer; `smoke_results.json` and `results.json` are the actual smoke/full outputs.
- `RESULTS.zh-CN.md`: numerical summaries, all four contrasts, baseline comparison and inference limits.

## Commands

Run from repository root with the existing `.venv`, local configured data and `data_ladder` already present. These commands install nothing and access no network or raw/movie data. Keep the process-start thread caps and invoke the literal `.venv/bin/python` path:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m unittest discover -s experiments/toyoshima_past_trajectory -p 'test_*.py'
```

The producer requires explicit parent authorization through `--go`; the smoke target IDs and full cohort are fixed by `protocol.json`. For an authorized fresh workspace copy, the generation commands are:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_past_trajectory/produce.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_past_trajectory/produce.py --phase full --go
```

The producer refuses to overwrite an existing `smoke_results.json` or `results.json`. Both outputs already exist in this workspace; do not rerun generation here. The full command is not a standing authorization for future reruns. The receipt generator is also one-shot and refuses to replace an existing receipt; retain `pre_score_source_hash_receipt.json` as evidence of the pre-feature-stat identity binding.

The focused tests use synthetic fixtures only. They exercise weighted SVD/covariance agreement and normalized-design trace, the exact last-cycle boundary with unequal frame counts and no gap/target leakage, strict repeat completeness, and equal-repeat loss aggregation. They do not inspect stored signal values. Actual smoke/full execution summaries and full signed animal contrasts are reported in `RESULTS.zh-CN.md` and the JSON outputs.

## Read-only output audits

Independent smoke/full numerical audits **passed**; see [`independent/audit_receipt.json`](independent/audit_receipt.json), status `SMOKE_AND_FULL_INDEPENDENT_AUDITS_PASSED`, `errors: []`. The exact commands below were exercised with `--go` on the existing outputs. The audit independently re-extracted all 20 current Y records using `fsum` arithmetic for features and weighted QR/covariance fits against producer SVD; it checked normalized weights, traces, ranks, support, holdouts and aggregates. It consumed the published `result_schema.json` with narrow direct declaration checks, not a general Draft 2020-12 JSON Schema library. Independent comparable-baseline checks matched smoke 72/72 and full 390/390 within abs/rel `1e-10`. The receipt preserves two initial checker-only execution failures; final audit outputs have no errors, and the existing result JSON files were not rewritten.

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_past_trajectory/independent/verify_output.py experiments/toyoshima_past_trajectory/smoke_results.json --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_past_trajectory/independent/verify_output.py experiments/toyoshima_past_trajectory/results.json --go
```

## Fixed design and interpretation

The cohort is records `1,2,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,22,23,24` (17 animals, 19 animal×AN units; fixed denominators AN0=11 and AN1=8), four literal channel labels and lags 1/5. The producer reads only current `float32 Y[channel,frame]` arrays by read-only mmap with `allow_pickle=False`, and the paired literal row IDs; one record is streamed at a time. The old experiment is read-only and supplies cohort, late-window geometry and baseline reference only; its old E5 data/fits/losses are not reused.

Strict donor-animal completeness, common model/channel support, normalized weights `1/(D*k_h)`, SVD weighted OLS and fixed expected-repeat denominators are specified in `CARD.md` and `protocol.json`. The four contrasts are separate; persistence is a secondary descriptive anchor. These are descriptive animal×AN loss aggregates, not evidence for individual history information or identified neural memory. `history_affine` estimates three parameters versus two in level/recent-only; with small samples and finite donor pools, extra estimation variance and reduced predictive stability are risks, not demonstrated mechanisms. No pooling across AN/lag, causal AN interpretation, p-values, population confidence intervals, global winner or scientific acceptance criterion is claimed.