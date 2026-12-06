# Existing processed-signal transfer

This is a fixed **retrospective** prediction analysis on the current configured processed neuronal signal arrays and literal paired channel-ID files. It tests `affine_window_mean` from a calibration-window mean to a late-window mean, separately against persistence and the donor-weighted mean. It does not identify state-transition dynamics, internal F, neural gain, or causal timing.

## Reproduction commands

Run from the repository root with the existing `.venv` and local data already present. These commands do not install dependencies or access external/raw data.

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m unittest discover -s experiments/toyoshima_observable_state -p 'test_*.py'
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_observable_state/produce.py --phase smoke --records 9,1,23,24 --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_observable_state/produce.py --phase full --records all --go
```

`--go` is required before any new signal means, fits, predictions, or losses are calculated. Smoke and full are fixed; no other record list is accepted. The producer refuses to overwrite existing result files, so preserve the existing outputs and use an authorized fresh workspace copy for a rerun.

## Frozen inputs and outputs

- `CARD.md` and `protocol.json`: question, cohort, windows, weighting, support, aggregation, contrasts and claim limits.
- `data_contract/contract.json` plus `source_manifest.json`: current `float32 Y[channel,frame]` and literal paired ID mapping, exact source file hashes, and current-materialization boundary.
- `../toyoshima_state_recency_design/window_plan.json`: exact half-open frame intervals; no time re-rounding.
- `result_schema.json`: output shape; `smoke_results.json` and `results.json`: complete rows, support failures, losses and signed contrasts.
- `freeze_receipt.json` is the unchanged original design/input freeze. `post_audit_bugfix_receipt.json` binds the corrected producer, normalized-weight protocol, exact output schema, and current inputs for the authorized technical replay; it is not a pre-score freeze.

Only current processed arrays are read one record at a time; calibration and assessment means use finite stored Y values directly, requiring at least 100 valid frames per interval. Missing literal labels/support remain explicit. No raw movies, new acquisition, physical clock, prefix normalization, simulation, shuffling, bootstrap, or alternative model family is used. See `RESULTS.zh-CN.md` for numerical summaries, complete-output example, prior E5 exposure, independent-audit tolerance and inference limits.
- Each included donor record's fitted and reported weight is normalized to `1/(D*k_h)`; each included donor animal contributes `1/D`. Average squared late-window-mean errors over common channels within each record×lag, then average all expected repeated-record losses equally within animal×AN.
- Known processing boundary: stored Y includes whole-series detrending and per-trace full-series mean/std normalization, so early calibration windows depend on future samples. Temporal support and edge handling of median/fill/filter processing remain unknown. We accept the stored signal as observed; we neither try to undo preprocessing nor request raw data.
Independent numerical audit revision 2 passed for the current outputs: smoke 7,519 checks and full 39,579 checks, zero errors, with independent re-extraction of all 20 Y records and verification of all 20 source-hash records. Receipt: `independent/AUDIT_RECEIPT_REVISION2.json` (SHA-256 `8609abab97db5e2b41d5f5248ed9a8212b85f059c7b0f647c0e9b8ab8c6a18a0`). The initial failed audit is preserved at `audit_archive/pre_weight_schema_fix/initial_AUDIT_RECEIPT.json` (SHA-256 `976f27d4368fead3c718a072ad60f7708536c9240175b3ec7493188ab5bbb012`).
The hash-bound schema-only declaration check passed on schema SHA-256 `ed257d03b3b9e7b46dcf1b59cd02cbba2a3125f85883f06d04e393773d7cb3aa`: 817 smoke objects and 4,926 full objects, zero errors. `jsonschema` and `fastjsonschema` were unavailable, so this was targeted required-key/additional-properties/type/item/enum/const/range-oneOf checking—not a general Draft 2020-12 validator.

Read-only independent audit commands for the already-generated outputs:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_observable_state/independent/verify_output.py experiments/toyoshima_observable_state/smoke_results.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_observable_state/independent/verify_output.py experiments/toyoshima_observable_state/results.json
```
