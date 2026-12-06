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
- `freeze_receipt.json`: code/protocol/schema/data/input bindings for the authorized smoke rerun; `RUN_NOTES.zh-CN.md` preserves preflight and runtime failures/amendments.

Only current processed arrays are read one record at a time; calibration and assessment means use finite stored Y values directly, requiring at least 100 valid frames per interval. Missing literal labels/support remain explicit. No raw movies, new acquisition, physical clock, prefix normalization, simulation, shuffling, bootstrap, or alternative model family is used. See `RESULTS.zh-CN.md` for numerical summaries, complete-output example, prior E5 exposure, independent-audit tolerance and inference limits.
- Each channel loss is the square of the late-window-mean prediction error. Average common channel losses within each record×lag, then average all expected repeated-record losses equally within animal×AN. Each donor record has raw weight `1/k_h`; after normalization over `D` retained donors, each donor animal's effective contribution is `1/D`.
- Known processing boundary: stored Y includes whole-series detrending and per-trace full-series mean/std normalization, so early calibration windows depend on future samples. Temporal support and edge handling of median/fill/filter processing remain unknown. We accept the stored signal as observed; we neither try to undo preprocessing nor request raw data.
