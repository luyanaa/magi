# B1 calibration round status

## Current production status

**PRODUCTION_RUNNING** — authorized run `full_calibration_001` is active in persistent service `b1_full_calibration_001` (PID 28642; `proc://b1_full_calibration_001`, mode `persist`). The CLI created `runs/full_calibration_001/` create-only. At the live progress snapshot `2026-11-13T15:35:27Z`, 18/2,400 tasks were terminal and successful, 0 failed, 2,382 remained; CAL-1 was running on `CAL1__record6_fold1__K_I__rep018`, and CAL-2 was queued until CAL-1 completes. This is current startup/progress evidence only, not completed training.

- Run manifest: `runs/full_calibration_001/manifest.json` (`status=running`; 800 CAL-1 then 1,600 CAL-2).
- Live progress: `runs/full_calibration_001/progress.json`.
- Execution provenance: `runs/full_calibration_001/execution_record.json`.
- Startup receipt: `runs/full_calibration_001/startup_receipt.json`.
- Selected execution topology and full grid remain unchanged: one dataset worker, one BLAS thread; 100 replicates per block/arm; K=1/2, eta grid of five values, K2 seeds 0–7 with 500 iterations and tolerance 1e-8, T81, 128 draws/origin.

Service stdout confirmed the production process crossed the native-fit boundary:

```json
{"event":"b1_native_fit","task_id":"CAL1__record6_fold1__K_I__rep000","head":"state_h","phase":"native_fit_started","profile_label":"normative_production","synthetic_only":false}
```

The scheduled DGM remains synthetic-only; the normative profile's `synthetic_only=false` is a legacy profile flag, not permission to load real neural observations. The run manifest reports `neural_payload_decoded=false`. No production source code was changed after the approved source hashes were verified.

## Phase-one proof and source binding

The phase-one verification and fixtures below are prerequisites/evidence, not production task results.

Command:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./.venv/bin/python experiments/toyoshima_state_kernel_b1_calibration_round/runner.py verify
```

Result: CLI exit code 0; `status=passed`, verification ID `verify_20261113T151552Z_f4ffc4d468`.

- Verification receipt: `verification/verify_20261113T151552Z_f4ffc4d468/verification.json`
- Receipt SHA-256: `86d2a6e3a2dd8ac59889a1be771889ab279f78ddcb8e1043eb74f9e4bc251e0a`
- Fixture receipt: `verification_fixtures/verify_20261113T151552Z_f4ffc4d468/receipt.json`
- Fixture receipt SHA-256: `08fe70af8d2d2df3c1932d6515a3cecdeb59f59be8e0727b805796676afd14fc`
- Approved implementation source SHA-256: `calibration_core.py` `398003667c00da3bb0f4e41b5e65494d63edbee1a7caef9b36e725bfe7fa4b94`; `runner.py` `fbfc33720c16d3dbec60bfdb444baec93ae114af7acef3922c2992dfc732c8ae`.

The verifier passed source/stimulus identity and support checks, all four pinned template extraction/stability/full-rank checks, CAL-1 and CAL-2 oracle checks, and exact population-moment analysis. The population PCA chart uses `[cycle_edges[0], cycle_edges[final_fit_stop_cycle])`.

### NONPRODUCTION finite-path integration fixtures

Both fixtures exercised the actual complete 6,000-frame DGM/stage/PCA/fitting/refit/score path, two fitted heads, full T81, 8×16 batches, and all 128 forecast draws per origin/law. Each used K1/eta=.05, 627 record-6/fold-1 test origins, and isolated fixture replicate namespace 10000. They are not production replicates and do not reduce the production plan.

| Fixture | ΔNLL cycle-equal mean | ES composed / direct | ED |
|---|---:|---:|---:|
| CAL-1, K_I, template 6_1 | 0.0053951509 | 0.8663096458 / 0.8637918384 | 0.0008224616 |
| CAL-2, K_AR095, λ=.5, template 6_1 | 0.7263503872 | 1.9736210503 / 1.8081602336 | 0.2042606411 |

Per-origin scores and per-batch ES/ED scalars are in each fixture's compressed `per_origin_scores_and_batch_mc.npz`; models/charts/candidate diagnostics are in `models_charts_and_diagnostics.json`. The fixture status records show both completed. Synthetic Y and individual forecast draws were not persisted.

## Narrow checks and retained receipts

Command:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./.venv/bin/python -m py_compile experiments/toyoshima_state_kernel_b1_calibration_round/calibration_core.py experiments/toyoshima_state_kernel_b1_calibration_round/runner.py && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./.venv/bin/python -m pytest -q experiments/toyoshima_state_kernel_b1_calibration_round/test_calibration_core.py
```

Result: `5 passed in 1.09s`.

The earlier receipts `verification/verify_20261113T143139Z_16ffc60c0f/` and `verification/verify_20261113T143723Z_6689091d58/` remain unchanged. The source-bound proof referenced above is the current phase-one receipt.

## Production boundary

Full production execution remains active in CAL-1; CAL-2 is queued-after-CAL-1. The service is intentionally left active and persistent for review. The live progress snapshot above is not completion of the 2,400-task queue and does not constitute a scientific conclusion.
