# Synthetic-only B1 calibration round

## Scope and status

This round implements the finalized B1-CAL-1 and B1-CAL-2 synthetic calibration protocol. The production plan is fixed at 2,400 complete 6,000-frame datasets: 800 CAL-1 and then 1,600 CAL-2, with 100 independent replicates per declared block/arm. Only the frozen `state_h` and `state_direct_2h` heads are fitted; the derived composed law is scored, not separately fit.

Production is **RUNNING** under persistent service `b1_full_calibration_001` (PID 28642), run ID `full_calibration_001`. At the live snapshot `2026-11-13T15:35:27Z`, CAL-1 had 18/800 terminal and successful tasks, 0 failures; current task was `CAL1__record6_fold1__K_I__rep018`, and CAL-2 remains queued until CAL-1 completes. The complete 2,400-task run uses one dataset worker and one BLAS thread. `verify` separately performs deterministic checks and two NONPRODUCTION integration fixtures; these fixture fits are not production replicates. No production/full-grid scope was reduced.

## Implementation

- `calibration_core.py` loads the four pinned state_h templates, checks their affine conditional extraction, computes the CAL-1 stationary macro-chain law and CAL-2 hidden-lag law, and performs deterministic population-moment analysis.
- `runner.py` provides the bounded `verify` command and the create-only sequential production CLI. It reuses the frozen NumPy/SciPy B1 pipeline and fits only the two authorized heads.
- `test_calibration_core.py` contains narrow population mean/covariance-KL, CAL-2 direct-truth excess, and failure-retaining aggregation regressions.

The population PCA chart uses exact expected frame moments over `[cycle_edges[0], cycle_edges[final_fit_stop_cycle])`, matching the stage fit prefix. CAL-1 and CAL-2 use the pinned stored nominal stimulus values in original frame order for the B1 input features; CAL-2's declared mean remains the protocol's phase-harmonic mean. Neural observations are not loaded or decoded. Synthetic Y and individual forecast draws exist only in memory while each dataset is processed and are not persisted; compressed output retains per-origin scores and batch ES/ED scalars, plus fitted models/charts and candidate diagnostics.

The selected execution topology is one dataset worker with one BLAS thread. Cards run sequentially, with CAL-1 before CAL-2. Failed tasks are recorded without retry; incomplete replicate contrasts remain not estimable rather than silently dropping failures.

## Commands

From the repository root:

```sh
./.venv/bin/python experiments/toyoshima_state_kernel_b1_calibration_round/runner.py verify
```

The verifier writes a create-only deterministic receipt under `verification/<verification_id>/` and separate NONPRODUCTION finite-path fixtures under `verification_fixtures/<verification_id>/`. The production run is now active at `runs/full_calibration_001/`; `execution_record.json` and `startup_receipt.json` preserve the actual invocation, source/authorization hashes, persistent service identity, startup event, and progress snapshot. Production remains sequential and create-only; failed tasks are recorded without retry.

The frozen design/protocol and historical execution flags are read-only and remain unchanged by this implementation.

