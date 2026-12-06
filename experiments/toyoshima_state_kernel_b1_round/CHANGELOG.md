# Changelog

## B1 normative production training and no-refit replay (completed)

- After explicit user authorization, the full normative production run completed for records 6 and 4 (train exit 0); all four outer-fold no-refit replays also exited 0 and reproduced stored scores, MC/PIT arrays, and fold summaries. See [RESULTS.zh-CN.md](RESULTS.zh-CN.md), [training_summary.json](training_run_current_readiness/training_summary.json), and [execution_record.json](training_run_current_readiness/execution_record.json).
- The run used the existing environment and single-process/BLAS1 settings. Readiness flags and the frozen protocol `execution_release=false` remain unchanged historical preparation/design fields; the separate authorization and execution record document the actual run.

## B1 numerical engine and metadata-only preparation (historical pre-run snapshot)

- Implemented the NumPy/SciPy B1 numerical core, seven fitted heads, full per-record nested selection/calibration/final-refit pipeline, native 3D and two-step 6D forecast scoring, forecast-law paired reports, temperature-calibrated PIT, Monte Carlo reports, source-bound serialization, and full no-refit replay CLI.
- Added synthetic-only verification. `synthetic_verification_v2.json` is the current source-bound passing receipt; it records K=2 `valid_start_count=8`, the normative K1 VAR2 fixture, future-mutation adapter proof, independent PIT/paired-value checks, and synthetic replay. The earlier `synthetic_verification.json` receipt remains preserved as a superseded candidate and must not be used for readiness.
- Ran metadata-only preflight on records 6 and 4: full file hashes/byte counts, NPY headers, manifest, literal channel labels, trial metadata, and protocol geometry verified. During that preflight, no real neural numeric payload, PCA, or target was decoded/computed.
- Generated `training_readiness.json` bound to the current four implementation hashes, normative protocol, combined/per-record data identities, metadata-preflight SHA, v2 synthetic receipt, and existing Python/NumPy/SciPy runtime. The manifest is not science evidence or execution authorization; its false training flags remain a historical pre-run snapshot.
- The earlier `train` guard test with valid paths and hash arguments but without `--execute` exited 2 before payload access and created no run directory. At that pre-run point no real training had run; the later explicitly authorized normative run and four replays are recorded above. The frozen design still has `execution_release=false`; existing scientific roots/data and normative files were not modified.
