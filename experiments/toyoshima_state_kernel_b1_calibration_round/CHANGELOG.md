# Changelog

## Implementation and Review 1 corrections

- Corrected population K1 score decomposition to preserve the input/output cross-covariance orientation, and include each origin's mean-error term in mean-KL attribution.
- Added exact composed six-dimensional Gaussian mean/covariance KL attribution for population CAL-1, with per-origin identity against chain-rule excess.
- CAL-2 finite composition and direct-model excess now both reference the true direct `p2` law; projected composition-oracle excess remains separately pointwise and may be negative.
- Verification now runs two explicitly NONPRODUCTION complete 6,000-frame integration fixtures using only K1/eta=.05, the normative T81 grid, and all 8x16 forecast draws. Compact score/model/status artifacts are separate from production R=100; synthetic Y and raw draws are not persisted.
- Added flushed JSONL events at the actual native-fit boundary, plus narrow mathematical and failure-retaining aggregation regressions. Removed source-text/literal support and RNG tests.
- Started authorized full production run `full_calibration_001` as persistent service `b1_full_calibration_001` (PID 28642), with 1 dataset worker/1 BLAS thread and the complete 2,400-task plan. At `2026-11-13T15:35:27Z`, 18 tasks had succeeded, 0 failed, CAL-1 was still running, and CAL-2 was queued; actual stdout confirmed `state_h` `native_fit_started` under `normative_production`. Source code and historical design flags remain unchanged.
