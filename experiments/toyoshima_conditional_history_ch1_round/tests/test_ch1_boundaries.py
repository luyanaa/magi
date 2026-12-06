from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROUND_ROOT = Path(__file__).resolve().parents[1]
B1_ROOT = ROUND_ROOT.parent / "toyoshima_state_kernel_b1_round"
CAL_ROOT = ROUND_ROOT.parent / "toyoshima_state_kernel_b1_calibration_round"
_GENERIC_MODULES = ("pipeline", "kernel_core", "data", "calibration_core", "ch1_pipeline")
_MISSING = object()
_original_path = list(sys.path)
_original_modules = {name: sys.modules.get(name, _MISSING) for name in _GENERIC_MODULES}


def _load_unique_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    for _module_name in _GENERIC_MODULES:
        sys.modules.pop(_module_name, None)
    _local_roots = [str(ROUND_ROOT), str(B1_ROOT), str(CAL_ROOT)]
    sys.path[:] = _local_roots + [entry for entry in _original_path if entry not in _local_roots]
    ch1_pipeline = _load_unique_module("toyoshima_conditional_history_ch1_pipeline_tests", ROUND_ROOT / "ch1_pipeline.py")
    sys.modules["ch1_pipeline"] = ch1_pipeline
    runner = _load_unique_module("toyoshima_conditional_history_ch1_runner_tests", ROUND_ROOT / "runner.py")
finally:
    sys.path[:] = _original_path
    for _module_name, _module in _original_modules.items():
        if _module is _MISSING:
            sys.modules.pop(_module_name, None)
        else:
            sys.modules[_module_name] = _module


def test_origin_support_keeps_history_context_but_target_inside_cycle_block() -> None:
    edges = np.asarray([0, 100, 180, 260], dtype=np.int64)
    origins = ch1_pipeline.origins_for_cycle_range(edges, (1, 2))
    np.testing.assert_array_equal(origins, np.arange(100, 151))
    assert np.all(origins - 58 < 100)
    assert np.all(origins + 29 < 180)
    assert int(origins[0]) == max(100, 58)
    assert int(origins[-1]) == 180 - 29 - 1




def test_post_origin_intermediate_frames_cannot_change_either_head_input() -> None:
    signal = np.random.default_rng(29).normal(size=(ch1_pipeline.N_FRAMES, 6))
    driver = np.linspace(-1.0, 1.0, ch1_pipeline.N_FRAMES)
    record = {
        "analysis_phase_first_frame_rounded": 37.0,
        "analysis_phase_half_period_frames_rounded": 600.0,
    }
    edges = np.asarray([0, 1500, 3000, 4500, 6000], dtype=np.int64)
    ranges = ((0, 1), (1, 2), (2, 3))
    original = ch1_pipeline.build_stage(signal, driver, record, edges, ranges)
    origin = int(original.origins[original.slices[2]][30])
    altered_signal = signal.copy()
    altered_signal[origin + 1 : origin + ch1_pipeline.H] += 1000.0
    altered = ch1_pipeline.build_stage(altered_signal, driver, record, edges, ranges)
    row = int(np.flatnonzero(original.origins == origin)[0])
    altered_row = int(np.flatnonzero(altered.origins == origin)[0])
    np.testing.assert_array_equal(original.target[row], altered.target[altered_row])
    for head in ch1_pipeline.HEADS:
        np.testing.assert_array_equal(original.inputs(head)[row], altered.inputs(head)[altered_row])

def test_real_record_entry_rejects_truncated_current_y_before_stage_creation() -> None:
    truncated = np.zeros((ch1_pipeline.N_FRAMES, 3), dtype=np.float64)
    protocol = {"data_contract": {"record_metadata": {"6": {"channels": 83}}}}
    with pytest.raises(ch1_pipeline.CH1Failure) as raised:
        ch1_pipeline.run_fold(
            truncated,
            np.zeros(ch1_pipeline.N_FRAMES),
            protocol,
            "6",
            1,
            task_id="boundary-test",
            synthetic_only=True,
        )
    assert raised.value.status == "feature_contract_failure"




def test_nonorthogonal_stage_chart_preserves_density_delta_and_residual_norm() -> None:
    matrix = np.asarray([[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    covariance = np.asarray([[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.0]])
    offset = np.asarray([0.15, -0.3, 0.4])
    mean = np.asarray([-0.18, 0.26, 0.51])
    source_value = np.asarray([0.37, -0.21, 0.44])
    stage_mean, stage_covariance = ch1_pipeline.push_gaussian_to_stage(mean, covariance, matrix, offset)
    np.testing.assert_allclose(
        stage_covariance,
        np.asarray([[9.4, 4.9, 2.0], [4.9, 4.1, 2.1], [2.0, 2.1, 2.9]]),
        rtol=0.0,
        atol=1e-12,
    )
    stage_value = offset + source_value @ matrix
    logpdf_source = ch1_pipeline.gaussian_logpdf(source_value, mean, covariance)
    logpdf_stage = ch1_pipeline.gaussian_logpdf(stage_value, stage_mean, stage_covariance)
    assert abs(logpdf_stage - (logpdf_source - math.log(3.0))) < 2e-12

    source_rho = np.asarray([0.31, -0.28, 0.17])
    stage_rho = source_rho @ matrix
    gram = matrix.T @ matrix
    recovered_source_norm_sq = float(stage_rho @ np.linalg.solve(gram, stage_rho))
    assert abs(recovered_source_norm_sq - float(source_rho @ source_rho)) < 1e-13
    lambda_value = 0.5
    target = np.asarray([0.22, 0.15, -0.36])
    baseline, history = ch1_pipeline.matched_lag_laws(mean, source_rho, lambda_value)
    stage_baseline = ch1_pipeline.push_gaussian_to_stage(*baseline, matrix, offset)
    stage_history = ch1_pipeline.push_gaussian_to_stage(*history, matrix, offset)
    stage_target = offset + target @ matrix
    score_delta = ch1_pipeline.gaussian_logpdf(stage_target, *stage_history) - ch1_pipeline.gaussian_logpdf(stage_target, *stage_baseline)
    source_score_delta = ch1_pipeline.gaussian_logpdf(target, *history) - ch1_pipeline.gaussian_logpdf(target, *baseline)
    assert abs(score_delta - source_score_delta) < 2e-11



def test_old_cal_authorization_and_wrong_scope_are_rejected_before_source_loading() -> None:
    protocol = {"folds": {"real_tasks": [{"record": 4, "outer_fold": 1}]}}
    preflight: dict[str, object] = {}
    verification: dict[str, object] = {}
    common = {
        "protocol": protocol,
        "preflight": preflight,
        "preflight_sha": "p",
        "verification": verification,
        "verification_sha": "v",
        "implementation_sha": "i",
    }
    old_authorization = {"schema": "toyoshima_b1_calibration_execution_authorization_v1"}
    with pytest.raises(runner.RunnerFailure) as old_error:
        runner.validate_real_authorization(old_authorization, **common)
    assert old_error.value.status == "authorization_schema_mismatch"

    wrong_scope = {
        "schema": runner.REAL_AUTH_SCHEMA,
        "scope_id": "CH1_REAL_ALL_FOLDS",
        "authorized_real_tasks": protocol["folds"]["real_tasks"],
    }
    with pytest.raises(runner.RunnerFailure) as scope_error:
        runner.validate_real_authorization(wrong_scope, **common)
    assert scope_error.value.status == "authorization_scope_mismatch"


def test_unrecognized_exception_status_is_not_misreported_as_model_failure() -> None:
    class UnexpectedFitError(RuntimeError):
        status = "gmm_no_valid_start"

    try:
        raise UnexpectedFitError("unexpected runtime error")
    except UnexpectedFitError as error:
        failure = ch1_pipeline._failure_payload(error)
    assert failure["status"] == "unexpected_exception"
    assert "UnexpectedFitError" in failure["traceback"]


