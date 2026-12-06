from __future__ import annotations

import math
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import calibration_core as core
_runner_spec = importlib.util.spec_from_file_location(
    "_toyoshima_b1_calibration_runner", core.ROUND_ROOT / "runner.py",
)
if _runner_spec is None or _runner_spec.loader is None:
    raise RuntimeError("cannot load the owned B1 calibration runner for behavioral tests")
calibration_runner = importlib.util.module_from_spec(_runner_spec)
sys.modules[_runner_spec.name] = calibration_runner
_runner_spec.loader.exec_module(calibration_runner)




def test_population_k1_score_decomposition_uses_varying_mean_error():
    rows = core.PopulationRows(
        origins=np.asarray([10, 11, 12], dtype=np.int64),
        cycle_ids=np.asarray([0, 0, 0], dtype=np.int64),
        input_means=np.asarray([[-1.0], [0.0], [1.0]], dtype=np.float64),
        output_means=np.asarray([[-0.8], [0.4], [0.8]], dtype=np.float64),
        input_covariance=np.asarray([[0.2]], dtype=np.float64),
        input_output_covariance=np.asarray([[0.1]], dtype=np.float64),
        output_covariance=np.asarray([[0.15]], dtype=np.float64),
        true_conditional_covariance=np.asarray([[0.1]], dtype=np.float64),
        input_head="test_fixture",
    )
    model = core.fit_population_k1(rows, (0, 1), eta=0.05)
    assert model.fit_origin_count == 3
    assert model.input_scale[0] == pytest.approx(math.sqrt(0.2 + 2.0 / 3.0), abs=1e-14, rel=0.0)
    assert model.joint_covariance_shrunk.shape == (2, 2)
    expected = core.population_expected_scores(model, rows, 1.0)
    assert np.isfinite(expected["expected_nll"]).all()
    assert np.ptp(expected["mean_kl_component"]) > 1e-4
    assert np.allclose(
        expected["excess_oracle_nll"],
        expected["mean_kl_component"] + expected["covariance_kl_component"],
        rtol=0.0, atol=1e-12,
    )


def test_stored_stimulus_loader_rejects_unverified_source_receipt():
    with pytest.raises(core.CalibrationFailure) as error:
        core.load_stored_stimuli({"status": "failed"})
    assert error.value.status == "release_contract_error"

def test_population_composed_joint_kl_uses_true_6d_gaussian_decomposition():
    origins = np.asarray([101, 102, 103, 104], dtype=np.int64)
    cycles = np.arange(4, dtype=np.int64)
    state_mean = np.asarray([
        [-1.0, -0.3, 0.2, 0.4, 0.1, -0.7],
        [0.2, -0.8, 0.1, -0.4, 0.7, 0.2],
        [0.7, 0.4, -0.9, 0.9, -0.1, 0.3],
        [-0.5, 0.6, 0.6, 0.2, -0.6, 0.9],
    ], dtype=np.float64)
    a = np.asarray([[0.35, 0.04, 0.0], [0.0, 0.25, -0.02], [0.01, 0.03, 0.2]])
    b = np.asarray([[0.12, 0.0, 0.02], [-0.03, 0.15, 0.0], [0.0, 0.01, 0.08]])
    h = np.column_stack((a, b))
    p_state = 0.6 * np.eye(6)
    q = np.diag([0.8, 1.1, 0.7])
    c1 = np.asarray([[0.1, 0.0, -0.1], [0.2, -0.1, 0.05], [-0.05, 0.15, 0.1], [0.08, -0.12, 0.18]])
    c2 = np.asarray([[0.0, 0.1, -0.05], [0.05, -0.02, 0.08], [-0.1, 0.0, 0.03], [0.12, 0.05, -0.08]])
    first_mean = state_mean @ h.T + c1
    first_rows = core.PopulationRows(
        origins, cycles, state_mean, first_mean, p_state, p_state @ h.T,
        q + h @ p_state @ h.T, q, "state_h_first_fixture",
    )
    cross_x1_x0 = h @ p_state[:, :3]
    p_later = np.block([
        [h @ p_state @ h.T + q, cross_x1_x0],
        [cross_x1_x0.T, p_state[:3, :3]],
    ])
    later_mean = np.column_stack((first_mean, state_mean[:, :3]))
    later_rows = core.PopulationRows(
        origins, cycles, later_mean, later_mean @ h.T + c2, p_later,
        p_later @ h.T, q + h @ p_later @ h.T, q, "state_h_later_fixture",
    )
    h_p = np.block([[a @ a + b, a @ b], [a, b]])
    v_p = np.block([[q + a @ q @ a.T, a @ q], [q @ a.T, q]])
    direct_offset = np.column_stack((c1 @ a.T + c2, c1))
    direct_rows = core.PopulationRows(
        origins, cycles, state_mean, state_mean @ h_p.T + direct_offset, p_state,
        p_state @ h_p.T, v_p + h_p @ p_state @ h_p.T, v_p, "state_direct_fixture",
    )
    model = core.fit_population_k1(first_rows, (0, 4), eta=0.05)
    first_scores = core.population_expected_scores(model, first_rows, 1.4)
    later_scores = core.population_expected_scores(model, later_rows, 1.4)
    joint = core.population_composed_joint_gaussian_kl(
        model, first_rows, later_rows, direct_rows, first_scores, later_scores, 1.4,
    )
    chain_mean_kl = first_scores["mean_kl_component"] + later_scores["mean_kl_component"]
    chain_excess = first_scores["excess_oracle_nll"] + later_scores["excess_oracle_nll"]
    assert not np.allclose(joint["conditional_mean_map_q"], h_p, rtol=0.0, atol=1e-4)
    assert np.ptp(joint["mean_kl_component"]) > 1e-5
    assert np.max(np.abs(joint["mean_kl_component"] - chain_mean_kl)) > 1e-4
    assert np.allclose(
        joint["mean_kl_component"] + joint["covariance_kl_component"],
        chain_excess, rtol=0.0, atol=2e-8,
    )
    assert joint["max_abs_excess_identity_error"] < 2e-8


def test_cal2_projected_composition_excess_uses_direct_truth_and_can_be_negative():
    protocol = core.load_json(core.PROTOCOL_PATH)
    mean_path = core.cal2_mean_path(protocol, "6")
    origin = 200
    rho = np.asarray([5.0, 0.0, 0.0])
    identity_chart = SimpleNamespace(
        mean=np.zeros(3), scale=np.ones(3), components=np.eye(3), eigenvalues=np.ones(3),
    )
    template = SimpleNamespace(source_mean=np.zeros(3))

    def score_oracles(lambda_value):
        latent = np.zeros((core.N_FRAMES, 3), dtype=np.float64)
        latent[origin - core.H] = mean_path[origin - core.H] + rho
        latent[origin + core.H] = mean_path[origin + core.H]
        latent[origin + core.TWO_H] = mean_path[origin + core.TWO_H]
        target = np.concatenate((latent[origin + core.TWO_H], latent[origin + core.H]))[None, :]
        stage = SimpleNamespace(
            part_slices=(slice(0, 0), slice(0, 0), slice(0, 1)),
            origins=np.asarray([origin], dtype=np.int64),
            target_2h=target,
            chart=identity_chart,
        )
        task = {"card_id": "B1-CAL-2", "record_id": "6", "lambda": lambda_value}
        return calibration_runner._score_oracle_arrays(
            task, protocol, template, latent, stage, np.eye(3),
        )

    omitted_lag = score_oracles(0.5)
    fitted_composition_nll = omitted_lag["composed_oracle_nll_stage"]
    true_nll = omitted_lag["direct_oracle_nll_stage"]
    oracle_delta = omitted_lag["oracle_delta_nll_stage"]
    true_excess = fitted_composition_nll - true_nll
    assert np.allclose(omitted_lag["oracle_excess_composed"], true_excess, rtol=0.0, atol=1e-12)
    assert np.allclose(true_excess, oracle_delta, rtol=0.0, atol=1e-12)
    assert true_excess[0] < 0.0
    assert omitted_lag["oracle_excess_direct"][0] == pytest.approx(0.0, abs=1e-12)
    assert omitted_lag["conditional_oracle_kl_nats"][0] > 0.0
    state_average_gap = -1.5 * math.log(1.0 - 0.5**2)
    assert abs(float(oracle_delta[0]) - state_average_gap) > 1e-3
    closed = score_oracles(0.0)
    assert closed["oracle_delta_nll_stage"][0] == pytest.approx(0.0, abs=1e-12)
    assert closed["oracle_excess_composed"][0] == pytest.approx(0.0, abs=1e-12)


def test_card2_aggregation_status_fixture_preserves_failure_and_independent_mcse():
    # These are explicit status rows for aggregator behavior, not fitted outputs.
    tasks = []
    results = {}
    values_by_lambda = {0.0: np.arange(100, dtype=np.float64) / 100.0, 0.5: 0.4 + np.arange(100, dtype=np.float64) / 50.0}
    for lambda_value, values in values_by_lambda.items():
        for replicate, value in enumerate(values):
            task_id = f"status-fixture-lambda{lambda_value:g}-rep{replicate:03d}"
            tasks.append({
                "task_id": task_id, "card_id": "B1-CAL-2", "template": "6_1",
                "k_bracket": "K_AR095", "lambda": lambda_value, "replicate": replicate,
            })
            results[task_id] = {"status": "completed", "delta_cycle_equal_mean": float(value), "failure_status": None}

    complete = calibration_runner._aggregate_card2(tasks, results)
    contrast = complete["predeclared_g_contrasts"]["6_1|K_AR095"]
    values0, values5 = values_by_lambda[0.0], values_by_lambda[0.5]
    expected_mcse = math.sqrt(np.var(values0, ddof=1) / 100 + np.var(values5, ddof=1) / 100)
    assert contrast["status"] == "estimable"
    assert contrast["g"] == pytest.approx(float(np.mean(values5) - np.mean(values0)), abs=1e-14)
    assert contrast["independent_arm_mcse"] == pytest.approx(expected_mcse, abs=1e-14)
    assert contrast["paired_mcse_used"] is False

    failed_id = "status-fixture-lambda0.5-rep017"
    incomplete_results = dict(results)
    incomplete_results[failed_id] = {
        "status": "failed", "delta_cycle_equal_mean": None,
        "failure_status": "selected_final_fit_failure",
    }
    incomplete = calibration_runner._aggregate_card2(tasks, incomplete_results)
    incomplete_contrast = incomplete["predeclared_g_contrasts"]["6_1|K_AR095"]
    arm = incomplete["arms"]["6_1|K_AR095|lambda=0.5"]
    assert incomplete_contrast["status"] == "not_estimable"
    assert incomplete_contrast["g"] is None
    assert arm["replicate_distribution"]["status"] == "incomplete_descriptive_only"
    assert arm["replicate_distribution"]["valid_denominator"] == 99
    assert arm["replicate_distribution"]["failed_or_nonfinite"] == 1
    assert arm["failures"] == [{
        "replicate": 17, "status": "selected_final_fit_failure", "task_id": failed_id,
    }]
