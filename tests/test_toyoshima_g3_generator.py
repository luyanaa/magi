from __future__ import annotations

import numpy as np

from brain_moe_pinn.diagnostics.toyoshima_g3_generator import (
    select_matched_starts,
    simulate_original_stochastic_free_run,
    simulate_refinement_level,
)
from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    SpectralTransitionModel,
    _noise_at_level,
    batch_from_segment,
)
from brain_moe_pinn.tools.audit_toyoshima_g3_generator import _per_macro_step_summary


def _constant_ou_m2() -> SpectralTransitionModel:
    feature_count = 4
    model = SpectralTransitionModel(
        "M2_nonlinear_kda", seed=7, n_features=feature_count,
        ridge=1.0, fit_mode="shared_generator")
    constant_feature = np.sqrt(2.0 / feature_count)
    model.params = {
        "input_center": np.zeros(19),
        "input_scale": np.ones(19),
        "rff_weights": np.zeros((19, feature_count)),
        "rff_phase": np.zeros(feature_count),
        "phi_center": np.full(feature_count, constant_feature),
        "phi_scale": np.ones(feature_count),
        "target_center": np.zeros(14),
        "mean_coef": np.zeros((feature_count, 14)),
        "variance_floor": np.full(14, 1e-8),
        "logvar_center": np.full(14, np.log(0.4)),
        "logvar_coef": np.zeros((feature_count, 14)),
        "correlation": np.eye(14),
    }
    model.calibration_scale = 1.0
    return model


def _support(threshold: float = 1e6) -> dict[str, np.ndarray | float]:
    return {
        "center": np.zeros(14),
        "inverse_covariance": np.eye(14),
        "threshold": threshold,
    }


def test_matched_starts_keep_each_rollout_inside_one_trial_and_reuse_controls():
    segment = {
        "z": np.arange(20 * 14, dtype=np.float64).reshape(20, 14),
        "stimulus": np.linspace(-1.0, 1.0, 20),
        "trial_intervals": np.asarray([[0, 10], [10, 20]], dtype=np.int64),
        "dt_s": np.asarray(1.0),
        "embed_width_frames": np.asarray(1),
        "raw_start_frame": np.asarray(0),
        "raw_end_frame": np.asarray(20),
    }
    batch = batch_from_segment(
        segment, lag_frames=2, history_count=1, control_knots=5)
    selected = select_matched_starts(
        segment, batch, requested_rollout_steps=3)

    assert selected["status"] == "scored"
    assert selected["rollout_steps"] == 3
    assert [row["trial_id"] for row in selected["start_records"]] == [0, 1]
    controls = selected["control_paths"]
    batch_controls = {
        int(start): path for start, path in zip(
            batch.start_occurrence_indices, batch.control_path)
    }
    for start_index, record in enumerate(selected["start_records"]):
        start = record["start_occurrence_index"]
        lo, hi = segment["trial_intervals"][record["trial_id"]]
        for step in range(selected["rollout_steps"]):
            occurrence = start + step * batch.lag_frames
            target = occurrence + batch.lag_frames
            assert lo <= occurrence < target < hi
            np.testing.assert_array_equal(
                controls[step, start_index], batch_controls[occurrence])


def test_refinement_matches_model_draw_and_exact_ou_solution():
    model = _constant_ou_m2()
    initial = np.linspace(-1.0, 1.0, 14)[None, :]
    horizon_s = 0.4
    rollout_steps = 2
    path_count = 2
    controls = np.zeros((rollout_steps, 1, 5), dtype=np.float64)
    base_noise = np.random.default_rng(19).standard_normal(
        (rollout_steps, 1, path_count, 32, 14))
    support = _support()
    fixed_diffusion = 0.4 * np.eye(14)
    records = [{"trial_id": 0, "start_occurrence_index": 3}]

    deterministic_terminals = []
    for level in (1, 2, 4, 8, 16, 32):
        _, terminal = simulate_refinement_level(
            model, initial, controls, horizon_s, path_count, support,
            fixed_diffusion, base_noise, level, "deterministic", records)
        deterministic_terminals.append(terminal)
    expected = np.exp(-0.7 * horizon_s * rollout_steps) * initial[0]
    for terminal in deterministic_terminals:
        np.testing.assert_allclose(terminal[0, 0], expected, rtol=1e-12, atol=1e-12)

    model.calibration_scale = 3.0
    noise_by_macro = [
        _noise_at_level(base_noise[step], 1, horizon_s, kda=True).reshape(
            path_count, 14)
        for step in range(rollout_steps)
    ]
    _, original_terminal = simulate_original_stochastic_free_run(
        model, initial, controls, horizon_s, path_count, support,
        noise_by_macro, records)
    _, m1_terminal = simulate_refinement_level(
        model, initial, controls, horizon_s, path_count, support,
        fixed_diffusion, base_noise, 1, "state_dependent_diffusion", records)
    _, m32_terminal = simulate_refinement_level(
        model, initial, controls, horizon_s, path_count, support,
        fixed_diffusion, base_noise, 32, "state_dependent_diffusion", records)
    _, uncalibrated_terminal = simulate_refinement_level(
        model, initial, controls, horizon_s, path_count, support,
        fixed_diffusion, base_noise, 32,
        "state_dependent_diffusion_uncalibrated", records)
    _, fixed_terminal = simulate_refinement_level(
        model, initial, controls, horizon_s, path_count, support,
        fixed_diffusion, base_noise, 32, "fixed_train_diffusion", records)

    np.testing.assert_allclose(m1_terminal, original_terminal, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m32_terminal, m1_terminal, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fixed_terminal, uncalibrated_terminal,
                               rtol=1e-10, atol=1e-10)
    assert not np.allclose(uncalibrated_terminal, m32_terminal)


def test_support_exit_records_initial_out_of_support_state_at_step_zero():
    model = _constant_ou_m2()
    initial = np.ones((1, 14), dtype=np.float64)
    controls = np.zeros((1, 1, 5), dtype=np.float64)
    base_noise = np.zeros((1, 1, 2, 32, 14), dtype=np.float64)
    report, _ = simulate_refinement_level(
        model, initial, controls, 0.2, 2, _support(threshold=0.1),
        0.4 * np.eye(14), base_noise, 1, "deterministic",
        [{"trial_id": 0, "start_occurrence_index": 0}])

    assert report["first_support_exit"]["by_start"][0][
        "first_exit_step_values"] == [0, 0]
    assert report["terminal_support_exit_fraction"] == 1.0

def test_macro_step_summary_aggregates_substeps_without_losing_peak_metrics():
    metric_names = (
        "state_norm",
        "generator_drift_norm",
        "train_support_mahalanobis",
        "predicted_diffusion_trace",
        "predicted_diffusion_max_eigenvalue",
        "used_diffusion_trace",
        "used_diffusion_max_eigenvalue",
    )

    def row(substep: int, value: float, exit_count: int) -> dict[str, object]:
        metrics = {
            name: {
                "mean": value,
                "p95": value + 1.0,
                "max": value + 2.0,
                "nonfinite_count": 0,
            }
            for name in metric_names
        }
        return {
            "macro_step": 2,
            "substep": substep,
            "elapsed_time_s": substep * 0.1,
            **metrics,
            "support_exit_count": exit_count,
            "support_exit_fraction": exit_count / 4.0,
            "first_support_exit_fraction_by_this_step": exit_count / 4.0,
        }

    (summary,) = _per_macro_step_summary([row(3, 2.0, 1), row(4, 4.0, 2)])

    assert summary["substep_count"] == 2
    assert summary["substep_range"] == [3, 4]
    assert summary["elapsed_time_s"] == 0.4
    assert summary["state_norm"]["mean_over_internal_steps"] == 3.0
    assert summary["state_norm"]["max_internal_step_p95"] == 5.0
    assert summary["state_norm"]["max"] == 6.0
    assert summary["max_support_exit_count"] == 2
    assert summary["max_support_exit_fraction"] == 0.5
    assert summary["cumulative_first_support_exit_fraction"] == 0.5
