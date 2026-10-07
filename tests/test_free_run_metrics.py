"""Tests for the free-run metric suite (diagnostics/free_run_metrics.py).

The suite is numpy-only offline bookkeeping; these tests are hermetic and
run without torch.  File-path loading follows the repo convention (module
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


frm = _load("frm_mod", "diagnostics/free_run_metrics.py")

rng = np.random.default_rng(0)


def _ar1(n, rho, scale=1.0, n_comp=3):
    x = np.zeros((n, n_comp))
    for c in range(n_comp):
        for t in range(1, n):
            x[t, c] = rho * x[t - 1, c] + scale * rng.standard_normal()
    return x


def test_corr_matrix_mse_identical_zero():
    x = _ar1(500, 0.9)
    assert frm.corr_matrix_mse(x, x) < 1e-10


def test_corr_matrix_mse_white_vs_ar_different():
    x = _ar1(500, 0.9)
    w = rng.standard_normal(x.shape)
    # white noise across columns ~ uncorrelated; AR(0.9) shared slow drift
    # across components only via common noise? build shared-signal case:
    common = _ar1(500, 0.95, n_comp=1)[:, 0]
    x2 = np.stack([common + rng.standard_normal(500),
                   common + rng.standard_normal(500),
                   common + rng.standard_normal(500)], axis=1)
    w2 = rng.standard_normal(x2.shape)
    m_ar = frm.corr_matrix_mse(x2, x2[:, ::-1])  # permuted same cols
    m_wn = frm.corr_matrix_mse(x2, w2)
    assert m_ar < 0.05 and m_wn > 0.1


def test_variance_ratio():
    x = _ar1(500, 0.8, scale=2.0)
    doubled = 2.0 * x
    out = frm.variance_ratio(x, doubled)
    assert out["mean"] == pytest.approx(4.0, rel=0.05)
    assert out["max"] == pytest.approx(4.0, rel=0.05)


def test_variance_ratio_mismatch_raises():
    with pytest.raises(ValueError):
        frm.variance_ratio(np.zeros((100, 2)), np.zeros((100, 3)))


def test_autocorr_white_vs_persistent():
    x = _ar1(800, 0.9)
    w = rng.standard_normal(x.shape)
    # calibrate white to same variance so a variance-only check would pass
    w = w * (x.std(axis=0) / w.std(axis=0))[None, :]
    out = frm.autocorr_profile_mse(x, w, max_lag=100)
    assert out["mse"] > 0.03
    same = frm.autocorr_profile_mse(x, x, max_lag=100)
    assert same["mse"] < 1e-10
    # timescale marker: persistent AR zero-crossing much later than white's
    assert out["lag_of_first_zero_real"] > 5
    assert out["lag_of_first_zero_gen"] <= 2


def test_state_path_stats_and_chatter():
    # path with long dwells: 50 x state0, 50 x state1, 50 x state0
    stable = np.concatenate([np.full(50, 0), np.full(50, 1), np.full(50, 0)])
    st = frm.state_path_stats(stable)
    assert st["n_switches"] == 2
    assert st["mean_dwell"] == pytest.approx(50.0)
    assert st["chattering_fraction"] == 0.0
    # chattering path: alternating every frame
    chat = np.tile([0, 1], 75)
    ct = frm.state_path_stats(chat)
    assert ct["chattering_fraction"] == 1.0
    assert ct["switch_rate"] > 0.9
    assert frm.chattering_index(stable) == 0.0
    assert frm.chattering_index(chat) == 1.0


def test_suite_with_states_and_dt():
    real = _ar1(400, 0.85)
    gen = _ar1(400, 0.85)
    s_real = np.concatenate([np.full(100, i % 2) for i in range(4)])
    s_gen = s_real.copy()
    out = frm.run_free_run_suite(real, gen, s_real, s_gen, dt=0.25)
    assert set(out) >= {"corr_matrix_mse", "variance_ratio", "autocorr",
                        "state_real", "state_gen", "dwell_mean_ratio",
                        "switch_rate_ratio", "chatter_diff",
                        "mean_dwell_s_real", "mean_dwell_s_gen"}
    assert out["corr_matrix_mse"] < 0.05
    assert out["chatter_diff"] == 0.0
    # dt conversion: 100 frames at 4 fps = 25 s
    assert out["mean_dwell_s_real"] == pytest.approx(25.0)


def test_short_input_raises():
    with pytest.raises(ValueError):
        frm.corr_matrix_mse(np.zeros((2, 4)), np.zeros((2, 4)))


def test_tderica_biological_report_uses_neighbor_toolbox(tmp_path):
    real = _ar1(80, 0.8, n_comp=3)
    generated = real.copy()
    report = frm.tderica_biological_report(
        real, generated, dt_s=0.25,
        tderica_path=str(ROOT.parent / "TDE-RICA"),
        include_d3=False,
    )
    assert report["dt_s"] == pytest.approx(0.25)
    assert report["native"]["corr_matrix_mse"] < 1e-10
    assert report["tderica"] is not None
    assert report["tderica"]["distribution"]["wasserstein_global"] < 1e-10

def test_tderica_biological_report_handles_long_trajectory():
    real = _ar1(1100, 0.8, n_comp=2)
    report = frm.tderica_biological_report(
        real, real.copy(), dt_s=0.25,
        tderica_path=str(ROOT.parent / "TDE-RICA"),
        include_d3=False,
    )
    assert report["tderica"]["time_alignment"]["frechet_distance"] < 1e-10


def test_tderica_biological_report_requires_physical_clock():
    real = _ar1(20, 0.8, n_comp=2)
    with pytest.raises(ValueError, match="dt_s"):
        frm.tderica_biological_report(real, real, dt_s=0.0)

def test_pareto_front_and_threshold_status():
    reports = [
        {"metrics": {"w1": 0.2, "kl": 4.0, "corr": 0.2}},
        {"metrics": {"w1": 0.1, "kl": 3.0, "corr": 0.2}},
        {"metrics": {"w1": 0.3, "kl": 3.0, "corr": 0.3}},
    ]
    directions = {"w1": "min", "kl": "min", "corr": "max"}
    assert frm.pareto_front(reports, directions) == [1, 2]
    assert frm.pareto_dominates(
        reports[1]["metrics"], reports[0]["metrics"], directions)
    status = frm.threshold_status(
        {"w1": 0.04, "kl": 4.9, "kernel": 0.8, "std": 0.95},
        {"w1": {"max": 0.05}, "kl": {"max": 5.0},
         "kernel": {"max": 1.0}, "std": {"min": 0.8, "max": 1.2}},
    )
    assert all(status.values())

def test_free_run_metric_vector_uses_aggregate_and_nested_values():
    report = {
        "aggregate": {
            "raw_std_ratio": {"mean": 0.94},
            "native_corr_matrix_mse": {"mean": 0.04},
        },
        "tderica": {
            "distribution": {"wasserstein_global": 0.029,
                              "kl_divergence": [3.5]},
            "dynamics": {"kernel_transition": 0.09},
        },
        "real_occurrence_lag1": 0.95,
        "generated_occurrence_lag1": 0.90,
    }
    metrics = frm.free_run_metric_vector(report)
    assert metrics["raw_std_error"] == pytest.approx(0.06)
    assert metrics["w1"] == pytest.approx(0.029)
    assert metrics["kl_mean"] == pytest.approx(3.5)
    assert metrics["kernel_transition"] == pytest.approx(0.09)
    assert metrics["occurrence_lag1_gap"] == pytest.approx(0.05)

def test_pareto_selection_returns_non_dominated_compromise():
    from tools.tderica_free_run import select_pareto_checkpoint
    reports = [
        {"checkpoint": "a", "metrics": {"raw_std_error": 0.1, "w1": 0.2,
                                            "kl_mean": 2.0, "kernel_transition": 0.2,
                                            "occurrence_lag1_gap": 0.1,
                                            "native_corr_matrix_mse": 0.1}},
        {"checkpoint": "b", "metrics": {"raw_std_error": 0.2, "w1": 0.1,
                                            "kl_mean": 1.0, "kernel_transition": 0.3,
                                            "occurrence_lag1_gap": 0.2,
                                            "native_corr_matrix_mse": 0.2}},
        {"checkpoint": "c", "metrics": {"raw_std_error": 0.3, "w1": 0.3,
                                            "kl_mean": 3.0, "kernel_transition": 0.4,
                                            "occurrence_lag1_gap": 0.3,
                                            "native_corr_matrix_mse": 0.3}},
    ]
    selected = select_pareto_checkpoint(reports)
    assert selected["pareto_checkpoints"] == ["a", "b"]
    assert selected["compromise_checkpoint"] in {"a", "b"}

def test_fixed_basis_loader_validates_names_and_common_baseline_summary(tmp_path):
    from tools.tderica_free_run import (
        _compare_metric_reports, _load_fixed_basis,
    )

    basis_path = tmp_path / "basis.npz"
    np.savez(
        basis_path,
        coeffEmbed2=np.zeros((2, 3, 2)),
        strNamesOrdered=np.array(["A", "B"]),
    )
    coeff, names = _load_fixed_basis(basis_path)
    assert coeff.shape == (2, 3, 2)
    assert names == ["A", "B"]

    model = {
        "native": {
            "corr_matrix_mse": 0.2,
            "autocorr": {"mse": 0.3},
            "variance_ratio": {"log_rmse": 0.4},
        },
        "tderica": {
            "distribution": {
                "wasserstein_global": 0.2,
                "wasserstein_per_component": [0.1, 0.3],
                "kl_divergence": [2.0, 4.0],
            },
            "time_alignment": {
                "cosine_diagonal_mean": 0.5,
                "cosine_global_mean": 0.6,
            },
        },
    }
    baseline = {
        "native": {
            "corr_matrix_mse": 0.5,
            "autocorr": {"mse": 0.6},
            "variance_ratio": {"log_rmse": 0.7},
        },
        "tderica": {
            "distribution": {
                "wasserstein_global": 0.8,
                "wasserstein_per_component": [0.7, 0.9],
                "kl_divergence": [6.0, 8.0],
            },
            "time_alignment": {
                "cosine_diagonal_mean": 0.2,
                "cosine_global_mean": 0.3,
            },
        },
    }
    comparison = _compare_metric_reports(model, baseline)
    assert comparison["projection_contract"] == "same_fixed_basis"
    assert comparison["model_minus_baseline"]["tderica_w1"] == pytest.approx(-0.6)
    assert comparison["model_minus_baseline"]["tderica_kl_mean"] == pytest.approx(-4.0)
    assert comparison["model_minus_baseline"]["tderica_cosine_global_mean"] == pytest.approx(0.3)

    duplicate_path = tmp_path / "duplicate.npz"
    np.savez(
        duplicate_path,
        coeffEmbed2=np.zeros((2, 3, 2)),
        strNamesOrdered=np.array(["A", "A"]),
    )
    with pytest.raises(ValueError, match="unique"):
        _load_fixed_basis(duplicate_path)

    nonfinite_path = tmp_path / "nonfinite.npz"
    np.savez(
        nonfinite_path,
        coeffEmbed2=np.array([[[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0]]]),
        strNamesOrdered=np.array(["A", "B"]),
    )
    with pytest.raises(ValueError, match="finite"):
        _load_fixed_basis(nonfinite_path)

def test_fixed_projection_uses_shared_finite_channel_mask():
    from tools.tderica_free_run import (
        _fixed_components, _fixed_valid_channels,
    )

    coeff = np.zeros((1, 3, 2))
    coeff[0, :, 0] = 1.0
    signal = np.arange(20, dtype=float).reshape(10, 2)
    signal[:, 1] = np.nan
    toolbox = ROOT.parent / "TDE-RICA"
    valid = _fixed_valid_channels(signal, coeff, toolbox)
    assert valid.tolist() == [True, False]
    components = _fixed_components(
        signal, coeff, toolbox, valid_channels=valid)
    assert components.shape == (8, 1)
    assert np.isfinite(components).all()


def test_sde_transition_diagnostics_reports_sampler_health_not_data_residuals():
    initial = np.zeros((1, 2))
    means = np.array([
        [[[1.0, 0.0]]],
        [[[1.0, 0.0]]],
    ])
    samples = np.array([
        [[[2.0, 0.0]]],
        [[[0.0, 0.0]]],
    ])
    factors = np.zeros((2, 1, 1, 2, 1))
    factors[:, :, :, 0, 0] = 0.3
    diagonal_std = np.zeros_like(samples)
    diagonal_std[:, :, :, 0] = 0.4

    result = frm.sde_transition_diagnostics(
        initial,
        samples,
        means,
        factors,
        diagonal_std,
        np.array([[1.0], [0.0]]),
    )

    assert result["sde_factor_basis_gram_drift"] == pytest.approx(0.0)
    assert result["sampler_drift_increment_rms"] == pytest.approx(
        np.sqrt(0.5))
    assert result["sampler_noise_increment_rms"] == pytest.approx(
        np.sqrt(0.5))
    assert result["sampler_noise_to_drift_rms_ratio"] == pytest.approx(1.0)
    assert result["sde_trace_q"] == pytest.approx(0.25)
    assert result["sde_diffusion_rms"] == pytest.approx(np.sqrt(0.125))
    assert result["sampler_standardized_noise_rms"] == pytest.approx(
        np.sqrt(2.0))
    assert "sde_standardized_innovation_rms" not in result
    drifted = frm.sde_transition_diagnostics(
        initial,
        samples,
        means,
        factors,
        diagonal_std,
        np.array([[2.0], [0.0]]),
    )
    assert drifted["sde_factor_basis_gram_drift"] == pytest.approx(3.0)


def test_sampler_noise_autocorrelation_uses_dt_scaled_marginal_variance():
    innovations = np.tile(
        np.array([2.0, -2.0, 2.0, -2.0]).reshape(1, 1, 4, 1),
        (2, 1, 1, 1),
    )
    result = frm.sde_transition_diagnostics(
        np.zeros((1, 1)),
        innovations,
        np.zeros_like(innovations),
        np.ones((2, 1, 4, 1, 1)),
        np.zeros_like(innovations),
        np.ones((1, 1)),
        dt=np.array([4.0]),
    )

    assert result["sampler_standardized_noise_rms"] == pytest.approx(1.0)
    assert result["sampler_noise_lag_autocorr_rms_1"] == pytest.approx(1.0)
    assert result["sampler_noise_lag_autocorr_rms_2"] == pytest.approx(1.0)
    assert "sampler_noise_lag_autocorr_rms_4" not in result
    assert result["sampler_noise_autocorrelation_available_lags"] == [1, 2]


def test_sampler_noise_acf_reports_only_estimable_eight_step_lags():
    innovations = np.arange(8, dtype=np.float32).reshape(1, 1, 8, 1)
    result = frm.sde_transition_diagnostics(
        np.zeros((1, 1)),
        innovations,
        np.zeros_like(innovations),
        np.ones((1, 1, 8, 1, 1)),
        np.zeros_like(innovations),
        np.ones((1, 1)),
    )

    assert result["sampler_noise_autocorrelation_available_lags"] == [
        1, 2, 4,
    ]
    assert "sampler_noise_lag_autocorr_rms_8" not in result


def test_encoded_transition_residual_uses_trusted_diagonal_endpoint_variance():
    endpoint_samples = np.array([
        [[[-1.0, -2.0]]],
        [[[0.0, 0.0]]],
        [[[1.0, 2.0]]],
    ])
    result = frm.encoded_transition_residual_diagnostics(
        observed_next_states=np.array([[[2.0, 4.0]]]),
        predictive_endpoint_samples=endpoint_samples,
    )

    assert result[
        "encoded_transition_residual_trusted_standardized_rms"
    ] == pytest.approx(2.0)
    assert result["encoded_transition_residual_raw_rms"] == pytest.approx(
        np.sqrt(10.0))
    assert result[
        "encoded_transition_residual_predictive_variance_mean"
    ] == pytest.approx(2.5)
    assert result["encoded_transition_residual_predictive_sample_count"] == 3
    assert result["encoded_transition_residual_transition_count"] == 1
    assert result[
        "encoded_transition_residual_valid_dimension_fraction"
    ] == pytest.approx(1.0)
    assert result[
        "encoded_transition_residual_predictive_std_median"
    ] == pytest.approx(1.5)
    assert result[
        "encoded_transition_residual_predictive_std_p05"
    ] == pytest.approx(1.05)
    assert result[
        "encoded_transition_residual_predictive_std_p95"
    ] == pytest.approx(1.95)
    assert result["encoded_transition_residual_available_lags"] == []
    assert "encoded_transition_residual_lag_autocorr_rms_1" not in result


def test_encoded_transition_residual_excludes_untrusted_low_std_coordinates():
    endpoint_samples = np.array([
        [[[0.0, -1.0]]],
        [[[1e-7, 1.0]]],
    ])
    result = frm.encoded_transition_residual_diagnostics(
        observed_next_states=np.array([[[10.0, 2.0]]]),
        predictive_endpoint_samples=endpoint_samples,
        sigma_min=1e-6,
    )

    assert result[
        "encoded_transition_residual_valid_dimension_count"
    ] == 1
    assert result[
        "encoded_transition_residual_valid_dimension_fraction"
    ] == pytest.approx(0.5)
    assert result[
        "encoded_transition_residual_trusted_standardized_rms"
    ] == pytest.approx(np.sqrt(2.0))


def test_encoded_transition_residual_returns_null_without_trusted_dimensions():
    endpoint_samples = np.array([
        [[[0.0], [0.0]]],
        [[[1e-7], [1e-7]]],
    ])
    result = frm.encoded_transition_residual_diagnostics(
        observed_next_states=np.ones((1, 2, 1)),
        predictive_endpoint_samples=endpoint_samples,
        sigma_min=1e-6,
    )

    assert result[
        "encoded_transition_residual_valid_dimension_fraction"
    ] == 0.0
    assert result[
        "encoded_transition_residual_trusted_standardized_rms"
    ] is None
    assert result[
        "encoded_transition_residual_lag_autocorr_rms_1"
    ] is None


def test_sde_rate_powers_are_invariant_to_substep_duration():
    def diagnostics(step_dt):
        drift_rate = 2.0
        endpoints = np.arange(1, 5, dtype=float) * drift_rate * step_dt
        z_next = endpoints.reshape(1, 1, 4, 1)
        return frm.sde_transition_diagnostics(
            np.zeros((1, 1)),
            z_next,
            z_next.copy(),
            np.zeros((1, 1, 4, 1, 1)),
            np.ones_like(z_next),
            np.ones((1, 1)),
            dt=np.array([step_dt]),
        )

    coarse = diagnostics(1.0)
    refined = diagnostics(0.25)
    assert coarse["sde_drift_power_pf"] == pytest.approx(4.0)
    assert refined["sde_drift_power_pf"] == pytest.approx(4.0)
    assert coarse["sde_trace_q"] == pytest.approx(1.0)
    assert refined["sde_trace_q"] == pytest.approx(1.0)


def test_encoded_transition_residual_requires_two_endpoint_samples():
    with pytest.raises(ValueError, match="at least two endpoint samples"):
        frm.encoded_transition_residual_diagnostics(
            observed_next_states=np.zeros((1, 1, 2)),
            predictive_endpoint_samples=np.zeros((1, 1, 1, 2)),
        )
