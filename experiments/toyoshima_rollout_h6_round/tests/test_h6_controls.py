"""Unit tests for Toyoshima H6 origin support, 7 deterministic controls, anti-leakage, and scoring boundaries."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_direct_6h_card as h6_direct
import h6_error_decomposition
import h6_tonic_slow_baseline_card as h6_tonic
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c5_ito_consistent_state_card as h6_c5
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_c7_clean_redesign_card as h6_c7
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c9_self_contained_kimi_ttt_card as h6_c9
import h6_c10_closed_loop_fullz_ttt_card as h6_c10
import h6_c11_closed_loop_surprise_ttt_card as h6_c11
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c12_inphase_structural_ttt_card as h6_c12
import runner


def test_h6_origin_support_and_not_reusing_b1_h2() -> None:
    protocol, _ = h6_core.load_protocol()
    expected = protocol["target_and_support"]["expected_test_origin_counts_by_cycle"]
    param_dir = h6_core.ROOT / str(protocol["frozen_models"]["parameter_directory"])

    for record_id, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{record_id}_fold_{fold}"
        params = h6_core.strict_json_load(param_dir / f"record_{record_id}_outer_{fold}_parameters.json")
        edges = params["cycle_edges_frame"]
        test_cycles = params["final_test_cycles"]
        origins, cycle_ids, per_cycle = h6_core.enumerate_h6_origins(edges, test_cycles)

        assert int(origins.size) == int(expected[key]["total"])
        assert per_cycle == {str(k): int(v) for k, v in expected[key]["cycles"].items()}
        # Contrast explicitly against B1 H2 support (b - 58), verifying H6 uses b - 174 and differs.
        b_end = int(edges[int(test_cycles[1])])
        assert int(origins[-1]) == b_end - 175
        with np.load(param_dir / f"record_{record_id}_outer_{fold}_test_artifacts.npz", allow_pickle=False) as b1_npz:
            b1_origins = np.asarray(b1_npz["origins"], dtype=np.int64)
            assert int(b1_origins.size) > int(origins.size)
            assert int(b1_origins[-1]) == b_end - 59
            assert set(origins.tolist()).issubset(set(b1_origins.tolist()))
            assert int(cycle_ids[0]) == int(test_cycles[0])


def test_all_seven_deterministic_controls() -> None:
    report = h6_core.run_verification()
    assert report["status"] == "passed"
    assert report["real_calcium_payload_decoded"] is False
    for name, section in report["controls"].items():
        assert section["status"] == "passed", f"control {name} did not pass"

    lag3 = report["controls"]["negative_lag3"]
    assert math.isclose(lag3["lambda_0"]["true_M3_expected_coeff"], 0.0, abs_tol=1e-15)
    assert math.isclose(lag3["lambda_0.5"]["true_M3_expected_coeff"], 5.0 / 12.0, abs_tol=1e-14)
    assert not math.isclose(lag3["lambda_0.5"]["true_M3_expected_coeff"], 0.5, abs_tol=1e-3)
    assert math.isclose(lag3["lambda_0.5"]["projected_order2_M3_max_abs"], 0.0, abs_tol=1e-15)

    var2 = report["controls"]["positive_var2"]
    assert var2["transpose_error_detectable"] is True
    assert var2["cov_x2_x1_transpose_asymmetry"] > 1e-3


def test_positive_var2_catches_block_transpose_error() -> None:
    A1 = np.diag([0.25, 0.20, 0.15])
    A2 = np.diag([0.08, 0.05, 0.03])
    Q = np.asarray([[1.0, 0.2, -0.1], [0.2, 1.0, 0.15], [-0.1, 0.15, 1.0]], dtype=np.float64)
    _, cov_rec = h6_core.propagate_var2_six_step_recursive(A1, A2, Q, np.ones(3), -np.ones(3), np.zeros((6, 3)))
    c21_later_by_earlier = cov_rec[3:6, 0:3]
    c12_earlier_by_later = cov_rec[0:3, 3:6]
    assert np.max(np.abs(c21_later_by_earlier - A1 @ Q)) < 1e-14
    assert np.max(np.abs(c12_earlier_by_later - A1 @ Q)) > 1e-3


def test_nonorthogonal_chart_jacobian_sign() -> None:
    M = np.asarray([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3], [0.1, 0.0, 1.0]], dtype=np.float64)
    c = np.asarray([0.2, -0.4, 0.1], dtype=np.float64)
    mu_s = np.zeros(3, dtype=np.float64)
    Q = np.eye(3, dtype=np.float64)
    s = np.asarray([0.5, -0.3, 0.2], dtype=np.float64)
    x = M.T @ s + c
    log_ps = float(h6_core.b1_core._logpdf_cholesky(s[None, :], mu_s[None, :], np.linalg.cholesky(Q))[0])
    log_px = float(h6_core.b1_core._logpdf_cholesky(x[None, :], c[None, :], np.linalg.cholesky(M.T @ Q @ M))[0])
    _, logabsdet = np.linalg.slogdet(M)
    assert abs(log_px - (log_ps - float(logabsdet))) < 1e-13
    assert abs(log_px - log_ps) > 1e-3  # omitting Jacobian fails


def test_synthetic_h6_anti_leakage_and_clock_k2_execution() -> None:
    """Verify future frame perturbation leaves all rollout predictions and expected moments bit-for-bit identical."""
    protocol, _ = h6_core.load_protocol()
    param_dir = h6_core.ROOT / str(protocol["frozen_models"]["parameter_directory"])
    params = h6_core.strict_json_load(param_dir / "record_4_outer_1_parameters.json")
    assert params["fit_heads"]["clock_h"]["model"]["components"] == 2

    rng = np.random.Generator(np.random.PCG64(777))
    y_base = rng.standard_normal((6000, 58)) * 0.2
    u_nom = rng.standard_normal(6000) * 0.1

    with np.load(param_dir / "record_4_outer_1_test_artifacts.npz", allow_pickle=False) as b1_npz:
        b1_arrays = {k: np.asarray(b1_npz[k]) for k in b1_npz.files}

    sum_a, arr_a = h6_core.evaluate_fold_h6(
        y_frames_by_channels=y_base,
        u_nom=u_nom,
        parameters=params,
        b1_test_arrays=b1_arrays,
        protocol=protocol,
        record_id="4",
        fold=1,
        draws_per_block=16,
    )

    # Perturb every frame strictly after the first H6 origin u0!
    u0 = int(arr_a["origins"][0])
    y_perturbed = y_base.copy()
    y_perturbed[u0 + 1 :] += 50.0

    sum_b, arr_b = h6_core.evaluate_fold_h6(
        y_frames_by_channels=y_perturbed,
        u_nom=u_nom,
        parameters=params,
        b1_test_arrays=b1_arrays,
        protocol=protocol,
        record_id="4",
        fold=1,
        draws_per_block=16,
    )

    assert sum_a["status"] == "ok" and sum_b["status"] == "ok"
    # Prediction quantities at index 0 depend ONLY on (y[u0], y[u0-29], u_nom) -> bit-for-bit unchanged!
    assert np.array_equal(arr_a["state_exact_mean"][0], arr_b["state_exact_mean"][0])
    assert np.array_equal(arr_a["reference_mean_m"][0], arr_b["reference_mean_m"][0])
    assert np.array_equal(arr_a["state_expected_M"][0], arr_b["state_expected_M"][0])
    assert np.array_equal(arr_a["clock_expected_M"][0], arr_b["clock_expected_M"][0])
    # Future observation targets and ES at index 0 MUST change when future frames are perturbed.
    assert not np.allclose(arr_a["observed_path"][0], arr_b["observed_path"][0])
    assert not math.isclose(float(arr_a["es_18d_state_h"][0]), float(arr_b["es_18d_state_h"][0]))


def test_negative_finite_sample_es_not_clipped_and_seeds_distinct() -> None:
    target = np.zeros(18, dtype=np.float64)
    draws_a = np.zeros((32, 18), dtype=np.float64)
    draws_b = np.ones((32, 18), dtype=np.float64)
    es, mcse = h6_core._energy_score_pairs(draws_a, draws_b, target)
    assert es < 0.0
    assert math.isclose(es, -0.5 * math.sqrt(18.0), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(mcse, 0.0, abs_tol=1e-15)

    seeds = {
        h6_core.derive_seed("TOYOSHIMA-H6-ROLLOUT", r, f, u, m, s)
        for r in ("4", "6")
        for f in (1, 2)
        for u in (3600, 3601)
        for m in ("state_h", "clock_product6")
        for s in ("A", "B")
    }
    assert len(seeds) == 32


def test_execution_guard_requires_explicit_execute_flag() -> None:
    pref = h6_core.ROUND_DIR / "latest_preflight.json"
    ver = h6_core.ROUND_DIR / "latest_verification.json"
    with pytest.raises(h6_core.H6Failure) as exc_info:
        runner.cmd_run(pref, ver, execute=False)
    assert exc_info.value.status == "execution_guard_failure"


def test_impulse_response_and_three_term_decomposition_identity() -> None:
    protocol, _ = h6_core.load_protocol()
    param_dir = h6_core.ROOT / str(protocol["frozen_models"]["parameter_directory"])
    params = h6_core.strict_json_load(param_dir / "record_4_outer_1_parameters.json")
    rng = np.random.Generator(np.random.PCG64(9001))
    y = rng.standard_normal((6000, 58)) * 0.25
    u_nom = rng.standard_normal(6000) * 0.15
    with np.load(param_dir / "record_4_outer_1_test_artifacts.npz", allow_pickle=False) as b1_npz:
        b1_arrays = {k: np.asarray(b1_npz[k]) for k in b1_npz.files}
    _, h6_arrays = h6_core.evaluate_fold_h6(
        y_frames_by_channels=y,
        u_nom=u_nom,
        parameters=params,
        b1_test_arrays=b1_arrays,
        protocol=protocol,
        record_id="4",
        fold=1,
        draws_per_block=8,
    )
    dec = h6_error_decomposition.analyze_fold_from_arrays(
        y_frames_by_channels=y,
        u_nom=u_nom,
        parameters=params,
        h6_artifacts=h6_arrays,
        protocol=protocol,
        record_id="4",
        fold=1,
        tolerance=1e-12,
    )
    assert dec["pathwise_reconstruction_max_abs_diff"] <= 1e-12
    assert dec["cov_reconstruction_max_abs_diff"] <= 1e-12
    for cyc, row in dec["per_cycle"].items():
        assert row["matrix_identity_max_abs_diff"] <= 1e-12
        for lag in range(4):
            assert row["residual_moment_gap_decomposition"][f"lag_{lag}"]["identity_max_abs_diff"] <= 1e-12


def test_direct_6h_driver_shape_and_values() -> None:
    rng = np.random.Generator(np.random.PCG64(314))
    u_nom = rng.standard_normal(6000)
    origins = np.asarray([3600, 3601, 3700], dtype=np.int64)
    d6h = h6_direct.build_driver_6h(u_nom, origins, 171.409, 171.409)
    assert d6h.shape == (3, 42)
    assert math.isclose(float(d6h[0, 0]), float(np.mean(u_nom[3600:3629])), abs_tol=1e-15)
    assert math.isclose(float(d6h[0, 4]), float(np.mean(u_nom[3600 + 4 * 29 : 3600 + 5 * 29])), abs_tol=1e-15)
    assert np.allclose(d6h[0, 5 : 5 + 29], u_nom[3745 : 3745 + 29], rtol=0.0, atol=1e-15)


def test_tonic_causality_and_debias_three_term_identity() -> None:
    protocol, _ = h6_core.load_protocol()
    param_dir = h6_core.ROOT / str(protocol["frozen_models"]["parameter_directory"])
    params = h6_core.strict_json_load(param_dir / "record_4_outer_1_parameters.json")
    rec_meta = protocol["source_identity"]["records"]["4"]
    first_frame = float(rec_meta["analysis_phase_round"]["first_frame"])
    half_period = float(rec_meta["analysis_phase_round"]["half_period_frames"])
    chart = h6_core.b1_core.PCAChart.from_json_dict(params["pca_chart"])
    state_model = h6_core.b1_core.ConditionalGMM.from_json_dict(params["fit_heads"]["state_h"]["model"])
    aff = h6_core.extract_state_k1_affine(state_model, float(params["fit_heads"]["state_h"]["temperature"]))

    rng = np.random.Generator(np.random.PCG64(4242))
    y_base = rng.standard_normal((6000, 58)) * 0.25
    u_nom = rng.standard_normal(6000) * 0.15
    origins, _, _ = h6_core.enumerate_h6_origins(params["cycle_edges_frame"], params["final_test_cycles"])
    u0 = int(origins[0])

    x_base = chart.transform(y_base)
    tonic_base = h6_tonic.causal_running_mean_174(x_base)
    b_hat_base = h6_tonic.causal_past_innovation_bias(x_base, u_nom, aff, first_frame, half_period, origins)

    y_pert = y_base.copy()
    y_pert[u0 + 1 :] += 30.0
    x_pert = chart.transform(y_pert)
    tonic_pert = h6_tonic.causal_running_mean_174(x_pert)
    b_hat_pert = h6_tonic.causal_past_innovation_bias(x_pert, u_nom, aff, first_frame, half_period, origins)

    # Strictly causal: values at frames <= u0 and pre-origin bias at u0 are bit-for-bit identical!
    assert np.array_equal(tonic_base[: u0 + 1], tonic_pert[: u0 + 1])
    assert np.array_equal(b_hat_base[0], b_hat_pert[0])

    # Also verify exact 3-term decomposition holds under causal debiasing alpha in {0.0, 0.5, 1.0}
    linv = h6_error_decomposition.build_impulse_response_matrix(aff.A, aff.B, h6_core.MACRO_STEPS)
    _, state_cov = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, np.zeros(3), np.zeros(3), np.zeros((6, 3)))
    n_orig = int(origins.size)
    targets = np.empty((n_orig, 6, 3), dtype=np.float64)
    mu_base = np.empty((n_orig, 6, 3), dtype=np.float64)
    innov_base = np.empty((n_orig, 6, 3), dtype=np.float64)
    for idx, u_val in enumerate(origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * 29 for j in range(6)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, 29, first_frame, half_period)
        offs = aff.b[None, :] + drv @ aff.G.T
        mu_18, _ = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x_base[u], x_base[u - 29], offs)
        mu_base[idx] = mu_18.reshape(6, 3)
        targets[idx] = np.stack([x_base[u + (j + 1) * 29] for j in range(6)], axis=0)
        pred_1 = offs + x_base[step_orig] @ aff.A.T + x_base[step_orig - 29] @ aff.B.T
        innov_base[idx] = targets[idx] - pred_1

    ones_stack = np.kron(np.ones((6, 1), dtype=np.float64), np.eye(3, dtype=np.float64))
    shift_18 = b_hat_base @ (linv @ ones_stack).T
    for alpha in (0.0, 0.5, 1.0):
        pred_alpha = (mu_base.reshape(n_orig, 18) + alpha * shift_18).reshape(n_orig, 6, 3)
        err_alpha = targets - pred_alpha
        innov_alpha = innov_base - alpha * b_hat_base[:, None, :]
        dec = h6_error_decomposition.decompose_cycle_second_moment(err_alpha[:50], innov_alpha[:50], linv, aff.Q, state_cov, tolerance=1e-12)
        assert dec["matrix_identity_max_abs_diff"] <= 1e-12
        for row in dec["per_step"]:
            assert row["trace_identity_abs_diff"] <= 1e-12


def test_orthogonal_complement_and_generic_var2_six_step_propagation() -> None:
    import h6_slow_subspace_card

    rng = np.random.default_rng(202611161)
    T, D_Y = 600, 12
    fit_sl = slice(0, 350)
    latent = np.cumsum(rng.normal(scale=0.1, size=(T, 5)), axis=0)
    loading = rng.normal(size=(5, D_Y))
    y_base = latent @ loading + rng.normal(scale=0.05, size=(T, D_Y))

    chart = h6_core.b1_core.PCAChart.fit(y_base[fit_sl])
    y_perp_base = h6_slow_subspace_card.compute_orthogonal_complement(y_base, chart)
    assert float(np.max(np.abs(y_perp_base @ chart.components))) <= 1e-11

    z_slow_base, w_slow_base = h6_slow_subspace_card.fit_slow_pca_perp_readout(y_perp_base, fit_sl, ds=2)
    y_pert = y_base.copy()
    y_pert[350:] += rng.normal(scale=5.0, size=(T - 350, D_Y))
    y_perp_pert = h6_slow_subspace_card.compute_orthogonal_complement(y_pert, chart)
    z_slow_pert, w_slow_pert = h6_slow_subspace_card.fit_slow_pca_perp_readout(y_perp_pert, fit_sl, ds=2)
    assert float(np.max(np.abs(w_slow_base - w_slow_pert))) == 0.0
    assert float(np.max(np.abs(z_slow_base[:350] - z_slow_pert[:350]))) == 0.0

    # For d=3, propagate_var2_six_step_generic must match h6_core.propagate_var2_six_step_recursive to < 1e-13.
    A3 = 0.55 * np.eye(3) + 0.05 * rng.normal(size=(3, 3))
    B3 = -0.15 * np.eye(3) + 0.02 * rng.normal(size=(3, 3))
    q_half3 = rng.normal(size=(3, 3))
    Q3 = 0.1 * (q_half3 @ q_half3.T + np.eye(3))
    x0_3 = rng.normal(size=3)
    xm_3 = rng.normal(size=3)
    off_3 = rng.normal(size=(6, 3))
    m_rec, c_rec = h6_core.propagate_var2_six_step_recursive(A3, B3, Q3, x0_3, xm_3, off_3)
    m_gen, c_gen = h6_slow_subspace_card.propagate_var2_six_step_generic(A3, B3, Q3, x0_3, xm_3, off_3)
    assert float(np.max(np.abs(m_rec - m_gen))) < 1e-13
    assert float(np.max(np.abs(c_rec - c_gen))) < 1e-13

    # For d=4, verify SPD 24D & 18D marginal covariance matches Monte Carlo sample moments.
    A4 = 0.50 * np.eye(4) + 0.04 * rng.normal(size=(4, 4))
    B4 = -0.12 * np.eye(4) + 0.02 * rng.normal(size=(4, 4))
    q_half4 = rng.normal(size=(4, 4))
    Q4 = 0.08 * (q_half4 @ q_half4.T + np.eye(4))
    chol_q4 = np.linalg.cholesky(Q4)
    x0_4 = rng.normal(size=4)
    xm_4 = rng.normal(size=4)
    off_4 = rng.normal(size=(6, 4))
    m_4, cov_4 = h6_slow_subspace_card.propagate_var2_six_step_generic(A4, B4, Q4, x0_4, xm_4, off_4)
    idx_18 = h6_slow_subspace_card._x_marginal_indices(4)
    np.linalg.cholesky(cov_4)
    np.linalg.cholesky(cov_4[np.ix_(idx_18, idx_18)])
    n_mc = 4000
    sim = np.empty((n_mc, 6, 4), dtype=np.float64)
    for n_i in range(n_mc):
        curr, prev = x0_4.copy(), xm_4.copy()
        for j in range(6):
            nxt = off_4[j] + A4 @ curr + B4 @ prev + chol_q4 @ rng.standard_normal(4)
            sim[n_i, j] = nxt
            prev, curr = curr, nxt
    sim_flat = sim.reshape(n_mc, 24)
    emp_cov = np.cov(sim_flat, rowvar=False, ddof=1)
    assert float(np.max(np.abs(np.mean(sim_flat, axis=0) - m_4))) < 0.05
    assert float(np.max(np.abs(emp_cov - cov_4))) < 0.08


def test_damped_debias_causality_and_three_term_identity() -> None:
    import h6_damped_debias_card
    import h6_error_decomposition

    manifest = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_rollout_h6_round" / "runs" / "rollout_h6_20261116T053253200676Z_f569117fe0" / "run_manifest.json")
    h6_proto, _ = h6_core.load_protocol()
    params = h6_core.strict_json_load(Path(manifest["frozen_model_parameters"]["4_fold_1"]["path"]))
    state_entry = params["fit_heads"]["state_h"]
    aff = h6_core.extract_state_k1_affine(
        h6_core.b1_core.ConditionalGMM.from_json_dict(state_entry["model"]),
        float(state_entry["temperature"]),
    )
    first_frame = float(h6_proto["source_identity"]["records"]["4"]["analysis_phase_round"]["first_frame"])
    half_period = float(h6_proto["source_identity"]["records"]["4"]["analysis_phase_round"]["half_period_frames"])
    edges = np.asarray(params["cycle_edges_frame"], dtype=np.int64)
    origins, _, _ = h6_core.enumerate_h6_origins(edges, [10, 12])

    rng = np.random.default_rng(202611162)
    n_frames = int(edges[-1])
    x_base = rng.normal(scale=0.8, size=(n_frames, 3))
    u_nom = np.sin(np.linspace(0.0, 30.0, n_frames))

    u_probe = int(origins[10])
    x_pert = x_base.copy()
    x_pert[u_probe + 1 :] += rng.normal(scale=25.0, size=(n_frames - (u_probe + 1), 3))

    for mode in ("flat_29", "ewma_29", "flat_174"):
        b_base = h6_damped_debias_card.causal_past_innovation_bias_general(x_base, u_nom, aff, first_frame, half_period, np.asarray([u_probe]), mode)
        b_pert = h6_damped_debias_card.causal_past_innovation_bias_general(x_pert, u_nom, aff, first_frame, half_period, np.asarray([u_probe]), mode)
        assert float(np.max(np.abs(b_base - b_pert))) == 0.0

    # Verify exact 3-term second-moment identity under damped bias propagation (gamma=0.5, alpha=0.6)
    b_hat_all = h6_damped_debias_card.causal_past_innovation_bias_general(x_base, u_nom, aff, first_frame, half_period, origins[:50], "flat_29")
    linv = h6_error_decomposition.build_impulse_response_matrix(aff.A, aff.B, h6_core.MACRO_STEPS)
    _, state_cov = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, np.zeros(3), np.zeros(3), np.zeros((6, 3)))

    targets = np.empty((50, 6, 3), dtype=np.float64)
    mu_base = np.empty((50, 6, 3), dtype=np.float64)
    innov_base = np.empty((50, 6, 3), dtype=np.float64)
    for idx, u_val in enumerate(origins[:50]):
        u = int(u_val)
        step_orig = np.asarray([u + j * 29 for j in range(6)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, 29, first_frame, half_period)
        offs = aff.b[None, :] + drv @ aff.G.T
        mu_18, _ = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x_base[u], x_base[u - 29], offs)
        mu_base[idx] = mu_18.reshape(6, 3)
        targets[idx] = np.stack([x_base[u + (j + 1) * 29] for j in range(6)], axis=0)
        pred_1 = offs + x_base[step_orig] @ aff.A.T + x_base[step_orig - 29] @ aff.B.T
        innov_base[idx] = targets[idx] - pred_1

    op = h6_damped_debias_card.damped_shift_operator(linv, gamma=0.5)
    pred_damped = (mu_base.reshape(50, 18) + 0.6 * (b_hat_all @ op.T)).reshape(50, 6, 3)
    err_damped = targets - pred_damped
    innov_damped = h6_damped_debias_card.damped_step_innovations(innov_base, b_hat_all, alpha=0.6, gamma=0.5)
    dec = h6_error_decomposition.decompose_cycle_second_moment(err_damped, innov_damped, linv, aff.Q, state_cov, tolerance=1e-11)
    assert dec["matrix_identity_max_abs_diff"] <= 1e-11
    for row in dec["per_step"]:
        assert row["trace_identity_abs_diff"] <= 1e-11


def test_var2_static_affine_kernel_equivalence_and_8h_support() -> None:
    import h6_late_path_replication_card as h6_late

    rng = np.random.default_rng(202611163)
    for d in (4, 5):
        A_d = 0.45 * np.eye(d) + 0.04 * rng.normal(size=(d, d))
        B_d = -0.10 * np.eye(d) + 0.02 * rng.normal(size=(d, d))
        G_d = rng.normal(scale=0.1, size=(d, 37))
        b_d = rng.normal(scale=0.2, size=d)
        q_half = rng.normal(size=(d, d))
        Q_d = 0.05 * (q_half @ q_half.T + np.eye(d))
        x0 = rng.normal(size=d)
        xm = rng.normal(size=d)
        for steps in (6, 8):
            drv = rng.normal(size=(steps, 37))
            offs = b_d[None, :] + drv @ G_d.T
            mu_full, cov_full = h6_late.propagate_var2_k_step_generic(A_d, B_d, Q_d, x0, xm, offs, steps)
            idx_x = h6_late._x_idx_steps(d, steps)
            mu_x_rec = mu_full[idx_x]
            np.linalg.cholesky(cov_full[np.ix_(idx_x, idx_x)])

            K_x, K_z, K_D, c_aff = h6_late.extract_var2_affine_kernels(A_d, B_d, G_d, b_d, steps)
            mu_x_aff = (
                K_x @ np.concatenate((x0[:3], xm[:3]))
                + K_z @ np.concatenate((x0[3:], xm[3:]))
                + K_D @ drv.reshape(-1)
                + c_aff
            )
            assert float(np.max(np.abs(mu_x_rec - mu_x_aff))) <= 1e-12

    edges = [171 + 343 * k for k in range(17)]
    orig, cids, per_c = h6_late.enumerate_common_8h_origins(edges, [12, 16])
    assert int(orig[0]) >= max(edges[12], 58)
    assert int(orig[-1]) + 232 < edges[16]
    assert int(np.sum(list(per_c.values()))) == orig.size
    assert np.all((cids >= 12) & (cids < 16))
    dp6 = h6_late.build_driver_path6(np.sin(np.linspace(0.0, 20.0, edges[-1] + 50)), orig[:10], 171.5, 171.5)
    assert dp6.shape == (10, 98)


def test_saved_late_path_operator_npz_completeness_and_replay() -> None:
    import h6_late_path_replication_card as h6_late

    res_path = h6_late.DEFAULT_OUTPUT_PATH
    if not res_path.is_file():
        return
    results = h6_core.strict_json_load(res_path)
    required_keys = {
        "pca_mean", "pca_scale", "pca_components", "pca_eigenvalues",
        "rrr_scaler_mean", "rrr_scaler_scale", "rrr_W_proj", "rrr_z_fit_mean", "rrr_z_fit_sd",
        "state_h_A", "state_h_B", "state_h_G", "state_h_b", "state_h_Q_unit", "state_h_T_final", "state_h_Q_scaled",
        "m29_alpha", "m29_gamma",
        "rrr_var2_A", "rrr_var2_B", "rrr_var2_G", "rrr_var2_b", "rrr_var2_Q_unit", "rrr_var2_T_final_1step",
        "rrr_var2_Q_scaled", "rrr_var2_K_x", "rrr_var2_K_z", "rrr_var2_K_D", "rrr_var2_c_affine",
        "arm4_fullY_lagY_scaler_mean", "arm4_fullY_lagY_scaler_scale", "arm4_fullY_lagY_intercept",
        "arm4_fullY_lagY_coefficients", "arm4_fullY_lagY_cov_unit", "arm4_fullY_lagY_T_final",
        "common_test_origins", "common_test_cycle_ids",
    }
    manifest_rows = h6_late.load_manifest_records()
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")

    for task_key in ("2_fold_1", "6_fold_2"):
        t_res = results["tasks"][task_key]
        npz_path = h6_core.ROOT / t_res["operator_archive"]["path"]
        assert h6_core.sha256_file(npz_path) == t_res["operator_archive"]["sha256"]
        with np.load(npz_path, allow_pickle=False) as z:
            assert required_keys.issubset(set(z.files))
            for k in required_keys:
                assert np.isfinite(z[k]).all()

            rec_id = t_res["record_id"]
            rec = h6_late.load_verified_record(rec_id, manifest_rows[rec_id], b1_proto)
            chart = h6_core.b1_core.PCAChart(
                z["pca_mean"], z["pca_scale"], z["pca_components"], z["pca_eigenvalues"], int(rec["channels"])
            )
            x_fin = chart.transform(rec["y"])
            y_perp = ((rec["y"] - z["pca_mean"][None, :]) / z["pca_scale"][None, :])
            y_perp = y_perp - (y_perp @ z["pca_components"]) @ z["pca_components"].T
            z_raw = ((y_perp - z["rrr_scaler_mean"][None, :]) / z["rrr_scaler_scale"][None, :]) @ z["rrr_W_proj"]
            z_fin = (z_raw - z["rrr_z_fit_mean"][None, :]) / z["rrr_z_fit_sd"][None, :]
            state_fin = np.column_stack((x_fin, z_fin))

            u0 = int(z["common_test_origins"][0])
            step_orig = np.asarray([u0 + j * 29 for j in range(8)], dtype=np.int64)
            drv = h6_core.b1_pipeline.driver_features(rec["u_nom"], step_orig, 29, rec["first_frame"], rec["half_period"])
            offs = z["rrr_var2_b"][None, :] + drv @ z["rrr_var2_G"].T
            d_sel = state_fin.shape[1]
            mu_8d, _ = h6_late.propagate_var2_k_step_generic(
                z["rrr_var2_A"], z["rrr_var2_B"], z["rrr_var2_Q_scaled"], state_fin[u0], state_fin[u0 - 29], offs, 8
            )
            mu_x_rec = mu_8d[h6_late._x_idx_steps(d_sel, 8)]
            mu_x_aff = (
                z["rrr_var2_K_x"] @ np.concatenate((x_fin[u0], x_fin[u0 - 29]))
                + z["rrr_var2_K_z"] @ np.concatenate((z_fin[u0], z_fin[u0 - 29]))
                + z["rrr_var2_K_D"] @ drv.reshape(-1)
                + z["rrr_var2_c_affine"]
            )
            assert float(np.max(np.abs(mu_x_rec - mu_x_aff))) <= 1e-11


def test_c0_driver_step6_basis_matches_affine_kernel_and_results() -> None:
    import h6_c0_driver_basis_card as h6_c0
    import h6_late_path_replication_card as h6_late

    edges = [171 + 343 * k for k in range(17)]
    orig, _, _ = h6_late.enumerate_common_8h_origins(edges, [12, 16])
    u_nom = np.sin(np.linspace(0.0, 20.0, edges[-1] + 50))
    d222 = h6_c0.build_driver_step6(u_nom, orig[:8], 171.5, 171.5)
    assert d222.shape == (8, 222)
    drv_steps = np.concatenate(
        [h6_core.b1_pipeline.driver_features(u_nom, orig[:8] + j * 29, 29, 171.5, 171.5) for j in range(6)],
        axis=1,
    )
    assert float(np.max(np.abs(d222 - drv_steps))) == 0.0

    c0_path = h6_c0.DEFAULT_OUTPUT_PATH
    assert c0_path.is_file()
    c0_res = h6_core.strict_json_load(c0_path)
    assert c0_res["schema"] == "omp.toyoshima.rollout_h6_c0_driver_basis.v1"
    assert c0_res["status"] == "ok"
    assert c0_res["exploratory_replication_records"] == ["2", "5", "7"]
    assert c0_res["reference_records"] == ["4", "6"]
    assert c0_res["cohort_summaries"]["exploratory_replication"]["n_tasks"] == 6
    assert c0_res["cohort_summaries"]["reference_baseline"]["n_tasks"] == 4
    assert len(c0_res["tasks"]) == 10

    for tkey, tv in c0_res["tasks"].items():
        assert float(tv["frozen_archive_verified"]["arm3_w46_mean_se_replay_diff"]) <= 1e-11
        in_dim = int(tv["arms_D222"]["Arm4_matched_xz_D222"]["config"]["input_dim"])
        assert in_dim in (230, 232), f"unexpected C0 matched_xz input_dim in {tkey}: {in_dim}"
        assert set(tv["rrr_pca_subspace_overlap"].keys()) == {"std_y_perp_pc_energy", "raw_y_perp_pc_energy"}


def test_c1_multistep_calibration_preserves_means_and_propagates_kappa() -> None:
    import h6_c1_multistep_calibration_card as h6_c1
    import h6_late_path_replication_card as h6_late

    rng = np.random.default_rng(202611164)
    d = 4
    A_d = 0.42 * np.eye(d) + 0.03 * rng.normal(size=(d, d))
    B_d = -0.08 * np.eye(d) + 0.02 * rng.normal(size=(d, d))
    q_half = rng.normal(size=(d, d))
    Q_d = 0.05 * (q_half @ q_half.T + np.eye(d))
    kappa_probe = 1.375
    _, cov_base = h6_late.propagate_var2_k_step_generic(A_d, B_d, Q_d, np.zeros(d), np.zeros(d), np.zeros((8, d)), 8)
    _, cov_scaled = h6_late.propagate_var2_k_step_generic(A_d, B_d, kappa_probe * Q_d, np.zeros(d), np.zeros(d), np.zeros((8, d)), 8)
    assert float(np.max(np.abs(cov_scaled - kappa_probe * cov_base))) <= 1e-12

    c1_path = h6_c1.DEFAULT_OUTPUT_PATH
    assert c1_path.is_file()
    c1_res = h6_core.strict_json_load(c1_path)
    assert c1_res["schema"] == "omp.toyoshima.rollout_h6_c1_multistep_calibration.v1"
    assert c1_res["status"] == "ok"
    assert c1_res["exploratory_replication_records"] == ["2", "5", "7"]
    assert c1_res["reference_records"] == ["4", "6"]
    assert c1_res["cohort_summaries"]["exploratory_replication"]["n_tasks"] == 6
    assert c1_res["cohort_summaries"]["reference_baseline"]["n_tasks"] == 4
    assert len(c1_res["tasks"]) == 10

    for tkey, tv in c1_res["tasks"].items():
        assert float(tv["frozen_archive_verified"]["max_mean_error_diff"]) <= 1e-12, f"mean changed in {tkey}"
        assert float(tv["frozen_archive_verified"]["max_cov_scale_diff"]) <= 1e-11, f"cov scaling error in {tkey}"
        for arm in h6_c1.RECURSIVE_ARMS:
            cfg = tv["arms_C1"][arm]["config"]
            assert cfg["propagated_to_all_windows"] is True
            assert float(cfg["max_mean_error_diff"]) <= 1e-12
            sig_46_c1 = float(tv["arms_C1"][arm]["windows"]["W_46"]["cycle_equal_summary"]["calibration"]["trace_Sigma"])
            sig_68_c1 = float(tv["arms_C1"][arm]["windows"]["W_68"]["cycle_equal_summary"]["calibration"]["trace_Sigma"])
            assert sig_46_c1 > 0.0 and sig_68_c1 > 0.0
        for w in h6_c1.WINDOWS:
            for cname, wd in tv["within_arm_c1_minus_orig"][w].items():
                assert abs(float(wd["cycle_equal_delta_trace_S_E"])) <= 1e-12, f"dSE nonzero for {tkey} {w} {cname}"
                assert abs(float(wd["cycle_equal_delta_trace_D_mean"])) <= 1e-12, f"dDm nonzero for {tkey} {w} {cname}"


def test_c2_factorial_causality_invertibility_and_results() -> None:
    """Verify strictly past causality of b_t, exact linear invertibility for fixed W, and C2 results."""
    from experiments.toyoshima_rollout_h6_round import h6_c2_late_target_baseline_card as h6_c2

    # 1. Strictly past causality: perturbing frames >= u cannot affect b_u or b_{u-h}
    rng = np.random.default_rng(20261116)
    T, N = 600, 12
    L_r, H = 343, h6_core.H
    u_test = 420
    u_mat = rng.standard_normal((T, N))
    u_perturbed = u_mat.copy()
    u_perturbed[u_test:, :] += 100.0 * rng.standard_normal((T - u_test, N))

    b_orig = h6_c2.compute_strictly_past_cycle_baseline(u_mat, L_r)
    b_pert = h6_c2.compute_strictly_past_cycle_baseline(u_perturbed, L_r)
    assert np.isnan(b_orig[:L_r]).all()
    assert np.isfinite(b_orig[L_r:]).all()
    assert np.allclose(b_orig[u_test], b_pert[u_test], atol=0.0, rtol=0.0)
    assert np.allclose(b_orig[u_test - H], b_pert[u_test - H], atol=0.0, rtol=0.0)
    # Also check direct formula on u_test and u_test - H
    assert np.allclose(b_orig[u_test], np.mean(u_mat[u_test - L_r : u_test], axis=0), atol=1e-13)
    assert np.allclose(b_orig[u_test - H], np.mean(u_mat[u_test - H - L_r : u_test - H], axis=0), atol=1e-13)

    # 2. Exact linear invertibility for fixed W: z_raw = z_fast + m and det([[I, I], [0, I]]) == 1
    ds = 2
    W = rng.standard_normal((N, ds))
    z_raw = u_mat[L_r:] @ W
    m_arr = b_orig[L_r:] @ W
    z_fast = (u_mat[L_r:] - b_orig[L_r:]) @ W
    assert float(np.max(np.abs(z_raw - (z_fast + m_arr)))) <= 1e-12
    T_lin = np.block([[np.eye(ds), np.eye(ds)], [np.zeros((ds, ds)), np.eye(ds)]])
    assert math.isclose(float(np.linalg.det(T_lin)), 1.0, abs_tol=1e-12)
    reconstructed = np.column_stack((z_fast, m_arr)) @ T_lin.T
    assert float(np.max(np.abs(reconstructed[:, :ds] - z_raw))) <= 1e-12

    # 3. C2 output JSON contract, cohort separation, common support, and invertibility
    c2_path = h6_c2.DEFAULT_OUTPUT_PATH
    assert c2_path.is_file()
    c2_res = h6_core.strict_json_load(c2_path)
    assert c2_res["schema"] == "omp.toyoshima.rollout_h6_c2_late_target_baseline.v1"
    assert c2_res["status"] == "ok"
    assert c2_res["exploratory_replication_records"] == ["2", "5", "7"]
    assert c2_res["reference_records"] == ["4", "6"]
    assert c2_res["cohort_summaries"]["exploratory_replication"]["n_tasks"] == 6
    assert c2_res["cohort_summaries"]["reference_baseline"]["n_tasks"] == 4
    assert len(c2_res["tasks"]) == 10

    for tkey, tv in c2_res["tasks"].items():
        sc = tv["support_counts"]
        assert sc["cycle_frames_L_r"] == 343
        assert sc["min_origin_L_r_plus_H"] == 343 + H
        assert sc["n_orig_fit6"] > 0 and sc["n_orig_fit1"] > 0
        assert sc["n_orig_cal1"] > 0 and sc["n_orig_cal6"] > 0 and sc["n_test_origins"] > 0
        expected_dim = 3 + 2 * int(tv["hyperparams_fixed_from_arm3"]["ds"])
        assert int(tv["hyperparams_fixed_from_arm3"]["state_dim"]) == expected_dim
        for cell in h6_c2.CELL_ORDER:
            cfg = tv["cells"][cell]["config"]
            assert int(cfg["state_dim"]) == expected_dim, f"state_dim mismatch in {tkey} {cell}"
            assert float(cfg["max_invertibility_err"]) <= 1e-12, f"inv err too large in {tkey} {cell}"
            assert float(cfg["max_cov_scale_diff"]) <= 1e-11, f"cov scale diff in {tkey} {cell}"
            assert tv["direct_W46_heads"][f"matched_{cell}_D222"]["config"]["input_dim"] == 2 * expected_dim + 222


def test_c3_shared_projection_operator_archive_and_ablation() -> None:
    """Verify sliding-window m_{t+h} update identity, lag-h white-noise correlation, C3 archives, and replay."""
    from experiments.toyoshima_rollout_h6_round import (
        h6_c1_multistep_calibration_card as h6_c1,
        h6_c2_late_target_baseline_card as h6_c2,
        h6_c3_slow_baseline_ablation_card as h6_c3,
        h6_late_path_replication_card as h6_late,
        h6_slow_subspace_card as h6_slow,
    )

    # 1. Mathematical identity: m_{t+h} - m_t == (1/L_r) * (sum_{i=0}^{h-1} q_{t+i} - sum_{i=0}^{h-1} q_{t-L_r+i})
    rng = np.random.default_rng(2026111603)
    T, N, ds = 700, 10, 2
    L_r, H = 343, h6_core.H
    u_mat = rng.standard_normal((T, N))
    W = rng.standard_normal((N, ds))
    q_mat = u_mat @ W
    m_mat = h6_c2.compute_strictly_past_cycle_baseline(u_mat, L_r) @ W
    for t in range(L_r, T - H):
        lhs = m_mat[t + H] - m_mat[t]
        rhs = (np.sum(q_mat[t : t + H], axis=0) - np.sum(q_mat[t - L_r : t - L_r + H], axis=0)) / float(L_r)
        assert float(np.max(np.abs(lhs - rhs))) <= 1e-12

    # 2. Theoretical white-noise window-overlap lag-h correlation: 1 - h / L_r == 314 / 343 (~0.91545)
    theoretical_corr = 1.0 - float(H) / float(L_r)
    assert math.isclose(theoretical_corr, 314.0 / 343.0, abs_tol=1e-15)
    # Monte Carlo consistency on long i.i.d. sequence
    long_q = rng.standard_normal((120000, 1))
    long_m = h6_c2.compute_strictly_past_cycle_baseline(long_q, L_r)[L_r:, 0]
    emp_corr = float(np.corrcoef(long_m[:-H], long_m[H:])[0, 1])
    assert abs(emp_corr - theoretical_corr) < 0.01

    # 3. C3 output JSON & complete operator archives in c3_models/*.npz + exact W_46 replay
    c3_path = h6_c3.DEFAULT_OUTPUT_PATH
    assert c3_path.is_file()
    c3_res = h6_core.strict_json_load(c3_path)
    assert c3_res["schema"] == "omp.toyoshima.rollout_h6_c3_slow_baseline_ablation.v1"
    assert c3_res["status"] == "ok"
    assert c3_res["exploratory_replication_records"] == ["2", "5", "7"]
    assert c3_res["reference_records"] == ["4", "6"]
    assert c3_res["cohort_summaries"]["exploratory_replication"]["n_tasks"] == 6
    assert c3_res["cohort_summaries"]["reference_baseline"]["n_tasks"] == 4
    assert len(c3_res["tasks"]) == 10

    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    mrows = h6_late.load_manifest_records()

    for tkey, tv in c3_res["tasks"].items():
        arc_meta = tv["operator_archive"]
        npz_path = h6_core.ROOT / arc_meta["path"]
        assert npz_path.is_file(), f"missing C3 archive {npz_path}"
        assert h6_core.sha256_file(npz_path) == arc_meta["sha256"]
        with np.load(npz_path, allow_pickle=False) as zf:
            z = {k: zf[k] for k in zf.files}
        for req_key in ("pca_mean", "pca_scale", "pca_components", "scaler_u_mean", "scaler_u_scale", "W_0", "W_1"):
            assert req_key in z

        rec = h6_late.load_verified_record(tv["record_id"], mrows[tv["record_id"]], b1_proto)
        y, u_nom = rec["y"], rec["u_nom"]
        ff, hp = rec["first_frame"], rec["half_period"]
        chart = h6_core.b1_core.PCAChart(z["pca_mean"], z["pca_scale"], z["pca_components"], z["pca_eigenvalues"], int(rec["channels"]))
        x_fin = chart.transform(y)
        y_perp = h6_slow.compute_orthogonal_complement(y, chart)
        u_all = (y_perp - z["scaler_u_mean"][None, :]) / z["scaler_u_scale"][None, :]
        b_u = h6_c2.compute_strictly_past_cycle_baseline(u_all, int(z["cycle_frames_L_r"][0]))

        test_origins = z["common_test_origins"]
        test_cids = z["common_test_cycle_ids"]
        tgt_w46 = np.concatenate([x_fin[test_origins + j * H] for j in (4, 5, 6)], axis=1)
        c0, c1 = int(tv["test_cycles"][0]), int(tv["test_cycles"][1])

        q0, m0 = u_all @ z["W_0"], b_u @ z["W_0"]
        q1, m1 = u_all @ z["W_1"], b_u @ z["W_1"]
        states = {
            "C3_0_core": np.column_stack((x_fin, q0)),
            "C3_0_aug": np.column_stack((x_fin, q0, m0)),
            "C3_1_core": np.column_stack((x_fin, q1)),
            "C3_1_aug": np.column_stack((x_fin, q1, m1)),
        }
        for arm in h6_c3.ARM_ORDER:
            for sfx in ("A", "B", "G", "b", "Q_unit", "Q_1step", "Q_c1", "T_1step", "kappa", "rho"):
                assert f"{arm}_{sfx}" in z, f"missing {arm}_{sfx} in {tkey}"
            mu24 = h6_c1._propagate_k_step_x_means(
                A_d=z[f"{arm}_A"],
                B_d=z[f"{arm}_B"],
                G_d=z[f"{arm}_G"],
                b_d=z[f"{arm}_b"],
                state_all=states[arm],
                u_nom=u_nom,
                origins=test_origins,
                first_frame=ff,
                half_period=hp,
                steps=8,
            )
            err = tgt_w46 - mu24[:, 9:18]
            se_replay = float(np.mean([float(np.mean(np.sum(err[test_cids == c] ** 2, axis=1))) for c in range(c0, c1)]))
            se_stored = float(tv["arms"][arm]["windows_c1"]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"])
            assert abs(se_replay - se_stored) <= 1e-11, f"replay diff {abs(se_replay - se_stored)} in {tkey} {arm}"


def test_c4_zero_dc_semiparametric_and_results() -> None:
    import torch

    # 1) Unit checks: Zero-DC centering, RBF zero-mean + tanh bound, ControlledSDE contract
    rng = np.random.Generator(np.random.PCG64(42))
    z_fit = rng.standard_normal((120, 9))
    w_fit = np.full(120, 1.0 / 120.0)
    r_fit = 0.25 * rng.standard_normal((120, 3))

    rbf_inf = h6_c4.fit_zero_mean_bounded_rbf(z_fit, w_fit, r_fit, math.inf)
    assert np.all(rbf_inf["w_nl"] == 0.0)
    assert np.all(h6_c4.eval_bounded_rbf_np(rbf_inf, z_fit + 50.0) == 0.0)

    rbf = h6_c4.fit_zero_mean_bounded_rbf(z_fit, w_fit, r_fit, 10.0)
    g_ood = h6_c4.eval_bounded_rbf_np(rbf, z_fit * 100.0)
    assert np.all(np.abs(g_ood) <= rbf["clip_scale"][None, :] + 1e-12)

    diff_m = h6_c4.fit_bounded_heteroskedastic_diff(z_fit, w_fit, r_fit, np.eye(3), 50.0, rbf, state_dim=3)
    m_vals = h6_c4.eval_diff_mult_np(diff_m, z_fit * 50.0, rbf)
    assert np.all((m_vals > 0.0) & np.isfinite(m_vals))

    sde, _ = h6_c4.build_macro_controlled_sde(
        A_lin=0.8 * np.eye(3),
        B_lin=np.zeros((3, 3)),
        G_lin=np.zeros((3, 3)),
        b_lin=np.zeros(3),
        rbf_model=rbf,
        diff_model=diff_m,
        Q_1step=0.1 * np.eye(3),
        dt=1.0,
        kappa=1.0,
    )
    assert sde.contract.state_dim == 3 and sde.contract.control_dim == 6
    assert sde.contract.diffusion_kind == "covariance_rate"
    st_t = torch.zeros(4, 3, dtype=torch.float32)
    ctrl_t = torch.zeros(4, 6, dtype=torch.float32)
    nxt_t = sde.step(st_t, ctrl_t)
    assert nxt_t.shape == (4, 3) and torch.isfinite(nxt_t).all()
    lp_t = sde.transition_log_prob(nxt_t, st_t, ctrl_t)
    assert lp_t.shape == (4,) and torch.isfinite(lp_t).all()

    # 2) Verify full C4 results artifact and operator replay
    c4_path = ROUND_DIR / "c4_zero_dc_exogenous_results.json"
    assert c4_path.is_file(), "missing c4_zero_dc_exogenous_results.json"
    c4 = h6_core.strict_json_load(c4_path)
    assert c4["schema"] == "omp.toyoshima.rollout_h6_c4_zero_dc_exogenous.v1"
    assert c4["status"] == "ok"
    assert c4["cohort_summaries"]["exploratory_replication"]["n_tasks"] == 6
    assert c4["cohort_summaries"]["reference_baseline"]["n_tasks"] == 4
    assert len(c4["tasks"]) == 10

    import h6_c1_multistep_calibration_card as h6_c1
    import h6_c2_late_target_baseline_card as h6_c2
    import h6_late_path_replication_card as h6_late
    import h6_slow_subspace_card as h6_slow

    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest = h6_late.load_manifest_records()

    for tkey, tv in c4["tasks"].items():
        arc = tv["operator_archive"]
        npz_path = h6_core.ROOT / arc["path"]
        assert npz_path.is_file() and h6_core.sha256_file(npz_path) == arc["sha256"]
        for arm in h6_c4.ARM_ORDER:
            assert arm in tv["arms"]
            for w in ("W_46", "W_68"):
                assert w in tv["arms"][arm]["windows_c1"]

    # Replay deterministic C4_hp_exog_linear on 2_fold_1 and 4_fold_1 directly from c4_models/*.npz
    for rid, fold in (("2", 1), ("4", 1)):
        tkey = f"{rid}_fold_{fold}"
        tv = c4["tasks"][tkey]
        rec = h6_late.load_verified_record(rid, manifest[rid], b1_proto)
        y, u_nom, _ = rec["y"], rec["u_nom"], rec["edges"]
        with np.load(h6_core.ROOT / tv["operator_archive"]["path"], allow_pickle=False) as z:
            chart = h6_core.b1_core.PCAChart(z["pca_mean"], z["pca_scale"], z["pca_components"], z["pca_eigenvalues"], int(rec["channels"]))
            x = chart.transform(y)
            y_perp = h6_slow.compute_orthogonal_complement(y, chart)
            L_r = int(z["cycle_frames_L_r"][0])
            u_all = (y_perp - z["exog_scaler_u_mean"][None, :]) / z["exog_scaler_u_scale"][None, :]
            b_u = h6_c2.compute_strictly_past_cycle_baseline(u_all, L_r)
            u_hp = (u_all - b_u) - z["exog_u_hp_mean"][None, :]
            q_hp = u_hp @ z["exog_W_hp"]
            exog_m = {
                "q_hp": q_hp,
                "feat_mean": z["exog_feat_mean"],
                "feat_scale": z["exog_feat_scale"],
                "m_steps16": z["exog_m_steps16"],
                "r_clip16": z["exog_r_clip16"],
                "m_steps78": z["exog_m_steps78"],
                "r_clip78": z["exog_r_clip78"],
            }
            orig = z["common_test_origins"]
            cids = z["common_test_cycle_ids"]
            mu1 = h6_c1._propagate_k_step_x_means(
                A_d=z["arm1_A"], B_d=z["arm1_B"], G_d=z["arm1_G"], b_d=z["arm1_b"],
                state_all=x, u_nom=u_nom, origins=orig, first_frame=rec["first_frame"], half_period=rec["half_period"], steps=8,
            )
            sh = h6_c4.predict_zero_dc_qhp_shift(exog_m, orig, steps=8)
            pred_w46 = (mu1 + sh)[:, 9:18]
            tgt_w46 = np.concatenate([x[orig + j * h6_core.H] for j in (4, 5, 6)], axis=1)
            c0, c1 = int(tv["test_cycles"][0]), int(tv["test_cycles"][1])
            err = tgt_w46 - pred_w46
            se_rep = float(np.mean([float(np.mean(np.sum(err[cids == c] ** 2, axis=1))) for c in range(c0, c1)]))
            se_sto = float(tv["arms"]["C4_hp_exog_linear"]["windows_c1"]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"])
            assert abs(se_rep - se_sto) <= 1e-11


def test_c5_causal_huber_consistency_sde_and_results() -> None:
    import torch

    # 1) Strict causality & outlier burst immunity of Huber slow anchor tracker
    rng = np.random.Generator(np.random.PCG64(99))
    x = 0.5 * np.sin(np.linspace(0, 40, 1200))[:, None] + 0.1 * rng.standard_normal((1200, 3))
    fit_sl = slice(0, 500)
    res_base = h6_c5.compute_causal_huber_decomposition(x, fit_sl, cycle_frames=343)

    x_fut = x.copy()
    x_fut[700:] += 500.0
    res_fut = h6_c5.compute_causal_huber_decomposition(x_fut, fit_sl, cycle_frames=343)
    # o[t] depends ONLY on x[0..t-1], so perturbing x[700:] keeps o[:701] bit-for-bit identical!
    assert np.array_equal(res_base["o"][:701], res_fut["o"][:701])
    # Burst bounding: 21 updates of |clip(a) - clip(b)| <= 2 * alpha * thr per coordinate
    max_shift = np.max(np.abs(res_fut["o"][721] - res_base["o"][721]))
    assert np.all(max_shift <= 21.0 * 2.0 * res_base["alpha"] * np.max(res_base["thr"]) + 1e-12)

    # 2) Verify full C5 results artifact, contracts, and VAR2_h29 / ItoSDE replay
    c5_path = ROUND_DIR / "c5_ito_consistent_state_results.json"
    assert c5_path.is_file(), "missing c5_ito_consistent_state_results.json"
    c5 = h6_core.strict_json_load(c5_path)
    assert c5["schema"] == "omp.toyoshima.rollout_h6_c5_ito_consistent_state.v1"
    assert c5["status"] == "ok"
    assert c5["cohort_summaries"]["exploratory_replication"]["n_tasks"] == 6
    assert c5["cohort_summaries"]["reference_baseline"]["n_tasks"] == 4
    assert len(c5["tasks"]) == 10

    import h6_c1_multistep_calibration_card as h6_c1
    import h6_late_path_replication_card as h6_late

    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest = h6_late.load_manifest_records()

    for tkey, tv in c5["tasks"].items():
        arc = tv["operator_archive"]
        npz_path = h6_core.ROOT / arc["path"]
        assert npz_path.is_file() and h6_core.sha256_file(npz_path) == arc["sha256"]
        for mode in h6_c5.STATE_AUDIT_MODES:
            assert mode in tv["part_a_consistency_audit"]
        for m in h6_c5.PART_B_MODELS:
            assert m in tv["part_b_models"]
            assert "W_46" in tv["part_b_models"][m]["consistent_space"]["windows_c1"]
            assert "W_68" in tv["part_b_models"][m]["reconstructed_original_space"]["windows_c1"]
        assert tv["part_b_models"]["ItoSDE_Fine_dt5"]["config"]["total_steps_W46"] == 36
        assert tv["part_b_models"]["ItoSDE_Fine_dt5"]["config"]["total_steps_W68"] == 48
        assert tv["part_b_models"]["ItoSDE_Fine_dt1"]["config"]["total_steps_W46"] == 174
        assert tv["part_b_models"]["ItoSDE_Fine_dt1"]["config"]["total_steps_W68"] == 232

    # Replay consistent-space VAR2_h29 on 2_fold_1 directly from c5_models/*.npz
    tv2 = c5["tasks"]["2_fold_1"]
    rec2 = h6_late.load_verified_record("2", manifest["2"], b1_proto)
    fold_spec = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == 1][0]
    fin_fit_sl = slice(int(rec2["edges"][0]), int(rec2["edges"][int(fold_spec["final"]["fit_cycles"][1])]))
    with np.load(h6_core.ROOT / tv2["operator_archive"]["path"], allow_pickle=False) as z:
        chart = h6_core.b1_core.PCAChart(z["pca_mean"], z["pca_scale"], z["pca_components"], z["pca_eigenvalues"], int(rec2["channels"]))
        x2 = chart.transform(rec2["y"])
        L_r = int(z["cycle_frames_L_r"][0])
        huber2 = h6_c5.compute_causal_huber_decomposition(x2, fin_fit_sl, L_r)
        assert np.max(np.abs(huber2["sig_fit"] - z["huber_sig_fit"])) <= 1e-12
        s2 = huber2["s"]
        orig2 = z["common_test_origins"]
        cids2 = z["common_test_cycle_ids"]
        mu_s = h6_c1._propagate_k_step_x_means(
            A_d=z["var_s_A"], B_d=z["var_s_B"], G_d=z["var_s_G"], b_d=z["var_s_b"],
            state_all=s2, u_nom=rec2["u_nom"], origins=orig2, first_frame=rec2["first_frame"], half_period=rec2["half_period"], steps=8,
        )
        tgt_s_w46 = np.concatenate([s2[orig2 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
        c0, c1 = int(tv2["test_cycles"][0]), int(tv2["test_cycles"][1])
        err_s = tgt_s_w46 - mu_s[:, 9:18]
        se_rep_s = float(np.mean([float(np.mean(np.sum(err_s[cids2 == c] ** 2, axis=1))) for c in range(c0, c1)]))
        se_sto_s = float(tv2["part_b_models"]["VAR2_h29"]["consistent_space"]["windows_c1"]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"])
        assert abs(se_rep_s - se_sto_s) <= 1e-11
        # Verify ControlledSDE fine-step reconstruction from saved dt=1 rate matrices runs cleanly
        rbf_dt1 = {
            "z_mean": z["ItoSDE_Fine_dt1_rbf_z_mean"], "z_scale": z["ItoSDE_Fine_dt1_rbf_z_scale"],
            "centers": z["ItoSDE_Fine_dt1_rbf_centers"], "ell": float(z["ItoSDE_Fine_dt1_rbf_ell"][0]),
            "phi_mean": z["ItoSDE_Fine_dt1_rbf_phi_mean"], "w_nl": z["ItoSDE_Fine_dt1_rbf_w_nl"],
            "clip_scale": z["ItoSDE_Fine_dt1_rbf_clip_scale"], "lam_nl": float(z["ItoSDE_Fine_dt1_rbf_lam"][0]),
        }
        diff_dt1 = {
            "phi_mean": z["ItoSDE_Fine_dt1_diff_phi_mean"], "phi_scale": z["ItoSDE_Fine_dt1_diff_phi_scale"],
            "w_diff": z["ItoSDE_Fine_dt1_diff_w"], "log_bound": math.log(2.0),
            "log_norm_shift": float(z["ItoSDE_Fine_dt1_diff_log_norm_shift"][0]),
            "lam_diff": float(z["ItoSDE_Fine_dt1_diff_lam"][0]), "state_dim": 3,
        }
        mdl_dt1 = {
            "A_lin_rate": z["ItoSDE_Fine_dt1_A_rate"], "B_vel_rate": z["ItoSDE_Fine_dt1_B_vel_rate"],
            "G_drv_rate": z["ItoSDE_Fine_dt1_G_drv_rate"], "b_lin_rate": z["ItoSDE_Fine_dt1_b_rate"],
            "q_rate_1step": z["ItoSDE_Fine_dt1_Q_rate_1step"], "rbf_model": rbf_dt1, "diff_model": diff_dt1,
        }
        sde_dt1 = h6_c5._build_fine_rate_controlled_sde(mdl_dt1, dt_step=1.0, kappa=float(z["ItoSDE_Fine_dt1_kappa_s"][0]))
        assert sde_dt1.contract.dt == 1.0 and sde_dt1.contract.control_dim == 13
        st_f = torch.zeros(3, 3, dtype=torch.float32)
        ctrl_f = torch.zeros(3, 13, dtype=torch.float32)
        nx_f = sde_dt1.step(st_f, ctrl_f)
        assert nx_f.shape == (3, 3) and torch.isfinite(nx_f).all()


def test_c6_gated_multiscale_ito_and_results() -> None:
    import torch

    # 1) Verify antithetic noise symmetry & exact sample-mean cancellation on linear Gaussian SDE
    noise_cube = h6_c4._draw_paired_block_noise(
        steps=4, orig_c=np.array([40, 80]), draws_per_block=16, d_state=3,
        record_id="2", fold=1, model_tag="T", seed_stream="s", antithetic=True,
    )
    assert noise_cube.shape == (4, 2, 32, 3)
    assert np.allclose(noise_cube[:, :, :8, :] + noise_cube[:, :, 8:16, :], 0.0, atol=1e-7)
    assert np.allclose(noise_cube[:, :, 16:24, :] + noise_cube[:, :, 24:, :], 0.0, atol=1e-7)

    rng_s = np.random.default_rng(7)
    x_syn = rng_s.standard_normal((250, 3))
    u_syn = np.zeros(250, dtype=np.float64)
    drv_dim = int(h6_core.b1_pipeline.driver_features(u_syn, np.array([60]), h6_core.H, 0.0, 10.0).shape[1])
    A_id = 0.8 * np.eye(3, dtype=np.float64)
    B_zero = np.zeros((3, 3), dtype=np.float64)
    G_zero = np.zeros((3, drv_dim), dtype=np.float64)
    b_zero = np.zeros(3, dtype=np.float64)
    rbf_none = {
        "lam_nl": math.inf, "z_mean": np.zeros(6 + drv_dim), "z_scale": np.ones(6 + drv_dim),
        "centers": np.zeros((1, 6 + drv_dim)), "ell": 1.0, "phi_mean": np.zeros((1, 1)),
        "w_nl": np.zeros((1, 3)), "clip_scale": np.ones(3),
    }
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0,
    }
    sde_lin, _ = h6_c4.build_macro_controlled_sde(
        A_lin=A_id, B_lin=B_zero, G_lin=G_zero, b_lin=b_zero,
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.1 * np.eye(3), dt=1.0, kappa=1.0,
    )
    roll = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_lin, state_all=x_syn, u_nom=u_syn, origins=np.array([60, 90, 120]),
        first_frame=0.0, half_period=10.0, steps=4, draws_per_block=8,
        record_id="2", fold=1, model_tag="T_lin", seed_stream="lin", eval_dim=3, antithetic=True,
    )
    p_mean = np.mean(roll["pooled"], axis=1)
    assert np.max(np.abs(p_mean - roll["ode_mean"])) < 1e-5

    # 2) Verify analytical Ledoit-Wolf shrinkage covariance is SPD and improves small-sample isotropic recovery
    rng_lw = np.random.default_rng(42)
    z_lw = rng_lw.standard_normal((5, 24, 9))
    cen_lw = z_lw - np.mean(z_lw, axis=1, keepdims=True)
    cov_mle = np.einsum("nki,nkj->nij", cen_lw, cen_lw) / float(z_lw.shape[1])
    cov_lw = h6_c4._ledoit_wolf_shrink_cov_batch(cen_lw, cov_mle)
    assert cov_lw.shape == (5, 9, 9)
    assert np.allclose(cov_lw, np.swapaxes(cov_lw, 1, 2), atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(cov_lw))) > 0.0
    eye9 = np.eye(9)[None, :, :]
    assert float(np.mean((cov_lw - eye9) ** 2)) < float(np.mean((cov_mle - eye9) ** 2))

    # 2b) Verify fit_semigroup_aligned_dt1_generator returns finite operators for n_align_steps=0 and >0
    rng_sg = np.random.default_rng(11)
    s_syn = rng_sg.standard_normal((420, 3)) * 0.3
    u_syn_sg = np.zeros(420, dtype=np.float64)
    edges_sg = [0, 100, 200, 300, 420]
    m_sg0 = h6_c6.fit_semigroup_aligned_dt1_generator(
        s_arr=s_syn, u_nom=u_syn_sg, edges=edges_sg, fit_cycles=(0, 3), cal_cycles=(3, 4),
        first_frame=0.0, half_period=10.0, min_origin=35, lam_nl=math.inf, lam_diff=math.inf, n_align_steps=0,
    )
    m_sg5 = h6_c6.fit_semigroup_aligned_dt1_generator(
        s_arr=s_syn, u_nom=u_syn_sg, edges=edges_sg, fit_cycles=(0, 3), cal_cycles=(3, 4),
        first_frame=0.0, half_period=10.0, min_origin=35, lam_nl=math.inf, lam_diff=math.inf, n_align_steps=5,
    )
    assert m_sg0["n_align_steps"] == 0 and m_sg5["n_align_steps"] == 5
    assert m_sg5["A_lin_rate"].shape == (3, 3) and np.isfinite(m_sg5["A_lin_rate"]).all()
    assert not np.allclose(m_sg0["A_lin_rate"], m_sg5["A_lin_rate"])

    # 3) Verify saved C6 JSON results + all 10 c6_models/*.npz archives & ControlledSDE replay
    assert h6_c6.DEFAULT_C6_RESULTS.exists()
    c6_res = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    assert c6_res["schema"] == "omp.toyoshima.rollout_h6_c6_gated_multiscale_ito.v1"
    assert c6_res["status"] == "ok"
    assert len(c6_res["tasks"]) == 10

    for rid, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{rid}_fold_{fold}"
        t = c6_res["tasks"][key]
        arch = t["operator_archive"]
        npz_path = h6_core.ROOT / arch["path"]
        assert npz_path.exists()
        assert h6_core.sha256_file(npz_path) == arch["sha256"]
        assert t["semigroup_alignment_audit"]["delta_rel_rms"] < 0.0
        for arm_name in h6_c6.ORIGINAL_SPACE_ARMS:
            w46 = t["original_space_arms"][arm_name]["windows_c1"]["W_46"]["cycle_equal_summary"]
            assert math.isfinite(float(w46["mean_error"]["trace_S_E"]))
            assert math.isfinite(float(w46["calibration"]["nll_mean"]))
            assert math.isfinite(float(w46["es_mean"]))

    # Offline rebuild of C6_Aligned_dt1 ControlledSDE and deterministic Step 1 AntiLW replay on 2_fold_1
    t21 = c6_res["tasks"]["2_fold_1"]
    with np.load(h6_core.ROOT / t21["operator_archive"]["path"], allow_pickle=False) as z6:
        rbf_al = {
            "z_mean": z6["al_dt1_rbf_z_mean"], "z_scale": z6["al_dt1_rbf_z_scale"],
            "centers": z6["al_dt1_rbf_centers"], "ell": float(z6["al_dt1_rbf_ell"][0]),
            "phi_mean": z6["al_dt1_rbf_phi_mean"], "w_nl": z6["al_dt1_rbf_w_nl"],
            "clip_scale": z6["al_dt1_rbf_clip_scale"], "lam_nl": float(z6["al_dt1_rbf_lam"][0]),
        }
        diff_al = {
            "phi_mean": z6["al_dt1_diff_phi_mean"], "phi_scale": z6["al_dt1_diff_phi_scale"],
            "w_diff": z6["al_dt1_diff_w"], "log_bound": math.log(2.0),
            "log_norm_shift": float(z6["al_dt1_diff_log_norm_shift"][0]),
            "lam_diff": float(z6["al_dt1_diff_lam"][0]), "state_dim": 3,
        }
        mdl_al = {
            "A_lin_rate": z6["al_dt1_A_rate"], "B_vel_rate": z6["al_dt1_B_vel_rate"],
            "G_drv_rate": z6["al_dt1_G_drv_rate"], "b_lin_rate": z6["al_dt1_b_rate"],
            "q_rate_1step": z6["al_dt1_Q_rate_1step"], "rbf_model": rbf_al, "diff_model": diff_al,
        }
        sde_al = h6_c5._build_fine_rate_controlled_sde(mdl_al, dt_step=1.0, kappa=float(z6["al_dt1_kappa_s"][0]))
        assert sde_al.contract.dt == 1.0 and sde_al.contract.state_dim == 3 and sde_al.contract.control_dim == 13
        nxt = sde_al.step(torch.zeros(2, 3, dtype=torch.float32), torch.zeros(2, 13, dtype=torch.float32))
        assert nxt.shape == (2, 3) and torch.isfinite(nxt).all()

    c4_res = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    t4_21 = c4_res["tasks"]["2_fold_1"]
    with np.load(h6_core.ROOT / t4_21["operator_archive"]["path"], allow_pickle=False) as z4_f:
        z4 = {k: z4_f[k] for k in z4_f.files}
    c4_op = h6_c6._load_c4_semi_from_npz(z4)
    sde_c6_raw, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
        rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=c4_op["kappa"],
    )
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_c6.h6_late.load_manifest_records()
    rec2 = h6_c6.h6_late.load_verified_record("2", manifest_rows["2"], b1_proto)
    chart2 = h6_core.b1_core.PCAChart(z4["pca_mean"], z4["pca_scale"], z4["pca_components"], z4["pca_eigenvalues"], int(rec2["channels"]))
    x2 = chart2.transform(rec2["y"])
    orig2 = z4["common_test_origins"]
    cids2 = z4["common_test_cycle_ids"]
    roll_raw = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_c6_raw, state_all=x2, u_nom=rec2["u_nom"], origins=orig2,
        first_frame=rec2["first_frame"], half_period=rec2["half_period"], steps=h6_c6.h6_late.STRESS_STEPS,
        draws_per_block=h6_c6.MACRO_ANTI_DRAWS, record_id="2", fold=1,
        model_tag="C6_Raw_Semi", seed_stream="tst", eval_dim=3, antithetic=True,
    )
    tgt24 = np.concatenate([x2[orig2 + (j + 1) * h6_core.H] for j in range(h6_c6.h6_late.STRESS_STEPS)], axis=1)
    tgts = {w: tgt24[:, s0:s1] for w, (s0, s1) in h6_c6.WINDOWS.items()}
    w_rep = h6_c4.evaluate_particle_windows(
        draws_a=roll_raw["draws_a"], draws_b=roll_raw["draws_b"], ode_mean=roll_raw["ode_mean"],
        targets_by_win=tgts, origins=orig2, cycle_ids=cids2, cycle_range=t21["test_cycles"], cov_estimator="ledoit_wolf",
    )
    se_rep = float(w_rep["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"])
    se_sto = float(t21["original_space_arms"]["C6_Step1_Raw_Semi_AntiLW"]["windows_c1"]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"])
    nll_rep = float(w_rep["W_46"]["cycle_equal_summary"]["calibration"]["nll_mean"])
    nll_sto = float(t21["original_space_arms"]["C6_Step1_Raw_Semi_AntiLW"]["windows_c1"]["W_46"]["cycle_equal_summary"]["calibration"]["nll_mean"])
    assert abs(se_rep - se_sto) <= 1e-10
    assert abs(nll_rep - nll_sto) <= 1e-10


def test_c7_clean_redesign_estimators_and_results() -> None:
    import torch

    # 1) Pre-registered inner family selector: deterministic minimum + priority tie-break on TIE_TOL
    syn_scan = {
        "t1": {"table": {
            "sto_frozen": {"0": {"sto_mse": 2.0}, "30": {"sto_mse": 1.9}, "60": {"sto_mse": 1.95}},
            "sto_free": {"0": {"sto_mse": 2.0}, "30": {"sto_mse": 1.9}, "60": {"sto_mse": 1.96}},
            "det_frozen": {"0": {"sto_mse": 2.0}, "30": {"sto_mse": 1.85}, "60": {"sto_mse": 1.92}},
            "det_free": {"0": {"sto_mse": 2.0}, "30": {"sto_mse": 2.1}, "60": {"sto_mse": 2.15}},
        }},
    }
    sel_det = h6_c7.select_family(syn_scan)
    assert sel_det["selected_family"] == "det_frozen" and sel_det["n_align_steps_by_task"]["t1"] == 30
    syn_scan["t1"]["table"]["det_frozen"]["30"]["sto_mse"] = 1.9  # tie with sto_frozen / sto_free
    sel_tie = h6_c7.select_family(syn_scan)
    assert sel_tie["selected_family"] == "sto_frozen"  # priority order breaks <1e-9 ties

    # 1b) LOOCV strictly ignores held-out animal's validation scores when picking its universal family
    syn_loocv = {
        "2_fold_1": {"table": {"sto_frozen": {"0": {"sto_mse": 9.9}, "30": {"sto_mse": 9.9}, "60": {"sto_mse": 9.9}}, "sto_free": {"0": {"sto_mse": 0.1}, "30": {"sto_mse": 0.1}, "60": {"sto_mse": 0.1}}, "det_frozen": {"0": {"sto_mse": 9.9}, "30": {"sto_mse": 9.9}, "60": {"sto_mse": 9.9}}, "det_free": {"0": {"sto_mse": 9.9}, "30": {"sto_mse": 9.9}, "60": {"sto_mse": 9.9}}}},
        "2_fold_2": {"table": {"sto_frozen": {"0": {"sto_mse": 9.9}, "30": {"sto_mse": 9.9}, "60": {"sto_mse": 9.9}}, "sto_free": {"0": {"sto_mse": 0.1}, "30": {"sto_mse": 0.1}, "60": {"sto_mse": 0.1}}, "det_frozen": {"0": {"sto_mse": 9.9}, "30": {"sto_mse": 9.9}, "60": {"sto_mse": 9.9}}, "det_free": {"0": {"sto_mse": 9.9}, "30": {"sto_mse": 9.9}, "60": {"sto_mse": 9.9}}}},
        "4_fold_1": {"table": {"sto_frozen": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 0.8}, "60": {"sto_mse": 0.9}}, "sto_free": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 1.5}, "60": {"sto_mse": 1.5}}, "det_frozen": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 1.5}, "60": {"sto_mse": 1.5}}, "det_free": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 1.5}, "60": {"sto_mse": 1.5}}}},
        "4_fold_2": {"table": {"sto_frozen": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 0.8}, "60": {"sto_mse": 0.9}}, "sto_free": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 1.5}, "60": {"sto_mse": 1.5}}, "det_frozen": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 1.5}, "60": {"sto_mse": 1.5}}, "det_free": {"0": {"sto_mse": 1.0}, "30": {"sto_mse": 1.5}, "60": {"sto_mse": 1.5}}}},
    }
    loocv_out = h6_c7.select_family_loocv(syn_loocv)
    assert loocv_out["per_animal"]["2"]["selected_family"] == "sto_frozen"  # held-out animal 2 cannot see its own sto_free=0.1 score
    assert loocv_out["per_animal"]["4"]["selected_family"] == "sto_free"    # held-out animal 4 sees only animal 2

    # 2) estimator_table (lw, tau=1) exact match against evaluate_particle_windows on synthetic particles
    rng_est = np.random.Generator(np.random.PCG64(123))
    n_cal, n_tst, k_p, d_w = 24, 30, 32, 9
    cal_pool = rng_est.standard_normal((n_cal, k_p, d_w)).astype(np.float32)
    tst_pool = rng_est.standard_normal((n_tst, k_p, d_w)).astype(np.float32)
    cal_tgt = rng_est.standard_normal((n_cal, d_w))
    full_tgt = rng_est.standard_normal((n_tst, 24))
    tst_tgt = full_tgt[:, 9:18]
    cal_cids = np.repeat(np.array([0, 1, 2]), n_cal // 3)
    tst_cids = np.repeat(np.array([3, 4, 5]), n_tst // 3)
    tab = h6_c7.estimator_table(
        cal_pool=cal_pool, cal_tgt=cal_tgt, cal_cids=cal_cids, cal_rng=(0, 3),
        tst_pool=tst_pool, tst_tgt=tst_tgt, tst_cids=tst_cids, tst_rng=(3, 6),
    )
    pad_a = np.zeros((n_tst, k_p // 2, 24), dtype=np.float32)
    pad_b = np.zeros((n_tst, k_p // 2, 24), dtype=np.float32)
    pad_a[:, :, 9:18] = tst_pool[:, : k_p // 2]
    pad_b[:, :, 9:18] = tst_pool[:, k_p // 2 :]
    tgts_win = {w: full_tgt[:, s0:s1] for w, (s0, s1) in h6_c6.WINDOWS.items()}
    w_ref = h6_c4.evaluate_particle_windows(
        draws_a=pad_a, draws_b=pad_b, ode_mean=None,
        targets_by_win=tgts_win,
        origins=np.arange(n_tst), cycle_ids=tst_cids, cycle_range=(3, 6), cov_estimator="ledoit_wolf",
    )["W_46"]["cycle_equal_summary"]
    assert abs(tab["lw"]["test_nll_tau1"] - float(w_ref["calibration"]["nll_mean"])) <= 1e-10
    assert abs(tab["trace_S_E"] - float(w_ref["mean_error"]["trace_S_E"])) <= 1e-10

    # 3) Verify horizon_curves scaling identity (R_c_tau_cal == R_c_raw / tau)
    pool_hc = rng_est.standard_normal((n_tst, k_p, 24)).astype(np.float32)
    tgt_hc = rng_est.standard_normal((n_tst, 24))
    curves = h6_c7.horizon_curves(pool=pool_hc, tgt24=tgt_hc, cids=tst_cids, rng=(3, 6), tau=2.0)
    assert np.allclose(curves["Rc_h_tau_cal"], np.asarray(curves["Rc_h_raw"]) / 2.0, atol=1e-12)

    # 4) Verify saved C7 inner scan, clean results JSON, all 10 .npz SHA256s, self-checks, and ControlledSDE replay
    assert h6_c7.DEFAULT_INNER_SCAN.exists() and h6_c7.DEFAULT_C7_RESULTS.exists()
    c7_in = h6_core.strict_json_load(h6_c7.DEFAULT_INNER_SCAN)
    c7_res = h6_core.strict_json_load(h6_c7.DEFAULT_C7_RESULTS)
    assert c7_in["schema"] == "omp.toyoshima.rollout_h6_c7_inner_design_scan.v1" and c7_in["status"] == "ok"
    assert c7_res["schema"] == "omp.toyoshima.rollout_h6_c7_clean_redesign.v1" and c7_res["status"] == "ok"
    assert len(c7_in["tasks"]) == 10 and len(c7_res["tasks"]) == 10
    sc_all = c7_res["cohort_summaries"]["all_10"]["self_check_max_abs_diff"]
    assert max(sc_all.values()) <= 1e-6

    for rid, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{rid}_fold_{fold}"
        t = c7_res["tasks"][key]
        arc = t["operator_archive"]
        npz_path = h6_core.ROOT / arc["path"]
        assert npz_path.exists() and h6_core.sha256_file(npz_path) == arc["sha256"]
        assert t["design"]["family"] == c7_in["loocv_selection"]["per_task"][key]["family"]
    assert len(c7_res["cohort_summaries"]["all_10"]["per_animal_e2_vs_baselines"]) == 5

    t51 = c7_res["tasks"]["5_fold_1"]
    with np.load(h6_core.ROOT / t51["operator_archive"]["path"], allow_pickle=False) as z7:
        mdl7 = {
            "A_lin_rate": z7["c7_A_rate"], "B_vel_rate": z7["c7_B_vel_rate"],
            "G_drv_rate": z7["c7_G_drv_rate"], "b_lin_rate": z7["c7_b_rate"], "q_rate_1step": z7["c7_Q_rate_1step"],
            "rbf_model": {
                "z_mean": z7["c7_rbf_z_mean"], "z_scale": z7["c7_rbf_z_scale"], "centers": z7["c7_rbf_centers"],
                "ell": float(z7["c7_rbf_ell"][0]), "phi_mean": z7["c7_rbf_phi_mean"], "w_nl": z7["c7_rbf_w_nl"],
                "clip_scale": z7["c7_rbf_clip_scale"], "lam_nl": math.inf if t51["design"]["lam_nl"] is None else float(t51["design"]["lam_nl"]),
            },
            "diff_model": {"phi_mean": np.zeros(1), "phi_scale": np.ones(1), "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0, "lam_diff": math.inf, "state_dim": 3},
        }
        sde7 = h6_c5._build_fine_rate_controlled_sde(mdl7, dt_step=1.0, kappa=float(z7["c7_kappa_s"][0]))
        assert sde7.contract.dt == 1.0 and sde7.contract.state_dim == 3 and sde7.contract.control_dim == 13
        step_out = sde7.step(torch.zeros(2, 3, dtype=torch.float32), torch.zeros(2, 13, dtype=torch.float32))
        assert step_out.shape == (2, 3) and torch.isfinite(step_out).all()


def test_c8_zero_noise_frozen_blend_ablation() -> None:
    # 1) Verify rollout_deterministic_macro_ode matches rollout_macro_controlled_sde_particles['ode_mean'] bit-for-bit
    rng_s = np.random.default_rng(19)
    x_syn = rng_s.standard_normal((400, 3))
    u_syn = np.zeros(400, dtype=np.float64)
    drv_dim = int(h6_core.b1_pipeline.driver_features(u_syn, np.array([60]), h6_core.H, 0.0, 10.0).shape[1])
    sde_syn, _ = h6_c4.build_macro_controlled_sde(
        A_lin=0.75 * np.eye(3), B_lin=0.1 * np.eye(3), G_lin=np.zeros((3, drv_dim)), b_lin=np.array([0.1, -0.05, 0.02]),
        rbf_model={"lam_nl": math.inf, "z_mean": np.zeros(6 + drv_dim), "z_scale": np.ones(6 + drv_dim), "centers": np.zeros((1, 6 + drv_dim)), "ell": 1.0, "phi_mean": np.zeros((1, 1)), "w_nl": np.zeros((1, 3)), "clip_scale": np.ones(3)},
        diff_model={"lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1), "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0},
        Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    origins = np.array([50, 75, 100])
    det_syn = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_syn, state_all=x_syn, u_nom=u_syn, origins=origins, first_frame=0.0, half_period=10.0, steps=8,
    )
    sto_syn = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_syn, state_all=x_syn, u_nom=u_syn, origins=origins, first_frame=0.0, half_period=10.0,
        steps=8, draws_per_block=4, record_id="2", fold=1, model_tag="T8", seed_stream="t8", eval_dim=3, antithetic=True,
    )
    assert np.allclose(det_syn, sto_syn["ode_mean"], atol=1e-7)

    # 2) Verify saved C8 zero-noise ablation results across all 10 tasks & 5 animals
    assert h6_c8.DEFAULT_C8_RESULTS.exists()
    c8 = h6_core.strict_json_load(h6_c8.DEFAULT_C8_RESULTS)
    assert c8["schema"] == "omp.toyoshima.rollout_h6_c8_zero_noise_blend.v1" and c8["status"] == "ok"
    assert len(c8["tasks"]) == 10 and set(c8["per_animal_summary"].keys()) == {"2", "4", "5", "6", "7"}
    assert float(c8["max_repro_abs_diff_vs_saved_c6_SE"]) <= 1e-10
    for key, t in c8["tasks"].items():
        for arm in ("C8_Det_Raw", "C8_Det_Huber", "C8_Det_Gated_Blend"):
            for w in ("W_46", "W_68"):
                # Strictly mean-error only; no Gaussian NLL key forced on deterministic arms
                assert "calibration" not in t["arms"][arm][w]
                se = float(t["arms"][arm][w]["cycle_equal_summary"]["trace_S_E"])
                assert math.isfinite(se)
        # Reproducibility identity with C8_Det_Gated_Blend S_E = D_mean + centered
        sm = t["arms"]["C8_Det_Gated_Blend"]["W_46"]["cycle_equal_summary"]
        assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def test_c9_self_contained_spectral_band_no_collapse_no_explosion() -> None:
    rng = np.random.default_rng(202611181)
    # 1) Singular-value trapping by project_to_spectral_band for both weak and explosive matrices
    a_weak = 0.15 * rng.standard_normal((3, 3))
    a_exp = 2.40 * rng.standard_normal((3, 3))
    for raw in (a_weak, a_exp):
        proj = h6_c9.project_to_spectral_band(raw, gamma_min=0.78, gamma_max=0.96)
        sv = np.linalg.svd(proj, compute_uv=False)
        assert float(np.min(sv)) >= 0.78 - 1e-12
        assert float(np.max(sv)) <= 0.96 + 1e-12

    # 2) 8-step autonomous rollout energy ratio check: collapse vs explosion vs bounded band
    theta = 0.35
    rot = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    a_bounded = h6_c9.project_to_spectral_band(0.92 * rot, gamma_min=0.88, gamma_max=0.96)
    a_collapse = 0.25 * rot
    a_explode = 1.22 * rot

    h0 = rng.standard_normal((40, 3))
    e0 = float(np.mean(np.linalg.norm(h0, axis=1)))
    cur_b, cur_c, cur_e = h0.copy(), h0.copy(), h0.copy()
    e_b, e_c, e_e = [], [], []
    for _ in range(8):
        cur_b = cur_b @ a_bounded.T
        cur_c = cur_c @ a_collapse.T
        cur_e = cur_e @ a_explode.T
        e_b.append(float(np.mean(np.linalg.norm(cur_b, axis=1))) / e0)
        e_c.append(float(np.mean(np.linalg.norm(cur_c, axis=1))) / e0)
        e_e.append(float(np.mean(np.linalg.norm(cur_e, axis=1))) / e0)

    assert all(0.35 <= ratio <= 1.15 for ratio in e_b), f"bounded energy ratio out of range: {e_b}"
    assert e_c[5] < 0.01 and e_c[7] < 0.001, f"weak matrix did not collapse: {e_c}"
    assert e_e[7] > 2.5, f"unbounded matrix did not explode: {e_e}"


def test_c9_kimi_delta_ttt_strict_causality() -> None:
    rng = np.random.default_rng(202611182)
    T, C, L_r, H = 1600, 10, 300, h6_core.H
    edges = np.array([0, 400, 800, 1200, 1600], dtype=np.int64)
    fit_cycles = [0, 2]
    fit_slice = slice(0, 800)
    t_grid = np.linspace(0.0, 32.0, T)
    u_nom = np.sin(2.0 * math.pi * t_grid / 6.0)
    latent = np.column_stack((np.sin(t_grid), np.cos(t_grid), 0.5 * np.sin(0.5 * t_grid)))
    load_m = rng.standard_normal((3, C))
    y_base = latent @ load_m + 0.15 * rng.standard_normal((T, C))

    chart = h6_core.b1_core.PCAChart.fit(y_base[fit_slice])
    csf_base = h6_c9.extract_causal_slow_fast_perp(y_base, chart, fit_slice, L_r)
    drv_dim = int(h6_core.b1_pipeline.driver_features(u_nom, np.array([60]), H, 0.0, 200.0).shape[1])
    rbf_none = {
        "lam_nl": math.inf, "z_mean": np.zeros(6 + drv_dim), "z_scale": np.ones(6 + drv_dim),
        "centers": np.zeros((1, 6 + drv_dim)), "ell": 1.0, "phi_mean": np.zeros((1, 1)),
        "w_nl": np.zeros((1, 3)), "clip_scale": np.ones(3),
    }
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0,
    }
    sde_raw, _ = h6_c4.build_macro_controlled_sde(
        A_lin=0.72 * np.eye(3), B_lin=-0.05 * np.eye(3), G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    sde_hub, _ = h6_c4.build_macro_controlled_sde(
        A_lin=0.68 * np.eye(3), B_lin=0.05 * np.eye(3), G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    z_op = h6_c9.fit_self_contained_z_operator(
        y=y_base, u_nom=u_nom, chart=chart, s_arr=csf_base["s"], x_arr=csf_base["x"],
        u_perp=csf_base["u_perp"], sde_hub=sde_hub, sde_raw=sde_raw, edges=edges,
        fit_cycles=fit_cycles, first_frame=0.0, half_period=200.0, cycle_frames=L_r, min_origin=L_r + H,
    )
    op_h = z_op["op_h"]
    C_s = z_op["c_sh_by_lam"][1.0]["C_sh_s"]
    C_x = z_op["c_sh_by_lam"][1.0]["C_sh_x"]

    u_test = 1350
    eval_origins = np.array([u_test], dtype=np.int64)
    y_pert = y_base.copy()
    y_pert[u_test + 1 :, :] += 500.0 * rng.standard_normal((T - u_test - 1, C))
    csf_pert = h6_c9.extract_causal_slow_fast_perp(y_pert, chart, fit_slice, L_r)

    def _run_at_u(csf: dict[str, Any]) -> dict[str, Any]:
        y_perp_s = csf["y_perp"]
        h_obs_all = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
        h_filt = h6_c9.assimilate_causal_h_state(
            h_obs=h_obs_all, s_arr=csf["s"], u_nom=u_nom, op_h=op_h, first_frame=0.0, half_period=200.0,
        )
        assert y_perp_s.shape == y_base.shape
        return h6_c9.run_kimi_delta_ttt_rollout(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom,
            edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
            first_frame=0.0, half_period=200.0, cycle_frames=L_r, steps=8,
            eta_ttt=0.1, kappa_prior=1.0, d_scale=1.0,
            op_h=op_h, h_filt_all=h_filt, C_sh_s=C_s, C_sh_x=C_x, zeta=1.0,
        )

    out_base = _run_at_u(csf_base)
    out_pert = _run_at_u(csf_pert)
    for kname in ("alpha_u", "W_eval", "pred_blend", "pred_raw", "pred_hub", "h_traj"):
        assert float(np.max(np.abs(out_base[kname] - out_pert[kname]))) == 0.0, f"future leakage in {kname}"


def test_c9_saved_results_integrity() -> None:
    assert h6_c9.DEFAULT_C9_RESULTS.exists()
    c9 = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    assert c9["schema"] == "omp.toyoshima.rollout_h6_c9_self_contained_kimi_ttt.v1" and c9["status"] == "ok"
    assert len(c9["tasks"]) == 10 and set(c9["per_animal_summary"].keys()) == {"2", "4", "5", "6", "7"}
    assert float(c9["max_arm1_abs_diff_vs_saved_c8_det_SE"]) <= 1e-9

    for tkey, tv in c9["tasks"].items():
        hd = tv["hidden_state_diagnostics"]
        assert set(hd.keys()) == {"C9_SelfZ", "Arm3_unconstrained_q", "Unbounded_divergent_q"}
        assert 0.35 <= float(hd["C9_SelfZ"]["E_step6"]) <= 1.20, f"C9_SelfZ E6 out of range in {tkey}"
        assert 0.35 <= float(hd["C9_SelfZ"]["E_step8"]) <= 1.15, f"C9_SelfZ E8 out of range in {tkey}"
        for arm in h6_c9.ARM_ORDER:
            assert arm in tv["arms"], f"missing {arm} in {tkey}"
            for w in ("W_46", "W_68"):
                assert "calibration" not in tv["arms"][arm][w]
                sm = tv["arms"][arm][w]["cycle_equal_summary"]
                assert math.isfinite(float(sm["trace_S_E"]))
                assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def test_c10_snr_spectral_band_and_closed_loop_alignment() -> None:
    rng = np.random.default_rng(202611183)
    # 1) SNR-gated spectral band: strong/excessive modes mapped to [0.78, 0.94], weak noise mode NOT inflated
    u_orth, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    v_orth, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    A_mixed = u_orth @ np.diag([1.50, 0.70, 0.12]) @ v_orth.T
    A_hs_in = rng.standard_normal((3, 3)) * 0.2
    B_hs_in = rng.standard_normal((3, 3)) * 0.1
    G_h_in = rng.standard_normal((3, 10))
    b_h_in = np.ones(3, dtype=np.float64)

    res = h6_c10.project_to_snr_spectral_band(
        A_mixed, A_hs_in, B_hs_in, G_h_in, b_h_in,
        gamma_min=0.78, gamma_max=0.94, sigma_noise=0.25, sigma_full=0.55,
    )
    sv = np.sort(res["sv_proj"])[::-1]
    assert math.isclose(float(sv[0]), 0.94, abs_tol=1e-10), f"excessive sv not capped to 0.94: {sv}"
    assert math.isclose(float(sv[1]), 0.78, abs_tol=1e-10), f"strong sv not floored to 0.78: {sv}"
    assert math.isclose(float(sv[2]), 0.12, abs_tol=1e-10), f"weak noise sv artificially inflated: {sv}"
    # Weak-mode row gain should be damped vs strong-mode row gain
    b_proj_in_u = u_orth.T @ res["b_h"]
    assert abs(float(b_proj_in_u[2])) < 0.6 * abs(float(b_proj_in_u[0]))

    # 2) Closed-loop alignment strictly lowers 6-step latent rollout loss on fit origins
    T, H = 900, h6_core.H
    t_grid = np.linspace(0.0, 20.0, T)
    u_nom = np.sin(t_grid)
    h_obs = np.column_stack((np.sin(0.8 * t_grid), np.cos(0.8 * t_grid), 0.5 * np.sin(1.6 * t_grid)))
    s_arr = 0.3 * np.column_stack((np.cos(t_grid), np.sin(t_grid), np.zeros(T)))
    drv_dim = int(h6_core.b1_pipeline.driver_features(u_nom, np.array([60]), H, 0.0, 150.0).shape[1])
    op_init = {
        "d_h": 3, "gamma_min": 0.78, "gamma_max": 0.94,
        "A_hh": 0.5 * np.eye(3), "B_hh": np.zeros((3, 3)),
        "A_hs": np.zeros((3, 3)), "B_hs": np.zeros((3, 3)),
        "G_h": np.zeros((3, drv_dim)), "b_h": np.zeros(3),
        "sv_A_hh_raw": np.array([0.8, 0.8, 0.8]),
    }
    orig_fit6 = np.arange(100, 600, 4, dtype=np.int64)
    w_norm6 = np.full(orig_fit6.size, 1.0 / float(orig_fit6.size), dtype=np.float64)
    op_aligned = h6_c10.align_h_operator_closed_loop(
        op_h_init=op_init, h_obs_all=h_obs, s_arr=s_arr, u_nom=u_nom,
        orig_fit6=orig_fit6, w_norm6=w_norm6, first_frame=0.0, half_period=150.0, n_h_align_steps=25,
    )
    assert float(op_aligned["align_final_unclipped_loss"]) < float(op_aligned["align_init_roll_loss"])


def test_c10_fullz_dual_gate_ttt_strict_causality() -> None:
    rng = np.random.default_rng(202611184)
    T, C, L_r, H = 1600, 10, 300, h6_core.H
    edges = np.array([0, 400, 800, 1200, 1600], dtype=np.int64)
    fit_cycles = [0, 2]
    fit_slice = slice(0, 800)
    t_grid = np.linspace(0.0, 32.0, T)
    u_nom = np.sin(2.0 * math.pi * t_grid / 6.0)
    latent = np.column_stack((np.sin(t_grid), np.cos(t_grid), 0.5 * np.sin(0.5 * t_grid)))
    load_m = rng.standard_normal((3, C))
    y_base = latent @ load_m + 0.15 * rng.standard_normal((T, C))

    chart = h6_core.b1_core.PCAChart.fit(y_base[fit_slice])
    csf_base = h6_c9.extract_causal_slow_fast_perp(y_base, chart, fit_slice, L_r)
    drv_dim = int(h6_core.b1_pipeline.driver_features(u_nom, np.array([60]), H, 0.0, 200.0).shape[1])
    rbf_none = {
        "lam_nl": math.inf, "z_mean": np.zeros(6 + drv_dim), "z_scale": np.ones(6 + drv_dim),
        "centers": np.zeros((1, 6 + drv_dim)), "ell": 1.0, "phi_mean": np.zeros((1, 1)),
        "w_nl": np.zeros((1, 3)), "clip_scale": np.ones(3),
    }
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0,
    }
    sde_raw, _ = h6_c4.build_macro_controlled_sde(
        A_lin=0.72 * np.eye(3), B_lin=-0.05 * np.eye(3), G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    sde_hub, _ = h6_c4.build_macro_controlled_sde(
        A_lin=0.68 * np.eye(3), B_lin=0.05 * np.eye(3), G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    z_op = h6_c10.fit_closed_loop_self_contained_z_operator(
        y=y_base, u_nom=u_nom, chart=chart, s_arr=csf_base["s"], x_arr=csf_base["x"],
        u_perp=csf_base["u_perp"], sde_hub=sde_hub, sde_raw=sde_raw, edges=edges,
        fit_cycles=fit_cycles, first_frame=0.0, half_period=200.0, cycle_frames=L_r, min_origin=L_r + H,
    )
    op_h = z_op["op_h"]
    C_s = z_op["c_sh_by_lam"][1.0]["C_sh_s"]
    C_x = z_op["c_sh_by_lam"][1.0]["C_sh_x"]

    u_test = 1350
    eval_origins = np.array([u_test], dtype=np.int64)
    y_pert = y_base.copy()
    y_pert[u_test + 1 :, :] += 500.0 * rng.standard_normal((T - u_test - 1, C))
    csf_pert = h6_c9.extract_causal_slow_fast_perp(y_pert, chart, fit_slice, L_r)

    def _run_at_u(csf: dict[str, Any]) -> dict[str, Any]:
        h_obs_all = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
        h_filt = h6_c9.assimilate_causal_h_state(
            h_obs=h_obs_all, s_arr=csf["s"], u_nom=u_nom, op_h=op_h, first_frame=0.0, half_period=200.0,
        )
        return h6_c10.run_c10_fullz_dual_gate_ttt(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom,
            edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
            first_frame=0.0, half_period=200.0, cycle_frames=L_r, steps=8,
            eta_s=0.1, eta_h=0.15, kappa_prior=1.0, kappa_zeta=1.0,
            d_scale_alpha=1.0, d_scale_zeta=1.0,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt,
            C_sh_s=C_s, C_sh_x=C_x, zeta_pre=1.0,
        )

    out_base = _run_at_u(csf_base)
    out_pert = _run_at_u(csf_pert)
    for kname in ("Ws_eval", "Wh_eval", "alpha_3d_eval", "alpha_z_eval", "w_zeta_u", "zeta_u", "pred_blend"):
        assert float(np.max(np.abs(out_base[kname] - out_pert[kname]))) == 0.0, f"future leakage in {kname}"


def test_c10_saved_results_integrity() -> None:
    assert h6_c10.DEFAULT_C10_RESULTS.exists()
    c10 = h6_core.strict_json_load(h6_c10.DEFAULT_C10_RESULTS)
    assert c10["schema"] == "omp.toyoshima.rollout_h6_c10_closed_loop_fullz_ttt.v1" and c10["status"] == "ok"
    assert len(c10["tasks"]) == 10 and set(c10["per_animal_summary"].keys()) == {"2", "4", "5", "6", "7"}
    assert float(c10["max_arm1_abs_diff_vs_saved_c8_det_SE"]) <= 1e-9
    assert float(c10["all10_mean_r2_step6_C10"]) > float(c10["all10_mean_r2_step6_C9"])

    for tkey, tv in c10["tasks"].items():
        for arm in h6_c10.ARM_ORDER_C10:
            assert arm in tv["arms"], f"missing {arm} in {tkey}"
            for w in ("W_46", "W_68"):
                assert "calibration" not in tv["arms"][arm][w]
                sm = tv["arms"][arm][w]["cycle_equal_summary"]
                assert math.isfinite(float(sm["trace_S_E"]))
def _make_c11_synthetic_fixture(seed: int) -> dict[str, Any]:
    """Build deterministic linear-plus-latent synthetic fixture for C11 closed-loop and causality tests."""
    rng = np.random.default_rng(seed)
    T, C, L_r, H = 1600, 10, 300, h6_core.H
    edges = np.array([0, 400, 800, 1200, 1600], dtype=np.int64)
    fit_cycles = [0, 2]
    fit_slice = slice(0, 800)
    t_grid = np.linspace(0.0, 32.0, T)
    u_nom = np.sin(2.0 * math.pi * t_grid / 6.0)
    latent = np.column_stack((np.sin(t_grid), np.cos(t_grid), 0.5 * np.sin(0.5 * t_grid)))
    load_m = rng.standard_normal((3, C))
    y_base = latent @ load_m + 0.15 * rng.standard_normal((T, C))

    chart = h6_core.b1_core.PCAChart.fit(y_base[fit_slice])
    csf_base = h6_c9.extract_causal_slow_fast_perp(y_base, chart, fit_slice, L_r)
    drv_dim = int(h6_core.b1_pipeline.driver_features(u_nom, np.array([60]), H, 0.0, 200.0).shape[1])
    rbf_none = {
        "lam_nl": math.inf, "z_mean": np.zeros(6 + drv_dim), "z_scale": np.ones(6 + drv_dim),
        "centers": np.zeros((1, 6 + drv_dim)), "ell": 1.0, "phi_mean": np.zeros((1, 1)),
        "w_nl": np.zeros((1, 3)), "clip_scale": np.ones(3),
    }
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0,
    }
    A_raw = 0.72 * np.eye(3)
    B_raw = -0.05 * np.eye(3)
    A_hub = 0.68 * np.eye(3)
    B_hub = 0.05 * np.eye(3)
    sde_raw, _ = h6_c4.build_macro_controlled_sde(
        A_lin=A_raw, B_lin=B_raw, G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    sde_hub, _ = h6_c4.build_macro_controlled_sde(
        A_lin=A_hub, B_lin=B_hub, G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    z_op = h6_c11.fit_c11_exact_closed_loop_z_operator(
        y=y_base, u_nom=u_nom, chart=chart, s_arr=csf_base["s"], x_arr=csf_base["x"], o_arr=csf_base["o"],
        thr_x=csf_base["huber_x"]["thr"], alpha_hub_scalar=csf_base["huber_x"]["alpha"],
        u_perp=csf_base["u_perp"], sde_hub=sde_hub, sde_raw=sde_raw,
        A_raw=A_raw, B_raw=B_raw, A_hub=A_hub, B_hub=B_hub,
        edges=edges, fit_cycles=fit_cycles, first_frame=0.0, half_period=200.0, cycle_frames=L_r, min_origin=L_r + H,
    )
    return {
        "rng": rng, "T": T, "C": C, "L_r": L_r, "H": H,
        "edges": edges, "fit_cycles": fit_cycles, "fit_slice": fit_slice,
        "u_nom": u_nom, "y_base": y_base, "chart": chart, "csf_base": csf_base,
        "sde_raw": sde_raw, "sde_hub": sde_hub, "z_op": z_op,
    }


def test_c11_exact_closed_loop_c_sh_improves_cascade_fit() -> None:
    fx = _make_c11_synthetic_fixture(202611185)
    audit = fx["z_op"]["c_sh_closed_audit"]
    assert float(audit["best_closed_reg_loss"]) <= float(audit["zero_closed_loss"])
    for lam_sh in h6_c11.LAM_SH_GRID_C11:
        c_pair = fx["z_op"]["c_sh_by_lam"][float(lam_sh)]
        assert c_pair["C_sh_s"].shape == (3, 2 * h6_c10.D_H_DEFAULT)
        assert c_pair["C_sh_x"].shape == (3, 2 * h6_c10.D_H_DEFAULT)
        assert np.all(np.isfinite(c_pair["C_sh_s"])) and np.all(np.isfinite(c_pair["C_sh_x"]))

    H = fx["H"]
    stream_origins = np.arange(0, 600, 10, dtype=np.int64)
    eval_origins = np.array([stream_origins[-1] + 6 * H], dtype=np.int64)
    n_st = stream_origins.size

    # Sub-threshold surprise (0.10 <= surp_thresh=0.25): gamma_surp=0 and 64 must match identically.
    err_a_lo = np.full(n_st, 1.10, dtype=np.float64)
    err_b_lo = np.full(n_st, 1.00, dtype=np.float64)
    err_c_lo = np.full(n_st, 0.90, dtype=np.float64)
    w_lo_0 = h6_c11.compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_a_lo, err_b_sq=err_b_lo, err_cross=err_c_lo,
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=300, kappa_prior=4.0, gamma_surp=0.0, surp_thresh=0.25,
    )
    w_lo_64 = h6_c11.compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_a_lo, err_b_sq=err_b_lo, err_cross=err_c_lo,
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=300, kappa_prior=4.0, gamma_surp=64.0, surp_thresh=0.25,
    )
    assert abs(float(w_lo_64[0]) - float(w_lo_0[0])) <= 1e-12

    # Supra-threshold surprise (2.0 > 0.25) with branch B strictly superior: gamma_surp=64 relaxes prior toward 1.
    err_a_hi = np.full(n_st, 3.00, dtype=np.float64)
    err_b_hi = np.full(n_st, 1.00, dtype=np.float64)
    err_c_hi = np.full(n_st, 0.50, dtype=np.float64)
    w_hi_0 = h6_c11.compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_a_hi, err_b_sq=err_b_hi, err_cross=err_c_hi,
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=300, kappa_prior=4.0, gamma_surp=0.0, surp_thresh=0.25,
    )
    w_hi_64 = h6_c11.compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_a_hi, err_b_sq=err_b_hi, err_cross=err_c_hi,
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=300, kappa_prior=4.0, gamma_surp=64.0, surp_thresh=0.25,
    )
    assert float(w_hi_64[0]) > float(w_hi_0[0]) + 0.05


def _assert_two_stage_ttt_causality(
    *,
    fx: dict[str, Any],
    run_fn: Any,
    u_cold: int,
    u_mid: int,
    u_late: int,
) -> dict[str, Any]:
    """Assert zero future leakage at both an active intermediate origin u_mid and final u_late."""
    rng, T, C, L_r = fx["rng"], fx["T"], fx["C"], fx["L_r"]
    eval_origins = np.array([u_cold, u_mid, u_late], dtype=np.int64)
    out_base = run_fn(fx["csf_base"], eval_origins)

    assert float(out_base["arm4"]["beta_ttt_u"][0]) == 0.0
    assert float(out_base["arm4"]["beta_ttt_u"][1]) > 0.0, (
        f"u_mid={u_mid} must actively engage beta_ttt_u (> 0) to verify causal d_scale_beta prefix; "
        f"got beta_ttt_u={out_base['arm4']['beta_ttt_u'].tolist()}"
    )

    for label, u_cut, check_slice in (("mid", u_mid, slice(0, 2)), ("late", u_late, slice(0, 3))):
        y_pert = fx["y_base"].copy()
        y_pert[u_cut + 1 :, :] += 500.0 * rng.standard_normal((T - u_cut - 1, C))
        csf_pert = h6_c9.extract_causal_slow_fast_perp(y_pert, fx["chart"], fx["fit_slice"], L_r)
        out_pert = run_fn(csf_pert, eval_origins)
        for kname in ("Ws_eval", "Wh_eval"):
            diff = float(np.max(np.abs(out_base[kname][check_slice] - out_pert[kname][check_slice])))
            assert diff == 0.0, f"{label} future leakage in {kname}: max diff={diff}"
        for kname in ("pred_blend", "alpha_3d_eval", "alpha_z_eval", "w_zeta_u"):
            diff = float(np.max(np.abs(out_base["arm3"][kname][check_slice] - out_pert["arm3"][kname][check_slice])))
            assert diff == 0.0, f"{label} future leakage in arm3.{kname}: max diff={diff}"
        for kname in ("pred_blend", "beta_ttt_u", "alpha_3d_eval", "alpha_z_eval", "w_zeta_u"):
            diff = float(np.max(np.abs(out_base["arm4"][kname][check_slice] - out_pert["arm4"][kname][check_slice])))
            assert diff == 0.0, f"{label} future leakage in arm4.{kname}: max diff={diff}"
    return out_base


def test_c11_surprise_selfval_strict_causality() -> None:
    fx = _make_c11_synthetic_fixture(202611186)
    L_r = fx["L_r"]
    # Apply post-fit regime drift strictly after fit_slice (800) so TTT activates at u_mid=1260
    y_drift = fx["y_base"].copy()
    y_drift[805:] += 2.0
    fx["y_base"] = y_drift
    fx["csf_base"] = h6_c9.extract_causal_slow_fast_perp(y_drift, fx["chart"], fx["fit_slice"], L_r)
    z_op = fx["z_op"]
    op_h = z_op["op_h"]
    C_s = z_op["c_sh_by_lam"][1.0]["C_sh_s"]
    C_x = z_op["c_sh_by_lam"][1.0]["C_sh_x"]

    def _run_c11(csf: dict[str, Any], eval_origins: np.ndarray) -> dict[str, Any]:
        h_obs_all = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
        h_filt = h6_c9.assimilate_causal_h_state(
            h_obs=h_obs_all, s_arr=csf["s"], u_nom=fx["u_nom"], op_h=op_h, first_frame=0.0, half_period=200.0,
        )
        return h6_c11.run_c11_surprise_selfval_ttt(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf["huber_x"]["alpha"], alpha_pre=0.5, u_nom=fx["u_nom"],
            edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
            first_frame=0.0, half_period=200.0, cycle_frames=L_r, steps=8,
            eta_s=0.1, eta_h=0.15, kappa_prior=1.0, gamma_surp=16.0, kappa_zeta=1.0, kappa_beta=0.25,
            d_scale_alpha=1.0, d_scale_zeta=1.0,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt,
            C_sh_s=C_s, C_sh_x=C_x, zeta_pre=1.0,
        )

    _assert_two_stage_ttt_causality(fx=fx, run_fn=_run_c11, u_cold=810, u_mid=1260, u_late=1350)


def test_c11_saved_results_integrity() -> None:
    assert h6_c11.DEFAULT_C11_RESULTS.exists()
    c11 = h6_core.strict_json_load(h6_c11.DEFAULT_C11_RESULTS)
    assert c11["schema"] == "omp.toyoshima.rollout_h6_c11_closed_loop_surprise_ttt.v1" and c11["status"] == "ok"
    assert len(c11["tasks"]) == 10 and set(c11["per_animal_summary"].keys()) == {"2", "4", "5", "6", "7"}
    assert float(c11["max_arm1_abs_diff_vs_saved_c8_det_SE"]) <= 1e-9

    for tkey, tv in c11["tasks"].items():
        for audit in (tv["inner_selection"]["in_csh_audit"], tv["final_csh_audit"]):
            assert float(audit["best_closed_reg_loss"]) <= float(audit["zero_closed_loss"]) + 1e-12
        for arm in h6_c11.ARM_ORDER_C11:
            assert arm in tv["arms"], f"missing {arm} in {tkey}"
            for w in ("W_46", "W_68"):
                assert "calibration" not in tv["arms"][arm][w]
                sm = tv["arms"][arm][w]["cycle_equal_summary"]
                assert math.isfinite(float(sm["trace_S_E"]))
                assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def _make_c11b_rate_fixture(seed: int, H_step: int = 20) -> dict[str, Any]:
    """Synthetic fixture supporting arbitrary physical macro step H_step (e.g. 20 at ~4 Hz)."""
    rng = np.random.default_rng(seed)
    T, C, L_r, Hs = 1200, 10, 240, int(H_step)
    edges = np.array([0, 300, 600, 900, 1200], dtype=np.int64)
    fit_cycles = [0, 2]
    fit_slice = slice(0, 600)
    t_grid = np.linspace(0.0, 24.0, T)
    u_nom = np.sin(2.0 * math.pi * t_grid / 5.0)
    latent = np.column_stack((np.sin(t_grid), np.cos(t_grid), 0.5 * np.sin(0.5 * t_grid)))
    y_base = latent @ rng.standard_normal((3, C)) + 0.15 * rng.standard_normal((T, C))

    chart = h6_core.b1_core.PCAChart.fit(y_base[fit_slice])
    csf_base = h6_c9.extract_causal_slow_fast_perp(y_base, chart, fit_slice, L_r)
    drv_dim = int(h6_c11b.driver_features_step(u_nom, np.array([60]), Hs, 0.0, 120.0).shape[1])
    rbf_none = {
        "lam_nl": math.inf, "z_mean": np.zeros(6 + drv_dim), "z_scale": np.ones(6 + drv_dim),
        "centers": np.zeros((1, 6 + drv_dim)), "ell": 1.0, "phi_mean": np.zeros((1, 1)),
        "w_nl": np.zeros((1, 3)), "clip_scale": np.ones(3),
    }
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0,
    }
    A_raw, B_raw = 0.72 * np.eye(3), -0.05 * np.eye(3)
    A_hub, B_hub = 0.68 * np.eye(3), 0.05 * np.eye(3)
    sde_raw, _ = h6_c4.build_macro_controlled_sde(
        A_lin=A_raw, B_lin=B_raw, G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    sde_hub, _ = h6_c4.build_macro_controlled_sde(
        A_lin=A_hub, B_lin=B_hub, G_lin=np.zeros((3, drv_dim)), b_lin=np.zeros(3),
        rbf_model=rbf_none, diff_model=diff_none, Q_1step=0.05 * np.eye(3), dt=1.0, kappa=1.0,
    )
    z_op = h6_c11b.fit_c11b_z_operator_step(
        y=y_base, u_nom=u_nom, chart=chart, s_arr=csf_base["s"], x_arr=csf_base["x"], o_arr=csf_base["o"],
        thr_x=csf_base["huber_x"]["thr"], alpha_hub_scalar=csf_base["huber_x"]["alpha"],
        u_perp=csf_base["u_perp"], sde_hub=sde_hub, sde_raw=sde_raw,
        A_raw=A_raw, B_raw=B_raw, A_hub=A_hub, B_hub=B_hub,
        edges=edges, fit_cycles=fit_cycles, first_frame=0.0, half_period=120.0,
        cycle_frames=L_r, H_step=Hs, min_origin=L_r + Hs,
    )
    return {
        "rng": rng, "T": T, "C": C, "L_r": L_r, "H_step": Hs,
        "edges": edges, "fit_cycles": fit_cycles, "fit_slice": fit_slice,
        "u_nom": u_nom, "y_base": y_base, "chart": chart, "csf_base": csf_base,
        "sde_raw": sde_raw, "sde_hub": sde_hub, "z_op": z_op,
    }


def test_c11b_rate_parameterized_engine_scales_physical_H() -> None:
    assert h6_c11b.physical_step_frames(5.713763) == 29
    assert h6_c11b.physical_step_frames(4.05) == 20
    assert h6_c11b.physical_step_frames(3.69) == 18

    fx = _make_c11b_rate_fixture(202611187, H_step=20)
    op_h = fx["z_op"]["op_h"]
    assert op_h["G_h"].shape == (3, 20 + 8)
    assert np.all(np.isfinite(fx["z_op"]["c_sh_by_mode"]["step1"][1.0]["C_sh_s"]))
    # Check V3^T E == 0 orthogonality on H_step=20 encoder
    assert float(np.max(np.abs(fx["chart"].components.T @ op_h["E"]))) <= 1e-11

    # Check dead-zone surp_thresh=0.50 behavior in compute_surprise_adaptive_gate_step with H_step=20
    Hs = fx["H_step"]
    stream_origins = np.arange(0, 400, 8, dtype=np.int64)
    eval_origins = np.array([stream_origins[-1] + 6 * Hs], dtype=np.int64)
    n_st = stream_origins.size
    w0 = h6_c11b.compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=np.full(n_st, 1.3), err_b_sq=np.full(n_st, 1.0), err_cross=np.full(n_st, 0.9),
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=240, H_step=Hs, kappa_prior=16.0, gamma_surp=0.0, surp_thresh=0.50,
    )
    w64_sub = h6_c11b.compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=np.full(n_st, 1.3), err_b_sq=np.full(n_st, 1.0), err_cross=np.full(n_st, 0.9),
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=240, H_step=Hs, kappa_prior=16.0, gamma_surp=64.0, surp_thresh=0.50,
    )
    assert abs(float(w64_sub[0]) - float(w0[0])) <= 1e-12

    # Verify interior fractional causal prefix d_scale_stream invariance vs future d_scale entries
    eval_ms = np.array([6 * Hs - 1, 320, stream_origins[-1] + 6 * Hs], dtype=np.int64)
    fut_mask = (stream_origins + 6 * Hs) > int(eval_ms[1])
    assert bool(np.any(fut_mask)) and bool(np.any(~fut_mask))
    ds_a = np.full(n_st, 0.5, dtype=np.float64)
    ds_b = np.where(fut_mask, 20.0, 0.5)
    w_ca = h6_c11b.compute_surprise_adaptive_gate_step(
        eval_origins=eval_ms, stream_origins=stream_origins,
        err_a_sq=np.full(n_st, 1.3), err_b_sq=np.full(n_st, 1.0), err_cross=np.full(n_st, 0.9),
        d_scale=0.05, prior_weight_val=0.0, cycle_frames=240, H_step=Hs, kappa_prior=4.0, gamma_surp=16.0,
        surp_thresh=0.50, d_scale_stream=ds_a, scale_floor=0.05,
    )
    w_cb = h6_c11b.compute_surprise_adaptive_gate_step(
        eval_origins=eval_ms, stream_origins=stream_origins,
        err_a_sq=np.full(n_st, 1.3), err_b_sq=np.full(n_st, 1.0), err_cross=np.full(n_st, 0.9),
        d_scale=0.05, prior_weight_val=0.0, cycle_frames=240, H_step=Hs, kappa_prior=4.0, gamma_surp=16.0,
        surp_thresh=0.50, d_scale_stream=ds_b, scale_floor=0.05,
    )
    assert 0.0 < float(w_ca[1]) < 1.0
    assert float(w_ca[1]) == float(w_cb[1])
    assert float(w_ca[2]) != float(w_cb[2])


def test_c11b_step_strict_causality_and_protocol_lock() -> None:
    fx = _make_c11b_rate_fixture(202611188, H_step=20)
    L_r, Hs = fx["L_r"], fx["H_step"]
    z_op = fx["z_op"]
    op_h = z_op["op_h"]
    c_p = z_op["c_sh_by_mode"]["step1"][1.0]

    def _run(csf: dict[str, Any], eval_origins: np.ndarray) -> dict[str, Any]:
        h_obs_all = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
        h_filt = h6_c11b.assimilate_causal_h_state_step(
            h_obs=h_obs_all, s_arr=csf["s"], u_nom=fx["u_nom"], op_h=op_h, first_frame=0.0, half_period=120.0, H_step=Hs,
        )
        return h6_c11b.run_c11b_surprise_selfval_ttt_step(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf["huber_x"]["alpha"], alpha_pre=0.5, u_nom=fx["u_nom"],
            edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
            first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8,
            eta_s=0.1, eta_h=0.15, kappa_prior=16.0, gamma_surp=16.0, kappa_zeta=1.0, kappa_beta=0.25,
            d_scale_alpha=1.0, d_scale_zeta=1.0,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt,
            C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta_pre=1.0,
        )

    _assert_two_stage_ttt_causality(fx=fx, run_fn=_run, u_cold=610, u_mid=920, u_late=1040)

    lock_sha = h6_c11b.frozen_protocol_descriptor()["protocol_sha256"]
    assert h6_core.strict_json_load(h6_c11b.DEFAULT_C11B_RESULTS)["protocol_lock"]["protocol_sha256"] == lock_sha
    assert h6_core.strict_json_load(h6_c11b.DEFAULT_BLIND_RESULTS)["protocol_lock"]["protocol_sha256"] == lock_sha


def test_c11b_and_blind_saved_results_integrity() -> None:
    assert h6_c11b.DEFAULT_C11B_RESULTS.exists() and h6_c11b.DEFAULT_BLIND_RESULTS.exists()
    c11b = h6_core.strict_json_load(h6_c11b.DEFAULT_C11B_RESULTS)
    assert c11b["schema"] == "omp.toyoshima.rollout_h6_c11b_surprise_prior.v1" and c11b["status"] == "ok"
    assert len(c11b["tasks"]) == 10 and set(c11b["per_animal_summary"].keys()) == {"2", "4", "5", "6", "7"}
    assert float(c11b["max_arm1_abs_diff_vs_saved_c8_det_SE"]) <= 1e-9

    blind = h6_core.strict_json_load(h6_c11b.DEFAULT_BLIND_RESULTS)
    assert blind["schema"] == "omp.toyoshima.rollout_h6_c11b_blind_external.v1" and blind["status"] == "ok"
    ca = blind["cohort_awake_anesthesia0"]
    cb = blind["cohort_anesthesia1"]
    assert len(ca["tasks"]) == 14 and set(ca["per_animal_summary"].keys()) == {"1", "15", "17", "20", "22", "23"}
    assert ca["per_animal_summary"]["23"]["record_ids"] == ["23", "24"]
    assert len(cb["tasks"]) == 16 and len(cb["per_animal_summary"]) == 8

    for tkey, tv in list(c11b["tasks"].items()) + list(ca["tasks"].items()) + list(cb["tasks"].items()):
        assert 18 <= int(tv["H_step"]) <= 29
        for arm in h6_c11b.ARM_ORDER_C11B:
            assert arm in tv["arms"], f"missing {arm} in {tkey}"
            for w in ("W_46", "W_68"):
                assert "calibration" not in tv["arms"][arm][w]
                sm = tv["arms"][arm][w]["cycle_equal_summary"]
                assert math.isfinite(float(sm["trace_S_E"]))
                assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def test_c12_centered_burst_guard_and_prior_regret_filter() -> None:
    Hs, cycle_frames = 20, 240
    stream_origins = np.arange(0, 600, 1, dtype=np.int64)
    eval_origins = np.array([stream_origins[-1] + 6 * Hs], dtype=np.int64)
    n_st = int(stream_origins.size)

    # (a) Zero-mean alternating oscillatory bursts (D_mean ~= 0, V_cen >> 3.2 * d_scale):
    #     Despite massive scalar error difference between branches (7.5 vs 13.5), B_cen inflates scale_eff
    #     cubically and keeps w_u tightly locked near prior_weight_val=0.50.
    signs = np.where((stream_origins % 2) == 0, 1.0, -1.0)[:, None]
    e_a_burst = signs * np.full((n_st, 9), math.sqrt(7.5 / 9.0))
    e_b_burst = signs * np.full((n_st, 9), math.sqrt(13.5 / 9.0))
    w_burst = h6_c12.compute_c12_structural_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        e_a_stream=e_a_burst, e_b_stream=e_b_burst,
        err_a_sq=np.sum(e_a_burst * e_a_burst, axis=1),
        err_b_sq=np.sum(e_b_burst * e_b_burst, axis=1),
        err_cross=np.sum(e_a_burst * e_b_burst, axis=1),
        d_scale=1.0, prior_weight_val=0.50, cycle_frames=cycle_frames, H_step=Hs,
        kappa_prior=16.0, gamma_surp=512.0,
    )
    assert abs(float(w_burst[0]) - 0.50) <= 0.02

    # (b) Near-optimal prior (w_star ~= w0 = 0.0) triggers prior-regret filter even at high gamma_surp=512:
    e_a_opt = np.full((n_st, 9), math.sqrt(1.0 / 9.0))
    e_b_opt = np.full((n_st, 9), math.sqrt(3.0 / 9.0))
    w_opt = h6_c12.compute_c12_structural_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        e_a_stream=e_a_opt, e_b_stream=e_b_opt,
        err_a_sq=np.sum(e_a_opt * e_a_opt, axis=1),
        err_b_sq=np.sum(e_b_opt * e_b_opt, axis=1),
        err_cross=np.sum(e_a_opt * e_b_opt, axis=1),
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=cycle_frames, H_step=Hs,
        kappa_prior=16.0, gamma_surp=512.0,
    )
    assert float(w_opt[0]) == 0.0

    # (c) Persistent DC working-point drift where branch B beats prior w0=0.0 (D_mean large, V_cen ~= 0):
    #     gamma_surp=512 unlocks cleanly toward w_star=1.0 relative to static gamma_surp=0.0.
    e_a_dc = np.full((n_st, 9), math.sqrt(3.2 / 9.0))
    e_b_dc = np.full((n_st, 9), math.sqrt(1.0 / 9.0))
    common_dc = dict(
        eval_origins=eval_origins, stream_origins=stream_origins,
        e_a_stream=e_a_dc, e_b_stream=e_b_dc,
        err_a_sq=np.sum(e_a_dc * e_a_dc, axis=1),
        err_b_sq=np.sum(e_b_dc * e_b_dc, axis=1),
        err_cross=np.sum(e_a_dc * e_b_dc, axis=1),
        d_scale=1.0, prior_weight_val=0.0, cycle_frames=cycle_frames, H_step=Hs, kappa_prior=16.0,
    )
    w_dc_static = h6_c12.compute_c12_structural_gate_step(gamma_surp=0.0, **common_dc)
    w_dc_unlock = h6_c12.compute_c12_structural_gate_step(gamma_surp=512.0, **common_dc)
    assert float(w_dc_unlock[0]) >= 0.70 and float(w_dc_unlock[0]) > float(w_dc_static[0]) + 0.40


def test_c12_strict_causality_and_benchmark_all_five_negative() -> None:
    fx = _make_c11b_rate_fixture(202611189, H_step=20)
    L_r, Hs = fx["L_r"], fx["H_step"]
    op_h = fx["z_op"]["op_h"]
    c_p = fx["z_op"]["c_sh_by_mode"]["step1"][1.0]

    def _run(csf: dict[str, Any], eval_origins: np.ndarray) -> dict[str, Any]:
        h_obs_all = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
        h_filt = h6_c11b.assimilate_causal_h_state_step(
            h_obs=h_obs_all, s_arr=csf["s"], u_nom=fx["u_nom"], op_h=op_h, first_frame=0.0, half_period=120.0, H_step=Hs,
        )
        return h6_c12.run_c12_structural_selfval_ttt_step(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf["huber_x"]["alpha"], alpha_pre=0.5, u_nom=fx["u_nom"],
            edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
            first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8,
            eta_s=0.1, eta_h=0.15, kappa_prior=16.0, gamma_surp=512.0, kappa_zeta=1.0, kappa_beta=0.25,
            d_scale_alpha=1.0, d_scale_zeta=1.0, cal_end_frame=int(fx["edges"][2]),
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt,
            C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta_pre=1.0,
        )

    _assert_two_stage_ttt_causality(fx=fx, run_fn=_run, u_cold=610, u_mid=920, u_late=1040)

    assert h6_c12.DEFAULT_C12_RESULTS.exists()
    c12 = h6_core.strict_json_load(h6_c12.DEFAULT_C12_RESULTS)
    c10 = h6_core.strict_json_load(h6_c10.DEFAULT_C10_RESULTS)
    assert c12["schema"] == "omp.toyoshima.rollout_h6_c12_inphase_structural.v1" and c12["status"] == "ok"
    assert float(c12["max_arm1_abs_diff_vs_saved_c8_det_SE"]) <= 1e-12
    for tkey, tv in c12["tasks"].items():
        a2_c12 = float(tv["arms"]["C12_Arm2_AntiOverfitCL_SelfZ_Frozen"]["W_46"]["cycle_equal_summary"]["trace_S_E"])
        a2_c10 = float(c10["tasks"][tkey]["arms"]["C10_Arm2_ClosedLoop_SelfZ_Frozen"]["W_46"]["cycle_equal_summary"]["trace_S_E"])
        assert abs(a2_c12 - a2_c10) <= 1e-8
    pa = c12["per_animal_summary"]
    assert set(pa.keys()) == {"2", "4", "5", "6", "7"}
    for aid in ("2", "4", "5", "6", "7"):
        diff = float(pa[aid]["W_46_mean"]["C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_SE"])
        assert diff < 0.0, f"Animal {aid} failed strict improvement over Arm1: {diff}"
    assert float(pa["5"]["W_46_mean"]["C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_SE"]) < -0.20
    assert float(pa["7"]["W_46_mean"]["C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_SE"]) < -0.15


def test_c12_blind_external_artifact_and_dmean_vs_centered_decomposition() -> None:
    assert h6_c12.DEFAULT_C12_BLIND_RESULTS.exists()
    lock_sha = h6_c12.frozen_protocol_descriptor()["protocol_sha256"]
    c12 = h6_core.strict_json_load(h6_c12.DEFAULT_C12_RESULTS)
    blind = h6_core.strict_json_load(h6_c12.DEFAULT_C12_BLIND_RESULTS)
    assert c12["protocol_lock"]["protocol_sha256"] == lock_sha
    assert blind["protocol_lock"]["protocol_sha256"] == lock_sha
    assert blind["schema"] == "omp.toyoshima.rollout_h6_c12_blind_external.v1" and blind["status"] == "ok"

    ca = blind["cohort_awake_anesthesia0"]
    cb = blind["cohort_anesthesia1"]
    assert len(ca["tasks"]) == 14 and set(ca["per_animal_summary"].keys()) == {"1", "15", "17", "20", "22", "23"}
    assert ca["per_animal_summary"]["23"]["record_ids"] == ["23", "24"]
    assert len(cb["tasks"]) == 16 and len(cb["per_animal_summary"]) == 8

    # Awake Animal 17 (19_fold_1) mitigates C11b's burst recoil (+0.7073 -> +0.1296 for Arm3, +0.0255 for Arm4 vs Arm2)
    # without surpassing Arm2, while Arm4 improves over Arm1 by < -0.90.
    t19_arms = ca["tasks"]["19_fold_1"]["arms"]
    s1_19 = float(t19_arms["C12_Arm1_3D_Frozen"]["W_46"]["cycle_equal_summary"]["trace_S_E"])
    s2_19 = float(t19_arms["C12_Arm2_AntiOverfitCL_SelfZ_Frozen"]["W_46"]["cycle_equal_summary"]["trace_S_E"])
    s3_19 = float(t19_arms["C12_Arm3_Decomposed_StructuralGate"]["W_46"]["cycle_equal_summary"]["trace_S_E"])
    s4_19 = float(t19_arms["C12_Arm4_Full_Structural_SelfVal_KimiTTT"]["W_46"]["cycle_equal_summary"]["trace_S_E"])
    assert s4_19 - s1_19 < -0.90
    assert s2_19 < s4_19 < s3_19 < s2_19 + 0.20

    # Verify honest component attribution counts (W_46 animal/unit means):
    # Structural gate alone (Arm3 < Arm2): benchmark 2/5, awake blind 0/6, anesthesia blind 6/8.
    def _count_lt(unit_map: dict[str, Any], arm_a: str, arm_b: str) -> int:
        return sum(1 for r in unit_map.values() if float(r["W_46_mean"][f"{arm_a}_SE"]) < float(r["W_46_mean"][f"{arm_b}_SE"]))

    assert _count_lt(c12["per_animal_summary"], "C12_Arm3_Decomposed_StructuralGate", "C12_Arm2_AntiOverfitCL_SelfZ_Frozen") == 2
    assert _count_lt(ca["per_animal_summary"], "C12_Arm3_Decomposed_StructuralGate", "C12_Arm2_AntiOverfitCL_SelfZ_Frozen") == 0
    assert _count_lt(cb["per_animal_summary"], "C12_Arm3_Decomposed_StructuralGate", "C12_Arm2_AntiOverfitCL_SelfZ_Frozen") == 6
    assert _count_lt(ca["per_animal_summary"], "C12_Arm4_Full_Structural_SelfVal_KimiTTT", "C12_Arm1_3D_Frozen") == 3
    assert _count_lt(cb["per_animal_summary"], "C12_Arm4_Full_Structural_SelfVal_KimiTTT", "C12_Arm1_3D_Frozen") == 8

    # All 8 anesthetized blind animals strictly improve on both W_46 and W_68
    for aid, row in cb["per_animal_summary"].items():
        assert float(row["W_46_mean"]["C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_SE"]) < 0.0, aid
        assert float(row["W_68_mean"]["C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_SE"]) < 0.0, aid

    # Verify exact tr(D_mean) + tr(centered) == tr(S_E) identity across tasks & unit summaries
    for unit_map in (c12["per_animal_summary"], ca["per_animal_summary"], cb["per_animal_summary"]):
        for row in unit_map.values():
            for wkey in ("W_46_mean", "W_68_mean"):
                w = row[wkey]
                for aname in h6_c12.ARM_ORDER_C12:
                    assert abs(w[f"{aname}_SE"] - (w[f"{aname}_D_mean"] + w[f"{aname}_centered"])) <= 1e-9
    for tv in list(c12["tasks"].values()) + list(ca["tasks"].values()) + list(cb["tasks"].values()):
        for arm in h6_c12.ARM_ORDER_C12:
            for w in ("W_46", "W_68"):
                assert "calibration" not in tv["arms"][arm][w]
                sm = tv["arms"][arm][w]["cycle_equal_summary"]
                assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def test_c13_plain_ewma_exact_equivalence_and_decoupling() -> None:
    import h6_c13_gate_ttt_factorial_card as h6_c13

    rng = np.random.default_rng(202611191)
    H, cycle_frames = h6_core.H, 342
    stream_origins = np.arange(0, 700, 1, dtype=np.int64)
    eval_origins = np.array([100, 350, 700, 700 + 6 * H], dtype=np.int64)
    n_st = stream_origins.size
    e_a = rng.standard_normal((n_st, 9)) * 0.4 + 0.5
    e_b = rng.standard_normal((n_st, 9)) * 0.4 - 0.1
    # Inject AC burst in second half (b_cen >> 3.2)
    t_arr = np.arange(n_st, dtype=np.float64)[:, None]
    e_a[300:] += 4.5 * np.sin(2.0 * math.pi * t_arr[300:] / 12.0)
    e_b[300:] += 4.5 * np.sin(2.0 * math.pi * t_arr[300:] / 12.0)
    err_a_sq = np.sum(e_a * e_a, axis=1)
    err_b_sq = np.sum(e_b * e_b, axis=1)
    err_cross = np.sum(e_a * e_b, axis=1)

    w_c9 = h6_c9.compute_causal_online_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_raw_sq=err_a_sq, err_hub_sq=err_b_sq, err_cross=err_cross,
        d_scale=1.0, alpha_pre=0.5, cycle_frames=cycle_frames, kappa_prior=16.0,
        tau_gate_cycles=h6_c12.TAU_GATE_C12,
    )
    w_ord = h6_c13.compute_plain_ewma_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_a_sq, err_b_sq=err_b_sq, err_cross=err_cross,
        d_scale=1.0, prior_weight_val=0.5, cycle_frames=cycle_frames, H_step=H,
        kappa_prior=16.0, tau_gate_cycles=h6_c12.TAU_GATE_C12,
    )
    assert float(np.max(np.abs(w_c9 - w_ord))) <= 1e-13

    w_str_g0 = h6_c12.compute_c12_structural_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        e_a_stream=e_a, e_b_stream=e_b, err_a_sq=err_a_sq, err_b_sq=err_b_sq, err_cross=err_cross,
        d_scale=1.0, prior_weight_val=0.5, cycle_frames=cycle_frames, H_step=H,
        kappa_prior=16.0, gamma_surp=0.0,
    )
    # C12 structural gate with gamma_surp=0 still shrinks bursts toward prior (differs from plain EWMA)
    assert abs(float(w_str_g0[-1]) - 0.5) < abs(float(w_ord[-1]) - 0.5)

    # Decoupling check: changing alpha gamma_surp does NOT leak into w_zeta or beta_ttt_u under C13 rules
    mock_3d = {
        "pred_raw": np.ones((eval_origins.size, 24)),
        "pred_hub": np.zeros((eval_origins.size, 24)),
        "stream_context": {
            "stream_origins": stream_origins,
            "e_raw_stream": e_a,
            "e_hub_stream": e_b,
            "err_raw_sq": err_a_sq,
            "err_hub_sq": err_b_sq,
            "err_cross": err_cross,
        },
    }
    mock_z = {
        "pred_raw": 0.5 * np.ones((eval_origins.size, 24)),
        "pred_hub": 0.2 * np.ones((eval_origins.size, 24)),
        "stream_context": {
            "stream_origins": stream_origins,
            "e_raw_stream": 0.7 * e_a,
            "e_hub_stream": 0.6 * e_b,
            "err_raw_sq": np.sum((0.7 * e_a) ** 2, axis=1),
            "err_hub_sq": np.sum((0.6 * e_b) ** 2, axis=1),
            "err_cross": np.sum((0.7 * e_a) * (0.6 * e_b), axis=1),
        },
    }
    d_fix_g0 = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="fixed", zeta_mode="plain_ewma", res_3d=mock_3d, res_z=mock_z,
        eval_origins=eval_origins, d_scale_alpha=1.0, d_scale_zeta=1.0,
        alpha_pre=0.5, zeta_pre=1.0, cycle_frames=cycle_frames, H_step=H,
        kappa_prior=4.0, gamma_surp_alpha=0.0, kappa_zeta=1.0,
    )
    d_fix_g512 = h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="fixed", zeta_mode="plain_ewma", res_3d=mock_3d, res_z=mock_z,
        eval_origins=eval_origins, d_scale_alpha=1.0, d_scale_zeta=1.0,
        alpha_pre=0.5, zeta_pre=1.0, cycle_frames=cycle_frames, H_step=H,
        kappa_prior=4.0, gamma_surp_alpha=512.0, kappa_zeta=1.0,
    )
    assert float(np.max(np.abs(d_fix_g0["w_zeta_u"] - d_fix_g512["w_zeta_u"]))) == 0.0


def test_c13_strict_causality_all_gating_modes() -> None:
    import h6_c13_gate_ttt_factorial_card as h6_c13

    for amode, zmode in (("fixed", "fixed_one"), ("plain_ewma", "plain_ewma"), ("c12_structural", "plain_ewma")):
        fx = _make_c11b_rate_fixture(202611192, H_step=20)
        L_r, Hs = fx["L_r"], fx["H_step"]
        op_h = fx["z_op"]["op_h"]
        c_p = fx["z_op"]["c_sh_by_mode"]["step1"][1.0]

        def _run(csf: dict[str, Any], eval_origins: np.ndarray, am: str = amode, zm: str = zmode) -> dict[str, Any]:
            h_obs = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
            h_filt = h6_c11b.assimilate_causal_h_state_step(
                h_obs=h_obs, s_arr=csf["s"], u_nom=fx["u_nom"], op_h=op_h, first_frame=0.0, half_period=120.0, H_step=Hs,
            )
            r3_0 = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
                thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
                alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
                first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.0, kappa_prior=16.0, d_scale_alpha=1.0,
            )
            rz_0 = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
                thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
                alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
                first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.0, kappa_prior=16.0, d_scale_alpha=1.0,
                op_h=op_h, h_obs_all=h_obs, h_filt_all=h_filt, C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta=1.0, eta_h=0.0,
            )
            r3_w = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
                thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
                alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
                first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.1, kappa_prior=16.0, d_scale_alpha=1.0,
            )
            rz_w = h6_c11b._run_c11b_branch_stream_step(
                sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
                thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
                alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_origins,
                first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.1, kappa_prior=16.0, d_scale_alpha=1.0,
                op_h=op_h, h_obs_all=h_obs, h_filt_all=h_filt, C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta=1.0, eta_h=0.15,
            )
            d0 = h6_c13.evaluate_decoupled_dual_gate_step(
                alpha_mode=am, zeta_mode=zm, res_3d=r3_0, res_z=rz_0, eval_origins=eval_origins,
                d_scale_alpha=1.0, d_scale_zeta=1.0, alpha_pre=0.5, zeta_pre=1.0,
                cycle_frames=L_r, H_step=Hs, kappa_prior=16.0, gamma_surp_alpha=512.0, kappa_zeta=1.0,
            )
            dw = h6_c13.evaluate_decoupled_dual_gate_step(
                alpha_mode=am, zeta_mode=zm, res_3d=r3_w, res_z=rz_w, eval_origins=eval_origins,
                d_scale_alpha=1.0, d_scale_zeta=1.0, alpha_pre=0.5, zeta_pre=1.0,
                cycle_frames=L_r, H_step=Hs, kappa_prior=16.0, gamma_surp_alpha=512.0, kappa_zeta=1.0,
            )
            g4 = h6_c13.apply_common_causal_beta_gate_step(
                dual_noW=d0, dual_withW=dw, stream_origins=r3_0["stream_context"]["stream_origins"],
                eval_origins=eval_origins, cycle_frames=L_r, H_step=Hs, kappa_beta=0.25,
            )
            return {
                "Ws_eval": rz_w["Ws_eval"],
                "Wh_eval": rz_w["Wh_eval"],
                "arm3": d0,
                "arm4": {**d0, **g4},
            }

        _assert_two_stage_ttt_causality(fx=fx, run_fn=_run, u_cold=610, u_mid=920, u_late=1040)


def test_c14_bias_only_equivalence_fairness_and_causality() -> None:
    import h6_c13_gate_ttt_factorial_card as h6_c13

    # 1) Exact closed-form 1D scalar bias equivalence & clipping
    rng = np.random.default_rng(202611193)
    Hs, T_st = 20, 400
    origins = np.arange(Hs, T_st - Hs, dtype=np.int64) + Hs  # arrival tau = tmh + Hs
    r_err = rng.standard_normal((origins.size, 3)) * 0.8
    k_ones = np.ones((origins.size, 1), dtype=np.float64)
    eval_origins = np.array([250, 320, 380], dtype=np.int64)
    eta_test = 0.15
    W_bias = h6_c11b._update_kimi_delta_stream_step(
        origins=origins, k_feat=k_ones, r_err=r_err,
        adapt_start_frame=100, eval_origins=eval_origins, H_step=Hs,
        d_out=3, d_phi=1, eta_ttt=eta_test,
        lambda_forget=h6_c9.LAMBDA_FORGET_TTT, w_clip_norm=h6_c9.DELTA_MAX_TTT,
    )
    assert W_bias.shape == (eval_origins.size, 3, 1)

    # Exact closed-form scalar bias recursion: b_t = rho * (1 - lr) * b_{t-1} + lr * r_t, ||b||_2 <= DELTA_MAX_TTT
    forget = float(h6_c9.LAMBDA_FORGET_TTT) ** (1.0 / float(Hs))
    lr = eta_test / float(Hs)
    b = np.zeros(3, dtype=np.float64)
    min_f = int(origins[0])
    for tau in range(100, int(np.max(eval_origins)) + 1):
        idx = tau - min_f
        if 0 <= idx < r_err.shape[0]:
            b = forget * (1.0 - lr) * b + lr * r_err[idx]
            bn = float(np.linalg.norm(b))
            if bn > h6_c9.DELTA_MAX_TTT:
                b = b * (h6_c9.DELTA_MAX_TTT / bn)
        for pos, u_v in enumerate(eval_origins):
            if tau == int(u_v):
                assert float(np.max(np.abs(W_bias[pos, :, 0] - b))) <= 1e-13

    # 2) Active mid-stream two-stage strict causality under bias_only=True
    fx = _make_c11b_rate_fixture(202611194, H_step=20)
    L_r = fx["L_r"]
    op_h = fx["z_op"]["op_h"]
    c_p = fx["z_op"]["c_sh_by_mode"]["step1"][1.0]

    def _run_bias(csf: dict[str, Any], eval_o: np.ndarray) -> dict[str, Any]:
        h_obs = (((csf["u_perp"] - op_h["scaler_u_mean"][None, :]) / op_h["scaler_u_scale"][None, :]) @ op_h["E"] - op_h["h_mean"][None, :]) / op_h["h_sd"][None, :]
        h_filt = h6_c11b.assimilate_causal_h_state_step(
            h_obs=h_obs, s_arr=csf["s"], u_nom=fx["u_nom"], op_h=op_h, first_frame=0.0, half_period=120.0, H_step=Hs,
        )
        r3_0 = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
            alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_o,
            first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.0, kappa_prior=16.0, d_scale_alpha=1.0,
            bias_only=True,
        )
        rz_0 = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
            alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_o,
            first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.0, kappa_prior=16.0, d_scale_alpha=1.0,
            op_h=op_h, h_obs_all=h_obs, h_filt_all=h_filt, C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta=1.0, eta_h=0.0,
            bias_only=True,
        )
        r3_w = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
            alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_o,
            first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.1, kappa_prior=16.0, d_scale_alpha=1.0,
            bias_only=True,
        )
        rz_w = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=fx["sde_raw"], sde_hub=fx["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf["huber_x"]["thr"], c_clip_s=3.0 * csf["huber_x"]["sig_fit"], alpha_hub_scalar=csf["huber_x"]["alpha"],
            alpha_pre=0.5, u_nom=fx["u_nom"], edges=fx["edges"], fit_cycles=fx["fit_cycles"], eval_origins=eval_o,
            first_frame=0.0, half_period=120.0, cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.1, kappa_prior=16.0, d_scale_alpha=1.0,
            op_h=op_h, h_obs_all=h_obs, h_filt_all=h_filt, C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta=1.0, eta_h=0.15,
            bias_only=True,
        )
        assert rz_w["Ws_eval"].shape == (eval_o.size, 3, 1) and rz_w["Wh_eval"].shape[2] == 1
        d0 = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=r3_0, res_z=rz_0, eval_origins=eval_o,
            d_scale_alpha=1.0, d_scale_zeta=1.0, alpha_pre=0.5, zeta_pre=1.0,
            cycle_frames=L_r, H_step=Hs, kappa_prior=16.0, gamma_surp_alpha=0.0, kappa_zeta=1.0,
        )
        dw = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=r3_w, res_z=rz_w, eval_origins=eval_o,
            d_scale_alpha=1.0, d_scale_zeta=1.0, alpha_pre=0.5, zeta_pre=1.0,
            cycle_frames=L_r, H_step=Hs, kappa_prior=16.0, gamma_surp_alpha=0.0, kappa_zeta=1.0,
        )
        g4 = h6_c13.apply_common_causal_beta_gate_step(
            dual_noW=d0, dual_withW=dw, stream_origins=r3_0["stream_context"]["stream_origins"],
            eval_origins=eval_o, cycle_frames=L_r, H_step=Hs, kappa_beta=0.25,
        )
        return {"Ws_eval": rz_w["Ws_eval"], "Wh_eval": rz_w["Wh_eval"], "arm3": d0, "arm4": {**d0, **g4}}

    _assert_two_stage_ttt_causality(fx=fx, run_fn=_run_bias, u_cold=610, u_mid=920, u_late=1040)


def test_c13_and_c14_saved_results_integrity() -> None:
    import h6_c13_gate_ttt_factorial_card as h6_c13
    import h6_c14_bias_vs_ttt_card as h6_c14

    c13_sha = h6_c13.frozen_protocol_descriptor()["protocol_sha256"]
    c14_sha = h6_c14.frozen_protocol_descriptor()["protocol_sha256"]
    assert h6_c13.DEFAULT_C13_BM_RESULTS.exists() and h6_c13.DEFAULT_C13_EXT_RESULTS.exists()
    assert h6_c14.DEFAULT_C14_BM_RESULTS.exists() and h6_c14.DEFAULT_C14_EXT_RESULTS.exists()

    c13_bm = h6_core.strict_json_load(h6_c13.DEFAULT_C13_BM_RESULTS)
    c13_ext = h6_core.strict_json_load(h6_c13.DEFAULT_C13_EXT_RESULTS)
    c14_bm = h6_core.strict_json_load(h6_c14.DEFAULT_C14_BM_RESULTS)
    c14_ext = h6_core.strict_json_load(h6_c14.DEFAULT_C14_EXT_RESULTS)

    assert c13_bm["protocol_lock"]["protocol_sha256"] == c13_sha
    assert c13_ext["protocol_lock"]["protocol_sha256"] == c13_sha
    assert c14_bm["protocol_lock"]["protocol_sha256"] == c14_sha
    assert c14_ext["protocol_lock"]["protocol_sha256"] == c14_sha
    assert float(c13_bm["max_arm2_abs_diff_vs_c12_SE"]) <= 1e-11
    assert float(c13_ext["max_arm2_abs_diff_vs_c12_SE"]) <= 1e-11
    assert float(c14_bm["max_c14_vs_c13_plain_ttt_diff_SE"]) <= 1e-11
    assert float(c14_ext["max_c14_vs_c13_plain_ttt_diff_SE"]) <= 1e-11

    assert len(c13_bm["tasks"]) == 10 and len(c14_bm["tasks"]) == 10
    for ext_obj in (c13_ext, c14_ext):
        assert len(ext_obj["cohort_awake_anesthesia0"]["tasks"]) == 14
        assert len(ext_obj["cohort_anesthesia1"]["tasks"]) == 16

    for obj in (c13_bm, c13_ext["cohort_awake_anesthesia0"], c13_ext["cohort_anesthesia1"]):
        for tv in obj["tasks"].values():
            for tf, order in (("track_a_arms", h6_c13.ARM_ORDER_TRACK_A), ("track_b_arms", h6_c13.ARM_ORDER_TRACK_B)):
                for arm in order:
                    for w in ("W_46", "W_68"):
                        sm = tv[tf][arm][w]["cycle_equal_summary"]
                        assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11

    for obj in (c14_bm, c14_ext["cohort_awake_anesthesia0"], c14_ext["cohort_anesthesia1"]):
        for tv in obj["tasks"].values():
            for arm in h6_c14.ARM_ORDER_C14:
                for w in ("W_46", "W_68"):
                    sm = tv["arms"][arm][w]["cycle_equal_summary"]
                    assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def test_c15_nonperiodic_driver_and_raw_randi_prefix_causality() -> None:
    import math
    import h6_c11b_surprise_prior_blind_card as h6_c11b
    import h6_c13_gate_ttt_factorial_card as h6_c13
    import h6_c15_long_cohort_batch1_card as h6_c15

    # 1) driver_features_step with half_period=inf disables 8 harmonic columns across H_step=10 & H_step=29
    u_test = np.linspace(0.0, 3.0, 500, dtype=np.float64)
    orig = np.array([20, 123, 300], dtype=np.int64)
    for Hs in (10, 15, h6_core.H):
        feat_inf = h6_c11b.driver_features_step(u_test, orig, Hs, 0.0, math.inf)
        assert feat_inf.shape == (3, Hs + 8)
        assert np.allclose(feat_inf[:, Hs:], 0.0, atol=0.0)
        assert np.allclose(feat_inf[0, :Hs], u_test[20 : 20 + Hs], atol=0.0)

    # 2) build_causal_raw_randi_record: strictly prefix-causal channel screen & future invariance
    rng = np.random.default_rng(20261118)
    T, C = 3800, 14
    t_ax = np.linspace(0.0, 1900.0, T)
    lat = np.column_stack((np.sin(0.11 * t_ax), np.cos(0.07 * t_ax), np.sin(0.03 * t_ax + 0.4)))
    load = rng.normal(scale=0.8, size=(3, C))
    raw_base = np.clip(40.0 + 10.0 * (lat @ load) + rng.normal(scale=1.5, size=(T, C)), 5.0, 150.0)
    raw_base[:, 0] = -1.0 # dead in prefix -> must be dropped
    raw_base[:, 1] = 25.0 # constant in prefix -> must be dropped
    raw_base[50, 2] = np.nan # nonfinite in prefix -> must be dropped

    targs = np.array([3, 4, -1, 5, 6], dtype=np.int64)
    starts = np.array([200, 900, 1500, 2000, 2600], dtype=np.int64)

    rec_base = h6_c15.build_causal_raw_randi_record(
        raw_gcamp=raw_base, stim_targets=targs, stim_starts=starts, sample_id="syn_randi", rate_hz=2.0,
    )
    assert not rec_base["kept_channel_mask"][0]
    assert not rec_base["kept_channel_mask"][1]
    assert not rec_base["kept_channel_mask"][2]
    assert int(rec_base["channels"]) == C - 3
    assert math.isinf(rec_base["half_period"]) and rec_base["H_step"] == 10 and rec_base["cycle_frames"] == 120

    # Perturb raw_gcamp strictly AFTER Fold-1 inner.fit end (edges[6]): kept_channel_mask & y[:t_cut+1] must match exactly!
    t_cut = 1600
    raw_pert = raw_base.copy()
    raw_pert[t_cut + 1 :, 3] = np.nan # should use causal LOCF at > t_cut without changing mask or y[:t_cut+1]
    raw_pert[t_cut + 5 :, 4] = 999.0 # should clip causally to 200 without affecting y[:t_cut+1]
    rec_pert = h6_c15.build_causal_raw_randi_record(
        raw_gcamp=raw_pert, stim_targets=targs, stim_starts=starts, sample_id="syn_randi", rate_hz=2.0,
    )
    assert np.array_equal(rec_base["kept_channel_mask"], rec_pert["kept_channel_mask"])
    assert np.allclose(rec_base["y"][: t_cut + 1], rec_pert["y"][: t_cut + 1], atol=0.0)
    assert rec_pert["cohort_meta"]["post_screen_nan_locf_count"] == T - (t_cut + 1)
    assert rec_pert["cohort_meta"]["post_screen_above_max_count"] >= 1

    # 3) End-to-end two-stage rollout & PlainEWMA+TTT stream causality at H_step=10, half_period=inf (zero future leakage at u_mid < u_late)
    y_b = rec_base["y"]
    edges = rec_base["edges"]
    u_nom = np.zeros(T, dtype=np.float64) # isolate pure observation causality (u_nom is pre-known)
    fit_rng = [0, 8]
    fit_sl = slice(int(edges[0]), int(edges[8]))
    Hs = 10
    L_r = 120
    chart = h6_core.b1_core.PCAChart.fit(y_b[fit_sl])
    csf_b = h6_c9.extract_causal_slow_fast_perp(y_b, chart, fit_sl, L_r)
    in_b = h6_c11b._fit_sde_pair_on_slice(
        y=y_b, u_nom=u_nom, edges=edges, fit_rng=fit_rng, first_frame=0.0, half_period=math.inf,
        cycle_frames=L_r, H_step=Hs, min_origin=L_r + Hs, eta_raw=0.1, lam_nl_raw=1.0, eta_hub=0.1, lam_nl_hub=1.0,
    )
    z_op = h6_c11b.fit_c11b_z_operator_step(
        y=y_b, u_nom=u_nom, chart=in_b["chart"], s_arr=csf_b["s"], x_arr=csf_b["x"], o_arr=csf_b["o"],
        thr_x=csf_b["huber_x"]["thr"], alpha_hub_scalar=csf_b["huber_x"]["alpha"], u_perp=csf_b["u_perp"],
        sde_hub=in_b["sde_hub"], sde_raw=in_b["sde_raw"],
        A_raw=in_b["raw_ABGbQ"][0], B_raw=in_b["raw_ABGbQ"][1],
        A_hub=in_b["hub_ABGbQ"][0], B_hub=in_b["hub_ABGbQ"][1],
        edges=edges, fit_cycles=fit_rng, first_frame=0.0, half_period=math.inf,
        cycle_frames=L_r, H_step=Hs, min_origin=L_r + Hs, lam_sh_grid=(1.0,),
    )
    c_p = z_op["c_sh_by_mode"]["step1"][1.0]

    def _run_c15_stream(y_arr: np.ndarray, eval_o: np.ndarray) -> dict[str, Any]:
        csf = h6_c9.extract_causal_slow_fast_perp(y_arr, chart, fit_sl, L_r)
        u_std = (csf["u_perp"] - z_op["op_h"]["scaler_u_mean"]) / z_op["op_h"]["scaler_u_scale"]
        h_obs = (u_std @ z_op["op_h"]["E"] - z_op["op_h"]["h_mean"]) / z_op["op_h"]["h_sd"]
        h_filt = h6_c11b.assimilate_causal_h_state_step(
            h_obs=h_obs, s_arr=csf["s"], u_nom=u_nom, op_h=z_op["op_h"],
            first_frame=0.0, half_period=math.inf, H_step=Hs,
        )
        r3_0 = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=in_b["sde_raw"], sde_hub=in_b["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf_b["huber_x"]["thr"], c_clip_s=3.0 * csf_b["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf_b["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom, edges=edges,
            fit_cycles=fit_rng, eval_origins=eval_o, first_frame=0.0, half_period=math.inf,
            cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.0, kappa_prior=16.0, d_scale_alpha=1.0,
        )
        rz_0 = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=in_b["sde_raw"], sde_hub=in_b["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf_b["huber_x"]["thr"], c_clip_s=3.0 * csf_b["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf_b["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom, edges=edges,
            fit_cycles=fit_rng, eval_origins=eval_o, first_frame=0.0, half_period=math.inf,
            cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.0, kappa_prior=16.0, d_scale_alpha=1.0,
            op_h=z_op["op_h"], h_obs_all=h_obs, h_filt_all=h_filt,
            C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta=1.0, eta_h=0.0,
        )
        r3_w = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=in_b["sde_raw"], sde_hub=in_b["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf_b["huber_x"]["thr"], c_clip_s=3.0 * csf_b["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf_b["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom, edges=edges,
            fit_cycles=fit_rng, eval_origins=eval_o, first_frame=0.0, half_period=math.inf,
            cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.15, kappa_prior=16.0, d_scale_alpha=1.0,
        )
        rz_w = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=in_b["sde_raw"], sde_hub=in_b["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf_b["huber_x"]["thr"], c_clip_s=3.0 * csf_b["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf_b["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom, edges=edges,
            fit_cycles=fit_rng, eval_origins=eval_o, first_frame=0.0, half_period=math.inf,
            cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.15, kappa_prior=16.0, d_scale_alpha=1.0,
            op_h=z_op["op_h"], h_obs_all=h_obs, h_filt_all=h_filt,
            C_sh_s=c_p["C_sh_s"], C_sh_x=c_p["C_sh_x"], zeta=1.0, eta_h=0.15,
        )
        d0 = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=r3_0, res_z=rz_0, eval_origins=eval_o,
            d_scale_alpha=1.0, d_scale_zeta=1.0, alpha_pre=0.5, zeta_pre=1.0,
            cycle_frames=L_r, H_step=Hs, kappa_prior=16.0, gamma_surp_alpha=0.0, kappa_zeta=1.0,
        )
        dw = h6_c13.evaluate_decoupled_dual_gate_step(
            alpha_mode="plain_ewma", zeta_mode="plain_ewma", res_3d=r3_w, res_z=rz_w, eval_origins=eval_o,
            d_scale_alpha=1.0, d_scale_zeta=1.0, alpha_pre=0.5, zeta_pre=1.0,
            cycle_frames=L_r, H_step=Hs, kappa_prior=16.0, gamma_surp_alpha=0.0, kappa_zeta=1.0,
        )
        g4 = h6_c13.apply_common_causal_beta_gate_step(
            dual_noW=d0, dual_withW=dw, stream_origins=r3_0["stream_context"]["stream_origins"],
            eval_origins=eval_o, cycle_frames=L_r, H_step=Hs, kappa_beta=0.25,
        )
        return {"Ws_eval": rz_w["Ws_eval"], "pred": g4["pred_blend"], "beta": g4["beta_ttt_u"]}

    u_mid, u_late = 1450, 1850
    eval_o = np.array([1200, u_mid, u_late], dtype=np.int64)
    out_a = _run_c15_stream(y_b, eval_o)
    y_future_mid = y_b.copy()
    y_future_mid[u_mid + 1 :] += 3.5
    out_b = _run_c15_stream(y_future_mid, eval_o)
    assert np.allclose(out_a["Ws_eval"][1], out_b["Ws_eval"][1], atol=1e-12)
    assert np.allclose(out_a["pred"][1], out_b["pred"][1], atol=1e-12)
    assert abs(float(out_a["beta"][1] - out_b["beta"][1])) <= 1e-12
    # And confirm u_late WAS altered by [u_mid+1 : u_late] shift (gate/TTT active!)
    assert float(np.max(np.abs(out_a["pred"][2] - out_b["pred"][2]))) > 1e-4


def test_c15_batch1_saved_results_integrity() -> None:
    import pytest
    import h6_c15_long_cohort_batch1_card as h6_c15

    kap_path = h6_c15.DEFAULT_OUT_DIR / "c15_batch1_hf_kaplan2020.json"
    ran_path = h6_c15.DEFAULT_OUT_DIR / "c15_batch1_raw_randi_top26_valid_pulse.json"
    if not kap_path.exists() or not ran_path.exists():
        pytest.skip("Batch 1 artifact JSONs not yet generated")

    c15_sha = h6_c15.frozen_protocol_descriptor()["protocol_sha256"]
    for p, expected_units in ((kap_path, 19), (ran_path, 26)):
        obj = h6_core.strict_json_load(p)
        assert obj["protocol_lock"]["protocol_sha256"] == c15_sha
        assert int(obj["summary"]["aggregate"]["n_units"]) == expected_units
        for tv in obj["tasks"].values():
            for st_key in ("fixed_bias_beta_mean", "fixed_ttt_beta_mean", "plain_ewma_bias_beta_mean", "plain_ewma_ttt_beta_mean"):
                bv = float(tv["online_stats"][st_key])
                assert 0.0 <= bv <= 1.0
            for arm in h6_c15.ARM_ORDER_C15:
                for w in ("W_46", "W_68"):
                    sm = tv["arms"][arm][w]["cycle_equal_summary"]
                    assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11


def test_c16_dh_expansion_and_top_k_pca_causality() -> None:
    import math
    import h6_c11b_surprise_prior_blind_card as h6_c11b
    import h6_c15_long_cohort_batch1_card as h6_c15
    import h6_c16_long_cohort_batch2_card as h6_c16

    rng = np.random.default_rng(20261119)
    T, C = 2500, 18
    t_ax = np.linspace(0.0, 1250.0, T)
    lat = np.column_stack([np.sin(0.04 * (m + 1) * t_ax + 0.3 * m) for m in range(6)])
    load = rng.normal(scale=0.9, size=(6, C))
    raw = np.clip(45.0 + 8.0 * (lat @ load) + rng.normal(scale=1.2, size=(T, C)), 5.0, 180.0)
    rec = h6_c15.build_causal_raw_randi_record(
        raw_gcamp=raw, stim_targets=np.array([1, 4]), stim_starts=np.array([250, 1100]),
        sample_id="syn_c16", rate_hz=2.0,
    )
    y_b, u_nom, edges = rec["y"], np.zeros(T, dtype=np.float64), rec["edges"]
    rec_no_u = {**rec, "u_nom": u_nom}
    Hs, L_r = 10, 120
    fs = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
    fit_rng = list(fs["final"]["fit_cycles"])
    fit_sl = slice(int(edges[fit_rng[0]]), int(edges[fit_rng[1]]))

    # 1) Top-k PCA first 3 axes match PCAChart strictly & VAR2_kD uses zero test exposure
    c3 = h6_core.b1_core.PCAChart.fit(y_b[fit_sl])
    ck = h6_c16.fit_top_k_pca_chart(y_b[fit_sl], k_dim=8)
    assert float(np.max(np.abs(h6_c16.transform_top_k_pca(ck, y_b)[:, :3] - c3.transform(y_b)))) <= 1e-10

    res_kd = h6_c16.evaluate_var2_kd_on_top3(rec=rec_no_u, fold_spec=fs, k_dim=6)
    assert res_kd["max_top3_align_diff"] <= 1e-10
    rec_fut = {**rec_no_u, "y": y_b.copy()}
    rec_fut["y"][int(edges[12]) :] += 10.0
    res_kd_fut = h6_c16.evaluate_var2_kd_on_top3(rec=rec_fut, fold_spec=fs, k_dim=6)
    assert res_kd["selected_eta"] == res_kd_fut["selected_eta"]
    assert abs(res_kd["pca_k_ev_fit"] - res_kd_fut["pca_k_ev_fit"]) <= 1e-12

    # 2) Expanded d_h=8 SelfZ + TTT stream strictly causal at intermediate active origin u_mid < u_late
    csf_b = h6_c9.extract_causal_slow_fast_perp(y_b, c3, fit_sl, L_r)
    fin_b = h6_c11b._fit_sde_pair_on_slice(
        y=y_b, u_nom=u_nom, edges=edges, fit_rng=fit_rng, first_frame=0.0, half_period=math.inf,
        cycle_frames=L_r, H_step=Hs, min_origin=L_r + Hs, eta_raw=0.1, lam_nl_raw=1.0, eta_hub=0.1, lam_nl_hub=1.0,
    )
    z_op8 = h6_c11b.fit_c11b_z_operator_step(
        y=y_b, u_nom=u_nom, chart=fin_b["chart"], s_arr=csf_b["s"], x_arr=csf_b["x"], o_arr=csf_b["o"],
        thr_x=csf_b["huber_x"]["thr"], alpha_hub_scalar=csf_b["huber_x"]["alpha"], u_perp=csf_b["u_perp"],
        sde_hub=fin_b["sde_hub"], sde_raw=fin_b["sde_raw"],
        A_raw=fin_b["raw_ABGbQ"][0], B_raw=fin_b["raw_ABGbQ"][1],
        A_hub=fin_b["hub_ABGbQ"][0], B_hub=fin_b["hub_ABGbQ"][1],
        edges=edges, fit_cycles=fit_rng, first_frame=0.0, half_period=math.inf,
        cycle_frames=L_r, H_step=Hs, min_origin=L_r + Hs, d_h=8, lam_sh_grid=(1.0,),
    )
    assert z_op8["op_h"]["d_h"] == 8 and z_op8["c_sh_by_mode"]["step1"][1.0]["C_sh_s"].shape == (3, 16)
    c_p8 = z_op8["c_sh_by_mode"]["step1"][1.0]

    def _run_dh8(y_arr: np.ndarray, eval_o: np.ndarray) -> dict[str, Any]:
        csf = h6_c9.extract_causal_slow_fast_perp(y_arr, c3, fit_sl, L_r)
        u_std = (csf["u_perp"] - z_op8["op_h"]["scaler_u_mean"]) / z_op8["op_h"]["scaler_u_scale"]
        h_obs = (u_std @ z_op8["op_h"]["E"] - z_op8["op_h"]["h_mean"]) / z_op8["op_h"]["h_sd"]
        h_filt = h6_c11b.assimilate_causal_h_state_step(
            h_obs=h_obs, s_arr=csf["s"], u_nom=u_nom, op_h=z_op8["op_h"],
            first_frame=0.0, half_period=math.inf, H_step=Hs,
        )
        rz_w = h6_c11b._run_c11b_branch_stream_step(
            sde_raw=fin_b["sde_raw"], sde_hub=fin_b["sde_hub"], x_all=csf["x"], s_all=csf["s"], o_all=csf["o"],
            thr_x=csf_b["huber_x"]["thr"], c_clip_s=3.0 * csf_b["huber_x"]["sig_fit"],
            alpha_hub_scalar=csf_b["huber_x"]["alpha"], alpha_pre=0.5, u_nom=u_nom, edges=edges,
            fit_cycles=fit_rng, eval_origins=eval_o, first_frame=0.0, half_period=math.inf,
            cycle_frames=L_r, H_step=Hs, steps=8, eta_s=0.15, kappa_prior=16.0, d_scale_alpha=1.0,
            op_h=z_op8["op_h"], h_obs_all=h_obs, h_filt_all=h_filt,
            C_sh_s=c_p8["C_sh_s"], C_sh_x=c_p8["C_sh_x"], zeta=1.0, eta_h=0.15,
        )
        assert rz_w["Ws_eval"].shape == (eval_o.size, 3, 15) and rz_w["Wh_eval"].shape == (eval_o.size, 8, 15)
        return rz_w

    u_mid, u_late = 1550, 1950
    eval_o = np.array([1400, u_mid, u_late], dtype=np.int64)
    ra = _run_dh8(y_b, eval_o)
    yb_fut = y_b.copy()
    yb_fut[u_mid + 1 :] += 3.0
    rb = _run_dh8(yb_fut, eval_o)
    assert np.allclose(ra["Ws_eval"][1], rb["Ws_eval"][1], atol=1e-12)
    assert np.allclose(ra["Wh_eval"][1], rb["Wh_eval"][1], atol=1e-12)
    assert np.allclose(ra["pred_raw"][1], rb["pred_raw"][1], atol=1e-12)
    assert np.allclose(ra["pred_hub"][1], rb["pred_hub"][1], atol=1e-12)
    assert float(np.max(np.abs(ra["Ws_eval"][2] - rb["Ws_eval"][2]))) > 1e-4


def test_c16_batch2_saved_results_integrity() -> None:
    import pytest
    import h6_c15_long_cohort_batch1_card as h6_c15
    import h6_c16_long_cohort_batch2_card as h6_c16

    p_nic = h6_c16.DEFAULT_OUT_DIR / "c16_batch2_hf_nichols2017.json"
    p_ven = h6_c16.DEFAULT_OUT_DIR / "c16_batch2_hf_venkatachalam2024.json"
    p_sub = h6_c16.DEFAULT_OUT_DIR / "c16_batch2_randi_subspace_diag.json"
    if not p_nic.exists() or not p_ven.exists() or not p_sub.exists():
        pytest.skip("Batch 2 artifact JSONs not yet generated")

    c16_sha = h6_c16.frozen_protocol_descriptor()["protocol_sha256"]
    for path, n_u in ((p_nic, 44), (p_ven, 22)):
        obj = h6_core.strict_json_load(path)
        assert obj["protocol_lock"]["protocol_sha256"] == c16_sha
        assert int(obj["summary"]["aggregate"]["n_units"]) == n_u
        for tv in obj["tasks"].values():
            for arm in h6_c15.ARM_ORDER_C15:
                for w in ("W_46", "W_68"):
                    sm = tv["arms"][arm][w]["cycle_equal_summary"]
                    assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11
    nic = h6_core.strict_json_load(p_nic)
    assert set(nic["subgroup_summary"].keys()) == {"n2_let", "n2_prelet", "npr1_let", "npr1_prelet"}

    sub = h6_core.strict_json_load(p_sub)
    assert sub["protocol_lock"]["protocol_sha256"] == c16_sha and int(sub["n_units"]) == 14
    for tk_map in sub["kd_tasks"].values():
        for kv in tk_map.values():
            assert float(kv["max_top3_align_diff"]) <= 1e-8
            for w in ("W_46", "W_68"):
                sm = kv["scores"][w]["cycle_equal_summary"]
                assert abs(sm["trace_S_E"] - (sm["trace_D_mean"] + sm["trace_centered"])) <= 1e-11









