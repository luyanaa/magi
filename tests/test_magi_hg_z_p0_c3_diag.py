"""Tests for Z-P0-C3-Diagnostic scale-variant scoring and four-way NLL accounting."""
from __future__ import annotations

import copy

import numpy as np

from experiments.magi_hg_round import z_p0_c3_diag_scale_model as diagm
from experiments.magi_hg_round import z_robust_t5_model as rt5m


def _small_inputs(seed: int = 20261271, ph: int = 2, n_h: int = 2, n_es: int = 6, n_mc: int = 4):
    rng = np.random.default_rng(seed)
    dim = ph * n_h
    a_s = rng.standard_normal((dim, dim)) / np.sqrt(dim)
    b_p = rng.standard_normal((dim, dim)) / np.sqrt(dim)
    sigma_state = a_s @ a_s.T + 0.15 * np.eye(dim)
    sigma_proc = b_p @ b_p.T + 0.05 * np.eye(dim)
    sigma_lat = sigma_state + sigma_proc
    r_held = 0.7 * np.eye(n_h, dtype=np.float64)
    err_seq = rng.normal(scale=0.4, size=(ph, n_h))
    gamma_mc = rng.uniform(0.4, 1.8, size=(n_mc, ph))
    gamma_es = rng.uniform(0.4, 1.8, size=(2, n_es, ph))
    normals = rng.standard_normal((4, n_es, dim))
    return {
        "err_seq": err_seq,
        "sigma_state": sigma_state,
        "sigma_proc": sigma_proc,
        "sigma_lat": sigma_lat,
        "r_held": r_held,
        "gamma_mc": gamma_mc,
        "gamma_es": gamma_es,
        "normals": normals,
        "nu": 6.0,
    }


def test_coupled_score_bitwise_replica_and_crn() -> None:
    inp = _small_inputs()
    args = (
        inp["err_seq"], inp["sigma_lat"], inp["r_held"], 0.81, inp["nu"],
        inp["normals"], inp["gamma_mc"], inp["gamma_es"],
    )
    rng_ref = np.random.default_rng([20261262, 7, 5])
    rng_new = np.random.default_rng([20261262, 7, 5])
    ref = rt5m._score_t5_path(*args, rng_ref)
    new = diagm.score_t5_path_scaled(*args, rng_new, scale_mode="coupled")
    assert new == ref
    assert rng_new.random() == rng_ref.random()

    # Combined evaluation path must also be bitwise identical for CD-0.
    rng_c = np.random.default_rng([20261262, 7, 5])
    rng_a = np.random.default_rng([20261262, 7, 5])
    score_comb, _ = diagm._score_and_decompose_t5_path(
        inp["err_seq"], inp["sigma_lat"], inp["sigma_state"], inp["sigma_proc"],
        inp["r_held"], 0.81, inp["nu"], inp["normals"], inp["gamma_mc"], inp["gamma_es"],
        rng_c, scale_mode="coupled",
    )
    ref2 = rt5m._score_t5_path(*args, rng_a)
    assert score_comb == ref2
    assert rng_c.random() == rng_a.random()


def test_fixed_mode_removes_s_hat_from_predictive_covariance_and_score() -> None:
    inp = _small_inputs(seed=20261272)
    ph = inp["err_seq"].shape[0]
    n_h = inp["r_held"].shape[0]
    dim = inp["sigma_lat"].shape[0]
    r_diag = np.tile(np.diag(inp["r_held"]), ph)[None, :]
    inv_lam = np.clip(1.0 / np.maximum(inp["gamma_mc"], 1e-6), 1e-6, 1e6)
    diag_add = np.repeat(inv_lam, n_h, axis=1) * r_diag
    expected = np.broadcast_to(inp["sigma_lat"][None, :, :], (inp["gamma_mc"].shape[0], dim, dim)).copy()
    idx = np.arange(dim)
    expected[:, idx, idx] += diag_add

    for s_hat in (0.3, 0.81, 1.75):
        cov_batch, s_eff = diagm._build_cov_batch(
            inp["sigma_lat"], inp["r_held"], s_hat, inp["gamma_mc"], "fixed"
        )
        assert s_eff == 1.0
        assert np.array_equal(cov_batch, expected)
        # effective covariance (scalar * batch) contains no s_hat at all
        assert np.array_equal(s_eff * cov_batch, expected)

    outs = []
    for s_hat in (0.3, 0.81, 1.75):
        rng = np.random.default_rng(12345)
        outs.append(
            diagm.score_t5_path_scaled(
                inp["err_seq"], inp["sigma_lat"], inp["r_held"], s_hat, inp["nu"],
                inp["normals"], inp["gamma_mc"], inp["gamma_es"], rng, scale_mode="fixed",
            )
        )
    assert outs[0] == outs[1] == outs[2]


def test_decoupled_mode_keeps_s_hat_on_latent_only_not_R_term() -> None:
    inp = _small_inputs(seed=20261273)
    ph = inp["err_seq"].shape[0]
    n_h = inp["r_held"].shape[0]
    dim = inp["sigma_lat"].shape[0]
    r_diag = np.tile(np.diag(inp["r_held"]), ph)[None, :]
    inv_lam = np.clip(1.0 / np.maximum(inp["gamma_mc"], 1e-6), 1e-6, 1e6)
    diag_add = np.repeat(inv_lam, n_h, axis=1) * r_diag

    cov_a, s_eff_a = diagm._build_cov_batch(
        inp["sigma_lat"], inp["r_held"], 0.5, inp["gamma_mc"], "decoupled"
    )
    cov_b, s_eff_b = diagm._build_cov_batch(
        inp["sigma_lat"], inp["r_held"], 1.5, inp["gamma_mc"], "decoupled"
    )
    assert s_eff_a == 1.0 and s_eff_b == 1.0
    # Covariance = s_hat * sigma_lat + diag(R/lam): the observation diagonal block
    # is independent of s_hat, while the latent matrix scales linearly.
    diff = cov_b - cov_a
    assert np.allclose(diff, (1.5 - 0.5) * inp["sigma_lat"][None, :, :], rtol=0.0, atol=1e-12)
    for s_hat, cov in ((0.5, cov_a), (1.5, cov_b)):
        resid = cov - s_hat * inp["sigma_lat"][None, :, :]
        offdiag = resid.copy()
        for b in range(resid.shape[0]):
            np.fill_diagonal(offdiag[b], 0.0)
        assert np.allclose(offdiag, 0.0, atol=1e-12)
        diag = np.diagonal(resid, axis1=-2, axis2=-1)
        assert np.allclose(diag, diag_add, rtol=0.0, atol=1e-12)

    # Pure observation-noise limit: nll is exactly independent of s_hat.
    zero_lat = np.zeros_like(inp["sigma_lat"])
    nlls = []
    for s_hat in (0.4, 0.81, 1.9):
        rng = np.random.default_rng(777)
        nll, _, _, _ = diagm.score_t5_path_scaled(
            inp["err_seq"], zero_lat, inp["r_held"], s_hat, inp["nu"],
            inp["normals"], inp["gamma_mc"], inp["gamma_es"], rng, scale_mode="decoupled",
        )
        nlls.append(nll)
    assert nlls[0] == nlls[1] == nlls[2]


def test_cd1_fixed_scale_filter_freezes_invgamma_and_diverges_from_cd0() -> None:
    rng = np.random.default_rng(20261275)
    d, k, t_len = 3, 2, 16
    q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
    a_m = 0.55 * q_orth
    b = rng.standard_normal((d, d)) * 0.15
    q_m = b @ b.T + 0.05 * np.eye(d)
    c_obs = rng.standard_normal((k, d)) * 0.7
    obs = rng.normal(size=(t_len, k))
    r_obs = 1.3 * np.eye(k)
    a0, nu_obs = 5.0, 5.0

    base = rt5m.run_t5_vb_filter(obs, a_m, q_m, c_obs, r_obs, a0=a0, nu_obs=nu_obs)
    fixed = diagm.run_t5_vb_filter_fixed_scale(obs, a_m, q_m, c_obs, r_obs, a0=a0, nu_obs=nu_obs)

    # InvGamma layer frozen at (a0, a0): a_t, b_t constant, s_hat identically 1.
    assert np.all(fixed["a_t"] == a0)
    assert np.all(fixed["b_t"] == a0)
    assert np.all(fixed["s_hat"] == 1.0)
    # tau_s evolution in CD-0 must make lambda trajectories measurably diverge.
    lam_diff = float(np.max(np.abs(fixed["scale_factor"] - base["scale_factor"])))
    assert lam_diff > 1e-6, lam_diff
    assert float(np.max(np.abs(fixed["m"] - base["m"]))) > 0.0
    assert float(np.max(np.abs(fixed["p"] - base["p"]))) > 0.0
    # CD-0 retains evolving InvGamma shape; sanity-check divergence is not trivial data-free case.
    assert float(base["a_t"][-1]) > a0


def test_four_way_decomposition_conserves_total_t5_nll() -> None:
    inp = _small_inputs(seed=20261274, n_mc=5)
    for mode in diagm.SCALE_MODES:
        dec = diagm.decompose_t5_path_nll(
            inp["err_seq"], inp["sigma_state"], inp["sigma_proc"], inp["r_held"],
            0.81, inp["nu"], inp["gamma_mc"], scale_mode=mode,
        )
        rng = np.random.default_rng(24680)
        nll, _, _, _ = diagm.score_t5_path_scaled(
            inp["err_seq"], inp["sigma_lat"], inp["r_held"], 0.81, inp["nu"],
            inp["normals"], inp["gamma_mc"], inp["gamma_es"], rng, scale_mode=mode,
        )
        comp_sum = sum(dec[k] for k in diagm.DECOMP_COMPONENT_KEYS)
        tol = 1e-9 * max(1.0, abs(nll))
        assert abs(comp_sum - nll) <= tol
        assert abs(dec["total"] - nll) <= tol
        assert abs(dec["nll"] - nll) <= tol
        assert all(np.isfinite(dec[k]) for k in (*diagm.DECOMP_COMPONENT_KEYS, "total", "nll"))


def _mock_c3_rows(fish_values: dict[str, dict[str, dict[str, float]]]) -> dict:
    rows = {}
    for fname, by_col in fish_values.items():
        slices = {}
        for skey in diagm.SLICE_KEYS:
            slices[skey] = {
                "arms": {
                    "C3-2": {"4": {"online_r_real": by_col["raw"]["online_r_real"], "spon_joint_nll": by_col["raw"]["spon_joint_nll"]}},
                    "C3-3": {"4": {"online_r_real": by_col["r_a3"]["online_r_real"], "spon_joint_nll": by_col["r_a3"]["spon_joint_nll"]}},
                }
            }
        rows[fname] = {"slices": slices}
    return rows


def _mock_diag_rows(fish_values: dict[str, dict[str, dict[str, float]]]) -> dict:
    rows = {}
    for fname, by_col in fish_values.items():
        slices = {}
        for skey in diagm.SLICE_KEYS:
            columns = {}
            for col in ("raw", "r_a3"):
                columns[col] = {
                    "CD-0": {
                        "4": {
                            "online_r_real": by_col[col]["online_r_real"],
                            "spon_joint_nll": by_col[col]["spon_joint_nll"],
                            "spon_nll_decomp_total": by_col[col]["spon_joint_nll"],
                        }
                    }
                }
            slices[skey] = {"columns": columns}
        rows[fname] = {"slices": slices}
    return rows


def test_h0_compare_logic_mock_archive() -> None:
    vals = {
        "fish1": {
            "raw": {"online_r_real": 1.25, "spon_joint_nll": 0.75},
            "r_a3": {"online_r_real": 1.40, "spon_joint_nll": 0.68},
        },
        "fish2": {
            "raw": {"online_r_real": 1.10, "spon_joint_nll": 0.72},
            "r_a3": {"online_r_real": 1.30, "spon_joint_nll": 0.66},
        },
    }
    c3_rows = _mock_c3_rows(vals)
    diag_rows = _mock_diag_rows(vals)
    ok = diagm.compare_h0_diag(diag_rows, c3_rows, [4])
    assert ok["bit_exact"] is True
    assert ok["max_abs_err"] == 0.0
    assert ok["pairs"]["raw"]["reference_arm"] == "C3-2"
    assert ok["pairs"]["r_a3"]["reference_arm"] == "C3-3"
    assert ok["pairs"]["raw"]["n_compared"] == 8
    assert ok["pairs"]["r_a3"]["n_exact"] == 8

    bad_c3 = copy.deepcopy(c3_rows)
    bad_c3["fish2"]["slices"]["primary_b180_m16"]["arms"]["C3-3"]["4"]["spon_joint_nll"] += 1e-9
    bad = diagm.compare_h0_diag(diag_rows, bad_c3, [4])
    assert bad["bit_exact"] is False
    assert bad["max_abs_err"] > 0.0
    assert bad["first_diff"]["column"] == "r_a3"
    assert bad["first_diff"]["fish"] == "fish2"
    assert bad["first_diff"]["metric"] == "spon_joint_nll"
