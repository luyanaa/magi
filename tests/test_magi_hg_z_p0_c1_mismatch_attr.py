"""Tests for Wave-3A Z-P0-C1 observation mismatch attribution model & protocol."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_p0_c1_mismatch_attr
from experiments.magi_hg_round import z_p0_c1_mismatch_attr_model as zpcm
from experiments.magi_hg_round import z_robust_t5_model as rt5m


def test_z_p0_c1_protocol_and_selftest() -> None:
    protocol = z_p0_c1_mismatch_attr.read_protocol()
    assert protocol["schema"] == "magi_hg.z_p0_c1_mismatch_attr.protocol.v1"
    assert protocol["evaluation"]["no_p_values"] is True
    assert protocol["evaluation"]["no_promotion"] is True
    assert protocol["arms"] == ["A0", "A1", "A2", "A3", "A4", "A5a", "A5b", "A6"]

    res = z_p0_c1_mismatch_attr.selftest()
    syn = res["synthetic"]
    assert syn["kalman_general_m_err"] < 1e-12
    assert syn["kalman_general_p_err"] < 1e-12
    assert syn["omega_shape_ok"] == 1.0
    assert syn["cal_all_finite_spd"] == 1.0


def test_z_p0_c1_direct_readout_and_eval_arm_subset() -> None:
    rng = np.random.default_rng(20261281)
    protocol = z_p0_c1_mismatch_attr.read_protocol()
    d, n_anc, n_held, t_len = 8, 6, 3, 601
    a_m = 0.75 * np.eye(d)
    q_m = 0.2 * np.eye(d)
    c_anc = np.zeros((n_anc, d), dtype=np.float64)
    c_anc[:, :n_anc] = np.eye(n_anc)
    c_held = np.zeros((n_held, d), dtype=np.float64)
    c_held[:, n_anc - 2 : n_anc + 1] = 0.4

    obs = rng.normal(size=(t_len, n_anc))
    st_held = rng.normal(size=(t_len, n_held))
    mu_h = np.zeros(n_held)
    prob_normals = {
        o_t: np.random.default_rng([20261234, 0, o_t]).standard_normal((4, 64, 15 * n_held))
        for o_t in range(420, 585, 5)
    }
    z0_aug = rng.normal(size=(4, d))
    eq_aug = rng.normal(size=(4, 180, d))
    er_19 = rng.normal(size=(4, 180, n_held))
    r_eye = 0.01 * np.eye(n_anc)
    st_pre = np.hstack([obs[:180], st_held[:180]])

    for arm in ("A0", "A1", "A2", "A3", "A4", "A5a", "A5b", "A6"):
        if arm in ("A0", "A1", "A2"):
            a_u, c_u, r_u = a_m, c_anc, r_eye
        else:
            cal = zpcm._fit_arm_params_on_prefix(arm, st_pre, a_m, q_m, c_anc, c_held, 0.01, protocol)
            a_u, c_u, r_u = cal["a_m"], cal["c_obs"], cal["r_mat"]
        ev = zpcm._eval_arm_subset(
            arm, np.arange(n_anc, dtype=np.int64), st_held, mu_h, obs, a_u, q_m, c_u, r_u,
            c_held, 0.01, (420, 600), (450, 480), (480, 510), 15, 5, prob_normals,
            z0_aug, eq_aug, er_19, protocol, {"a0_t5": 50.0, "nu_t5": 3.0}, f_idx=0, b_budget=180,
            eval_guardrails=True,
        )
        for v in ev.values():
            assert np.isfinite(v)
        assert ev["spon_cov90"] >= 0.0 and ev["spon_cov90"] <= 1.0

    idx = np.arange(n_anc, dtype=np.int64)
    r_pre = zpcm._eval_direct_ridge_reference(obs, st_held, mu_h, 180, idx, (420, 600), [0.1, 1.0, 10.0], lags=1, oracle=False)
    r_lag = zpcm._eval_direct_ridge_reference(obs, st_held, mu_h, 180, idx, (420, 600), [0.1, 1.0, 10.0], lags=3, oracle=False)
    r_ora = zpcm._eval_direct_ridge_reference(obs, st_held, mu_h, 180, idx, (420, 600), [0.1, 1.0, 10.0], lags=1, oracle=True)
    assert np.isfinite(r_pre) and np.isfinite(r_lag) and np.isfinite(r_ora)
    assert r_ora <= r_pre + 1e-9
    _ = rt5m
