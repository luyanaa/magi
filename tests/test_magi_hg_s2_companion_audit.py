"""Unit tests for P0-1 S2-Companion-Audit."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import s2_companion_audit, s2_companion_audit_model as scam
from experiments.magi_hg_round import z_pool_realization_model as zrm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_companion_similarity_stabilization_preserves_shift_and_eigenvalues() -> None:
    rng = np.random.default_rng(801)
    dim, p = 6, 3
    w_raw = 0.45 * rng.normal(size=(dim, dim * p))
    a_raw = np.zeros((dim * p, dim * p))
    a_raw[:dim, :] = w_raw
    a_raw[dim:, :-dim] = np.eye(dim * (p - 1))
    rho_raw = zsm.spectral_radius(a_raw)
    assert rho_raw > 1.05

    w_fix, a_fix, got_rho, g, trig = scam.stabilize_companion(w_raw, p=p, cap=0.995)
    assert trig is True
    assert abs(got_rho - rho_raw) <= 1e-12
    assert abs(zsm.spectral_radius(a_fix) - 0.995) <= 1e-11
    assert np.allclose(a_fix[dim:, :-dim], np.eye(dim * (p - 1)), atol=0.0)

    eig_raw = np.sort(np.abs(np.linalg.eigvals(a_raw)))
    eig_fix = np.sort(np.abs(np.linalg.eigvals(a_fix)))
    assert float(np.max(np.abs(eig_fix - g * eig_raw))) <= 1e-10
    assert w_fix.shape == w_raw.shape


def test_old_broken_vs_fixed_dense_sparse_and_lyapunov() -> None:
    rng = np.random.default_rng(802)
    dim, n_anc, p = 8, 5, 3
    w_raw = 0.40 * rng.normal(size=(dim, dim * p))
    a_raw = np.zeros((dim * p, dim * p))
    a_raw[:dim, :] = w_raw
    a_raw[dim:, :-dim] = np.eye(dim * (p - 1))
    assert zsm.spectral_radius(a_raw) > 1.1

    obs = rng.normal(size=(40, n_anc))
    r_obs = 1e-4 * np.eye(n_anc)
    q_top = 0.05 * np.eye(dim)
    q_full = np.zeros((dim * p, dim * p))
    q_full[:dim, :dim] = q_top

    # Old scaling breaks dense-vs-sparse & Lyapunov consistency
    a_old_dense = zsm.stabilize(a_raw, cap=0.995)
    a_old_eff = a_old_dense.copy()
    a_old_eff[dim:, :-dim] = np.eye(dim * (p - 1))
    m_old_sp = zrm.kalman_filter_arp(obs, a_old_dense, q_top, dim, n_anc, r_obs)
    m_old_dn = scam.kalman_filter_dense(obs, a_old_dense, q_top, dim, n_anc, r_obs)
    assert float(np.max(np.abs(m_old_sp - m_old_dn))) > 1e-2
    assert scam.lyapunov_residual(a_old_eff, a_old_dense, q_full) > 1e-2

    # Fixed similarity scaling restores exact dense==sparse & Lyapunov consistency
    _, a_fix, _, _, _ = scam.stabilize_companion(w_raw, p=p, cap=0.995)
    m_fix_sp = zrm.kalman_filter_arp(obs, a_fix, q_top, dim, n_anc, r_obs)
    m_fix_dn = scam.kalman_filter_dense(obs, a_fix, q_top, dim, n_anc, r_obs)
    assert float(np.max(np.abs(m_fix_sp - m_fix_dn))) <= 1e-11
    assert scam.lyapunov_residual(a_fix, a_fix, q_full) <= 1e-11


def test_s1_diagnostics_and_selftest() -> None:
    rng = np.random.default_rng(803)
    dim = 10
    blk = rng.normal(size=(100, dim))
    s_xx, s_yx, y_e = zrm.sufficient_stats_multihorizon([blk], [1, 2, 3, 5])
    a0 = 0.05 * rng.normal(size=(dim, dim))
    a_stab, diag = scam.fit_s1_with_diagnostics(s_xx, s_yx, [1, 2, 3, 5], a0, ridge=1.0, cap=0.995, y_energy=y_e)
    assert a_stab.shape == (dim, dim)
    assert isinstance(diag["success"], bool) and diag["nit"] >= 0
    assert np.isfinite(diag["loss_pre"]) and np.isfinite(diag["loss_post"])

    res = s2_companion_audit.selftest()
    assert res["schema"] == "magi_hg.s2_companion_audit.selftest.v1"
    assert res["synthetic"]["fixed_dense_vs_sparse_diff"] <= 1e-11
    assert res["synthetic"]["fixed_lyap_res"] <= 1e-11
