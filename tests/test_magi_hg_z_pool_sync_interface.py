"""Unit tests for Z-Pool-Sync-Interface operational recovery regimes."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_pool_sync_interface as runner
from experiments.magi_hg_round import z_pool_sync_interface_model as sim


def test_sync_interface_protocol_and_epistemic_classification():
    proto = runner.read_protocol()
    assert proto["schema"] == "magi_hg.z_pool_sync_interface.protocol.v1"
    assert proto["blind_6"] is False
    assert proto["nl3"] is False
    assert proto["scored"] is False
    assert proto["promotion"] == "none"
    assert proto["epistemic_classification"]["strict_exact_posterior"] == ["S0"]
    assert proto["epistemic_classification"]["operational_approximate_assimilator"] == ["S1", "S2", "S3", "S4"]


def test_sync_interface_exact_decomposition_and_sync_cross_identity():
    val = sim.synthetic_validation()
    assert val["decomp_err_s0"] <= 1e-11
    assert val["sync_split_err_s0"] <= 1e-11


def test_sync_interface_s1_zero_gain_injection_at_steady_state():
    val = sim.synthetic_validation()
    assert val["s1_inj"] <= 1e-10


def test_sync_interface_boundary_equivalences():
    val = sim.synthetic_validation()
    assert val["s2_eta0_vs_s1"] <= 1e-12
    assert val["s2_eta1_vs_s0"] <= 1e-12
    assert val["s3_cinf_vs_s0"] <= 1e-12
    assert val["s4_full_vs_s0"] <= 1e-12
    assert val["s4_zero_vs_s1"] <= 1e-12


def test_sync_interface_joseph_psd_across_all_regimes():
    rng = np.random.default_rng(20261241)
    d, n_anc, n_held, n_steps = 10, 6, 4, 120
    a_m = 0.25 * rng.standard_normal((d, d))
    eigs = np.max(np.abs(np.linalg.eigvals(a_m)))
    if eigs >= 0.85:
        a_m = a_m * (0.85 / eigs)
    b = rng.standard_normal((d, d)) * 0.2
    q_f = 0.5 * (b @ b.T) + 0.05 * np.eye(d)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs = 0.05 * np.eye(n_anc)
    r_held = 0.05 * np.eye(n_held)
    obs_anc = rng.standard_normal((n_steps, n_anc)) * 1.5
    st_held = rng.standard_normal((n_steps, n_held)) * 1.5
    mu_h = np.zeros(n_held)
    k_ss, _ = sim.steady_state_kalman_gain(a_m, q_f, c_obs, r_obs)
    u_r, _ = sim.task_recovery_projector(a_m, k_ss, c_obs, c_held, horizon=15, rank=4)

    for reg, cfg, u in (
        ("S0", {}, None),
        ("S1", {}, None),
        ("S2", {"mode": "ramp", "tau": 5.0}, None),
        ("S3", {"mode": "scale_full", "c": 1.0}, None),
        ("S3", {"mode": "scale_excess", "c": 1.5}, None),
        ("S4", {"rank": 4, "alpha_par": 1.0, "alpha_perp": 0.25}, u_r),
    ):
        m = sim.run_sync_interface_filter(
            a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, (80, 95), (95, 120), reg, cfg=cfg, k_ss=k_ss, proj_u=u
        )
        assert m["joseph_min_eig"] >= 0.0
        assert m["gap30_decomp_err"] <= 1e-10
        assert m["gap30_sync_split_err"] <= 1e-10
        assert m["gap30_tv_split_max_err"] <= 1e-9


def test_sync_interface_rejection_gate_fallback():
    gate = {"est_gap_ratio_cap": 1.0, "min_est_gap_rel_gain": 0.005, "min_sync_rel_gain": 0.05}
    base = {"val_j_est_gap": 10.0, "val_j_sync": 2.0}
    # Slight degradation -> rejected
    ok1, f1 = sim.check_sync_rejection_gate({"val_j_est_gap": 10.05, "val_j_sync": 1.5}, base, gate)
    assert not ok1 and not f1["est_gap_ok"]
    # Zero net gain -> rejected
    ok2, f2 = sim.check_sync_rejection_gate({"val_j_est_gap": 9.99, "val_j_sync": 1.98}, base, gate)
    assert not ok2 and f2["est_gap_ok"] and not f2["net_gain_ok"]
    # Meaningful est_gap improvement -> accepted
    ok3, f3 = sim.check_sync_rejection_gate({"val_j_est_gap": 9.90, "val_j_sync": 2.0}, base, gate)
    assert ok3 and all(f3.values())
    # Meaningful sync improvement without est_gap worsening -> accepted
    ok4, f4 = sim.check_sync_rejection_gate({"val_j_est_gap": 9.99, "val_j_sync": 1.80}, base, gate)
    assert ok4 and all(f4.values())
