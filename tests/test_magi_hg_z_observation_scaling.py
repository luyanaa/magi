"""Offline unit tests for P0-2 Z-Observation-Scaling."""
from __future__ import annotations

import math

import numpy as np

from experiments.magi_hg_round import z_observation_scaling as runner
from experiments.magi_hg_round import z_observation_scaling_model as osm
from experiments.magi_hg_round import z_pool_realization_hybrid_model as zrhm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_nested_bayes_monotonicity_identity_and_k_parity() -> None:
    rng = np.random.default_rng(701)
    d, n_anc, n_held, t_len = 12, 8, 4, 240
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.2, cap=0.86)
    f_lat = rng.normal(scale=0.35, size=(d, 3))
    q_m = f_lat @ f_lat.T + 0.04 * np.eye(d)
    c_all_anc = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_val = 0.02

    x = np.zeros(d)
    lq = np.linalg.cholesky(q_m)
    st = np.zeros((t_len, d))
    for t in range(t_len):
        x = a_m @ x + lq @ rng.standard_normal(d)
        st[t] = x + math.sqrt(r_val) * rng.standard_normal(d)
    mu_h = np.zeros(n_held)
    obs_anc_all = st[:, :n_anc]
    spon_iv = (100, 220)
    gap_iv = (140, 160)
    eval_iv = (160, 190)
    ph = 10
    stride = 5
    h_list = (5, 10)
    orig_p = np.arange(spon_iv[0], spon_iv[1] - ph, stride, dtype=int)
    prob_normals = {int(o): rng.standard_normal((2, 16, ph * n_held)) for o in orig_p}
    w_task = osm.build_task_risk_weight_matrix(a_m, c_held, {"0": 0.4, "5": 0.3, "10": 0.3})
    _, ca_u = zrhm.path_cov_components(a_m, c_held, ph)
    sig_q = zrhm.path_cov_q_block(ca_u, q_m, ph)

    ord_task = osm.greedy_riccati_nested_order("task_riccati_probe", a_m, q_m, c_all_anc, r_val, w_task=w_task)
    ord_info = osm.greedy_riccati_nested_order("info_logdet", a_m, q_m, c_all_anc, r_val)
    assert sorted(ord_task) == list(range(n_anc))
    assert sorted(ord_info) == list(range(n_anc))

    prev_bayes = float("inf")
    res_by_k = {}
    for k_cnt in (2, 4, 6, 8):
        ev = osm.evaluate_anchor_subset(
            np.asarray(ord_task[:k_cnt]), st, mu_h, a_m, q_m, c_all_anc, c_held, r_val,
            obs_anc_all, spon_iv, gap_iv, eval_iv, h_list, ph, stride, prob_normals, w_task, ca_u, sig_q,
        )
        res_by_k[k_cnt] = ev
        assert ev["online_r_bayes"] <= prev_bayes + 1e-10
        prev_bayes = ev["online_r_bayes"]
        for tag in ("online", "gap30", "spon_h5", "spon_h10"):
            assert abs(ev[f"{tag}_r_real"] - (ev[f"{tag}_r_bayes"] + ev[f"{tag}_delta_mismatch"])) <= 1e-14

    ev8_info = osm.evaluate_anchor_subset(
        np.asarray(ord_info[:8]), st, mu_h, a_m, q_m, c_all_anc, c_held, r_val,
        obs_anc_all, spon_iv, gap_iv, eval_iv, h_list, ph, stride, prob_normals, w_task, ca_u, sig_q,
    )
    assert abs(res_by_k[8]["online_r_real"] - ev8_info["online_r_real"]) <= 1e-12
    assert abs(res_by_k[8]["spon_joint_nll"] - ev8_info["spon_joint_nll"]) <= 1e-12


def test_saturation_rule_c_star_logic() -> None:
    rows = {}
    for f_i in range(22):
        rows[f"fish{f_i + 1}"] = {
            "slices": {
                "primary": {
                    "pol": {
                        "4": {"r": 1.0},
                        "8": {"r": 0.8},
                        "16": {"r": 0.798},
                        "32": {"r": 0.796},
                    }
                }
            }
        }
    sat = osm.eval_saturation_transitions(
        rows, "primary", "pol", "r", [4, 8, 16, 32],
        {"mean_rel_gain_lt": 0.01, "ci95_upper_lt": 0.02, "bootstrap_draws": 200, "bootstrap_seed": 1},
    )
    assert sat["transitions"]["4_to_8"]["saturated_under_rule"] is False
    assert sat["transitions"]["8_to_16"]["saturated_under_rule"] is True
    assert sat["c_star_doubling_start"] == 8


def test_selftest_passes() -> None:
    res = runner.selftest()
    syn = res["synthetic"]
    assert syn["task_beats_weak"] == 1.0
    assert syn["spatial_deterministic"] == 1.0
