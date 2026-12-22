"""Z-External-E1 (ZAPBench) model: rule-level zero-retuning transfer of Z-MAP C1/C2/C5/E2 rules."""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch

from . import s2_companion_audit_model as scam
from . import z_external_e1_zapbench_common as e1c
from . import z_observation_scaling_model as zosm
from . import z_p0_c1_mismatch_attr_model as c1attr
from . import z_p0_c2_mismatch_selection_model as c2m
from . import z_p0_c5_stable_routing_model as c5m
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen3_c2_model as zgc2m
from . import z_pool_gen3_c3_model as zgc3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm


def configure_single_thread() -> None:
    """Enforce deterministic single-thread PyTorch execution across main and spawn workers."""
    torch.set_num_threads(1)


def build_loco_donor_bundle(
    donor_stds: list[np.ndarray],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Build LOCO population prior from the 7 donor conditions over [0, donor_stop)."""
    model = protocol["model"]
    donor_stop = int(protocol["clock"]["donor_frames"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_pop = int(model["s1_cv"]["maxiter_pop"])
    mom_lags = [int(v) for v in model["moment_opt"]["lags"]]

    donor_blks = [d[:donor_stop] - d[:donor_stop].mean(axis=0) for d in donor_stds]
    donor_pairs = [(blk[:-1], blk[1:]) for blk in donor_blks]

    gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
    a_s0_pop = zsm.stabilize(zsm.fit_var1_col(donor_pairs, pop_ridge), cap)
    s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
    a_s1_pop, _ = scam.fit_s1_with_diagnostics(
        s_xx_pop,
        s_yx_pop,
        s1_horizons,
        a_s0_pop,
        ridge=pop_ridge,
        prior_a=None,
        maxiter=maxiter_pop,
        cap=cap,
        y_energy=y_e_pop,
    )
    res_stack = np.vstack([dp[1] - dp[0] @ a_s1_pop.T for dp in donor_pairs])
    q_s1_pop = zsm.reg_cov(res_stack, q_shrink, q_ridge)
    res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
    pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

    return {
        "donor_blks": donor_blks,
        "donor_pairs": donor_pairs,
        "gamma_pop_mom": gamma_pop_mom,
        "a_s0_pop": a_s0_pop,
        "a_s1_pop": a_s1_pop,
        "q_s1_pop": q_s1_pop,
        "res_donors": res_donors,
        "pop_res_stats": pop_res_stats,
    }


def fit_causal_condition_slice(
    st_target: np.ndarray,
    pop_bundle: dict[str, Any],
    cond_idx: int,
    skey: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Fit frozen 73-dim D1 SSM, Track 1 A3..A6 prefix calibrations, and Track 2 causal inputs.

    Strictly causal: only ``st_target[:b]`` is ever read (never ``t >= b``).
    """
    configure_single_thread()
    t0 = time.time()
    n_anc = e1c.N_ANCHORS
    n_held = e1c.N_PROBES
    n_tot = e1c.N_TOTAL

    sl = protocol["slices"][skey]
    b = int(sl["budget_frames"])
    m_dim = int(sl["memory_dim"])
    st_pre = np.ascontiguousarray(st_target[:b], dtype=np.float64)
    mu_b = st_pre.mean(axis=0)
    mu_h = mu_b[n_anc:]
    zc_pre = st_pre - mu_b
    obs_pre = st_pre[:, :n_anc] - mu_b[:n_anc]

    model = protocol["model"]
    clock = protocol["clock"]
    sel = model["selection"]
    h_list = [int(h) for h in clock["horizons_frames"]]
    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    s1_folds = int(model["s1_cv"]["n_folds"])
    s1_cands = [v if isinstance(v, str) else float(v) for v in model["s1_cv"]["candidates"]]
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_adapt = int(model["s1_cv"]["maxiter_adapt"])
    oof_inner_folds = int(model["mem_cv"]["oof_s1_inner_folds"])
    oof_s1_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]
    m_opt = model["moment_opt"]
    mom_lags = [int(v) for v in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))

    a_s1_pop = pop_bundle["a_s1_pop"]
    q_s1_pop = pop_bundle["q_s1_pop"]
    donor_blks = pop_bundle["donor_blks"]
    res_donors = pop_bundle["res_donors"]
    pop_res_stats = pop_bundle["pop_res_stats"]
    gamma_pop_mom = pop_bundle["gamma_pop_mom"]

    a_s1, _, _, oof_folds = c1m.build_strict_oof_s1_folds(
        st_pre,
        a_s1_pop,
        q_s1_pop,
        n_anc,
        s1_horizons,
        h_list,
        s1_cands,
        cap,
        s1_folds,
        maxiter_adapt,
        q_shrink,
        q_ridge,
        obs_noise,
        oof_inner_folds=oof_inner_folds,
        oof_s1_cands=oof_s1_cands,
    )
    gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
    gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

    c_all_anc = np.zeros((n_anc, n_tot + m_dim), dtype=np.float64)
    c_all_anc[:, :n_anc] = np.eye(n_anc, dtype=np.float64)
    c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=np.float64)
    c_held_aug[:, n_anc:n_tot] = np.eye(n_held, dtype=np.float64)

    _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
        "unidir",
        st_pre,
        oof_folds,
        donor_blks,
        res_donors,
        a_s1,
        m_dim,
        n_anc,
        h_list,
        mem_cands,
        mem_pop_ridge,
        q_shrink,
        q_ridge,
        obs_noise,
        cap,
        f_cap,
        sv_cap,
        pop_res_stats,
    )
    q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
        a_c2,
        gamma_mix_mom,
        w_mom,
        q_ref_c2,
        dim_z=n_tot,
        mode="free_block",
        lam=float(m_opt["q_reg_lambda"]),
        min_eig=float(m_opt["q_min_eig"]),
        maxiter=int(m_opt["spg_maxiter"]),
        tol=float(m_opt["spg_tol"]),
        nonmonotone_m=int(m_opt["nonmonotone_m"]),
    )
    q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
        a_c2,
        gamma_mix_mom,
        w_mom,
        q_ref_c2,
        dim_z=n_tot,
        mode="full_joint",
        lam=float(m_opt["q_reg_lambda"]),
        min_eig=float(m_opt["q_min_eig"]),
        maxiter=int(m_opt["spg_maxiter"]),
        tol=float(m_opt["spg_tol"]),
        nonmonotone_m=int(m_opt["nonmonotone_m"]),
        q_warm_start=q_c1_opt,
    )

    inner_folds = zgc2m.build_stage3_inner_folds(
        st_pre,
        a_s1_pop,
        q_s1_pop,
        donor_blks,
        res_donors,
        pop_res_stats,
        gamma_pop_mom,
        mom_lags,
        w_mom,
        m_dim,
        n_anc,
        h_list,
        protocol,
    )
    _, _, _, d1_opt_d, d1_cv_d = zgc3m.select_c3_arm_gated_cv(
        "D1",
        st_pre,
        zc_pre,
        a_c2,
        q_c2_opt,
        gamma_mix_mom,
        w_mom,
        inner_folds,
        c_all_anc,
        c_held_aug,
        h_list,
        protocol,
    )
    r_d1 = float(d1_opt_d["r_mean"])
    d1_meta = {
        "r_d1": r_d1,
        "accepted": bool(d1_cv_d["accepted"]),
        "fallback_to_base": bool(d1_cv_d["fallback_to_base"]),
        "n_feasible_cands": int(d1_cv_d["n_feasible_cands"]),
        "selected_cfg": d1_cv_d["selected_cfg"],
    }

    dare_max = int(sel["dare_max_iter"])
    dare_tol = float(sel["dare_tol"])
    w_task = zosm.build_task_risk_weight_matrix(a_c2, c_held_aug, sel["task_risk_weights"])
    task_order = [
        int(v)
        for v in zosm.greedy_riccati_nested_order(
            "task_riccati_probe",
            a_c2,
            q_c2_opt,
            c_all_anc,
            r_d1,
            w_task=w_task,
            dare_max_iter=dare_max,
            dare_tol=dare_tol,
        )
    ]

    cal_arms = {
        arm: c1attr._fit_arm_params_on_prefix(arm, st_pre, a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, protocol)
        for arm in ("A3", "A4", "A5a", "A5b", "A6")
    }
    r_a3 = np.asarray(cal_arms["A3"]["r_mat"], dtype=np.float64)
    r_a3_is_diag = bool(np.array_equal(r_a3, np.diag(np.diag(r_a3))))
    if not r_a3_is_diag:
        raise ValueError(f"r_a3 is not strictly diagonal for cond_idx={cond_idx}, skey={skey}")

    om_diag_pos, om_psd = c2m.estimate_causal_prefix_omega(
        obs_pre, a_c2, q_c2_opt, c_all_anc, r_a3, warmup=10
    )
    c0_cov = c2m._compute_post_gap_c0(a_c2, q_c2_opt, c_all_anc, r_a3, gap_len=30)

    fitted_shim = {
        "n_anc": n_anc,
        "fitted_slices": {
            skey: {
                "a_c2": a_c2,
                "q_c2_opt": q_c2_opt,
                "c_all_anc": c_all_anc,
                "r_a3": r_a3,
                "task_order": task_order,
                "obs_anc_spon": obs_pre,
            }
        },
    }
    derived_shim = {
        skey: {
            "w_task": w_task,
            e1c.BACKBONE_NAME: {
                "c0_cov": c0_cov,
                "om_diag_pos": om_diag_pos,
                "om_psd": om_psd,
            },
        }
    }
    pinfo = c5m.derive_policy_inputs(
        fitted_shim, derived_shim, protocol, int(cond_idx), skey, obs_anc_spon_override=obs_pre
    )

    n_pos = int(np.sum(om_diag_pos > 0.0))
    return {
        "b": b,
        "m_dim": m_dim,
        "mu_b": mu_b,
        "mu_h": mu_h,
        "a_c2": a_c2,
        "q_c2_opt": q_c2_opt,
        "c_all_anc": c_all_anc,
        "c_held_aug": c_held_aug,
        "r_d1": r_d1,
        "d1_meta": d1_meta,
        "r_a3": r_a3,
        "r_a3_is_diagonal": r_a3_is_diag,
        "w_task": w_task,
        "task_order": task_order,
        "cal_arms": cal_arms,
        "om_diag_pos": om_diag_pos,
        "om_psd": om_psd,
        "c0_cov": c0_cov,
        "n_pos": n_pos,
        "pinfo": pinfo,
        "fitted_shim": fitted_shim,
        "derived_shim": derived_shim,
        "fit_elapsed_s": float(time.time() - t0),
    }


def _compact_causal_snapshot(fit: dict[str, Any]) -> dict[str, Any]:
    """Extract all causal fitted outputs for strict G3 bitwise perturbation comparison."""
    pinfo = fit["pinfo"]
    return {
        "r_d1": float(fit["r_d1"]),
        "d1_meta": fit["d1_meta"],
        "mu_b": fit["mu_b"],
        "a_c2": fit["a_c2"],
        "q_c2_opt": fit["q_c2_opt"],
        "r_a3": fit["r_a3"],
        "task_order": fit["task_order"],
        "om_diag_pos": fit["om_diag_pos"],
        "om_psd": fit["om_psd"],
        "c0_cov": fit["c0_cov"],
        "n_pos": int(fit["n_pos"]),
        "cal_arms": {
            arm: {
                "a_m": fit["cal_arms"][arm]["a_m"],
                "c_obs": fit["cal_arms"][arm]["c_obs"],
                "r_mat": fit["cal_arms"][arm]["r_mat"],
                "meta": fit["cal_arms"][arm]["meta"],
            }
            for arm in ("A3", "A4", "A5a", "A5b", "A6")
        },
        "orders": pinfo["orders"],
        "pi": pinfo["pi"],
        "stability": pinfo["stability"],
        "weights": pinfo["weights"],
        "k_eff": pinfo["k_eff"],
        "validation": pinfo["validation"],
    }


def _build_guard_precomp(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    spon_iv: tuple[int, int],
    ph: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    n_held = c_held.shape[0]
    _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
    c_stack = np.vstack(ca_blocks[1 : ph + 1])
    sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    kr = np.kron(np.eye(ph, dtype=np.float64), r_held)
    sig_qr = 0.5 * ((sig_q + kr) + (sig_q + kr).T)
    orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
    return c_stack, sig_qr, orig_p


def _eval_track2_window(
    obs_win: np.ndarray,
    st_held_win: np.ndarray,
    mu_h: np.ndarray,
    fit: dict[str, Any],
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    drop_masks: list[np.ndarray],
    protocol: dict[str, Any],
    cond_idx: int,
    b_budget: int,
    win_tag_seed: int,
) -> dict[str, Any]:
    """Evaluate all 8 Track 2 arms + A3 free-generation guardrails on one window (primary or tail)."""
    n_anc = e1c.N_ANCHORS
    n_held = e1c.N_PROBES
    n_tot = e1c.N_TOTAL
    m_dim = int(fit["m_dim"])
    t_total = int(obs_win.shape[0])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(protocol["clock"]["origin_stride_frames"])
    c5 = protocol["c5"]
    k_grid = [int(k) for k in protocol["track2_k_grid"]]
    guard_ks = {int(k) for k in c5["guardrail_k_grid"]}

    a_c2 = fit["a_c2"]
    q_c2_opt = fit["q_c2_opt"]
    c_all_anc = fit["c_all_anc"]
    c_held_aug = fit["c_held_aug"]
    r_d1 = float(fit["r_d1"])
    r_full = fit["r_a3"]
    pinfo = fit["pinfo"]

    guard_precomp = _build_guard_precomp(a_c2, q_c2_opt, c_held_aug, r_d1, spon_iv, ph, stride)
    cache: dict[tuple, dict[str, float]] = {}

    def _eval_static_schedule(sub: list[int], k: int) -> dict[str, float]:
        sub_l = [int(x) for x in sub]
        key = (tuple(sub_l), int(k))
        if key in cache:
            return dict(cache[key])
        ev = c2m._evaluate_schedule_metrics(
            [sub_l] * t_total,
            [sub_l] * ev_len,
            st_held_win,
            mu_h,
            obs_win,
            a_c2,
            q_c2_opt,
            c_all_anc,
            r_full,
            c_held_aug,
            r_d1,
            spon_iv,
            gap_iv,
            eval_iv,
            ph,
            stride,
            drop_masks,
            eval_guardrails=(int(k) in guard_ks),
            eval_dropout=True,
            guard_precomp=guard_precomp,
        )
        cache[key] = ev
        return dict(ev)

    sub_all = list(range(n_anc))
    ev_full38 = _eval_static_schedule(sub_all, n_anc)

    def _eval_order_grid(order: list[int]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for kk in k_grid:
            out[str(kk)] = dict(ev_full38) if kk >= n_anc else _eval_static_schedule(order[:kk], kk)
        return out

    def _eval_b_arm(w_vec: list[float]) -> dict[str, dict[str, float]]:
        w_arr = np.asarray(w_vec, dtype=np.float64)
        r_eff = np.diag(np.diag(r_full) / w_arr)
        ev = c2m._evaluate_schedule_metrics(
            [sub_all] * t_total,
            [sub_all] * ev_len,
            st_held_win,
            mu_h,
            obs_win,
            a_c2,
            q_c2_opt,
            c_all_anc,
            r_eff,
            c_held_aug,
            r_d1,
            spon_iv,
            gap_iv,
            eval_iv,
            ph,
            stride,
            drop_masks,
            eval_guardrails=True,
            eval_dropout=True,
            guard_precomp=guard_precomp,
        )
        return {"38": ev}

    orders = pinfo["orders"]
    order_by_candidate = {
        "std_riccati": orders["std_riccati"],
        "joint_est_sync": orders["joint_est_sync"],
        "rotating_static": orders["rotating_static"],
        "consensus": orders["consensus"],
    }
    chosen_a1 = str(pinfo["validation"]["A1"]["chosen"])

    arms = {
        "C5-A0": _eval_order_grid(order_by_candidate["std_riccati"]),
        "C2-mis_full": _eval_order_grid(orders["order_base_mis_full_lam1"]),
        "C5-A2": _eval_order_grid(order_by_candidate["joint_est_sync"]),
        "C5-A1": _eval_order_grid(order_by_candidate[chosen_a1]),
        "C5-C1": _eval_order_grid(order_by_candidate["consensus"]),
        "C5-B0": _eval_b_arm(pinfo["weights"]["w_B0"]),
        "C5-B1": _eval_b_arm(pinfo["weights"]["w_B1"]),
        "C5-B2": _eval_b_arm(pinfo["weights"]["w_B2"]),
    }

    gen_cfg = protocol["model"]["generation"]
    n_roll = int(gen_cfg["n_rollouts"])
    len_g = int(gen_cfg["length_s"])
    rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), int(cond_idx), int(b_budget), int(win_tag_seed)])
    z0_aug = rng_g.standard_normal((n_roll, n_tot + m_dim))
    eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot + m_dim))
    er_19 = rng_g.standard_normal((n_roll, len_g, n_held))
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    s_free = rsm.generate_robust_crn(
        "gaussian_ssm",
        a_c2,
        q_c2_opt,
        c_held_aug,
        r_held,
        mu_h,
        z0_aug,
        eq_aug,
        er_19,
        np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, int(cond_idx), int(b_budget), int(win_tag_seed)]),
    )
    real_spon_held = st_held_win[int(spon_iv[0]) : int(spon_iv[1])]
    g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
    win_gen = {
        "log_psd_rmse": float(g_free["log_psd_rmse"]),
        "acf_rmse": float(g_free["acf_rmse"]),
        "spatial_cov_rmse": float(g_free["spatial_cov_rmse"]),
    }
    return {"arms": arms, "window_gen_guardrails": win_gen}


def _eval_he4_validation(
    fit: dict[str, Any],
    obs_tail: np.ndarray,
    val_win: list[int],
    protocol: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Bit-identical HE4 prefix-validation reselection reusing frozen orders/c0_cov (avoids redundant B=50 bootstrap)."""
    c5 = protocol["c5"]
    val_k = int(c5["validation_k"])
    delta_rel = float(c5["fallback_delta_rel"])
    win_t = (int(val_win[0]), int(val_win[1]))
    obs_prefix = np.asarray(obs_tail[: win_t[1]], dtype=np.float64)
    orders = fit["pinfo"]["orders"]
    candidate_orders = {
        "std_riccati": orders["std_riccati"],
        "joint_est_sync": orders["joint_est_sync"],
        "rotating_static": orders["rotating_static"],
        "consensus": orders["consensus"],
    }
    mses: dict[str, float] = {}
    mse_cache: dict[tuple[int, ...], float] = {}
    for cand_name, order in candidate_orders.items():
        sub_key = tuple(int(v) for v in order[:val_k])
        if sub_key not in mse_cache:
            mse_cache[sub_key] = c5m._prefix_prediction_mse(
                obs_prefix,
                list(sub_key),
                fit["a_c2"],
                fit["q_c2_opt"],
                fit["c_all_anc"],
                fit["r_a3"],
                fit["c0_cov"],
                win_t,
            )
        mses[cand_name] = float(mse_cache[sub_key])
    return {
        "A1": c5m._select_validation(["std_riccati", "joint_est_sync", "rotating_static"], mses, delta_rel),
        "C2": c5m._select_validation(["consensus", "std_riccati"], mses, delta_rel),
    }


def _strip_orders_for_archive(orders: dict[str, Any]) -> dict[str, Any]:
    return {
        "std_riccati": [int(x) for x in orders["std_riccati"]],
        "rotating_static": [int(x) for x in orders["rotating_static"]],
        "joint_est_sync": [int(x) for x in orders["joint_est_sync"]],
        "consensus": [int(x) for x in orders["consensus"]],
        "order_base_mis_full_lam1": [int(x) for x in orders["order_base_mis_full_lam1"]],
    }


def evaluate_condition(
    cond_idx: int,
    cid: str,
    raw_by_cond: dict[str, np.ndarray],
    geom_key: str,
    parcellation: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Full Track 1 + Track 2 (primary + zero-refit tail) evaluation for one (geometry, condition)."""
    configure_single_thread()
    t0 = time.time()
    n_anc = e1c.N_ANCHORS
    n_held = e1c.N_PROBES
    n_tot = e1c.N_TOTAL
    clock = protocol["clock"]
    model = protocol["model"]
    scale_stop = int(clock["scaling_prefix_frames"][1])

    std_by_cond = {k: e1c.standardize_condition_causal(v, scale_stop=scale_stop) for k, v in raw_by_cond.items()}
    st = std_by_cond[cid]
    donor_stds = [std_by_cond[k] for k in e1c.CONDITIONS if k != cid]
    pop_bundle = build_loco_donor_bundle(donor_stds, protocol)

    pri_spon_iv = tuple(int(v) for v in clock["primary_spon_frames"])
    pri_gap_iv = tuple(int(v) for v in clock["primary_gap_frames"])
    pri_eval_iv = tuple(int(v) for v in clock["primary_eval_frames"])
    tail_blk = tuple(int(v) for v in clock["tail_block_frames"])
    tail_spon_iv = tuple(int(v) for v in clock["tail_spon_rel"])
    tail_gap_iv = tuple(int(v) for v in clock["tail_gap_rel"])
    tail_eval_iv = tuple(int(v) for v in clock["tail_eval_rel"])
    he4_warmup_win = [int(v) for v in clock["tail_he4_warmup_rel"]]
    he4_mirror_win = [int(v) for v in clock["tail_he4_epoch_rel"]]

    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_frames"])
    t1_arms = list(protocol["track1_arms"])
    t1_k_grid = [int(k) for k in protocol["track1_k_grid"]]
    ridge_grid = [float(v) for v in model["calibration_grids"]["a7_ridge"]]

    c5 = protocol["c5"]
    drop_p = float(c5["dropout_p"])
    drop_seeds = [int(s) for s in c5["dropout_seeds"]]

    st_pri = st[: int(pri_spon_iv[1]) + 1]
    st_held_pri = st_pri[:, n_anc:]
    st_tail = st[int(tail_blk[0]) : int(tail_blk[1])]
    st_held_tail = st_tail[:, n_anc:]

    drop_masks_pri = [
        np.random.default_rng([sd, int(cond_idx)]).random((int(st_pri.shape[0]), n_anc)) < drop_p
        for sd in drop_seeds
    ]
    drop_masks_tail = [
        np.random.default_rng([sd, int(cond_idx)]).random((int(st_tail.shape[0]), n_anc)) < drop_p
        for sd in drop_seeds
    ]

    pri_orig_p = zps.origins(pri_spon_iv, int(pri_spon_iv[1]), ph, stride)
    prob_normals = {
        int(o_t): np.random.default_rng([int(prob_cfg["crn_seed"]), int(cond_idx), int(o_t)]).standard_normal(
            (4, int(prob_cfg["energy_draws"]), ph * n_held)
        )
        for o_t in pri_orig_p
    }

    slices_out: dict[str, Any] = {}
    for skey in e1c.SLICE_KEYS:
        t_sl = time.time()
        fit = fit_causal_condition_slice(st, pop_bundle, cond_idx, skey, protocol)
        b = int(fit["b"])
        m_dim = int(fit["m_dim"])
        mu_b = fit["mu_b"]
        mu_h = fit["mu_h"]
        obs_anc_pri = st_pri[:, :n_anc] - mu_b[:n_anc]
        obs_tail = st_tail[:, :n_anc] - mu_b[:n_anc]

        a_c2 = fit["a_c2"]
        q_c2_opt = fit["q_c2_opt"]
        c_all_anc = fit["c_all_anc"]
        c_held_aug = fit["c_held_aug"]
        r_d1 = float(fit["r_d1"])
        r_eye = r_d1 * np.eye(n_anc, dtype=np.float64)
        task_order = fit["task_order"]
        cal_arms = fit["cal_arms"]

        n_roll = int(gen_cfg["n_rollouts"])
        len_g = int(gen_cfg["length_s"])
        rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), int(cond_idx), b, 2])
        z0_aug = rng_g.standard_normal((n_roll, n_tot + m_dim))
        eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot + m_dim))
        er_19 = rng_g.standard_normal((n_roll, len_g, n_held))

        # Track 1: Z-P0-C1 mismatch attribution on primary window
        t1_out: dict[str, dict[str, dict[str, float]]] = {a: {} for a in t1_arms}
        for arm in t1_arms:
            if arm == "A0":
                a_use, c_use, r_use = a_c2, c_all_anc, r_eye
            else:
                a_use = cal_arms[arm]["a_m"]
                c_use = cal_arms[arm]["c_obs"]
                r_use = cal_arms[arm]["r_mat"]
            for k_cnt in t1_k_grid:
                k_s = str(k_cnt)
                subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
                ev = c1attr._eval_arm_subset(
                    arm,
                    subset,
                    st_held_pri,
                    mu_h,
                    obs_anc_pri,
                    a_use,
                    q_c2_opt,
                    c_use,
                    r_use,
                    c_held_aug,
                    r_d1,
                    pri_spon_iv,
                    pri_gap_iv,
                    pri_eval_iv,
                    ph,
                    stride,
                    prob_normals,
                    z0_aug,
                    eq_aug,
                    er_19,
                    protocol,
                    {"a0_t5": 0.0, "nu_t5": 0.0},
                    int(cond_idx),
                    b,
                    eval_guardrails=(k_cnt in (24, 38)),
                )
                t1_out[arm][k_s] = ev

        readout_out: dict[str, dict[str, dict[str, float]]] = {rk: {} for rk in protocol["track1_readouts"]}
        for k_cnt in t1_k_grid:
            k_s = str(k_cnt)
            subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
            readout_out["A7a_direct_ridge_prefix"][k_s] = {
                "online_r_real": c1attr._eval_direct_ridge_reference(
                    obs_anc_pri, st_held_pri, mu_h, b, subset, pri_spon_iv, ridge_grid, lags=1, oracle=False
                )
            }
            readout_out["A7b_lag3_ridge_prefix"][k_s] = {
                "online_r_real": c1attr._eval_direct_ridge_reference(
                    obs_anc_pri, st_held_pri, mu_h, b, subset, pri_spon_iv, ridge_grid, lags=3, oracle=False
                )
            }
            readout_out["A7_oracle_in_sample_ref"][k_s] = {
                "online_r_real": c1attr._eval_direct_ridge_reference(
                    obs_anc_pri, st_held_pri, mu_h, b, subset, pri_spon_iv, ridge_grid, lags=1, oracle=True
                )
            }

        # Track 2: C2/C5/E2 on primary and zero-refit tail windows
        t2_pri = _eval_track2_window(
            obs_anc_pri,
            st_held_pri,
            mu_h,
            fit,
            pri_spon_iv,
            pri_gap_iv,
            pri_eval_iv,
            drop_masks_pri,
            protocol,
            cond_idx,
            b,
            win_tag_seed=11,
        )
        t2_tail = _eval_track2_window(
            obs_tail,
            st_held_tail,
            mu_h,
            fit,
            tail_spon_iv,
            tail_gap_iv,
            tail_eval_iv,
            drop_masks_tail,
            protocol,
            cond_idx,
            b,
            win_tag_seed=22,
        )

        # HE4 revalidation on tail warmup prefix [320, 360) and E2 mirror [380, 420)
        pinfo = fit["pinfo"]
        val_he4_w = _eval_he4_validation(fit, obs_tail, he4_warmup_win, protocol)
        val_he4_m = _eval_he4_validation(fit, obs_tail, he4_mirror_win, protocol)
        chosen_orig_a1 = str(pinfo["validation"]["A1"]["chosen"])
        chosen_orig_c2 = str(pinfo["validation"]["C2"]["chosen"])
        he4_out = {
            "he4_warmup_prefix": {
                "validation_window_rel": list(he4_warmup_win),
                "validation_window_abs": [int(tail_blk[0]) + he4_warmup_win[0], int(tail_blk[0]) + he4_warmup_win[1]],
                "chosen_A1_orig": chosen_orig_a1,
                "chosen_A1_tail": str(val_he4_w["A1"]["chosen"]),
                "agree_A1": bool(val_he4_w["A1"]["chosen"] == chosen_orig_a1),
                "chosen_C2_orig": chosen_orig_c2,
                "chosen_C2_tail": str(val_he4_w["C2"]["chosen"]),
                "agree_C2": bool(val_he4_w["C2"]["chosen"] == chosen_orig_c2),
                "rel_improvement_A1_tail": float(val_he4_w["A1"]["rel_improvement"]),
            },
            "he4_epoch_mirror": {
                "validation_window_rel": list(he4_mirror_win),
                "validation_window_abs": [int(tail_blk[0]) + he4_mirror_win[0], int(tail_blk[0]) + he4_mirror_win[1]],
                "chosen_A1_orig": chosen_orig_a1,
                "chosen_A1_tail": str(val_he4_m["A1"]["chosen"]),
                "agree_A1": bool(val_he4_m["A1"]["chosen"] == chosen_orig_a1),
                "chosen_C2_orig": chosen_orig_c2,
                "chosen_C2_tail": str(val_he4_m["C2"]["chosen"]),
                "agree_C2": bool(val_he4_m["C2"]["chosen"] == chosen_orig_c2),
                "rel_improvement_A1_tail": float(val_he4_m["A1"]["rel_improvement"]),
            },
        }

        slices_out[skey] = {
            "d1_meta": fit["d1_meta"],
            "r_a3_is_diagonal": bool(fit["r_a3_is_diagonal"]),
            "n_pos": int(fit["n_pos"]),
            "cal_meta": {arm: cal_arms[arm]["meta"] for arm in ("A3", "A4", "A5a", "A5b", "A6")},
            "track1": {
                "arms": t1_out,
                "readouts": readout_out,
            },
            "track2": {
                "primary": t2_pri,
                "tail": t2_tail,
                "he4": he4_out,
                "orders": _strip_orders_for_archive(pinfo["orders"]),
                "pi": [float(x) for x in pinfo["pi"]],
                "stability": pinfo["stability"],
                "validation": pinfo["validation"],
                "weights": pinfo["weights"],
                "k_eff": pinfo["k_eff"],
            },
            "timing": {
                "fit_s": float(fit["fit_elapsed_s"]),
                "total_slice_s": float(time.time() - t_sl),
            },
        }

    row = {
        "geom_key": str(geom_key),
        "geom_seed": int(parcellation["geom_seed"]),
        "cond_idx": int(cond_idx),
        "cid": str(cid),
        "condition_name": str(e1c.CONDITION_NAMES[cid]),
        "n_frames_raw": int(raw_by_cond[cid].shape[0]),
        "elapsed_s": float(time.time() - t0),
        "slices": slices_out,
    }
    c5m.assert_all_finite(row)
    return row


def run_causal_perturbation_check(
    cond_idx: int,
    cid: str,
    raw_by_cond: dict[str, np.ndarray],
    skey: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """G3 causal invariance: multiply t >= b by 3.0 and verify bitwise identical causal fits."""
    configure_single_thread()
    scale_stop = int(protocol["clock"]["scaling_prefix_frames"][1])
    b = int(protocol["slices"][skey]["budget_frames"])

    donor_stds = [
        e1c.standardize_condition_causal(v, scale_stop=scale_stop)
        for k, v in raw_by_cond.items()
        if k != cid
    ]
    pop_bundle = build_loco_donor_bundle(donor_stds, protocol)

    raw_orig = raw_by_cond[cid]
    raw_pert = raw_orig.copy()
    raw_pert[b:] = raw_pert[b:] * 3.0

    st_orig = e1c.standardize_condition_causal(raw_orig, scale_stop=scale_stop)
    st_pert = e1c.standardize_condition_causal(raw_pert, scale_stop=scale_stop)

    fit_orig = fit_causal_condition_slice(st_orig, pop_bundle, cond_idx, skey, protocol)
    fit_pert = fit_causal_condition_slice(st_pert, pop_bundle, cond_idx, skey, protocol)

    cmp_res = c5m.recursive_compare(
        _compact_causal_snapshot(fit_orig),
        _compact_causal_snapshot(fit_pert),
        path=f"g3.{cid}.{skey}",
    )
    return {
        "cid": str(cid),
        "condition_name": str(e1c.CONDITION_NAMES[cid]),
        "skey": str(skey),
        "budget_frames": int(b),
        "perturb_factor": 3.0,
        "max_abs_err": float(cmp_res["max_abs_err"]),
        "n_mismatches": int(cmp_res["n_mismatches"]),
        "bit_exact": bool(cmp_res["bit_exact"]),
        "mismatches": cmp_res["mismatches"],
    }
