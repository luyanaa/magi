"""Wave-2 Z-Robust-Obs-Scaling model: joint heavy-tailed inference x anchor coverage scaling & conditional P0-B2."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_observation_scaling_model as zosm
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm
from . import z_robust_t5_model as rt5m


# ---------------------------------------------------------------------------
# 1. Deterministic 4-Group Spatial Partition & T5-Group4 Variational Filter
# ---------------------------------------------------------------------------


def build_spatial_quadrant_groups(centroids: np.ndarray, n_groups: int = 4) -> np.ndarray:
    """Deterministically partition anchors into balanced anatomical quadrants (9-10 each for 38)."""
    pts = np.asarray(centroids, dtype=np.float64)
    n_anc = pts.shape[0]
    if n_groups == 1:
        return np.zeros(n_anc, dtype=np.int64)
    if n_groups != 4:
        raise ValueError(f"Only n_groups in {{1, 4}} supported, got {n_groups}")
    top2 = np.argsort(-np.var(pts, axis=0), kind="mergesort")[:2]
    ax0, ax1 = int(top2[0]), int(top2[1])
    ord0 = np.argsort(pts[:, ax0], kind="mergesort")
    mid0 = n_anc // 2
    labels = np.empty(n_anc, dtype=np.int64)
    for half_id, half_idx in enumerate((ord0[:mid0], ord0[mid0:])):
        ord1 = half_idx[np.argsort(pts[half_idx, ax1], kind="mergesort")]
        mid1 = len(ord1) // 2
        labels[ord1[:mid1]] = 2 * half_id
        labels[ord1[mid1:]] = 2 * half_id + 1
    return labels


def run_t5_group_vb_filter(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_val: float,
    group_ids: np.ndarray,
    a0: float,
    nu_obs: float,
    n_groups: int = 4,
    vb_max_iter: int = 15,
    vb_tol: float = 1e-6,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    a_init: float | None = None,
    b_init: float | None = None,
) -> dict[str, np.ndarray]:
    """Dual-scale VB filter with global s ~ InvGamma(a,b) and group-specific precisions lam_{g,t} ~ Gamma(nu/2, nu/2).

    Reduces identically to rt5m.run_t5_vb_filter when n_groups == 1 (isotropic R = r_val * I).
    """
    t_len, n_anc = obs_anc.shape
    d = a_m.shape[0]
    g_arr = np.asarray(group_ids, dtype=np.int64)
    if g_arr.shape != (n_anc,):
        raise ValueError("group_ids length must match observed channel count")

    q_sym = 0.5 * (q_m + q_m.T)
    r_scalar = float(r_val)
    r_inv_scalar = 1.0 / max(r_scalar, 1e-18)
    eye_d = np.eye(d, dtype=np.float64)
    ct = c_obs.T

    active_groups = [np.flatnonzero(g_arr == g) for g in range(int(n_groups))]
    active_groups = [idx for idx in active_groups if len(idx) > 0]

    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()
    a_curr = float(a0) if a_init is None else float(a_init)
    b_curr = float(a0) if b_init is None else float(b_init)

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)
    lam_hist = np.ones((t_len, int(n_groups)), dtype=np.float64)
    a_hist = np.empty(t_len, dtype=np.float64)
    b_hist = np.empty(t_len, dtype=np.float64)
    s_hat_hist = np.empty(t_len, dtype=np.float64)

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_m @ m
            p_minus = 0.5 * ((a_m @ p @ a_m.T + q_sym) + (a_m @ p @ a_m.T + q_sym).T)

        if is_black:
            m = m_minus
            p = p_minus
            lam_vec_g = np.ones(int(n_groups), dtype=np.float64)
        else:
            v_t = obs_anc[t] - c_obs @ m_minus
            c_p_c = 0.5 * ((c_obs @ p_minus @ ct) + (c_obs @ p_minus @ ct).T)
            lam_g = np.ones(int(n_groups), dtype=np.float64)
            a_new = a_curr + 0.5 * float(n_anc)
            tau_s = a_curr / max(b_curr, 1e-12)
            b_curr_step = b_curr

            for _ in range(int(vb_max_iter)):
                lam_ch = lam_g[g_arr]
                r_eff_diag = r_scalar / np.maximum(lam_ch, 1e-9)
                s_tmp = c_p_c.copy()
                s_tmp[np.diag_indices(n_anc)] += r_eff_diag
                s_tmp = 0.5 * (s_tmp + s_tmp.T)

                s_inv_cpc = np.linalg.solve(s_tmp, c_p_c)
                c_pplus_c = c_p_c - c_p_c @ s_inv_cpc
                diag_cppc = np.maximum(np.diag(c_pplus_c), 0.0)
                e_t = r_eff_diag * np.linalg.solve(s_tmp, v_t)

                lam_new_g = lam_g.copy()
                for g_id in range(int(n_groups)):
                    mask_i = np.flatnonzero(g_arr == g_id)
                    if len(mask_i) == 0:
                        continue
                    tr_g = float(np.sum(diag_cppc[mask_i])) * r_inv_scalar
                    quad_g = float(np.sum(np.square(e_t[mask_i]))) * r_inv_scalar
                    eq_g = max(0.0, tr_g) + float(tau_s) * max(0.0, quad_g)
                    lam_new_g[g_id] = (float(nu_obs) + float(len(mask_i))) / (float(nu_obs) + eq_g)

                r_new_diag = r_scalar / np.maximum(lam_new_g[g_arr], 1e-9)
                s_new = c_p_c.copy()
                s_new[np.diag_indices(n_anc)] += r_new_diag
                s_new = 0.5 * (s_new + s_new.T)
                q_maha = max(0.0, float(v_t @ np.linalg.solve(s_new, v_t)))
                b_new = b_curr + 0.5 * q_maha
                tau_new = a_new / max(b_new, 1e-12)

                max_lam_rel = float(np.max(np.abs(lam_new_g - lam_g) / np.maximum(1.0, lam_g)))
                tau_rel = abs(tau_new - tau_s) / max(1.0, tau_s)
                lam_g = lam_new_g
                tau_s = tau_new
                b_curr_step = b_new
                if max_lam_rel <= float(vb_tol) and tau_rel <= float(vb_tol):
                    break

            a_curr = a_new
            b_curr = b_curr_step
            lam_vec_g = lam_g
            r_eff = np.diag(r_scalar / np.maximum(lam_g[g_arr], 1e-9))
            cp = c_obs @ p_minus
            s_mat = 0.5 * ((cp @ ct + r_eff) + (cp @ ct + r_eff).T)
            k = np.linalg.solve(s_mat, cp).T
            m = m_minus + k @ v_t
            ikc = eye_d - k @ c_obs
            p = 0.5 * ((ikc @ p_minus @ ikc.T + k @ r_eff @ k.T) + (ikc @ p_minus @ ikc.T + k @ r_eff @ k.T).T)

        m_hist[t] = m
        p_hist[t] = p
        lam_hist[t] = lam_vec_g
        a_hist[t] = a_curr
        b_hist[t] = b_curr
        s_hat_hist[t] = b_curr / max(a_curr, 1e-12)

    return {
        "m": m_hist,
        "p": p_hist,
        "scale_factor": lam_hist,
        "a_t": a_hist,
        "b_t": b_hist,
        "s_hat": s_hat_hist,
    }


# ---------------------------------------------------------------------------
# 2. Core Evaluation Helpers for Subset S_k under Any Robust Regime
# ---------------------------------------------------------------------------


def _eval_subset_regime(
    regime: str,
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    c_held: np.ndarray,
    r_val: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    h_list: Sequence[int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    ca_blocks: list[np.ndarray],
    sig_q: np.ndarray,
    protocol: dict,
    params: dict[str, float],
    f_idx: int,
    b_budget: int,
    seed_tag: int,
    eval_path_prob: bool = True,
    s_mc_out: int = 32,
    group_labels_all: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate fixed D1 subset S_k under Gaussian, S3, T3, T5, or T5_Group4_VB."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    k_cnt = len(idx)
    n_held = c_held.shape[0]
    ch_t = c_held.T
    c_sub = c_all_anc[idx]
    r_sub = float(r_val) * np.eye(k_cnt, dtype=np.float64)
    r_held = float(r_val) * np.eye(n_held, dtype=np.float64)
    r_held_mean = float(r_val)
    obs_sub = obs_anc_spon[:, idx]

    rcfg = protocol["model"]["robust_params"]
    vb_iter = int(rcfg["vb_max_iter"])
    vb_tol = float(rcfg["vb_tol"])
    m_p = int(rcfg["rbpf_particles"])
    ess_ratio = float(rcfg["rbpf_ess_threshold_ratio"])
    n_es = int(protocol["model"]["probabilistic"]["energy_draws"])

    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    bmask = np.zeros(int(eval_iv[1]) - int(gap_iv[0]), dtype=bool)
    bmask[: int(gap_iv[1]) - int(gap_iv[0])] = True

    if k_cnt == c_all_anc.shape[0]:
        # Match P0-A exact RNG seeds when k == 38
        rbpf_seed_t3 = int(rcfg["rbpf_seed_t3"]) + 1000 * f_idx + b_budget
        rbpf_seed_t5 = int(rcfg["rbpf_seed_t5"]) + 1000 * f_idx + b_budget + 700
        mc_seed_t3 = int(rcfg["path_mc_seed_t3"]) + 1000 * f_idx + b_budget
        mc_seed_t5_vb = int(rcfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 600
        mc_seed_t5_rb = int(rcfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 700
    else:
        rbpf_seed_t3 = int(rcfg["rbpf_seed_t3"]) + 1000 * f_idx + b_budget + 100 * k_cnt + seed_tag
        rbpf_seed_t5 = int(rcfg["rbpf_seed_t5"]) + 1000 * f_idx + b_budget + 100 * k_cnt + seed_tag
        mc_seed_t3 = int(rcfg["path_mc_seed_t3"]) + 1000 * f_idx + b_budget + 100 * k_cnt + seed_tag
        mc_seed_t5_vb = int(rcfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 100 * k_cnt + seed_tag
        mc_seed_t5_rb = mc_seed_t5_vb

    g0 = int(gap_iv[0])
    g1 = int(eval_iv[1])
    use_global = regime in ("T5_VB", "T5_RBPF", "T5_Group4_VB")

    if regime == "T0":
        f_cont = rsm.run_gaussian_or_s3_filter(obs_sub, a_m, q_m, c_sub, r_sub, mode="T0")
        f_gap = rsm.run_gaussian_or_s3_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, mode="T0",
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
        )
    elif regime == "T1_online":
        s3_c = float(rcfg["t1_frozen_s3_cfg"]["c"])
        f_cont = rsm.run_gaussian_or_s3_filter(obs_sub, a_m, q_m, c_sub, r_sub, mode="T1", s3_c=s3_c)
        f_gap = rsm.run_gaussian_or_s3_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, mode="T1", s3_c=s3_c,
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
        )
    elif regime == "T3_VB":
        nu3 = float(params["nu_t3"])
        f_cont = rsm.run_vb_student_t_filter(obs_sub, a_m, q_m, c_sub, r_sub, mode="T3", nu=nu3, vb_max_iter=vb_iter, vb_tol=vb_tol)
        f_gap = rsm.run_vb_student_t_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, mode="T3", nu=nu3, vb_max_iter=vb_iter, vb_tol=vb_tol,
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
        )
    elif regime == "T3_RBPF":
        nu3 = float(params["nu_t3"])
        f_cont = rsm.run_rbpf_student_t_filter(
            obs_sub, a_m, q_m, c_sub, r_sub, mode="T3", nu=nu3, n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed_t3,
        )
        f_gap = rsm.run_rbpf_student_t_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, mode="T3", nu=nu3, n_particles=m_p, ess_ratio=ess_ratio,
            seed=rbpf_seed_t3 + 99, blackout_mask=bmask, particle_state_init=f_cont["save_states"][g0 - 1],
        )
    elif regime == "T5_VB":
        a0_5, nu5 = float(params["a0_t5"]), float(params["nu_t5"])
        f_cont = rt5m.run_t5_vb_filter(obs_sub, a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5, vb_max_iter=vb_iter, vb_tol=vb_tol)
        f_gap = rt5m.run_t5_vb_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5, vb_max_iter=vb_iter, vb_tol=vb_tol,
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
            a_init=float(f_cont["a_t"][g0 - 1]), b_init=float(f_cont["b_t"][g0 - 1]),
        )
    elif regime == "T5_RBPF":
        a0_5, nu5 = float(params["a0_t5"]), float(params["nu_t5"])
        f_cont = rt5m.run_t5_rbpf_filter(
            obs_sub, a_m, q_m, c_sub, r_sub, nu_obs=nu5, a0=a0_5, use_global_scale=True,
            n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed_t5, return_p_phys=False,
        )
        f_gap = rt5m.run_t5_rbpf_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, nu_obs=nu5, a0=a0_5, use_global_scale=True,
            n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed_t5 + 99, blackout_mask=bmask,
            particle_state_init=f_cont["save_states"][g0 - 1], return_p_phys=False,
        )
    elif regime == "T5_Group4_VB":
        if group_labels_all is None:
            raise ValueError("group_labels_all required for T5_Group4_VB")
        a0_5, nu5 = float(params["a0_t5"]), float(params["nu_t5"])
        sub_groups = np.asarray(group_labels_all[idx], dtype=np.int64)
        n_g = int(protocol["model"]["p0_b2_conditional"]["n_groups"])
        f_cont = run_t5_group_vb_filter(
            obs_sub, a_m, q_m, c_sub, r_val, sub_groups, a0=a0_5, nu_obs=nu5, n_groups=n_g,
            vb_max_iter=vb_iter, vb_tol=vb_tol,
        )
        f_gap = run_t5_group_vb_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_val, sub_groups, a0=a0_5, nu_obs=nu5, n_groups=n_g,
            vb_max_iter=vb_iter, vb_tol=vb_tol, blackout_mask=bmask,
            m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
            a_init=float(f_cont["a_t"][g0 - 1]), b_init=float(f_cont["b_t"][g0 - 1]),
        )
    else:
        raise ValueError(f"Unknown P0-B regime: {regime}")

    m_cont = f_cont["m"]
    p_cont = f_cont["p"]
    if use_global:
        s_var_cont = np.where(f_cont["a_t"] > 1.0, f_cont["b_t"] / np.maximum(f_cont["a_t"] - 1.0, 1e-9), f_cont["s_hat"])
        s_var_gap = np.where(f_gap["a_t"] > 1.0, f_gap["b_t"] / np.maximum(f_gap["a_t"] - 1.0, 1e-9), f_gap["s_hat"])
    else:
        s_var_cont = np.ones(obs_sub.shape[0], dtype=np.float64)
        s_var_gap = np.ones(len(bmask), dtype=np.float64)

    # 1. Online reconstruction on [420, 600)
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    recon_pred = mu_h[None, :] + m_cont[s0:s1] @ ch_t
    r_real_on = float(np.mean(np.square(st_held[s0:s1] - recon_pred)))
    p_spon_phys_mean = np.tensordot(s_var_cont[s0:s1], p_cont[s0:s1], axes=(0, 0)) / float(s1 - s0)
    r_bayes_on = float(np.trace(c_held @ p_spon_phys_mean @ ch_t) / float(n_held)) + float(np.mean(s_var_cont[s0:s1])) * r_held_mean
    delta_on = r_real_on - r_bayes_on

    # 2. 30s blackout [450, 480) -> recovery [480, 510)
    m_gap_ev = f_gap["m"][-ev_len:]
    p_gap_ev = f_gap["p"][-ev_len:]
    sv_gap_ev = s_var_gap[-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    err_gap = st_held[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred
    r_real_gap = float(np.mean(np.square(err_gap)))
    p_gap_phys_mean = np.tensordot(sv_gap_ev, p_gap_ev, axes=(0, 0)) / float(ev_len)
    r_bayes_gap = float(np.trace(c_held @ p_gap_phys_mean @ ch_t) / float(n_held)) + float(np.mean(sv_gap_ev)) * r_held_mean
    delta_gap = r_real_gap - r_bayes_gap
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    out: dict[str, float] = {
        "k_anchors": float(k_cnt),
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": delta_on,
        "online_recon_rmse": float(math.sqrt(max(r_real_on, 0.0))),
        "gap30_r_real": r_real_gap,
        "gap30_r_bayes": r_bayes_gap,
        "gap30_delta_mismatch": delta_gap,
        "gap30_post_gap_rmse": float(math.sqrt(max(r_real_gap, 0.0))),
        "gap30_j_sync": j_sync,
    }

    # 3. Multi-horizon forecasts h in {5, 10, 15}
    q_sym = 0.5 * (q_m + q_m.T)
    t_spon_len = obs_sub.shape[0]
    for h in h_list:
        hi = int(h)
        orig = zps.origins(spon_iv, t_spon_len, hi, stride)
        pred_h = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig, [hi])[hi]
        err_h = st_held[orig + hi] - pred_h
        r_real_h = float(np.mean(np.square(err_h)))
        a_h = np.linalg.matrix_power(a_m, hi)
        q_acc = np.zeros_like(q_sym)
        aj = np.eye(a_m.shape[0], dtype=np.float64)
        for _ in range(hi):
            q_acc += aj @ q_sym @ aj.T
            aj = aj @ a_m
        sv_orig = s_var_cont[orig]
        p_o_phys = np.tensordot(sv_orig, p_cont[orig], axes=(0, 0)) / float(len(orig))
        sv_mean = float(np.mean(sv_orig))
        p_ahead_phys = a_h @ p_o_phys @ a_h.T + sv_mean * q_acc
        r_bayes_h = float(np.trace(c_held @ p_ahead_phys @ ch_t) / float(n_held)) + sv_mean * r_held_mean
        out[f"spon_h{hi}_r_real"] = r_real_h
        out[f"spon_h{hi}_r_bayes"] = r_bayes_h
        out[f"spon_h{hi}_delta_mismatch"] = r_real_h - r_bayes_h
        out[f"spon_h{hi}_rmse"] = float(math.sqrt(max(r_real_h, 0.0)))

    # 4. Joint 15s spontaneous path NLL & Cov90/Cov95
    if eval_path_prob:
        orig_p = zps.origins(spon_iv, t_spon_len, ph, stride)
        pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
        nlls, cov90s, cov95s = [], [], []
        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
            p_o = p_cont[o_i]
            nrm = prob_normals[o_i]
            if regime in ("T0", "T1_online"):
                sig_init = zrhm.path_cov_init_block(ca_blocks, p_o, r_held, ph)
                sig_p = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
                nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, nrm[:2])
                sd_v = np.sqrt(np.maximum(np.diag(sig_p), 1e-18))
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= 1.959963984540054 * sd_v))
            elif regime in ("T3_VB", "T3_RBPF"):
                nu3 = float(params["nu_t3"])
                sig_init_0 = zrhm.path_cov_init_block(ca_blocks, p_o, np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q) + (sig_init_0 + sig_q).T)
                half_nu = 0.5 * nu3
                rng_mc = np.random.default_rng([mc_seed_t3, o_i, 3])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(int(s_mc_out), ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, _, c90_v = rsm._score_t3_path(err_seq, sig_lat, r_held, nu3, nrm, gam_mc, gam_es)
                l_lat = np.linalg.cholesky(0.5 * (sig_lat + sig_lat.T) + 1e-12 * np.eye(err_seq.size))
                inv_lam0 = np.clip(1.0 / np.maximum(gam_es[0], 1e-6), 1e-6, 1e6)
                r_d = np.tile(np.diag(r_held), ph)[None, :]
                dr_tmp = nrm[0] @ l_lat.T + nrm[2] * np.sqrt(np.repeat(inv_lam0, n_held, axis=1) * r_d)
                q95 = np.quantile(np.abs(np.concatenate([dr_tmp, -dr_tmp], axis=0)), 0.95, axis=0)
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= q95))
            else:
                nu5 = float(params["nu_t5"])
                mc_sd = mc_seed_t5_vb if regime in ("T5_VB", "T5_Group4_VB") else mc_seed_t5_rb
                sig_init_0 = zrhm.path_cov_init_block(ca_blocks, p_o, np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q) + (sig_init_0 + sig_q).T)
                half_nu = 0.5 * nu5
                rng_mc = np.random.default_rng([mc_sd, o_i, 5])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(int(s_mc_out), ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, _, c90_v, c95_v = rt5m._score_t5_path(
                    err_seq, sig_lat, r_held, float(f_cont["s_hat"][o_i]), 2.0 * float(f_cont["a_t"][o_i]),
                    nrm, gam_mc, gam_es, rng_mc,
                )
            nlls.append(nll_v)
            cov90s.append(c90_v)
            cov95s.append(c95_v)
        out["spon_joint_nll"] = float(np.mean(nlls))
        out["spon_cov90"] = float(np.mean(cov90s))
        out["spon_cov95"] = float(np.mean(cov95s))

    return out


# ---------------------------------------------------------------------------
# 3. Stage-A Reconstruction & Parallel Stage-B Worker Execution
# ---------------------------------------------------------------------------


def _fit_stage_a_fish(payload: dict) -> dict:
    """Reconstruct frozen 73-dim D1 model per fish/slice identically to z_observation_scaling_model."""
    from . import z_pool_gen3_c2_model as _c2m  # noqa: F401 - lazy import parity check

    t0 = time.time()
    f_idx = int(payload["f_idx"])
    name = str(payload["name"])
    st = payload["st"]
    donor_blks = payload["donor_blks"]
    donor_pairs = payload["donor_pairs"]
    c3_fish = payload["c3_fish"]
    obs_fish = payload["obs_fish"]
    t5_fish = payload["t5_fish"]
    protocol = payload["protocol"]
    n_anc = int(payload["n_anc"])
    n_held = int(payload["n_held"])
    n_tot = n_anc + n_held
    spon_iv = tuple(int(v) for v in protocol["clock"]["target_spontaneous_s"])
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(protocol["clock"]["origin_stride_s"])
    h_list = [int(h) for h in protocol["clock"]["horizons_s"]]

    model = protocol["model"]
    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    pop_ridge = float(model["pop_ridge"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    s1_folds = int(model["s1_cv"]["n_folds"])
    s1_cands = [v if isinstance(v, str) else float(v) for v in model["s1_cv"]["candidates"]]
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_pop = int(model["s1_cv"]["maxiter_pop"])
    maxiter_adapt = int(model["s1_cv"]["maxiter_adapt"])
    oof_inner_folds = int(model["mem_cv"]["oof_s1_inner_folds"])
    oof_s1_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]
    m_opt = model["moment_opt"]
    mom_lags = [int(v) for v in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))

    gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
    a_s0_pop = zsm.stabilize(zsm.fit_var1_col(donor_pairs, pop_ridge), cap)
    s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
    a_s1_pop, _ = scam.fit_s1_with_diagnostics(
        s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
    )
    q_s1_pop = zsm.reg_cov(np.vstack([dp[1] - dp[0] @ a_s1_pop.T for dp in donor_pairs]), q_shrink, q_ridge)
    res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
    pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

    st_spon = st[: int(spon_iv[1]) + 1]
    spon_orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
    prob_normals = {
        int(o_t): np.random.default_rng([int(model["probabilistic"]["crn_seed"]), f_idx, int(o_t)]).standard_normal(
            (4, int(model["probabilistic"]["energy_draws"]), ph * n_held)
        )
        for o_t in spon_orig_p
    }

    fitted_slices: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        sl = protocol["slices"][skey]
        b = int(sl["budget_s"])
        m_dim = int(sl["memory_dim"])
        st_pre = st[:b]
        mu_b = st_pre.mean(axis=0)
        mu_h = mu_b[n_anc:]
        zc_pre = st_pre - mu_b
        obs_anc_spon = st_spon[:, :n_anc] - mu_b[:n_anc]

        a_s1, _, _, oof_folds = c1m.build_strict_oof_s1_folds(
            st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
            q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands
        )
        gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
        gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

        c_all_anc = np.zeros((n_anc, n_tot + m_dim), dtype=float)
        c_all_anc[:, :n_anc] = np.eye(n_anc)
        c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
        c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

        _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
            "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
            mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
        )
        q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
            a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="free_block",
            lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]),
            maxiter=int(m_opt["spg_maxiter"]), tol=float(m_opt["spg_tol"]), nonmonotone_m=int(m_opt["nonmonotone_m"])
        )
        q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
            a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
            lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]),
            maxiter=int(m_opt["spg_maxiter"]), tol=float(m_opt["spg_tol"]), nonmonotone_m=int(m_opt["nonmonotone_m"]),
            q_warm_start=q_c1_opt,
        )

        r_d1 = float(c3_fish["slices"][skey]["arms"]["D1"]["r_mean"])
        task_order = [int(v) for v in obs_fish["slices"][skey]["orders"]["task_riccati_probe"]]
        t5_cv = t5_fish["slices"][skey]["cv"]
        params = {
            "nu_t3": float(t5_cv["T3"]["selected_param"]),
            "a0_t5": float(t5_cv["T5"]["selected_a0"]),
            "nu_t5": float(t5_cv["T5"]["selected_nu_obs"]),
        }
        fitted_slices[skey] = {
            "b": b,
            "mu_h": mu_h,
            "obs_anc_spon": obs_anc_spon,
            "a_c2": a_c2,
            "q_c2_opt": q_c2_opt,
            "c_all_anc": c_all_anc,
            "c_held_aug": c_held_aug,
            "r_d1": r_d1,
            "task_order": task_order,
            "params": params,
            "p02_task": obs_fish["slices"][skey]["task_riccati_probe"],
            "p0a_regs": {r: t5_fish["slices"][skey]["regimes"][r] for r in protocol["regimes"]},
        }

    return {
        "f_idx": f_idx,
        "name": name,
        "fit_elapsed_s": float(time.time() - t0),
        "st_held": st_spon[:, n_anc:],
        "prob_normals": prob_normals,
        "protocol": protocol,
        "n_anc": n_anc,
        "n_held": n_held,
        "fitted_slices": fitted_slices,
    }


def _eval_stage_b_fish(fitted: dict) -> dict:
    """Parallelizable Stage-B evaluation across k in {4,8,16,24,32,38} x 2 policies x 6 regimes."""
    t_eval = time.time()
    f_idx = int(fitted["f_idx"])
    name = str(fitted["name"])
    st_held = fitted["st_held"]
    prob_normals = fitted["prob_normals"]
    protocol = fitted["protocol"]
    n_anc = int(fitted["n_anc"])

    clock = protocol["clock"]
    os_cfg = protocol["model"]["obs_scaling"]
    rcfg = protocol["model"]["robust_params"]
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    h_list = [int(h) for h in clock["horizons_s"]]

    k_grid = [int(k) for k in os_cfg["k_grid"]]
    regimes = list(protocol["regimes"])
    n_rand_vb_gauss = int(os_cfg["random_reps_vb_gauss"])
    n_rand_rbpf = int(os_cfg["random_reps_rbpf"])
    rand_seed = int(os_cfg["random_seed"])
    rand_orders = [np.random.default_rng([rand_seed, f_idx, rep]).permutation(n_anc).tolist() for rep in range(n_rand_vb_gauss)]
    s_mc_sub = int(rcfg["path_mc_draws_sub"])
    s_mc_k38 = int(rcfg["path_mc_draws_k38"])

    fish_slices: dict[str, dict] = {}
    max_t0_p02 = 0.0
    max_k38_p0a = 0.0
    max_id_err = 0.0

    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        fs = fitted["fitted_slices"][skey]
        b = int(fs["b"])
        mu_h = fs["mu_h"]
        obs_anc_spon = fs["obs_anc_spon"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        c_all_anc = fs["c_all_anc"]
        c_held_aug = fs["c_held_aug"]
        r_d1 = float(fs["r_d1"])
        task_order = fs["task_order"]
        params = fs["params"]

        _, ca_blocks = zrhm.path_cov_components(a_c2, c_held_aug, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_c2_opt, ph)

        slice_out: dict[str, dict] = {pol: {reg: {} for reg in regimes} for pol in os_cfg["policies"]}
        ev38_by_reg: dict[str, dict[str, float]] = {}

        for reg in regimes:
            # Evaluate k=38 ONCE and share between random_nested and task_riccati_probe
            ev38 = _eval_subset_regime(
                reg, np.arange(n_anc, dtype=np.int64), st_held, mu_h, obs_anc_spon,
                a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, h_list, ph, stride,
                prob_normals, ca_blocks, sig_q, protocol, params, f_idx, b, seed_tag=0,
                eval_path_prob=True, s_mc_out=s_mc_k38,
            )
            ev38_by_reg[reg] = ev38
            p0a_ref = fs["p0a_regs"][reg]
            for mk_chk in ("online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_sync", "spon_joint_nll"):
                max_k38_p0a = max(max_k38_p0a, abs(float(ev38[mk_chk]) - float(p0a_ref[mk_chk])))

            if reg == "T0":
                p02_38 = fs["p02_task"]["38"]
                for mk_chk in ("online_r_real", "online_r_bayes", "gap30_r_real", "gap30_j_sync", "spon_h15_r_real", "spon_joint_nll"):
                    max_t0_p02 = max(max_t0_p02, abs(float(ev38[mk_chk]) - float(p02_38[mk_chk])))

            for k_cnt in k_grid:
                k_s = str(k_cnt)
                if k_cnt == n_anc:
                    ev_task = dict(ev38)
                    ev_rand = dict(ev38)
                else:
                    ev_task = _eval_subset_regime(
                        reg, np.asarray(task_order[:k_cnt], dtype=np.int64), st_held, mu_h, obs_anc_spon,
                        a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, h_list, ph, stride,
                        prob_normals, ca_blocks, sig_q, protocol, params, f_idx, b, seed_tag=1,
                        eval_path_prob=True, s_mc_out=s_mc_sub,
                    )
                    if reg == "T0":
                        p02_k = fs["p02_task"][k_s]
                        for mk_chk in ("online_r_real", "online_r_bayes", "gap30_r_real", "gap30_j_sync", "spon_h15_r_real", "spon_joint_nll"):
                            max_t0_p02 = max(max_t0_p02, abs(float(ev_task[mk_chk]) - float(p02_k[mk_chk])))

                    n_reps_use = n_rand_rbpf if "RBPF" in reg else n_rand_vb_gauss
                    rep_evs = []
                    for rep_i in range(n_reps_use):
                        sub_k_t3t5 = bool(os_cfg.get("random_nested_t3_t5_sub_k_path_prob", False))
                        do_prob = (reg in ("T0", "T1_online")) or (sub_k_t3t5 and rep_i == 0)
                        rep_ev = _eval_subset_regime(
                            reg, np.asarray(rand_orders[rep_i][:k_cnt], dtype=np.int64), st_held, mu_h, obs_anc_spon,
                            a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, h_list, ph, stride,
                            prob_normals, ca_blocks, sig_q, protocol, params, f_idx, b, seed_tag=10 + rep_i,
                            eval_path_prob=do_prob, s_mc_out=s_mc_sub,
                        )
                        rep_evs.append(rep_ev)
                    all_mks = sorted({mk for re in rep_evs for mk in re})
                    ev_rand = {
                        mk: float(np.mean([re[mk] for re in rep_evs if mk in re]))
                        for mk in all_mks
                    }

                for pol_key, ev_obj in (("task_riccati_probe", ev_task), ("random_nested", ev_rand)):
                    for tag in ("online", "gap30", "spon_h5", "spon_h10", "spon_h15"):
                        max_id_err = max(max_id_err, abs(ev_obj[f"{tag}_r_real"] - (ev_obj[f"{tag}_r_bayes"] + ev_obj[f"{tag}_delta_mismatch"])))
                    slice_out[pol_key][reg][k_s] = ev_obj

        fish_slices[skey] = slice_out
        del fs["obs_anc_spon"], fs["a_c2"], fs["q_c2_opt"], ca_blocks, sig_q
        gc.collect()

    return {
        "name": name,
        "elapsed_s": float(fitted["fit_elapsed_s"]) + float(time.time() - t_eval),
        "slices": fish_slices,
        "max_t0_p02": float(max_t0_p02),
        "max_k38_p0a": float(max_k38_p0a),
        "max_id_err": float(max_id_err),
    }


def _eval_p0_b2_fish(payload: dict) -> dict:
    """Evaluate conditional T5_Group4_VB across k in {16,24,32,38} on task_riccati_probe."""
    f_idx = int(payload["f_idx"])
    name = str(payload["name"])
    st_held = payload["st_held"]
    prob_normals = payload["prob_normals"]
    protocol = payload["protocol"]
    group_labels = payload["group_labels"]
    k_subgrid = [int(k) for k in protocol["model"]["p0_b2_conditional"]["k_grid"]]
    s_mc_sub = int(protocol["model"]["robust_params"]["path_mc_draws_sub"])
    clock = protocol["clock"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    h_list = [int(h) for h in clock["horizons_s"]]
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])

    out_slices: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        fs = payload["fitted_slices"][skey]
        b = int(fs["b"])
        mu_h = fs["mu_h"]
        obs_anc_spon = fs["obs_anc_spon"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        c_all_anc = fs["c_all_anc"]
        c_held_aug = fs["c_held_aug"]
        r_d1 = float(fs["r_d1"])
        task_order = fs["task_order"]
        params = fs["params"]
        _, ca_blocks = zrhm.path_cov_components(a_c2, c_held_aug, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_c2_opt, ph)

        out_slices[skey] = {}
        for k_cnt in k_subgrid:
            subset = np.arange(len(task_order), dtype=np.int64) if k_cnt == len(task_order) else np.asarray(task_order[:k_cnt], dtype=np.int64)
            out_slices[skey][str(k_cnt)] = _eval_subset_regime(
                "T5_Group4_VB", subset, st_held, mu_h, obs_anc_spon, a_c2, q_c2_opt,
                c_all_anc, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, h_list, ph, stride,
                prob_normals, ca_blocks, sig_q, protocol, params, f_idx, b, seed_tag=90,
                eval_path_prob=True, s_mc_out=s_mc_sub, group_labels_all=group_labels,
            )
    return {"name": name, "slices": out_slices}


# ---------------------------------------------------------------------------
# 4. Main Cohort Runner
# ---------------------------------------------------------------------------


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    parent_protocol: dict,
    c3_results: dict,
    obs_results: dict,
    t5_results: dict,
    cache_path: Path,
    admission: dict | None = None,
    max_fish: int | None = None,
    max_workers: int = 2,
) -> dict:
    """Run P0-B joint Robust x Observation-Scaling grid + strict conditional P0-B2."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    c3_rows = c3_results["analysis"]["rows"]
    obs_rows = obs_results["analysis"]["rows"]
    t5_rows = t5_results["analysis"]["rows"]

    clock = protocol["clock"]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)

    anchor_centroids = zosm.extract_anchor_centroids_from_atlas(cache_path, parent_protocol, protocol["panel"]["anchor_ids"])
    group_labels = build_spatial_quadrant_groups(anchor_centroids, n_groups=int(protocol["model"]["p0_b2_conditional"]["n_groups"]))

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish_all}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    del views
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    fitted_list: list[dict] = []
    for f_idx, name in enumerate(fish):
        pl = {
            "f_idx": f_idx,
            "name": name,
            "st": full_states[name],
            "donor_blks": [donor_centered[d] for d in fish_all if d != name],
            "donor_pairs": [donor_pairs[d] for d in fish_all if d != name],
            "c3_fish": c3_rows[name],
            "obs_fish": obs_rows[name],
            "t5_fish": t5_rows[name],
            "protocol": protocol,
            "n_anc": n_anc,
            "n_held": n_held,
        }
        fitted = _fit_stage_a_fish(pl)
        fitted_list.append(fitted)
        print(f"[Z-Robust-Obs Stage-A] {name} reconstructed in {fitted['fit_elapsed_s']:.1f}s", flush=True)
    del full_states, donor_centered, donor_pairs
    gc.collect()

    fish_outputs: dict[str, dict] = {}
    if int(max_workers) > 1 and len(fitted_list) > 1:
        n_w = min(int(max_workers), len(fitted_list))
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            fut_to_idx = {ex.submit(_eval_stage_b_fish, fd): idx for idx, fd in enumerate(fitted_list)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                out = fut.result()
                fish_outputs[out["name"]] = out
                print(
                    f"[Z-Robust-Obs Stage-B] {out['name']} done in {out['elapsed_s']:.1f}s "
                    f"(T0_P02={out['max_t0_p02']:.2e}, k38_P0A={out['max_k38_p0a']:.2e})",
                    flush=True,
                )
                # Keep light copy only if P0-B2 may need fitted_slices
                fitted_list[idx]["_done"] = True
        del fut_to_idx
    else:
        for fd in fitted_list:
            out = _eval_stage_b_fish(fd)
            fish_outputs[out["name"]] = out
            print(
                f"[Z-Robust-Obs Stage-B] {out['name']} done in {out['elapsed_s']:.1f}s "
                f"(T0_P02={out['max_t0_p02']:.2e}, k38_P0A={out['max_k38_p0a']:.2e})",
                flush=True,
            )

    rows = {name: {"slices": fish_outputs[name]["slices"]} for name in fish}
    max_t0_p02 = max(fish_outputs[n]["max_t0_p02"] for n in fish)
    max_k38_p0a = max(fish_outputs[n]["max_k38_p0a"] for n in fish)
    max_id_err = max(fish_outputs[n]["max_id_err"] for n in fish)

    # Summarize curves, k* minima, and C* saturation points
    os_cfg = protocol["model"]["obs_scaling"]
    k_grid = [int(k) for k in os_cfg["k_grid"]]
    policies = list(os_cfg["policies"])
    regimes = list(protocol["regimes"])
    sat_cfg = os_cfg["saturation_rule"]

    sample_ev = next(iter(rows.values()))["slices"]["primary_b180_m16"]["task_riccati_probe"]["T0"][str(k_grid[0])]
    metric_keys = sorted(sample_ev.keys())

    summary_slices: dict[str, dict] = {}
    saturation_c_star: dict[str, dict] = {}
    k_star_online: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        summary_slices[skey] = {}
        saturation_c_star[skey] = {}
        k_star_online[skey] = {}
        for pol in policies:
            summary_slices[skey][pol] = {}
            saturation_c_star[skey][pol] = {}
            k_star_online[skey][pol] = {}
            for reg in regimes:
                summary_slices[skey][pol][reg] = {}
                for k_cnt in k_grid:
                    k_s = str(k_cnt)
                    summary_slices[skey][pol][reg][k_s] = {
                        mk: {
                            "mean": float(np.mean([rows[f]["slices"][skey][pol][reg][k_s][mk] for f in fish])),
                            "median": float(np.median([rows[f]["slices"][skey][pol][reg][k_s][mk] for f in fish])),
                        }
                        for mk in metric_keys
                        if mk in rows[fish[0]]["slices"][skey][pol][reg][k_s]
                    }
                k_star_online[skey][pol][reg] = int(
                    min(k_grid, key=lambda kk: summary_slices[skey][pol][reg][str(kk)]["online_r_real"]["mean"])
                )
                # Build temporary compatible dict for zosm.eval_saturation_transitions
                compat_rows = {f: {"slices": {skey: {pol: rows[f]["slices"][skey][pol][reg]}}} for f in fish}
                saturation_c_star[skey][pol][reg] = {
                    mk: zosm.eval_saturation_transitions(compat_rows, skey, pol, mk, k_grid, sat_cfg)
                    for mk in ("online_r_real", "online_r_bayes", "gap30_r_real", "spon_h15_r_real")
                }

    # Check strict P0-B2 trigger on primary_b180_m16 task_riccati_probe
    pri_task = summary_slices["primary_b180_m16"]["task_riccati_probe"]
    t5vb_deg = pri_task["T5_VB"]["38"]["online_r_real"]["mean"] > pri_task["T5_VB"]["24"]["online_r_real"]["mean"]
    t5rb_deg = pri_task["T5_RBPF"]["38"]["online_r_real"]["mean"] > pri_task["T5_RBPF"]["24"]["online_r_real"]["mean"]
    p0_b2_triggered = bool(t5vb_deg and t5rb_deg)
    p0_b2_group4 = None

    if p0_b2_triggered:
        print("[Z-Robust-Obs P0-B2] Condition met (both T5_VB & T5_RBPF degrade k=24->38); launching T5_Group4_VB...", flush=True)
        b2_payloads = [{**fd, "group_labels": group_labels} for fd in fitted_list]
        del fitted_list
        gc.collect()
        b2_outputs = {}
        if int(max_workers) > 1 and len(b2_payloads) > 1:
            n_w = min(int(max_workers), len(b2_payloads))
            with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
                for out in ex.map(_eval_p0_b2_fish, b2_payloads):
                    b2_outputs[out["name"]] = out["slices"]
        else:
            for pl_b2 in b2_payloads:
                out = _eval_p0_b2_fish(pl_b2)
                b2_outputs[out["name"]] = out["slices"]
        del b2_payloads
        gc.collect()

        k_b2 = [int(k) for k in protocol["model"]["p0_b2_conditional"]["k_grid"]]
        b2_summary: dict[str, dict] = {}
        for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
            b2_summary[skey] = {}
            for k_cnt in k_b2:
                k_s = str(k_cnt)
                b2_summary[skey][k_s] = {
                    mk: {
                        "mean": float(np.mean([b2_outputs[f][skey][k_s][mk] for f in fish])),
                        "median": float(np.median([b2_outputs[f][skey][k_s][mk] for f in fish])),
                    }
                    for mk in metric_keys
                }
        p0_b2_group4 = {
            "group_labels": group_labels.tolist(),
            "group_sizes": [int(np.sum(group_labels == g)) for g in range(int(protocol["model"]["p0_b2_conditional"]["n_groups"]))],
            "summary_slices": b2_summary,
            "rows": b2_outputs,
        }
    else:
        del fitted_list
        gc.collect()

    return {
        "invariants": {
            "scored_fish": len(fish),
            "complete": len(fish) == 22,
            "max_t0_vs_p02_task_err": float(max_t0_p02),
            "max_k38_vs_p0a_err": float(max_k38_p0a),
            "max_real_eq_bayes_plus_mismatch_err": float(max_id_err),
        },
        "admission": admission,
        "p0_b2_triggered": p0_b2_triggered,
        "p0_b2_trigger_diagnostics": {
            "t5_vb_k24_online_r_real": float(pri_task["T5_VB"]["24"]["online_r_real"]["mean"]),
            "t5_vb_k38_online_r_real": float(pri_task["T5_VB"]["38"]["online_r_real"]["mean"]),
            "t5_rbpf_k24_online_r_real": float(pri_task["T5_RBPF"]["24"]["online_r_real"]["mean"]),
            "t5_rbpf_k38_online_r_real": float(pri_task["T5_RBPF"]["38"]["online_r_real"]["mean"]),
        },
        "summary_slices": summary_slices,
        "k_star_online": k_star_online,
        "saturation_c_star": saturation_c_star,
        "p0_b2_group4": p0_b2_group4,
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Verify G=1 equivalence to T5_VB, G=4 quadrant balance, and Bayes+mismatch exactness."""
    rng = np.random.default_rng(20261270)
    pts = rng.normal(size=(38, 3))
    g4 = build_spatial_quadrant_groups(pts, n_groups=4)
    sizes = [int(np.sum(g4 == g)) for g in range(4)]

    d, k = 6, 8
    a_m = 0.85 * np.eye(d)
    q_m = 0.2 * np.eye(d)
    c_obs = np.zeros((k, d))
    c_obs[:, :k] if k <= d else None
    c_obs = rng.normal(scale=0.35, size=(k, d))
    obs = rng.normal(size=(30, k))
    r_val = 0.05

    ref = rt5m.run_t5_vb_filter(obs, a_m, q_m, c_obs, r_val * np.eye(k), a0=5.0, nu_obs=3.0)
    g1 = run_t5_group_vb_filter(obs, a_m, q_m, c_obs, r_val, np.zeros(k, dtype=np.int64), a0=5.0, nu_obs=3.0, n_groups=1)
    g4_f = run_t5_group_vb_filter(obs, a_m, q_m, c_obs, r_val, g4[:k], a0=5.0, nu_obs=3.0, n_groups=4)

    n1 = rng.standard_normal((2, 4, 20))
    rng_same = np.random.default_rng([20261234, 0, 420])
    a4 = rng_same.standard_normal((4, 8, 20))
    a2 = np.random.default_rng([20261234, 0, 420]).standard_normal((2, 8, 20))
    del n1

    return {
        "g4_min_size": float(min(sizes)),
        "g4_max_size": float(max(sizes)),
        "g1_vs_t5_vb_m_err": float(np.max(np.abs(ref["m"] - g1["m"]))),
        "g1_vs_t5_vb_p_err": float(np.max(np.abs(ref["p"] - g1["p"]))),
        "g4_finite": 1.0 if np.all(np.isfinite(g4_f["m"])) and np.all(np.isfinite(g4_f["p"])) else 0.0,
        "prob_normals_prefix_err": float(np.max(np.abs(a4[:2] - a2))),
    }
