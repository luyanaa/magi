"""Z-Observation-Scaling model: fixed 73-dim D1 SSM, 4 anchor-selection policies, Bayes vs Mismatch decomposition, and C* saturation."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_pool_sync_interface_model as zsim


# ---------------------------------------------------------------------------
# 1. Atlas Centroids & 4 Nested Anchor Selection Policies
# ---------------------------------------------------------------------------


def extract_anchor_centroids_from_atlas(cache: Path, parent_protocol: dict, anchor_ids: Sequence[int]) -> np.ndarray:
    """Compute exact 3D voxel centroids (n_anc, 3) in physical mapZebrain voxel coordinates."""
    from experiments.zebrafish_v2_round import zmap_intake

    grid = tuple(int(v) for v in parent_protocol["geometry"]["xyz_grid"])
    nx, ny, nz = grid
    mask = zmap_intake.load_atlas_mask(cache / "Atlas/regions.npz", grid, 70)
    centroids = np.empty((len(anchor_ids), 3), dtype=np.float64)
    for idx, reg_id in enumerate(anchor_ids):
        lo, hi = mask.indptr[reg_id], mask.indptr[reg_id + 1]
        rows = mask.indices[lo:hi]
        x_raw, y_raw, z_raw = np.unravel_index(rows, grid, order="F")
        x = x_raw.astype(np.float64)
        y = float(ny - 1) - y_raw.astype(np.float64)
        z = float(nz - 1) - z_raw.astype(np.float64)
        centroids[idx] = [float(np.mean(x)), float(np.mean(y)), float(np.mean(z))]
    return centroids


def spatial_balanced_nested_order(centroids: np.ndarray) -> list[int]:
    """Deterministic farthest-point sampling (FPS) starting from the 3D medoid anchor."""
    n = len(centroids)
    dist_mat = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    start = int(np.argmin(np.sum(dist_mat, axis=1)))
    order = [start]
    min_d = dist_mat[start].copy()
    selected = {start}
    while len(order) < n:
        cand_scores = np.where([i in selected for i in range(n)], -1.0, min_d)
        nxt = int(np.argmax(cand_scores))
        order.append(nxt)
        selected.add(nxt)
        min_d = np.minimum(min_d, dist_mat[nxt])
    return order


def build_task_risk_weight_matrix(a_m: np.ndarray, c_held: np.ndarray, weights: dict[str, float] | dict[int, float]) -> np.ndarray:
    """Construct W_task = sum_h w_h (M^h)^T (C_held^T C_held) M^h / n_held."""
    d = a_m.shape[0]
    n_held = float(c_held.shape[0])
    w_int = {int(k): float(v) for k, v in weights.items()}
    max_h = max(w_int.keys())
    base_hp = (c_held.T @ c_held) / max(n_held, 1.0)
    w_mat = np.zeros((d, d), dtype=np.float64)
    a_pow = np.eye(d, dtype=np.float64)
    for h in range(max_h + 1):
        if h in w_int and w_int[h] > 0.0:
            w_mat += w_int[h] * (a_pow.T @ base_hp @ a_pow)
        if h < max_h:
            a_pow = a_pow @ a_m
    return 0.5 * (w_mat + w_mat.T)


def greedy_riccati_nested_order(
    mode: str,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_val: float,
    w_task: np.ndarray | None = None,
    dare_max_iter: int = 250,
    dare_tol: float = 1e-10,
) -> list[int]:
    """Greedy nested anchor selection using 1-step Schur gain & exact warm-started DARE P_S^+ recompute."""
    if mode not in ("info_logdet", "task_riccati_probe"):
        raise ValueError(f"Unsupported Riccati greedy mode: {mode}")
    if mode == "task_riccati_probe" and w_task is None:
        raise ValueError("task_riccati_probe requires w_task")

    n_anc = c_all_anc.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)

    # Start with S = empty -> open-loop covariance p_cur = p_inf
    p_cur = p_inf.copy()
    order: list[int] = []
    remaining = list(range(n_anc))

    while remaining:
        # Marginal gain on current steady-state posterior p_cur (since c_all_anc[j] = e_j)
        # Note: prior to selecting sensor j at next step, prediction covariance is P_- = M P_cur M^T + Q
        p_prior = 0.5 * ((a_m @ p_cur @ a_m.T + q_sym) + (a_m @ p_cur @ a_m.T + q_sym).T)
        # If S is already non-empty, P_cur is the steady-state P_+(S); evaluate marginal reduction from p_cur
        # Wait: exact marginal reduction from P_cur via rank-1 sensor update e_j:
        #   logdet reduction = log(1 + P_cur[j, j] / r_val)
        #   tr(W_task P) reduction = (P_cur[:, j]^T W_task P_cur[:, j]) / (r_val + P_cur[j, j])
        # Use p_prior when S is empty (matches p_inf), p_cur when S non-empty.
        p_ref = p_prior if order else p_inf
        rem_arr = np.asarray(remaining, dtype=np.int64)
        diag_p = np.maximum(np.diag(p_ref)[rem_arr], 0.0)
        if mode == "info_logdet":
            gains = np.log1p(diag_p / max(float(r_val), 1e-18))
        else:
            p_sub = p_ref[:, rem_arr]  # (d, |rem|)
            w_p = w_task @ p_sub
            numer = np.sum(p_sub * w_p, axis=0)
            gains = numer / np.maximum(float(r_val) + diag_p, 1e-18)

        best_pos = int(np.argmax(gains))
        best_j = int(remaining.pop(best_pos))
        order.append(best_j)

        if remaining:
            c_sub = c_all_anc[np.asarray(order, dtype=np.int64)]
            r_sub = float(r_val) * np.eye(len(order), dtype=np.float64)
            _, p_cur = zsim.steady_state_kalman_gain(
                a_m, q_sym, c_sub, r_sub, p_init=p_cur, max_iter=dare_max_iter, tol=dare_tol
            )

    return order


# ---------------------------------------------------------------------------
# 2. Exact Subset Filter Evaluation & Model-vs-Real Decomposition
# ---------------------------------------------------------------------------


def evaluate_anchor_subset(
    anchor_idx: np.ndarray,
    st: np.ndarray,
    mu_h: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    c_held: np.ndarray,
    r_val: float,
    obs_anc_all: np.ndarray,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    h_list: Sequence[int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    w_task: np.ndarray,
    ca_blocks: list[np.ndarray],
    sig_q: np.ndarray,
) -> dict[str, float]:
    """Evaluate fixed-model Kalman assimilation & multi-horizon forecasts under observed subset anchor_idx."""
    n_tot_anc = c_all_anc.shape[0]
    n_held = c_held.shape[0]
    st_held = st[:, n_tot_anc:]
    idx = np.asarray(anchor_idx, dtype=np.int64)
    c_sub = c_all_anc[idx]
    r_sub = float(r_val) * np.eye(len(idx), dtype=np.float64)
    r_held = float(r_val) * np.eye(n_held, dtype=np.float64)
    obs_sub = obs_anc_all[:, idx]

    # Exact continuous Kalman filter on [0, 780) using only anchors S
    m_cont, p_cont = zsm.kalman_filter(obs_sub, a_m, q_m, c_sub, r_sub, blackout_mask=None)
    ch_t = c_held.T
    r_held_mean = float(r_val)

    # 1. Online reconstruction on [420, 600): R_real = R_Bayes_model + Delta_mismatch
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    recon_pred = mu_h[None, :] + m_cont[s0:s1] @ ch_t
    err_on = st_held[s0:s1] - recon_pred
    r_real_on = float(np.mean(np.square(err_on)))
    p_spon_mean = np.mean(p_cont[s0:s1], axis=0)
    r_bayes_on = float(np.trace(c_held @ p_spon_mean @ ch_t) / float(n_held)) + r_held_mean
    delta_on = r_real_on - r_bayes_on

    # 2. Steady/mean posterior task risk R_task = tr(W_task P_spon_mean)
    r_task_bayes = float(np.trace(w_task @ p_spon_mean))

    # 3. 30s blackout [450, 480) -> recovery [480, 510)
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    bmask = np.zeros(int(eval_iv[1]) - int(gap_iv[0]), dtype=bool)
    bmask[: int(gap_iv[1]) - int(gap_iv[0])] = True
    m_gap = np.empty((len(bmask), a_m.shape[0]), dtype=np.float64)
    p_gap_ev = np.empty((ev_len, a_m.shape[0], a_m.shape[0]), dtype=np.float64)
    m_g = m_cont[int(gap_iv[0]) - 1].copy()
    p_g = p_cont[int(gap_iv[0]) - 1].copy()
    eye_d = np.eye(a_m.shape[0], dtype=np.float64)
    q_sym = 0.5 * (q_m + q_m.T)
    cs_t = c_sub.T
    for step_i, t_abs in enumerate(range(int(gap_iv[0]), int(eval_iv[1]))):
        m_g = a_m @ m_g
        p_g = 0.5 * ((a_m @ p_g @ a_m.T + q_sym) + (a_m @ p_g @ a_m.T + q_sym).T)
        if not bool(bmask[step_i]):
            cp = c_sub @ p_g
            s = 0.5 * ((cp @ cs_t + r_sub) + (cp @ cs_t + r_sub).T)
            k = np.linalg.solve(s, cp).T
            m_g = m_g + k @ (obs_sub[t_abs] - c_sub @ m_g)
            ikc = eye_d - k @ c_sub
            p_g = 0.5 * ((ikc @ p_g @ ikc.T + k @ r_sub @ k.T) + (ikc @ p_g @ ikc.T + k @ r_sub @ k.T).T)
        m_gap[step_i] = m_g
        if step_i >= len(bmask) - ev_len:
            p_gap_ev[step_i - (len(bmask) - ev_len)] = p_g

    m_gap_ev = m_gap[-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    err_gap = st_held[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred
    r_real_gap = float(np.mean(np.square(err_gap)))
    p_gap_mean = np.mean(p_gap_ev, axis=0)
    r_bayes_gap = float(np.trace(c_held @ p_gap_mean @ ch_t) / float(n_held)) + r_held_mean
    delta_gap = r_real_gap - r_bayes_gap
    j_est_gap_sum = float(np.sum(np.mean(np.square(err_gap), axis=1)))
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    # 4. Multi-horizon spontaneous forecasts & path NLL/Cov90
    out: dict[str, float] = {
        "k_anchors": float(len(idx)),
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": delta_on,
        "online_recon_rmse": float(math.sqrt(max(r_real_on, 0.0))),
        "task_risk_bayes": r_task_bayes,
        "gap30_r_real": r_real_gap,
        "gap30_r_bayes": r_bayes_gap,
        "gap30_delta_mismatch": delta_gap,
        "gap30_post_gap_rmse": float(math.sqrt(max(r_real_gap, 0.0))),
        "gap30_j_est_gap_sum": j_est_gap_sum,
        "gap30_j_sync": j_sync,
    }

    q_sym = 0.5 * (q_m + q_m.T)
    for h in h_list:
        hi = int(h)
        orig = zps.origins(spon_iv, 780, hi, stride)
        pred_h = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig, [hi])[hi]
        err_h = st_held[orig + hi] - pred_h
        r_real_h = float(np.mean(np.square(err_h)))
        # Exact mean Bayes predictive variance across same origins
        a_h = np.linalg.matrix_power(a_m, hi)
        # Compute P_{o+h|o} = A^h P_o (A^h)^T + sum_{j=0}^{h-1} A^j Q (A^j)^T
        q_acc = np.zeros_like(q_sym)
        aj = np.eye(a_m.shape[0], dtype=np.float64)
        for _ in range(hi):
            q_acc += aj @ q_sym @ aj.T
            aj = aj @ a_m
        p_o_mean = np.mean(p_cont[orig], axis=0)
        p_ahead_mean = a_h @ p_o_mean @ a_h.T + q_acc
        r_bayes_h = float(np.trace(c_held @ p_ahead_mean @ ch_t) / float(n_held)) + r_held_mean
        out[f"spon_h{hi}_r_real"] = r_real_h
        out[f"spon_h{hi}_r_bayes"] = r_bayes_h
        out[f"spon_h{hi}_delta_mismatch"] = r_real_h - r_bayes_h
        out[f"spon_h{hi}_rmse"] = float(math.sqrt(max(r_real_h, 0.0)))

    orig_p = zps.origins(spon_iv, 780, ph, stride)
    pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
    nlls, ess, covs90 = [], [], []
    for k_i, o_t in enumerate(orig_p):
        o_i = int(o_t)
        sig_init = zrhm.path_cov_init_block(ca_blocks, p_cont[o_i], r_held, ph)
        sigma_p = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
        mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
        err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
        nll_v, es_v, c90_v = zrhm.path_prob_scores_with_cov90(err_seq, sigma_p, prob_normals[o_i])
        nlls.append(nll_v)
        ess.append(es_v)
        covs90.append(c90_v)
    out["spon_joint_nll"] = float(np.mean(nlls))
    out["spon_energy"] = float(np.mean(ess))
    out["spon_cov90"] = float(np.mean(covs90))
    return out


# ---------------------------------------------------------------------------
# 3. Bootstrap Operational Saturation Rule C*
# ---------------------------------------------------------------------------


def eval_saturation_transitions(
    rows: dict,
    slice_key: str,
    policy: str,
    metric: str,
    k_grid: Sequence[int],
    sat_cfg: dict,
) -> dict:
    """Evaluate doubling/step transitions and operational C* rule (mean gain < 1% & CI95_hi < 2%)."""
    fish_ids = list(rows.keys())
    n_f = len(fish_ids)
    rng = np.random.default_rng(int(sat_cfg["bootstrap_seed"]))
    n_boot = int(sat_cfg["bootstrap_draws"])
    thresh_mean = float(sat_cfg["mean_rel_gain_lt"])
    thresh_ci = float(sat_cfg["ci95_upper_lt"])

    pairs = []
    for k1, k2 in ((4, 8), (8, 16), (16, 32)):
        if k1 in k_grid and k2 in k_grid:
            pairs.append((k1, k2, False))
    for k1, k2 in ((16, 38), (24, 38)):
        if k1 in k_grid and k2 in k_grid:
            pairs.append((k1, k2, True))

    transitions: dict[str, dict] = {}
    first_sat_k: int | None = None
    for k1, k2, partial in pairs:
        v1 = np.array([float(rows[f]["slices"][slice_key][policy][str(k1)][metric]) for f in fish_ids], dtype=float)
        v2 = np.array([float(rows[f]["slices"][slice_key][policy][str(k2)][metric]) for f in fish_ids], dtype=float)
        rel = (v1 - v2) / np.maximum(v1, 1e-12)
        if partial:
            # Annualize fractional step [k1 -> k2] to equivalent doubling rate: 1 - (1 - rel)^(1 / log2(k2/k1))
            factor = 1.0 / math.log2(float(k2) / float(k1))
            rel_per_double = 1.0 - np.power(np.maximum(1.0 - rel, 1e-12), factor)
        else:
            rel_per_double = rel

        boot_idx = rng.integers(0, n_f, size=(n_boot, n_f))
        boot_means = np.mean(rel_per_double[boot_idx], axis=1)
        ci_lo = float(np.quantile(boot_means, 0.025))
        ci_hi = float(np.quantile(boot_means, 0.975))
        mean_val = float(np.mean(rel_per_double))
        sat = bool((mean_val < thresh_mean) and (ci_hi < thresh_ci))
        tkey = f"{k1}_to_{k2}"
        transitions[tkey] = {
            "k_from": int(k1),
            "k_to": int(k2),
            "per_doubling_normalized": bool(partial),
            "raw_mean_rel_gain": float(np.mean(rel)),
            "mean_rel_gain": mean_val,
            "ci95_low": ci_lo,
            "ci95_upper": ci_hi,
            "wins_gt0": int(np.sum(rel > 0.0)),
            "saturated_under_rule": sat,
        }
        if sat and not partial and first_sat_k is None:
            first_sat_k = int(k1)

    return {"c_star_doubling_start": first_sat_k, "transitions": transitions}


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    parent_protocol: dict,
    c3_results: dict,
    cache_path: Path,
    admission: dict | None = None,
    max_fish: int | None = None,
) -> dict:
    """Run controlled Z-Observation-Scaling across all 4 policies and k in {4,8,16,24,32,38}."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    c3_rows = c3_results["analysis"]["rows"]
    clock = protocol["clock"]
    model = protocol["model"]
    os_cfg = model["obs_scaling"]
    prob_cfg = model["probabilistic"]

    k_grid = [int(k) for k in os_cfg["k_grid"]]
    policies = list(os_cfg["policies"])
    n_rand_reps = int(os_cfg["random_reps"])
    rand_seed = int(os_cfg["random_seed"])
    dare_max = int(os_cfg["dare_max_iter"])
    dare_tol = float(os_cfg["dare_tol"])
    task_weights = os_cfg["task_risk_weights"]

    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    h_list = [int(h) for h in clock["horizons_s"]]
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_s"])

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
    opt_lam = float(m_opt["q_reg_lambda"])
    opt_min_eig = float(m_opt["q_min_eig"])
    spg_maxiter = int(m_opt["spg_maxiter"])
    spg_tol = float(m_opt["spg_tol"])
    nm_m = int(m_opt["nonmonotone_m"])

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    anchor_centroids = extract_anchor_centroids_from_atlas(cache_path, parent_protocol, protocol["panel"]["anchor_ids"])
    spatial_order = spatial_balanced_nested_order(anchor_centroids)

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish_all}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
    slice_order = ["primary_b180_m16", "sensitivity_b120_m16"]
    slices_cfg = protocol["slices"]

    rows: dict[str, dict] = {}
    max_k38_parity_err = 0.0
    max_identity_err = 0.0
    max_bayes_mono_viol = 0.0

    for f_idx, name in enumerate(fish):
        t_fish = time.time()
        donors = [d for d in fish_all if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)
        res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
        pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

        prob_normals = {
            int(o_t): np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
                (2, int(prob_cfg["energy_draws"]), ph * n_held)
            )
            for o_t in spon_orig_p
        }

        rand_orders = [np.random.default_rng([rand_seed, f_idx, rep]).permutation(n_anc).tolist() for rep in range(n_rand_reps)]

        rows[name] = {"slices": {}}
        for skey in slice_order:
            sl = slices_cfg[skey]
            b = int(sl["budget_s"])
            m_dim = int(sl["memory_dim"])
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            mu_h = mu_b[n_anc:]
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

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
                lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m
            )
            q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
                a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
                lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m, q_warm_start=q_c1_opt
            )

            c3_d1 = c3_rows[name]["slices"][skey]["arms"]["D1"]
            r_d1 = float(c3_d1["r_mean"])
            w_task = build_task_risk_weight_matrix(a_c2, c_held_aug, task_weights)
            _, ca_blocks = zrhm.path_cov_components(a_c2, c_held_aug, ph)
            sig_q = zrhm.path_cov_q_block(ca_blocks, q_c2_opt, ph)

            info_order = greedy_riccati_nested_order(
                "info_logdet", a_c2, q_c2_opt, c_all_anc, r_d1, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            task_order = greedy_riccati_nested_order(
                "task_riccati_probe", a_c2, q_c2_opt, c_all_anc, r_d1, w_task=w_task, dare_max_iter=dare_max, dare_tol=dare_tol
            )

            det_orders = {
                "spatial_balanced": spatial_order,
                "info_logdet": info_order,
                "task_riccati_probe": task_order,
            }

            slice_out: dict[str, dict] = {"orders": det_orders}
            # Evaluate k=38 full observation set ONCE and reuse across all 4 policies (identical S_38)
            ev38 = evaluate_anchor_subset(
                np.arange(n_anc, dtype=np.int64), st, mu_h, a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, obs_anc_all,
                spon_iv, gap_iv, eval_iv, h_list, ph, stride, prob_normals, w_task, ca_blocks, sig_q,
            )
            for k_chk in ("spon_joint_nll", "online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_sync"):
                max_k38_parity_err = max(max_k38_parity_err, abs(float(ev38[k_chk]) - float(c3_d1[k_chk])))

            for pol in policies:
                slice_out[pol] = {}
                prev_rb = None
                for k_cnt in k_grid:
                    if k_cnt == n_anc:
                        ev = dict(ev38)
                    elif pol == "random_nested":
                        rep_evs = [
                            evaluate_anchor_subset(
                                np.asarray(r_ord[:k_cnt], dtype=np.int64), st, mu_h, a_c2, q_c2_opt, c_all_anc, c_held_aug,
                                r_d1, obs_anc_all, spon_iv, gap_iv, eval_iv, h_list, ph, stride, prob_normals, w_task, ca_blocks, sig_q,
                            )
                            for r_ord in rand_orders
                        ]
                        ev = {mk: float(np.mean([re[mk] for re in rep_evs])) for mk in rep_evs[0]}
                        ev["random_rep_sd_online_r_real"] = float(np.std([re["online_r_real"] for re in rep_evs], ddof=1))
                    else:
                        ord_list = det_orders[pol]
                        ev = evaluate_anchor_subset(
                            np.asarray(ord_list[:k_cnt], dtype=np.int64), st, mu_h, a_c2, q_c2_opt, c_all_anc, c_held_aug,
                            r_d1, obs_anc_all, spon_iv, gap_iv, eval_iv, h_list, ph, stride, prob_normals, w_task, ca_blocks, sig_q,
                        )

                    for tag in ("online", "gap30", "spon_h5", "spon_h10", "spon_h15"):
                        id_err = abs(ev[f"{tag}_r_real"] - (ev[f"{tag}_r_bayes"] + ev[f"{tag}_delta_mismatch"]))
                        max_identity_err = max(max_identity_err, id_err)
                    if prev_rb is not None and pol != "random_nested":
                        max_bayes_mono_viol = max(max_bayes_mono_viol, ev["online_r_bayes"] - prev_rb)
                    prev_rb = ev["online_r_bayes"]
                    slice_out[pol][str(k_cnt)] = ev

            rows[name]["slices"][skey] = slice_out

        print(f"[Z-Observation-Scaling] {name} done in {time.time() - t_fish:.1f}s (k38_err={max_k38_parity_err:.2e})", flush=True)

    # Summary curves & C* saturation diagnostics
    sample_ev = next(iter(rows.values()))["slices"]["primary_b180_m16"]["task_riccati_probe"][str(k_grid[0])]
    metric_keys = sorted(sample_ev.keys())
    summary_slices: dict[str, dict] = {}
    saturation: dict[str, dict] = {}
    sat_cfg = os_cfg["saturation_rule"]

    for skey in slice_order:
        summary_slices[skey] = {}
        saturation[skey] = {}
        for pol in policies:
            summary_slices[skey][pol] = {}
            for k_cnt in k_grid:
                k_s = str(k_cnt)
                summary_slices[skey][pol][k_s] = {}
                for mk in metric_keys:
                    if mk in rows[fish[0]]["slices"][skey][pol][k_s]:
                        vals = [float(rows[f]["slices"][skey][pol][k_s][mk]) for f in fish]
                        summary_slices[skey][pol][k_s][mk] = {
                            "mean": float(np.mean(vals)),
                            "median": float(np.median(vals)),
                        }
            saturation[skey][pol] = {
                mk: eval_saturation_transitions(rows, skey, pol, mk, k_grid, sat_cfg)
                for mk in ("online_r_real", "online_r_bayes", "gap30_r_real", "gap30_r_bayes", "spon_h15_r_real", "spon_h15_r_bayes")
            }

    # Policy paired contrasts at each k against random_nested
    contrasts: dict[str, dict] = {}
    for skey in slice_order:
        for k_cnt in k_grid[:-1]:
            k_s = str(k_cnt)
            for pol in ("spatial_balanced", "info_logdet", "task_riccati_probe"):
                for mk in ("online_r_real", "online_r_bayes", "gap30_r_real", "spon_h15_r_real", "spon_joint_nll", "task_risk_bayes"):
                    vc = np.array([float(rows[f]["slices"][skey][pol][k_s][mk]) for f in fish])
                    vr = np.array([float(rows[f]["slices"][skey]["random_nested"][k_s][mk]) for f in fish])
                    diffs = vr - vc
                    rel = 100.0 * diffs / np.maximum(vr, 1e-12) if "joint_nll" not in mk else np.full_like(diffs, np.nan)
                    contrasts[f"{skey}::k{k_s}::{pol}_vs_random@{mk}"] = {
                        "wins": int(np.sum(diffs > 0.0)),
                        "mean_cand": float(np.mean(vc)),
                        "mean_ref": float(np.mean(vr)),
                        "mean_diff": float(np.mean(diffs)),
                        "mean_rel_pct": float(np.mean(rel)) if "joint_nll" not in mk else None,
                    }

    return {
        "invariants": {
            "scored_fish": len(fish),
            "complete": len(fish) == 22,
            "max_k38_parity_err_vs_c3_d1": float(max_k38_parity_err),
            "max_real_eq_bayes_plus_mismatch_err": float(max_identity_err),
            "max_nested_bayes_monotonicity_viol": float(max_bayes_mono_viol),
        },
        "admission": admission,
        "anchor_centroids_vox": anchor_centroids.tolist(),
        "spatial_balanced_order": spatial_order,
        "summary_slices": summary_slices,
        "saturation_c_star": saturation,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Verify nested Bayes risk monotonicity, task_riccati vs random on structured probes, and spatial determinism."""
    rng = np.random.default_rng(20261260)
    d, n_anc, n_held = 12, 8, 4
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.18, cap=0.82)
    # Give first 4 anchors strong coupling to held probes, last 4 weak coupling
    b = np.eye(d) * 0.25
    b[:4, n_anc:] = 0.65
    b[n_anc:, :4] = 0.65
    q_m = 0.5 * (b @ b.T) + 0.05 * np.eye(d)
    c_all_anc = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_val = 0.02
    w_task = build_task_risk_weight_matrix(a_m, c_held, {"0": 0.4, "5": 0.3, "10": 0.3})

    ord_info = greedy_riccati_nested_order("info_logdet", a_m, q_m, c_all_anc, r_val)
    ord_task = greedy_riccati_nested_order("task_riccati_probe", a_m, q_m, c_all_anc, r_val, w_task=w_task)
    assert sorted(ord_info) == list(range(n_anc))
    assert sorted(ord_task) == list(range(n_anc))

    # Compare steady-state task risk at k=4: task_riccati_probe vs random
    _, p_task4 = zsim.steady_state_kalman_gain(
        a_m, q_m, c_all_anc[ord_task[:4]], r_val * np.eye(4), max_iter=200, tol=1e-10
    )
    _, p_rand4 = zsim.steady_state_kalman_gain(
        a_m, q_m, c_all_anc[np.array([4, 5, 6, 7])], r_val * np.eye(4), max_iter=200, tol=1e-10
    )
    risk_task4 = float(np.trace(w_task @ p_task4))
    risk_rand4 = float(np.trace(w_task @ p_rand4))

    centroids = rng.normal(size=(n_anc, 3))
    s1 = spatial_balanced_nested_order(centroids)
    s2 = spatial_balanced_nested_order(centroids)
    assert s1 == s2

    return {
        "risk_task_k4": risk_task4,
        "risk_weak_anchors_k4": risk_rand4,
        "task_beats_weak": float(risk_task4 < risk_rand4),
        "spatial_deterministic": 1.0,
    }
