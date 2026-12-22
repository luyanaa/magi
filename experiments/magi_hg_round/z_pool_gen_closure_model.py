"""Sealed Z-Pool-Gen-Closure model: Gen0 realizability audit, Gen1 G0-G3, and Gen2 multi-lag G4 moment matching."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_pool_filtercv_hybrid_model as zfhm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


def empirical_autocov(blocks: Sequence[np.ndarray], lags: Sequence[int]) -> dict[int, np.ndarray]:
    """Biased PSD-consistent sample autocovariance Gamma(k) = sum_t z_{t+k} z_t^T / N_total."""
    total_n = float(sum(blk.shape[0] for blk in blocks))
    dim = blocks[0].shape[1]
    out: dict[int, np.ndarray] = {}
    for lag in lags:
        k = int(lag)
        acc = np.zeros((dim, dim), dtype=float)
        for blk in blocks:
            if blk.shape[0] > k:
                if k == 0:
                    acc += blk.T @ blk
                else:
                    acc += blk[k:].T @ blk[:-k]
        g_k = acc / max(total_n, 1.0)
        if k == 0:
            g_k = 0.5 * (g_k + g_k.T)
        out[k] = g_k
    return out


def project_psd(mat: np.ndarray, min_eig: float = 1e-5) -> np.ndarray:
    """Euclidean projection onto the cone of symmetric matrices with eigenvalues >= min_eig."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    clamped = np.maximum(vals, float(min_eig))
    out = (vecs * clamped[None, :]) @ vecs.T
    return 0.5 * (out + out.T)


def gen0_diagnostics(
    a: np.ndarray,
    q_ref: np.ndarray,
    gamma_target: dict[int, np.ndarray],
    residual_blocks: Sequence[np.ndarray],
    transient_max_h: int = 30,
    res_lags: Sequence[int] = (1, 2, 3, 5, 10),
) -> dict:
    """Audit generation realizability D = P_* - A P_* A^T, transient growth, colored residuals, & Yule-Walker conflict."""
    p_star = gamma_target[0]
    gamma_1 = gamma_target[1]
    d_mat = 0.5 * ((p_star - a @ p_star @ a.T) + (p_star - a @ p_star @ a.T).T)
    eigs = np.linalg.eigvalsh(d_mat)
    neg_eigs = eigs[eigs < 0.0]
    abs_tot = float(np.sum(np.abs(eigs))) + 1e-12
    sq_tot = float(np.sum(np.square(eigs))) + 1e-12

    # Finite-horizon transient amplification max_{1<=h<=30} ||A^h||_2
    a_pow = np.eye(a.shape[0], dtype=float)
    svs: list[float] = []
    for _ in range(1, int(transient_max_h) + 1):
        a_pow = a_pow @ a
        svs.append(float(np.linalg.norm(a_pow, ord=2)))
    max_sv_idx = int(np.argmax(svs)) + 1

    # Residual autocorrelation spectrum
    res_acov = empirical_autocov(residual_blocks, [0, *[int(k) for k in res_lags]])
    res_norm0 = float(np.linalg.norm(res_acov[0], ord="fro")) + 1e-12
    res_ratios = {str(int(k)): float(np.linalg.norm(res_acov[int(k)], ord="fro") / res_norm0) for k in res_lags}

    # Yule-Walker conflict ||A P_* - Gamma_*(1)||_F / ||Gamma_*(1)||_F
    yw_rel = float(np.linalg.norm(a @ p_star - gamma_1, ord="fro") / (np.linalg.norm(gamma_1, ord="fro") + 1e-12))

    # Stationary cov discrepancy under q_ref
    p_inf = solve_discrete_lyapunov(a, 0.5 * (q_ref + q_ref.T))
    p_inf = 0.5 * (p_inf + p_inf.T)
    stat_rel = float(np.linalg.norm(p_inf - p_star, ord="fro") / (np.linalg.norm(p_star, ord="fro") + 1e-12))

    return {
        "d_min_eig": float(eigs[0]),
        "d_neg_count": int(len(neg_eigs)),
        "d_neg_abs_energy_ratio": float(np.sum(np.abs(neg_eigs)) / abs_tot),
        "d_neg_sq_energy_ratio": float(np.sum(np.square(neg_eigs)) / sq_tot),
        "rho_a": float(zsm.spectral_radius(a)),
        "max_singular_val_h30": float(svs[max_sv_idx - 1]),
        "argmax_singular_val_h": max_sv_idx,
        "res_autocorr_frob_ratios": res_ratios,
        "yule_walker_rel_err": yw_rel,
        "stationary_cov_rel_err": stat_rel,
    }


def _build_lag_weights(lags: Sequence[int], w0: float = 0.5) -> dict[int, float]:
    lags_int = sorted(int(k) for k in lags)
    if lags_int == [0]:
        return {0: 1.0}
    nz = [k for k in lags_int if k > 0]
    inv_sum = sum(1.0 / float(k) for k in nz)
    weights = {0: float(w0)}
    rem = 1.0 - float(w0)
    for k in nz:
        weights[k] = rem * (1.0 / float(k)) / inv_sum
    return weights


def lyapunov_moment_obj_and_grad(
    q: np.ndarray,
    a: np.ndarray,
    a_pows: dict[int, np.ndarray],
    gammas: dict[int, np.ndarray],
    weights: dict[int, float],
    q0: np.ndarray,
    lam: float,
) -> tuple[float, np.ndarray]:
    """Exact objective & adjoint Lyapunov gradient for sum_k w_k ||A^k P(Q) - Gamma_k||_F^2 + lam ||Q - Q0||_F^2."""
    q_sym = 0.5 * (q + q.T)
    p = solve_discrete_lyapunov(a, q_sym)
    p = 0.5 * (p + p.T)

    obj = 0.0
    m_p = np.zeros_like(p)
    for k, wk in weights.items():
        ak = a_pows[k]
        err = ak @ p - gammas[k]
        obj += float(wk) * float(np.sum(np.square(err)))
        term = ak.T @ err
        m_p += float(wk) * (term + term.T)

    if lam > 0.0:
        dq = q_sym - q0
        obj += float(lam) * float(np.sum(np.square(dq)))

    lam_adj = solve_discrete_lyapunov(a.T, m_p)
    grad = 0.5 * (lam_adj + lam_adj.T)
    if lam > 0.0:
        grad = grad + 2.0 * float(lam) * (q_sym - q0)
    return float(obj), 0.5 * (grad + grad.T)


def solve_lyapunov_moment_q(
    a: np.ndarray,
    gammas: dict[int, np.ndarray],
    weights: dict[int, float],
    q0: np.ndarray,
    lam: float = 1e-3,
    min_eig: float = 1e-5,
    maxiter: int = 80,
    tol: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """Solve convex PSD Lyapunov moment-matching problem via Barzilai-Borwein SPG."""
    max_k = max(weights)
    a_pows = {0: np.eye(a.shape[0], dtype=float)}
    for k in range(1, max_k + 1):
        a_pows[k] = a_pows[k - 1] @ a

    p0 = gammas[0]
    q_init = project_psd(p0 - a @ p0 @ a.T, min_eig=min_eig)
    q_curr = q_init.copy()
    obj_curr, grad_curr = lyapunov_moment_obj_and_grad(q_curr, a, a_pows, gammas, weights, q0, lam)
    obj_init = obj_curr

    alpha = 1.0
    converged = False
    n_iter = 0
    kkt_res = float("inf")

    for it in range(1, int(maxiter) + 1):
        n_iter = it
        q_kkt = project_psd(q_curr - grad_curr, min_eig=min_eig)
        kkt_res = float(np.linalg.norm(q_kkt - q_curr, ord="fro") / (np.linalg.norm(q_curr, ord="fro") + 1e-12))
        if kkt_res <= tol:
            converged = True
            break

        q_trial = project_psd(q_curr - alpha * grad_curr, min_eig=min_eig)
        d = q_trial - q_curr
        g_dot_d = float(np.sum(grad_curr * d))
        if g_dot_d >= -1e-18:
            converged = True
            break

        tau = 1.0
        accepted = False
        q_next = q_curr
        obj_next = obj_curr
        for _ in range(12):
            cand = q_curr + tau * d
            o_cand, _ = lyapunov_moment_obj_and_grad(cand, a, a_pows, gammas, weights, q0, lam)
            if o_cand <= obj_curr + 1e-4 * tau * g_dot_d:
                q_next = cand
                obj_next = o_cand
                accepted = True
                break
            tau *= 0.5

        if not accepted:
            break

        q_next = 0.5 * (q_next + q_next.T)
        _, grad_next = lyapunov_moment_obj_and_grad(q_next, a, a_pows, gammas, weights, q0, lam)
        s = q_next - q_curr
        y = grad_next - grad_curr
        sy = float(np.sum(s * y))
        if sy > 1e-16:
            alpha = float(np.clip(np.sum(s * s) / sy, 1e-4, 1e3))
        else:
            alpha = 1.0

        q_curr, obj_curr, grad_curr = q_next, obj_next, grad_next

    q_final = project_psd(q_curr, min_eig=min_eig)
    obj_final, grad_final = lyapunov_moment_obj_and_grad(q_final, a, a_pows, gammas, weights, q0, lam)
    kkt_res = float(
        np.linalg.norm(project_psd(q_final - grad_final, min_eig=min_eig) - q_final, ord="fro")
        / (np.linalg.norm(q_final, ord="fro") + 1e-12)
    )
    if kkt_res <= tol:
        converged = True
    return q_final, {
        "obj_init": float(obj_init),
        "obj_opt": float(obj_final),
        "obj_rel_drop": float((obj_init - obj_final) / (abs(obj_init) + 1e-12)),
        "kkt_res": kkt_res,
        "n_iter": int(n_iter),
        "converged": bool(converged),
    }


def _pair_rel(rows: dict, cand: str, ref: str, key: str) -> dict:
    vals_c = np.array([float(rows[f]["arms"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["arms"][ref][key]) for f in rows], dtype=float)
    diffs = vals_r - vals_c
    can_pct = bool(np.all(vals_r > 1e-12))
    pcts = 100.0 * diffs / vals_r if can_pct else np.full_like(diffs, np.nan)
    return {
        "n_fish": int(len(rows)),
        "wins": int(np.sum(diffs > 0.0)),
        "mean_cand": float(np.mean(vals_c)),
        "mean_ref": float(np.mean(vals_r)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "mean_rel_pct": float(np.mean(pcts)) if can_pct else None,
        "median_rel_pct": float(np.median(pcts)) if can_pct else None,
    }


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    n_folds = int(model["cv"]["n_folds"])
    cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["cv"]["candidates"]]
    s1_cfg = model["s1_multi_horizon"]
    s1_horizons = [int(v) for v in s1_cfg["train_horizons_s"]]
    maxiter_pop = int(s1_cfg["maxiter_pop"])
    maxiter_adapt = int(s1_cfg["maxiter_adapt"])
    gen0_cfg = model["gen0"]
    tmax_h = int(gen0_cfg["transient_max_h"])
    res_lags = [int(k) for k in gen0_cfg["residual_lags"]]
    g12_cfg = model["gen1_gen2"]
    min_eig = float(g12_cfg["q_min_eig"])
    lam = float(g12_cfg["q_reg_lambda"])
    g2_lags = [int(k) for k in g12_cfg["gen2_lags"]]
    g2_w0 = float(g12_cfg["gen2_w0"])
    spg_maxiter = int(g12_cfg["spg_maxiter"])
    spg_tol = float(g12_cfg["spg_tol"])
    gen_cfg = model["generation"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])

    w_gen1 = {0: 1.0}
    w_gen2 = _build_lag_weights(g2_lags, w0=g2_w0)

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish}
    full_states: dict[str, np.ndarray] = {}
    donor_centered: dict[str, np.ndarray] = {}
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, view in views.items():
        st = np.hstack([view.context[:, anchors], view.probe[:, held]])
        full_states[name] = st
        seg = st[:donor_stop]
        centered = seg - seg.mean(axis=0)
        donor_centered[name] = centered
        donor_pairs[name] = (centered[:-1], centered[1:])

    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs_57 = obs_noise * np.eye(n_anc)
    r_held_57 = obs_noise * np.eye(n_held)

    rows: dict[str, dict] = {}
    opt_diags: list[dict] = []
    all_rho_ok = True

    for f_idx, name in enumerate(fish):
        donors = [d for d in fish if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        # Population 0..30 lag autocovariance across 21 donors
        gamma_pop = empirical_autocov(donor_blks, g2_lags)

        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        q_s0_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s0_pop.T for d in donors]), q_shrink, q_ridge)

        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)

        # Gen0 on pure 21-donor population prior
        res_pop_s0 = [d[1:] - d[:-1] @ a_s0_pop.T for d in donor_blks]
        res_pop_s1 = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
        gen0_pop_s0 = gen0_diagnostics(a_s0_pop, q_s0_pop, gamma_pop, res_pop_s0, tmax_h, res_lags)
        gen0_pop_s1 = gen0_diagnostics(a_s1_pop, q_s1_pop, gamma_pop, res_pop_s1, tmax_h, res_lags)

        rows[name] = {"gen0": {"P_pop__A_s0": gen0_pop_s0, "P_pop__A_s1": gen0_pop_s1}, "arms": {}}
        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
        real_spon_centered = real_spon_held - real_spon_held.mean(axis=0)
        p_real_held = (real_spon_centered.T @ real_spon_centered) / float(real_spon_held.shape[0])

        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            _, a_s0 = zfhm.select_57d_regime_cv(
                "filtering_cv", st_pre, a_s0_pop, q_s0_pop, n_anc, h_list, cands, cap, n_folds, q_shrink, q_ridge, obs_noise
            )
            q_s0_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s0.T, q_shrink, q_ridge)
            q_s0_mix = 0.5 * (q_s0_loc + q_s0_pop)

            _, a_s1, _ = zrhm.select_s1_filtering_cv(
                st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, cands, cap, n_folds, maxiter_adapt, q_shrink, q_ridge, obs_noise
            )
            q_s1_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s1.T, q_shrink, q_ridge)
            q_s1_mix = 0.5 * (q_s1_loc + q_s1_pop)
            all_rho_ok &= (zsm.spectral_radius(a_s0) <= cap + 1e-9) and (zsm.spectral_radius(a_s1) <= cap + 1e-9)

            # Local and Mixed empirical target lag autocovariances
            gamma_loc = empirical_autocov([zc_pre], g2_lags)
            # Ridge-floor P_loc(0) gently only against singularity? Keep exact biased Gamma_loc[0] for Gen0,
            # while gamma_mix = 0.5 * gamma_loc + 0.5 * gamma_pop.
            gamma_mix = {k: 0.5 * gamma_loc[k] + 0.5 * gamma_pop[k] for k in g2_lags}

            res_loc_s0 = [zc_pre[1:] - zc_pre[:-1] @ a_s0.T]
            res_loc_s1 = [zc_pre[1:] - zc_pre[:-1] @ a_s1.T]

            rows[name]["gen0"][f"P_loc_b{b}__A_s0"] = gen0_diagnostics(a_s0, q_s0_loc, gamma_loc, res_loc_s0, tmax_h, res_lags)
            rows[name]["gen0"][f"P_loc_b{b}__A_s1"] = gen0_diagnostics(a_s1, q_s1_loc, gamma_loc, res_loc_s1, tmax_h, res_lags)
            rows[name]["gen0"][f"P_mix_b{b}__A_s0"] = gen0_diagnostics(a_s0, q_s0_mix, gamma_mix, res_loc_s0 + res_pop_s0, tmax_h, res_lags)
            rows[name]["gen0"][f"P_mix_b{b}__A_s1"] = gen0_diagnostics(a_s1, q_s1_mix, gamma_mix, res_loc_s1 + res_pop_s1, tmax_h, res_lags)

            # Gen1 & Gen2 PSD noise solutions under fixed A_s1
            q_g2_loc = project_psd(gamma_loc[0] - a_s1 @ gamma_loc[0] @ a_s1.T, min_eig=min_eig)
            q_g2_mix = project_psd(gamma_mix[0] - a_s1 @ gamma_mix[0] @ a_s1.T, min_eig=min_eig)

            q_g3_loc, d_g3_loc = solve_lyapunov_moment_q(a_s1, {0: gamma_loc[0]}, w_gen1, q_s1_loc, lam, min_eig, spg_maxiter, spg_tol)
            q_g4_loc, d_g4_loc = solve_lyapunov_moment_q(a_s1, gamma_loc, w_gen2, q_s1_loc, lam, min_eig, spg_maxiter, spg_tol)
            q_g3_mix, d_g3_mix = solve_lyapunov_moment_q(a_s1, {0: gamma_mix[0]}, w_gen1, q_s1_mix, lam, min_eig, spg_maxiter, spg_tol)
            q_g4_mix, d_g4_mix = solve_lyapunov_moment_q(a_s1, gamma_mix, w_gen2, q_s1_mix, lam, min_eig, spg_maxiter, spg_tol)

            for tag, dg in (("G3_loc", d_g3_loc), ("G4_loc", d_g4_loc), ("G3_mix", d_g3_mix), ("G4_mix", d_g4_mix)):
                opt_diags.append({"fish": name, "budget": b, "arm": tag, **dg})

            # Causal Kalman filter posterior at t=420 under Q_filter = Q_mix (same A_s0 / A_s1)
            m_s0, p_s0 = zsm.kalman_filter(obs_anc_all, a_s0, q_s0_mix, c_obs_57, r_obs_57)
            m_s1, p_s1 = zsm.kalman_filter(obs_anc_all, a_s1, q_s1_mix, c_obs_57, r_obs_57)

            # Shared Common Random Numbers (CRN) across ALL 10 arms
            n_roll = int(gen_cfg["n_rollouts"])
            len_g = int(gen_cfg["length_s"])
            rng_f = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 1])
            z0_free, eq_free, er_free = (
                rng_f.standard_normal((n_roll, n_tot)),
                rng_f.standard_normal((n_roll, len_g, n_tot)),
                rng_f.standard_normal((n_roll, len_g, n_held)),
            )
            rng_i = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
            z0_finit, eq_finit, er_finit = (
                rng_i.standard_normal((n_roll, n_tot)),
                rng_i.standard_normal((n_roll, len_g, n_tot)),
                rng_i.standard_normal((n_roll, len_g, n_held)),
            )

            arm_defs = [
                (f"A0_mix_b{b}", a_s0, q_s0_mix, q_s0_mix, m_s0[spon_iv[0]], p_s0[spon_iv[0]], gamma_mix[0]),
                (f"A0_local_b{b}", a_s0, q_s0_mix, q_s0_loc, m_s0[spon_iv[0]], p_s0[spon_iv[0]], gamma_loc[0]),
                (f"G0_b{b}", a_s1, q_s1_mix, q_s1_mix, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_mix[0]),
                (f"G1_b{b}", a_s1, q_s1_mix, q_s1_loc, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_loc[0]),
                (f"G2_loc_b{b}", a_s1, q_s1_mix, q_g2_loc, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_loc[0]),
                (f"G3_loc_b{b}", a_s1, q_s1_mix, q_g3_loc, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_loc[0]),
                (f"G4_loc_b{b}", a_s1, q_s1_mix, q_g4_loc, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_loc[0]),
                (f"G2_mix_b{b}", a_s1, q_s1_mix, q_g2_mix, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_mix[0]),
                (f"G3_mix_b{b}", a_s1, q_s1_mix, q_g3_mix, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_mix[0]),
                (f"G4_mix_b{b}", a_s1, q_s1_mix, q_g4_mix, m_s1[spon_iv[0]], p_s1[spon_iv[0]], gamma_mix[0]),
            ]

            for arm_name, a_m, q_f, q_g, m0, p0, p_target in arm_defs:
                sims_free = zrhm.generate_free_run_crn(a_m, q_g, c_held_57, r_held_57, mu_b[n_anc:], z0_free, eq_free, er_free)
                gen_free = zsm.generation_metrics(real_spon_held, sims_free, max_lag=int(gen_cfg["acf_max_lag"]))

                sims_finit, trans_r = zrhm.filter_init_generation_crn(
                    a_m, q_g, c_held_57, r_held_57, mu_b[n_anc:], m0, p0, z0_finit, eq_finit, er_finit
                )
                gen_finit = zsm.generation_metrics(real_spon_held, sims_finit, max_lag=int(gen_cfg["acf_max_lag"]))

                # Analytic stationary cov metrics
                p_inf_full = solve_discrete_lyapunov(a_m, q_g)
                p_inf_full = 0.5 * (p_inf_full + p_inf_full.T)
                fit_err = float(np.linalg.norm(p_inf_full - p_target, ord="fro") / (np.linalg.norm(p_target, ord="fro") + 1e-12))
                p_inf_held = c_held_57 @ p_inf_full @ c_held_57.T + r_held_57
                vs_real_rmse = float(np.sqrt(np.mean(np.square(p_inf_held - p_real_held))))

                rf_fg, cs_fg = zfhm.interface_cov_metrics(a_m, q_f, q_g, c_held_57, r_held_57)

                rows[name]["arms"][arm_name] = {
                    "log_psd_rmse": gen_free["log_psd_rmse"],
                    "acf_rmse": gen_free["acf_rmse"],
                    "spatial_cov_rmse": gen_free["spatial_cov_rmse"],
                    "filter_init_gen_transient_ratio": trans_r,
                    "filter_init_log_psd_rmse": gen_finit["log_psd_rmse"],
                    "filter_init_acf_rmse": gen_finit["acf_rmse"],
                    "filter_init_spatial_cov_rmse": gen_finit["spatial_cov_rmse"],
                    "stationary_cov_fit_err": fit_err,
                    "stationary_cov_vs_real_rmse": vs_real_rmse,
                    "iface_filter_vs_gen_rel_frob": rf_fg,
                    "iface_filter_vs_gen_corr_cos": cs_fg,
                }

    # Summarize Gen0, SPG opt diagnostics, Arms, and Paired Contrasts
    gen0_keys = sorted({k for r in rows.values() for k in r["gen0"]})
    summary_gen0: dict[str, dict] = {}
    for gk in gen0_keys:
        summary_gen0[gk] = {}
        scalar_keys = [m for m in rows[fish[0]]["gen0"][gk] if m != "res_autocorr_frob_ratios"]
        for m in scalar_keys:
            vals = np.array([float(rows[f]["gen0"][gk][m]) for f in fish], dtype=float)
            summary_gen0[gk][m] = {"mean": float(vals.mean()), "median": float(np.median(vals))}
        summary_gen0[gk]["res_autocorr_frob_ratios"] = {
            str(k): {
                "mean": float(np.mean([rows[f]["gen0"][gk]["res_autocorr_frob_ratios"][str(k)] for f in fish])),
                "median": float(np.median([rows[f]["gen0"][gk]["res_autocorr_frob_ratios"][str(k)] for f in fish])),
            }
            for k in res_lags
        }

    opt_summary = {}
    for tag in ("G3_loc", "G4_loc", "G3_mix", "G4_mix"):
        sub = [d for d in opt_diags if d["arm"] == tag]
        opt_summary[tag] = {
            "total": len(sub),
            "converged_count": sum(1 for d in sub if d["converged"]),
            "mean_iter": float(np.mean([d["n_iter"] for d in sub])),
            "mean_obj_rel_drop": float(np.mean([d["obj_rel_drop"] for d in sub])),
            "max_kkt_res": float(np.max([d["kkt_res"] for d in sub])),
        }

    summary_arms: dict[str, dict] = {}
    all_arms = sorted({k for r in rows.values() for k in r["arms"]})
    all_metrics = sorted({k for r in rows.values() for av in r["arms"].values() for k in av})
    for arm in all_arms:
        summary_arms[arm] = {}
        for m in all_metrics:
            vals = np.array([float(rows[f]["arms"][arm][m]) for f in fish], dtype=float)
            summary_arms[arm][m] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    contrasts: dict[str, dict] = {}
    for b in budgets:
        for m in ("log_psd_rmse", "acf_rmse", "spatial_cov_rmse", "filter_init_spatial_cov_rmse", "stationary_cov_vs_real_rmse"):
            for cand, ref in (
                (f"G2_loc_b{b}", f"G1_b{b}"),
                (f"G3_loc_b{b}", f"G2_loc_b{b}"),
                (f"G3_loc_b{b}", f"G1_b{b}"),
                (f"G4_loc_b{b}", f"G3_loc_b{b}"),
                (f"G4_loc_b{b}", f"G1_b{b}"),
                (f"G3_mix_b{b}", f"G0_b{b}"),
                (f"G3_mix_b{b}", f"G2_mix_b{b}"),
                (f"G4_mix_b{b}", f"G3_mix_b{b}"),
                (f"G4_mix_b{b}", f"G0_b{b}"),
                (f"G3_loc_b{b}", f"A0_local_b{b}"),
                (f"G4_loc_b{b}", f"A0_local_b{b}"),
                (f"G3_mix_b{b}", f"A0_mix_b{b}"),
                (f"G4_mix_b{b}", f"A0_mix_b{b}"),
            ):
                contrasts[f"{cand}_vs_{ref}@{m}"] = _pair_rel(rows, cand, ref, m)

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "all_spectral_radii_bounded": all_rho_ok,
        },
        "admission": admission or {},
        "summary_gen0": summary_gen0,
        "opt_summary": opt_summary,
        "summary_arms": summary_arms,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261229)
    dim = 10
    a = zsm.stabilize(0.2 * rng.normal(size=(dim, dim)), cap=0.88)
    m = rng.normal(size=(dim, 30))
    q_true = (m @ m.T) / 30.0 + 0.05 * np.eye(dim)
    p_star = solve_discrete_lyapunov(a, q_true)
    p_star = 0.5 * (p_star + p_star.T)
    gammas = {0: p_star, 1: a @ p_star}
    q0 = np.eye(dim)
    q_rec, diag = solve_lyapunov_moment_q(a, gammas, {0: 1.0}, q0, lam=0.0, min_eig=1e-5, maxiter=80, tol=1e-8)
    return {
        "exact_q_recovery_max_abs_err": float(np.max(np.abs(q_rec - q_true))),
        "kkt_res": float(diag["kkt_res"]),
    }
