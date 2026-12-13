"""Sealed Stage-2 Z-Pool-Gen3-C1 model: strict OOF-S1 memory CV, C0..C6 controlled twins & global stability gates."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_pool_adapt_model as zpa
from . import z_pool_gen3_c0_audit_model as c0m
from . import z_pool_gen3_closure_model as zg3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


# ---------------------------------------------------------------------------
# 1. Fast Exact Eigendecomposition Discrete Lyapunov Pair (Forward & Adjoint)
# ---------------------------------------------------------------------------


class _FastLyapunovSolver:
    """Precomputed eigendecomposition discrete Lyapunov solver with scipy Schur fallback."""

    def __init__(self, a: np.ndarray, cond_tol: float = 1e5) -> None:
        self.a = np.asarray(a, dtype=np.float64)
        self.a_t = self.a.T
        self.use_eig = False
        try:
            w, v = np.linalg.eig(self.a)
            if np.linalg.cond(v) <= cond_tol:
                denom = 1.0 - np.outer(w, w)
                if float(np.min(np.abs(denom))) >= 1e-8:
                    v_inv = np.linalg.inv(v)
                    self.v = v
                    self.v_t = v.T
                    self.v_inv = v_inv
                    self.v_inv_t = v_inv.T
                    self.denom = denom
                    self.use_eig = True
        except np.linalg.LinAlgError:
            self.use_eig = False

    def solve_forward(self, q: np.ndarray) -> np.ndarray:
        if not self.use_eig:
            p = solve_discrete_lyapunov(self.a, q)
            return 0.5 * (p + p.T)
        p = (self.v @ ((self.v_inv @ q @ self.v_inv_t) / self.denom) @ self.v_t).real
        return 0.5 * (p + p.T)

    def solve_adjoint(self, m_p: np.ndarray) -> np.ndarray:
        if not self.use_eig:
            lam = solve_discrete_lyapunov(self.a_t, m_p)
            return 0.5 * (lam + lam.T)
        lam = (self.v_inv_t @ ((self.v_t @ m_p @ self.v) / self.denom) @ self.v_inv).real
        return 0.5 * (lam + lam.T)


# ---------------------------------------------------------------------------
# 2. Population+Individual Mixed Defect Basis & Global Bidirectional Stabilizer
# ---------------------------------------------------------------------------


def _precompute_pop_res_stats(res_donors: Sequence[np.ndarray], q_shrink: float, q_ridge: float) -> dict[str, np.ndarray]:
    r_acov = zgcm.empirical_autocov(res_donors, [1, 2])
    sigma_r = zsm.reg_cov(np.vstack(res_donors), q_shrink, q_ridge)
    return {"r1": r_acov[1], "r2": r_acov[2], "sigma_r": sigma_r}


def fit_mixed_memory_basis(
    res_donors: Sequence[np.ndarray],
    res_loc: np.ndarray,
    m_dim: int,
    q_shrink: float,
    q_ridge: float,
    pop_stats: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit mixed (0.5*loc + 0.5*pop) lag-1/2 residual SVD basis U_m and Schur loading B."""
    ps = pop_stats if pop_stats is not None else _precompute_pop_res_stats(res_donors, q_shrink, q_ridge)
    r_loc_acov = zgcm.empirical_autocov([res_loc], [1, 2])
    r1_mix = 0.5 * r_loc_acov[1] + 0.5 * ps["r1"]
    r2_mix = 0.5 * r_loc_acov[2] + 0.5 * ps["r2"]
    u_svd, _, _ = np.linalg.svd(np.hstack([r1_mix, r2_mix]), full_matrices=False)
    u_m = u_svd[:, : int(m_dim)]

    sigma_r_loc = zsm.reg_cov(res_loc, q_shrink, q_ridge)
    sigma_r_mix = 0.5 * sigma_r_loc + 0.5 * ps["sigma_r"]
    m0 = u_m.T @ sigma_r_mix @ u_m
    m0 = 0.5 * (m0 + m0.T) + 1e-6 * np.eye(int(m_dim))
    b_mix = np.linalg.solve(m0, (sigma_r_mix @ u_m).T).T
    return u_m, b_mix


def max_transient_sv(a: np.ndarray, horizon: int = 30) -> float:
    """Compute finite-horizon transient amplification max_{1<=h<=horizon} ||A^h||_2."""
    ap = a.copy()
    best = float(np.linalg.norm(ap, ord=2))
    for _ in range(2, int(horizon) + 1):
        ap = ap @ a
        sv = float(np.linalg.norm(ap, ord=2))
        if sv > best:
            best = sv
    return best


def stabilize_bidirectional_fixed_a(
    a_s1: np.ndarray,
    b_load: np.ndarray,
    c_raw: np.ndarray,
    f_mat: np.ndarray,
    cap: float = 0.995,
    transient_sv_cap: float = 20.0,
    horizon: int = 30,
) -> tuple[np.ndarray, dict]:
    """Enforce global rho(M) <= cap AND max_{h<=30} ||M^h||_2 <= transient_sv_cap by damping feedback gamma*C."""
    dim = a_s1.shape[0]
    m_dim = f_mat.shape[0]

    def _assemble(gamma: float) -> np.ndarray:
        m = np.zeros((dim + m_dim, dim + m_dim), dtype=float)
        m[:dim, :dim] = a_s1
        m[:dim, dim:] = b_load
        m[dim:, :dim] = float(gamma) * c_raw
        m[dim:, dim:] = f_mat
        return m

    def _check(mat: np.ndarray) -> tuple[bool, float, float]:
        rho = zsm.spectral_radius(mat)
        if rho > cap:
            return False, rho, float("inf")
        sv = max_transient_sv(mat, horizon=horizon)
        return (sv <= transient_sv_cap), rho, sv

    m_full = _assemble(1.0)
    rho_raw = zsm.spectral_radius(m_full)
    sv_raw = max_transient_sv(m_full, horizon=horizon) if rho_raw <= 1.25 else float("inf")
    ok_full, _, _ = _check(m_full)
    if ok_full:
        return m_full, {
            "triggered": False,
            "gamma": 1.0,
            "rho_raw": float(rho_raw),
            "rho_stab": float(rho_raw),
            "max_sv_h30": float(sv_raw),
        }

    lo, hi = 0.0, 1.0
    m_lo = _assemble(0.0)
    ok_lo, rho_lo, sv_lo = _check(m_lo)
    best_gamma, best_m, best_rho, best_sv = 0.0, m_lo, rho_lo, sv_lo
    if ok_lo:
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            m_mid = _assemble(mid)
            ok_mid, rho_mid, sv_mid = _check(m_mid)
            if ok_mid:
                lo = mid
                best_gamma, best_m, best_rho, best_sv = mid, m_mid, rho_mid, sv_mid
            else:
                hi = mid

    return best_m, {
        "triggered": True,
        "gamma": float(best_gamma),
        "rho_raw": float(rho_raw),
        "rho_stab": float(best_rho),
        "max_sv_h30": float(best_sv),
    }


def _stabilize_free_augmented(a_raw: np.ndarray, cap: float, transient_sv_cap: float, horizon: int = 30) -> tuple[np.ndarray, dict]:
    rho_raw = zsm.spectral_radius(a_raw)
    a_s = zsm.stabilize(a_raw, cap=cap)
    sv = max_transient_sv(a_s, horizon=horizon)
    scale = 1.0
    if sv > transient_sv_cap:
        # Bisection on global contraction factor alpha in [0, 1] until transient cap is met
        lo, hi = 0.0, 1.0
        best_a, best_sv = a_s, sv
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            cand = mid * a_s
            sv_c = max_transient_sv(cand, horizon=horizon)
            if sv_c <= transient_sv_cap:
                lo = mid
                scale, best_a, best_sv = mid, cand, sv_c
            else:
                hi = mid
        a_s, sv = best_a, best_sv
    return a_s, {
        "triggered": bool(rho_raw > cap or scale < 1.0),
        "gamma": float(scale),
        "rho_raw": float(rho_raw),
        "rho_stab": float(zsm.spectral_radius(a_s)),
        "max_sv_h30": float(sv),
    }


# ---------------------------------------------------------------------------
# 3. Strict Out-of-Fold S1 Refitting Inside Memory CV (Zero Fold Leakage)
# ---------------------------------------------------------------------------


def _kalman_means_only(
    obs: np.ndarray,
    a: np.ndarray,
    q: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
) -> np.ndarray:
    """Lightweight Kalman filter returning only filtered state means (no p_hist allocation)."""
    n_steps, d = obs.shape[0], a.shape[0]
    p = solve_discrete_lyapunov(a, q)
    p = 0.5 * (p + p.T)
    m = np.zeros(d, dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)
    m_hist = np.empty((n_steps, d), dtype=np.float64)
    ct = c_obs.T
    at = a.T
    for t in range(n_steps):
        if t > 0:
            m = a @ m
            p = a @ p @ at + q
            p = 0.5 * (p + p.T)
        cp = c_obs @ p
        s = cp @ ct + r_obs
        s = 0.5 * (s + s.T)
        k = np.linalg.solve(s, cp).T
        m = m + k @ (obs[t] - c_obs @ m)
        u = p - k @ cp
        p = u - u @ (ct @ k.T) + k @ (r_obs @ k.T)
        p = 0.5 * (p + p.T)
        m_hist[t] = m
    return m_hist


def build_strict_oof_s1_folds(
    st_pre: np.ndarray,
    a_s1_pop: np.ndarray,
    q_s1_pop: np.ndarray,
    n_anc: int,
    s1_horizons: Sequence[int],
    eval_horizons: Sequence[int],
    s1_cands: Sequence[str | float],
    cap: float,
    n_folds: int,
    maxiter_adapt: int,
    q_shrink: float,
    q_ridge: float,
    obs_noise: float,
    oof_inner_folds: int = 2,
    oof_s1_cands: Sequence[str | float] = ("inf", 30.0, 3.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Select full-prefix a_s1 AND build strictly out-of-fold refitted a_s1_fold cache excluding all val rows."""
    _, a_s1_full, _ = zrhm.select_s1_filtering_cv(
        st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, eval_horizons, s1_cands, cap, n_folds, maxiter_adapt, q_shrink, q_ridge, obs_noise
    )
    zc_full = st_pre - st_pre.mean(axis=0)
    q_s1_loc = zsm.reg_cov(zc_full[1:] - zc_full[:-1] @ a_s1_full.T, q_shrink, q_ridge)
    q_s1_mix = 0.5 * (q_s1_loc + q_s1_pop)

    h_max = max(int(h) for h in eval_horizons)
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)
    fold_cache: list[dict] = []
    for tr_idx, va_idx in folds:
        # Strict isolation: fold training prefix stops strictly before va_idx[0] (excludes ALL va_idx rows)
        z_tr = st_pre[: int(va_idx[0])]
        mu_tr = z_tr.mean(axis=0)
        zc_tr = z_tr - mu_tr
        _, a_s1_fold, _ = zrhm.select_s1_filtering_cv(
            z_tr,
            a_s1_pop,
            q_s1_pop,
            n_anc,
            s1_horizons,
            eval_horizons,
            oof_s1_cands,
            cap,
            n_folds=oof_inner_folds,
            maxiter_adapt=maxiter_adapt,
            q_shrink=q_shrink,
            q_ridge=q_ridge,
            obs_noise=obs_noise,
        )
        res_tr_fold = zc_tr[1:] - zc_tr[:-1] @ a_s1_fold.T
        fold_cache.append(
            {
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "mu_tr": mu_tr,
                "zc_tr": zc_tr,
                "a_s1_fold": a_s1_fold,
                "res_tr_fold": res_tr_fold,
            }
        )
    return a_s1_full, q_s1_loc, q_s1_mix, fold_cache


def _fit_arm_transition_and_q(
    arm_type: str,
    zc_blks_pop: Sequence[np.ndarray],
    res_donors: Sequence[np.ndarray],
    zc_loc: np.ndarray,
    res_loc: np.ndarray,
    a_s1_loc: np.ndarray,
    m_dim: int,
    cand: str | float,
    mem_pop_ridge: float,
    q_shrink: float,
    q_ridge: float,
    cap: float,
    f_cap: float,
    transient_sv_cap: float,
    pop_stats: dict[str, np.ndarray],
    prior_cache: dict[tuple[str, int], dict] | None = None,
    cache_key: tuple[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit transition M_aug and feasible initial Q_aug for unidir, bidir, or free (57+m)-D twin."""
    dim = a_s1_loc.shape[0]
    u_m, b_mix = fit_mixed_memory_basis(res_donors, res_loc, m_dim, q_shrink, q_ridge, pop_stats=pop_stats)
    v_donors = [r @ u_m for r in res_donors]
    v_loc = res_loc @ u_m

    if prior_cache is not None and cache_key is not None and cache_key in prior_cache:
        pr = prior_cache[cache_key]
    else:
        if arm_type == "unidir":
            m_pop = zsm.stabilize(zsm.fit_var1_col([(v[:-1], v[1:]) for v in v_donors], mem_pop_ridge), f_cap)
            q_xi_pop = zsm.reg_cov(np.vstack([v[1:] - v[:-1] @ m_pop.T for v in v_donors]), q_shrink, q_ridge)
        elif arm_type == "bidir":
            pairs_cf = [(np.hstack([zd[:-2], vd[:-1]]), vd[1:]) for zd, vd in zip(zc_blks_pop, v_donors)]
            m_pop = zsm.fit_var1_col(pairs_cf, mem_pop_ridge)
            q_xi_pop = zsm.reg_cov(np.vstack([y - x @ m_pop.T for x, y in pairs_cf]), q_shrink, q_ridge)
        elif arm_type == "free":
            states_pop = [np.hstack([zd[:-1], vd]) for zd, vd in zip(zc_blks_pop, v_donors)]
            m_pop = zsm.stabilize(zsm.fit_var1_col([(s[:-1], s[1:]) for s in states_pop], mem_pop_ridge), cap)
            q_pop_full = zsm.reg_cov(np.vstack([s[1:] - s[:-1] @ m_pop.T for s in states_pop]), q_shrink, q_ridge)
            q_xi_pop = q_pop_full[dim:, dim:]
        else:
            raise ValueError(f"Unknown arm_type: {arm_type}")
        eps_don = [r - v @ b_mix.T for r, v in zip(res_donors, v_donors)]
        q_eps_pop = zsm.reg_cov(np.vstack(eps_don), q_shrink, q_ridge)
        pr = {"m_pop": m_pop, "q_xi_pop": q_xi_pop, "q_eps_pop": q_eps_pop}
        if arm_type == "free":
            pr["q_pop_full"] = q_pop_full
        if prior_cache is not None and cache_key is not None:
            prior_cache[cache_key] = pr

    m_pop = pr["m_pop"]
    q_xi_pop = pr["q_xi_pop"]
    q_eps_pop = pr["q_eps_pop"]

    if arm_type == "unidir":
        if cand == "inf":
            f_mat = m_pop.copy()
        else:
            f_mat = zsm.stabilize(zsm.adapt_var1_col(m_pop, v_loc[:-1], v_loc[1:], float(cand)), f_cap)
        q_xi_loc = zsm.reg_cov(v_loc[1:] - v_loc[:-1] @ f_mat.T, q_shrink, q_ridge)
        q_xi_mix = 0.5 * (q_xi_loc + q_xi_pop)
        eps_loc = res_loc - v_loc @ b_mix.T
        q_eps_mix = 0.5 * (zsm.reg_cov(eps_loc, q_shrink, q_ridge) + q_eps_pop)
        m_stab, stab_diag = stabilize_bidirectional_fixed_a(
            a_s1_loc, b_mix, np.zeros((m_dim, dim)), f_mat, cap=cap, transient_sv_cap=transient_sv_cap
        )
        _, q_aug_0 = zg3m.build_augmented_ssm(a_s1_loc, b_mix, f_mat, q_eps_mix, q_xi_mix)
    elif arm_type == "bidir":
        x_loc = np.hstack([zc_loc[:-2], v_loc[:-1]])
        y_loc = v_loc[1:]
        if cand == "inf":
            cf_mat = m_pop.copy()
        else:
            cf_mat = zsm.adapt_var1_col(m_pop, x_loc, y_loc, float(cand))
        c_raw, f_raw = cf_mat[:, :dim], cf_mat[:, dim:]
        f_stab = zsm.stabilize(f_raw, f_cap)
        m_stab, stab_diag = stabilize_bidirectional_fixed_a(
            a_s1_loc, b_mix, c_raw, f_stab, cap=cap, transient_sv_cap=transient_sv_cap
        )
        c_eff, f_eff = m_stab[dim:, :dim], m_stab[dim:, dim:]
        res_xi = y_loc - (zc_loc[:-2] @ c_eff.T + v_loc[:-1] @ f_eff.T)
        q_xi_mix = 0.5 * (zsm.reg_cov(res_xi, q_shrink, q_ridge) + q_xi_pop)
        eps_loc = res_loc - v_loc @ b_mix.T
        q_eps_mix = 0.5 * (zsm.reg_cov(eps_loc, q_shrink, q_ridge) + q_eps_pop)
        q_aug_0 = np.zeros((dim + m_dim, dim + m_dim), dtype=float)
        q_aug_0[:dim, :dim] = q_eps_mix
        q_aug_0[dim:, dim:] = q_xi_mix
    else:  # "free"
        s_loc = np.hstack([zc_loc[:-1], v_loc])
        if cand == "inf":
            m_raw = m_pop.copy()
        else:
            m_raw = zsm.adapt_var1_col(m_pop, s_loc[:-1], s_loc[1:], float(cand))
        m_stab, stab_diag = _stabilize_free_augmented(m_raw, cap=cap, transient_sv_cap=transient_sv_cap)
        q_loc_full = zsm.reg_cov(s_loc[1:] - s_loc[:-1] @ m_stab.T, q_shrink, q_ridge)
        q_mix_full = 0.5 * (q_loc_full + pr["q_pop_full"])
        q_aug_0 = np.zeros_like(q_mix_full)
        q_aug_0[:dim, :dim] = q_mix_full[:dim, :dim]
        q_aug_0[dim:, dim:] = q_mix_full[dim:, dim:]

    return u_m, b_mix, m_stab, q_aug_0, stab_diag


def select_c1_arm_oof_cv(
    arm_type: str,
    st_pre: np.ndarray,
    fold_cache: list[dict],
    donor_blks: Sequence[np.ndarray],
    res_donors: Sequence[np.ndarray],
    a_s1_full: np.ndarray,
    m_dim: int,
    n_anc: int,
    eval_horizons: Sequence[int],
    mem_cands: Sequence[str | float],
    mem_pop_ridge: float,
    q_shrink: float,
    q_ridge: float,
    obs_noise: float,
    cap: float,
    f_cap: float,
    transient_sv_cap: float,
    pop_stats: dict[str, np.ndarray],
) -> tuple[str | float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Select memory hyperparameter under strict out-of-fold S1 refits, then refit on full [0, b)."""
    dim = st_pre.shape[1]
    n_held = dim - n_anc
    c_obs_aug = np.zeros((n_anc, dim + m_dim), dtype=float)
    c_obs_aug[:, :n_anc] = np.eye(n_anc)
    c_held_aug = np.zeros((n_held, dim + m_dim), dtype=float)
    c_held_aug[:, n_anc:dim] = np.eye(n_held)
    r_obs = obs_noise * np.eye(n_anc)

    prior_cache: dict[tuple[str, int], dict] = {}
    best_cand, best_sse = mem_cands[0], float("inf")
    for cand in mem_cands:
        sse = 0.0
        for f_idx_cv, fc in enumerate(fold_cache):
            va_idx = fc["va_idx"]
            mu_tr = fc["mu_tr"]
            _, _, m_aug_c, q_aug_c, _ = _fit_arm_transition_and_q(
                arm_type,
                donor_blks,
                res_donors,
                fc["zc_tr"],
                fc["res_tr_fold"],
                fc["a_s1_fold"],
                m_dim,
                cand,
                mem_pop_ridge,
                q_shrink,
                q_ridge,
                cap,
                f_cap,
                transient_sv_cap,
                pop_stats,
                prior_cache=prior_cache,
                cache_key=(arm_type, f_idx_cv),
            )
            m_f = _kalman_means_only(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], m_aug_c, q_aug_c, c_obs_aug, r_obs)
            preds = zsm.forecast_rollout(m_f, m_aug_c, c_held_aug, mu_tr[n_anc:], va_idx, eval_horizons)
            for h in eval_horizons:
                sse += float(np.sum(np.square(preds[int(h)] - st_pre[va_idx + int(h), n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    zc_full = st_pre - st_pre.mean(axis=0)
    res_full = zc_full[1:] - zc_full[:-1] @ a_s1_full.T
    u_m, b_mix, m_fin, q_aug_0, stab_diag = _fit_arm_transition_and_q(
        arm_type,
        donor_blks,
        res_donors,
        zc_full,
        res_full,
        a_s1_full,
        m_dim,
        best_cand,
        mem_pop_ridge,
        q_shrink,
        q_ridge,
        cap,
        f_cap,
        transient_sv_cap,
        pop_stats,
        prior_cache=prior_cache,
        cache_key=(arm_type, -1),
    )
    stab_diag["cand"] = zsm._cand_key(best_cand)
    return best_cand, u_m, b_mix, m_fin, q_aug_0, stab_diag


# ---------------------------------------------------------------------------
# 4. Warm-Started Non-Monotone GLL Linear-Lyapunov SPG (Block & Full Joint)
# ---------------------------------------------------------------------------


def make_feasible_q_init(
    a_aug: np.ndarray,
    q_aug_0: np.ndarray,
    p_target: np.ndarray,
    dim_z: int = 57,
    min_eig: float = 1e-4,
    mode: str = "free_block",
    mem_trace_cap_ratio: float = 0.25,
) -> np.ndarray:
    """Scale initial memory noise so tr(P_z^(u)) <= 0.25 tr(P_*) and initialize Q_eps near PSD residual."""
    lyap = _FastLyapunovSolver(a_aug)
    q_xi_0 = 0.5 * (q_aug_0[dim_z:, dim_z:] + q_aug_0[dim_z:, dim_z:].T)
    q_mem = np.zeros_like(q_aug_0)
    q_mem[dim_z:, dim_z:] = q_xi_0
    p_mem = lyap.solve_forward(q_mem)
    tr_zu = float(np.trace(p_mem[:dim_z, :dim_z]))
    tr_tar = float(np.trace(p_target))
    scale = min(1.0, (mem_trace_cap_ratio * tr_tar) / max(tr_zu, 1e-12))
    q_xi_init = scale * q_xi_0

    a_zz = a_aug[:dim_z, :dim_z]
    q_mem_scaled = np.zeros_like(q_aug_0)
    q_mem_scaled[dim_z:, dim_z:] = q_xi_init
    p_mem_s = lyap.solve_forward(q_mem_scaled)
    p_rem = p_target - p_mem_s[:dim_z, :dim_z]
    q_eps_init = zgcm.project_psd(p_rem - a_zz @ p_rem @ a_zz.T, min_eig=min_eig)

    q_init = np.zeros_like(q_aug_0)
    q_init[:dim_z, :dim_z] = q_eps_init
    q_init[dim_z:, dim_z:] = q_xi_init
    return c0m._project_q_aug(q_init, mode=mode, min_eig=min_eig, dim_z=dim_z)


def solve_aug_lyapunov_q_gll(
    a_aug: np.ndarray,
    gammas_z: dict[int, np.ndarray],
    weights: dict[int, float],
    q_aug_ref: np.ndarray,
    dim_z: int = 57,
    mode: str = "free_block",
    lam: float = 1e-4,
    min_eig: float = 1e-4,
    maxiter: int = 500,
    tol: float = 1e-6,
    nonmonotone_m: int = 10,
    q_warm_start: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Warm-started Grippo-Lampariello-Lucidi non-monotone linear-Lyapunov BB SPG."""
    tot_dim = a_aug.shape[0]
    lyap = _FastLyapunovSolver(a_aug)
    max_k = max(int(k) for k in weights)
    ak = np.eye(tot_dim, dtype=float)
    b_mats: dict[int, np.ndarray] = {}
    for k in range(max_k + 1):
        if k in weights:
            b_mats[k] = ak[:dim_z, :].copy()
        if k < max_k:
            ak = ak @ a_aug

    if q_warm_start is not None:
        q_curr = c0m._project_q_aug(q_warm_start, mode=mode, min_eig=min_eig, dim_z=dim_z)
    else:
        q_curr = make_feasible_q_init(a_aug, q_aug_ref, gammas_z[0], dim_z=dim_z, min_eig=min_eig, mode=mode)

    def _eval_state(q_sym: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray], float, float, np.ndarray]:
        p = lyap.solve_forward(q_sym)
        errs = {k: (b_mats[k] @ p)[:, :dim_z] - gammas_z[k] for k in weights}
        data_l = sum(float(wk) * float(np.sum(np.square(errs[k]))) for k, wk in weights.items())
        obj_l = data_l + (float(lam) * float(np.sum(np.square(q_sym - q_aug_ref))) if lam > 0.0 else 0.0)
        m_p = np.zeros_like(p)
        for k, wk in weights.items():
            bt_ek = b_mats[k].T @ errs[k]
            m_p[:, :dim_z] += float(wk) * bt_ek
            m_p[:dim_z, :] += float(wk) * bt_ek.T
        g = lyap.solve_adjoint(m_p)
        if lam > 0.0:
            g = g + 2.0 * float(lam) * (q_sym - q_aug_ref)
        return p, errs, float(obj_l), float(data_l), 0.5 * (g + g.T)

    p_curr, errs_curr, obj_curr, data_curr, grad_curr = _eval_state(q_curr)
    obj_init, data_init = obj_curr, data_curr
    q_best, obj_best, data_best = q_curr.copy(), obj_curr, data_curr
    f_hist = [obj_curr]

    alpha = 1.0
    n_iter = 0
    stop_reason = "maxiter"

    for it in range(1, int(maxiter) + 1):
        n_iter = it
        q_kkt = c0m._project_q_aug(q_curr - grad_curr, mode=mode, min_eig=min_eig, dim_z=dim_z)
        kkt_res = float(np.linalg.norm(q_kkt - q_curr, ord="fro") / (np.linalg.norm(q_curr, ord="fro") + 1e-12))
        if kkt_res <= tol:
            stop_reason = "kkt_converged"
            break

        q_trial = c0m._project_q_aug(q_curr - alpha * grad_curr, mode=mode, min_eig=min_eig, dim_z=dim_z)
        d = 0.5 * ((q_trial - q_curr) + (q_trial - q_curr).T)
        g_dot_d = float(np.sum(grad_curr * d))
        if g_dot_d >= -1e-18:
            alpha = 1.0
            d = 0.5 * ((q_kkt - q_curr) + (q_kkt - q_curr).T)
            g_dot_d = float(np.sum(grad_curr * d))
            if g_dot_d >= -1e-18:
                stop_reason = "non_descent_dir"
                break

        p_d = lyap.solve_forward(d)
        md = {k: (b_mats[k] @ p_d)[:, :dim_z] for k in weights}
        b_data = sum(float(wk) * float(np.sum(errs_curr[k] * md[k])) for k, wk in weights.items())
        a_data = sum(float(wk) * float(np.sum(np.square(md[k]))) for k, wk in weights.items())
        b_tot = b_data + (float(lam) * float(np.sum((q_curr - q_aug_ref) * d)) if lam > 0.0 else 0.0)
        a_tot = a_data + (float(lam) * float(np.sum(np.square(d))) if lam > 0.0 else 0.0)

        f_ref = max(f_hist[-int(nonmonotone_m) :])
        tau = 1.0
        accepted = False
        for _ in range(16):
            o_cand = obj_curr + 2.0 * tau * b_tot + (tau * tau) * a_tot
            if o_cand <= f_ref + 1e-4 * tau * g_dot_d:
                accepted = True
                break
            tau *= 0.5

        if not accepted:
            stop_reason = "line_search_fail"
            break

        q_next = c0m._project_q_aug(q_curr + tau * d, mode=mode, min_eig=min_eig, dim_z=dim_z)
        p_next = 0.5 * ((p_curr + tau * p_d) + (p_curr + tau * p_d).T)
        errs_next = {k: errs_curr[k] + tau * md[k] for k in weights}
        data_next = float(data_curr + 2.0 * tau * b_data + (tau * tau) * a_data)
        obj_next = float(obj_curr + 2.0 * tau * b_tot + (tau * tau) * a_tot)

        m_p = np.zeros_like(p_next)
        for k, wk in weights.items():
            bt_ek = b_mats[k].T @ errs_next[k]
            m_p[:, :dim_z] += float(wk) * bt_ek
            m_p[:dim_z, :] += float(wk) * bt_ek.T
        grad_next = lyap.solve_adjoint(m_p)
        if lam > 0.0:
            grad_next = grad_next + 2.0 * float(lam) * (q_next - q_aug_ref)
        grad_next = 0.5 * (grad_next + grad_next.T)

        if obj_next < obj_best:
            q_best, obj_best, data_best = q_next.copy(), obj_next, data_next
        f_hist.append(obj_next)

        s = q_next - q_curr
        y = grad_next - grad_curr
        sy = float(np.sum(s * y))
        if it % 2 == 1:
            alpha = float(np.clip(np.sum(s * s) / sy, 1e-4, 1e3)) if sy > 1e-16 else 1.0
        else:
            yy = float(np.sum(y * y))
            alpha = float(np.clip(sy / yy, 1e-4, 1e3)) if yy > 1e-16 and sy > 1e-16 else 1.0

        q_curr, p_curr, errs_curr, obj_curr, data_curr, grad_curr = (
            q_next, p_next, errs_next, obj_next, data_next, grad_next
        )

    # Guarantee best objective achieved (never worse than warm start)
    q_cand_end = c0m._project_q_aug(q_curr, mode=mode, min_eig=min_eig, dim_z=dim_z)
    _, _, obj_end, data_end, grad_end = _eval_state(q_cand_end)
    if obj_end <= obj_best:
        q_final, obj_final, data_final, grad_final = q_cand_end, obj_end, data_end, grad_end
    else:
        q_final = c0m._project_q_aug(q_best, mode=mode, min_eig=min_eig, dim_z=dim_z)
        _, _, obj_final, data_final, grad_final = _eval_state(q_final)

    kkt_res = float(
        np.linalg.norm(c0m._project_q_aug(q_final - grad_final, mode=mode, min_eig=min_eig, dim_z=dim_z) - q_final, ord="fro")
        / (np.linalg.norm(q_final, ord="fro") + 1e-12)
    )
    converged = bool(kkt_res <= tol)
    if converged and stop_reason == "maxiter":
        stop_reason = "kkt_converged"

    q_eps_f = q_final[:dim_z, :dim_z]
    s_mat = q_final[:dim_z, dim_z:]
    q_xi_f = q_final[dim_z:, dim_z:]
    s_rel = float(
        np.linalg.norm(s_mat, ord="fro")
        / np.sqrt(max(float(np.linalg.norm(q_eps_f, ord="fro") * np.linalg.norm(q_xi_f, ord="fro")), 1e-12))
    )
    q_xi_tr_ratio = float(np.trace(q_xi_f) / (float(np.trace(q_aug_ref[dim_z:, dim_z:])) + 1e-12))

    return q_final, {
        "obj_init": float(obj_init),
        "obj_opt": float(obj_final),
        "data_loss_init": float(data_init),
        "data_loss_opt": float(data_final),
        "kkt_res": kkt_res,
        "n_iter": int(n_iter),
        "converged": converged,
        "stop_reason": stop_reason,
        "s_rel_strength": s_rel,
        "q_xi_trace_ratio": q_xi_tr_ratio,
    }


def memory_kernel_norms(m_aug: np.ndarray, dim_z: int = 57, horizons: Sequence[int] = (0, 1, 2, 5, 10)) -> dict[str, float]:
    """Compute ||K_j||_F / ||A||_F where K_j = B F^j C is the induced Mori-Zwanzig memory kernel."""
    a_norm = float(np.linalg.norm(m_aug[:dim_z, :dim_z], ord="fro")) + 1e-12
    b = m_aug[:dim_z, dim_z:]
    c = m_aug[dim_z:, :dim_z]
    f = m_aug[dim_z:, dim_z:]
    f_pow = np.eye(f.shape[0], dtype=float)
    max_j = max(int(j) for j in horizons)
    j_set = {int(j) for j in horizons}
    out: dict[str, float] = {}
    for j in range(max_j + 1):
        if j in j_set:
            kj = b @ f_pow @ c
            out[f"kernel_rel_norm_j{j}"] = float(np.linalg.norm(kj, ord="fro") / a_norm)
        f_pow = f_pow @ f
    return out


# ---------------------------------------------------------------------------
# 5. Unified Single-Q Full 4D + Stability + Observability + NIS Evaluator
# ---------------------------------------------------------------------------


def _evaluate_dense_unified_arm(
    st: np.ndarray,
    mu_h: np.ndarray,
    real_spon_held: np.ndarray,
    p_real_held: np.ndarray,
    a_f: np.ndarray,
    q_f: np.ndarray,
    a_p: np.ndarray,
    q_p: np.ndarray,
    a_g: np.ndarray,
    q_g: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    r_obs: np.ndarray,
    r_held: np.ndarray,
    obs_anc_all: np.ndarray,
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    h_list: Sequence[int],
    ph: int,
    stride: int,
    acf_max_lag: int,
    prob_normals: dict[int, np.ndarray],
    z0_std_gen: np.ndarray,
    eps_q_gen: np.ndarray,
    eps_r_gen: np.ndarray,
    gamma_mix_mom: dict[int, np.ndarray],
    dim_z: int = 57,
    filter_cache: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]] | None = None,
) -> tuple[dict[str, float], tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]]:
    """Evaluate point, 15-step path NLL/ES, CRN free & filter-init generation, 30s blackout, NIS, & Gramian."""
    n_anc = r_obs.shape[0]
    n_held = c_held.shape[0]

    if filter_cache is None:
        m_cont, p_cont = zsm.kalman_filter(obs_anc_all, a_f, q_f, c_obs, r_obs, blackout_mask=None)
        bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
        bmask[: gap_iv[1] - gap_iv[0]] = True
        m_gap_slice = zg3m._dense_filter_slice(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_f, q_f, c_obs, r_obs, m_cont[gap_iv[0] - 1], p_cont[gap_iv[0] - 1], bmask
        )
        nis_scal, _ = c0m.kalman_nis_and_blackout_curve(
            obs_anc_all, st[:, n_anc:], mu_h, a_f, q_f[:dim_z, :dim_z] if a_f.shape[0] == dim_z else q_f,
            r_obs, dim_z, n_anc, nis_iv=spon_iv, gap_iv=gap_iv, eval_iv=eval_iv, is_arp=False
        )
        # Note: if a_f has dim > dim_z, run dense NIS over full q_f directly cleanly via helper below
        if a_f.shape[0] > dim_z:
            nis_scal = _dense_aug_nis_metrics(obs_anc_all, st[:, n_anc:], mu_h, a_f, q_f, c_obs, c_held, r_obs, spon_iv, gap_iv, eval_iv, m_cont, m_gap_slice)
        fc_pack = (m_cont, p_cont, m_gap_slice, nis_scal)
    else:
        m_cont, p_cont, m_gap_slice, nis_scal = filter_cache
        fc_pack = filter_cache

    pred_prob, _, _ = zg3m._eval_pred_and_prob(
        st, mu_h, m_cont, p_cont, a_p, q_p, c_held, r_held, spon_iv, tran_iv, h_list, ph, stride, prob_normals
    )
    assim = zg3m._score_assim_and_gaps(
        st[:, n_anc:], mu_h, c_held, m_cont, {30: m_gap_slice}, spon_iv, eval_iv, {30: gap_iv[0]}
    )

    # CRN Free-run and Filter-init generation supporting full joint Q_g
    s_free = c0m.generate_joint_colored_crn(a_g, q_g, c_held, r_held, mu_h, z0_std_gen, eps_q_gen, eps_r_gen)
    s_finit = _generate_joint_filter_init_crn(
        a_g, q_g, c_held, r_held, mu_h, m_cont[spon_iv[0]], p_cont[spon_iv[0]], z0_std_gen, eps_q_gen, eps_r_gen
    )
    g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=acf_max_lag)
    g_finit = zsm.generation_metrics(real_spon_held, s_finit, max_lag=acf_max_lag)

    lyap_g = _FastLyapunovSolver(a_g)
    p_inf_g = lyap_g.solve_forward(0.5 * (q_g + q_g.T))
    stat_real = float(np.sqrt(np.mean(np.square((c_held @ p_inf_g @ c_held.T + r_held) - p_real_held))))
    p_z = p_inf_g[:dim_z, :dim_z]
    g0, g1 = gamma_mix_mom[0], gamma_mix_mom[1]
    stat_fit = float(np.linalg.norm(p_z - g0, ord="fro") / (np.linalg.norm(g0, ord="fro") + 1e-12))
    a_p_full = (a_g @ p_inf_g)[:dim_z, :dim_z]
    yw_err = float(np.linalg.norm(a_p_full - g1, ord="fro") / (np.linalg.norm(g1, ord="fro") + 1e-12))

    gram = c0m.observability_gramian_metrics(a_g, c_obs, c_held, float(r_obs[0, 0]), horizons=(15,), top_dim=None)["H15"]

    metrics = {
        **pred_prob,
        **assim,
        "log_psd_rmse": g_free["log_psd_rmse"],
        "acf_rmse": g_free["acf_rmse"],
        "spatial_cov_rmse": g_free["spatial_cov_rmse"],
        "filter_init_log_psd_rmse": g_finit["log_psd_rmse"],
        "filter_init_acf_rmse": g_finit["acf_rmse"],
        "filter_init_spatial_cov_rmse": g_finit["spatial_cov_rmse"],
        "stationary_cov_vs_real_rmse": stat_real,
        "stat_cov_fit_err": stat_fit,
        "yw_model_rel_err": yw_err,
        "mean_nis": nis_scal["mean_nis"],
        "probe_mse_over_post_var": nis_scal["probe_mse_over_post_var"],
        "recovery_half_life_s": nis_scal["recovery_half_life_s"],
        "log_decay_slope_15s": nis_scal["log_decay_slope_15s"],
        "rho_m": float(zsm.spectral_radius(a_g)),
        "max_sv_h30": max_transient_sv(a_g, horizon=30),
        "gram_h15_pr_eff_rank": gram["pr_eff_rank"],
        "gram_h15_near_unobs": gram["near_unobs_count"],
        "gram_h15_probe_obs_trace": gram["probe_obs_trace"],
    }
    return metrics, fc_pack


def _dense_aug_nis_metrics(
    obs_anc_all: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    a: np.ndarray,
    q: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    r_obs: np.ndarray,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    m_cont: np.ndarray,
    m_gap_slice: np.ndarray,
) -> dict[str, float]:
    """Compute exact NIS & probe posterior calibration for arbitrary (57+m)-D dense filter plus blackout half-life."""
    n_anc, d = c_obs.shape
    p = solve_discrete_lyapunov(a, 0.5 * (q + q.T))
    p = 0.5 * (p + p.T)
    m = np.zeros(d, dtype=float)
    eye_d = np.eye(d, dtype=float)
    ct, ch_t = c_obs.T, c_held.T
    nis_vals, pvars, pmses = [], [], []
    for t in range(spon_iv[1]):
        if t > 0:
            m = a @ m
            p = 0.5 * ((a @ p @ a.T + q) + (a @ p @ a.T + q).T)
        cp = c_obs @ p
        s_mat = 0.5 * ((cp @ ct + r_obs) + (cp @ ct + r_obs).T)
        chol_s = np.linalg.cholesky(s_mat)
        innov = obs_anc_all[t] - c_obs @ m
        if spon_iv[0] <= t < spon_iv[1]:
            w = np.linalg.solve(chol_s, innov)
            nis_vals.append(float(np.dot(w, w) / float(n_anc)))
        k = np.linalg.solve(s_mat, cp).T
        m = m + k @ innov
        u = p - k @ cp
        p = 0.5 * ((u - u @ (ct @ k.T) + k @ (r_obs @ k.T)) + (u - u @ (ct @ k.T) + k @ (r_obs @ k.T)).T)
        if spon_iv[0] <= t < spon_iv[1]:
            pvars.append(float(np.trace(c_held @ p @ ch_t) / float(c_held.shape[0])))
            pmses.append(float(np.mean(np.square((mu_h + c_held @ m) - st_held[t]))))

    gap_len = gap_iv[1] - gap_iv[0]
    pred_c = mu_h + m_cont[gap_iv[0] : eval_iv[1]] @ ch_t
    pred_g = mu_h + m_gap_slice @ ch_t
    d_sync = np.sqrt(np.mean(np.square(pred_g - pred_c), axis=1))
    d_end = float(d_sync[gap_len - 1])
    post_d = d_sync[gap_len:]
    half_hits = np.where(post_d <= 0.5 * max(d_end, 1e-12))[0]
    half_life = float(half_hits[0] + 1) if len(half_hits) > 0 else float(len(post_d))
    xs = np.arange(min(15, len(post_d)), dtype=float)
    slope15 = float(np.polyfit(xs, np.log(post_d[: len(xs)] + 1e-12), 1)[0]) if len(xs) >= 2 else 0.0
    m_pvar = float(np.mean(pvars))
    m_pmse = float(np.mean(pmses))
    return {
        "mean_nis": float(np.mean(nis_vals)),
        "probe_mse_over_post_var": float(m_pmse / max(m_pvar, 1e-12)),
        "recovery_half_life_s": half_life,
        "log_decay_slope_15s": slope15,
    }


def _generate_joint_filter_init_crn(
    a_g: np.ndarray,
    q_g: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    mu_h: np.ndarray,
    m_init: np.ndarray,
    p_init: np.ndarray,
    z0_std_aug: np.ndarray,
    eps_q_aug: np.ndarray,
    eps_r: np.ndarray,
) -> np.ndarray:
    """Filter-posterior-initialized CRN generation supporting full joint PSD Q_g."""
    n_roll, length_s, _ = eps_q_aug.shape
    eig_p, vec_p = np.linalg.eigh(0.5 * (p_init + p_init.T))
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]
    eig_q, vec_q = np.linalg.eigh(0.5 * (q_g + q_g.T))
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]
    eig_r, vec_r = np.linalg.eigh(0.5 * (r_held + r_held.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    state = m_init[None, :] + z0_std_aug @ chol_p.T
    sims = np.empty((n_roll, length_s, c_held.shape[0]), dtype=np.float64)
    a_t, ch_t, cq_t, cr_t = a_g.T, c_held.T, chol_q.T, chol_r.T
    for t in range(length_s):
        sims[:, t, :] = mu_h[None, :] + state @ ch_t + eps_r[:, t, :] @ cr_t
        state = state @ a_t + eps_q_aug[:, t, :] @ cq_t
    return sims


def _pair_contrast(rows: dict, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["arms"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["arms"][ref][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = lower_better and ("joint_nll" not in key) and ("delta_gap" not in key) and ("cov90" not in key) and np.all(vals_r > 1e-12)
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
    slices = [protocol["slices"]["primary_b180"], protocol["slices"]["sensitivity_b120"]]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    ph = int(model["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])

    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    pop_ridge = float(model["pop_ridge"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])

    s1_cv = model["s1_cv"]
    s1_folds = int(s1_cv["n_folds"])
    s1_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in s1_cv["candidates"]]
    s1_horizons = [int(v) for v in s1_cv["train_horizons_s"]]
    maxiter_pop = int(s1_cv["maxiter_pop"])
    maxiter_adapt = int(s1_cv["maxiter_adapt"])

    mem_cv = model["mem_cv"]
    mem_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in mem_cv["candidates"]]
    oof_inner_folds = int(mem_cv["oof_s1_inner_folds"])
    oof_s1_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in mem_cv["oof_s1_candidates"]]

    m_opt = model["moment_opt"]
    mom_lags = [int(k) for k in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))
    opt_lam = float(m_opt["q_reg_lambda"])
    opt_min_eig = float(m_opt["q_min_eig"])
    spg_maxiter = int(m_opt["spg_maxiter"])
    spg_tol = float(m_opt["spg_tol"])
    nm_m = int(m_opt["nonmonotone_m"])

    ar_p = int(model["gen3_a_ar5"]["order_p"])
    ar_cap = float(model["gen3_a_ar5"]["cap"])
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]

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

    c_obs_ar5 = np.zeros((n_anc, n_tot * ar_p), dtype=float)
    c_obs_ar5[:, :n_anc] = np.eye(n_anc)
    c_held_ar5 = np.zeros((n_held, n_tot * ar_p), dtype=float)
    c_held_ar5[:, n_anc:n_tot] = np.eye(n_held)

    spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
    tran_orig_p = zps.origins(tran_iv, 780, ph, stride)
    all_prob_origs = sorted({int(v) for v in spon_orig_p} | {int(v) for v in tran_orig_p})
    capture_indices_ar5 = set(all_prob_origs) | {gap_iv[0] - 1}

    rows: dict[str, dict] = {}
    stab_audit: dict[str, list[dict]] = {}
    all_rho_ok = True
    all_sv_ok = True

    for f_idx, name in enumerate(fish):
        t_fish = time.time()
        donors = [d for d in fish if d != name]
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
        pop_res_stats = _precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

        w_ar5_raw, _, x_ar5_pop, y_ar5_pop = scam.build_raw_arp(donor_blks, ar_p, pop_ridge)
        w_ar5_pop, _, _, _, _ = scam.stabilize_companion(w_ar5_raw, p=ar_p, cap=ar_cap)
        q_ar5_pop = zsm.reg_cov(y_ar5_pop - x_ar5_pop @ w_ar5_pop.T, q_shrink, q_ridge)

        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
        real_spon_centered = real_spon_held - real_spon_held.mean(axis=0)
        p_real_held = (real_spon_centered.T @ real_spon_centered) / float(real_spon_held.shape[0])

        prob_normals = {
            o_t: np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
                (2, int(prob_cfg["energy_draws"]), ph * n_held)
            )
            for o_t in all_prob_origs
        }

        rows[name] = {"arms": {}}

        for sl in slices:
            b = int(sl["budget_s"])
            m_dims = [int(m) for m in sl["memory_dims"]]
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            mu_h = mu_b[n_anc:]
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            # Build strict OOF S1 fold cache for this (fish, budget)
            a_s1, q_s1_loc, q_s1_mix, oof_folds = build_strict_oof_s1_folds(
                st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
                q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands
            )
            gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
            gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

            # Shared CRN 57-D tensors for this (fish, budget)
            n_roll = int(gen_cfg["n_rollouts"])
            len_g = int(gen_cfg["length_s"])
            rng_f = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 1])
            z0_57 = rng_f.standard_normal((n_roll, n_tot))
            eq_57 = rng_f.standard_normal((n_roll, len_g, n_tot))
            er_19 = rng_f.standard_normal((n_roll, len_g, n_held))

            # C0_emp & C0_unif (57-D S1 + G4_mix)
            q_g4_mix, d_g4 = zg3m.solve_lyapunov_moment_q_strict(
                a_s1, gamma_mix_mom, w_mom, q_s1_mix, lam=opt_lam, min_eig=1e-5, maxiter=spg_maxiter, tol=spg_tol
            )
            c0_emp_m, _ = _evaluate_dense_unified_arm(
                st, mu_h, real_spon_held, p_real_held, a_s1, q_s1_mix, a_s1, q_s1_mix, a_s1, q_g4_mix,
                c_obs_57, c_held_57, r_obs_57, r_held_57, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_57, eq_57, er_19, gamma_mix_mom
            )
            c0_emp_m.update({"data_loss_opt": d_g4["data_loss_opt"], "kkt_res": d_g4["kkt_res"], "converged": 1.0 if d_g4["converged"] else 0.0, "s_rel_strength": 0.0, "q_xi_trace_ratio": 0.0})
            rows[name]["arms"][f"C0_emp_b{b}"] = c0_emp_m

            c0_unif_m, _ = _evaluate_dense_unified_arm(
                st, mu_h, real_spon_held, p_real_held, a_s1, q_g4_mix, a_s1, q_g4_mix, a_s1, q_g4_mix,
                c_obs_57, c_held_57, r_obs_57, r_held_57, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_57, eq_57, er_19, gamma_mix_mom
            )
            c0_unif_m.update({"data_loss_opt": d_g4["data_loss_opt"], "kkt_res": d_g4["kkt_res"], "converged": 1.0 if d_g4["converged"] else 0.0, "s_rel_strength": 0.0, "q_xi_trace_ratio": 0.0})
            rows[name]["arms"][f"C0_unif_b{b}"] = c0_unif_m
            all_rho_ok &= c0_unif_m["rho_m"] <= cap + 1e-9
            all_sv_ok &= c0_unif_m["max_sv_h30"] <= sv_cap + 1e-6

            # C6: AR(5) 285-D unified single-Q twin
            _, a_ar5, _, q_ar5_mix, _ = zg3m.select_arp_filtering_cv(
                st_pre, w_ar5_pop, q_ar5_pop, ar_p, n_anc, h_list, s1_cands, ar_cap, s1_folds, q_shrink, q_ridge, obs_noise
            )
            m_ar5, p_ar5_cap, _ = zg3m.kalman_filter_arp_full(
                obs_anc_all, a_ar5, q_ar5_mix, n_tot, n_anc, r_obs_57, blackout_mask=None, capture_p_indices=capture_indices_ar5
            )
            bmask_ar = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
            bmask_ar[: gap_iv[1] - gap_iv[0]] = True
            mg_ar5, _, _ = zg3m.kalman_filter_arp_full(
                obs_anc_all[gap_iv[0] : eval_iv[1]], a_ar5, q_ar5_mix, n_tot, n_anc, r_obs_57,
                blackout_mask=bmask_ar, init_state=(m_ar5[gap_iv[0] - 1], p_ar5_cap[gap_iv[0] - 1])
            )
            pred_prob_ar5, ca_ar5, sig_q_ar5 = zg3m._eval_pred_and_prob(
                st, mu_h, m_ar5, p_ar5_cap, a_ar5, q_ar5_mix, c_held_ar5, r_held_57, spon_iv, tran_iv,
                h_list, ph, stride, prob_normals, top_dim=n_tot
            )
            assim_ar5 = zg3m._score_assim_and_gaps(
                st[:, n_anc:], mu_h, c_held_ar5, m_ar5, {30: mg_ar5}, spon_iv, eval_iv, {30: gap_iv[0]}
            )
            rng_arf = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 51])
            z0_ar5 = np.hstack([z0_57, rng_arf.standard_normal((n_roll, n_tot * (ar_p - 1)))])
            s_free_ar = zg3m.generate_arp_crn(a_ar5, q_ar5_mix, n_tot, c_held_ar5, r_held_57, mu_h, z0_ar5, eq_57, er_19)
            s_finit_ar = zg3m.generate_arp_crn(
                a_ar5, q_ar5_mix, n_tot, c_held_ar5, r_held_57, mu_h, z0_ar5, eq_57, er_19,
                m_init=m_ar5[spon_iv[0]], p_init=p_ar5_cap[spon_iv[0]]
            )
            g_free_ar = zsm.generation_metrics(real_spon_held, s_free_ar, max_lag=int(gen_cfg["acf_max_lag"]))
            g_finit_ar = zsm.generation_metrics(real_spon_held, s_finit_ar, max_lag=int(gen_cfg["acf_max_lag"]))
            q_full_ar = np.zeros_like(a_ar5)
            q_full_ar[:n_tot, :n_tot] = q_ar5_mix
            p_inf_ar = solve_discrete_lyapunov(a_ar5, q_full_ar)
            p_inf_ar = 0.5 * (p_inf_ar + p_inf_ar.T)
            stat_real_ar = float(np.sqrt(np.mean(np.square((c_held_ar5 @ p_inf_ar @ c_held_ar5.T + r_held_57) - p_real_held))))
            gram_ar = c0m.observability_gramian_metrics(a_ar5, c_obs_ar5, c_held_ar5, obs_noise, horizons=(15,), top_dim=n_tot)["H15"]
            nis_ar, _ = c0m.kalman_nis_and_blackout_curve(
                obs_anc_all, st[:, n_anc:], mu_h, a_ar5, q_ar5_mix, r_obs_57, n_tot, n_anc, spon_iv, gap_iv, eval_iv, is_arp=True
            )
            rows[name]["arms"][f"C6_b{b}"] = {
                **pred_prob_ar5,
                **assim_ar5,
                "log_psd_rmse": g_free_ar["log_psd_rmse"],
                "acf_rmse": g_free_ar["acf_rmse"],
                "spatial_cov_rmse": g_free_ar["spatial_cov_rmse"],
                "filter_init_log_psd_rmse": g_finit_ar["log_psd_rmse"],
                "filter_init_acf_rmse": g_finit_ar["acf_rmse"],
                "filter_init_spatial_cov_rmse": g_finit_ar["spatial_cov_rmse"],
                "stationary_cov_vs_real_rmse": stat_real_ar,
                "stat_cov_fit_err": float(np.linalg.norm(p_inf_ar[:n_tot, :n_tot] - gamma_mix_mom[0], ord="fro") / (np.linalg.norm(gamma_mix_mom[0], ord="fro") + 1e-12)),
                "yw_model_rel_err": float(np.linalg.norm((a_ar5 @ p_inf_ar)[:n_tot, :n_tot] - gamma_mix_mom[1], ord="fro") / (np.linalg.norm(gamma_mix_mom[1], ord="fro") + 1e-12)),
                "mean_nis": nis_ar["mean_nis"],
                "probe_mse_over_post_var": nis_ar["probe_mse_over_post_var"],
                "recovery_half_life_s": nis_ar["recovery_half_life_s"],
                "log_decay_slope_15s": nis_ar["log_decay_slope_15s"],
                "rho_m": float(zsm.spectral_radius(a_ar5)),
                "max_sv_h30": max_transient_sv(a_ar5, horizon=30),
                "gram_h15_pr_eff_rank": gram_ar["pr_eff_rank"],
                "gram_h15_near_unobs": gram_ar["near_unobs_count"],
                "gram_h15_probe_obs_trace": gram_ar["probe_obs_trace"],
                "data_loss_opt": 0.0,
                "kkt_res": 0.0,
                "converged": 1.0,
                "s_rel_strength": 0.0,
                "q_xi_trace_ratio": 1.0,
            }

            # Loop memory dimensions m for C1, C2, C3, C4, C5
            for m_dim in m_dims:
                c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
                c_obs_aug[:, :n_anc] = np.eye(n_anc)
                c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
                c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

                rng_u = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 60 + m_dim])
                z0_aug = np.hstack([z0_57, rng_u.standard_normal((n_roll, m_dim))])
                eq_aug = np.concatenate([eq_57, rng_u.standard_normal((n_roll, len_g, m_dim))], axis=-1)

                for arm_type, free_tag, joint_tag in (
                    ("unidir", f"C1_m{m_dim}_b{b}", f"C2_m{m_dim}_b{b}"),
                    ("bidir", f"C3_m{m_dim}_b{b}", f"C4_m{m_dim}_b{b}"),
                ):
                    _, _, _, a_arm, q_ref_arm, st_diag = select_c1_arm_oof_cv(
                        arm_type, st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
                        mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
                    )
                    stab_audit.setdefault(f"{arm_type}_m{m_dim}_b{b}", []).append({"fish": name, **st_diag})

                    q_free_opt, d_free = solve_aug_lyapunov_q_gll(
                        a_arm, gamma_mix_mom, w_mom, q_ref_arm, dim_z=n_tot, mode="free_block",
                        lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m
                    )
                    q_joint_opt, d_joint = solve_aug_lyapunov_q_gll(
                        a_arm, gamma_mix_mom, w_mom, q_ref_arm, dim_z=n_tot, mode="full_joint",
                        lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m,
                        q_warm_start=q_free_opt
                    )
                    ker_d = memory_kernel_norms(a_arm, dim_z=n_tot, horizons=(0, 1, 2, 5))

                    for a_tag, q_opt, d_opt in ((free_tag, q_free_opt, d_free), (joint_tag, q_joint_opt, d_joint)):
                        res_m, _ = _evaluate_dense_unified_arm(
                            st, mu_h, real_spon_held, p_real_held, a_arm, q_opt, a_arm, q_opt, a_arm, q_opt,
                            c_obs_aug, c_held_aug, r_obs_57, r_held_57, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                            h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_aug, eq_aug, er_19, gamma_mix_mom
                        )
                        res_m.update(
                            {
                                "data_loss_opt": d_opt["data_loss_opt"],
                                "kkt_res": d_opt["kkt_res"],
                                "converged": 1.0 if d_opt["converged"] else 0.0,
                                "s_rel_strength": d_opt["s_rel_strength"],
                                "q_xi_trace_ratio": d_opt["q_xi_trace_ratio"],
                                **ker_d,
                            }
                        )
                        rows[name]["arms"][a_tag] = res_m
                        all_rho_ok &= res_m["rho_m"] <= cap + 1e-9
                        all_sv_ok &= res_m["max_sv_h30"] <= sv_cap + 1e-6

                # C5: capacity-matched free (57+m)-D linear SSM + warm-started full joint Q
                _, _, _, a_c5, q_ref_c5, st_c5 = select_c1_arm_oof_cv(
                    "free", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
                    mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
                )
                stab_audit.setdefault(f"free_m{m_dim}_b{b}", []).append({"fish": name, **st_c5})
                q_c5_warm, _ = solve_aug_lyapunov_q_gll(
                    a_c5, gamma_mix_mom, w_mom, q_ref_c5, dim_z=n_tot, mode="free_block",
                    lam=opt_lam, min_eig=opt_min_eig, maxiter=200, tol=spg_tol, nonmonotone_m=nm_m
                )
                q_c5_opt, d_c5 = solve_aug_lyapunov_q_gll(
                    a_c5, gamma_mix_mom, w_mom, q_ref_c5, dim_z=n_tot, mode="full_joint",
                    lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m,
                    q_warm_start=q_c5_warm
                )
                res_c5, _ = _evaluate_dense_unified_arm(
                    st, mu_h, real_spon_held, p_real_held, a_c5, q_c5_opt, a_c5, q_c5_opt, a_c5, q_c5_opt,
                    c_obs_aug, c_held_aug, r_obs_57, r_held_57, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                    h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_aug, eq_aug, er_19, gamma_mix_mom
                )
                res_c5.update(
                    {
                        "data_loss_opt": d_c5["data_loss_opt"],
                        "kkt_res": d_c5["kkt_res"],
                        "converged": 1.0 if d_c5["converged"] else 0.0,
                        "s_rel_strength": d_c5["s_rel_strength"],
                        "q_xi_trace_ratio": d_c5["q_xi_trace_ratio"],
                        **memory_kernel_norms(a_c5, dim_z=n_tot, horizons=(0, 1, 2, 5)),
                    }
                )
                rows[name]["arms"][f"C5_m{m_dim}_b{b}"] = res_c5
                all_rho_ok &= res_c5["rho_m"] <= cap + 1e-9
                all_sv_ok &= res_c5["max_sv_h30"] <= sv_cap + 1e-6

        print(f"[Z-Pool-Gen3-C1] fish {f_idx + 1}/{len(fish)} ({name}) done in {time.time() - t_fish:.1f}s", flush=True)

    summary_arms: dict[str, dict] = {}
    all_arms = sorted({k for r in rows.values() for k in r["arms"]})
    for arm in all_arms:
        summary_arms[arm] = {}
        for mk in sorted(rows[fish[0]]["arms"][arm]):
            vals = np.array([float(rows[f]["arms"][arm][mk]) for f in fish], dtype=float)
            summary_arms[arm][mk] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    contrasts: dict[str, dict] = {}
    metrics_cmp = (
        "spon_mean_rmse", "tran_mean_rmse", "spon_joint_nll", "tran_joint_nll",
        "log_psd_rmse", "acf_rmse", "spatial_cov_rmse", "filter_init_spatial_cov_rmse",
        "online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_sync",
        "data_loss_opt", "yw_model_rel_err", "mean_nis", "probe_mse_over_post_var",
    )
    for sl in slices:
        b = int(sl["budget_s"])
        for m_dim in [int(m) for m in sl["memory_dims"]]:
            pairs = [
                (f"C1_m{m_dim}_b{b}", f"C0_unif_b{b}"),
                (f"C1_m{m_dim}_b{b}", f"C0_emp_b{b}"),
                (f"C2_m{m_dim}_b{b}", f"C1_m{m_dim}_b{b}"),
                (f"C3_m{m_dim}_b{b}", f"C1_m{m_dim}_b{b}"),
                (f"C4_m{m_dim}_b{b}", f"C2_m{m_dim}_b{b}"),
                (f"C4_m{m_dim}_b{b}", f"C3_m{m_dim}_b{b}"),
                (f"C4_m{m_dim}_b{b}", f"C0_unif_b{b}"),
                (f"C4_m{m_dim}_b{b}", f"C0_emp_b{b}"),
                (f"C4_m{m_dim}_b{b}", f"C5_m{m_dim}_b{b}"),
                (f"C4_m{m_dim}_b{b}", f"C6_b{b}"),
            ]
            for cand, ref in pairs:
                for mk in metrics_cmp:
                    contrasts[f"{cand}_vs_{ref}@{mk}"] = _pair_contrast(rows, cand, ref, mk, lower_better=True)

    stab_summary = {
        k: {
            "total": len(v),
            "triggered": sum(1 for d in v if d["triggered"]),
            "min_gamma": float(min(d["gamma"] for d in v)),
            "max_rho_stab": float(max(d["rho_stab"] for d in v)),
            "max_sv_h30": float(max(d["max_sv_h30"] for d in v)),
            "cand_hist": {c: sum(1 for d in v if d["cand"] == c) for c in sorted({d["cand"] for d in v})},
        }
        for k, v in sorted(stab_audit.items())
    }

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "all_spectral_radii_bounded": all_rho_ok,
            "all_transient_bounded": all_sv_ok,
        },
        "admission": admission or {},
        "stability_and_cv_summary": stab_summary,
        "summary_arms": summary_arms,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261233)
    dim, m_dim = 6, 2
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.30 * rng.normal(size=(dim, m_dim))
    c_raw = 0.45 * rng.normal(size=(m_dim, dim))
    f = zsm.stabilize(0.32 * rng.normal(size=(m_dim, m_dim)), cap=0.80)

    # Check bidirectional stabilizer on an unstable coupled system
    m_stab, sdiag = stabilize_bidirectional_fixed_a(a, b, 2.5 * c_raw, f, cap=0.95, transient_sv_cap=10.0)
    k_norms = memory_kernel_norms(m_stab, dim_z=dim, horizons=(0, 1))

    # Check warm-started GLL SPG guarantees L(C4) <= L(C3)
    q_m = rng.normal(size=(dim + m_dim, 16))
    q_true = zgcm.project_psd((q_m @ q_m.T) / 16.0 + 0.05 * np.eye(dim + m_dim), min_eig=0.02)
    lyap = _FastLyapunovSolver(m_stab)
    p_true = lyap.solve_forward(q_true)
    lags = (0, 1, 2, 5)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = {}
    ak = np.eye(dim + m_dim)
    for k in range(6):
        if k in lags:
            gammas[k] = (ak @ p_true)[:dim, :dim]
        ak = ak @ m_stab

    q_c3, d_c3 = solve_aug_lyapunov_q_gll(m_stab, gammas, weights, np.eye(dim + m_dim), dim_z=dim, mode="free_block", lam=0.0, maxiter=300, tol=1e-7)
    q_c4, d_c4 = solve_aug_lyapunov_q_gll(m_stab, gammas, weights, np.eye(dim + m_dim), dim_z=dim, mode="full_joint", lam=0.0, maxiter=300, tol=1e-7, q_warm_start=q_c3)
    return {
        "stab_triggered": sdiag["triggered"],
        "stab_rho": sdiag["rho_stab"],
        "stab_max_sv_h30": sdiag["max_sv_h30"],
        "kernel_rel_norm_j0": k_norms["kernel_rel_norm_j0"],
        "loss_c3": float(d_c3["data_loss_opt"]),
        "loss_c4": float(d_c4["data_loss_opt"]),
        "c4_le_c3": bool(d_c4["data_loss_opt"] <= d_c3["data_loss_opt"] + 1e-10),
    }
