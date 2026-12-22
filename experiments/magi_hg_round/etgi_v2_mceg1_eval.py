"""Independent Branched Sequential Conditional H=8 Defensive-Mixture SMC (etgi_v2_mceg1).

Replaces open-loop path importance weighting (which collapsed to ESS=1 on CSH_ZAD_029 d=8 gap240)
with the exact chain-rule sequential conditional decomposition:
    log p(y_{t:t+7} | H_{t-1}) = sum_{k=0}^{7} log p(y_{t+k} | H_{t-1}, y_{t:t+k-1}).
At each origin t BEFORE updating the main filter, we clone Z_br = Z.copy() with a dedicated
CRN stream rng_br, step through k=0..7 using EV4._defensive_mix_update, and discard Z_br/rng_br
so the main filter state and rng streams are untouched (zero contamination, zero future leakage).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit, gammaln

from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_ext1_common as E1C
from experiments.magi_hg_round import etgi_v2_mceg1_common as CM
from experiments.magi_hg_round import etgi_v2_mceg1_engine as MCE
from experiments.magi_hg_round import etgi_v2_real1_common as R1C
from experiments.magi_hg_round import etgi_v2_real4_common as R4C
from experiments.magi_hg_round import etgi_v2_real4_eval as EV4

LOG_W_LAP = math.log(CM.DEF_MIX_W_LAP)
LOG_W_PRIOR = math.log(CM.DEF_MIX_W_PRIOR)


def _mode_obj_1step(
    m: np.ndarray,
    mu_bar: np.ndarray,
    P_inv: np.ndarray,
    yt: np.ndarray,
    C: np.ndarray,
    b: np.ndarray,
    logdt: float,
    is_nb: bool,
    rv: np.ndarray | None,
    lrv: np.ndarray | None,
    cap: float,
) -> float:
    dm = m - mu_bar
    f = 0.5 * float(dm @ (P_inv @ dm))
    ll = np.minimum(logdt + C @ m + b, cap)
    if not is_nb:
        f += float(np.sum(np.exp(ll) - yt * ll))
    else:
        diff = ll - lrv
        f += float(np.sum((yt + rv) * np.logaddexp(0.0, diff) - yt * diff))
    return f


def _defensive_mix_update_damped(
    mu_p: np.ndarray,
    P_inv: np.ndarray,
    L_prior: np.ndarray,
    ld_prior: float,
    yt: np.ndarray,
    C: np.ndarray,
    b: np.ndarray,
    logdt: float,
    is_nb: bool,
    rv: np.ndarray | None,
    lrv: np.ndarray | None,
    y_lf_row: np.ndarray,
    y_ct: float,
    rng: np.random.Generator,
    cap: float,
):
    """Exact unbiased IS update via 2-component Defensive Mixture (0.85 Lap + 0.15 Prior)
    with Armijo-damped Newton mode finding (eliminates period-2 limit cycles on sharp bursts).
    """
    P, d = mu_p.shape
    mu_bar = np.mean(mu_p, axis=0)
    m = mu_bar.copy()
    fm = _mode_obj_1step(m, mu_bar, P_inv, yt, C, b, logdt, is_nb, rv, lrv, cap)
    for _ in range(15):
        ll_m = np.minimum(logdt + C @ m + b, cap)
        if not is_nb:
            lam_m = np.exp(ll_m)
            d1 = lam_m - yt
            d2 = lam_m
        else:
            p_nb = expit(ll_m - lrv)
            d1 = (yt + rv) * p_nb - yt
            d2 = (yt + rv) * (p_nb * (1.0 - p_nb))
        g_tot = P_inv @ (m - mu_bar) + C.T @ d1
        H_tot = P_inv + C.T @ (d2[:, None] * C)
        H_tot = 0.5 * (H_tot + H_tot.T)
        try:
            step = np.linalg.solve(H_tot, g_tot)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        nrm = float(np.max(np.abs(step)))
        if nrm < 1.0e-8:
            break
        if nrm > 5.0:
            step = step * (5.0 / nrm)
        gTs = float(np.dot(g_tot, step))
        if gTs <= 0.0:
            break
        alpha = 1.0
        accepted = False
        for _bt in range(12):
            cand = m - alpha * step
            fc = _mode_obj_1step(cand, mu_bar, P_inv, yt, C, b, logdt, is_nb, rv, lrv, cap)
            if math.isfinite(fc) and fc <= fm - 1.0e-4 * alpha * gTs + 1.0e-12 * max(1.0, abs(fm)):
                m = cand
                fm = fc
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    ll_m = np.minimum(logdt + C @ m + b, cap)
    if not is_nb:
        lam_m = np.exp(ll_m)
        g_obs = C.T @ (lam_m - yt)
        H_obs = C.T @ (lam_m[:, None] * C)
    else:
        p_nb = expit(ll_m - lrv)
        g_obs = C.T @ ((yt + rv) * p_nb - yt)
        H_obs = C.T @ (((yt + rv) * p_nb * (1.0 - p_nb))[:, None] * C)
    Lam_q = 0.5 * ((P_inv + H_obs) + (P_inv + H_obs).T)
    Sig_q = np.linalg.inv(Lam_q)
    Sig_q = 0.5 * (Sig_q + Sig_q.T)
    try:
        L_sig = np.linalg.cholesky(Sig_q)
    except np.linalg.LinAlgError:
        L_sig = np.linalg.cholesky(Sig_q + 1.0e-10 * np.eye(d))
    ld_sig = 2.0 * float(np.sum(np.log(np.diag(L_sig))))
    rhs = mu_p @ P_inv + (H_obs @ m - g_obs)[None, :]
    m_p = rhs @ Sig_q

    u_mix = rng.random(P)
    eps = rng.standard_normal((P, d))
    is_prior = u_mix < CM.DEF_MIX_W_PRIOR
    Z_new = np.where(is_prior[:, None], mu_p + eps @ L_prior.T, m_p + eps @ L_sig.T)

    dz_p = Z_new - mu_p
    dz_l = Z_new - m_p
    log_prior = -0.5 * (ld_prior + np.sum((dz_p @ P_inv) * dz_p, axis=1))
    log_lap = -0.5 * (ld_sig + np.sum((dz_l @ Lam_q) * dz_l, axis=1))
    log_q_mix = np.logaddexp(LOG_W_LAP + log_lap, LOG_W_PRIOR + log_prior)

    ll_raw = logdt + Z_new @ C.T + b[None, :]
    if not is_nb:
        log_lik, n_cap_lik = EV4._pois_loglik_vec(ll_raw, yt, y_ct, cap)
    else:
        log_lik, n_cap_lik = EV4._nb_loglik_vec_stab(ll_raw, yt, rv, lrv, y_lf_row, y_ct, cap)

    lw = log_prior + log_lik - log_q_mix
    mx = float(np.max(lw))
    w = np.exp(lw - mx)
    s = float(np.sum(w))
    inc = mx + math.log(max(s, 1.0e-300) / float(P))
    w /= max(s, 1.0e-300)
    ess = 1.0 / float(np.sum(w * w))
    u0 = rng.random() / float(P)
    cdf = np.cumsum(w)
    pts = u0 + np.arange(P, dtype=np.float64) / float(P)
    Z_res = Z_new[np.clip(np.searchsorted(cdf, pts), 0, P - 1)]
    return Z_res, inc, ess, n_cap_lik


def _exact_1d_grid_h8_seq_nll(
    Y: np.ndarray,
    p1: dict[str, Any],
    dt: float,
    origins: list[int],
    H_max: int = 8,
    zmax: float = R1C.GRID_ZMAX,
    G: int = R1C.GRID_G,
) -> dict[str, Any]:
    Ya = np.asarray(Y, dtype=np.float64)
    T, M = Ya.shape
    A = float(p1["A"])
    Q = max(1.0 - A * A, 1.0e-15)
    C = np.asarray(p1["C"], dtype=np.float64)
    b = np.asarray(p1["b"], dtype=np.float64)
    rv = np.asarray(p1["r"], dtype=np.float64)
    z_grid = G1.make_grid(zmax, G)
    eta = z_grid[:, None] * C[None, :] + b[None, :]
    loglam = math.log(float(dt)) + np.minimum(eta, R1C.ETA_EXP_CAP)
    diff = loglam - np.log(rv)[None, :]
    log_p = -np.logaddexp(0.0, -diff)
    log_q = -np.logaddexp(0.0, diff)
    ll_tab = np.ascontiguousarray((Ya @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
    y_lf = gammaln(Ya + 1.0)
    y_c_row = np.sum(y_lf + gammaln(rv)[None, :] - gammaln(Ya + rv[None, :]), axis=1)
    T_mat, pi0, _, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, 1.0)
    T_c = np.ascontiguousarray(T_mat)
    pi0_c = np.ascontiguousarray(pi0)

    ll_full, _, bm_full = G1._hmm_fwd_only_numba(ll_tab, T_c, pi0_c)
    if bm_full > R1C.GRID_BOUNDARY_MASS_TOL and G < R1C.GRID_G_REF:
        return _exact_1d_grid_h8_seq_nll(Ya, p1, dt, origins, H_max=H_max, zmax=2.0 * zmax, G=R1C.GRID_G_REF)

    h8_nlls = []
    for t in origins:
        ll_hi, _, _ = G1._hmm_fwd_only_numba(np.ascontiguousarray(ll_tab[:t + H_max]), T_c, pi0_c)
        if t > 0:
            ll_lo, _, _ = G1._hmm_fwd_only_numba(np.ascontiguousarray(ll_tab[:t]), T_c, pi0_c)
        else:
            ll_lo = 0.0
        ll_cond = (ll_hi - ll_lo) - float(np.sum(y_c_row[t:t + H_max]))
        h8_nlls.append(-ll_cond / float(H_max * M))
    return {
        "eval_nll_1step": float(-(ll_full - float(np.sum(y_c_row))) / float(T * M)),
        "h8_seq_nll": float(np.mean(h8_nlls)),
        "max_boundary_mass": float(bm_full),
        "grid_G": int(G),
    }


def _smc_def_pass_seq(
    Y: np.ndarray,
    p: dict[str, Any],
    family: str,
    dt: float,
    crn_key: tuple[Any, ...],
    seed_idx: Any,
    n_particles: int,
    detailed: bool = False,
    enable_h8_seq: bool = True,
) -> dict[str, Any]:
    """Defensive-Mixture SMC pass with independent branched sequential H=8 decomposition."""
    T, M = Y.shape
    A = np.asarray(p["A"], dtype=np.float64)
    Q = 0.5 * (np.asarray(p["Q"], dtype=np.float64) + np.asarray(p["Q"], dtype=np.float64).T)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    d = A.shape[0]
    invQ = np.linalg.inv(Q)
    Lq = np.linalg.cholesky(Q)
    ldQ = 2.0 * float(np.sum(np.log(np.diag(Lq))))
    Id = np.eye(d, dtype=np.float64)
    logdt = math.log(float(dt))
    cap = CM.SMC_LOG_RATE_CAP
    is_nb = family == "nb"
    y_lf = gammaln(Y + 1.0)
    if is_nb:
        rv = np.asarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        y_c = np.sum(y_lf + gammaln(rv)[None, :] - gammaln(Y + rv[None, :]), axis=1)
    else:
        rv = lrv = None
        y_c = np.sum(y_lf, axis=1)

    # Strict CRN independent of arm/condition name
    rng = np.random.default_rng(R4C.real4_seed("smc_def_crn", *crn_key, seed_idx, n_particles))
    rng_pred = np.random.default_rng(R4C.real4_seed("smc_def_pred", *crn_key, seed_idx, n_particles))
    rng_pit = np.random.default_rng(R4C.real4_seed("smc_def_pit", *crn_key, seed_idx))

    burn = CM.EVAL_BURNIN
    H_max = max(CM.MULTISTEP_HORIZONS)
    origins = set(range(burn, T - H_max + 1, CM.MULTISTEP_STEP))

    cond_cov_acc = np.zeros((M, M), dtype=np.float64)
    res_list = []
    pit_list = []
    cond_z0_acc = np.zeros(M, dtype=np.float64)
    cond_tails_acc = {k: np.zeros(M, dtype=np.float64) for k in CM.TAILS_250MS}
    zscore_var_acc = np.zeros(M, dtype=np.float64)
    ms_nll_seq = {h: [] for h in CM.MULTISTEP_HORIZONS}
    h8_seq_ess_steps: list[float] = []
    cum8_pred_cov_acc = np.zeros((M, M), dtype=np.float64)
    cum8_obs_sums = []
    cum8_pred_means = []
    n_post = 0
    n_cap_lik = 0
    n_cap_mom = 0

    Z = np.zeros((n_particles, d), dtype=np.float64)
    ll = 0.0
    min_ess = float(n_particles)
    sum_ess = 0.0

    for t in range(T):
        # Independent branched sequential conditional decomposition BEFORE main-filter update
        if enable_h8_seq and t in origins:
            Z_br = Z.copy()
            rng_br = np.random.default_rng(CM.mceg1_seed("h8_branch", *crn_key, seed_idx, n_particles, t))
            ll_br = 0.0
            for k in range(H_max):
                tk = t + k
                if tk == 0:
                    mu_pb = np.zeros((n_particles, d), dtype=np.float64)
                    Pi_b = Id; Lb = Id; ld_b = 0.0
                else:
                    mu_pb = Z_br @ A.T
                    Pi_b = invQ; Lb = Lq; ld_b = ldQ
                Z_br, inc_b, ess_b, nc_b = _defensive_mix_update_damped(
                    mu_pb, Pi_b, Lb, ld_b, Y[tk], C, b, logdt, is_nb, rv, lrv,
                    y_lf[tk], float(y_c[tk]), rng_br, cap,
                )
                ll_br += inc_b
                n_cap_lik += nc_b
                h8_seq_ess_steps.append(float(ess_b))
                kk = k + 1
                if kk in ms_nll_seq:
                    ms_nll_seq[kk].append(-ll_br / float(kk * M))

        if t == 0:
            mu_p = np.zeros((n_particles, d), dtype=np.float64)
            P_inv = Id; L_prior = Id; ld_p = 0.0
        else:
            mu_p = Z @ A.T
            P_inv = invQ; L_prior = Lq; ld_p = ldQ

        need_pred = detailed and ((t in origins) or (t >= burn))
        if need_pred:
            Z_pred = mu_p + rng_pred.standard_normal((n_particles, d)) @ L_prior.T
            ll_p_raw = logdt + Z_pred @ C.T + b[None, :]
            if t >= burn:
                n_cap_mom += int(np.sum(ll_p_raw > cap))
            lam_p = np.exp(np.minimum(ll_p_raw, cap))

        if detailed and t >= burn:
            mu_t = np.mean(lam_p, axis=0)
            res_t = Y[t] - mu_t
            res_list.append(res_t)
            lam_c = lam_p - mu_t[None, :]
            cov_lam = (lam_c.T @ lam_c) / float(n_particles)
            diag_noise = mu_t.copy()
            if is_nb:
                diag_noise = diag_noise + np.mean(lam_p * lam_p, axis=0) / rv
            cov_pred = cov_lam + np.diag(diag_noise)
            cond_cov_acc += cov_pred
            zscore_var_acc += (res_t * res_t) / np.maximum(np.diag(cov_pred), 1.0e-12)
            if not is_nb:
                cond_z0_acc += np.mean(np.exp(-np.minimum(lam_p, 700.0)), axis=0)
                for k in CM.TAILS_250MS:
                    cond_tails_acc[k] += 1.0 - np.mean(EV4._poisson_cdf_exact(k - 1, lam_p), axis=0)
            else:
                q_nb = rv[None, :] / (lam_p + rv[None, :])
                cond_z0_acc += np.mean(np.power(np.maximum(q_nb, 1.0e-300), rv[None, :]), axis=0)
                for k in CM.TAILS_250MS:
                    tk_m = np.empty(M, dtype=np.float64)
                    for j in range(M):
                        tk_m[j] = 1.0 - float(np.mean(EV4._nb_cdf_exact(k - 1, lam_p[:, j], float(rv[j]))))
                    cond_tails_acc[k] += tk_m
            pit_t = np.empty(M, dtype=np.float64)
            for j in range(M):
                yj = int(Y[t, j])
                if not is_nb:
                    F_hi = float(np.mean(EV4._poisson_cdf_exact(yj, lam_p[:, j])))
                    F_lo = 0.0 if yj == 0 else float(np.mean(EV4._poisson_cdf_exact(yj - 1, lam_p[:, j])))
                else:
                    rj = float(rv[j])
                    F_hi = float(np.mean(EV4._nb_cdf_exact(yj, lam_p[:, j], rj)))
                    F_lo = 0.0 if yj == 0 else float(np.mean(EV4._nb_cdf_exact(yj - 1, lam_p[:, j], rj)))
                pit_t[j] = F_lo + rng_pit.random() * max(F_hi - F_lo, 0.0)
            pit_list.append(pit_t)
            n_post += 1

        # Open-loop cumulative predictive covariance diagnostic (unchanged, zero future leakage)
        if detailed and t in origins:
            Z_ol = Z_pred.copy()
            sum_lam = np.zeros((n_particles, M), dtype=np.float64)
            sum_var_noise = np.zeros(M, dtype=np.float64)
            for h in range(H_max):
                if h > 0:
                    Z_ol = Z_ol @ A.T + rng_pred.standard_normal((n_particles, d)) @ Lq.T
                ll_h_raw = logdt + Z_ol @ C.T + b[None, :]
                n_cap_mom += int(np.sum(ll_h_raw > cap))
                lam_h = np.exp(np.minimum(ll_h_raw, cap))
                if not is_nb:
                    sum_var_noise += np.mean(lam_h, axis=0)
                else:
                    sum_var_noise += np.mean(lam_h, axis=0) + np.mean(lam_h * lam_h, axis=0) / rv
                sum_lam += lam_h
            mu_s = np.mean(sum_lam, axis=0)
            sc = sum_lam - mu_s[None, :]
            cum8_pred_cov_acc += (sc.T @ sc) / float(n_particles) + np.diag(sum_var_noise)
            cum8_pred_means.append(mu_s)
            cum8_obs_sums.append(np.sum(Y[t:t + H_max], axis=0))

        Z, inc, ess, nc_upd = _defensive_mix_update_damped(
            mu_p, P_inv, L_prior, ld_p, Y[t], C, b, logdt, is_nb, rv, lrv,
            y_lf[t], float(y_c[t]), rng, cap,
        )
        n_cap_lik += nc_upd
        ll += inc
        if ess < min_ess:
            min_ess = ess
        sum_ess += ess

    base = {
        "eval_nll": float(-ll / float(T * M)),
        "h8_nll": (float(np.mean(ms_nll_seq[H_max])) if (enable_h8_seq and ms_nll_seq[H_max]) else None),
        "h8_seq_ess_min": (float(np.min(h8_seq_ess_steps)) if h8_seq_ess_steps else None),
        "h8_seq_ess_med": (float(np.median(h8_seq_ess_steps)) if h8_seq_ess_steps else None),
        "min_ess": float(min_ess),
        "mean_ess": float(sum_ess / float(T)),
        "n_cap_hit_lik": int(n_cap_lik),
        "n_cap_hit_mom": int(n_cap_mom),
    }
    if not detailed:
        return base

    res_arr = np.asarray(res_list, dtype=np.float64)
    res_mean = np.mean(res_arr, axis=0)
    res_c = res_arr - res_mean[None, :]
    emp_res_cov = (res_c.T @ res_c) / float(n_post)
    emp_res_unc = (res_arr.T @ res_arr) / float(n_post)
    pred_cond_cov = cond_cov_acc / float(n_post)

    pit_arr = np.asarray(pit_list, dtype=np.float64).reshape(-1)
    hist, _ = np.histogram(pit_arr, bins=10, range=(0.0, 1.0), density=False)
    hist_l1 = float(np.sum(np.abs(hist / float(pit_arr.size) - 0.1)))
    emp_post = Y[burn:]
    cond_z0_mae = float(np.mean(np.abs(cond_z0_acc / float(n_post) - np.mean(emp_post == 0.0, axis=0))))
    cond_tail_mae = {
        str(k): float(np.mean(np.abs(cond_tails_acc[k] / float(n_post) - np.mean(emp_post >= float(k), axis=0))))
        for k in CM.TAILS_250MS
    }

    obs_s = np.asarray(cum8_obs_sums, dtype=np.float64)
    pred_ms = np.asarray(cum8_pred_means, dtype=np.float64)
    ds = obs_s - pred_ms
    ds_mean = np.mean(ds, axis=0)
    dc = ds - ds_mean[None, :]
    emp_cum8_cov = (dc.T @ dc) / float(obs_s.shape[0])
    emp_cum8_unc = (ds.T @ ds) / float(obs_s.shape[0])
    pred_cum8_cov = cum8_pred_cov_acc / float(obs_s.shape[0])

    base.update({
        "multistep_nll_seq": {str(h): (float(np.mean(ms_nll_seq[h])) if ms_nll_seq[h] else None) for h in CM.MULTISTEP_HORIZONS},
        "n_origins": int(obs_s.shape[0]),
        "cond_cov_frob_rel": EV4._safe_rel_frob(pred_cond_cov, emp_res_cov),
        "cond_unc_cov_frob_rel": EV4._safe_rel_frob(pred_cond_cov, emp_res_unc),
        "cond_mean_bias_frac": EV4._mean_bias_frac(res_mean, emp_res_unc),
        "cond_mean_bias_l2": float(np.linalg.norm(res_mean)),
        "cond_var_ratio_med": float(np.median(np.diag(pred_cond_cov) / np.maximum(np.diag(emp_res_cov), 1.0e-12))),
        "cond_unc_var_ratio_med": float(np.median(np.diag(pred_cond_cov) / np.maximum(np.diag(emp_res_unc), 1.0e-12))),
        "cond_zscore_var_med": float(np.median(zscore_var_acc / float(n_post))),
        "cum8_cov_frob_rel": EV4._safe_rel_frob(pred_cum8_cov, emp_cum8_cov),
        "cum8_unc_cov_frob_rel": EV4._safe_rel_frob(pred_cum8_cov, emp_cum8_unc),
        "cum8_mean_bias_frac": EV4._mean_bias_frac(ds_mean, emp_cum8_unc),
        "cum8_mean_bias_l2": float(np.linalg.norm(ds_mean)),
        "cum8_var_med_rel": float(np.median(np.abs(np.diag(pred_cum8_cov) - np.diag(emp_cum8_cov)) / np.maximum(np.diag(emp_cum8_cov), 1.0e-12))),
        "pit_ks_stat": EV4._ks_uniform(pit_arr),
        "pit_hist10_l1": hist_l1,
        "pit_cov90": float(np.mean((pit_arr >= 0.05) & (pit_arr <= 0.95))),
        "pit_mean": float(np.mean(pit_arr)),
        "pit_std": float(np.std(pit_arr)),
        "cond_zero_rate_mae": cond_z0_mae,
        "cond_tail_mae": cond_tail_mae,
    })
    return base


def eval_nd_mceg(
    Y_eval: np.ndarray,
    p: dict[str, Any],
    dt: float,
    eval_stats: dict[str, Any],
    fit_stats: dict[str, Any],
    budget: dict[str, Any],
    crn_key: tuple[Any, ...],
    rollout_seed_key: tuple[Any, ...],
    smc_particles: int = CM.SMC_PARTICLES,
    smc_ref_particles: int = CM.SMC_REF_PARTICLES,
    smc_seeds: tuple[int, ...] = CM.SMC_SEEDS,
    n_rollouts: int = CM.N_ROLLOUTS,
) -> dict[str, Any]:
    passes = [
        _smc_def_pass_seq(Y_eval, p, "nb", dt, crn_key, sd, smc_particles, detailed=(i == 0), enable_h8_seq=True)
        for i, sd in enumerate(smc_seeds)
    ]
    det = passes[0]
    s_ref = _smc_def_pass_seq(Y_eval, p, "nb", dt, crn_key, "ref", smc_ref_particles, detailed=False, enable_h8_seq=True)

    nlls = [float(x["eval_nll"]) for x in passes]
    h8s = [float(x["h8_nll"]) for x in passes]
    mean_nll = float(np.mean(nlls))
    std_nll = float(np.std(nlls, ddof=1)) if len(nlls) > 1 else 0.0
    mc_se_nll = float(std_nll / math.sqrt(float(len(nlls)))) if len(nlls) > 1 else 0.0
    mean_h8 = float(np.mean(h8s))
    std_h8 = float(np.std(h8s, ddof=1)) if len(h8s) > 1 else 0.0
    mc_se_h8 = float(std_h8 / math.sqrt(float(len(h8s)))) if len(h8s) > 1 else 0.0

    min_ess = min(float(x["min_ess"]) for x in passes)
    mean_ess = float(np.mean([float(x["mean_ess"]) for x in passes]))
    h8_ess_min = min(float(x["h8_seq_ess_min"]) for x in passes)
    h8_ess_med = float(np.median([float(x["h8_seq_ess_med"]) for x in passes]))
    cap_lik_tot = int(sum(int(x["n_cap_hit_lik"]) for x in passes) + int(s_ref["n_cap_hit_lik"]))
    cap_mom_tot = int(det["n_cap_hit_mom"])

    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64)
    d = A.shape[0]
    mm = MCE.moment_metrics_general_gauge(A, Q, C, b, rv, dt, P_inf=np.eye(d), budget=budget)
    diag_cc = mm["K_diag"]
    mu_exp = mm["log_mu"]
    ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
    ft_cov = np.asarray(fit_stats["cov"], dtype=np.float64)
    ev_var = np.diag(ev_cov)
    ft_var = np.diag(ft_cov)
    ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)

    if float(np.max(mu_exp)) > 200.0:
        stat_block: dict[str, Any] = {
            "overflow": True,
            "max_K_jj": float(mm["max_K_jj"]),
            "max_rse_50k": mm["max_rse_50k"],
            "max_log10_rse_50k": float(mm["max_log10_rse_50k"]),
            "r_infeasible_count": int(mm["r_infeasible_count"]),
        }
    else:
        mu = np.exp(mu_exp)
        mu_mu = np.outer(mu, mu)
        cov0 = mu_mu * np.expm1(np.minimum(C @ C.T, 200.0)) + np.diag(mu)
        cov0 = cov0 + np.diag((mu * mu) * np.exp(np.minimum(diag_cc, 200.0)) / rv)
        var0 = np.diag(cov0)
        fano0 = var0 / np.maximum(mu, 1.0e-300)
        lag_rels = {}
        for k in CM.LAGS:
            Ak = np.linalg.matrix_power(A, int(k))
            lk = mu_mu * np.expm1(np.minimum(C @ Ak @ C.T, 200.0))
            lag_rels[str(k)] = EV4._safe_rel_frob(lk, np.asarray(eval_stats["lag_covs"][str(k)], dtype=np.float64))
        mask_f = ev_fano > 1.0e-12
        stat_block = {
            "overflow": False,
            "max_K_jj": float(mm["max_K_jj"]),
            "max_rse_50k": mm["max_rse_50k"],
            "max_log10_rse_50k": float(mm["max_log10_rse_50k"]),
            "r_infeasible_count": int(mm["r_infeasible_count"]),
            "cov_frob_rel_eval": EV4._safe_rel_frob(cov0, ev_cov),
            "cov_frob_rel_fit": EV4._safe_rel_frob(cov0, ft_cov),
            "offdiag_cov_frob_rel_eval": EV4._offdiag_rel_frob(cov0, ev_cov),
            "offdiag_cov_frob_rel_fit": EV4._offdiag_rel_frob(cov0, ft_cov),
            "var_ratio_max_vs_eval": float(np.max(var0 / np.maximum(ev_var, 1.0e-12))),
            "var_ratio_max_vs_fit": float(np.max(var0 / np.maximum(ft_var, 1.0e-12))),
            "var_med_rel_eval": float(np.median(np.abs(var0 - ev_var) / np.maximum(ev_var, 1.0e-12))),
            "mean_med_rel_eval": float(np.median(np.abs(mu - np.asarray(eval_stats["mean"])) / np.maximum(np.asarray(eval_stats["mean"]), 1.0e-12))),
            "fano_med_rel_eval": float(np.median(np.abs(fano0[mask_f] - ev_fano[mask_f]) / ev_fano[mask_f])) if np.any(mask_f) else None,
            "lag_cov_frob_rel_eval": lag_rels,
        }

    roll = EV4._rollout_eval_nd(Y_eval, p, "nb", dt, eval_stats, rollout_seed_key, n_rollouts=n_rollouts)
    skip_det = ("eval_nll", "h8_nll", "h8_seq_ess_min", "h8_seq_ess_med", "min_ess", "mean_ess", "n_cap_hit_lik", "n_cap_hit_mom")
    return {
        "eval_nll": mean_nll,
        "eval_nll_seeds_2048": nlls,
        "eval_nll_std_2048": std_nll,
        "eval_nll_mc_se": mc_se_nll,
        "eval_nll_4096": float(s_ref["eval_nll"]),
        "smc_abs_diff_4096_vs_2048": float(abs(float(s_ref["eval_nll"]) - mean_nll)),
        "h8_nll_mean_2048": mean_h8,
        "h8_nll_seeds_2048": h8s,
        "h8_nll_std_2048": std_h8,
        "h8_nll_mc_se": mc_se_h8,
        "h8_nll_4096": float(s_ref["h8_nll"]),
        "h8_seq_abs_diff_4096_vs_2048": float(abs(float(s_ref["h8_nll"]) - mean_h8)),
        "h8_seq_ess_min": float(h8_ess_min),
        "h8_seq_ess_med": float(h8_ess_med),
        "h8_seq_ess_4096_med": float(s_ref["h8_seq_ess_med"]),
        "smc_min_ess": float(min_ess),
        "smc_mean_ess": float(mean_ess),
        "smc_log_rate_cap_unified": float(CM.SMC_LOG_RATE_CAP),
        "smc_n_cap_hit_lik": cap_lik_tot,
        "smc_n_cap_hit_mom": cap_mom_tot,
        "predictive_and_pit": {k: v for k, v in det.items() if k not in skip_det},
        "stationary": stat_block,
        "rollout": roll,
    }


# ---------------------------------------------------------------------------
# MCEG_ORACLE_SMC: 1D Grid H=8 exact check, zero contamination, CSH d=8 proof
# ---------------------------------------------------------------------------

def run_mceg_oracle_smc(ext_man: dict[str, Any]) -> dict[str, Any]:
    ext1_res = CM.load_json(CM.ROOT / "results/magi_hg/etgi_v2_ext1_results.json")
    H_max = max(CM.MULTISTEP_HORIZONS)

    # (a) Exact 1D Grid H=8 conditional decomposition on ZM_2240 & CSH_ZAD_029 Ext_A_Reg d=1 (T=180)
    grid_checks: dict[str, Any] = {}
    grid_ok = True
    pd_zm = E1C.load_ext_mouse_panel_M("ZM_2240", 8, ext_man)
    Ye_zm = pd_zm["Y_eval_gap60"][:180]
    p1_zm = {
        "A": np.array([[0.85]]), "Q": np.array([[1.0 - 0.85 ** 2]]),
        "C": np.array([[0.5], [-0.4], [0.3], [0.2], [-0.5], [0.35], [-0.25], [0.4]]),
        "b": np.log(np.maximum(Ye_zm.mean(axis=0) / CM.DT_250MS, 0.2)) - 0.1,
        "r": np.full(8, 2.5),
    }
    p_csh1 = ext1_res["animals"]["CSH_ZAD_029"]["conditions"]["Ext_A_Reg"]["by_d"]["1"]["winner"]["params"]
    Ye_csh1 = E1C.load_ext_mouse_panel_M("CSH_ZAD_029", 8, ext_man)["Y_eval_gap60"][:180]

    for tag, Ye, pm in [("zm2240_d1", Ye_zm, p1_zm), ("csh_zad_029_ext_a_reg_d1", Ye_csh1, p_csh1)]:
        origins = list(range(CM.EVAL_BURNIN, Ye.shape[0] - H_max + 1, CM.MULTISTEP_STEP))
        p1d = {
            "A": float(np.asarray(pm["A"])[0, 0]),
            "C": np.asarray(pm["C"], dtype=np.float64)[:, 0],
            "b": np.asarray(pm["b"], dtype=np.float64),
            "r": np.asarray(pm["r"], dtype=np.float64),
        }
        gr = _exact_1d_grid_h8_seq_nll(Ye, p1d, CM.DT_250MS, origins, H_max=H_max)
        sp = _smc_def_pass_seq(Ye, pm, "nb", CM.DT_250MS, ("orc_h8_grid", tag, 8, 1), 0, 2048, detailed=False, enable_h8_seq=True)
        d1_err = abs(float(sp["eval_nll"]) - float(gr["eval_nll_1step"]))
        h8_err = abs(float(sp["h8_nll"]) - float(gr["h8_seq_nll"]))
        ok_i = bool(d1_err <= CM.ORACLE_H8_GRID_TOL and h8_err <= CM.ORACLE_H8_GRID_TOL)
        grid_ok = grid_ok and ok_i
        grid_checks[tag] = {
            "grid_1step": float(gr["eval_nll_1step"]),
            "smc_1step": float(sp["eval_nll"]),
            "abs_diff_1step": float(d1_err),
            "grid_h8_seq": float(gr["h8_seq_nll"]),
            "smc_h8_seq": float(sp["h8_nll"]),
            "abs_diff_h8_seq": float(h8_err),
            "h8_seq_ess_min": float(sp["h8_seq_ess_min"]),
            "h8_seq_ess_med": float(sp["h8_seq_ess_med"]),
            "grid_G": int(gr["grid_G"]),
            "ok": ok_i,
        }

    # (b) Zero main-filter contamination check
    p_on = _smc_def_pass_seq(Ye_zm, p1_zm, "nb", CM.DT_250MS, ("orc_contam", 8, 1), 0, 2048, detailed=False, enable_h8_seq=True)
    p_off = _smc_def_pass_seq(Ye_zm, p1_zm, "nb", CM.DT_250MS, ("orc_contam", 8, 1), 0, 2048, detailed=False, enable_h8_seq=False)
    contam_nll = abs(float(p_on["eval_nll"]) - float(p_off["eval_nll"]))
    contam_min_ess = abs(float(p_on["min_ess"]) - float(p_off["min_ess"]))
    contam_mean_ess = abs(float(p_on["mean_ess"]) - float(p_off["mean_ess"]))
    contam_ok = bool(contam_nll == 0.0 and contam_min_ess == 0.0 and contam_mean_ess == 0.0)

    # (c) Before-vs-after proof on worst ext1 model: CSH_ZAD_029 Ext_A_Reg d=8 gap240
    p_csh8 = ext1_res["animals"]["CSH_ZAD_029"]["conditions"]["Ext_A_Reg"]["by_d"]["8"]["winner"]["params"]
    Ye_g240 = E1C.load_ext_mouse_panel_M("CSH_ZAD_029", 8, ext_man)["Y_eval_gap240"]
    ck = ("CSH_ZAD_029", 8, 8, "gap240")
    ol_2k = [EV4._smc_def_pass(Ye_g240, p_csh8, "nb", CM.DT_250MS, ck, sd, CM.SMC_PARTICLES, detailed=False) for sd in CM.SMC_SEEDS]
    ol_4k = EV4._smc_def_pass(Ye_g240, p_csh8, "nb", CM.DT_250MS, ck, "ref", CM.SMC_REF_PARTICLES, detailed=False)
    ol_m2k = float(np.mean([float(x["h8_nll"]) for x in ol_2k]))
    ol_diff = abs(float(ol_4k["h8_nll"]) - ol_m2k)
    ol_ess_min = min(float(x["h8_path_ess_min"]) for x in ol_2k)
    ol_ess_med = float(np.median([float(x["h8_path_ess_med"]) for x in ol_2k]))

    sq_2k = [_smc_def_pass_seq(Ye_g240, p_csh8, "nb", CM.DT_250MS, ck, sd, CM.SMC_PARTICLES, detailed=False, enable_h8_seq=True) for sd in CM.SMC_SEEDS]
    sq_4k = _smc_def_pass_seq(Ye_g240, p_csh8, "nb", CM.DT_250MS, ck, "ref", CM.SMC_REF_PARTICLES, detailed=False, enable_h8_seq=True)
    sq_m2k = float(np.mean([float(x["h8_nll"]) for x in sq_2k]))
    sq_diff = abs(float(sq_4k["h8_nll"]) - sq_m2k)
    sq_ess_min = min(float(x["h8_seq_ess_min"]) for x in sq_2k)
    sq_ess_med = float(np.median([float(x["h8_seq_ess_med"]) for x in sq_2k]))
    proof_ok = bool(sq_diff <= CM.ORACLE_H8_STAB_TOL and sq_ess_med >= CM.ORACLE_H8_ESS_MIN)

    return {
        "all_ok": bool(grid_ok and contam_ok and proof_ok),
        "grid_h8_checks": grid_checks,
        "grid_h8_ok": grid_ok,
        "zero_contamination": {
            "abs_diff_eval_nll": float(contam_nll),
            "abs_diff_min_ess": float(contam_min_ess),
            "abs_diff_mean_ess": float(contam_mean_ess),
            "ok": contam_ok,
        },
        "csh_zad_029_d8_gap240_before_vs_after": {
            "before_openloop": {
                "h8_nll_mean_2048": ol_m2k,
                "h8_nll_4096": float(ol_4k["h8_nll"]),
                "h8_abs_diff": float(ol_diff),
                "h8_ess_min": float(ol_ess_min),
                "h8_ess_med": float(ol_ess_med),
            },
            "after_sequential": {
                "h8_nll_mean_2048": sq_m2k,
                "h8_nll_4096": float(sq_4k["h8_nll"]),
                "h8_seq_abs_diff": float(sq_diff),
                "h8_seq_ess_min": float(sq_ess_min),
                "h8_seq_ess_med": float(sq_ess_med),
            },
            "ok": proof_ok,
        },
    }
