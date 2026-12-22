"""2-Component Defensive Mixture SMC (0.85 Lap + 0.15 Prior) & built-in §10.2/§10.3 eval (etgi_v2_real4).

Upgrades over Phase 3:
  1. Defensive Mixture SMC (0.85 Laplace + 0.15 Prior): strictly bounded importance weight
     p(z_t | z_{t-1}) / q_mix(z_t) <= 1 / 0.15 = 6.667, eliminating the DY_009 M16 tail collapse.
  2. Poisson-limit stabilized NB log-likelihood inside particle weighting.
  3. Strict Common Random Numbers (CRN): 5 seeds (P=2048) + 1 x P=4096 ref keyed ONLY on
     (animal, M, d, seed_idx, P), enabling clean paired delta MC SEs across conditions.
  4. Multi-step H=8 stability & path ESS computed on EVERY pass (all 5 CRN seeds + 4096 ref).
  5. Uncentered AND centered residual second moments + mean-bias energy fraction for both
     1-step and H=8 cumulative conditional covariances (§10.2).
  6. Unified SMC_LOG_RATE_CAP = 20.0 across likelihood weights and moments/PIT with explicit
     smc_n_cap_hit_lik and smc_n_cap_hit_mom counters (§10.3).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import betainc, expit, gammaln

from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as R2C
from experiments.magi_hg_round import etgi_v2_real3_eval as E3V
from experiments.magi_hg_round import etgi_v2_real4_common as C4

_safe_rel_frob = E3V._safe_rel_frob
_offdiag_rel_frob = E3V._offdiag_rel_frob
_poisson_cdf_exact = E3V._poisson_cdf_exact
_nb_cdf_exact = E3V._nb_cdf_exact
_ks_uniform = E3V._ks_uniform

LOG_W_LAP = math.log(C4.DEF_MIX_W_LAP)
LOG_W_PRIOR = math.log(C4.DEF_MIX_W_PRIOR)
LOG_1E_M3 = math.log(1.0e-3)


def _nb_loglik_vec_stab(
    ll_raw: np.ndarray,
    yt: np.ndarray,
    rv: np.ndarray,
    lrv: np.ndarray,
    y_lf_row: np.ndarray,
    y_const_gen_t: float,
    cap: float,
) -> tuple[np.ndarray, int]:
    """Vectorized Poisson-limit stabilized NB log p(y_t | z) for shape (P, M)."""
    n_cap = int(np.sum(ll_raw > cap))
    ll_t = np.minimum(ll_raw, cap)
    diff = ll_t - lrv[None, :]
    if float(np.min(diff)) >= LOG_1E_M3:
        log_p = -np.logaddexp(0.0, -diff)
        log_q = -np.logaddexp(0.0, diff)
        return log_p @ yt + np.sum(rv[None, :] * log_q, axis=1) - y_const_gen_t, n_cap
    # Elementwise stabilized NLL negated (handles mixed small-u / general columns safely)
    small = diff < LOG_1E_M3
    # General branch (safe everywhere)
    log_p_g = -np.logaddexp(0.0, -diff)
    log_q_g = -np.logaddexp(0.0, diff)
    y_g = y_lf_row + gammaln(rv) - gammaln(yt + rv)
    ll_g = yt[None, :] * log_p_g + rv[None, :] * log_q_g - y_g[None, :]
    if not np.any(small):
        return np.sum(ll_g, axis=1), n_cap
    # Poisson-referenced branch for small-u entries
    u = np.exp(np.minimum(diff, -1.0))
    u2 = u * u
    l1p_m_u = u2 * (
        -0.5 + u / 3.0 - 0.25 * u2 + 0.2 * u2 * u
        - (1.0 / 6.0) * u2 * u2 + (1.0 / 7.0) * u2 * u2 * u - 0.125 * u2 * u2 * u2
    )
    lam_s = np.exp(np.minimum(ll_t, cap))
    pois_nll = y_lf_row[None, :] + lam_s - np.where(yt[None, :] > 0.0, yt[None, :] * ll_t, 0.0)
    sl_row = np.empty(yt.size, dtype=np.float64)
    for j in range(yt.size):
        yi = int(yt[j])
        if yi <= C4.NB_CF_MAX_Y:
            acc = 0.0
            rj = float(rv[j])
            for m in range(yi):
                acc += math.log1p(float(m) / rj)
            sl_row[j] = acc
        else:
            sl_row[j] = float(gammaln(rv[j] + yt[j]) - gammaln(rv[j]) - yt[j] * lrv[j])
    ll_s = -(pois_nll - sl_row[None, :] + yt[None, :] * np.log1p(u) + rv[None, :] * l1p_m_u)
    return np.sum(np.where(small, ll_s, ll_g), axis=1), n_cap


def _pois_loglik_vec(ll_raw: np.ndarray, yt: np.ndarray, y_const_gen_t: float, cap: float) -> tuple[np.ndarray, int]:
    n_cap = int(np.sum(ll_raw > cap))
    ll_t = np.minimum(ll_raw, cap)
    return ll_t @ yt - np.sum(np.exp(ll_t), axis=1) - y_const_gen_t, n_cap


def _defensive_mix_update(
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
    """Exact unbiased IS update via 2-component Defensive Mixture (0.85 Lap + 0.15 Prior)."""
    P, d = mu_p.shape
    mu_bar = np.mean(mu_p, axis=0)
    m = mu_bar.copy()
    for _ in range(5):
        ll_m = np.minimum(logdt + C @ m + b, cap)
        if not is_nb:
            lam_m = np.exp(ll_m)
            d1 = lam_m - yt; d2 = lam_m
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
        if nrm > 5.0:
            step = step * (5.0 / nrm)
        m = m - step
        if nrm < 1.0e-8:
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
    is_prior = u_mix < C4.DEF_MIX_W_PRIOR
    Z_new = np.where(is_prior[:, None], mu_p + eps @ L_prior.T, m_p + eps @ L_sig.T)

    dz_p = Z_new - mu_p
    dz_l = Z_new - m_p
    log_prior = -0.5 * (ld_prior + np.sum((dz_p @ P_inv) * dz_p, axis=1))
    log_lap = -0.5 * (ld_sig + np.sum((dz_l @ Lam_q) * dz_l, axis=1))
    log_q_mix = np.logaddexp(LOG_W_LAP + log_lap, LOG_W_PRIOR + log_prior)

    ll_raw = logdt + Z_new @ C.T + b[None, :]
    if not is_nb:
        log_lik, n_cap_lik = _pois_loglik_vec(ll_raw, yt, y_ct, cap)
    else:
        log_lik, n_cap_lik = _nb_loglik_vec_stab(ll_raw, yt, rv, lrv, y_lf_row, y_ct, cap)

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


def _mean_bias_frac(emp_mean: np.ndarray, unc_cov: np.ndarray) -> float | None:
    den = float(np.linalg.norm(unc_cov))
    if den <= 1.0e-15:
        return None
    bb = np.outer(emp_mean, emp_mean)
    return float(np.linalg.norm(bb) / den)


def _smc_def_pass(
    Y: np.ndarray,
    p: dict[str, Any],
    family: str,
    dt: float,
    crn_key: tuple[Any, ...],
    seed_idx: Any,
    n_particles: int,
    detailed: bool = False,
) -> dict[str, Any]:
    """Single Defensive-Mixture SMC pass with strict CRN and H=8 path ESS."""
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
    logdt = math.log(dt)
    cap = C4.SMC_LOG_RATE_CAP
    is_nb = family == "nb"
    y_lf = gammaln(Y + 1.0)
    if is_nb:
        rv = np.asarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        y_c = np.sum(y_lf + gammaln(rv)[None, :] - gammaln(Y + rv[None, :]), axis=1)
    else:
        rv = lrv = None
        y_c = np.sum(y_lf, axis=1)

    # Strict CRN: keyed ONLY on crn_key=(animal, M, d), seed_idx, n_particles (no condition name!)
    rng = np.random.default_rng(C4.real4_seed("smc_def_crn", *crn_key, seed_idx, n_particles))
    rng_pred = np.random.default_rng(C4.real4_seed("smc_def_pred", *crn_key, seed_idx, n_particles))
    rng_pit = np.random.default_rng(C4.real4_seed("smc_def_pit", *crn_key, seed_idx))

    burn = C4.EVAL_BURNIN
    H_max = max(C4.MULTISTEP_HORIZONS)
    origins = set(range(burn, T - H_max + 1, C4.MULTISTEP_STEP))

    cond_cov_acc = np.zeros((M, M), dtype=np.float64)
    res_list = []
    pit_list = []
    cond_z0_acc = np.zeros(M, dtype=np.float64)
    cond_tails_acc = {k: np.zeros(M, dtype=np.float64) for k in C4.TAILS_250MS}
    zscore_var_acc = np.zeros(M, dtype=np.float64)
    ms_nll = {h: [] for h in C4.MULTISTEP_HORIZONS}
    h8_ess_list = []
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
        if t == 0:
            mu_p = np.zeros((n_particles, d), dtype=np.float64)
            P_inv = Id; L_prior = Id; ld_p = 0.0
        else:
            mu_p = Z @ A.T
            P_inv = invQ; L_prior = Lq; ld_p = ldQ

        need_pred = (t in origins) or (detailed and t >= burn)
        if need_pred:
            Z_pred = mu_p + rng_pred.standard_normal((n_particles, d)) @ L_prior.T
            ll_p_raw = logdt + Z_pred @ C.T + b[None, :]
            if detailed and t >= burn:
                n_cap_mom += int(np.sum(ll_p_raw > cap))
            ll_p_c = np.minimum(ll_p_raw, cap)
            lam_p = np.exp(ll_p_c)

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
                for k in C4.TAILS_250MS:
                    cond_tails_acc[k] += 1.0 - np.mean(_poisson_cdf_exact(k - 1, lam_p), axis=0)
            else:
                q_nb = rv[None, :] / (lam_p + rv[None, :])
                cond_z0_acc += np.mean(np.power(np.maximum(q_nb, 1.0e-300), rv[None, :]), axis=0)
                for k in C4.TAILS_250MS:
                    tk = np.empty(M, dtype=np.float64)
                    for j in range(M):
                        tk[j] = 1.0 - float(np.mean(_nb_cdf_exact(k - 1, lam_p[:, j], float(rv[j]))))
                    cond_tails_acc[k] += tk
            pit_t = np.empty(M, dtype=np.float64)
            for j in range(M):
                yj = int(Y[t, j])
                if not is_nb:
                    F_hi = float(np.mean(_poisson_cdf_exact(yj, lam_p[:, j])))
                    F_lo = 0.0 if yj == 0 else float(np.mean(_poisson_cdf_exact(yj - 1, lam_p[:, j])))
                else:
                    rj = float(rv[j])
                    F_hi = float(np.mean(_nb_cdf_exact(yj, lam_p[:, j], rj)))
                    F_lo = 0.0 if yj == 0 else float(np.mean(_nb_cdf_exact(yj - 1, lam_p[:, j], rj)))
                pit_t[j] = F_lo + rng_pit.random() * max(F_hi - F_lo, 0.0)
            pit_list.append(pit_t)
            n_post += 1

        if t in origins:
            Z_ol = Z_pred.copy()
            lw_cum = np.zeros(n_particles, dtype=np.float64)
            sum_lam = np.zeros((n_particles, M), dtype=np.float64)
            sum_var_noise = np.zeros(M, dtype=np.float64)
            for h in range(H_max):
                if h > 0:
                    Z_ol = Z_ol @ A.T + rng_pred.standard_normal((n_particles, d)) @ Lq.T
                ll_h_raw = logdt + Z_ol @ C.T + b[None, :]
                if not is_nb:
                    l_h, nc_h = _pois_loglik_vec(ll_h_raw, Y[t + h], float(y_c[t + h]), cap)
                else:
                    l_h, nc_h = _nb_loglik_vec_stab(ll_h_raw, Y[t + h], rv, lrv, y_lf[t + h], float(y_c[t + h]), cap)
                lw_cum += l_h
                n_cap_lik += nc_h
                if detailed:
                    n_cap_mom += int(np.sum(ll_h_raw > cap))
                    lam_h = np.exp(np.minimum(ll_h_raw, cap))
                    if not is_nb:
                        sum_var_noise += np.mean(lam_h, axis=0)
                    else:
                        sum_var_noise += np.mean(lam_h, axis=0) + np.mean(lam_h * lam_h, axis=0) / rv
                    sum_lam += lam_h
                hh = h + 1
                if hh in ms_nll:
                    mxh = float(np.max(lw_cum))
                    wh = np.exp(lw_cum - mxh)
                    sh = max(float(np.sum(wh)), 1.0e-300)
                    ll_hh = mxh + math.log(sh / float(n_particles))
                    ms_nll[hh].append(-ll_hh / float(hh * M))
                    if hh == H_max:
                        wn = wh / sh
                        h8_ess_list.append(1.0 / float(np.sum(wn * wn)))
            if detailed:
                mu_s = np.mean(sum_lam, axis=0)
                sc = sum_lam - mu_s[None, :]
                cum8_pred_cov_acc += (sc.T @ sc) / float(n_particles) + np.diag(sum_var_noise)
                cum8_pred_means.append(mu_s)
                cum8_obs_sums.append(np.sum(Y[t:t + H_max], axis=0))

        Z, inc, ess, nc_upd = _defensive_mix_update(
            mu_p, P_inv, L_prior, ld_p, Y[t], C, b, logdt, is_nb, rv, lrv, y_lf[t], float(y_c[t]), rng, cap
        )
        n_cap_lik += nc_upd
        ll += inc
        if ess < min_ess:
            min_ess = ess
        sum_ess += ess

    base = {
        "eval_nll": float(-ll / float(T * M)),
        "h8_nll": float(np.mean(ms_nll[H_max])),
        "h8_path_ess_min": float(np.min(h8_ess_list)),
        "h8_path_ess_med": float(np.median(h8_ess_list)),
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
        for k in C4.TAILS_250MS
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
        "multistep_nll": {str(h): float(np.mean(ms_nll[h])) for h in C4.MULTISTEP_HORIZONS},
        "n_origins": int(obs_s.shape[0]),
        "cond_cov_frob_rel": _safe_rel_frob(pred_cond_cov, emp_res_cov),
        "cond_unc_cov_frob_rel": _safe_rel_frob(pred_cond_cov, emp_res_unc),
        "cond_mean_bias_frac": _mean_bias_frac(res_mean, emp_res_unc),
        "cond_mean_bias_l2": float(np.linalg.norm(res_mean)),
        "cond_var_ratio_med": float(np.median(np.diag(pred_cond_cov) / np.maximum(np.diag(emp_res_cov), 1.0e-12))),
        "cond_unc_var_ratio_med": float(np.median(np.diag(pred_cond_cov) / np.maximum(np.diag(emp_res_unc), 1.0e-12))),
        "cond_zscore_var_med": float(np.median(zscore_var_acc / float(n_post))),
        "cum8_cov_frob_rel": _safe_rel_frob(pred_cum8_cov, emp_cum8_cov),
        "cum8_unc_cov_frob_rel": _safe_rel_frob(pred_cum8_cov, emp_cum8_unc),
        "cum8_mean_bias_frac": _mean_bias_frac(ds_mean, emp_cum8_unc),
        "cum8_mean_bias_l2": float(np.linalg.norm(ds_mean)),
        "cum8_var_med_rel": float(np.median(np.abs(np.diag(pred_cum8_cov) - np.diag(emp_cum8_cov)) / np.maximum(np.diag(emp_cum8_cov), 1.0e-12))),
        "pit_ks_stat": _ks_uniform(pit_arr),
        "pit_hist10_l1": hist_l1,
        "pit_cov90": float(np.mean((pit_arr >= 0.05) & (pit_arr <= 0.95))),
        "pit_mean": float(np.mean(pit_arr)),
        "pit_std": float(np.std(pit_arr)),
        "cond_zero_rate_mae": cond_z0_mae,
        "cond_tail_mae": cond_tail_mae,
    })
    return base


def _rollout_eval_nd(
    Y_eval: np.ndarray,
    p: dict[str, Any],
    family: str,
    dt: float,
    eval_stats: dict[str, Any],
    seed_key: tuple[Any, ...],
    n_rollouts: int,
) -> dict[str, Any]:
    T, M = Y_eval.shape
    A = np.asarray(p["A"], dtype=np.float64)
    Q = 0.5 * (np.asarray(p["Q"], dtype=np.float64) + np.asarray(p["Q"], dtype=np.float64).T)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    d = A.shape[0]
    rv = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    Lq = np.linalg.cholesky(Q)
    logdt = math.log(dt)
    rng = np.random.default_rng(C4.real4_seed("rollout_nd", d, M, family, *seed_key))

    yc_ev = Y_eval - np.mean(Y_eval, axis=0, keepdims=True)
    psd_ev = (np.abs(np.fft.rfft(yc_ev, axis=0))[1:] ** 2) / float(T)
    log_psd_ev = np.log(psd_ev + 1.0e-6)
    ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
    ev_var = np.diag(ev_cov)
    ev_l1 = np.asarray(eval_stats["lag_covs"]["1"], dtype=np.float64)
    ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)
    tri_idx = np.triu_indices(M, 1)
    ev_off = ev_cov[tri_idx]

    cov_errs = []; off_errs = []; l1_errs = []; fano_errs = []; psd_errs = []
    roll_vars = np.empty((n_rollouts, M), dtype=np.float64)
    roll_offs = np.empty((n_rollouts, ev_off.size), dtype=np.float64)
    n_capped = 0

    for n in range(n_rollouts):
        Z = np.empty((T, d), dtype=np.float64)
        Z[0] = rng.standard_normal(d)
        eps = rng.standard_normal((T - 1, d)) @ Lq.T
        for t in range(1, T):
            Z[t] = A @ Z[t - 1] + eps[t - 1]
        loglam = logdt + Z @ C.T + b[None, :]
        n_capped += int(np.sum(loglam > C4.MC_RATE_CAP))
        lam = np.exp(np.minimum(loglam, C4.MC_RATE_CAP))
        if family == "poisson":
            Yr = rng.poisson(lam).astype(np.float64)
        else:
            gl = rng.gamma(shape=rv[None, :], scale=np.maximum(lam, 1.0e-300) / rv[None, :])
            Yr = rng.poisson(gl).astype(np.float64)
        mu = np.mean(Yr, axis=0)
        xc = Yr - mu[None, :]
        cov = (xc.T @ xc) / float(T)
        va = np.diag(cov)
        l1 = (xc[1:].T @ xc[:-1]) / float(T - 1)
        fano = va / np.maximum(mu, 1.0e-12)
        roll_vars[n] = va
        roll_offs[n] = cov[tri_idx]
        cov_errs.append(_safe_rel_frob(cov, ev_cov))
        off_errs.append(_offdiag_rel_frob(cov, ev_cov))
        l1_errs.append(_safe_rel_frob(l1, ev_l1))
        mask = ev_fano > 1.0e-12
        fano_errs.append(float(np.median(np.abs(fano[mask] - ev_fano[mask]) / ev_fano[mask])) if np.any(mask) else 0.0)
        psd_r = (np.abs(np.fft.rfft(xc, axis=0))[1:] ** 2) / float(T)
        psd_errs.append(float(np.mean(np.abs(np.log(psd_r + 1.0e-6) - log_psd_ev))))

    v_lo, v_hi = np.percentile(roll_vars, [2.5, 97.5], axis=0)
    o_lo, o_hi = np.percentile(roll_offs, [2.5, 97.5], axis=0)
    return {
        "n_rollouts": int(n_rollouts),
        "rollout_n_rate_capped": int(n_capped),
        "roll_cov_frob_med": float(np.median([x for x in cov_errs if x is not None])),
        "roll_offdiag_frob_med": float(np.median([x for x in off_errs if x is not None])),
        "roll_lag1_frob_med": float(np.median([x for x in l1_errs if x is not None])),
        "roll_fano_med_rel": float(np.median(fano_errs)),
        "roll_psd_log_mae_med": float(np.median(psd_errs)),
        "env95_var_cov": float(np.mean((ev_var >= v_lo) & (ev_var <= v_hi))),
        "env95_offdiag_cov": float(np.mean((ev_off >= o_lo) & (ev_off <= o_hi))),
    }


def eval_nd_comprehensive(
    Y_eval: np.ndarray,
    p: dict[str, Any],
    family: str,
    dt: float,
    eval_stats: dict[str, Any],
    fit_stats: dict[str, Any],
    crn_key: tuple[Any, ...],
    rollout_seed_key: tuple[Any, ...],
    smc_particles: int = C4.SMC_PARTICLES,
    smc_ref_particles: int = C4.SMC_REF_PARTICLES,
    smc_seeds: tuple[int, ...] = C4.SMC_SEEDS,
    n_rollouts: int = C4.N_ROLLOUTS,
) -> dict[str, Any]:
    """Full Defensive-Mixture SMC (delta_eval == 0) + closed-form stationary + rollout eval."""
    passes = []
    for i, sd in enumerate(smc_seeds):
        passes.append(_smc_def_pass(Y_eval, p, family, dt, crn_key, sd, smc_particles, detailed=(i == 0)))
    det = passes[0]
    s_ref = _smc_def_pass(Y_eval, p, family, dt, crn_key, "ref", smc_ref_particles, detailed=False)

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
    h8_ess_min = min(float(x["h8_path_ess_min"]) for x in passes)
    h8_ess_med = float(np.median([float(x["h8_path_ess_med"]) for x in passes]))
    cap_lik_tot = int(sum(int(x["n_cap_hit_lik"]) for x in passes) + int(s_ref["n_cap_hit_lik"]))
    cap_mom_tot = int(det["n_cap_hit_mom"])

    A = np.asarray(p["A"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    d = A.shape[0]
    rv = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    diag_cc = np.sum(C * C, axis=1)
    mu_exp = math.log(dt) + b + 0.5 * diag_cc
    ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
    ft_cov = np.asarray(fit_stats["cov"], dtype=np.float64)
    ev_var = np.diag(ev_cov); ft_var = np.diag(ft_cov)
    ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)

    if float(np.max(mu_exp)) > 200.0:
        stat_block: dict[str, Any] = {"overflow": True}
    else:
        mu = np.exp(mu_exp)
        mu_mu = np.outer(mu, mu)
        cov0 = mu_mu * np.expm1(np.minimum(C @ C.T, 200.0)) + np.diag(mu)
        if rv is not None:
            cov0 = cov0 + np.diag((mu * mu) * np.exp(np.minimum(diag_cc, 200.0)) / rv)
        var0 = np.diag(cov0)
        fano0 = var0 / np.maximum(mu, 1.0e-300)
        lag_rels = {}
        for k in C4.LAGS:
            Ak = np.linalg.matrix_power(A, int(k))
            lk = mu_mu * np.expm1(np.minimum(C @ Ak @ C.T, 200.0))
            lag_rels[str(k)] = _safe_rel_frob(lk, np.asarray(eval_stats["lag_covs"][str(k)], dtype=np.float64))
        mask_f = ev_fano > 1.0e-12
        stat_block = {
            "overflow": False,
            "cov_frob_rel_eval": _safe_rel_frob(cov0, ev_cov),
            "cov_frob_rel_fit": _safe_rel_frob(cov0, ft_cov),
            "offdiag_cov_frob_rel_eval": _offdiag_rel_frob(cov0, ev_cov),
            "offdiag_cov_frob_rel_fit": _offdiag_rel_frob(cov0, ft_cov),
            "var_ratio_max_vs_eval": float(np.max(var0 / np.maximum(ev_var, 1.0e-12))),
            "var_ratio_max_vs_fit": float(np.max(var0 / np.maximum(ft_var, 1.0e-12))),
            "var_med_rel_eval": float(np.median(np.abs(var0 - ev_var) / np.maximum(ev_var, 1.0e-12))),
            "mean_med_rel_eval": float(np.median(np.abs(mu - np.asarray(eval_stats["mean"])) / np.maximum(np.asarray(eval_stats["mean"]), 1.0e-12))),
            "fano_med_rel_eval": float(np.median(np.abs(fano0[mask_f] - ev_fano[mask_f]) / ev_fano[mask_f])) if np.any(mask_f) else None,
            "lag_cov_frob_rel_eval": lag_rels,
        }

    rng_mc = np.random.default_rng(C4.real4_seed("stat_mc", d, C.shape[0], family, *rollout_seed_key))
    Zmc = rng_mc.standard_normal((C4.MC_FREEGEN_DRAWS, d))
    ll_mc = math.log(dt) + Zmc @ C.T + b[None, :]
    n_mc_cap = int(np.sum(ll_mc > C4.MC_RATE_CAP))
    ll_c = np.minimum(ll_mc, C4.MC_RATE_CAP)
    M = C.shape[0]; kmax = max(C4.TAILS_250MS)
    cdf_mat = np.zeros((kmax, M), dtype=np.float64)
    if family == "poisson":
        lam_mc = np.exp(ll_c)
        z0 = np.mean(np.exp(-np.minimum(lam_mc, 745.0)), axis=0)
        for y in range(kmax):
            lpy = y * ll_c - lam_mc - float(gammaln(y + 1.0))
            cdf_mat[y] = np.mean(np.where(lpy > -745.0, np.exp(np.maximum(lpy, -745.0)), 0.0), axis=0)
    else:
        diff = ll_c - np.log(rv)[None, :]
        log_p = -np.logaddexp(0.0, -diff); log_q = -np.logaddexp(0.0, diff)
        lp0 = rv[None, :] * log_q
        z0 = np.mean(np.where(lp0 > -745.0, np.exp(np.maximum(lp0, -745.0)), 0.0), axis=0)
        gr = gammaln(rv)
        for y in range(kmax):
            lpy = gammaln(y + rv)[None, :] - gr[None, :] - float(gammaln(y + 1.0)) + rv[None, :] * log_q + y * log_p
            cdf_mat[y] = np.mean(np.where(lpy > -745.0, np.exp(np.maximum(lpy, -745.0)), 0.0), axis=0)
    cum = np.cumsum(cdf_mat, axis=0)
    stat_block["mc_n_rate_capped"] = n_mc_cap
    stat_block["zero_rate_mae_eval"] = float(np.mean(np.abs(np.clip(z0, 0.0, 1.0) - np.asarray(eval_stats["zero_rate"]))))
    stat_block["tail_mae_eval"] = {
        str(k): float(np.mean(np.abs(np.clip(1.0 - cum[k - 1], 0.0, 1.0) - np.asarray(eval_stats["tail_ge_k"][str(k)]))))
        for k in C4.TAILS_250MS
    }

    roll = _rollout_eval_nd(Y_eval, p, family, dt, eval_stats, rollout_seed_key, n_rollouts=n_rollouts)
    skip_det = ("eval_nll", "h8_nll", "h8_path_ess_min", "h8_path_ess_med", "min_ess", "mean_ess", "n_cap_hit_lik", "n_cap_hit_mom")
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
        "h8_abs_diff_4096_vs_2048": float(abs(float(s_ref["h8_nll"]) - mean_h8)),
        "h8_path_ess_min": float(h8_ess_min),
        "h8_path_ess_med": float(h8_ess_med),
        "h8_path_ess_4096_med": float(s_ref["h8_path_ess_med"]),
        "smc_min_ess": float(min_ess),
        "smc_mean_ess": float(mean_ess),
        "smc_log_rate_cap_unified": float(C4.SMC_LOG_RATE_CAP),
        "smc_n_cap_hit_lik": cap_lik_tot,
        "smc_n_cap_hit_mom": cap_mom_tot,
        "predictive_and_pit": {k: v for k, v in det.items() if k not in skip_det},
        "stationary": stat_block,
        "rollout": roll,
    }


# ---------------------------------------------------------------------------
# P4_ORACLE_DEF_SMC (includes DY_009 P2_B_M16_Reg d=1 vs 1D Grid & d=1,2,4,8 stability)
# ---------------------------------------------------------------------------

def run_p4_oracle_def_smc(man: dict[str, Any]) -> dict[str, Any]:
    # 1. d=1 CSH_ZAD_025 eval slice (T=180) vs exact 1D Grid
    pd8 = C4.load_multiwindow_mouse_panel_M("CSH_ZAD_025", 8, man)
    Y8 = pd8["Y_eval"][:180]
    p1 = {
        "A": np.array([[0.85]]), "Q": np.array([[1.0 - 0.85 ** 2]]),
        "C": np.array([[0.5], [-0.4], [0.3], [0.2], [-0.5], [0.35], [-0.25], [0.4]]),
        "b": np.log(np.maximum(Y8.mean(axis=0) / C4.DT_250MS, 0.2)) - 0.1,
        "r": np.full(8, 2.5),
    }
    nll_grid_csh = float(RM1.eval_1d_grid_ll_only(Y8, {"A": 0.85, "C": p1["C"][:, 0], "b": p1["b"], "r": p1["r"]}, "nb", C4.DT_250MS)["nll_per_cell"])
    s_csh = _smc_def_pass(Y8, p1, "nb", C4.DT_250MS, ("orc_csh_d1", 8, 1), 0, 2048, detailed=False)
    d1_csh_diff = abs(s_csh["eval_nll"] - nll_grid_csh)
    d1_csh_ok = bool(d1_csh_diff <= C4.ORACLE_SMC_REF_TOL)

    # 2. DY_009 P2_B_M16_Reg d=1 (full T=720!) vs exact 1D Grid + d in {1,2,4,8} stability
    r3_res = C4.load_json(C4.ROOT / "results/magi_hg/etgi_v2_real3_results.json")
    pd_dy16 = C4.load_multiwindow_mouse_panel_M("DY_009", 16, man)
    Ye_dy16 = pd_dy16["Y_eval"]
    p_dy1 = r3_res["animals"]["DY_009"]["conditions"]["P2_B_M16_Reg"]["by_d"]["1"]["winner"]["params"]
    nll_grid_dy1 = float(RM1.eval_1d_grid_ll_only(
        Ye_dy16,
        {"A": float(p_dy1["A"][0][0]), "C": np.asarray(p_dy1["C"], dtype=np.float64)[:, 0],
         "b": np.asarray(p_dy1["b"], dtype=np.float64), "r": np.asarray(p_dy1["r"], dtype=np.float64)},
        "nb", C4.DT_250MS,
    )["nll_per_cell"])

    dy_stab = {}
    dy_stab_ok = True
    dy_cap_tot = 0
    dy1_vs_grid_2k = None
    dy1_vs_grid_4k = None
    for d in C4.DIMS:
        pd_m = r3_res["animals"]["DY_009"]["conditions"]["P2_B_M16_Reg"]["by_d"][str(d)]["winner"]["params"]
        p2k = [_smc_def_pass(Ye_dy16, pd_m, "nb", C4.DT_250MS, ("orc_dy_m16", 16, d), sd, 2048, detailed=False) for sd in C4.SMC_SEEDS]
        p4k = _smc_def_pass(Ye_dy16, pd_m, "nb", C4.DT_250MS, ("orc_dy_m16", 16, d), "ref", 4096, detailed=False)
        m2k = float(np.mean([x["eval_nll"] for x in p2k]))
        df = abs(float(p4k["eval_nll"]) - m2k)
        me = min(float(x["min_ess"]) for x in p2k)
        mn_e = float(np.mean([float(x["mean_ess"]) for x in p2k]))
        nc = int(sum(int(x["n_cap_hit_lik"]) for x in p2k) + int(p4k["n_cap_hit_lik"]))
        dy_cap_tot += nc
        ok_i = bool(df <= C4.ORACLE_SMC_STAB_TOL)
        dy_stab_ok = dy_stab_ok and ok_i
        dy_stab[f"d{d}"] = {
            "mean_2048": m2k, "ref_4096": float(p4k["eval_nll"]),
            "abs_diff": df, "min_ess": me, "mean_ess": mn_e, "n_cap_lik": nc, "ok": ok_i,
        }
        if d == 1:
            dy1_vs_grid_2k = abs(m2k - nll_grid_dy1)
            dy1_vs_grid_4k = abs(float(p4k["eval_nll"]) - nll_grid_dy1)
    dy1_grid_ok = bool(dy1_vs_grid_2k <= C4.ORACLE_SMC_REF_TOL and dy1_vs_grid_4k <= C4.ORACLE_SMC_REF_TOL)

    # 3. DY_009 G0 d=2 vs real1 BPF
    r2_res = C4.load_json(C4.ROOT / "results/magi_hg/etgi_v2_real2_results.json")
    pd_dy8 = R2C.load_multiwindow_mouse_panel("DY_009", man)
    p2_dy = r2_res["p1_animals"]["DY_009"]["arms"]["G0"]["winner"]["params"]
    nll_bpf = float(RM1.eval_2d_smc_causal_nll(pd_dy8["Y_eval"], p2_dy, "nb", C4.DT_250MS, ("orc_d2_bpf",), 2048))
    s_dy2 = _smc_def_pass(pd_dy8["Y_eval"], p2_dy, "nb", C4.DT_250MS, ("orc_dy_g0", 8, 2), 0, 2048, detailed=False)
    d2_diff = abs(s_dy2["eval_nll"] - nll_bpf)
    d2_ok = bool(d2_diff <= C4.ORACLE_SMC_REF_TOL)

    all_ok = bool(d1_csh_ok and dy1_grid_ok and dy_stab_ok and d2_ok)
    return {
        "all_ok": all_ok,
        "def_mix_weights": {"laplace": C4.DEF_MIX_W_LAP, "prior": C4.DEF_MIX_W_PRIOR, "max_weight_ratio": 1.0 / C4.DEF_MIX_W_PRIOR},
        "d1_csh_vs_grid": {"smc": s_csh["eval_nll"], "grid": nll_grid_csh, "abs_diff": d1_csh_diff, "min_ess": s_csh["min_ess"], "n_cap_lik": s_csh["n_cap_hit_lik"], "ok": d1_csh_ok},
        "dy009_m16_d1_vs_grid": {
            "grid": nll_grid_dy1,
            "mean_2048": dy_stab["d1"]["mean_2048"],
            "ref_4096": dy_stab["d1"]["ref_4096"],
            "abs_diff_2048_vs_grid": dy1_vs_grid_2k,
            "abs_diff_4096_vs_grid": dy1_vs_grid_4k,
            "ok": dy1_grid_ok,
        },
        "dy009_m16_stability": dy_stab,
        "dy009_m16_stability_ok": dy_stab_ok,
        "dy009_m16_total_cap_lik": dy_cap_tot,
        "d2_dy009_g0_vs_bpf": {"smc_def": s_dy2["eval_nll"], "bpf": nll_bpf, "abs_diff": d2_diff, "min_ess": s_dy2["min_ess"], "n_cap_lik": s_dy2["n_cap_hit_lik"], "ok": d2_ok},
    }
