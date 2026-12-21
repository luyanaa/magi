"""General-d Shared-Hessian Laplace-Proposal SMC & comprehensive generative eval (etgi_v2_real3)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import betainc, expit, gammaln

from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as R2C
from experiments.magi_hg_round import etgi_v2_real3_common as RC


def _safe_rel_frob(est: np.ndarray, ref: np.ndarray) -> float | None:
    den = float(np.linalg.norm(ref))
    return float(np.linalg.norm(est - ref) / den) if den > 1.0e-15 else None


def _offdiag_rel_frob(est: np.ndarray, ref: np.ndarray) -> float | None:
    a = np.asarray(est, dtype=np.float64).copy()
    b = np.asarray(ref, dtype=np.float64).copy()
    np.fill_diagonal(a, 0.0)
    np.fill_diagonal(b, 0.0)
    return _safe_rel_frob(a, b)


def _poisson_cdf_exact(k: int, lam: np.ndarray) -> np.ndarray:
    if k < 0:
        return np.zeros_like(lam)
    safe = np.minimum(lam, 700.0)
    out = np.exp(-safe)
    term = out.copy()
    for y in range(1, k + 1):
        term = term * (safe / float(y))
        out = out + term
    return np.where(lam > 700.0, 0.0, np.clip(out, 0.0, 1.0))


def _nb_cdf_exact(k: int, lam: np.ndarray, r: float) -> np.ndarray:
    if k < 0:
        return np.zeros_like(lam)
    q = r / (lam + r)
    return np.clip(betainc(r, float(k + 1), q), 0.0, 1.0)


def _ks_uniform(u: np.ndarray) -> float:
    s = np.sort(np.asarray(u, dtype=np.float64).reshape(-1))
    n = float(s.size)
    i = np.arange(1, s.size + 1, dtype=np.float64)
    return max(float(np.max(i / n - s)), float(np.max(s - (i - 1.0) / n)))


def _laplace_proposal_update(
    mu_p: np.ndarray,
    P_inv: np.ndarray,
    ld_prior: float,
    yt: np.ndarray,
    C: np.ndarray,
    b: np.ndarray,
    logdt: float,
    is_nb: bool,
    rv: np.ndarray | None,
    lrv: np.ndarray | None,
    y_ct: float,
    rng: np.random.Generator,
):
    """Exact unbiased importance-sampling update via shared-Hessian Laplace proposal."""
    P, d = mu_p.shape
    mu_bar = np.mean(mu_p, axis=0)
    m = mu_bar.copy()
    for _ in range(5):
        ll_m = np.minimum(logdt + C @ m + b, 20.0)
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
        # Simple damping if step too large
        nrm = float(np.max(np.abs(step)))
        if nrm > 5.0:
            step = step * (5.0 / nrm)
        m = m - step
        if nrm < 1.0e-8:
            break

    ll_m = np.minimum(logdt + C @ m + b, 20.0)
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
    eps = rng.standard_normal((P, d))
    Z_new = m_p + eps @ L_sig.T

    dz_p = Z_new - mu_p
    log_prior = -0.5 * (ld_prior + np.sum((dz_p @ P_inv) * dz_p, axis=1))
    log_q = -0.5 * (ld_sig + np.sum(eps * eps, axis=1))
    ll_t = np.minimum(logdt + Z_new @ C.T + b[None, :], RC.ETA_EXP_CAP)
    if not is_nb:
        log_lik = ll_t @ yt - np.sum(np.exp(np.minimum(ll_t, 50.0)), axis=1) - y_ct
    else:
        diff = ll_t - lrv[None, :]
        log_p = -np.logaddexp(0.0, -diff)
        log_q_obs = -np.logaddexp(0.0, diff)
        log_lik = log_p @ yt + np.sum(rv[None, :] * log_q_obs, axis=1) - y_ct
    lw = log_prior + log_lik - log_q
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
    return Z_res, inc, ess


def smc_lap_prop_nll_only(
    Y: np.ndarray, p: dict[str, Any], family: str, dt: float, seed_key: tuple[Any, ...], n_particles: int
) -> dict[str, Any]:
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
    is_nb = family == "nb"
    if is_nb:
        rv = np.asarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        y_c = np.sum(gammaln(Y + 1.0) + gammaln(rv)[None, :] - gammaln(Y + rv[None, :]), axis=1)
    else:
        rv = lrv = None
        y_c = np.sum(gammaln(Y + 1.0), axis=1)

    rng = np.random.default_rng(RC.real3_seed("smc_lp", d, M, family, *seed_key, n_particles))
    Z = np.zeros((n_particles, d), dtype=np.float64)
    ll = 0.0
    min_ess = float(n_particles)
    sum_ess = 0.0
    for t in range(T):
        if t == 0:
            mu_p = np.zeros((n_particles, d), dtype=np.float64)
            P_inv = Id; ld_p = 0.0
        else:
            mu_p = Z @ A.T
            P_inv = invQ; ld_p = ldQ
        Z, inc, ess = _laplace_proposal_update(mu_p, P_inv, ld_p, Y[t], C, b, logdt, is_nb, rv, lrv, float(y_c[t]), rng)
        ll += inc
        if ess < min_ess:
            min_ess = ess
        sum_ess += ess
    return {
        "eval_nll": float(-ll / float(T * M)),
        "min_ess": float(min_ess),
        "mean_ess": float(sum_ess / float(T)),
    }


def _smc_lap_prop_detailed(
    Y: np.ndarray, p: dict[str, Any], family: str, dt: float, seed_key: tuple[Any, ...], n_particles: int
) -> dict[str, Any]:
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
    is_nb = family == "nb"
    if is_nb:
        rv = np.asarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        y_c = np.sum(gammaln(Y + 1.0) + gammaln(rv)[None, :] - gammaln(Y + rv[None, :]), axis=1)
    else:
        rv = lrv = None
        y_c = np.sum(gammaln(Y + 1.0), axis=1)

    rng = np.random.default_rng(RC.real3_seed("smc_lp", d, M, family, *seed_key, n_particles))
    rng_pred = np.random.default_rng(RC.real3_seed("smc_pred", d, M, family, *seed_key, n_particles))
    rng_pit = np.random.default_rng(RC.real3_seed("pit_u", d, M, family, *seed_key))

    burn = RC.EVAL_BURNIN
    H_max = max(RC.MULTISTEP_HORIZONS)
    origins = set(range(burn, T - H_max + 1, RC.MULTISTEP_STEP))

    cond_cov_acc = np.zeros((M, M), dtype=np.float64)
    res_list = []
    pit_list = []
    cond_z0_acc = np.zeros(M, dtype=np.float64)
    cond_tails_acc = {k: np.zeros(M, dtype=np.float64) for k in RC.TAILS_250MS}
    zscore_var_acc = np.zeros(M, dtype=np.float64)
    ms_nll = {h: [] for h in RC.MULTISTEP_HORIZONS}
    cum8_pred_cov_acc = np.zeros((M, M), dtype=np.float64)
    cum8_obs_sums = []
    cum8_pred_means = []
    n_post = 0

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

        # Strictly causal prior predictive particles BEFORE observing Y[t]
        if t >= burn or t in origins:
            Z_pred = mu_p + rng_pred.standard_normal((n_particles, d)) @ L_prior.T
            loglam_p = np.minimum(logdt + Z_pred @ C.T + b[None, :], RC.ETA_EXP_CAP)
            lam_p = np.exp(np.minimum(loglam_p, 20.0))

        if t >= burn:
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
                for k in RC.TAILS_250MS:
                    cond_tails_acc[k] += 1.0 - np.mean(_poisson_cdf_exact(k - 1, lam_p), axis=0)
            else:
                q_nb = rv[None, :] / (lam_p + rv[None, :])
                cond_z0_acc += np.mean(np.power(np.maximum(q_nb, 1.0e-300), rv[None, :]), axis=0)
                for k in RC.TAILS_250MS:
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
                ll_h = np.minimum(logdt + Z_ol @ C.T + b[None, :], RC.ETA_EXP_CAP)
                lam_h = np.exp(np.minimum(ll_h, 20.0))
                if not is_nb:
                    lw_cum += ll_h @ Y[t + h] - np.sum(np.exp(np.minimum(ll_h, 50.0)), axis=1) - y_c[t + h]
                    sum_var_noise += np.mean(lam_h, axis=0)
                else:
                    diff_h = ll_h - lrv[None, :]
                    log_ph = -np.logaddexp(0.0, -diff_h)
                    log_qh = -np.logaddexp(0.0, diff_h)
                    lw_cum += log_ph @ Y[t + h] + np.sum(rv[None, :] * log_qh, axis=1) - y_c[t + h]
                    sum_var_noise += np.mean(lam_h, axis=0) + np.mean(lam_h * lam_h, axis=0) / rv
                sum_lam += lam_h
                hh = h + 1
                if hh in ms_nll:
                    mxh = float(np.max(lw_cum))
                    ll_hh = mxh + math.log(max(float(np.sum(np.exp(lw_cum - mxh))), 1.0e-300) / float(n_particles))
                    ms_nll[hh].append(-ll_hh / float(hh * M))
            mu_s = np.mean(sum_lam, axis=0)
            sc = sum_lam - mu_s[None, :]
            cum8_pred_cov_acc += (sc.T @ sc) / float(n_particles) + np.diag(sum_var_noise)
            cum8_pred_means.append(mu_s)
            cum8_obs_sums.append(np.sum(Y[t:t + H_max], axis=0))

        # Exact unbiased filtering update via shared-Hessian Laplace proposal
        Z, inc, ess = _laplace_proposal_update(mu_p, P_inv, ld_p, Y[t], C, b, logdt, is_nb, rv, lrv, float(y_c[t]), rng)
        ll += inc
        if ess < min_ess:
            min_ess = ess
        sum_ess += ess

    res_arr = np.asarray(res_list, dtype=np.float64)
    res_c = res_arr - np.mean(res_arr, axis=0, keepdims=True)
    emp_res_cov = (res_c.T @ res_c) / float(n_post)
    pred_cond_cov = cond_cov_acc / float(n_post)
    pit_arr = np.asarray(pit_list, dtype=np.float64).reshape(-1)
    hist, _ = np.histogram(pit_arr, bins=10, range=(0.0, 1.0), density=False)
    hist_l1 = float(np.sum(np.abs(hist / float(pit_arr.size) - 0.1)))
    emp_post = Y[burn:]
    cond_z0_mae = float(np.mean(np.abs(cond_z0_acc / float(n_post) - np.mean(emp_post == 0.0, axis=0))))
    cond_tail_mae = {
        str(k): float(np.mean(np.abs(cond_tails_acc[k] / float(n_post) - np.mean(emp_post >= float(k), axis=0))))
        for k in RC.TAILS_250MS
    }
    obs_s = np.asarray(cum8_obs_sums, dtype=np.float64)
    pred_ms = np.asarray(cum8_pred_means, dtype=np.float64)
    ds = obs_s - pred_ms
    dc = ds - np.mean(ds, axis=0, keepdims=True)
    emp_cum8_cov = (dc.T @ dc) / float(obs_s.shape[0])
    pred_cum8_cov = cum8_pred_cov_acc / float(obs_s.shape[0])

    return {
        "eval_nll": float(-ll / float(T * M)),
        "min_ess": float(min_ess),
        "mean_ess": float(sum_ess / float(T)),
        "multistep_nll": {str(h): float(np.mean(ms_nll[h])) for h in RC.MULTISTEP_HORIZONS},
        "n_origins": int(obs_s.shape[0]),
        "cum8_cov_frob_rel": _safe_rel_frob(pred_cum8_cov, emp_cum8_cov),
        "cum8_var_med_rel": float(np.median(np.abs(np.diag(pred_cum8_cov) - np.diag(emp_cum8_cov)) / np.maximum(np.diag(emp_cum8_cov), 1.0e-12))),
        "cond_cov_frob_rel": _safe_rel_frob(pred_cond_cov, emp_res_cov),
        "cond_var_ratio_med": float(np.median(np.diag(pred_cond_cov) / np.maximum(np.diag(emp_res_cov), 1.0e-12))),
        "cond_zscore_var_med": float(np.median(zscore_var_acc / float(n_post))),
        "pit_ks_stat": _ks_uniform(pit_arr),
        "pit_hist10_l1": hist_l1,
        "pit_cov90": float(np.mean((pit_arr >= 0.05) & (pit_arr <= 0.95))),
        "pit_mean": float(np.mean(pit_arr)),
        "pit_std": float(np.std(pit_arr)),
        "cond_zero_rate_mae": cond_z0_mae,
        "cond_tail_mae": cond_tail_mae,
    }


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
    rng = np.random.default_rng(RC.real3_seed("rollout_nd", d, M, family, *seed_key))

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
        n_capped += int(np.sum(loglam > RC.MC_RATE_CAP))
        lam = np.exp(np.minimum(loglam, RC.MC_RATE_CAP))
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
    seed_key: tuple[Any, ...],
    smc_particles: int = RC.SMC_PARTICLES,
    smc_ref_particles: int = RC.SMC_REF_PARTICLES,
    n_rollouts: int = RC.N_ROLLOUTS,
) -> dict[str, Any]:
    det = _smc_lap_prop_detailed(Y_eval, p, family, dt, (*seed_key, 0), smc_particles)
    s1 = smc_lap_prop_nll_only(Y_eval, p, family, dt, (*seed_key, 1), smc_particles)
    s2 = smc_lap_prop_nll_only(Y_eval, p, family, dt, (*seed_key, 2), smc_particles)
    s_ref = smc_lap_prop_nll_only(Y_eval, p, family, dt, (*seed_key, "ref"), smc_ref_particles)
    nlls = [det["eval_nll"], s1["eval_nll"], s2["eval_nll"]]
    mean_nll = float(np.mean(nlls))
    min_ess = min(det["min_ess"], s1["min_ess"], s2["min_ess"])
    mean_ess = float(np.mean([det["mean_ess"], s1["mean_ess"], s2["mean_ess"]]))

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
        for k in RC.LAGS:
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

    # Stationary Rao-Blackwellized zero-rate & tail exceedance
    rng_mc = np.random.default_rng(RC.real3_seed("stat_mc", d, C.shape[0], family, *seed_key))
    Zmc = rng_mc.standard_normal((RC.MC_FREEGEN_DRAWS, d))
    ll_mc = math.log(dt) + Zmc @ C.T + b[None, :]
    n_mc_cap = int(np.sum(ll_mc > RC.MC_RATE_CAP))
    ll_c = np.minimum(ll_mc, RC.MC_RATE_CAP)
    M = C.shape[0]; kmax = max(RC.TAILS_250MS)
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
        for k in RC.TAILS_250MS
    }

    roll = _rollout_eval_nd(Y_eval, p, family, dt, eval_stats, seed_key, n_rollouts=n_rollouts)
    return {
        "eval_nll": mean_nll,
        "eval_nll_seeds_2048": nlls,
        "eval_nll_std_2048": float(np.std(nlls)),
        "eval_nll_4096": float(s_ref["eval_nll"]),
        "smc_abs_diff_4096_vs_2048": float(abs(s_ref["eval_nll"] - mean_nll)),
        "smc_min_ess": float(min_ess),
        "smc_mean_ess": float(mean_ess),
        "predictive_and_pit": {k: v for k, v in det.items() if k not in ("eval_nll", "min_ess", "mean_ess")},
        "stationary": stat_block,
        "rollout": roll,
    }


def run_p3_oracle_smc(man: dict[str, Any]) -> dict[str, Any]:
    # 1. d=1 Laplace-proposal SMC vs exact 1D Grid on real CSH_ZAD_025 eval slice (T=180)
    pd8 = RC.load_multiwindow_mouse_panel_M("CSH_ZAD_025", 8, man)
    Y8 = pd8["Y_eval"][:180]
    p1 = {
        "A": np.array([[0.85]]), "Q": np.array([[1.0 - 0.85 ** 2]]), "V0": np.array([[1.0]]),
        "C": np.array([[0.5], [-0.4], [0.3], [0.2], [-0.5], [0.35], [-0.25], [0.4]]),
        "b": np.log(np.maximum(Y8.mean(axis=0) / RC.DT_250MS, 0.2)) - 0.1,
        "r": np.full(8, 2.5),
    }
    nll_grid = float(
        RM1.eval_1d_grid_ll_only(
            Y8, {"A": 0.85, "C": p1["C"][:, 0], "b": p1["b"], "r": p1["r"]}, "nb", RC.DT_250MS
        )["nll_per_cell"]
    )
    smc1 = smc_lap_prop_nll_only(Y8, p1, "nb", RC.DT_250MS, ("orc_d1",), 2048)
    d1_diff = abs(smc1["eval_nll"] - nll_grid)

    # 2. d=2 Laplace-proposal SMC vs real1 BPF on real DY_009 G0 fit
    r2_res = RC.load_json(RC.ROOT / "results/magi_hg/etgi_v2_real2_results.json")
    pd_dy = R2C.load_multiwindow_mouse_panel("DY_009", man)
    p2 = r2_res["p1_animals"]["DY_009"]["arms"]["G0"]["winner"]["params"]
    nll_bpf = RM1.eval_2d_smc_causal_nll(pd_dy["Y_eval"], p2, "nb", RC.DT_250MS, ("orc_d2_bpf",), 2048)
    smc2 = smc_lap_prop_nll_only(pd_dy["Y_eval"], p2, "nb", RC.DT_250MS, ("orc_d2_lp",), 2048)
    d2_diff = abs(smc2["eval_nll"] - nll_bpf)

    # 3. High-dim stability checks M in {8,16} x d in {4,8}
    hd_checks = {}
    hd_ok = True
    pd16 = RC.load_multiwindow_mouse_panel_M("CSH_ZAD_025", 16, man)
    for M in (8, 16):
        Ye = (pd8 if M == 8 else pd16)["Y_eval"]
        for d in (4, 8):
            rng = np.random.default_rng(RC.real3_seed("orc_smc_hd", M, d))
            s = np.linspace(0.95, 0.5, d)
            K = rng.uniform(-0.3, 0.3, (d, d)); K = 0.5 * (K - K.T)
            R = 2.0 * np.linalg.inv(np.eye(d) + K) - np.eye(d)
            A = s[:, None] * R; Q = np.diag(1.0 - s * s)
            C = rng.standard_normal((M, d)) * (1.2 / math.sqrt(d))
            b = np.log(np.maximum(Ye.mean(axis=0) / RC.DT_250MS, 0.1)) - 0.5 * np.sum(C * C, axis=1)
            r = np.full(M, 3.0)
            pm = {"A": A, "Q": Q, "C": C, "b": b, "r": r}
            m2k = [smc_lap_prop_nll_only(Ye, pm, "nb", RC.DT_250MS, ("hd", M, d, sd), 2048) for sd in (0, 1, 2)]
            m4k = smc_lap_prop_nll_only(Ye, pm, "nb", RC.DT_250MS, ("hd_ref", M, d), 4096)
            mn = float(np.mean([x["eval_nll"] for x in m2k]))
            df = abs(m4k["eval_nll"] - mn)
            me = min(x["min_ess"] for x in m2k)
            ok_i = bool(df <= RC.ORACLE_SMC_STAB_TOL)
            hd_ok = hd_ok and ok_i
            hd_checks[f"M{M}_d{d}"] = {"mean_2048": mn, "ref_4096": m4k["eval_nll"], "abs_diff": df, "min_ess": me, "ok": ok_i}

    d1_ok = bool(d1_diff <= RC.ORACLE_SMC_REF_TOL)
    d2_ok = bool(d2_diff <= RC.ORACLE_SMC_REF_TOL)
    return {
        "all_ok": bool(d1_ok and d2_ok and hd_ok),
        "d1_vs_grid": {"smc": smc1["eval_nll"], "grid": nll_grid, "abs_diff": d1_diff, "min_ess": smc1["min_ess"], "ok": d1_ok},
        "d2_vs_bpf": {"smc_lp": smc2["eval_nll"], "bpf": nll_bpf, "abs_diff": d2_diff, "min_ess": smc2["min_ess"], "ok": d2_ok},
        "hd_stability": hd_checks,
    }
