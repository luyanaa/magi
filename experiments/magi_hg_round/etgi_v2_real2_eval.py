"""Comprehensive generative + predictive evaluation suite for ETGI v2 Real-Mouse Phase 2.

Metrics (all on strictly unseen unified eval_counts.npy):
  1. 1-step causal SMC BPF NLL (3 x P=2048 + P=4096 stability audit)
  2. Multi-step joint predictive NLL (H = 1, 4, 8) + cumulative H=8 sum-count covariance
  3. 1-step conditional predictive covariance calibration
  4. Exact closed-form stationary moments (cov, offdiag_cov, var_ratio, Fano, lags 1/2/4)
  5. Long-horizon free-generation rollouts (N=200, cov/offdiag/lag1/Fano/PSD + 95% envelope)
  6. Randomized discrete PIT (Czado et al. 2009: KS, hist10 L1, 90% coverage)
  7. Zero-rate & tail exceedance (k in {5, 10, 20}) MAE (stationary RB & 1-step conditional)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import betainc, gammaln

from experiments.magi_hg_round import etgi_v2_real1_models as RM1
from experiments.magi_hg_round import etgi_v2_real2_common as RC


def _safe_rel_frob(est: np.ndarray, ref: np.ndarray) -> float | None:
    den = float(np.linalg.norm(ref))
    return float(np.linalg.norm(est - ref) / den) if den > 1.0e-15 else None


def _offdiag_rel_frob(est: np.ndarray, ref: np.ndarray) -> float | None:
    a = np.asarray(est, dtype=np.float64).copy()
    b = np.asarray(ref, dtype=np.float64).copy()
    np.fill_diagonal(a, 0.0)
    np.fill_diagonal(b, 0.0)
    return _safe_rel_frob(a, b)


def _poisson_cdf_vec(k: float, lam: np.ndarray) -> np.ndarray:
    if k < 0.0:
        return np.zeros_like(lam)
    return np.clip(1.0 - betainc(k + 1.0, 1.0, 0.0), 0.0, 1.0) if False else _poisson_cdf_exact(int(k), lam)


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
    d_plus = float(np.max(i / n - s))
    d_minus = float(np.max(s - (i - 1.0) / n))
    return max(d_plus, d_minus)


def _smc_detailed_pass(
    Y: np.ndarray,
    p: dict[str, Any],
    family: str,
    dt: float,
    seed_key: tuple[Any, ...],
    n_particles: int,
) -> dict[str, Any]:
    T, M = Y.shape
    rng = np.random.default_rng(RC.real2_seed("smc_det", family, *seed_key, n_particles))
    rng_pit = np.random.default_rng(RC.real2_seed("pit_u", family, *seed_key))
    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    logdt = math.log(dt)
    is_nb = family == "nb"
    if is_nb:
        rv = np.asarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        y_c = np.sum(gammaln(Y + 1.0) + gammaln(rv)[None, :] - gammaln(Y + rv[None, :]), axis=1)
    else:
        rv = None
        y_c = np.sum(gammaln(Y + 1.0), axis=1)

    Z = rng.standard_normal((n_particles, 2))
    ll = 0.0
    burn = RC.EVAL_BURNIN
    origins = set(range(burn, T - max(RC.MULTISTEP_HORIZONS) + 1, RC.MULTISTEP_STEP))
    H_max = max(RC.MULTISTEP_HORIZONS)

    cond_cov_acc = np.zeros((M, M), dtype=np.float64)
    res_list = []
    pit_list = []
    cond_z0_acc = np.zeros(M, dtype=np.float64)
    cond_tails_acc = {k: np.zeros(M, dtype=np.float64) for k in RC.TAILS_250MS}
    n_post = 0
    zscore_var_acc = np.zeros(M, dtype=np.float64)

    ms_nll = {h: [] for h in RC.MULTISTEP_HORIZONS}
    cum8_pred_cov_acc = np.zeros((M, M), dtype=np.float64)
    cum8_obs_sums = []
    cum8_pred_means = []

    for t in range(T):
        if t > 0:
            Z = Z @ A.T + rng.standard_normal((n_particles, 2)) @ Lq.T
        loglam = np.minimum(logdt + Z @ C.T + b[None, :], RC.ETA_EXP_CAP)
        lam = np.exp(np.minimum(loglam, 20.0))

        # Before observing Y[t]: conditional predictive diagnostics & multi-step scoring
        if t >= burn:
            mu_t = np.mean(lam, axis=0)
            res_t = Y[t] - mu_t
            res_list.append(res_t)
            lam_c = lam - mu_t[None, :]
            cov_lam = (lam_c.T @ lam_c) / float(n_particles)
            diag_noise = mu_t.copy()
            if is_nb:
                diag_noise = diag_noise + np.mean(lam * lam, axis=0) / rv
            cov_pred = cov_lam + np.diag(diag_noise)
            cond_cov_acc += cov_pred
            zscore_var_acc += (res_t * res_t) / np.maximum(np.diag(cov_pred), 1.0e-12)
            # Conditional zero & tail probs (Rao-Blackwellized over particles)
            if not is_nb:
                cond_z0_acc += np.mean(np.exp(-np.minimum(lam, 700.0)), axis=0)
                for k in RC.TAILS_250MS:
                    cond_tails_acc[k] += 1.0 - np.mean(_poisson_cdf_exact(k - 1, lam), axis=0)
            else:
                q_nb = rv[None, :] / (lam + rv[None, :])
                cond_z0_acc += np.mean(np.power(np.maximum(q_nb, 1.0e-300), rv[None, :]), axis=0)
                for k in RC.TAILS_250MS:
                    tk = np.empty(M, dtype=np.float64)
                    for j in range(M):
                        tk[j] = 1.0 - float(np.mean(_nb_cdf_exact(k - 1, lam[:, j], float(rv[j]))))
                    cond_tails_acc[k] += tk
            # Randomized discrete PIT
            pit_t = np.empty(M, dtype=np.float64)
            for j in range(M):
                yj = int(Y[t, j])
                if not is_nb:
                    F_hi = float(np.mean(_poisson_cdf_exact(yj, lam[:, j])))
                    F_lo = 0.0 if yj == 0 else float(np.mean(_poisson_cdf_exact(yj - 1, lam[:, j])))
                else:
                    rj = float(rv[j])
                    F_hi = float(np.mean(_nb_cdf_exact(yj, lam[:, j], rj)))
                    F_lo = 0.0 if yj == 0 else float(np.mean(_nb_cdf_exact(yj - 1, lam[:, j], rj)))
                pit_t[j] = F_lo + rng_pit.random() * max(F_hi - F_lo, 0.0)
            pit_list.append(pit_t)
            n_post += 1

        if t in origins:
            # Open-loop multi-step rollout from current predicted particles Z (representing p(Z_t | y_{1:t-1}))
            Z_ol = Z.copy()
            lw_cum = np.zeros(n_particles, dtype=np.float64)
            sum_lam = np.zeros((n_particles, M), dtype=np.float64)
            sum_var_noise = np.zeros(M, dtype=np.float64)
            for h in range(H_max):
                if h > 0:
                    Z_ol = Z_ol @ A.T + rng.standard_normal((n_particles, 2)) @ Lq.T
                ll_h = np.minimum(logdt + Z_ol @ C.T + b[None, :], RC.ETA_EXP_CAP)
                if not is_nb:
                    lam_h = np.exp(np.minimum(ll_h, 20.0))
                    lw_cum += ll_h @ Y[t + h] - np.sum(np.exp(ll_h), axis=1) - y_c[t + h]
                    sum_var_noise += np.mean(lam_h, axis=0)
                else:
                    lam_h = np.exp(np.minimum(ll_h, 20.0))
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

        # Standard filtering update
        if not is_nb:
            lw = loglam @ Y[t] - np.sum(np.exp(loglam), axis=1) - y_c[t]
        else:
            diff = loglam - lrv[None, :]
            log_p = -np.logaddexp(0.0, -diff)
            log_q = -np.logaddexp(0.0, diff)
            lw = log_p @ Y[t] + np.sum(rv[None, :] * log_q, axis=1) - y_c[t]
        mx = float(np.max(lw))
        w = np.exp(lw - mx)
        s = float(np.sum(w))
        ll += mx + math.log(max(s, 1.0e-300) / float(n_particles))
        w /= max(s, 1.0e-300)
        u0 = rng.random() / float(n_particles)
        cdf = np.cumsum(w)
        pts = u0 + np.arange(n_particles, dtype=np.float64) / float(n_particles)
        Z = Z[np.clip(np.searchsorted(cdf, pts), 0, n_particles - 1)]

    res_arr = np.asarray(res_list, dtype=np.float64)
    res_c = res_arr - np.mean(res_arr, axis=0, keepdims=True)
    emp_res_cov = (res_c.T @ res_c) / float(n_post)
    pred_cond_cov = cond_cov_acc / float(n_post)
    pit_arr = np.asarray(pit_list, dtype=np.float64).reshape(-1)
    hist, _ = np.histogram(pit_arr, bins=10, range=(0.0, 1.0), density=False)
    hist_p = hist / float(pit_arr.size)
    hist_l1 = float(np.sum(np.abs(hist_p - 0.1)))

    emp_post = Y[burn:]
    emp_z0 = np.mean(emp_post == 0.0, axis=0)
    cond_z0_mae = float(np.mean(np.abs(cond_z0_acc / float(n_post) - emp_z0)))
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


def _rollout_eval(
    Y_eval: np.ndarray, p: dict[str, Any], family: str, dt: float, eval_stats: dict[str, Any], seed_key: tuple[Any, ...]
) -> dict[str, Any]:
    T, M = Y_eval.shape
    rng = np.random.default_rng(RC.real2_seed("rollout2d", family, *seed_key))
    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    logdt = math.log(dt)

    # Realized normalized log-PSD (skip DC)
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
    roll_vars = np.empty((RC.N_ROLLOUTS, M), dtype=np.float64)
    roll_offs = np.empty((RC.N_ROLLOUTS, ev_off.size), dtype=np.float64)
    n_capped = 0

    for n in range(RC.N_ROLLOUTS):
        Z = np.empty((T, 2), dtype=np.float64)
        Z[0] = rng.standard_normal(2)
        eps = rng.standard_normal((T - 1, 2)) @ Lq.T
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
        "n_rollouts": RC.N_ROLLOUTS,
        "rollout_n_rate_capped": int(n_capped),
        "roll_cov_frob_med": float(np.median([x for x in cov_errs if x is not None])),
        "roll_offdiag_frob_med": float(np.median([x for x in off_errs if x is not None])),
        "roll_lag1_frob_med": float(np.median([x for x in l1_errs if x is not None])),
        "roll_fano_med_rel": float(np.median(fano_errs)),
        "roll_psd_log_mae_med": float(np.median(psd_errs)),
        "env95_var_cov": float(np.mean((ev_var >= v_lo) & (ev_var <= v_hi))),
        "env95_offdiag_cov": float(np.mean((ev_off >= o_lo) & (ev_off <= o_hi))),
    }


def eval_2d_comprehensive(
    Y_eval: np.ndarray,
    p: dict[str, Any],
    family: str,
    dt: float,
    eval_stats: dict[str, Any],
    fit_stats: dict[str, Any],
    seed_key: tuple[Any, ...],
) -> dict[str, Any]:
    # 1. Detailed SMC pass (seed 0) + 2 extra P=2048 seeds + 1 P=4096 stability audit
    det = _smc_detailed_pass(Y_eval, p, family, dt, (*seed_key, 0), RC.SMC_PARTICLES)
    nll_s1 = RM1.eval_2d_smc_causal_nll(Y_eval, p, family, dt, (*seed_key, 1), RC.SMC_PARTICLES)
    nll_s2 = RM1.eval_2d_smc_causal_nll(Y_eval, p, family, dt, (*seed_key, 2), RC.SMC_PARTICLES)
    nll_4096 = RM1.eval_2d_smc_causal_nll(Y_eval, p, family, dt, (*seed_key, "ref4096"), RC.SMC_REF_PARTICLES)
    nlls_2048 = [det["eval_nll"], nll_s1, nll_s2]
    mean_2048 = float(np.mean(nlls_2048))

    # 2. Exact closed-form stationary moments
    A = np.asarray(p["A"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    diag_cc = np.sum(C * C, axis=1)
    mu_exp = math.log(dt) + b + 0.5 * diag_cc
    ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
    ft_cov = np.asarray(fit_stats["cov"], dtype=np.float64)
    ev_var = np.diag(ev_cov); ft_var = np.diag(ft_cov)
    ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)
    stat_block: dict[str, Any]
    if float(np.max(mu_exp)) > 200.0:
        stat_block = {"overflow": True}
    else:
        mu = np.exp(mu_exp)
        mu_mu = np.outer(mu, mu)
        cov0 = mu_mu * np.expm1(C @ C.T) + np.diag(mu)
        if rv is not None:
            cov0 = cov0 + np.diag((mu * mu) * np.exp(diag_cc) / rv)
        var0 = np.diag(cov0)
        fano0 = var0 / np.maximum(mu, 1.0e-300)
        lag_rels = {}
        for k in RC.LAGS:
            Ak = np.linalg.matrix_power(A, int(k))
            lk = mu_mu * np.expm1(C @ Ak @ C.T)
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
            "fano_mae_eval": float(np.mean(np.abs(fano0[mask_f] - ev_fano[mask_f]))) if np.any(mask_f) else None,
            "lag_cov_frob_rel_eval": lag_rels,
        }

    # 3. Stationary Rao-Blackwellized zero-rate & tail exceedance
    rng_mc = np.random.default_rng(RC.real2_seed("stat_mc", family, *seed_key))
    Zmc = rng_mc.standard_normal((RC.MC_FREEGEN_DRAWS, 2))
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
    stat_z0_mae = float(np.mean(np.abs(np.clip(z0, 0.0, 1.0) - np.asarray(eval_stats["zero_rate"]))))
    stat_tail_mae = {
        str(k): float(np.mean(np.abs(np.clip(1.0 - cum[k - 1], 0.0, 1.0) - np.asarray(eval_stats["tail_ge_k"][str(k)]))))
        for k in RC.TAILS_250MS
    }
    stat_block["mc_n_rate_capped"] = n_mc_cap
    stat_block["zero_rate_mae_eval"] = stat_z0_mae
    stat_block["tail_mae_eval"] = stat_tail_mae

    # 4. Long-horizon free-generation rollouts
    roll = _rollout_eval(Y_eval, p, family, dt, eval_stats, seed_key)

    return {
        "eval_nll": mean_2048,
        "eval_nll_seeds_2048": nlls_2048,
        "eval_nll_std_2048": float(np.std(nlls_2048)),
        "eval_nll_4096": float(nll_4096),
        "smc_abs_diff_4096_vs_2048": float(abs(nll_4096 - mean_2048)),
        "predictive_and_pit": {k: v for k, v in det.items() if k != "eval_nll"},
        "stationary": stat_block,
        "rollout": roll,
    }
