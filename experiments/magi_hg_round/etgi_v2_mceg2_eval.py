"""ETGI v2 MCEG2 evaluation: d=0 static NB, full lag-1/2/4/8 rollouts, and causal M16->T8 SMC."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import gammaln

from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_ext1_common as E1C
from experiments.magi_hg_round import etgi_v2_mceg1_eval as MCV1
from experiments.magi_hg_round import etgi_v2_mceg2_common as CM2
from experiments.magi_hg_round import etgi_v2_mceg2_engine as MCE2
from experiments.magi_hg_round import etgi_v2_real1_common as R1C
from experiments.magi_hg_round import etgi_v2_real4_common as R4C
from experiments.magi_hg_round import etgi_v2_real4_eval as EV4

LOG_W_LAP = math.log(CM2.DEF_MIX_W_LAP)
LOG_W_PRIOR = math.log(CM2.DEF_MIX_W_PRIOR)


def eval_static_d0_nb_mceg2(
    Y_fit: np.ndarray,
    Y_eval: np.ndarray,
    dt: float,
    eval_stats: dict[str, Any],
    fit_stats: dict[str, Any],
    seed_key: tuple[Any, ...],
) -> dict[str, Any]:
    """Static independent NB (d=0) baseline with exact PIT, GH tails, and analytical lag-1/2/4/8."""
    h0 = E1C.static_h0_nb_eval(Y_fit, Y_eval, dt, eval_stats, seed_key)
    b = np.asarray(h0["b"], dtype=np.float64)
    r = np.asarray(h0["r"], dtype=np.float64)
    Ye = np.asarray(Y_eval, dtype=np.float64)
    T, M = Ye.shape
    lam = np.exp(math.log(float(dt)) + b)
    rng_pit = np.random.default_rng(CM2.mceg2_seed("d0_pit", *seed_key))
    burn = CM2.EVAL_BURNIN
    pit_list = []
    for t in range(burn, T):
        pt = np.empty(M, dtype=np.float64)
        for j in range(M):
            yj = int(Ye[t, j])
            lj = np.array([lam[j]], dtype=np.float64)
            rj = float(r[j])
            f_hi = float(EV4._nb_cdf_exact(yj, lj, rj)[0])
            f_lo = 0.0 if yj == 0 else float(EV4._nb_cdf_exact(yj - 1, lj, rj)[0])
            pt[j] = f_lo + rng_pit.random() * max(f_hi - f_lo, 0.0)
        pit_list.append(pt)
    pit_arr = np.asarray(pit_list, dtype=np.float64).reshape(-1)
    hist, _ = np.histogram(pit_arr, bins=10, range=(0.0, 1.0), density=False)
    hist_l1 = float(np.sum(np.abs(hist / float(pit_arr.size) - 0.1)))

    # Analytical zero-rate & tail probs at K=0
    A0 = np.zeros((1, 1), dtype=np.float64)
    Q0 = np.eye(1, dtype=np.float64)
    C0 = np.zeros((M, 1), dtype=np.float64)
    st0 = MCE2.analytical_moments_full(A0, Q0, C0, b, r, dt, eval_stats=eval_stats, fit_stats=fit_stats, P_inf=np.eye(1))

    return {
        "d": 0,
        "M": int(M),
        "b": h0["b"],
        "r": h0["r"],
        "n_r_at_hi": int(h0["n_r_at_hi"]),
        "eval_nll": float(h0["eval_nll"]),
        "h8_nll_mean_2048": float(h0["eval_nll"]),
        "predictive_and_pit": {
            "pit_ks_stat": EV4._ks_uniform(pit_arr),
            "pit_hist10_l1": hist_l1,
            "pit_cov90": float(np.mean((pit_arr >= 0.05) & (pit_arr <= 0.95))),
            "cond_zero_rate_mae": float(st0["stat_zero_rate_mae"]),
            "cond_tail_mae": dict(st0["stat_tail_mae"]),
        },
        "stationary": st0,
    }


def _rollout_eval_nd_mceg2(
    Y_eval: np.ndarray,
    p: dict[str, Any],
    dt: float,
    eval_stats: dict[str, Any],
    seed_key: tuple[Any, ...],
    n_rollouts: int = CM2.N_ROLLOUTS,
) -> dict[str, Any]:
    """Empirical free-generation rollout evaluation with full lag-1/2/4/8 cov/ACF and zero/tail MAE."""
    T, M = Y_eval.shape
    A = np.asarray(p["A"], dtype=np.float64)
    Q = 0.5 * (np.asarray(p["Q"], dtype=np.float64) + np.asarray(p["Q"], dtype=np.float64).T)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64)
    d = A.shape[0]
    Lq = np.linalg.cholesky(Q)
    logdt = math.log(float(dt))
    cap = CM2.SMC_LOG_RATE_CAP
    rng = np.random.default_rng(R4C.real4_seed("rollout_nd", d, M, "nb", *seed_key))

    yc_ev = Y_eval - np.mean(Y_eval, axis=0, keepdims=True)
    psd_ev = (np.abs(np.fft.rfft(yc_ev, axis=0))[1:] ** 2) / float(T)
    log_psd_ev = np.log(psd_ev + 1.0e-6)
    ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
    ev_var = np.diag(ev_cov)
    ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)
    ev_z0 = np.asarray(eval_stats["zero_rate"], dtype=np.float64)
    ev_tails = {str(int(k)): np.asarray(eval_stats["tail_rates"][str(int(k))], dtype=np.float64) for k in CM2.TAILS_250MS}
    ev_lag_cov = {str(int(l)): np.asarray(eval_stats["lag_covs"][str(int(l))], dtype=np.float64) for l in CM2.LAGS}
    ev_lag_acf = {str(int(l)): np.asarray(eval_stats["lag_acf_diag"][str(int(l))], dtype=np.float64) for l in CM2.LAGS}

    cov_errs: list[float] = []
    fano_errs: list[float] = []
    psd_errs: list[float] = []
    z0_errs: list[float] = []
    lag_cov_errs: dict[str, list[float]] = {str(int(l)): [] for l in CM2.LAGS}
    lag_acf_errs: dict[str, list[float]] = {str(int(l)): [] for l in CM2.LAGS}
    tail_errs: dict[str, list[float]] = {str(int(k)): [] for k in CM2.TAILS_250MS}
    n_capped = 0

    for _ in range(n_rollouts):
        Z = np.empty((T, d), dtype=np.float64)
        Z[0] = rng.standard_normal(d)
        eps = rng.standard_normal((T - 1, d)) @ Lq.T
        for t in range(1, T):
            Z[t] = Z[t - 1] @ A.T + eps[t - 1]
        eta_raw = logdt + Z @ C.T + b[None, :]
        n_capped += int(np.sum(eta_raw > cap))
        lam = np.exp(np.minimum(eta_raw, cap))
        gam = rng.gamma(shape=rv[None, :], scale=lam / rv[None, :])
        Ys = rng.poisson(gam).astype(np.float64)

        mu_s = np.mean(Ys, axis=0)
        Yc = Ys - mu_s[None, :]
        cov_s = (Yc.T @ Yc) / float(T)
        var_s = np.diag(cov_s)
        cov_errs.append(EV4._safe_rel_frob(cov_s, ev_cov))
        fano_s = var_s / np.maximum(mu_s, 1.0e-12)
        mask_f = ev_fano > 1.0e-12
        if np.any(mask_f):
            fano_errs.append(float(np.median(np.abs(fano_s[mask_f] - ev_fano[mask_f]) / ev_fano[mask_f])))
        psd_s = (np.abs(np.fft.rfft(Yc, axis=0))[1:] ** 2) / float(T)
        psd_errs.append(float(np.sqrt(np.mean((np.log(psd_s + 1.0e-6) - log_psd_ev) ** 2))))
        z0_errs.append(float(np.mean(np.abs(np.mean(Ys == 0.0, axis=0) - ev_z0))))
        for k in CM2.TAILS_250MS:
            ks = str(int(k))
            tail_errs[ks].append(float(np.mean(np.abs(np.mean(Ys >= float(k), axis=0) - ev_tails[ks]))))
        for l in CM2.LAGS:
            li = int(l)
            ls = str(li)
            lc_s = (Yc[li:].T @ Yc[:-li]) / float(T - li)
            lag_cov_errs[ls].append(EV4._safe_rel_frob(lc_s, ev_lag_cov[ls]))
            acf_s = np.diag(lc_s) / np.maximum(var_s, 1.0e-12)
            lag_acf_errs[ls].append(float(np.mean(np.abs(acf_s - ev_lag_acf[ls]))))

    return {
        "n_rollouts": int(n_rollouts),
        "n_capped": int(n_capped),
        "cov_frob_rel_med": float(np.median(cov_errs)),
        "fano_med_rel_med": (float(np.median(fano_errs)) if fano_errs else None),
        "log_psd_rmse_med": float(np.median(psd_errs)),
        "zero_rate_mae_med": float(np.median(z0_errs)),
        "tail_mae_med": {ks: float(np.median(vs)) for ks, vs in tail_errs.items()},
        "lag_cov_frob_rel_med": {ls: float(np.median(vs)) for ls, vs in lag_cov_errs.items()},
        "lag_acf_mae_med": {ls: float(np.median(vs)) for ls, vs in lag_acf_errs.items()},
        "lag1_cov_frob_rel_med": float(np.median(lag_cov_errs["1"])),
    }


def eval_nd_mceg2(
    Y_eval: np.ndarray,
    p: dict[str, Any],
    dt: float,
    eval_stats: dict[str, Any],
    fit_stats: dict[str, Any],
    budget: dict[str, Any],
    crn_key: tuple[Any, ...],
    rollout_seed_key: tuple[Any, ...],
    smc_particles: int = CM2.SMC_PARTICLES,
    smc_ref_particles: int = CM2.SMC_REF_PARTICLES,
    smc_seeds: tuple[int, ...] = CM2.SMC_SEEDS,
    n_rollouts: int = CM2.N_ROLLOUTS,
) -> dict[str, Any]:
    passes = [
        MCV1._smc_def_pass_seq(Y_eval, p, "nb", dt, crn_key, sd, smc_particles, detailed=(i == 0), enable_h8_seq=True)
        for i, sd in enumerate(smc_seeds)
    ]
    det = passes[0]
    s_ref = MCV1._smc_def_pass_seq(Y_eval, p, "nb", dt, crn_key, "ref", smc_ref_particles, detailed=False, enable_h8_seq=True)

    nlls = [float(x["eval_nll"]) for x in passes]
    h8s = [float(x["h8_nll"]) for x in passes]
    mean_nll = float(np.mean(nlls))
    mean_h8 = float(np.mean(h8s))
    mc_se_nll = float(np.std(nlls, ddof=1) / math.sqrt(float(len(nlls)))) if len(nlls) > 1 else 0.0
    mc_se_h8 = float(np.std(h8s, ddof=1) / math.sqrt(float(len(h8s)))) if len(h8s) > 1 else 0.0

    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64)
    stat_block = MCE2.analytical_moments_full(
        A, Q, C, b, rv, dt, eval_stats=eval_stats, fit_stats=fit_stats, budget=budget, P_inf=np.eye(A.shape[0])
    )
    roll = _rollout_eval_nd_mceg2(Y_eval, p, dt, eval_stats, rollout_seed_key, n_rollouts=n_rollouts)
    skip_det = ("eval_nll", "h8_nll", "h8_seq_ess_min", "h8_seq_ess_med", "min_ess", "mean_ess", "n_cap_hit_lik", "n_cap_hit_mom")
    return {
        "eval_nll": mean_nll,
        "eval_nll_seeds_2048": nlls,
        "eval_nll_mc_se": mc_se_nll,
        "eval_nll_4096": float(s_ref["eval_nll"]),
        "smc_abs_diff_4096_vs_2048": float(abs(float(s_ref["eval_nll"]) - mean_nll)),
        "h8_nll_mean_2048": mean_h8,
        "h8_nll_seeds_2048": h8s,
        "h8_nll_mc_se": mc_se_h8,
        "h8_nll_4096": float(s_ref["h8_nll"]),
        "h8_seq_abs_diff_4096_vs_2048": float(abs(float(s_ref["h8_nll"]) - mean_h8)),
        "h8_seq_ess_min": float(min(float(x["h8_seq_ess_min"]) for x in passes)),
        "h8_seq_ess_med": float(np.median([float(x["h8_seq_ess_med"]) for x in passes])),
        "smc_min_ess": float(min(float(x["min_ess"]) for x in passes)),
        "smc_mean_ess": float(np.mean([float(x["mean_ess"]) for x in passes])),
        "smc_log_rate_cap_unified": float(CM2.SMC_LOG_RATE_CAP),
        "smc_n_cap_hit_lik": int(sum(int(x["n_cap_hit_lik"]) for x in passes) + int(s_ref["n_cap_hit_lik"])),
        "smc_n_cap_hit_mom": int(det["n_cap_hit_mom"]),
        "predictive_and_pit": {k: v for k, v in det.items() if k not in skip_det},
        "stationary": stat_block,
        "rollout": roll,
    }


def _smc_def_pass_t8_from_m16(
    Y16: np.ndarray,
    p16: dict[str, Any],
    dt: float,
    crn_key: tuple[Any, ...],
    seed_idx: Any,
    n_particles: int,
    detailed: bool = False,
    enable_t8: bool = True,
) -> dict[str, Any]:
    """Causal M16_obs16 -> T8 pass: filters full 16 neurons, scores target 0..7 strictly causally."""
    Ya = np.asarray(Y16, dtype=np.float64)
    T, M16 = Ya.shape
    M8 = CM2.T8_DIM
    if M16 < M8:
        raise ValueError(f"Expected M16 >= 8, got {M16}")

    A = np.asarray(p16["A"], dtype=np.float64)
    Q = 0.5 * (np.asarray(p16["Q"], dtype=np.float64) + np.asarray(p16["Q"], dtype=np.float64).T)
    C16 = np.asarray(p16["C"], dtype=np.float64)
    b16 = np.asarray(p16["b"], dtype=np.float64)
    r16 = np.asarray(p16["r"], dtype=np.float64)
    C8, b8, r8 = C16[:M8], b16[:M8], r16[:M8]
    lrv16 = np.log(r16)
    lrv8 = np.log(r8)
    d = A.shape[0]
    invQ = np.linalg.inv(Q)
    Lq = np.linalg.cholesky(Q)
    ldQ = 2.0 * float(np.sum(np.log(np.diag(Lq))))
    Id = np.eye(d, dtype=np.float64)
    logdt = math.log(float(dt))
    cap = CM2.SMC_LOG_RATE_CAP

    y_lf_16 = gammaln(Ya + 1.0)
    y_c_16 = np.sum(y_lf_16 + gammaln(r16)[None, :] - gammaln(Ya + r16[None, :]), axis=1)
    y_lf_8 = y_lf_16[:, :M8]
    y_c_8 = np.sum(y_lf_8 + gammaln(r8)[None, :] - gammaln(Ya[:, :M8] + r8[None, :]), axis=1)

    rng = np.random.default_rng(R4C.real4_seed("smc_def_crn", *crn_key, seed_idx, n_particles))
    rng_t8_1 = np.random.default_rng(CM2.mceg2_seed("t8_1step", *crn_key, seed_idx, n_particles))
    rng_pred = np.random.default_rng(CM2.mceg2_seed("t8_pred", *crn_key, seed_idx, n_particles))
    rng_pit = np.random.default_rng(CM2.mceg2_seed("t8_pit", *crn_key, seed_idx))

    burn = CM2.EVAL_BURNIN
    H_max = max(CM2.MULTISTEP_HORIZONS)
    origins = set(range(burn, T - H_max + 1, CM2.MULTISTEP_STEP))

    Z = np.zeros((n_particles, d), dtype=np.float64)
    ll_16 = 0.0
    ll_t8_1 = 0.0
    min_ess_16 = float(n_particles)
    sum_ess_16 = 0.0
    n_cap_lik = 0
    n_cap_mom = 0
    h8_t8_list: list[float] = []
    h8_t8_ess: list[float] = []
    pit_list: list[np.ndarray] = []
    z0_acc = np.zeros(M8, dtype=np.float64)
    tails_acc = {k: np.zeros(M8, dtype=np.float64) for k in CM2.TAILS_250MS}
    n_post = 0

    for t in range(T):
        if t == 0:
            mu_p = np.zeros((n_particles, d), dtype=np.float64)
            P_inv = Id; L_prior = Id; ld_p = 0.0
        else:
            mu_p = Z @ A.T
            P_inv = invQ; L_prior = Lq; ld_p = ldQ

        if enable_t8:
            # Causal 1-step marginal log p(Y_{t,0:8} | H_{t-1}^{(16)}), discarded cloud -> zero contamination
            _, inc_t8, _, nc_t8 = MCV1._defensive_mix_update_damped(
                mu_p, P_inv, L_prior, ld_p, Ya[t, :M8], C8, b8, logdt, True, r8, lrv8,
                y_lf_8[t], float(y_c_8[t]), rng_t8_1, cap,
            )
            ll_t8_1 += inc_t8
            n_cap_lik += nc_t8

            if t in origins:
                Z_br = Z.copy()
                rng_br = np.random.default_rng(CM2.mceg2_seed("t8_branch", *crn_key, seed_idx, n_particles, t))
                ll_br = 0.0
                for k in range(H_max):
                    tk = t + k
                    if tk == 0:
                        mu_pb = np.zeros((n_particles, d), dtype=np.float64)
                        Pi_b = Id; Lb = Id; ld_b = 0.0
                    else:
                        mu_pb = Z_br @ A.T
                        Pi_b = invQ; Lb = Lq; ld_b = ldQ
                    Z_br, inc_b, ess_b, nc_b = MCV1._defensive_mix_update_damped(
                        mu_pb, Pi_b, Lb, ld_b, Ya[tk, :M8], C8, b8, logdt, True, r8, lrv8,
                        y_lf_8[tk], float(y_c_8[tk]), rng_br, cap,
                    )
                    ll_br += inc_b
                    n_cap_lik += nc_b
                    h8_t8_ess.append(float(ess_b))
                h8_t8_list.append(-ll_br / float(H_max * M8))

            if detailed and t >= burn:
                Z_pred = mu_p + rng_pred.standard_normal((n_particles, d)) @ L_prior.T
                ll_p_raw = logdt + Z_pred @ C8.T + b8[None, :]
                n_cap_mom += int(np.sum(ll_p_raw > cap))
                lam_p = np.exp(np.minimum(ll_p_raw, cap))
                q_nb = r8[None, :] / (lam_p + r8[None, :])
                z0_acc += np.mean(np.power(np.maximum(q_nb, 1.0e-300), r8[None, :]), axis=0)
                for k in CM2.TAILS_250MS:
                    tk_m = np.empty(M8, dtype=np.float64)
                    for j in range(M8):
                        tk_m[j] = 1.0 - float(np.mean(EV4._nb_cdf_exact(int(k) - 1, lam_p[:, j], float(r8[j]))))
                    tails_acc[k] += tk_m
                pit_t = np.empty(M8, dtype=np.float64)
                for j in range(M8):
                    yj = int(Ya[t, j])
                    rj = float(r8[j])
                    f_hi = float(np.mean(EV4._nb_cdf_exact(yj, lam_p[:, j], rj)))
                    f_lo = 0.0 if yj == 0 else float(np.mean(EV4._nb_cdf_exact(yj - 1, lam_p[:, j], rj)))
                    pit_t[j] = f_lo + rng_pit.random() * max(f_hi - f_lo, 0.0)
                pit_list.append(pit_t)
                n_post += 1

        # Main filter update observing all 16 neurons
        Z, inc_16, ess_16, nc_16 = MCV1._defensive_mix_update_damped(
            mu_p, P_inv, L_prior, ld_p, Ya[t], C16, b16, logdt, True, r16, lrv16,
            y_lf_16[t], float(y_c_16[t]), rng, cap,
        )
        n_cap_lik += nc_16
        ll_16 += inc_16
        if ess_16 < min_ess_16:
            min_ess_16 = ess_16
        sum_ess_16 += ess_16

    out: dict[str, Any] = {
        "m16_eval_nll": float(-ll_16 / float(T * M16)),
        "m16_min_ess": float(min_ess_16),
        "m16_mean_ess": float(sum_ess_16 / float(T)),
        "t8_nll1": (float(-ll_t8_1 / float(T * M8)) if enable_t8 else None),
        "t8_h8_nll": (float(np.mean(h8_t8_list)) if (enable_t8 and h8_t8_list) else None),
        "t8_h8_ess_min": (float(np.min(h8_t8_ess)) if h8_t8_ess else None),
        "t8_h8_ess_med": (float(np.median(h8_t8_ess)) if h8_t8_ess else None),
        "n_cap_hit_lik": int(n_cap_lik),
        "n_cap_hit_mom": int(n_cap_mom),
    }
    if detailed and enable_t8 and n_post > 0:
        pit_arr = np.asarray(pit_list, dtype=np.float64).reshape(-1)
        hist, _ = np.histogram(pit_arr, bins=10, range=(0.0, 1.0), density=False)
        emp_post = Ya[burn:, :M8]
        out["t8_pit_ks_stat"] = EV4._ks_uniform(pit_arr)
        out["t8_pit_hist10_l1"] = float(np.sum(np.abs(hist / float(pit_arr.size) - 0.1)))
        out["t8_pit_cov90"] = float(np.mean((pit_arr >= 0.05) & (pit_arr <= 0.95)))
        out["t8_cond_zero_rate_mae"] = float(np.mean(np.abs(z0_acc / float(n_post) - np.mean(emp_post == 0.0, axis=0))))
        out["t8_cond_tail_mae"] = {
            str(int(k)): float(np.mean(np.abs(tails_acc[k] / float(n_post) - np.mean(emp_post >= float(k), axis=0))))
            for k in CM2.TAILS_250MS
        }
    return out


def eval_m16_common_t8(
    Y16_eval: np.ndarray,
    p16: dict[str, Any],
    dt: float,
    eval_stats_16: dict[str, Any],
    fit_stats_16: dict[str, Any],
    eval_stats_8: dict[str, Any],
    fit_stats_8: dict[str, Any],
    budget_16: dict[str, Any],
    budget_8: dict[str, Any],
    cohort: str,
    animal: str,
    d: int,
    arm: str,
    smc_particles: int = CM2.SMC_PARTICLES,
    smc_ref_particles: int = CM2.SMC_REF_PARTICLES,
    smc_seeds: tuple[int, ...] = CM2.SMC_SEEDS,
    n_rollouts: int = CM2.N_ROLLOUTS,
) -> dict[str, Any]:
    """Evaluate fitted M=16 model under both M16_obs8->T8 (representation) and M16_obs16->T8 (full online)."""
    Y8_eval = Y16_eval[:, :CM2.T8_DIM]
    p8_from_16 = {
        "d": int(d),
        "K": 0,
        "family": "nb",
        "A": p16["A"],
        "Q": p16["Q"],
        "V0": p16["V0"],
        "C": [row for row in p16["C"][:CM2.T8_DIM]],
        "b": list(p16["b"][:CM2.T8_DIM]),
        "r": list(p16["r"][:CM2.T8_DIM]),
    }
    obs8_t8 = eval_nd_mceg2(
        Y8_eval, p8_from_16, dt, eval_stats_8, fit_stats_8, budget_8,
        crn_key=(cohort, animal, 8, d),
        rollout_seed_key=(cohort, animal, 16, "obs8", d, arm),
        smc_particles=smc_particles,
        smc_ref_particles=smc_ref_particles,
        smc_seeds=smc_seeds,
        n_rollouts=n_rollouts,
    )
    crn_16 = (cohort, animal, 16, d)
    p16_passes = [
        _smc_def_pass_t8_from_m16(Y16_eval, p16, dt, crn_16, sd, smc_particles, detailed=(i == 0), enable_t8=True)
        for i, sd in enumerate(smc_seeds)
    ]
    p16_ref = _smc_def_pass_t8_from_m16(Y16_eval, p16, dt, crn_16, "ref", smc_ref_particles, detailed=False, enable_t8=True)
    det = p16_passes[0]
    t8_1s = [float(x["t8_nll1"]) for x in p16_passes]
    t8_h8s = [float(x["t8_h8_nll"]) for x in p16_passes]
    m16_1s = [float(x["m16_eval_nll"]) for x in p16_passes]

    A = np.asarray(p16["A"], dtype=np.float64)
    Q = np.asarray(p16["Q"], dtype=np.float64)
    C = np.asarray(p16["C"], dtype=np.float64)
    b = np.asarray(p16["b"], dtype=np.float64)
    rv = np.asarray(p16["r"], dtype=np.float64)
    stat_16 = MCE2.analytical_moments_full(
        A, Q, C, b, rv, dt, eval_stats=eval_stats_16, fit_stats=fit_stats_16, budget=budget_16, P_inf=np.eye(A.shape[0])
    )
    return {
        "m16_stationary": stat_16,
        "m16_obs8_to_t8": obs8_t8,
        "m16_obs16_to_t8": {
            "m16_eval_nll": float(np.mean(m16_1s)),
            "m16_eval_nll_4096": float(p16_ref["m16_eval_nll"]),
            "m16_abs_diff_4096_vs_2048": float(abs(float(p16_ref["m16_eval_nll"]) - float(np.mean(m16_1s)))),
            "t8_nll1_mean_2048": float(np.mean(t8_1s)),
            "t8_nll1_seeds_2048": t8_1s,
            "t8_nll1_4096": float(p16_ref["t8_nll1"]),
            "t8_nll1_abs_diff_4096_vs_2048": float(abs(float(p16_ref["t8_nll1"]) - float(np.mean(t8_1s)))),
            "t8_h8_seq_mean_2048": float(np.mean(t8_h8s)),
            "t8_h8_seq_seeds_2048": t8_h8s,
            "t8_h8_seq_4096": float(p16_ref["t8_h8_nll"]),
            "t8_h8_seq_abs_diff_4096_vs_2048": float(abs(float(p16_ref["t8_h8_nll"]) - float(np.mean(t8_h8s)))),
            "t8_h8_ess_min": float(min(float(x["t8_h8_ess_min"]) for x in p16_passes)),
            "t8_h8_ess_med": float(np.median([float(x["t8_h8_ess_med"]) for x in p16_passes])),
            "m16_min_ess": float(min(float(x["m16_min_ess"]) for x in p16_passes)),
            "m16_mean_ess": float(np.mean([float(x["m16_mean_ess"]) for x in p16_passes])),
            "smc_n_cap_hit_lik": int(sum(int(x["n_cap_hit_lik"]) for x in p16_passes) + int(p16_ref["n_cap_hit_lik"])),
            "smc_n_cap_hit_mom": int(det["n_cap_hit_mom"]),
            "t8_pit_ks_stat": float(det["t8_pit_ks_stat"]),
            "t8_pit_hist10_l1": float(det["t8_pit_hist10_l1"]),
            "t8_pit_cov90": float(det["t8_pit_cov90"]),
            "t8_cond_zero_rate_mae": float(det["t8_cond_zero_rate_mae"]),
            "t8_cond_tail_mae": dict(det["t8_cond_tail_mae"]),
        },
    }


def _exact_1d_grid_m16_to_t8(
    Y16: np.ndarray,
    p1d: dict[str, Any],
    dt: float,
    origins: list[int],
    H_max: int = 8,
    zmax: float = R1C.GRID_ZMAX,
    G: int = R1C.GRID_G,
) -> dict[str, Any]:
    """Exact 1D Grid HMM reference for causal M16_obs16 -> T8 (both 1-step and sequential H=8)."""
    Ya = np.asarray(Y16, dtype=np.float64)
    T, M16 = Ya.shape
    M8 = CM2.T8_DIM
    A = float(p1d["A"])
    Q = max(1.0 - A * A, 1.0e-15)
    C16 = np.asarray(p1d["C"], dtype=np.float64)
    b16 = np.asarray(p1d["b"], dtype=np.float64)
    r16 = np.asarray(p1d["r"], dtype=np.float64)

    z_grid = G1.make_grid(zmax, G)
    eta16 = z_grid[:, None] * C16[None, :] + b16[None, :]
    loglam16 = math.log(float(dt)) + np.minimum(eta16, R1C.ETA_EXP_CAP)
    diff16 = loglam16 - np.log(r16)[None, :]
    log_p16 = -np.logaddexp(0.0, -diff16)
    log_q16 = -np.logaddexp(0.0, diff16)

    ll_tab_16 = (Ya @ log_p16.T) + np.sum(r16[None, :] * log_q16, axis=1)[None, :]
    ll_tab_8 = (Ya[:, :M8] @ log_p16[:, :M8].T) + np.sum(r16[:M8][None, :] * log_q16[:, :M8], axis=1)[None, :]
    y_lf_8 = gammaln(Ya[:, :M8] + 1.0)
    y_c_8 = np.sum(y_lf_8 + gammaln(r16[:M8])[None, :] - gammaln(Ya[:, :M8] + r16[:M8][None, :]), axis=1)

    T_mat, pi0, _, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, 1.0)
    T_c = np.ascontiguousarray(T_mat)
    pi = np.asarray(pi0, dtype=np.float64).copy()

    def _logsumexp(v: np.ndarray) -> float:
        m = float(np.max(v))
        return m + math.log(float(np.sum(np.exp(v - m))))

    ll_t8_1 = 0.0
    h8_nlls = []
    bm_max = 0.0
    for t in range(T):
        pred_pi = pi if t == 0 else (pi @ T_c)
        bm_max = max(bm_max, float(pred_pi[0] + pred_pi[-1]))
        log_pred = np.log(np.maximum(pred_pi, 1.0e-300))
        ll_t8_1 += _logsumexp(log_pred + ll_tab_8[t]) - float(y_c_8[t])
        if t in origins:
            ll_h, _, _ = G1._hmm_fwd_only_numba(np.ascontiguousarray(ll_tab_8[t:t + H_max]), T_c, np.ascontiguousarray(pred_pi))
            ll_h -= float(np.sum(y_c_8[t:t + H_max]))
            h8_nlls.append(-ll_h / float(H_max * M8))
        lw = log_pred + ll_tab_16[t]
        mx = float(np.max(lw))
        w = np.exp(lw - mx)
        pi = w / float(np.sum(w))

    if bm_max > R1C.GRID_BOUNDARY_MASS_TOL and G < R1C.GRID_G_REF:
        return _exact_1d_grid_m16_to_t8(Y16, p1d, dt, origins, H_max=H_max, zmax=2.0 * zmax, G=R1C.GRID_G_REF)
    return {
        "t8_1step_nll": float(-ll_t8_1 / float(T * M8)),
        "t8_h8_seq_nll": float(np.mean(h8_nlls)),
        "grid_G": int(G),
        "max_boundary_mass": float(bm_max),
    }


def run_mceg2_oracle_smc(ext_man: dict[str, Any]) -> dict[str, Any]:
    base = MCV1.run_mceg_oracle_smc(ext_man)
    Ye16 = E1C.load_ext_mouse_panel_M("ZM_2240", 16, ext_man)["Y_eval_gap60"][:180]
    rng = np.random.default_rng(CM2.mceg2_seed("oracle_t8_grid"))
    p1 = {
        "A": np.array([[0.82]]),
        "Q": np.array([[1.0 - 0.82 ** 2]]),
        "C": rng.uniform(-0.45, 0.45, size=(16, 1)),
        "b": np.log(np.maximum(Ye16.mean(axis=0) / CM2.DT_250MS, 0.2)) - 0.08,
        "r": rng.uniform(1.5, 5.0, size=16),
    }
    H_max = max(CM2.MULTISTEP_HORIZONS)
    origins = list(range(CM2.EVAL_BURNIN, Ye16.shape[0] - H_max + 1, CM2.MULTISTEP_STEP))
    gr = _exact_1d_grid_m16_to_t8(
        Ye16,
        {"A": float(p1["A"][0, 0]), "C": p1["C"][:, 0], "b": p1["b"], "r": p1["r"]},
        CM2.DT_250MS,
        origins,
        H_max=H_max,
    )
    sp = _smc_def_pass_t8_from_m16(Ye16, p1, CM2.DT_250MS, ("orc_t8", 16, 1), 0, 2048, detailed=False, enable_t8=True)
    sp_off = _smc_def_pass_t8_from_m16(Ye16, p1, CM2.DT_250MS, ("orc_t8", 16, 1), 0, 2048, detailed=False, enable_t8=False)

    d1_err = abs(float(sp["t8_nll1"]) - float(gr["t8_1step_nll"]))
    h8_err = abs(float(sp["t8_h8_nll"]) - float(gr["t8_h8_seq_nll"]))
    contam_16 = abs(float(sp["m16_eval_nll"]) - float(sp_off["m16_eval_nll"]))
    contam_min_ess = abs(float(sp["m16_min_ess"]) - float(sp_off["m16_min_ess"]))
    contam_mean_ess = abs(float(sp["m16_mean_ess"]) - float(sp_off["m16_mean_ess"]))
    t8_ok = bool(
        d1_err <= CM2.ORACLE_H8_GRID_TOL
        and h8_err <= CM2.ORACLE_H8_GRID_TOL
        and contam_16 == 0.0
        and contam_min_ess == 0.0
        and contam_mean_ess == 0.0
    )
    return {
        "all_ok": bool(base["all_ok"] and t8_ok),
        "mceg1_smc_oracle": base,
        "m16_to_t8_grid_oracle": {
            "grid_t8_1step": float(gr["t8_1step_nll"]),
            "smc_t8_1step": float(sp["t8_nll1"]),
            "abs_diff_t8_1step": float(d1_err),
            "grid_t8_h8_seq": float(gr["t8_h8_seq_nll"]),
            "smc_t8_h8_seq": float(sp["t8_h8_nll"]),
            "abs_diff_t8_h8_seq": float(h8_err),
            "t8_h8_ess_med": float(sp["t8_h8_ess_med"]),
            "grid_G": int(gr["grid_G"]),
            "contam_m16_nll": float(contam_16),
            "contam_m16_min_ess": float(contam_min_ess),
            "contam_m16_mean_ess": float(contam_mean_ess),
            "ok": t8_ok,
        },
    }
