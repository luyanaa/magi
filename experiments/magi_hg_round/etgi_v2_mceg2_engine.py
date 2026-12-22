"""ETGI v2 MCEG2 engine: closed-form lag-1/2/4/8 moments, 61-pt GH tails, N_req, and C4 synthetic recovery."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import etgi_v2_mceg1_engine as MCE1
from experiments.magi_hg_round import etgi_v2_mceg2_common as CM2
from experiments.magi_hg_round import etgi_v2_real4_engine as E4
from experiments.magi_hg_round import etgi_v2_real4_eval as EV4

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(CM2.GH_NODES)
_GH_Z = math.sqrt(2.0) * _GH_X
_GH_PROB = _GH_W / math.sqrt(math.pi)
_LOG_RSE_EPS2 = 2.0 * math.log(CM2.RSE_EPS_TARGET)


def _gh_marginal_zero_and_tails(
    b: np.ndarray,
    K_diag: np.ndarray,
    r: np.ndarray,
    dt: float,
    tails: tuple[int, ...] = CM2.TAILS_250MS,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """61-point Gauss-Hermite exact marginal P(Y=0) and P(Y>=k) for stationary Exp-NB."""
    M = b.size
    logdt = math.log(float(dt))
    z0 = np.empty(M, dtype=np.float64)
    tk_out = {str(int(k)): np.empty(M, dtype=np.float64) for k in tails}
    for j in range(M):
        sd_j = math.sqrt(max(float(K_diag[j]), 0.0))
        rj = float(r[j])
        lrj = math.log(max(rj, 1.0e-300))
        loglam = logdt + float(b[j]) + sd_j * _GH_Z
        log_p0 = rj * (-np.logaddexp(0.0, loglam - lrj))
        z0[j] = float(np.sum(_GH_PROB * np.exp(np.maximum(log_p0, -745.0))))
        lam_safe = np.exp(np.minimum(loglam, 500.0))
        for k in tails:
            cdf_vals = np.where(loglam > 500.0, 0.0, EV4._nb_cdf_exact(int(k) - 1, lam_safe, rj))
            tk_out[str(int(k))][j] = float(np.sum(_GH_PROB * (1.0 - cdf_vals)))
    return z0, tk_out


def analytical_moments_full(
    A: np.ndarray,
    Q: np.ndarray,
    C: np.ndarray,
    b: np.ndarray,
    r: np.ndarray,
    dt: float,
    eval_stats: dict[str, Any] | None = None,
    fit_stats: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    P_inf: np.ndarray | None = None,
    lags: tuple[int, ...] = CM2.LAGS,
    tails: tuple[int, ...] = CM2.TAILS_250MS,
    include_arrays: bool = False,
) -> dict[str, Any]:
    """Closed-form GL(d)-invariant stationary lag-0/1/2/4/8 moments, 61-pt GH tails, and N_req(eps=0.10)."""
    Aa = np.asarray(A, dtype=np.float64)
    Qa = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    Ca = np.asarray(C, dtype=np.float64)
    ba = np.asarray(b, dtype=np.float64)
    ra = np.asarray(r, dtype=np.float64)

    mm = MCE1.moment_metrics_general_gauge(Aa, Qa, Ca, ba, ra, dt, P_inf=P_inf, budget=budget)
    Pinf = mm["P_inf"]
    K_diag = mm["K_diag"]
    log_mu = mm["log_mu"]
    u4 = 4.0 * K_diag
    log_n_req = np.where(u4 > 1.0e-12, MCE1._log_expm1_pos(u4) - _LOG_RSE_EPS2, -700.0)
    max_log10_n_req = float(np.max(log_n_req) / math.log(10.0))
    max_n_req = float(10.0 ** max_log10_n_req) if max_log10_n_req <= 15.0 else None

    z0_th, tail_th = _gh_marginal_zero_and_tails(ba, K_diag, ra, dt, tails=tails)

    base: dict[str, Any] = {
        "max_K_jj": float(mm["max_K_jj"]),
        "max_rse_50k": mm["max_rse_50k"],
        "max_log10_rse_50k": float(mm["max_log10_rse_50k"]),
        "max_n_req_eps010": max_n_req,
        "max_log10_n_req_eps010": max_log10_n_req,
        "r_infeasible_count": (int(mm["r_infeasible_count"]) if budget is not None else 0),
    }

    if float(np.max(log_mu)) > 200.0 or float(np.max(K_diag)) > 200.0:
        base["overflow"] = True
        if eval_stats is not None:
            base["stat_zero_rate_mae"] = float(np.mean(np.abs(z0_th - np.asarray(eval_stats["zero_rate"], dtype=np.float64))))
            base["stat_tail_mae"] = {
                str(int(k)): float(np.mean(np.abs(tail_th[str(int(k))] - np.asarray(eval_stats["tail_rates"][str(int(k))], dtype=np.float64))))
                for k in tails
            }
        if include_arrays:
            base["zero_rate_arr"] = z0_th
            base["tail_arr"] = tail_th
        return base

    mu = np.exp(log_mu)
    mu_mu = np.outer(mu, mu)
    K_mat = mm["K_mat"]
    cov0 = mu_mu * np.expm1(np.minimum(K_mat, 200.0)) + np.diag(mu)
    cov0 = cov0 + np.diag((mu * mu) * np.exp(np.minimum(K_diag, 200.0)) / ra)
    var0 = np.diag(cov0)
    fano0 = var0 / np.maximum(mu, 1.0e-300)

    lag_mats: dict[str, np.ndarray] = {}
    lag_acfs: dict[str, np.ndarray] = {}
    for l in lags:
        li = int(l)
        K_l = Ca @ (np.linalg.matrix_power(Aa, li) @ Pinf) @ Ca.T
        if float(np.max(K_l)) > 200.0:
            base["overflow"] = True
            if include_arrays:
                base["zero_rate_arr"] = z0_th
                base["tail_arr"] = tail_th
            return base
        cov_l = mu_mu * np.expm1(K_l)
        lag_mats[str(li)] = cov_l
        lag_acfs[str(li)] = np.diag(cov_l) / np.maximum(var0, 1.0e-300)

    base["overflow"] = False
    if eval_stats is not None:
        ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
        ev_var = np.diag(ev_cov)
        ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)
        mask_f = ev_fano > 1.0e-12
        base.update({
            "cov_frob_rel_eval": EV4._safe_rel_frob(cov0, ev_cov),
            "offdiag_cov_frob_rel_eval": EV4._offdiag_rel_frob(cov0, ev_cov),
            "var_ratio_max_vs_eval": float(np.max(var0 / np.maximum(ev_var, 1.0e-12))),
            "var_med_rel_eval": float(np.median(np.abs(var0 - ev_var) / np.maximum(ev_var, 1.0e-12))),
            "mean_med_rel_eval": float(np.median(np.abs(mu - np.asarray(eval_stats["mean"])) / np.maximum(np.asarray(eval_stats["mean"]), 1.0e-12))),
            "fano_med_rel_eval": (float(np.median(np.abs(fano0[mask_f] - ev_fano[mask_f]) / ev_fano[mask_f])) if np.any(mask_f) else None),
            "lag_cov_frob_rel_eval": {
                str(int(l)): EV4._safe_rel_frob(lag_mats[str(int(l))], np.asarray(eval_stats["lag_covs"][str(int(l))], dtype=np.float64))
                for l in lags
            },
            "lag_acf_mae_eval": {
                str(int(l)): float(np.mean(np.abs(lag_acfs[str(int(l))] - np.asarray(eval_stats["lag_acf_diag"][str(int(l))], dtype=np.float64))))
                for l in lags
            },
            "stat_zero_rate_mae": float(np.mean(np.abs(z0_th - np.asarray(eval_stats["zero_rate"], dtype=np.float64)))),
            "stat_tail_mae": {
                str(int(k)): float(np.mean(np.abs(tail_th[str(int(k))] - np.asarray(eval_stats["tail_rates"][str(int(k))], dtype=np.float64))))
                for k in tails
            },
        })
    if fit_stats is not None:
        ft_cov = np.asarray(fit_stats["cov"], dtype=np.float64)
        ft_var = np.diag(ft_cov)
        base.update({
            "cov_frob_rel_fit": EV4._safe_rel_frob(cov0, ft_cov),
            "offdiag_cov_frob_rel_fit": EV4._offdiag_rel_frob(cov0, ft_cov),
            "var_ratio_max_vs_fit": float(np.max(var0 / np.maximum(ft_var, 1.0e-12))),
        })
    if include_arrays:
        base["mu_arr"] = mu
        base["cov0_arr"] = cov0
        base["lag_cov_arrs"] = lag_mats
        base["lag_acf_arrs"] = lag_acfs
        base["zero_rate_arr"] = z0_th
        base["tail_arr"] = tail_th
    return base


# ---------------------------------------------------------------------------
# C4: Synthetic Parameter Recovery & 4-Start Bias Audit
# ---------------------------------------------------------------------------

def _hausdorff_eigs(e1: np.ndarray, e2: np.ndarray) -> float:
    dmat = np.abs(e1[:, None] - e2[None, :])
    return float(max(np.max(np.min(dmat, axis=1)), np.max(np.min(dmat, axis=0))))


def generate_synthetic_c4(
    regime: str,
    d: int,
    T: int,
    M: int = CM2.C4_M,
    dt: float = CM2.DT_250MS,
) -> dict[str, Any]:
    """Generate canonical P_inf=I_d Exp-NB synthetic ground truth & stationary trajectory."""
    rng_p = np.random.default_rng(CM2.mceg2_seed("c4_truth", regime, d, M))
    rng_d = np.random.default_rng(CM2.mceg2_seed("c4_data", regime, d, T, M))

    s_true = np.linspace(0.45, 0.72, d) if d > 1 else np.array([0.62], dtype=np.float64)
    u_true = np.arctanh(s_true / E4.C4.RHO_MAX)
    n_k = d * (d - 1) // 2
    k_true = rng_p.uniform(-0.35, 0.35, size=n_k) if n_k > 0 else np.zeros(0, dtype=np.float64)

    C_raw = rng_p.standard_normal((M, d))
    norms = np.maximum(np.linalg.norm(C_raw, axis=1), 1.0e-8)
    C_unit = C_raw / norms[:, None]

    if regime == "interior_feasible":
        K_tgt = rng_p.uniform(0.25, 0.90, size=M)
        mu_tgt = rng_p.uniform(0.8, 3.5, size=M)
        r_true = rng_p.uniform(2.0, 8.0, size=M)
    elif regime == "boundary_bursty":
        K_tgt = rng_p.uniform(0.30, 0.80, size=M)
        mu_tgt = rng_p.uniform(0.9, 3.0, size=M)
        r_true = rng_p.uniform(2.5, 7.0, size=M)
        K_tgt[0], K_tgt[1] = 1.85, 2.15
        mu_tgt[0], mu_tgt[1] = 1.40, 1.80
        r_true[0], r_true[1] = 0.60, 0.78
    else:
        raise ValueError(f"Unknown C4 regime: {regime}")

    C_true = C_unit * np.sqrt(K_tgt)[:, None]
    b_true = np.log(mu_tgt / float(dt)) - 0.5 * K_tgt
    raw_true = np.concatenate([u_true, k_true, C_true.reshape(-1), b_true, np.log(r_true)])

    # Verify exact decode round-trip
    Y_dummy = np.zeros((4, M), dtype=np.int32)
    mod_chk = E4.ModelNDLap2Grad(Y_dummy, d, "nb", dt)
    pt = mod_chk.decode(raw_true)
    A_true = pt["A"]
    Q_true = pt["Q"]
    Lq = np.linalg.cholesky(Q_true)

    Z = np.empty((T, d), dtype=np.float64)
    Z[0] = rng_d.standard_normal(d)
    eps = rng_d.standard_normal((T - 1, d)) @ Lq.T
    for t in range(1, T):
        Z[t] = Z[t - 1] @ A_true.T + eps[t - 1]
    eta = math.log(float(dt)) + Z @ C_true.T + b_true[None, :]
    lam = np.exp(np.minimum(eta, 30.0))
    gam = rng_d.gamma(shape=r_true[None, :], scale=lam / r_true[None, :])
    Y = rng_d.poisson(gam).astype(np.int32)

    th_mom = analytical_moments_full(
        A_true, Q_true, C_true, b_true, r_true, dt, P_inf=np.eye(d), include_arrays=True
    )
    return {
        "regime": str(regime),
        "d": int(d),
        "T": int(T),
        "M": int(M),
        "Y": Y,
        "raw_true": raw_true,
        "truth_params": {
            "A": A_true,
            "Q": Q_true,
            "C": C_true,
            "b": b_true,
            "r": r_true,
            "K_mat": C_true @ C_true.T,
            "eig_A": np.linalg.eigvals(A_true),
        },
        "truth_moments": th_mom,
    }


def make_c4_four_starts(
    Y: np.ndarray,
    raw_true: np.ndarray,
    d: int,
    dt: float,
    seed_key: tuple[Any, ...],
) -> list[np.ndarray]:
    mod = E4.ModelNDLap2Grad(Y, d, "nb", dt)
    rng = np.random.default_rng(CM2.mceg2_seed("c4_perturb", *seed_key))
    s_true = np.clip(raw_true.copy(), mod.bounds[:, 0], mod.bounds[:, 1])
    s_local = np.clip(raw_true + rng.normal(0.0, 0.08, size=raw_true.size), mod.bounds[:, 0], mod.bounds[:, 1])
    s_other = E4.make_nd_multistarts(Y, d, "nb", dt, seed_key, n_starts=2)
    return [s_true, s_local, s_other[0], s_other[1]]


def eval_c4_recovery(
    starts_res: list[dict[str, Any]],
    truth: dict[str, Any],
    dt: float,
) -> dict[str, Any]:
    tp = truth["truth_params"]
    tm = truth["truth_moments"]
    K_true = tp["K_mat"]
    K_true_norm = max(float(np.linalg.norm(K_true, "fro")), 1.0e-12)
    eig_true = tp["eig_A"]
    log_r_true = np.log(tp["r"])
    b_true = tp["b"]
    cov0_true = tm["cov0_arr"]
    lag_true = tm["lag_cov_arrs"]
    tail_true = tm["tail_arr"]

    ok_starts = [(i, s) for i, s in enumerate(starts_res) if s.get("ok")]
    feas_starts = [(i, s) for i, s in ok_starts if float(s.get("al_max_violation", 0.0)) <= CM2.FEAS_HARD_GATE_TOL]
    pool = feas_starts if feas_starts else ok_starts
    if not pool:
        return {"ok": False, "n_ok": 0, "n_feas": 0}

    wi, win = min(pool, key=lambda pair: float(pair[1]["obj_unscaled_final"]))
    wp = win["params"]
    A_h = np.asarray(wp["A"], dtype=np.float64)
    Q_h = np.asarray(wp["Q"], dtype=np.float64)
    C_h = np.asarray(wp["C"], dtype=np.float64)
    b_h = np.asarray(wp["b"], dtype=np.float64)
    r_h = np.asarray(wp["r"], dtype=np.float64)
    K_h = C_h @ C_h.T

    mm_h = analytical_moments_full(A_h, Q_h, C_h, b_h, r_h, dt, P_inf=np.eye(int(truth["d"])), include_arrays=True)
    if not mm_h["overflow"]:
        cov0_rel = EV4._safe_rel_frob(mm_h["cov0_arr"], cov0_true)
        lag_rels = {
            str(l): EV4._safe_rel_frob(mm_h["lag_cov_arrs"][str(l)], lag_true[str(l)])
            for l in CM2.LAGS
        }
        lag_mean = float(np.mean(list(lag_rels.values())))
    else:
        cov0_rel = None
        lag_rels = {str(l): None for l in CM2.LAGS}
        lag_mean = None

    tail_mae = float(np.mean([
        np.mean(np.abs(mm_h["tail_arr"][str(k)] - tail_true[str(k)]))
        for k in CM2.TAILS_250MS
    ]))

    k_mats = [np.asarray(s["params"]["C"], dtype=np.float64) @ np.asarray(s["params"]["C"], dtype=np.float64).T for _, s in ok_starts]
    max_pair_k = 0.0
    for a_i in range(len(k_mats)):
        for b_i in range(a_i + 1, len(k_mats)):
            max_pair_k = max(max_pair_k, float(np.linalg.norm(k_mats[a_i] - k_mats[b_i], "fro")) / K_true_norm)
    max_ks = [float(s["max_K_jj"]) for _, s in ok_starts]
    objs = [float(s["obj_unscaled_final"]) for _, s in ok_starts]

    return {
        "ok": True,
        "n_ok": int(len(ok_starts)),
        "n_feas": int(len(feas_starts)),
        "winner_start_idx": int(wi),
        "winner_start_label": CM2.C4_START_LABELS[int(wi)],
        "K_mat_frob_rel": float(np.linalg.norm(K_h - K_true, "fro") / K_true_norm),
        "eig_A_hausdorff": _hausdorff_eigs(np.linalg.eigvals(A_h), eig_true),
        "log_r_mae": float(np.mean(np.abs(np.log(r_h) - log_r_true))),
        "b_mae": float(np.mean(np.abs(b_h - b_true))),
        "max_K_jj": float(win["max_K_jj"]),
        "max_K_jj_true": float(np.max(np.diag(K_true))),
        "max_rse_50k": win["max_rse_50k"],
        "max_log10_rse_50k": float(win["max_log10_rse_50k"]),
        "max_log10_n_req_eps010": float(mm_h["max_log10_n_req_eps010"]),
        "al_max_violation": float(win["al_max_violation"]),
        "n_r_infeasible_final": int(win["n_r_infeasible_final"]),
        "stat_cov0_rel_vs_truth": cov0_rel,
        "stat_lag_rel_vs_truth": lag_rels,
        "stat_lag1248_rel_vs_truth": lag_mean,
        "stat_tail_mae_vs_truth": tail_mae,
        "multistart_max_K_std": float(np.std(max_ks)),
        "multistart_max_pair_K_rel": float(max_pair_k),
        "multistart_obj_spread": float(max(objs) - min(objs)),
    }


def run_mceg2_oracle_engine(ext_man: dict[str, Any]) -> dict[str, Any]:
    base = MCE1.run_mceg_oracle_engine(ext_man)

    # Independent 200,000 i.i.d. stationary-pair MC check for closed-form lag-0/1/2/4/8 & 61-pt GH tails
    rng = np.random.default_rng(CM2.mceg2_seed("oracle_lag_mc"))
    d = 2
    M = 6
    dt = CM2.DT_250MS
    A = np.array([[0.65, 0.22], [-0.18, 0.58]], dtype=np.float64)
    Q = np.eye(d) - A @ A.T
    Q = 0.5 * (Q + Q.T)
    C = np.array([[0.45, -0.30], [0.25, 0.50], [-0.55, 0.15], [0.60, 0.35], [-0.20, -0.45], [0.35, -0.40]], dtype=np.float64)
    b = np.array([1.2, 0.8, 1.5, 0.6, 1.8, 1.0], dtype=np.float64)
    r = np.array([1.2, 2.5, 0.9, 5.0, 1.8, 3.5], dtype=np.float64)

    th = analytical_moments_full(A, Q, C, b, r, dt, P_inf=np.eye(d), include_arrays=True)
    N = 200_000
    z0 = rng.standard_normal((N, d))
    lam0 = np.exp(math.log(dt) + z0 @ C.T + b[None, :])
    y0 = rng.poisson(rng.gamma(shape=r[None, :], scale=lam0 / r[None, :])).astype(np.float64)
    y0_c = y0 - np.mean(y0, axis=0, keepdims=True)

    mc_cov0 = (y0_c.T @ y0_c) / float(N)
    cov0_norm = float(np.linalg.norm(th["cov0_arr"], "fro"))
    rel_errs = {"0": EV4._safe_rel_frob(th["cov0_arr"], mc_cov0)}
    norm0_errs = {"0": float(np.linalg.norm(th["cov0_arr"] - mc_cov0, "fro") / cov0_norm)}
    for l in CM2.LAGS:
        Al = np.linalg.matrix_power(A, int(l))
        rem_cov = np.eye(d) - Al @ Al.T
        rem_cov = 0.5 * (rem_cov + rem_cov.T)
        L_rem = np.linalg.cholesky(rem_cov)
        zl = z0 @ Al.T + rng.standard_normal((N, d)) @ L_rem.T
        laml = np.exp(math.log(dt) + zl @ C.T + b[None, :])
        yl = rng.poisson(rng.gamma(shape=r[None, :], scale=laml / r[None, :])).astype(np.float64)
        yl_c = yl - np.mean(yl, axis=0, keepdims=True)
        mc_covl = (yl_c.T @ y0_c) / float(N)
        ls = str(int(l))
        rel_errs[ls] = EV4._safe_rel_frob(th["lag_cov_arrs"][ls], mc_covl)
        norm0_errs[ls] = float(np.linalg.norm(th["lag_cov_arrs"][ls] - mc_covl, "fro") / cov0_norm)

    # Exact bivariate Gauss-Hermite proof (machine precision) for d=1 lag-1/2/4/8 Exp-NB autocovariance
    a1 = 0.78
    c1 = np.array([[0.55], [-0.40], [0.70]], dtype=np.float64)
    b1 = np.array([1.1, 0.7, 1.4], dtype=np.float64)
    r1 = np.array([0.8, 2.5, 5.0], dtype=np.float64)
    th1 = analytical_moments_full(np.array([[a1]]), np.array([[1.0 - a1 * a1]]), c1, b1, r1, dt, P_inf=np.eye(1), include_arrays=True)
    biv_gh_errs: dict[str, float] = {}
    for l in CM2.LAGS:
        rho_l = a1 ** int(l)
        rem_sd = math.sqrt(max(1.0 - rho_l * rho_l, 0.0))
        z_a = _GH_Z[:, None]
        z_b = rho_l * z_a + rem_sd * _GH_Z[None, :]
        w2 = np.outer(_GH_PROB, _GH_PROB)
        cov_gh = np.empty((3, 3), dtype=np.float64)
        for i in range(3):
            lam_a = np.exp(math.log(dt) + b1[i] + c1[i, 0] * z_a)
            mu_a = float(np.sum(w2 * lam_a))
            for j in range(3):
                lam_b = np.exp(math.log(dt) + b1[j] + c1[j, 0] * z_b)
                mu_b = float(np.sum(w2 * lam_b))
                cov_gh[i, j] = float(np.sum(w2 * (lam_a - mu_a) * (lam_b - mu_b)))
        biv_gh_errs[str(int(l))] = float(np.max(np.abs(cov_gh - th1["lag_cov_arrs"][str(int(l))])))
    max_biv_gh_err = max(biv_gh_errs.values())

    mc_z0 = np.mean(y0 == 0.0, axis=0)
    z0_err = float(np.max(np.abs(th["zero_rate_arr"] - mc_z0)))
    tail_errs = {
        str(int(k)): float(np.max(np.abs(th["tail_arr"][str(int(k))] - np.mean(y0 >= float(k), axis=0))))
        for k in CM2.TAILS_250MS
    }
    max_lag_norm0_err = max(norm0_errs.values())
    max_tail_err = max(z0_err, max(tail_errs.values()))

    # Synthetic pack/unpack round-trip check
    pack_errs = {}
    for reg in CM2.C4_REGIMES:
        syn = generate_synthetic_c4(reg, d=4, T=16)
        mod = E4.ModelNDLap2Grad(syn["Y"], 4, "nb", dt)
        pd = mod.decode(syn["raw_true"])
        tp = syn["truth_params"]
        pack_errs[reg] = float(max(
            np.max(np.abs(pd["A"] - tp["A"])),
            np.max(np.abs(pd["Q"] - tp["Q"])),
            np.max(np.abs(pd["C"] - tp["C"])),
            np.max(np.abs(pd["b"] - tp["b"])),
            np.max(np.abs(pd["r"] - tp["r"])),
        ))
    max_pack_err = max(pack_errs.values())

    biv_ok = bool(max_biv_gh_err <= 1.0e-12)
    lag_ok = bool(max_lag_norm0_err <= CM2.ORACLE_MC_LAG_REL_TOL and biv_ok)
    tail_ok = bool(max_tail_err <= CM2.ORACLE_MC_TAIL_ABS_TOL)
    pack_ok = bool(max_pack_err <= CM2.ORACLE_PACK_TOL)
    return {
        "all_ok": bool(base["all_ok"] and lag_ok and tail_ok and pack_ok),
        "mceg1_engine_oracle": base,
        "closed_form_lag_biv_gh61_exact": {
            "max_abs_err_by_lag": biv_gh_errs,
            "max_abs_err": float(max_biv_gh_err),
            "tol": 1.0e-12,
            "ok": biv_ok,
        },
        "closed_form_lag_mc_200k": {
            "n_draws": N,
            "rel_frob_err_by_lag": rel_errs,
            "norm_by_cov0_err_by_lag": norm0_errs,
            "max_rel_frob_err": float(max_lag_norm0_err),
            "tol": float(CM2.ORACLE_MC_LAG_REL_TOL),
            "ok": lag_ok,
        },
        "gh61_marginal_tail_mc_200k": {
            "zero_rate_max_abs_err": z0_err,
            "tail_max_abs_err_by_k": tail_errs,
            "max_abs_err": float(max_tail_err),
            "tol": float(CM2.ORACLE_MC_TAIL_ABS_TOL),
            "ok": tail_ok,
        },
        "c4_pack_roundtrip": {
            "max_abs_err_by_regime": pack_errs,
            "max_abs_err": float(max_pack_err),
            "tol": float(CM2.ORACLE_PACK_TOL),
            "ok": pack_ok,
        },
    }
