"""P0-1: analytic joint moments J0/J1/J2/J3 for MAGI-HG predictive fields."""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone

import numpy as np
from scipy.integrate import dblquad
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize_scalar
from scipy.special import gammainc
from scipy.stats import nbinom, poisson

from experiments.magi_hg_round import amei_v1_common as A
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_common as R

MODULE = "experiments.magi_hg_round.amei_v1_moments"
SCHEMA = "magi_hg.amei_v1.moments.v1"


# ---------------------------------------------------------------------------
# Reusable latent moment kernels
# ---------------------------------------------------------------------------
def k4_from_filter(rec, W, origins, horizon):
    blocks = A.forecast_cov_blocks(rec["Ps"], rec["A"], rec["Q_calc"], origins, horizon)
    W = np.asarray(W, dtype=np.float64)
    O, H, m = len(origins), int(horizon), W.shape[0]
    K4 = np.empty((O, H, H, m, m), dtype=np.float64)
    for oi in range(O):
        for h in range(H):
            for k in range(H):
                blk = W @ blocks[oi]["cross"][h][k] @ W.T
                K4[oi, h, k] = blk
    return K4, blocks


def scale_k4(K4, s_vec):
    s = np.asarray(s_vec, dtype=np.float64)
    scale = np.sqrt(s[:, None] * s[None, :])
    return K4 * scale[None, None, None, :, :]


def _cov_bias(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[1] == 1:
        return np.array([[float(np.var(X[:, 0]))]], dtype=np.float64)
    return np.atleast_2d(np.cov(X.T, bias=True))


def exp_core(mu, K4):
    """Exact Poisson-lognormal latent covariance kernels for cumulative and temporal moments."""
    mu = np.asarray(mu, dtype=np.float64)
    K4 = np.asarray(K4, dtype=np.float64)
    O, H, m = mu.shape
    C_lat = np.zeros((m, m), dtype=np.float64)
    T_lat = np.zeros((m, H, H), dtype=np.float64)
    for oi in range(O):
        muh = mu[oi][:, None, :, None]  # (H,1,m,1)
        muk = mu[oi][None, :, None, :]  # (1,H,1,m)
        C4 = muh * muk * np.expm1(K4[oi])  # (H,H,m,m)
        C_lat += C4.sum(axis=(0, 1))
        for i in range(m):
            T_lat[i] += C4[:, :, i, i]
    C_lat /= float(O)
    T_lat /= float(O)
    vdiag = np.einsum("ohhii->ohi", K4)
    m2 = mu * mu * np.exp(np.maximum(vdiag, 0.0))
    return {
        "kind": "exp",
        "mu": mu,
        "m1": mu,
        "m2": m2,
        "C_lat": 0.5 * (C_lat + C_lat.T),
        "T_lat": T_lat,
        "rho_clip_count": 0,
        "max_abs_rho_excess": 0.0,
        "all_finite": bool(A.strict_finite(C_lat) and A.strict_finite(T_lat)),
    }


def pair_expectation_hk(a_i, v_i, a_j, v_j, rho, order, dt):
    """2D GH E[lam_i lam_j] for scalar cells and a single correlation."""
    z, w, _ = A.gh_nodes(int(order))
    r = float(np.clip(rho, -1.0, 1.0))
    a_i, v_i = float(a_i), max(float(v_i), 0.0)
    a_j, v_j = float(a_j), max(float(v_j), 0.0)
    X = z[:, None]
    Z = z[None, :]
    li = float(dt) * A.softplus(a_i + math.sqrt(v_i) * z)  # (q,)
    prop = r * X + math.sqrt(max(1.0 - r * r, 0.0)) * Z
    lj = float(dt) * A.softplus(a_j + math.sqrt(v_j) * prop)  # (q,q)
    return float(np.sum((li * w)[:, None] * lj * w[None, :]))


def softplus_core(a, v, K4, order, dt):
    """2D GH Softplus latent kernels: cumulative Cov(lambda), temporal Cov(lambda), E[lam],E[lam^2]."""
    a = np.asarray(a, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    K4 = np.asarray(K4, dtype=np.float64)
    O, H, m = a.shape
    order = int(order)
    z, w, _ = A.gh_nodes(order)
    q = len(z)
    m1, m2 = A.softplus_moments_1d(a, v, order=max(64, order), dt=dt)
    C_lat = np.zeros((m, m), dtype=np.float64)
    T_lat = np.zeros((m, H, H), dtype=np.float64)
    rho_clip = 0
    max_excess = 0.0
    chunk = max(1, min(int(O), 8))
    for i in range(m):
        for j in range(i, m):
            Kij = K4[:, :, :, i, j]
            sd_i = np.sqrt(v[:, :, i])
            sd_j = np.sqrt(v[:, :, j])
            denom = sd_i[:, :, None] * sd_j[:, None, :]
            rho_raw = np.where(denom > 0.0, Kij / np.maximum(denom, 1e-300), 0.0)
            excess = np.maximum(np.abs(rho_raw) - 1.0, 0.0)
            max_excess = max(max_excess, float(np.max(excess)))
            rho_clip += int(np.sum(excess > 1e-12))
            rho = np.clip(rho_raw, -1.0, 1.0)
            cov_sum_by_o = np.zeros(O, dtype=np.float64)
            T_pair = np.zeros((H, H), dtype=np.float64)
            for start in range(0, O, chunk):
                stop = min(O, start + chunk)
                oc = stop - start
                ai = a[start:stop, :, i][:, :, None]
                aj = a[start:stop, :, j][:, None, :]
                sdi = sd_i[start:stop][:, :, None]
                sdj = sd_j[start:stop][:, None, :]
                r_c = rho[start:stop]
                # li at h: (oc,H,1,q); lj at (h,k): (oc,H,H,q,q)
                arg_i = ai[..., None] + sdi[..., None] * z[None, None, None, :]
                li = float(dt) * A.softplus(arg_i)
                arg_j = (aj[..., None, None]
                         + sdj[..., None, None]
                         * (r_c[..., None, None] * z[None, None, None, :, None]
                            + np.sqrt(np.maximum(1.0 - r_c * r_c, 0.0))[..., None, None]
                            * z[None, None, None, None, :]))
                lj = float(dt) * A.softplus(arg_j)
                liw = li[:, :, 0, :] * w[None, None, :]  # (oc,H,q)
                ljw = lj * w[None, None, None, None, :]  # (oc,H,H,q,q)
                E_pair = np.sum(liw[:, :, None, :, None] * ljw, axis=(-2, -1))
                outer = m1[start:stop, :, i][:, :, None] * m1[start:stop, :, j][:, None, :]
                cov_hk = E_pair - outer
                cov_sum_by_o[start:stop] = cov_hk.sum(axis=(1, 2))
                if i == j:
                    T_pair += cov_hk.mean(axis=0)
            C_pair = float(np.mean(cov_sum_by_o))
            C_lat[i, j] = C_pair
            C_lat[j, i] = C_pair
            if i == j:
                T_lat[i] = T_pair
    return {
        "kind": "softplus",
        "a": a,
        "v": v,
        "m1": m1,
        "m2": m2,
        "C_lat": 0.5 * (C_lat + C_lat.T),
        "T_lat": T_lat,
        "rho_clip_count": int(rho_clip),
        "max_abs_rho_excess": float(max_excess),
        "gh_order": order,
        "all_finite": bool(A.strict_finite(C_lat) and A.strict_finite(T_lat)
                           and A.strict_finite(m1) and A.strict_finite(m2)),
    }


def conditional_cumulative_cov(core, r=None):
    """Conditional covariance of cumulative H-step counts, averaged over origins."""
    m = core["m1"].shape[-1]
    S = core["C_lat"].copy()
    extra = np.mean(np.sum(core["m1"], axis=1), axis=0)
    if r is not None:
        rr = np.broadcast_to(np.asarray(r, dtype=np.float64), (m,))
        extra = extra + np.mean(np.sum(core["m2"], axis=1), axis=0) / rr
    S[np.diag_indices(m)] += extra
    return 0.5 * (S + S.T)


def temporal_cond_cov(core, r=None):
    """Per-probe conditional temporal covariance HxH averaged over origins."""
    m, H, _ = core["T_lat"].shape
    T = core["T_lat"].copy()
    extra = np.mean(core["m1"], axis=0)  # (H,m)
    if r is not None:
        rr = np.broadcast_to(np.asarray(r, dtype=np.float64), (m,))
        extra = extra + np.mean(core["m2"], axis=0) / rr[None, :]
    for i in range(m):
        T[i][np.diag_indices(H)] += extra[:, i]
    return T


def _corr_from_cov(C):
    d = np.sqrt(np.maximum(np.diag(C), 1e-300))
    return C / (d[:, None] * d[None, :])


def lag1_stats(T_cond, T_emp):
    m, H, _ = T_cond.shape
    pred = np.zeros(m)
    emp = np.zeros(m)
    for i in range(m):
        cp = _corr_from_cov(T_cond[i])
        ce = _corr_from_cov(T_emp[i])
        pred[i] = float(np.mean([cp[h, h + 1] for h in range(H - 1)]))
        emp[i] = float(np.mean([ce[h, h + 1] for h in range(H - 1)]))
    return {
        "lag1_pred_by_probe": [float(x) for x in pred],
        "lag1_emp_by_probe": [float(x) for x in emp],
        "mean_abs_diff": float(np.mean(np.abs(pred - emp))),
        "max_abs_diff": float(np.max(np.abs(pred - emp))),
    }


def empirical_temporal_cov(obs_future):
    O, H, m = obs_future.shape
    out = np.empty((m, H, H), dtype=np.float64)
    for i in range(m):
        out[i] = _cov_bias(obs_future[:, :, i])
    return out


# ---------------------------------------------------------------------------
# Synthetic J0/J1/J2 benchmark
# ---------------------------------------------------------------------------
def _stationary_cov(A_mat, Q):
    return A.cov_from_matrix(solve_discrete_lyapunov(A_mat, Q))


def _synthetic_blocks(A_mat, Q, H):
    P0 = _stationary_cov(A_mat, Q)
    ph = []
    P = P0.copy()
    for _ in range(H):
        P = A_mat @ P @ A_mat.T + Q
        P = 0.5 * (P + P.T)
        ph.append(P)
    blocks = [[None] * H for _ in range(H)]
    for h in range(H):
        for k in range(H):
            if h <= k:
                blk = ph[h] @ np.linalg.matrix_power(A_mat, k - h).T
            else:
                blk = np.linalg.matrix_power(A_mat, h - k) @ ph[k]
            blocks[h][k] = blk
    Pinf = P0
    return {"P": ph, "cross": blocks}, P0, Pinf


def _sim_latent_paths(rng, n_draws, A_mat, Q, P0, H):
    k = A_mat.shape[0]
    L0 = np.linalg.cholesky(A.cov_from_matrix(P0) + 1e-14 * np.eye(k))
    Lq = np.linalg.cholesky(A.cov_from_matrix(Q) + 1e-14 * np.eye(k))
    z = np.empty((n_draws, H, k), dtype=np.float64)
    z[:, 0, :] = rng.standard_normal((n_draws, k)) @ L0.T
    eps = rng.standard_normal((n_draws, H - 1, k)) @ Lq.T
    for h in range(1, H):
        z[:, h, :] = z[:, h - 1, :] @ A_mat.T + eps[:, h - 1, :]
    return z


def run_synthetic(proto):
    cfg = proto["moments"]
    syn = cfg["synthetic"]
    seed = int(syn["seed"])
    A_mat = np.asarray(syn["A"], dtype=np.float64)
    Q = np.diag(np.asarray(syn["Q_diag"], dtype=np.float64))
    W = np.asarray(syn["W"], dtype=np.float64)
    b = np.asarray(syn["b"], dtype=np.float64)
    r_vec = np.asarray(syn["r"], dtype=np.float64)
    H = int(syn["horizon"])
    m = W.shape[0]
    dt = float(B.DT)
    logdt = math.log(dt)
    blocks, P0, Pinf = _synthetic_blocks(A_mat, Q, H)
    # Single stationary origin field
    K = A.loading_cross_cov(W, blocks)
    K4 = np.empty((1, H, H, m, m), dtype=np.float64)
    for h in range(H):
        for k in range(H):
            K4[0, h, k] = K[h * m:(h + 1) * m, k * m:(k + 1) * m]
    v_diag = np.diagonal(K).reshape(H, m)
    mu = dt * np.exp(logdt + b[None, :] + 0.5 * v_diag)
    # mu_h depends on h through v; plug-in log-mean loc = logdt + b constant
    loc_exp = np.broadcast_to((logdt + b)[None, :], (H, m))
    mu = dt * np.exp(loc_exp + 0.5 * v_diag)
    core_j1 = exp_core(mu[None, :, :], K4)
    S_j1 = conditional_cumulative_cov(core_j1, r=None)
    mean_j1 = mu.sum(axis=0)
    # Softplus mean matching at each cell
    a_sp, solve_info = A.solve_softplus_intercepts(mu, v_diag, order=64, dt=dt)
    core_j2 = softplus_core(a_sp[None, :, :], v_diag[None, :, :], K4,
                            order=int(cfg["gh_order_main"]), dt=dt)
    S_j2_pois = conditional_cumulative_cov(core_j2, r=None)
    S_j2_nb = conditional_cumulative_cov(core_j2, r=r_vec)
    mean_j2 = core_j2["m1"][0].sum(axis=1)
    # MC2048 J0 baseline
    rng = np.random.default_rng(seed)
    nd = int(cfg["j0_draws"])
    z_path = _sim_latent_paths(rng, nd, A_mat, Q, P0, H)
    proj = np.einsum("shk,mk->shm", z_path, W)
    lam_exp = dt * np.exp(loc_exp[None, :, :] + proj)
    y_exp = rng.poisson(lam_exp).astype(np.float64)
    cum_exp = y_exp.sum(axis=1)
    S_mc_exp = _cov_bias(cum_exp)
    mean_mc_exp = np.mean(cum_exp, axis=0)
    lam_sp = dt * A.softplus(a_sp[None, :, :] + proj)
    y_sp = rng.poisson(lam_sp).astype(np.float64)
    cum_sp = y_sp.sum(axis=1)
    S_mc_sp = _cov_bias(cum_sp)
    mean_mc_sp = np.mean(cum_sp, axis=0)
    # NB draws with per-probe r
    lam_nb = dt * A.softplus(a_sp[None, :, :] + proj)
    y_nb = np.empty_like(lam_nb)
    for i in range(m):
        p = r_vec[i] / (r_vec[i] + lam_nb[:, :, i])
        y_nb[:, :, i] = nbinom.rvs(r_vec[i], p, random_state=rng).astype(np.float64)
    cum_nb = y_nb.sum(axis=1)
    S_mc_nb = _cov_bias(cum_nb)
    mean_mc_nb = np.mean(cum_nb, axis=0)
    T_mc_emp = empirical_temporal_cov(y_sp)
    lag1_j2 = lag1_stats(temporal_cond_cov(core_j2, r=None), T_mc_emp)
    records = {
        "j1": {
            "S_cond": S_j1.tolist(),
            "mean_cum": mean_j1.tolist(),
            "trace": float(np.trace(S_j1)),
            "min_eig": A.min_eig_sym(S_j1),
            "mc_rel_frob": A.rel_frob(S_mc_exp, S_j1),
            "mc_mean_max_rel_err": float(np.max(np.abs(mean_mc_exp - mean_j1) / np.maximum(mean_j1, 1e-300))),
            "mc_draws": nd,
        },
        "j2": {
            "softplus_solve": solve_info,
            "intercepts": a_sp.tolist(),
            "S_cond_poisson": S_j2_pois.tolist(),
            "S_cond_nb": S_j2_nb.tolist(),
            "r_demo": r_vec.tolist(),
            "mean_cum": mean_j2.tolist(),
            "poisson_mc_rel_frob": A.rel_frob(S_mc_sp, S_j2_pois),
            "nb_mc_rel_frob": A.rel_frob(S_mc_nb, S_j2_nb),
            "poisson_min_eig": A.min_eig_sym(S_j2_pois),
            "nb_min_eig": A.min_eig_sym(S_j2_nb),
            "temporal_lag1": lag1_j2,
        },
    }
    records["j1"]["pass"] = bool(
        records["j1"]["mc_rel_frob"] <= float(cfg["mc_rel_frob_tol"])
        and records["j1"]["min_eig"] >= -float(cfg["psd_tol"]))
    records["j2"]["pass"] = bool(
        solve_info["max_rel_err"] <= float(cfg["mean_match_tol"])
        and records["j2"]["poisson_mc_rel_frob"] <= float(cfg["mc_rel_frob_tol"])
        and records["j2"]["nb_mc_rel_frob"] <= float(cfg["mc_rel_frob_tol"])
        and records["j2"]["poisson_min_eig"] >= -float(cfg["psd_tol"])
        and records["j2"]["nb_min_eig"] >= -float(cfg["psd_tol"]))
    records["all_finite"] = bool(A.strict_finite(records))
    return records


# ---------------------------------------------------------------------------
# Real-data J1
# ---------------------------------------------------------------------------
def _animal_source(animal):
    path = R.old_p0b_cell_path(animal)
    cell = A.load_json(path)
    data = B.build_animal_arm_data(animal, cell)
    return path, cell, data


def arm_fields(data, arm):
    eta = np.asarray(data["eta_eval"], dtype=np.float64)
    v = np.maximum(np.asarray(data["v_eval"], dtype=np.float64), 0.0)
    s = np.asarray(data["s_vec"], dtype=np.float64)
    logdt = math.log(float(B.DT))
    if arm == "S2":
        return logdt + eta, v, np.ones_like(s), s
    if arm == "S3":
        return logdt + eta - 0.5 * (s - 1.0)[None, None, :] * v, s[None, None, :] * v, s, s
    raise ValueError(f"unknown arm {arm}")


def _cumulative_trace_mc_se(mu, K, S_draws):
    """Approximate MC SE of trace(S_cond) for S draws/origin.

    Uses exact Poisson-lognormal fourth moments of cumulative counts and
    ignores cross-probe covariance of the sample-variance estimator; this is
    a conservative admissibility diagnostic for archived MC2048 comparisons.
    """
    import itertools
    O, H, m = mu.shape
    tuples = {k: np.asarray(list(itertools.product(range(H), repeat=k)), dtype=np.int64)
              for k in (1, 2, 3, 4)}
    var_sum = 0.0
    for o in range(O):
        for i in range(m):
            Kp = K[o, :, :, i, i]
            mm = mu[o, :, i].astype(np.float64)
            moms = {}
            for k in (1, 2, 3, 4):
                t = tuples[k]
                sub = Kp[t[:, :, None], t[:, None, :]]
                q = sub.sum(axis=(1, 2))
                prod = mm[t].prod(axis=1)
                moms[k] = float(np.sum(prod * np.exp(0.5 * q)))
            m1, m2, m3, m4 = (moms[k] for k in (1, 2, 3, 4))
            eY2 = m2 + m1
            eY4 = m4 + 6.0 * m3 + 7.0 * m2 + m1
            var = eY2 - m1 * m1
            v_s2 = (eY4 - ((S_draws - 3.0) / (S_draws - 1.0)) * var * var) / S_draws
            var_sum += max(float(v_s2), 0.0)
    se = math.sqrt(var_sum) / float(O)
    return float(se)


def _archived_lag1_diff(arch, lag1):
    bp = arch["temporal"]["by_probe"]
    diffs = []
    n_null = 0
    for i, p in enumerate(B.PROBES):
        lc = bp[str(p)]["conditional"]["lag_corr"]["1"]
        if lc["pred"] is None or lc["emp"] is None:
            n_null += 1
            continue
        diffs.append(abs(float(lc["pred"]) - float(lag1["lag1_pred_by_probe"][i])))
        diffs.append(abs(float(lc["emp"]) - float(lag1["lag1_emp_by_probe"][i])))
    return {
        "max_abs_diff_nonnull": float(max(diffs)) if diffs else 0.0,
        "n_null_probes": int(n_null),
    }


def run_j1_real(proto, archived_score):
    cfg = proto["moments"]
    out = {}
    for animal in B.ANIMALS:
        path, cell, data = _animal_source(animal)
        rec = data["rec"]
        K4_raw, blocks = k4_from_filter(rec, rec["plugin_W"], B.ORIGINS, B.HORIZON)
        arm_out = {}
        for arm in ("S2", "S3"):
            lm, vv, s, s_vec = arm_fields(data, arm)
            K4 = scale_k4(K4_raw, s_vec) if arm == "S3" else K4_raw
            # For S3, latent log field lm and K4 correspond to scaled fluctuations.
            mu = np.exp(np.clip(lm + 0.5 * vv, -745.0, 700.0))
            core = exp_core(mu, K4)
            S_cond = conditional_cumulative_cov(core, r=None)
            mu_cum = mu.sum(axis=1)
            C_mu = _cov_bias(mu_cum)
            S_pooled = S_cond + C_mu
            obs_cum = data["obs_future"].sum(axis=1)
            S_emp = _cov_bias(obs_cum)
            T_cond = temporal_cond_cov(core, r=None)
            T_emp = empirical_temporal_cov(data["obs_future"])
            lag1 = lag1_stats(T_cond, T_emp)
            se_trace = _cumulative_trace_mc_se(mu, K4, int(cfg["j0_draws"]))
            trace_an = float(np.trace(S_cond))
            arch = archived_score["sections"]["P0-C"]["animals"][animal]["arms"][arm]["H"]["8"]
            jv = arch["joint_v2"]
            arch_S = np.asarray(jv["S_cond"], dtype=np.float64)
            arch_Cmu = np.asarray(jv["C_mu"], dtype=np.float64)
            arch_Sp = np.asarray(jv["S_pooled"], dtype=np.float64)
            arch_Semp = np.asarray(jv["S_emp"], dtype=np.float64)
            tol = float(cfg["mc_rel_frob_tol"])
            rel_s = A.rel_frob(S_cond, arch_S)
            rel_sp = A.rel_frob(S_pooled, arch_Sp)
            mc_trace_rel_se = float(se_trace / max(trace_an, 1e-300))
            admissible = bool(mc_trace_rel_se <= tol)
            lag_cmp = _archived_lag1_diff(arch, lag1)
            trace_arch = float(jv["S_cond_trace"])
            trace_z = float(abs(trace_arch - trace_an) / max(se_trace, 1e-300))
            within_tol = bool(rel_s <= tol and rel_sp <= tol
                              and lag_cmp["max_abs_diff_nonnull"] <= tol)
            metric = {
                "S_cond_trace": trace_an,
                "S_cond_rel_frob_vs_archived_mc2048": rel_s,
                "C_mu_rel_frob_vs_archived": A.rel_frob(C_mu, arch_Cmu),
                "S_pooled_rel_frob_vs_archived_mc2048": rel_sp,
                "S_pooled_rel_frob_vs_archived_pooled": rel_sp,
                "archived_mc_trace_rel_se": mc_trace_rel_se,
                "archived_mc_trace_z_approx": trace_z,
                "archived_mc_admissible": admissible,
                "archived_mc_within_frob_tol": within_tol,
                "archived_mc_check_status": (
                    "converged_within_tol" if admissible else
                    "mc2048_not_converged_heavy_tail"),
                "archived_temporal_lag1_comparison": lag_cmp,
                "trace_ratio_vs_emp": float(np.trace(S_cond) / np.trace(S_emp)),
                "archived_trace_ratio_vs_emp": float(jv["metrics_vs_emp"]["S_cond"]["trace_ratio"]),
                "C_mu_min_eig": A.min_eig_sym(C_mu),
                "S_cond_min_eig": A.min_eig_sym(S_cond),
                "S_pooled_min_eig": A.min_eig_sym(S_pooled),
                "S_cond_symmetry_max_abs": float(np.max(np.abs(S_cond - S_cond.T))),
                "S_pooled_symmetry_max_abs": float(np.max(np.abs(S_pooled - S_pooled.T))),
                "decomposition_max_abs": float(np.max(np.abs(S_pooled - (S_cond + C_mu)))),
                "lag1": lag1,
                "archived_temporal_summary": arch["temporal"]["summary"],
                "archived_temporal_cond_lag1_mean": float(
                    arch["temporal"]["summary"]["mean_abs_lag_corr_error_cond"]),
                "archived_joint_metrics": {
                    k: {
                        kk: float(mv[kk])
                        for kk in ("corr_rel_frob", "cov_rel_frob",
                                   "trace_emp", "trace_pred", "trace_ratio")
                        if kk in mv and mv[kk] is not None
                    }
                    for k in ("S_cond", "S_pooled")
                    for mv in [jv.get("metrics_vs_emp", {}).get(k, {})]
                    if mv
                } if isinstance(jv.get("metrics_vs_emp"), dict) else "not_available",
            }
            metric["archived_mc_check_pass"] = bool(
                (admissible and within_tol) or
                ((not admissible) and trace_z <= 3.0))
            metric["identity_pass"] = bool(
                metric["decomposition_max_abs"] <= 1e-8
                and metric["S_cond_min_eig"] >= -float(cfg["psd_tol"])
                and metric["S_pooled_min_eig"] >= -float(cfg["psd_tol"])
                and metric["C_mu_min_eig"] >= -float(cfg["psd_tol"])
                and metric["S_pooled_symmetry_max_abs"] <= 1e-10
                and metric["C_mu_rel_frob_vs_archived"] <= 1e-8)
            arm_out[arm] = metric
        # S3 preserves conditional mean of S2
        lm_s2, vv_s2, _, _ = arm_fields(data, "S2")
        lm_s3, vv_s3, _, _ = arm_fields(data, "S3")
        mu_s2 = np.exp(np.clip(lm_s2 + 0.5 * vv_s2, -745.0, 700.0))
        mu_s3 = np.exp(np.clip(lm_s3 + 0.5 * vv_s3, -745.0, 700.0))
        s3_mean_diff = float(np.max(np.abs(mu_s2 - mu_s3)))
        out[animal] = {
            "p0b_path": path,
            "p0b_sha256": A.sha_file(path),
            "s_match": bool(data["s_match"]),
            "s_max_abs_diff": float(data["s_max_abs_diff"]),
            "s3_mean_preservation_max_abs": s3_mean_diff,
            "arms": arm_out,
            "all_finite": bool(A.strict_finite(arm_out) and math.isfinite(s3_mean_diff)),
        }
    archived_pass = bool(all(
        out[a]["arms"][arm]["archived_mc_check_pass"]
        for a in out for arm in ("S2", "S3")))
    return {
        "animals": out,
        "archived_check_pass": archived_pass,
        "all_finite": bool(all(v["all_finite"] for v in out.values())),
        "note": ("S_cond/S_pooled analytic J1 is primary; archived MC2048 is comparison only. "
                 "Archived comparison is checked only when the analytic MC relative SE of "
                 "trace(S_cond) <= mc_rel_frob_tol; heavy-tail arms are flagged "
                 "mc2048_not_converged_heavy_tail and checked by trace z<=3 instead, never "
                 "claimed as within-tolerance. Archived T_cond raw matrix is not stored; "
                 "lag1 conditional correlations are compared where non-null."),
        "no_mc2048_truth": True,
    }


# ---------------------------------------------------------------------------
# Real-data J2 (Softplus-Poisson/NB) + order convergence + dblquad
# ---------------------------------------------------------------------------
def _quadrature_conv_test(a, v, K4, cfg):
    orders = [int(x) for x in cfg["gh_order_convergence"]]
    dt = float(B.DT)
    O, H, m = a.shape
    flat_v = v[0].sum(axis=0)
    i_hi = int(np.argmax(flat_v))
    j_hi = int(np.argmin(flat_v))
    h_hi = int(np.argmax(v[0, :, i_hi]))
    h_j = int(np.argmax(v[0, :, j_hi]))
    k_hi = min(h_hi + 1, H - 1)
    pair_cases = []
    for label, o, i, h, j, k in (
        ("diag_high_v_hk", 0, i_hi, h_hi, i_hi, k_hi),
        ("cross_high_low_v", 0, i_hi, h_hi, j_hi, h_j),
    ):
        ai = float(a[o, h, i])
        vi = float(v[o, h, i])
        aj = float(a[o, k, j])
        vj = float(v[o, k, j])
        Kij = float(K4[o, h, k, i, j])
        rho = 0.0 if vi <= 0 or vj <= 0 else float(Kij / math.sqrt(vi * vj))
        vals = [pair_expectation_hk(ai, vi, aj, vj, rho, q, dt) for q in orders]
        r = float(np.clip(rho, -1.0, 1.0))
        sc = math.sqrt(max(1.0 - r * r, 0.0))

        def integrand(z, x):
            x = float(x)
            z = float(z)
            phi = math.exp(-0.5 * x * x - 0.5 * z * z) / (2.0 * math.pi)
            li = dt * float(A.softplus(ai + math.sqrt(vi) * x))
            lj = dt * float(A.softplus(aj + math.sqrt(vj) * (r * x + sc * z)))
            return li * lj * phi

        dq = float(dblquad(integrand, -8.0, 8.0, lambda _x: -8.0, lambda _x: 8.0,
                           epsabs=float(cfg["dblquad_epsabs"]),
                           epsrel=float(cfg["dblquad_epsrel"]))[0])
        rels = [abs(vals[idx] - vals[-1]) / max(abs(vals[-1]), 1e-300) for idx in range(len(orders))]
        pair_cases.append({
            "label": label, "o": o, "i": i, "h": h, "j": j, "k": k,
            "a_i": ai, "v_i": vi, "a_j": aj, "v_j": vj,
            "rho": rho, "orders": orders, "values": vals,
            "rel_diff_vs_max_order": rels,
            "dblquad": dq,
            "dblquad_rel_diff_max_order": abs(vals[-1] - dq) / max(abs(dq), 1e-300),
        })
    max_conv_32 = max(max(c["rel_diff_vs_max_order"][c["orders"].index(32)]
                          for c in pair_cases if 32 in c["orders"]), 0.0)
    max_dbl = max(c["dblquad_rel_diff_max_order"] for c in pair_cases)
    return {
        "orders": orders,
        "cases": pair_cases,
        "max_rel_conv_32_vs_max": float(max_conv_32),
        "max_dblquad_rel_diff": float(max_dbl),
        "pass": bool(max_conv_32 <= float(cfg["convergence_rel_tol"])
                     and max_dbl <= float(cfg["dblquad_rel_tol"])),
        "all_finite": bool(A.strict_finite(pair_cases)),
    }

def run_j2_real(proto):
    cfg = proto["moments"]
    out = {}
    dt = float(B.DT)
    for animal in cfg["priority_softplus_animals"]:
        t0 = time.time()
        path, cell, data = _animal_source(animal)
        rec = data["rec"]
        K4, blocks = k4_from_filter(rec, rec["plugin_W"], B.ORIGINS, B.HORIZON)
        lm, vv, s, s_vec = arm_fields(data, "S2")
        mu = np.exp(np.clip(lm + 0.5 * vv, -745.0, 700.0))
        a_sp, solve_info = A.solve_softplus_intercepts(mu, vv, order=64, dt=dt)
        conv = _quadrature_conv_test(a_sp, vv, K4, cfg)
        core = softplus_core(a_sp, vv, K4, order=int(cfg["gh_order_main"]), dt=dt)
        S_pois = conditional_cumulative_cov(core, r=None)
        r_demo = np.full(mu.shape[-1], 2.0)
        S_nb = conditional_cumulative_cov(core, r=r_demo)
        C_mu = _cov_bias(core["m1"].sum(axis=1))
        S_pooled_pois = S_pois + C_mu
        T_cond = temporal_cond_cov(core, r=None)
        T_emp = empirical_temporal_cov(data["obs_future"])
        lag1 = lag1_stats(T_cond, T_emp)
        out[animal] = {
            "p0b_path": path,
            "p0b_sha256": A.sha_file(path),
            "date_arm": "S2",
            "gh_order_main": int(cfg["gh_order_main"]),
            "softplus_intercepts": a_sp.tolist(),
            "softplus_solve": solve_info,
            "convergence": conv,
            "core": {
                "rho_clip_count": int(core["rho_clip_count"]),
                "max_abs_rho_excess": float(core["max_abs_rho_excess"]),
                "m1_max": float(np.max(core["m1"])),
                "m2_max": float(np.max(core["m2"])),
            },
            "S_cond_poisson_trace": float(np.trace(S_pois)),
            "S_cond_poisson_min_eig": A.min_eig_sym(S_pois),
            "S_cond_poisson_symmetry_max_abs": float(np.max(np.abs(S_pois - S_pois.T))),
            "S_cond_nb_r2_trace": float(np.trace(S_nb)),
            "S_cond_nb_r2_min_eig": A.min_eig_sym(S_nb),
            "S_pooled_poisson_trace": float(np.trace(S_pooled_pois)),
            "S_pooled_poisson_min_eig": A.min_eig_sym(S_pooled_pois),
            "S_pooled_decomposition_max_abs": float(
                np.max(np.abs(S_pooled_pois - (S_pois + C_mu)))),
            "C_mu_min_eig": A.min_eig_sym(C_mu),
            "temporal_lag1": lag1,
            "seconds": float(time.time() - t0),
            "all_finite": bool(A.strict_finite(S_pois) and A.strict_finite(S_nb)
                               and A.strict_finite(C_mu) and A.strict_finite(lag1)),
        }
    return {
        "animals": out,
        "all_finite": bool(all(v["all_finite"] for v in out.values())),
        "note": "Softplus moments use 2D GH with mean-matched intercepts; NB demo uses fixed r=2.0 for diagonal formula audit.",
    }


# ---------------------------------------------------------------------------
# J3 importance-sampling rare-tail reference
# ---------------------------------------------------------------------------
def _j3_reference(a_i, v_i, a_j, v_j, rho, k_i, k_j, order, dt):
    z, w, _ = A.gh_nodes(int(order))
    X = z[:, None]
    Z = z[None, :]
    sc = math.sqrt(max(1.0 - float(rho) ** 2, 0.0))
    li = dt * A.softplus(a_i + math.sqrt(v_i) * z)
    lj = dt * A.softplus(a_j + math.sqrt(v_j) * (float(rho) * z[:, None] + sc * z[None, :]))
    ti = gammainc(float(k_i), li)
    tj = gammainc(float(k_j), lj)
    marg_i = float(np.sum(ti * w))
    joint_val = float(np.sum((ti * w)[:, None] * tj * w[None, :]))
    return marg_i, joint_val


def run_j3(proto):
    cfg = proto["moments"]
    dt = float(B.DT)
    # Rare-tail synthetic softplus-Poisson case (documented constants)
    a_i, a_j = 1.8, 1.5
    v_i, v_j = 1.5, 2.0
    rho = 0.6
    k_i, k_j = 25, 20
    n, seed = int(cfg["is_draws"]), int(cfg["synthetic"]["seed"]) + 101
    ref_i, ref_joint = _j3_reference(a_i, v_i, a_j, v_j, rho, k_i, k_j, 128, dt)
    # Deterministic exponential-tilt proposal mean along the rare-tail direction.
    # Damping alpha is set from the normal-weight ESS identity exp(-mu' Sigma^-1 mu)
    # to keep the predicted ESS at least 2.5 times the protocol floor.
    t_i = max(0.0, (math.log(k_i / dt) - a_i) / math.sqrt(v_i))
    t_j = max(0.0, (math.log(k_j / dt) - a_j) / math.sqrt(v_j))
    t = 0.5 * (t_i + t_j)
    Sigma = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
    Sinv = np.linalg.inv(Sigma)
    L = np.linalg.cholesky(Sigma)
    raw_mu = np.asarray([t, t], dtype=np.float64)
    q_raw = float(raw_mu @ Sinv @ raw_mu)
    ess_floor = float(cfg["is_ess_min"])
    alpha = min(1.0, math.sqrt(max(math.log(n / (2.5 * ess_floor)), 0.0)
                             / max(q_raw, 1e-300)))
    mu_prop = alpha * raw_mu
    q_prop = float(mu_prop @ Sinv @ mu_prop)
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, 2))
    X = mu_prop[None, :] + g @ L.T
    log_target = -0.5 * np.einsum("ni,ij,nj->n", X, Sinv, X)
    shift = X - mu_prop[None, :]
    log_prop = -0.5 * np.einsum("ni,ij,nj->n", shift, Sinv, shift)
    logw = log_target - log_prop
    logw -= np.max(logw)
    w = np.exp(logw)
    w /= np.mean(w)
    li = dt * A.softplus(a_i + math.sqrt(v_i) * X[:, 0])
    lj = dt * A.softplus(a_j + math.sqrt(v_j) * X[:, 1])
    gi = gammainc(float(k_i), li)
    gij = gi * gammainc(float(k_j), lj)
    est_i = float(np.mean(w * gi))
    est_joint = float(np.mean(w * gij))
    # Weighted standard errors
    ess = float((np.sum(w) ** 2) / np.sum(w * w))
    se_i = float(np.sqrt(np.sum((w * (gi - est_i)) ** 2) / (n * n)))
    se_joint = float(np.sqrt(np.sum((w * (gij - est_joint)) ** 2) / (n * n)))
    z_i = abs(est_i - ref_i) / max(se_i, 1e-300)
    z_joint = abs(est_joint - ref_joint) / max(se_joint, 1e-300)
    # Also compute simple Monte Carlo tail for comparison
    rng_mc = np.random.default_rng(seed + 7)
    Z = rng_mc.standard_normal((n, 2))
    Xm = Z @ L.T
    lim = dt * A.softplus(a_i + math.sqrt(v_i) * Xm[:, 0])
    ljm = dt * A.softplus(a_j + math.sqrt(v_j) * Xm[:, 1])
    gim = gammainc(float(k_i), lim)
    gijm = gim * gammainc(float(k_j), ljm)
    mc_i, mc_j = float(np.mean(gim)), float(np.mean(gijm))
    out = {
        "case": {
            "a_i": a_i, "a_j": a_j, "v_i": v_i, "v_j": v_j, "rho": rho,
            "k_i": k_i, "k_j": k_j, "n_draws": n, "seed": seed,
            "tilt_component_mean": t,
            "proposal": "correlated standard normal exponentially tilted in mean",
            "proposal_raw_mu": [float(x) for x in raw_mu],
            "proposal_raw_qform": float(q_raw),
            "proposal_damping_alpha": float(alpha),
            "proposal_mu": [float(x) for x in mu_prop],
            "proposal_qform": float(q_prop),
            "proposal_predicted_ess_fraction": float(math.exp(-q_prop)),
        },
        "reference": {"marginal_i": ref_i, "joint": ref_joint, "order": 128},
        "is": {
            "marginal_i": est_i, "se_marginal_i": se_i, "z_marginal_i": float(z_i),
            "joint": est_joint, "se_joint": se_joint, "z_joint": float(z_joint),
            "ess": ess, "ess_fraction": ess / n,
        },
        "plain_mc": {"marginal_i": mc_i, "joint": mc_j},
        "pass": bool(
            ess >= float(cfg["is_ess_min"])
            and z_i <= float(cfg["is_se_tol"])
            and z_joint <= float(cfg["is_se_tol"])
            and math.isfinite(est_i) and math.isfinite(est_joint)
        ),
        "all_finite": bool(A.strict_finite([est_i, est_joint, se_i, se_joint, ref_i, ref_joint])),
    }
    return out


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["formal"])
    ap.parse_args()
    t0 = time.time()
    frozen_before = A.verify_protocol()
    proto = A.load_json(A.PROTOCOL_PATH)
    archived_score = A.load_json("results/magi_hg/stca_v1_score.json")
    synth = run_synthetic(proto)
    j1 = run_j1_real(proto, archived_score)
    j2 = run_j2_real(proto)
    j3 = run_j3(proto)
    frozen_after = A.verify_protocol()
    j1_identity = bool(all(
        j1["animals"][a]["arms"][arm]["identity_pass"]
        for a in j1["animals"] for arm in ("S2", "S3")))
    j1_s3_mean = bool(all(
        j1["animals"][a]["s3_mean_preservation_max_abs"] <= 1e-10
        and j1["animals"][a]["s_match"] for a in j1["animals"]))
    j2_conv = bool(all(j2["animals"][a]["convergence"]["pass"] for a in j2["animals"]))
    j2_match = bool(all(
        j2["animals"][a]["softplus_solve"]["max_rel_err"] <= float(proto["moments"]["mean_match_tol"])
        for a in j2["animals"]))
    j2_psd = bool(all(
        j2["animals"][a]["S_cond_poisson_min_eig"] >= -float(proto["moments"]["psd_tol"])
        and j2["animals"][a]["S_cond_nb_r2_min_eig"] >= -float(proto["moments"]["psd_tol"])
        and j2["animals"][a]["S_pooled_poisson_min_eig"] >= -float(proto["moments"]["psd_tol"])
        for a in j2["animals"]))
    out = {
        "schema": SCHEMA,
        "module": MODULE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "same_mice_caveat": A.SAME_MICE_CAVEAT,
        **A.REQUIRED_TOP,
        "design_path": A.DESIGN_PATH,
        "design_sha256": proto["design_sha256"],
        "protocol_path": A.PROTOCOL_PATH,
        "protocol_sha256": frozen_before["protocol_sha256"],
        "frozen_checks": {"before": frozen_before, "after": frozen_after,
                          "all_ok": bool(frozen_after["all_ok"])},
        "no_mc2048_truth": True,
        "synthetic": synth,
        "j1": j1,
        "j2": j2,
        "j3": j3,
        "gates": {
            "J1-PLN": bool(j1_identity and j1_s3_mean and j1["archived_check_pass"]
                             and synth["j1"]["pass"]),
            "J2-QUAD": bool(j2_conv and j2_match and synth["j2"]["pass"]),
            "J3-IS": bool(j3["pass"]),
            "J-MOMENT": bool(j1["all_finite"] and j2["all_finite"] and j3["all_finite"]
                             and j2_psd and j1["all_finite"] and synth["all_finite"]),
        },
        "seconds": float(time.time() - t0),
    }
    out["all_finite"] = bool(A.strict_finite(out["gates"]) and A.strict_finite(out["j1"])
                             and A.strict_finite(out["j2"]) and A.strict_finite(out["j3"])
                             and synth["all_finite"])
    out_path = proto["outputs"]["moments_path"]
    A.write_json(out_path, out)
    print("WROTE", out_path)
    print("GATES", out["gates"])
    print("J1 synth", synth["j1"]["mc_rel_frob"], "J2 synth", synth["j2"]["poisson_mc_rel_frob"], synth["j2"]["nb_mc_rel_frob"])
    print("J2 conv", {a: (j2["animals"][a]["convergence"]["max_rel_conv_32_vs_max"],
                          j2["animals"][a]["convergence"]["max_dblquad_rel_diff"])
                      for a in j2["animals"]})
    print("J3", j3["is"], j3["reference"], "pass", j3["pass"])
    print("SECONDS", out["seconds"])
    return out


if __name__ == "__main__":
    main()
