"""ETGI v1 stage A: transfer audit (72 animal-probe units).

Independent implementation of the frozen A protocol in
``docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md`` section 6.  Only data loading,
archived filter reconstruction and atomic JSON writing are reused from
``nrc_bridge_common``; no STCA/AMEI metric function is used as a correctness
reference.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_p0 as P0


DT = float(C.DT)
M = int(C.N_OBS)
TOL_ZERO = float(C.A_ZERO_VAR_TOL)


def _safe_float(x):
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _arr_float(a, nan_to_none=True):
    a = np.asarray(a, dtype=np.float64)
    if not nan_to_none:
        return [[float(v) for v in row] for row in a]
    return [[(float(v) if math.isfinite(v) else None) for v in row] for row in a]


def _arr_1d(a):
    return [(float(v) if math.isfinite(v) else None) for v in np.asarray(a, dtype=np.float64)]


def _variance(x):
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        return None
    v = float(np.var(x, ddof=1))
    if not math.isfinite(v) or v <= TOL_ZERO:
        return None
    return v


def _corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[0]
    if n < 2 or y.shape[0] != n:
        return None
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    if (not math.isfinite(vx)) or (not math.isfinite(vy)):
        return None
    if vx <= TOL_ZERO or vy <= TOL_ZERO:
        return None
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    den = math.sqrt(float(np.sum(xc * xc)) * float(np.sum(yc * yc)))
    if (not math.isfinite(den)) or den <= 0.0:
        return None
    r = float(np.sum(xc * yc) / den)
    return r if math.isfinite(r) else None


def _corr_matrix(X):
    X = np.asarray(X, dtype=np.float64)
    T, m = X.shape
    out = np.full((m, m), np.nan, dtype=np.float64)
    if T < 2:
        return out
    Xc = X - np.mean(X, axis=0, keepdims=True)
    ss = np.sum(Xc * Xc, axis=0)
    var = ss / float(T - 1)
    ok = np.isfinite(var) & (var > TOL_ZERO)
    den = np.sqrt(np.where(ok, ss, 1.0))
    for i in range(m):
        if not ok[i]:
            continue
        for j in range(m):
            if not ok[j]:
                continue
            r = float(np.sum(Xc[:, i] * Xc[:, j]) / (den[i] * den[j]))
            if math.isfinite(r):
                out[i, j] = r
    return out


def _lag_series(M, k):
    """Return (T-k, m) paired matrices for lag k >= 1."""
    M = np.asarray(M, dtype=np.float64)
    if k <= 0:
        raise ValueError("lag must be positive")
    if M.shape[0] <= k:
        return M[:0], M[:0]
    return M[:-k], M[k:]


def _exp_moments(eta, v):
    m = DT * np.exp(eta + 0.5 * v)
    sec = m * m * np.exp(v)
    c = sec - m * m
    return m, sec, c


def _soft_moments(eta, v, order):
    mom = C.link_moments_1d(eta, v, "softplus", order, DT)
    m = mom["mean"]
    sec = mom["second"]
    c = sec - m * m
    return m, sec, c


def _moments_for_link(eta, v, link, order=128):
    if link == "exp":
        return _exp_moments(eta, v)
    if link == "softplus":
        return _soft_moments(eta, v, order)
    raise ValueError(link)


def _window_lambda_stats(m, c, vmax):
    m = np.asarray(m, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    T, K = m.shape
    mu = np.mean(m, axis=0)
    var_m = np.var(m, axis=0, ddof=1)
    mean_c = np.mean(c, axis=0)
    V = var_m + mean_c
    vmax = np.asarray(vmax, dtype=np.float64)
    den_p = V + mu
    den_nb = 2.0 * V + mu + mu * mu
    alpha_p = np.full(K, np.nan)
    alpha_nb = np.full(K, np.nan)
    for i in range(K):
        if math.isfinite(den_p[i]) and den_p[i] > TOL_ZERO and math.isfinite(V[i]):
            alpha_p[i] = float(V[i] / den_p[i])
        if math.isfinite(den_nb[i]) and den_nb[i] > TOL_ZERO and math.isfinite(V[i]):
            alpha_nb[i] = float(V[i] / den_nb[i])
    ratio = np.full(K, np.nan)
    for i in range(K):
        if vmax[i] > TOL_ZERO:
            ratio[i] = float(V[i] / vmax[i])
    return {
        "mu_bar": mu, "var_m_ddof1": var_m, "mean_c": mean_c,
        "V_lambda": V, "varY_poisson": den_p, "varY_nb_r1": den_nb,
        "alpha_poisson": alpha_p, "alpha_nb_r1": alpha_nb,
        "V_lambda_over_Vmax": ratio,
        "var_m_undefined_count": int(np.sum(~np.isfinite(var_m))),
    }


def _model_stationary_stats(a, W, Pinf):
    """Per-probe stationary moments for both links and both count scenarios."""
    v_eta = np.einsum("ij,jk,ik->i", W, Pinf, W)
    vmax = (DT * DT) * v_eta
    m = W.shape[0]
    out = {"v_eta": v_eta, "Vmax": vmax, "links": {}}
    for link in ("exp", "softplus"):
        rec = {"per_probe": {}}
        for i in range(m):
            vi = float(max(v_eta[i], 0.0))
            vmaxi = float(vmax[i])
            if link == "exp":
                mm, sec, cc = _exp_moments(np.asarray([a[i]]), np.asarray([vi]))
                m_model = float(mm[0]); sec_model = float(sec[0]); V_model = float(cc[0])
                # closed-form second moment is already exact; report both
                modes = {"gh": None, "closed_form": True}
            else:
                mm, sec, cc = _soft_moments(
                    np.asarray([a[i]]), np.asarray([vi]), C.A_GH_MOMENT_ORDER)
                m_model = float(mm[0]); sec_model = float(sec[0]); V_model = float(cc[0])
                modes = {"gh_order": int(C.A_GH_MOMENT_ORDER), "closed_form": False}
            den_p = V_model + m_model
            den_nb = 2.0 * V_model + m_model + m_model * m_model
            alpha_p = (V_model / den_p) if (math.isfinite(den_p) and den_p > TOL_ZERO) else None
            alpha_nb = (V_model / den_nb) if (math.isfinite(den_nb) and den_nb > TOL_ZERO) else None
            # direct second-moment identity via conditional Y second moments
            if link == "exp":
                mom_nodes = C.link_moments_1d(
                    np.asarray([a[i]]), np.asarray([vi]), link,
                    C.A_GH_MOMENT_ORDER, DT)
                lam = mom_nodes["lam_nodes"][0]
                w = mom_nodes["gh_weights"]
                EY2_p = float(np.sum(w * (lam + lam * lam)))
                EY2_nb = float(np.sum(w * (lam + 2.0 * lam * lam)))
            else:
                mom_nodes = C.link_moments_1d(
                    np.asarray([a[i]]), np.asarray([vi]), link,
                    C.A_GH_MOMENT_ORDER, DT)
                lam = mom_nodes["lam_nodes"][0]
                w = mom_nodes["gh_weights"]
                EY2_p = float(np.sum(w * (lam + lam * lam)))
                EY2_nb = float(np.sum(w * (lam + 2.0 * lam * lam)))
            direct_var_p = EY2_p - m_model * m_model
            direct_var_nb = EY2_nb - m_model * m_model
            formula_var_p = V_model + m_model
            formula_var_nb = 2.0 * V_model + m_model + m_model * m_model
            id_abs_p = abs(direct_var_p - formula_var_p)
            id_abs_nb = abs(direct_var_nb - formula_var_nb)
            id_rel_p = id_abs_p / max(abs(formula_var_p), 1e-300)
            id_rel_nb = id_abs_nb / max(abs(formula_var_nb), 1e-300)
            rec_i = {
                "probe": int(C.PROBES[i]),
                "v_eta": vi,
                "Vmax": vmaxi,
                "m_model": m_model,
                "second_model": sec_model,
                "V_model": V_model,
                "varY_model_poisson": den_p,
                "varY_model_nb_r1": den_nb,
                "alpha_model_poisson": _safe_float(alpha_p),
                "alpha_model_nb_r1": _safe_float(alpha_nb),
                "alpha_model_poisson_in_unit": bool(
                    alpha_p is not None and 0.0 - C.A_ALPHA_TOL <= alpha_p <= 1.0 + C.A_ALPHA_TOL),
                "alpha_model_nb_r1_in_unit": bool(
                    alpha_nb is not None and 0.0 - C.A_ALPHA_TOL <= alpha_nb <= 1.0 + C.A_ALPHA_TOL),
                "identity": {
                    "EY2_direct_poisson": float(EY2_p),
                    "EY2_direct_nb_r1": float(EY2_nb),
                    "direct_var_poisson": float(direct_var_p),
                    "direct_var_nb_r1": float(direct_var_nb),
                    "formula_var_poisson": float(formula_var_p),
                    "formula_var_nb_r1": float(formula_var_nb),
                    "abs_err_poisson": float(id_abs_p),
                    "abs_err_nb_r1": float(id_abs_nb),
                    "rel_err_poisson": float(id_rel_p),
                    "rel_err_nb_r1": float(id_rel_nb),
                    "pass_poisson": bool(
                        id_abs_p <= C.A_IDENTITY_ABS_TOL or id_rel_p <= C.A_IDENTITY_REL_TOL),
                    "pass_nb_r1": bool(
                        id_abs_nb <= C.A_IDENTITY_ABS_TOL or id_rel_nb <= C.A_IDENTITY_REL_TOL),
                },
                "moment_mode": modes,
            }
            if link == "softplus":
                # 1-Lipschitz variance bound on true stationary lambda variance
                rhs_p = (vmaxi / den_p) if (math.isfinite(den_p) and den_p > TOL_ZERO) else None
                rhs_nb_den = 2.0 * vmaxi + m_model + m_model * m_model
                rhs_nb = (vmaxi / rhs_nb_den) if (math.isfinite(rhs_nb_den) and rhs_nb_den > TOL_ZERO) else None
                slack_p = (rhs_p - alpha_p) if (rhs_p is not None and alpha_p is not None) else None
                slack_nb = (rhs_nb - alpha_nb) if (rhs_nb is not None and alpha_nb is not None) else None
                rec_i["softplus_bound"] = {
                    "applicable": True,
                    "rhs_poisson": _safe_float(rhs_p),
                    "rhs_nb_r1": _safe_float(rhs_nb),
                    "slack_poisson": _safe_float(slack_p),
                    "slack_nb_r1": _safe_float(slack_nb),
                    "pass_poisson": bool(slack_p is not None and slack_p >= -C.A_BOUND_TOL),
                    "pass_nb_r1": bool(slack_nb is not None and slack_nb >= -C.A_BOUND_TOL),
                }
            else:
                rec_i["softplus_bound"] = {"applicable": False}
            rec["per_probe"][str(C.PROBES[i])] = rec_i
        out["links"][link] = rec
    return out


def _window_match(eta, v, mu_proxy):
    """Solve softplus intercept per grid point matching exp proxy conditional mean."""
    # target is DT * exp(eta + 0.5*v) == exp proxy conditional mean
    loc, info = C.solve_link_intercepts(
        mu_proxy, v, "softplus", order=C.A_MATCH_ORDER, dt=DT,
        tol=C.A_MATCH_TOL, max_iter=C.A_MATCH_MAX_ITER,
    )
    m_match = C.link_moments_1d(loc, v, "softplus", C.A_MATCH_ORDER, DT)["mean"]
    abs_err = np.abs(m_match - mu_proxy)
    rel_err = np.where(mu_proxy > 0.0, abs_err / np.maximum(mu_proxy, 1e-300),
                        np.where(abs_err <= C.A_MATCH_ABS_TOL, 0.0, 1.0))
    return {
        "loc": loc, "m_match": m_match, "abs_err": abs_err, "rel_err": rel_err,
        "info": info,
        "per_probe": {},
    }


def _cell_match_summary(match, idx):
    out = {}
    for i in range(M):
        ae = match["abs_err"][idx, i]
        re = match["rel_err"][idx, i]
        out[str(C.PROBES[i])] = {
            "max_abs_err": float(np.max(ae)),
            "mean_abs_err": float(np.mean(ae)),
            "max_rel_err": float(np.max(re)),
            "mean_rel_err": float(np.mean(re)),
        }
    return out


def _compute_obs_stats(obs):
    out = {}
    obs = np.asarray(obs, dtype=np.float64)
    out["mean"] = np.mean(obs, axis=0)
    out["var_ddof1"] = np.var(obs, axis=0, ddof=1)
    out["rho"] = _corr_matrix(obs)
    lags = {}
    for k in C.LAGS_A:
        x, y = _lag_series(obs, k)
        lags[str(int(k))] = np.asarray(
            [np.nan if (_corr(x[:, i], y[:, i]) is None) else _corr(x[:, i], y[:, i])
             for i in range(M)], dtype=np.float64)
    out["lag"] = lags
    return out


def _compute_latent_stats(m, c, match_abs, match_rel, vmax, obs=None):
    """Point statistics from current sample arrays (all per-probe vectors)."""
    base = _window_lambda_stats(m, c, vmax)
    rho_lambda = _corr_matrix(m)
    alpha_p = base["alpha_poisson"]
    alpha_nb = base["alpha_nb_r1"]
    pred_p = np.full((M, M), np.nan)
    pred_nb = np.full((M, M), np.nan)
    for i in range(M):
        for j in range(M):
            r = rho_lambda[i, j]
            if not math.isfinite(r):
                continue
            if math.isfinite(alpha_p[i]) and math.isfinite(alpha_p[j]) and alpha_p[i] >= 0 and alpha_p[j] >= 0:
                v = math.sqrt(float(alpha_p[i] * alpha_p[j])) * r
                if math.isfinite(v):
                    pred_p[i, j] = v
            if math.isfinite(alpha_nb[i]) and math.isfinite(alpha_nb[j]) and alpha_nb[i] >= 0 and alpha_nb[j] >= 0:
                v = math.sqrt(float(alpha_nb[i] * alpha_nb[j])) * r
                if math.isfinite(v):
                    pred_nb[i, j] = v
    lag_lam = {}
    lag_pred_p = {}
    lag_pred_nb = {}
    for k in C.LAGS_A:
        x, y = _lag_series(m, k)
        arr_lam = np.full(M, np.nan)
        arr_p = np.full(M, np.nan)
        arr_nb = np.full(M, np.nan)
        for i in range(M):
            r = _corr(x[:, i], y[:, i])
            if r is None:
                continue
            arr_lam[i] = r
            if math.isfinite(alpha_p[i]):
                arr_p[i] = float(alpha_p[i] * r)
            if math.isfinite(alpha_nb[i]):
                arr_nb[i] = float(alpha_nb[i] * r)
        lag_lam[str(int(k))] = arr_lam
        lag_pred_p[str(int(k))] = arr_p
        lag_pred_nb[str(int(k))] = arr_nb
    out = {
        "lambda": base,
        "rho_lambda": rho_lambda,
        "rho_Y_pred_poisson": pred_p,
        "rho_Y_pred_nb_r1": pred_nb,
        "lag_lambda": lag_lam,
        "lag_Y_pred_poisson": lag_pred_p,
        "lag_Y_pred_nb_r1": lag_pred_nb,
        "match_abs_mean": np.mean(match_abs, axis=0),
        "match_abs_max": np.max(match_abs, axis=0),
        "match_rel_mean": np.mean(match_rel, axis=0),
        "match_rel_max": np.max(match_rel, axis=0),
    }
    if obs is not None:
        out["obs"] = _compute_obs_stats(obs)
    return out


def _boot_indices(T, block, B, animal, window, stat):
    blocks = int(math.ceil(float(T) / float(block)))
    idx = np.empty((B, T), dtype=np.int64)
    for b in range(B):
        rng = np.random.default_rng(C.etgi_seed(C.A_BOOT_SEED_PREFIX, animal, window, stat, b))
        starts_b = rng.integers(0, T, size=blocks)
        seq = np.concatenate([(int(s) + np.arange(block, dtype=np.int64)) % T
                              for s in starts_b])
        idx[b] = seq[:T]
    return idx

_BAYES_WEIGHT_FLOOR = float(C.A_BAYES_BOOT_WEIGHT_FLOOR)


def _bayes_block_weights(T, block, B, animal, window, stat):
    """Positive exponential block weights on the original circular time order."""
    blocks = int(math.ceil(float(T) / float(block)))
    out = np.empty((B, T), dtype=np.float64)
    for b in range(B):
        rng = np.random.default_rng(
            C.etgi_seed(C.A_BOOT_SEED_PREFIX, animal, window, stat, b))
        shift = int(rng.integers(0, T))
        block_w = rng.exponential(scale=1.0, size=blocks) + _BAYES_WEIGHT_FLOOR
        seq_w = np.repeat(block_w, block)[:T]
        w = np.empty(T, dtype=np.float64)
        w[(shift + np.arange(T, dtype=np.int64)) % T] = seq_w
        out[b] = w
    return out


def _weighted_mean_var(X, w):
    X = np.asarray(X, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    T, m = X.shape
    mu_out = np.full(m, np.nan, dtype=np.float64)
    var_out = np.full(m, np.nan, dtype=np.float64)
    if T < 2 or w.shape[0] != T:
        return mu_out, var_out
    sw = float(np.sum(w))
    if (not math.isfinite(sw)) or sw <= 0.0:
        return mu_out, var_out
    p = w / sw
    den = 1.0 - float(np.sum(p * p))
    if (not math.isfinite(den)) or den <= TOL_ZERO:
        return mu_out, var_out
    mu = np.sum(p[:, None] * X, axis=0)
    Xc = X - mu
    var = np.sum(p[:, None] * Xc * Xc, axis=0) / den
    mu_out[:] = mu
    var_out[:] = var
    return mu_out, var_out


def _weighted_corr_matrix(X, w):
    X = np.asarray(X, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    T, m = X.shape
    out = np.full((m, m), np.nan, dtype=np.float64)
    if T < 2 or w.shape[0] != T:
        return out
    sw = float(np.sum(w))
    if (not math.isfinite(sw)) or sw <= 0.0:
        return out
    p = w / sw
    den = 1.0 - float(np.sum(p * p))
    if (not math.isfinite(den)) or den <= TOL_ZERO:
        return out
    mu = np.sum(p[:, None] * X, axis=0)
    Xc = X - mu
    var = np.sum(p[:, None] * Xc * Xc, axis=0) / den
    ok = np.isfinite(var) & (var > TOL_ZERO)
    cov = ((Xc * p[:, None]).T @ Xc) / den
    sd = np.sqrt(np.where(ok, var, 1.0))
    rho = cov / np.outer(sd, sd)
    valid = np.isfinite(rho) & np.outer(ok, ok)
    out[valid] = rho[valid]
    for i in range(m):
        if ok[i]:
            out[i, i] = 1.0
    return out


def _weighted_corr(x, y, w):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = x.shape[0]
    if n < 2 or y.shape[0] != n or w.shape[0] != n:
        return None
    sw = float(np.sum(w))
    if (not math.isfinite(sw)) or sw <= 0.0:
        return None
    p = w / sw
    den = 1.0 - float(np.sum(p * p))
    if (not math.isfinite(den)) or den <= TOL_ZERO:
        return None
    mx = float(np.sum(p * x))
    my = float(np.sum(p * y))
    xc = x - mx
    yc = y - my
    vx = float(np.sum(p * xc * xc)) / den
    vy = float(np.sum(p * yc * yc)) / den
    if (not math.isfinite(vx)) or (not math.isfinite(vy)):
        return None
    if vx <= TOL_ZERO or vy <= TOL_ZERO:
        return None
    cov = float(np.sum(p * xc * yc)) / den
    den_r = math.sqrt(vx) * math.sqrt(vy)
    if (not math.isfinite(den_r)) or den_r <= 0.0:
        return None
    r = cov / den_r
    return r if math.isfinite(r) else None


def _percentile_ci(vals):
    a = np.asarray(vals, dtype=np.float64)
    finite = a[np.isfinite(a)]
    undefined = int(a.size - finite.size)
    if finite.size == 0:
        return None, None, None, undefined
    qlo = 100.0 * (1.0 - C.A_BOOT_CI) / 2.0
    qhi = 100.0 * (1.0 - qlo / 100.0)
    lo = float(np.percentile(finite, qlo))
    hi = float(np.percentile(finite, qhi))
    return _safe_float(lo), _safe_float(hi), int(finite.size), undefined


def _summary_ci(point, samples):
    lo, hi, n_valid, undef = _percentile_ci(samples)
    return {
        "point": _safe_float(point),
        "ci_low": lo,
        "ci_high": hi,
        "n_boot_valid": int(n_valid),
        "undefined_count": int(undef),
    }


def _matrix_with_ci(point_mat, samples_arr):
    # samples_arr shape (B, M, M)
    Bn = samples_arr.shape[0]
    point_out = np.full((M, M), np.nan)
    lo_out = np.full((M, M), np.nan)
    hi_out = np.full((M, M), np.nan)
    undef = np.zeros((M, M), dtype=np.int64)
    for i in range(M):
        for j in range(M):
            p = point_mat[i, j]
            if math.isfinite(p):
                point_out[i, j] = p
            s = samples_arr[:, i, j]
            lo, hi, nv, u = _percentile_ci(s)
            if lo is not None:
                lo_out[i, j] = lo
                hi_out[i, j] = hi
            undef[i, j] = u
    pairs = []
    for i in range(M):
        for j in range(i + 1, M):
            pairs.append({
                "i": int(i), "j": int(j),
                "probe_i": int(C.PROBES[i]), "probe_j": int(C.PROBES[j]),
                "point": _safe_float(point_mat[i, j]),
                "ci_low": _safe_float(lo_out[i, j]),
                "ci_high": _safe_float(hi_out[i, j]),
                "undefined_count": int(undef[i, j]),
            })
    return {
        "point": _arr_float(point_out),
        "ci_low": _arr_float(lo_out),
        "ci_high": _arr_float(hi_out),
        "pairs": pairs,
        "undefined_count_matrix": [[int(v) for v in row] for row in undef],
        "undefined_pair_count": int(np.sum(~np.isfinite(point_mat) & ~np.eye(M, dtype=bool))),
        "undefined_boot_total": int(np.sum(undef)),
    }


def _lag_with_ci(point_dict, samples_arr):
    # samples_arr shape (B, M, K)
    out = {}
    undef_total = 0
    for ki, k in enumerate(C.LAGS_A):
        per_probe = {}
        for i in range(M):
            s = samples_arr[:, i, ki]
            lo, hi, nv, u = _percentile_ci(s)
            undef_total += u
            per_probe[str(C.PROBES[i])] = {
                "point": _safe_float(point_dict[str(int(k))][i]),
                "ci_low": lo, "ci_high": hi,
                "n_boot_valid": int(nv), "undefined_count": int(u),
            }
        out[str(int(k))] = per_probe
    return {"by_lag": out, "undefined_boot_total": int(undef_total)}


def _run_bootstrap(mats_by_link, match, vmax, obs_train, obs_eval, animal, window_label,
                   paired_obs=None):
    """Circular moving block bootstrap for one window.

    ``mats_by_link`` holds per-link arrays over the latent window of length T.
    ``paired_obs`` is an obs array of the same length T for train; otherwise
    obs (if any) has its own indices and is stored under obs_* samples.
    """
    T = next(iter(mats_by_link.values()))["m"].shape[0]
    Bn = int(C.A_BOOT_B)
    block = int(C.A_BOOT_BLOCK)
    idx_lat = _boot_indices(T, block, Bn, animal, window_label, "latent")
    obs_arr = paired_obs
    if obs_arr is not None:
        idx_obs = idx_lat if obs_arr.shape[0] == T else _boot_indices(
            obs_arr.shape[0], block, Bn, animal, window_label, "obs")
    elif obs_eval is not None:
        obs_arr = obs_eval
        idx_obs = _boot_indices(obs_arr.shape[0], block, Bn, animal, window_label, "obs")
    else:
        idx_obs = None
    links = list(mats_by_link.keys())
    samples = {}
    for link in links:
        samples[link] = {
            "alpha_poisson": np.full((Bn, M), np.nan),
            "alpha_nb_r1": np.full((Bn, M), np.nan),
            "rho_lambda": np.full((Bn, M, M), np.nan),
            "rho_Y_pred_poisson": np.full((Bn, M, M), np.nan),
            "rho_Y_pred_nb_r1": np.full((Bn, M, M), np.nan),
            "lag_lambda": np.full((Bn, M, len(C.LAGS_A)), np.nan),
            "lag_Y_pred_poisson": np.full((Bn, M, len(C.LAGS_A)), np.nan),
            "lag_Y_pred_nb_r1": np.full((Bn, M, len(C.LAGS_A)), np.nan),
        }
    match_samples = {
        "mean_abs_err": np.full((Bn, M), np.nan),
        "max_abs_err": np.full((Bn, M), np.nan),
        "mean_rel_err": np.full((Bn, M), np.nan),
        "max_rel_err": np.full((Bn, M), np.nan),
    }
    obs_samples = None
    if obs_arr is not None:
        obs_samples = {
            "mean": np.full((Bn, M), np.nan),
            "var_ddof1": np.full((Bn, M), np.nan),
            "rho": np.full((Bn, M, M), np.nan),
            "lag": np.full((Bn, M, len(C.LAGS_A)), np.nan),
        }
    for b in range(Bn):
        il = idx_lat[b]
        m_match_abs = match["abs_err"][il]
        m_match_rel = match["rel_err"][il]
        match_samples["mean_abs_err"][b] = np.mean(m_match_abs, axis=0)
        match_samples["max_abs_err"][b] = np.max(m_match_abs, axis=0)
        match_samples["mean_rel_err"][b] = np.mean(m_match_rel, axis=0)
        match_samples["max_rel_err"][b] = np.max(m_match_rel, axis=0)
        io = idx_obs[b] if idx_obs is not None else None
        if obs_samples is not None:
            o = obs_arr[io]
            obs_samples["mean"][b] = np.mean(o, axis=0)
            obs_samples["var_ddof1"][b] = np.var(o, axis=0, ddof=1)
            obs_samples["rho"][b] = _corr_matrix(o)
            for ki, k in enumerate(C.LAGS_A):
                x, y = _lag_series(o, k)
                for i in range(M):
                    r = _corr(x[:, i], y[:, i])
                    if r is not None:
                        obs_samples["lag"][b, i, ki] = r
        for link in links:
            M_ = mats_by_link[link]["m"][il]
            Cc = mats_by_link[link]["c"][il]
            base = _window_lambda_stats(M_, Cc, vmax)
            samples[link]["alpha_poisson"][b] = base["alpha_poisson"]
            samples[link]["alpha_nb_r1"][b] = base["alpha_nb_r1"]
            rho = _corr_matrix(M_)
            samples[link]["rho_lambda"][b] = rho
            ap = base["alpha_poisson"]; an = base["alpha_nb_r1"]
            for i in range(M):
                for j in range(M):
                    r = rho[i, j]
                    if not math.isfinite(r):
                        continue
                    if math.isfinite(ap[i]) and math.isfinite(ap[j]) and ap[i] >= 0 and ap[j] >= 0:
                        v = math.sqrt(float(ap[i] * ap[j])) * r
                        if math.isfinite(v):
                            samples[link]["rho_Y_pred_poisson"][b, i, j] = v
                    if math.isfinite(an[i]) and math.isfinite(an[j]) and an[i] >= 0 and an[j] >= 0:
                        v = math.sqrt(float(an[i] * an[j])) * r
                        if math.isfinite(v):
                            samples[link]["rho_Y_pred_nb_r1"][b, i, j] = v
            for ki, k in enumerate(C.LAGS_A):
                x, y = _lag_series(M_, k)
                for i in range(M):
                    r = _corr(x[:, i], y[:, i])
                    if r is None:
                        continue
                    samples[link]["lag_lambda"][b, i, ki] = r
                    if math.isfinite(ap[i]):
                        samples[link]["lag_Y_pred_poisson"][b, i, ki] = ap[i] * r
                    if math.isfinite(an[i]):
                        samples[link]["lag_Y_pred_nb_r1"][b, i, ki] = an[i] * r
    # summary
    out = {
        "B": Bn, "block": int(block), "ci": float(C.A_BOOT_CI),
        "seed_prefix": C.A_BOOT_SEED_PREFIX,
        "latent_length": int(T), "obs_length": int(obs_arr.shape[0]) if obs_arr is not None else None,
        "paired_obs": bool(paired_obs is not None),
        "links": {},
        "match": {},
        "obs": {},
    }
    for link in links:
        pm = mats_by_link[link]
        point_lat = _compute_latent_stats(
            pm["m"], pm["c"], match["abs_err"], match["rel_err"], vmax)
        link_out = {
            "alpha": {},
            "rho_lambda": _matrix_with_ci(point_lat["rho_lambda"], samples[link]["rho_lambda"]),
            "rho_Y_pred_poisson": _matrix_with_ci(
                point_lat["rho_Y_pred_poisson"], samples[link]["rho_Y_pred_poisson"]),
            "rho_Y_pred_nb_r1": _matrix_with_ci(
                point_lat["rho_Y_pred_nb_r1"], samples[link]["rho_Y_pred_nb_r1"]),
            "lag_lambda": _lag_with_ci(point_lat["lag_lambda"], samples[link]["lag_lambda"]),
            "lag_Y_pred_poisson": _lag_with_ci(
                point_lat["lag_Y_pred_poisson"], samples[link]["lag_Y_pred_poisson"]),
            "lag_Y_pred_nb_r1": _lag_with_ci(
                point_lat["lag_Y_pred_nb_r1"], samples[link]["lag_Y_pred_nb_r1"]),
        }
        for scen in ("alpha_poisson", "alpha_nb_r1"):
            alpha_out = {}
            for i in range(M):
                alpha_out[str(C.PROBES[i])] = _summary_ci(
                    point_lat["lambda"][scen][i], samples[link][scen][:, i])
            link_out["alpha"][scen] = alpha_out
        out["links"][link] = link_out
    # match CI
    for stat in ("mean_abs_err", "max_abs_err", "mean_rel_err", "max_rel_err"):
        per = {}
        for i in range(M):
            key = "abs_err" if "abs" in stat else "rel_err"
            p = (float(np.mean(match[key][:, i])) if stat.startswith("mean")
                 else float(np.max(match[key][:, i])))
            per[str(C.PROBES[i])] = _summary_ci(p, match_samples[stat][:, i])
        out["match"][stat] = per
    if obs_samples is not None:
        point_obs = _compute_obs_stats(obs_arr)
        obs_out = {
            "mean": {}, "var_ddof1": {},
            "rho": _matrix_with_ci(point_obs["rho"], obs_samples["rho"]),
            "lag": _lag_with_ci(point_obs["lag"], obs_samples["lag"]),
        }
        for i in range(M):
            pr = str(C.PROBES[i])
            obs_out["mean"][pr] = _summary_ci(point_obs["mean"][i], obs_samples["mean"][:, i])
            obs_out["var_ddof1"][pr] = _summary_ci(
                point_obs["var_ddof1"][i], obs_samples["var_ddof1"][:, i])
        out["obs"] = obs_out
    return out


def _collect_ci_undefined(obj, prefix="", acc=None):
    if acc is None:
        acc = {"undefined_counts": [], "ci_order_violations": []}
    if isinstance(obj, dict):
        if "ci_low" in obj and "ci_high" in obj:
            lo, hi = obj.get("ci_low"), obj.get("ci_high")
            if lo is None or hi is None or (isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo > hi + 1e-15):
                acc["ci_order_violations"].append(prefix)
            if "undefined_count" in obj:
                u = obj.get("undefined_count")
                if isinstance(u, int) and u > 0:
                    acc["undefined_counts"].append((prefix, u))
        for k, v in obj.items():
            _collect_ci_undefined(v, f"{prefix}/{k}", acc)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _collect_ci_undefined(v, f"{prefix}[{i}]", acc)
    return acc


def build_results():
    t_start = time.time()
    pctx = C.protocol_context()
    if not pctx["checks"].get("all_ok", False):
        raise RuntimeError("ETGI protocol context check failed")
    doc = C.base_doc("magi_hg.etgi_v1.a_transfer.v1", protocol_ctx=pctx)
    doc.update({
        "module": "etgi_v1_a_transfer",
        "command": "formal",
        "thresholds": {
            "A_GH_MOMENT_ORDER": int(C.A_GH_MOMENT_ORDER),
            "A_GH_ORDER_CROSS": [int(x) for x in C.A_GH_ORDER_CROSS],
            "A_GH_VAR_TOL": float(C.A_GH_VAR_TOL),
            "A_MATCH_ORDER": int(C.A_MATCH_ORDER),
            "A_MATCH_TOL": float(C.A_MATCH_TOL),
            "A_MATCH_MAX_ITER": int(C.A_MATCH_MAX_ITER),
            "A_MATCH_ABS_TOL": float(C.A_MATCH_ABS_TOL),
            "A_MATCH_REL_TOL": float(C.A_MATCH_REL_TOL),
            "A_IDENTITY_ABS_TOL": float(C.A_IDENTITY_ABS_TOL),
            "A_IDENTITY_REL_TOL": float(C.A_IDENTITY_REL_TOL),
            "A_ALPHA_TOL": float(C.A_ALPHA_TOL),
            "A_BOUND_TOL": float(C.A_BOUND_TOL),
            "A_ZERO_VAR_TOL": float(C.A_ZERO_VAR_TOL),
            "A_NB_R": float(C.A_NB_R),
            "A_BOOT_B": int(C.A_BOOT_B),
            "A_BOOT_BLOCK": int(C.A_BOOT_BLOCK),
            "A_BOOT_CI": float(C.A_BOOT_CI),
            "A_BAYES_BOOT_WEIGHT_FLOOR": float(C.A_BAYES_BOOT_WEIGHT_FLOOR),
            "A_BOOT_SEED_PREFIX": C.A_BOOT_SEED_PREFIX,
            "LAGS_A": [int(x) for x in C.LAGS_A],
        },
        "window_semantics": {
            "TRAIN_WINDOW_A": [int(x) for x in C.TRAIN_WINDOW_A],
            "EVAL_WINDOW_A": [int(x) for x in C.EVAL_WINDOW_A],
            "EVAL_OBS_FULL_A": [int(x) for x in C.EVAL_OBS_FULL_A],
            "note": ("latent/filter quantities use TRAIN_WINDOW_A and EVAL_WINDOW_A; "
                     "observation empirical marginals/correlations use observation windows "
                     "TRAIN_WINDOW_A=(0,440) and EVAL_OBS_FULL_A=(440,720); not mixed."),
        },
        "animals": {},
    })
    global_gate = {
        "complete_72": True,
        "all_numeric_finite": True,
        "gh_cross_ok": True,
        "match_ok": True,
        "identity_ok": True,
        "alpha_unit_ok": True,
        "softplus_bound_ok_poisson": True,
        "softplus_bound_ok_nb_r1": True,
        "bootstrap_complete": True,
    }
    details = {
        "gh_cross_max_abs_diff": 0.0,
        "gh_cross_worst": None,
        "match_max_abs_err": 0.0,
        "match_mean_abs_err_max": 0.0,
        "match_max_rel_err": 0.0,
        "match_mean_rel_err_max": 0.0,
        "match_zero_target_count": 0,
        "match_solver_converged_failures": 0,
        "identity_max_abs_err": 0.0,
        "identity_max_rel_err": 0.0,
        "identity_failures": 0,
        "alpha_unit_failures": 0,
        "bound_poisson_max_exceed": -1e300,
        "bound_nb_r1_max_exceed": -1e300,
        "bound_failures": 0,
        "nonfinite_paths": [],
        "bootstrap_undefined_total": 0,
        "bootstrap_ci_order_violations": [],
        "sample_window_v_lambda_over_vmax_count": 0,
        "sample_window_v_lambda_over_vmax_cells": [],
        "undefined_correlation_total": 0,
    }
    all_cells_seen = 0
    for animal in C.ANIMALS:
        t_a = time.time()
        old, old_path = P0._load_old_cell(animal)
        rec = B.reconstruct_filter(animal, old["params"])
        par = old["params"]
        W = np.asarray(par["decoder_W_plugin"], dtype=np.float64)
        a = np.asarray(par["decoder_a_plugin"], dtype=np.float64)
        A = np.asarray(par["A"], dtype=np.float64)
        Q = np.asarray(par["Q_calc"], dtype=np.float64)
        ms = np.asarray(rec["ms"], dtype=np.float64)
        Ps = np.asarray(rec["Ps"], dtype=np.float64)
        Yprobes = np.asarray(rec["hist_full"][:, C.PROBES], dtype=np.float64)
        if W.shape[0] != M or W.shape[1] != C.K_DIM:
            raise ValueError(f"unexpected decoder shape: {W.shape}")
        if ms.shape[0] < max(C.EVAL_WINDOW_A) or Ps.shape[0] < max(C.EVAL_WINDOW_A):
            raise ValueError(f"filter length too short for {animal}: {ms.shape}")
        Pinf = C.solve_discrete_lyapunov(A, Q)
        Pinf = C.sym(Pinf)
        if not np.isfinite(Pinf).all():
            raise ValueError(f"nonfinite Lyapunov solution for {animal}")
        station = _model_stationary_stats(a, W, Pinf)

        def _eta_v(lo, hi):
            eta = a[None, :] + ms[lo:hi] @ W.T
            v = np.einsum("ij,tjk,ik->ti", W, Ps[lo:hi], W)
            return np.asarray(eta, dtype=np.float64), np.asarray(v, dtype=np.float64)

        eta_train, v_train = _eta_v(*C.TRAIN_WINDOW_A)
        eta_eval, v_eval = _eta_v(*C.EVAL_WINDOW_A)
        obs_train = Yprobes[C.TRAIN_WINDOW_A[0]:C.TRAIN_WINDOW_A[1]]
        obs_eval_full = Yprobes[C.EVAL_OBS_FULL_A[0]:C.EVAL_OBS_FULL_A[1]]
        vmax = np.asarray(station["Vmax"], dtype=np.float64)

        win_defs = {
            "train": {
                "latent_range": C.TRAIN_WINDOW_A, "obs_range": C.TRAIN_WINDOW_A,
                "eta": eta_train, "v": v_train, "obs": obs_train,
                "paired": True,
            },
            "eval": {
                "latent_range": C.EVAL_WINDOW_A, "obs_range": C.EVAL_OBS_FULL_A,
                "eta": eta_eval, "v": v_eval, "obs": None,
                "paired": False,
            },
        }
        animal_doc = {
            "animal": animal,
            "old_cell_path": str(old_path),
            "old_cell_relpath": str(Path(old_path).resolve().relative_to(C.ROOT)) if Path(old_path).is_absolute() else str(old_path),
            "decoder_source": "archived old params decoder_W_plugin / decoder_a_plugin",
            "decoder_reconstruction_max_abs_diff": _safe_float(rec.get("decoder_max_abs_diff")),
            "shapes": {
                "W": list(W.shape), "A": list(A.shape), "Q_calc": list(Q.shape),
                "ms": list(ms.shape), "Ps": list(Ps.shape), "Yprobes": list(Yprobes.shape),
            },
            "filter": {
                "n_steps_ms": int(ms.shape[0]), "n_steps_ps": int(Ps.shape[0]),
                "min_v_train": float(np.min(v_train)), "min_v_eval": float(np.min(v_eval)),
                "Pinf_all_finite": bool(np.isfinite(Pinf).all()),
            },
            "stationary": {
                "v_eta": _arr_1d(station["v_eta"]),
                "Vmax": _arr_1d(station["Vmax"]),
                "links": station["links"],
            },
            "windows": {},
            "correlations": {},
            "match": {},
            "bootstrap": {},
        }
        # stationarity gates and identity
        for link, lrec in station["links"].items():
            for pr, cell in lrec["per_probe"].items():
                for scen in ("poisson", "nb_r1"):
                    alpha = cell[f"alpha_model_{scen}"]
                    if alpha is None or not cell[f"alpha_model_{scen}_in_unit"]:
                        global_gate["alpha_unit_ok"] = False
                        details["alpha_unit_failures"] += 1
                for scen in ("poisson", "nb_r1"):
                    ident = cell["identity"]
                    details["identity_max_abs_err"] = max(
                        details["identity_max_abs_err"], ident[f"abs_err_{scen}"])
                    details["identity_max_rel_err"] = max(
                        details["identity_max_rel_err"], ident[f"rel_err_{scen}"])
                    if not ident[f"pass_{scen}"]:
                        global_gate["identity_ok"] = False
                        details["identity_failures"] += 1
                if link == "softplus":
                    sb = cell["softplus_bound"]
                    for scen in ("poisson", "nb_r1"):
                        sl = sb.get(f"slack_{scen}")
                        exceed = -sl if sl is not None else 1e300
                        key = f"bound_{scen}_max_exceed"
                        if exceed > details[key]:
                            details[key] = exceed
                        if not sb[f"pass_{scen}"]:
                            global_gate[f"softplus_bound_ok_{scen}"] = False
                            details["bound_failures"] += 1
            # stationary GH cross diagnostic (softplus only; no extra gate)
            if link == "softplus":
                cross_st = {}
                for order in C.A_GH_ORDER_CROSS:
                    vals = []
                    for i in range(M):
                        vi = float(max(station["v_eta"][i], 0.0))
                        mm, sec, cc = _soft_moments(
                            np.asarray([a[i]]), np.asarray([vi]), order)
                        vals.append(float(cc[0]))
                    cross_st[str(int(order))] = vals
                ref = cross_st[str(int(C.A_GH_MOMENT_ORDER))]
                diffs = []
                for order in C.A_GH_ORDER_CROSS:
                    if int(order) == int(C.A_GH_MOMENT_ORDER):
                        continue
                    diffs.extend([abs(x - y) for x, y in zip(cross_st[str(int(order))], ref)])
                station["links"][link]["stationary_gh_cross_max_abs_diff_vs_128"] = (
                    float(max(diffs)) if diffs else 0.0)
                station["links"][link]["stationary_V_model_by_order"] = cross_st
        station["v_eta"] = _arr_1d(station["v_eta"])
        station["Vmax"] = _arr_1d(station["Vmax"])
        animal_doc["stationary"] = station

        # per-window moments, matching, point stats, bootstrap
        for wname, wd in win_defs.items():
            eta = wd["eta"]; v = wd["v"]; obs = wd["obs"]
            T = eta.shape[0]
            # exp proxy conditional mean used by matching scan
            mu_proxy = DT * np.exp(eta + 0.5 * v)
            match = _window_match(eta, v, mu_proxy)
            match_abs = match["abs_err"]; match_rel = match["rel_err"]
            # gate matching over this window
            for i in range(M):
                ae = match_abs[:, i]; re = match_rel[:, i]
                max_abs = float(np.max(ae)); mean_abs = float(np.mean(ae))
                max_rel = float(np.max(re)); mean_rel = float(np.mean(re))
                details["match_max_abs_err"] = max(details["match_max_abs_err"], max_abs)
                details["match_mean_abs_err_max"] = max(details["match_mean_abs_err_max"], mean_abs)
                details["match_max_rel_err"] = max(details["match_max_rel_err"], max_rel)
                details["match_mean_rel_err_max"] = max(details["match_mean_rel_err_max"], mean_rel)
                if not (max_abs <= C.A_MATCH_ABS_TOL and mean_abs <= C.A_MATCH_ABS_TOL
                        and max_rel <= C.A_MATCH_REL_TOL and mean_rel <= C.A_MATCH_REL_TOL
                        and match["info"]["converged_all"] and match["info"]["zero_target_count"] == 0):
                    global_gate["match_ok"] = False
                    details["match_solver_converged_failures"] += 1
            details["match_zero_target_count"] += int(match["info"].get("zero_target_count", 0))
            mlinks = {}
            cell_links = {}
            for link in ("exp", "softplus"):
                if link == "exp":
                    m, sec, cc = _exp_moments(eta, v)
                    cross_v = {str(int(o)): None for o in C.A_GH_ORDER_CROSS}
                    gh_diff = 0.0
                    cross_v["128"] = None
                else:
                    m, sec, cc = _soft_moments(eta, v, C.A_GH_MOMENT_ORDER)
                    cross_v = {}
                    for order in C.A_GH_ORDER_CROSS:
                        mo, seco, cco = _soft_moments(eta, v, order)
                        Vord = np.var(mo, axis=0, ddof=1) + np.mean(cco, axis=0)
                        cross_v[str(int(order))] = Vord
                    Vref = cross_v[str(int(C.A_GH_MOMENT_ORDER))]
                    diffs = []
                    for order in C.A_GH_ORDER_CROSS:
                        if int(order) == int(C.A_GH_MOMENT_ORDER):
                            continue
                        vv = cross_v[str(int(order))]
                        d = np.abs(vv - Vref)
                        if d.size:
                            diffs.extend([float(x) for x in d.ravel()])
                    gh_diff = float(max(diffs)) if diffs else 0.0
                    if not np.isfinite(gh_diff) or gh_diff > C.A_GH_VAR_TOL:
                        global_gate["gh_cross_ok"] = False
                    if gh_diff > details["gh_cross_max_abs_diff"]:
                        details["gh_cross_max_abs_diff"] = gh_diff
                        details["gh_cross_worst"] = {
                            "animal": animal, "window": wname, "link": link}
                base = _window_lambda_stats(m, cc, vmax)
                # cell output
                cells = {}
                link_match = _cell_match_summary(match, np.arange(T))
                for i in range(M):
                    pr = str(C.PROBES[i])
                    cell_out = {
                        "probe": int(C.PROBES[i]),
                        "T": int(T),
                        "eta_min": float(np.min(eta[:, i])),
                        "eta_max": float(np.max(eta[:, i])),
                        "v_min": float(np.min(v[:, i])),
                        "v_max": float(np.max(v[:, i])),
                        "mu_bar": _safe_float(base["mu_bar"][i]),
                        "var_m_ddof1": _safe_float(base["var_m_ddof1"][i]),
                        "mean_c": _safe_float(base["mean_c"][i]),
                        "min_c": float(np.min(cc[:, i])),
                        "negative_c_count": int(np.sum(cc[:, i] < 0.0)),
                        "V_lambda": _safe_float(base["V_lambda"][i]),
                        "Vmax": _safe_float(vmax[i]),
                        "V_lambda_over_Vmax": _safe_float(base["V_lambda_over_Vmax"][i]),
                        "v_lambda_over_vmax": bool(
                            math.isfinite(base["V_lambda_over_Vmax"][i])
                            and base["V_lambda_over_Vmax"][i] > 1.0),
                        "varY_window_poisson": _safe_float(base["varY_poisson"][i]),
                        "varY_window_nb_r1": _safe_float(base["varY_nb_r1"][i]),
                        "alpha_window_poisson": _safe_float(base["alpha_poisson"][i]),
                        "alpha_window_nb_r1": _safe_float(base["alpha_nb_r1"][i]),
                        "V_lambda_by_order": {
                            str(int(o)): (
                                None if cross_v[str(int(o))] is None
                                else _safe_float(cross_v[str(int(o))][i]))
                            for o in C.A_GH_ORDER_CROSS
                        },
                        "gh_cross_max_abs_diff": _safe_float(gh_diff),
                        "match": link_match[pr],
                    }
                    cells[pr] = cell_out
                cell_links[link] = {"cells": cells, "T": int(T)}
                mlinks[link] = {"m": m, "c": cc}
            win_out = {
                "latent_range": [int(x) for x in wd["latent_range"]],
                "obs_range": [int(x) for x in wd["obs_range"]],
                "latent_length": int(T),
                "obs_length": int(obs.shape[0]) if obs is not None else None,
                "links": cell_links,
                "match_solver": {
                    "order": int(C.A_MATCH_ORDER),
                    "tol": float(C.A_MATCH_TOL),
                    "max_iter": int(C.A_MATCH_MAX_ITER),
                    "iterations": int(match["info"]["iterations"]),
                    "bracket_expanded_count": int(match["info"]["bracket_expanded_count"]),
                    "zero_target_count": int(match["info"]["zero_target_count"]),
                    "converged_count": int(match["info"]["converged_count"]),
                    "converged_all": bool(match["info"]["converged_all"]),
                    "solver_max_abs_residual": float(match["info"]["max_abs_residual"]),
                    "solver_max_rel_residual": float(match["info"]["max_rel_residual"]),
                    "solver_max_bracket_width": float(match["info"]["max_bracket_width"]),
                    "all_finite": bool(match["info"]["all_finite"]),
                },
            }
            animal_doc["windows"][wname] = win_out
            animal_doc["match"][wname] = _cell_match_summary(match, np.arange(T))
            # sample window V_lambda/Vmax exceedance diagnostics
            base_sp = _window_lambda_stats(mlinks["softplus"]["m"], mlinks["softplus"]["c"], vmax)
            for i in range(M):
                if math.isfinite(base_sp["V_lambda_over_Vmax"][i]) and base_sp["V_lambda_over_Vmax"][i] > 1.0:
                    details["sample_window_v_lambda_over_vmax_count"] += 1
                    details["sample_window_v_lambda_over_vmax_cells"].append({
                        "animal": animal, "window": wname, "probe": int(C.PROBES[i]),
                        "V_lambda_over_Vmax": float(base_sp["V_lambda_over_Vmax"][i]),
                    })

            # correlation point outputs for this window
            corr_out = {}
            for link in ("exp", "softplus"):
                mm = mlinks[link]["m"]; cc = mlinks[link]["c"]
                base = _window_lambda_stats(mm, cc, vmax)
                rho_lam = _corr_matrix(mm)
                ap = base["alpha_poisson"]; an = base["alpha_nb_r1"]
                pred_p = np.full((M, M), np.nan)
                pred_nb = np.full((M, M), np.nan)
                for i in range(M):
                    for j in range(M):
                        r = rho_lam[i, j]
                        if not math.isfinite(r):
                            continue
                        if math.isfinite(ap[i]) and math.isfinite(ap[j]) and ap[i] >= 0 and ap[j] >= 0:
                            pred_p[i, j] = math.sqrt(float(ap[i] * ap[j])) * r
                        if math.isfinite(an[i]) and math.isfinite(an[j]) and an[i] >= 0 and an[j] >= 0:
                            pred_nb[i, j] = math.sqrt(float(an[i] * an[j])) * r
                lags_l = {}
                lags_pp = {}
                lags_pn = {}
                for k in C.LAGS_A:
                    x, y = _lag_series(mm, k)
                    al = np.full(M, np.nan); pl = np.full(M, np.nan); nl = np.full(M, np.nan)
                    for i in range(M):
                        r = _corr(x[:, i], y[:, i])
                        if r is None:
                            continue
                        al[i] = r
                        if math.isfinite(ap[i]):
                            pl[i] = ap[i] * r
                        if math.isfinite(an[i]):
                            nl[i] = an[i] * r
                    lags_l[str(int(k))] = al; lags_pp[str(int(k))] = pl; lags_pn[str(int(k))] = nl
                # empirical observations for this window (train obs or eval full obs)
                if wname == "train":
                    obs_c = obs_train
                else:
                    obs_c = obs_eval_full
                obs_stats = _compute_obs_stats(obs_c)
                # compare rho predictions to obs rho
                diff_p = np.abs(pred_p - obs_stats["rho"])
                diff_nb = np.abs(pred_nb - obs_stats["rho"])
                off = ~np.eye(M, dtype=bool)
                corr_out[link] = {
                    "latent_length": int(T),
                    "obs_length": int(obs_c.shape[0]),
                    "rho_lambda": _arr_float(rho_lam),
                    "rho_Y_pred_poisson": _arr_float(pred_p),
                    "rho_Y_pred_nb_r1": _arr_float(pred_nb),
                    "rho_Y_emp": _arr_float(obs_stats["rho"]),
                    "abs_diff_poisson": _arr_float(diff_p),
                    "abs_diff_nb_r1": _arr_float(diff_nb),
                    "max_abs_diff_poisson_offdiag": float(np.nanmax(diff_p[off])) if np.any(np.isfinite(diff_p[off])) else None,
                    "max_abs_diff_nb_r1_offdiag": float(np.nanmax(diff_nb[off])) if np.any(np.isfinite(diff_nb[off])) else None,
                    "mean_abs_diff_poisson_offdiag": float(np.nanmean(diff_p[off])) if np.any(np.isfinite(diff_p[off])) else None,
                    "mean_abs_diff_nb_r1_offdiag": float(np.nanmean(diff_nb[off])) if np.any(np.isfinite(diff_nb[off])) else None,
                    "rho_lambda_undefined_pairs": int(np.sum(~np.isfinite(rho_lam) & off)),
                    "obs_stats": {
                        "mean": _arr_1d(obs_stats["mean"]),
                        "var_ddof1": _arr_1d(obs_stats["var_ddof1"]),
                        "rho": _arr_float(obs_stats["rho"]),
                        "lag": {str(int(k)): _arr_1d(obs_stats["lag"][str(int(k))]) for k in C.LAGS_A},
                    },
                    "lags": {
                        "rho_lambda": {str(int(k)): _arr_1d(lags_l[str(int(k))]) for k in C.LAGS_A},
                        "rho_Y_pred_poisson": {str(int(k)): _arr_1d(lags_pp[str(int(k))]) for k in C.LAGS_A},
                        "rho_Y_pred_nb_r1": {str(int(k)): _arr_1d(lags_pn[str(int(k))]) for k in C.LAGS_A},
                        "rho_Y_emp": {str(int(k)): _arr_1d(obs_stats["lag"][str(int(k))]) for k in C.LAGS_A},
                    },
                }
                for k in C.LAGS_A:
                    kk = str(int(k))
                    dp = np.abs(lags_pp[kk] - obs_stats["lag"][kk])
                    dn = np.abs(lags_pn[kk] - obs_stats["lag"][kk])
                    corr_out[link]["lags"].setdefault("abs_diff_poisson", {})[kk] = _arr_1d(dp)
                    corr_out[link]["lags"].setdefault("abs_diff_nb_r1", {})[kk] = _arr_1d(dn)
                details["undefined_correlation_total"] += int(
                    np.sum(~np.isfinite(rho_lam) & off))
                details["undefined_correlation_total"] += int(
                    np.sum(~np.isfinite(obs_stats["rho"]) & off))
                for k in C.LAGS_A:
                    details["undefined_correlation_total"] += int(
                        np.sum(~np.isfinite(lags_l[str(int(k))])))
                    details["undefined_correlation_total"] += int(
                        np.sum(~np.isfinite(obs_stats["lag"][str(int(k))])))
            animal_doc["correlations"][wname] = corr_out

            # bootstrap for this latent window (paired obs for train; eval obs separate)
            paired = obs_train if wname == "train" else None
            boot = _run_bootstrap(
                mlinks, match, vmax, obs_train, None,
                animal, wname, paired_obs=paired)
            animal_doc["bootstrap"][wname] = boot
            if wname == "eval":
                # independent eval-obs bootstrap window (EVAL_OBS_FULL_A)
                obs_only = _run_obs_only_bootstrap(obs_eval_full, animal)
                animal_doc["bootstrap"]["eval_obs"] = obs_only
            # count every animal-probe unit exactly once (train window)
            if wname == "train":
                all_cells_seen += len(cell_links["softplus"]["cells"])
        animal_doc["seconds"] = float(time.time() - t_a)
        doc["animals"][animal] = animal_doc
        print(f"[A] {animal} done in {animal_doc['seconds']:.1f}s", flush=True)

    # post-serialization finite scan and gates
    all_finite = C.all_finite_obj(doc)
    if not all_finite:
        global_gate["all_numeric_finite"] = False
    # collect nonfinite paths from serialized-like structure
    nonfinite_paths = _find_nonfinite(doc)
    details["nonfinite_paths"] = nonfinite_paths[:200]
    details["nonfinite_count"] = len(nonfinite_paths)
    if nonfinite_paths:
        global_gate["all_numeric_finite"] = False
    # bootstrap diagnostics across all animals
    ci_acc = {"undefined_counts": [], "ci_order_violations": []}
    boot_b_ok = True
    ci_count = 0
    for animal in C.ANIMALS:
        b = doc["animals"][animal].get("bootstrap", {})
        for w in b.values():
            if int(w.get("B", 0)) != int(C.A_BOOT_B):
                boot_b_ok = False
            _collect_ci_undefined(w, f"{animal}/bootstrap", ci_acc)
    details["bootstrap_undefined_total"] = int(sum(u for _, u in ci_acc["undefined_counts"]))
    details["bootstrap_ci_order_violations"] = ci_acc["ci_order_violations"][:50]
    if details["bootstrap_undefined_total"] > 0 or ci_acc["ci_order_violations"] or not boot_b_ok:
        global_gate["bootstrap_complete"] = False
    if all_cells_seen != 72:
        global_gate["complete_72"] = False
    if details["undefined_correlation_total"] > 0:
        # zero-variance correlations are explicitly counted; in this audit they
        # also mean the 72-cell complete/finite requirement is not met.
        global_gate["correlations_complete_finite"] = False
    else:
        global_gate["correlations_complete_finite"] = True
    global_gate["all_ok"] = bool(all(global_gate.values()))
    doc["gates"] = global_gate
    doc["gate_details"] = details
    doc["summary"] = {
        "n_animals": len(C.ANIMALS),
        "n_probes": len(C.PROBES),
        "n_units_expected": 72,
        "n_cells_seen": int(all_cells_seen),
        "gh_cross_max_abs_diff": _safe_float(details["gh_cross_max_abs_diff"]),
        "match_max_abs_err": _safe_float(details["match_max_abs_err"]),
        "match_max_rel_err": _safe_float(details["match_max_rel_err"]),
        "identity_max_abs_err": _safe_float(details["identity_max_abs_err"]),
        "identity_max_rel_err": _safe_float(details["identity_max_rel_err"]),
        "bound_poisson_max_exceed": _safe_float(details["bound_poisson_max_exceed"]),
        "bound_nb_r1_max_exceed": _safe_float(details["bound_nb_r1_max_exceed"]),
        "sample_window_v_lambda_over_vmax_count": int(
            details["sample_window_v_lambda_over_vmax_count"]),
        "all_ok": bool(global_gate["all_ok"]),
    }
    doc["all_finite"] = bool(all_finite and not nonfinite_paths)
    doc["runtime_seconds"] = float(time.time() - t_start)
    # final finite guard after derived top-level fields
    if not C.all_finite_obj(doc):
        raise RuntimeError("A result contains nonfinite numeric values")
    return doc


def _run_obs_only_bootstrap(obs, animal):
    T = obs.shape[0]
    Bn = int(C.A_BOOT_B)
    block = int(C.A_BOOT_BLOCK)
    weights = _bayes_block_weights(T, block, Bn, animal, "eval_obs", "obs")
    samples = {
        "mean": np.full((Bn, M), np.nan),
        "var_ddof1": np.full((Bn, M), np.nan),
        "rho": np.full((Bn, M, M), np.nan),
        "lag": np.full((Bn, M, len(C.LAGS_A)), np.nan),
    }
    for b in range(Bn):
        w = weights[b]
        samples["mean"][b], samples["var_ddof1"][b] = _weighted_mean_var(obs, w)
        samples["rho"][b] = _weighted_corr_matrix(obs, w)
        for ki, k in enumerate(C.LAGS_A):
            x, y = _lag_series(obs, k)
            wk = w[:x.shape[0]]
            for i in range(M):
                r = _weighted_corr(x[:, i], y[:, i], wk)
                if r is not None:
                    samples["lag"][b, i, ki] = r
    point = _compute_obs_stats(obs)
    out = {
        "B": Bn, "block": block, "ci": float(C.A_BOOT_CI),
        "seed_prefix": C.A_BOOT_SEED_PREFIX,
        "method": "positive_weight_bayesian_circular_block",
        "weight_floor": float(C.A_BAYES_BOOT_WEIGHT_FLOOR),
        "latent_length": None, "obs_length": int(T), "paired_obs": False,
        "mean": {}, "var_ddof1": {},
        "rho": _matrix_with_ci(point["rho"], samples["rho"]),
        "lag": _lag_with_ci(point["lag"], samples["lag"]),
    }
    for i in range(M):
        pr = str(C.PROBES[i])
        out["mean"][pr] = _summary_ci(point["mean"][i], samples["mean"][:, i])
        out["var_ddof1"][pr] = _summary_ci(point["var_ddof1"][i], samples["var_ddof1"][:, i])
    return out


def _find_nonfinite(obj, prefix="", out=None):
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            _find_nonfinite(v, f"{prefix}/{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _find_nonfinite(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            out.append(prefix)
    elif isinstance(obj, np.ndarray):
        if not np.isfinite(obj).all():
            out.append(prefix)
    return out


def cmd_formal():
    doc = build_results()
    C.write_json(C.A_PATH, doc)
    print(f"[A] wrote {C.A_PATH} gates_all_ok={doc['gates']['all_ok']} "
          f"all_finite={doc['all_finite']} runtime={doc['runtime_seconds']:.1f}s", flush=True)
    if not doc["gates"]["all_ok"]:
        print("[A] gate failed; details:", doc["gate_details"], flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in ("formal",):
        raise SystemExit("usage: python -m experiments.magi_hg_round.etgi_v1_a_transfer formal")
    if argv[0] == "formal":
        cmd_formal()


if __name__ == "__main__":
    main()
