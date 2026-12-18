"""MAGI Numerical Reference Core v1 -- Phase 1 independent numerical references.

New-only module: reads the frozen protocol, computes mpmath/independent-GH/grid
references, compares old and new implementations against those references, and
writes score + structural validation JSONs.  No old result is overwritten.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import mpmath as mp
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp, xlogy

from experiments.magi_hg_round import nrc_v1_common as N
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0klmnop_common as K

SCORE_PATH = "results/magi_hg/nrc_v1_phase1_score.json"
VALIDATION_PATH = "results/magi_hg/nrc_v1_phase1_validation.json"
LAPLACE_SCORE_PATH = "results/magi_hg/nrc_v1_laplace_ref_score.json"
LAPLACE_VALIDATION_PATH = "results/magi_hg/nrc_v1_laplace_ref_validation.json"
TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Stable elementary helpers (new implementation, independent of old K/C)
# ---------------------------------------------------------------------------
def softplus_np(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def softplus_scalar_np(x: float) -> float:
    x = float(x)
    return float(math.log1p(math.exp(-abs(x))) + max(x, 0.0))


def softplus_mp(x):
    x = mp.mpf(x)
    return mp.log1p(mp.exp(-abs(x))) + (x if x > 0 else mp.mpf(0))


def poisson_pmf_new(y, lam):
    y = np.asarray(y, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    lam = np.maximum(lam, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        out = np.exp(xlogy(y, lam) - lam - gammaln(y + 1.0))
    return out


def poisson_tail_new(k: int, lam: float) -> float:
    """P(Y>=k) by positive summation of Poisson PMFs using xlogy/gammaln."""
    k = int(k)
    lam = float(lam)
    if lam < 0:
        raise ValueError("lam must be >= 0")
    if k <= 0:
        return 1.0
    if lam == 0.0:
        return 1.0 if k <= 0 else 0.0
    term = float(poisson_pmf_new(k, lam))
    if term == 0.0:
        # Start from the mode-side recurrence in log space if the initial
        # term underflowed; grid points are far from this branch.
        logterm = float(xlogy(k, lam) - lam - gammaln(k + 1.0))
        if logterm < -745.0:
            return 0.0
        term = math.exp(logterm)
    tail = term
    y = k
    for _ in range(200000):
        term *= lam / (y + 1.0)
        tail += term
        y += 1
        if term <= 1e-18 * max(tail, 1e-300) and y > k + 2:
            break
    return float(tail)


def nb_pmf_new(y, lam, r):
    y = np.asarray(y, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    lam = np.maximum(lam, 0.0)
    r = np.maximum(r, 1e-300)
    y, lam, r = np.broadcast_arrays(y, lam, r)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        logpmf = (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                  + r * np.log(r / (r + lam))
                  + xlogy(y, lam) - y * np.log(r + lam))
        out = np.exp(logpmf)
    out = np.where(lam <= 0.0, np.where(y == 0.0, 1.0, 0.0), out)
    return out


def nb_tail_new(k: int, lam: float, r: float) -> float:
    """P(Y>=k) for NB(mean=lam, dispersion=r) by positive PMF summation."""
    k = int(k)
    lam = float(lam)
    r = float(r)
    if k <= 0:
        return 1.0
    if lam == 0.0:
        return 0.0
    term = float(nb_pmf_new(k, lam, r))
    tail = term
    y = k
    p = lam / (r + lam)
    for _ in range(500000):
        term *= ((y + r) / (y + 1.0)) * p
        tail += term
        y += 1
        if term <= 1e-18 * max(tail, 1e-300) and y > k + 5:
            break
    return float(tail)


def stable_gh_normal(order: int):
    """Independent standard-normal GH nodes via Golub-Welsch eigenproblem."""
    n = int(order)
    if n <= 0:
        raise ValueError("order must be positive")
    if n == 1:
        return np.zeros(1, dtype=np.float64), np.ones(1, dtype=np.float64)
    off = np.sqrt(np.arange(1, n, dtype=np.float64))
    from scipy.linalg import eigh_tridiagonal
    z, V = eigh_tridiagonal(np.zeros(n, dtype=np.float64), off)
    w = V[0, :] ** 2
    w = w / float(np.sum(w))
    return np.asarray(z, dtype=np.float64), np.asarray(w, dtype=np.float64)


def link_and_l1(eta, model: str):
    """Softplus link values and first eta-derivative (model E1/E3)."""
    eta = np.asarray(eta, dtype=np.float64)
    g = softplus_np(eta)
    s = expit(eta)
    l1 = s / np.maximum(g, 1e-300)
    return g, l1


def emission_logpmf(Y, eta, model: str, r=None):
    """Log PMF for E1 (Poisson) or E3 (NB), vectorized over shapes."""
    Y = np.asarray(Y, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    g = softplus_np(eta)
    lam = np.maximum(N.DT * g, 0.0)
    lam_safe = np.maximum(lam, 1e-300)
    if model == "E1":
        return Y * np.log(lam_safe) - lam - gammaln(Y + 1.0)
    if model == "E3":
        rr = np.asarray(r, dtype=np.float64)
        return (gammaln(Y + rr) - gammaln(rr) - gammaln(Y + 1.0)
                + rr * np.log(rr / (rr + lam_safe))
                + xlogy(Y, lam_safe) - Y * np.log(rr + lam_safe))
    raise ValueError(model)


def stationary_ref_mp(params: dict, model: str, nodes):
    """mpmath stationary mean/var per neuron for d=1 using standard-normal x."""
    A = np.asarray(params["A"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, np.asarray(params["Q"], dtype=np.float64))
    v = np.maximum(np.einsum("ui,ij,uj->u", C, Pinf, C), 0.0)
    r_vec = np.asarray(params.get("r", [0.0] * len(b)), dtype=np.float64)
    out = {}
    for u in range(len(b)):
        bu = mp.mpf(float(b[u]))
        # projection variance v_u = cu^2 Pinf; standardize x~N(0,1).
        sigma_u = mp.sqrt(mp.mpf(float(C[u, 0])) ** 2 * mp.mpf(float(Pinf[0, 0])))
        phi = lambda x: mp.exp(-x * x / 2) / mp.sqrt(TWO_PI)
        lam_fn = lambda x: mp.mpf(N.DT) * softplus_mp(bu + sigma_u * x)
        if model == "E1":
            vnode_fn = lambda x: lam_fn(x)
        elif model == "E3":
            ru = mp.mpf(float(r_vec[u]))
            vnode_fn = lambda x: lam_fn(x) + lam_fn(x) ** 2 / ru
        else:
            raise ValueError(model)
        mean = mp.quad(lambda x: lam_fn(x) * phi(x), nodes)
        second = mp.quad(lambda x: lam_fn(x) ** 2 * phi(x), nodes)
        emit_var = mp.quad(lambda x: vnode_fn(x) * phi(x), nodes)
        var = emit_var + second - mean * mean
        out[u] = {"mean": float(mean), "var": float(var)}
    return out


def stationary_ref_d2_tensor(params: dict, model: str, order: int = 256):
    """Independent tensor-product GH reference for d=2 latent z~N(0,Pinf)."""
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    L = np.linalg.cholesky(Pinf)
    z, w = stable_gh_normal(order)
    z0, z1 = np.meshgrid(z, z, indexing="ij")
    w0, w1 = np.meshgrid(w, w, indexing="ij")
    X = np.column_stack([z0.reshape(-1), z1.reshape(-1)])
    W = (w0 * w1).reshape(-1)
    Z = X @ L.T  # rows are latent samples, cov = L L^T = Pinf
    eta = b[:, None] + C @ Z.T
    lam = N.DT * softplus_np(eta)
    mean = (lam * W[None, :]).sum(axis=1)
    second = (lam * lam * W[None, :]).sum(axis=1)
    if model == "E1":
        emit_var = mean.copy()
    elif model == "E3":
        r = np.asarray(params["r"], dtype=np.float64)[:, None]
        emit_var = (lam + lam * lam / r) @ W
    else:
        raise ValueError(model)
    var = emit_var + second - mean * mean
    return {"mean": mean, "var": var, "nodes": int(X.shape[0]), "order": int(order)}


def stationary_moments_new(params: dict, model: str, order: int = 256):
    """New independent GH moments (1D standard-normal nodes/tensor for k=2)."""
    A = np.asarray(params["A"], dtype=np.float64)
    k = A.shape[0]
    Q = np.asarray(params["Q"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    if k == 1:
        z, w = stable_gh_normal(order)
        sd = math.sqrt(max(float(Pinf[0, 0]), 0.0))
        eta = b[:, None] + C[:, 0][:, None] * sd * z[None, :]
        W = w[None, :]
    elif k == 2:
        L = np.linalg.cholesky(Pinf)
        z, w = stable_gh_normal(order)
        z0, z1 = np.meshgrid(z, z, indexing="ij")
        w0, w1 = np.meshgrid(w, w, indexing="ij")
        X = np.column_stack([z0.reshape(-1), z1.reshape(-1)])
        W = (w0 * w1).reshape(-1)[None, :]
        eta = b[:, None] + C @ (X @ L.T).T
    else:
        raise ValueError("only k=1/2 supported")
    lam = N.DT * softplus_np(eta)
    mean = (lam * W).sum(axis=1)
    second = (lam * lam * W).sum(axis=1)
    if model == "E1":
        vnode = lam
    elif model == "E3":
        r = np.asarray(params["r"], dtype=np.float64)[:, None]
        vnode = lam + lam * lam / r
    else:
        raise ValueError(model)
    emit_var = (vnode * W).sum(axis=1)
    var = emit_var + second - mean * mean
    return {"mean": mean, "var": var, "order": int(order)}


def mixture_predictive_new(eta_mean, v_latent, obs, model: str, order: int = 64,
                           r_vec=None):
    """Independent GH mixture predictive probability per neuron."""
    em = np.asarray(eta_mean, dtype=np.float64)
    vl = np.asarray(v_latent, dtype=np.float64)
    yy = np.asarray(obs, dtype=np.float64)
    vl = np.broadcast_to(vl, em.shape)
    yy = np.broadcast_to(yy, em.shape)
    z, w = stable_gh_normal(order)
    sd = np.sqrt(np.maximum(vl, 0.0))
    eta = em[:, None] + sd[:, None] * z[None, :]
    lam = N.DT * softplus_np(eta)
    if model == "E1":
        pmf = poisson_pmf_new(yy[:, None], lam)
    elif model == "E3":
        r = np.asarray(r_vec, dtype=np.float64)[:, None]
        pmf = nb_pmf_new(yy[:, None], lam, r)
    else:
        raise ValueError(model)
    return np.sum(pmf * w[None, :], axis=1)


def mixture_predictive_ref_mp(params: dict, model: str, probes, nodes):
    """mpmath reference predictive prob per neuron/probe for d=1."""
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    v = np.maximum(np.einsum("ui,ij,uj->u", C, Pinf, C), 0.0)
    r_vec = np.asarray(params.get("r", [0.0] * len(b)), dtype=np.float64)
    phi = lambda x: mp.exp(-x * x / 2) / mp.sqrt(TWO_PI)
    out = []
    for u in range(len(b)):
        bu = mp.mpf(float(b[u]))
        sdu = mp.sqrt(mp.mpf(float(v[u])))
        ru = mp.mpf(float(r_vec[u])) if model == "E3" else None
        for y in probes:
            yy = int(y)

            def integrand(x):
                g = softplus_mp(bu + sdu * x)
                lam = mp.mpf(N.DT) * g
                if model == "E1":
                    p = mp.exp(-lam) * lam ** yy / mp.factorial(yy)
                else:
                    p = (mp.gamma(yy + ru) / (mp.gamma(ru) * mp.factorial(yy))
                         * (ru / (ru + lam)) ** ru
                         * (lam / (ru + lam)) ** yy)
                return p * phi(x)

            val = mp.quad(integrand, nodes)
            out.append({"neuron": u, "probe_y": yy, "ref_prob": float(val)})
    return out


# ---------------------------------------------------------------------------
# Posterior grid references
# ---------------------------------------------------------------------------
def posterior_grid_d1(Y, params: dict, model: str, M: int, range_lim):
    Y = np.asarray(Y, dtype=np.float64)
    T = Y.shape[0]
    A = float(params["A"][0, 0])
    Q = float(params["Q"][0, 0])
    V0 = float(params["V0"][0, 0])
    mu0 = float(params["mu0"][0])
    C0 = np.asarray(params["C"], dtype=np.float64)[:, 0]
    b = np.asarray(params["b"], dtype=np.float64)
    r = np.asarray(params.get("r", [np.nan] * len(b)), dtype=np.float64)
    g = np.linspace(range_lim[0], range_lim[1], int(M))
    log_prior = -0.5 * (np.log(TWO_PI * V0) + (g - mu0) ** 2 / V0)
    log_trans = -0.5 * (np.log(TWO_PI * Q) + (g[None, :] - A * g[:, None]) ** 2 / Q)
    # log_trans[i, j] = log p(g_j | g_i): row=zprev, col=znow
    log_emit = np.empty((T, M), dtype=np.float64)
    for t in range(T):
        eta = b[None, :] + g[:, None] * C0[None, :]  # (M, n)
        lam_logp = emission_logpmf(Y[t][None, :], eta, model, r=r[None, :])
        log_emit[t] = lam_logp.sum(axis=1)
    alpha = np.empty((T, M), dtype=np.float64)
    alpha[0] = log_prior + log_emit[0]
    for t in range(1, T):
        alpha[t] = logsumexp(alpha[t - 1][:, None] + log_trans, axis=0) + log_emit[t]
    beta = np.zeros((T, M), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        beta[t] = logsumexp(log_trans + (log_emit[t + 1] + beta[t + 1])[None, :], axis=1)
    means = np.empty(T, dtype=np.float64)
    variances = np.empty(T, dtype=np.float64)
    for t in range(T):
        lw = alpha[t] + beta[t]
        w = np.exp(lw - logsumexp(lw))
        mu = float(np.sum(w * g))
        means[t] = mu
        variances[t] = float(np.sum(w * (g - mu) ** 2))
    return {"M": int(M), "mean": means, "var": variances}


def _grid_points_d2(M: int, range_lim):
    g = np.linspace(range_lim[0], range_lim[1], int(M))
    g0, g1 = np.meshgrid(g, g, indexing="ij")
    return np.column_stack([g0.reshape(-1), g1.reshape(-1)])


def posterior_grid_d2(Y, params: dict, model: str, M: int, range_lim):
    """Direct joint-grid posterior for k=2, T=2 (P_ref cases)."""
    Y = np.asarray(Y, dtype=np.float64)
    T = Y.shape[0]
    if T != 2:
        raise ValueError("d2 joint grid implemented for T=2 protocol cases")
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    r = np.asarray(params.get("r", [np.nan] * len(b)), dtype=np.float64)
    P = _grid_points_d2(M, range_lim)
    M2 = P.shape[0]
    Qinv = np.linalg.inv(Q)
    V0inv = np.linalg.inv(V0)
    ldQ = float(np.linalg.slogdet(Q)[1])
    ldV = float(np.linalg.slogdet(V0)[1])
    # prior and emission for t=0,1 at all grid points
    diff0 = P - mu0[None, :]
    log_prior = -0.5 * (2 * math.log(TWO_PI) + ldV
                        + np.einsum("mi,ij,mj->m", diff0, V0inv, diff0))
    log_emit0 = np.sum(emission_logpmf(Y[0][None, :],
                                      b[None, :] + P @ C.T, model, r=r[None, :]), axis=1)
    log_emit1 = np.sum(emission_logpmf(Y[1][None, :],
                                      b[None, :] + P @ C.T, model, r=r[None, :]), axis=1)
    # pairwise transition logp(z1 | z0), rows z1, cols z0
    Az0 = P @ A.T  # (M2,2)
    R0 = P[:, 0][:, None] - Az0[:, 0][None, :]
    R1 = P[:, 1][:, None] - Az0[:, 1][None, :]
    q = Qinv[0, 0] * R0 * R0 + 2.0 * Qinv[0, 1] * R0 * R1 + Qinv[1, 1] * R1 * R1
    log_trans = -0.5 * (2 * math.log(TWO_PI) + ldQ + q)  # [z1, z0]
    logw = (log_prior + log_emit0)[None, :] + log_emit1[:, None] + log_trans
    lse = float(logsumexp(logw))
    w = np.exp(logw - lse)
    w0 = np.sum(w, axis=0)  # marginal over z0
    w1 = np.sum(w, axis=1)  # marginal over z1
    means = np.empty((2, 2), dtype=np.float64)
    variances = np.empty((2, 2), dtype=np.float64)
    for t, (wt, pt) in enumerate(((w0, P), (w1, P))):
        for d in range(2):
            mu = float(np.sum(wt * pt[:, d]))
            means[t, d] = mu
            variances[t, d] = float(np.sum(wt * (pt[:, d] - mu) ** 2))
    return {"M": int(M), "grid_points": int(M2), "joint_points": int(M2 * M2),
            "mean": means, "var": variances}

def _laplace_covariance_diag(name: str, case: dict, ref_stats: dict):
    """Diagnostic exact/Fisher Laplace covariance vs independent grid stats."""
    import torch
    from experiments.magi_hg_round import nrc_v1_laplace_ref as R
    torch.set_num_threads(1)
    theta = np.asarray(case["theta_eval"], dtype=np.float64)
    k = int(case["k"])
    n = int(case["n"])
    T = int(case["T"])
    model = str(case["model"])
    Y = np.asarray(case["Y"], dtype=np.float64)
    Y_t = torch.as_tensor(Y, dtype=torch.float64)
    mode = R.solve_mode_torch(theta, Y_t, model, k, n, N.DT, max_iter=80, tol=1e-10)
    z = np.asarray(mode["z"], dtype=np.float64)
    params = N.unpack_params(theta, k, n, model)
    out = {"case": name, "mode": {"converged": bool(mode["converged"]),
                                  "gz_inf": float(mode["gz_inf"]),
                                  "iterations": int(mode["iterations"])}}
    for hm in ("exact", "fisher"):
        bc = R.block_components(
            Y_t, torch.as_tensor(z.reshape(T, k), dtype=torch.float64),
            params, model, N.DT, hessian_mode=hm)
        Tk = T * k
        H = np.zeros((Tk, Tk), dtype=np.float64)
        for j in range(Tk):
            e = torch.zeros(Tk, dtype=torch.float64)
            e[j] = 1.0
            H[:, j] = R.block_matvec(bc["D"], bc["U"], bc["L"], e, k).detach().numpy()
        H = 0.5 * (H + H.T)
        evH = np.linalg.eigvalsh(H)
        positive = bool(evH[0] > 0.0 and np.isfinite(H).all())
        cov = np.linalg.inv(H) if positive else np.linalg.pinv(H)
        cov = 0.5 * (cov + cov.T)
        evC = np.linalg.eigvalsh(cov)
        rec = {
            "H_min_eig": float(evH[0]), "H_max_eig": float(evH[-1]),
            "H_finite": bool(np.isfinite(H).all()),
            "cov_finite": bool(np.isfinite(cov).all()),
            "cov_min_eig": float(evC[0]), "cov_max_eig": float(evC[-1]),
            "positive": positive,
            "used_pinv": bool(not positive),
        }
        zhat = z.reshape(T, k)
        cov_diag = np.diagonal(cov).reshape(T, k)
        grid_mean = np.asarray(ref_stats["mean"], dtype=np.float64).reshape(T, k)
        grid_var = np.asarray(ref_stats["var"], dtype=np.float64).reshape(T, k)
        rec["mean_diff_max"] = float(np.max(np.abs(zhat - grid_mean)))
        rec["var_diff_max"] = float(np.max(np.abs(cov_diag - grid_var)))
        rec["var_scale_rel_max"] = float(np.max(
            np.abs(cov_diag - grid_var) / np.maximum(np.abs(grid_var), 1e-12)))
        out[hm] = rec
    return out

# ---------------------------------------------------------------------------
# Phase 1 sections
# ---------------------------------------------------------------------------
def run_emission(proto: dict):
    pt = proto["phase1"]
    mp.mp.dps = int(pt["mpmath_dps"])
    ep = pt["emit_points"]
    tol_abs = float(pt["emit_tolerances"]["abs"])
    tol_rel = float(pt["emit_tolerances"]["scale_rel"])
    poisson = []
    nb = []
    for k in ep["poisson_k"]:
        for lam in ep["poisson_lam"]:
            kk = int(k)
            ll = mp.mpf(float(lam))
            if kk == 0:
                ref_tail_quad = mp.mpf(1)
                ref_tail_gamma = mp.mpf(1)
            else:
                ref_tail_quad = mp.quad(
                    lambda t: t ** (kk - 1) * mp.exp(-t) / mp.gamma(kk), [0, ll])
                ref_tail_gamma = mp.gammainc(kk, 0, ll, regularized=True)
            tail_cross = float(abs(ref_tail_quad - ref_tail_gamma))
            # ref PMF uses tail diff; direct formula cross-check
            if kk + 1 == 0:
                ref_tail_next = mp.mpf(1)
            else:
                ref_tail_next = mp.quad(
                    lambda t: t ** (kk + 1 - 1) * mp.exp(-t) / mp.gamma(kk + 1),
                    [0, ll])
            ref_pmf_taildiff = ref_tail_quad - ref_tail_next
            ref_pmf_formula = mp.exp(-ll) * ll ** kk / mp.factorial(kk)
            pmf_cross = float(abs(ref_pmf_taildiff - ref_pmf_formula))
            ref_tail = float(ref_tail_quad)
            ref_pmf = float(ref_pmf_taildiff)
            old_tail = float(K.poisson_tail_upper(kk, float(lam)))
            old_pmf = float(math.exp(-float(lam)) * float(lam) ** kk
                            / math.factorial(kk))
            new_tail = poisson_tail_new(kk, float(lam))
            new_pmf = float(poisson_pmf_new(kk, float(lam)))
            rec = {"k": kk, "lam": float(lam), "ref_tail": ref_tail,
                   "ref_pmf": ref_pmf, "tail_cross_abs": tail_cross,
                   "pmf_cross_abs": pmf_cross}
            for label, val, ref in (("old_tail", old_tail, ref_tail),
                                    ("old_pmf", old_pmf, ref_pmf),
                                    ("new_tail", new_tail, ref_tail),
                                    ("new_pmf", new_pmf, ref_pmf)):
                ae = float(abs(val - ref))
                rec[label] = float(val)
                rec[label + "_abs_err"] = ae
                rec[label + "_scale_rel"] = ae / max(abs(ref), 1e-12)
            rec["cross_ok"] = bool(tail_cross <= 1e-30 and pmf_cross <= 1e-30)
            rec["ok"] = bool(rec["cross_ok"] and all(
                rec[p + "_abs_err"] <= tol_abs and rec[p + "_scale_rel"] <= tol_rel
                for p in ("old_tail", "old_pmf", "new_tail", "new_pmf")))
            poisson.append(rec)
    for k in ep["nb_k"]:
        for r in ep["nb_r"]:
            for lam in ep["nb_lam"]:
                kk = int(k)
                rr = mp.mpf(float(r))
                ll = mp.mpf(float(lam))
                p = ll / (ll + rr)
                if kk == 0:
                    ref_tail_quad = mp.mpf(1)
                    ref_tail_beta = mp.mpf(1)
                else:
                    ref_tail_quad = mp.quad(
                        lambda t: t ** (kk - 1) * (1 - t) ** (rr - 1) / mp.beta(kk, rr),
                        [0, p])
                    ref_tail_beta = mp.betainc(kk, rr, 0, p, regularized=True)
                tail_cross = float(abs(ref_tail_quad - ref_tail_beta))
                kp1 = kk + 1
                if kp1 == 0:
                    ref_tail_next = mp.mpf(1)
                else:
                    ref_tail_next = mp.quad(
                        lambda t: t ** (kp1 - 1) * (1 - t) ** (rr - 1) / mp.beta(kp1, rr),
                        [0, p])
                ref_pmf_taildiff = ref_tail_quad - ref_tail_next
                ref_pmf_formula = (mp.gamma(kk + rr) / (mp.gamma(rr) * mp.factorial(kk))
                                   * (rr / (rr + ll)) ** rr
                                   * (ll / (rr + ll)) ** kk)
                pmf_cross = float(abs(ref_pmf_taildiff - ref_pmf_formula))
                ref_tail = float(ref_tail_quad)
                ref_pmf = float(ref_pmf_taildiff)
                old_tail = float(K.nb_tail_upper(kk, float(lam), float(r)))
                old_pmf = float(
                    math.exp(math.lgamma(kk + float(r)) - math.lgamma(float(r))
                             - math.lgamma(kk + 1.0))
                    * (float(r) / (float(r) + float(lam))) ** float(r)
                    * (float(lam) / (float(r) + float(lam))) ** kk)
                new_tail = nb_tail_new(kk, float(lam), float(r))
                new_pmf = float(nb_pmf_new(kk, float(lam), float(r)))
                rec = {"k": kk, "lam": float(lam), "r": float(r),
                       "ref_tail": ref_tail, "ref_pmf": ref_pmf,
                       "tail_cross_abs": tail_cross, "pmf_cross_abs": pmf_cross}
                for label, val, ref in (("old_tail", old_tail, ref_tail),
                                        ("old_pmf", old_pmf, ref_pmf),
                                        ("new_tail", new_tail, ref_tail),
                                        ("new_pmf", new_pmf, ref_pmf)):
                    ae = float(abs(val - ref))
                    rec[label] = float(val)
                    rec[label + "_abs_err"] = ae
                    rec[label + "_scale_rel"] = ae / max(abs(ref), 1e-12)
                rec["cross_ok"] = bool(tail_cross <= 1e-30 and pmf_cross <= 1e-30)
                rec["ok"] = bool(rec["cross_ok"] and all(
                    rec[p + "_abs_err"] <= tol_abs and rec[p + "_scale_rel"] <= tol_rel
                    for p in ("old_tail", "old_pmf", "new_tail", "new_pmf")))
                nb.append(rec)
    max_errs = {}
    for kind, recs in (("poisson", poisson), ("nb", nb)):
        max_errs[kind] = {
            "n_points": len(recs),
            "max_tail_cross_abs": max(r["tail_cross_abs"] for r in recs),
            "max_pmf_cross_abs": max(r["pmf_cross_abs"] for r in recs),
            "max_old_tail_abs_err": max(r["old_tail_abs_err"] for r in recs),
            "max_old_tail_scale_rel": max(r["old_tail_scale_rel"] for r in recs),
            "max_old_pmf_abs_err": max(r["old_pmf_abs_err"] for r in recs),
            "max_old_pmf_scale_rel": max(r["old_pmf_scale_rel"] for r in recs),
            "max_new_tail_abs_err": max(r["new_tail_abs_err"] for r in recs),
            "max_new_tail_scale_rel": max(r["new_tail_scale_rel"] for r in recs),
            "max_new_pmf_abs_err": max(r["new_pmf_abs_err"] for r in recs),
            "max_new_pmf_scale_rel": max(r["new_pmf_scale_rel"] for r in recs),
        }
    gate_ok = bool(all(r["ok"] for r in poisson) and all(r["ok"] for r in nb))
    return {"tolerances": {"abs": tol_abs, "scale_rel": tol_rel},
            "cross_tol": 1e-30, "mpmath_dps": int(pt["mpmath_dps"]),
            "poisson": poisson, "nb": nb, "summary": max_errs,
            "gate_ok": gate_ok}


def _case_params(proto: dict, name: str):
    case = proto["small_cases"][name]
    k = int(case["k"])
    n = int(case["n"])
    model = str(case["model"])
    params = N.unpack_params(np.asarray(case["theta_eval"], dtype=np.float64), k, n, model)
    return case, params


def run_predictive(proto: dict):
    pt = proto["phase1"]
    mp.mp.dps = int(pt["mpmath_dps"])
    nodes = [-12, -4, -1, 0, 1, 4, 12]
    probes = [int(y) for y in pt["predictive_probe_y"]]
    orders = [int(o) for o in pt["predictive_orders"]]
    tol_abs = float(pt["predictive_tolerances"]["abs"])
    tol_rel = float(pt["predictive_tolerances"]["scale_rel"])
    cases = {}
    all_ok_gate = True
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        case, params = _case_params(proto, name)
        A = np.asarray(params["A"], dtype=np.float64)
        Q = np.asarray(params["Q"], dtype=np.float64)
        Cm = np.asarray(params["C"], dtype=np.float64)
        b = np.asarray(params["b"], dtype=np.float64)
        Pinf = solve_discrete_lyapunov(A, Q)
        v = np.maximum(np.einsum("ui,ij,uj->u", Cm, Pinf, Cm), 0.0)
        r = params.get("r")
        # Build reference records keyed by (neuron, probe_y)
        refs = mixture_predictive_ref_mp(params, case["model"], probes, nodes)
        records = []
        for ref_rec in refs:
            u = ref_rec["neuron"]
            y = ref_rec["probe_y"]
            ref_prob = ref_rec["ref_prob"]
            obs_vec = np.full(len(b), float(y))
            rec = {"neuron": u, "probe_y": y, "ref_prob": ref_prob}
            for order in orders:
                old_res = K.mixture_predictive_stable(
                    b, v, obs_vec, case["model"], order=order,
                    dt=N.DT, lmax=N.LMAX, r_vec=r)
                old_prob = float(np.exp(old_res["logp"][u]))
                new_prob = float(mixture_predictive_new(
                    b, v, obs_vec, case["model"], order=order, r_vec=r)[u])
                for lbl, val in (("old", old_prob), ("new", new_prob)):
                    ae = abs(val - ref_prob)
                    rec[f"{lbl}_o{order}"] = val
                    rec[f"{lbl}_o{order}_abs_err"] = float(ae)
                    rec[f"{lbl}_o{order}_scale_rel"] = float(
                        ae / max(abs(ref_prob), 1e-12))
            gate_ok = all(
                rec[f"{lbl}_o512_abs_err"] <= tol_abs
                and rec[f"{lbl}_o512_scale_rel"] <= tol_rel
                and math.isfinite(rec[f"{lbl}_o64_abs_err"])
                for lbl in ("old", "new"))
            rec["gate_ok"] = bool(gate_ok)
            all_ok_gate = all_ok_gate and gate_ok
            records.append(rec)
        cases[name] = {
            "model": case["model"], "b": b.tolist(), "v": v.tolist(),
            "records": records,
            "max_old_o64_abs_err": max(r["old_o64_abs_err"] for r in records),
            "max_new_o64_abs_err": max(r["new_o64_abs_err"] for r in records),
            "max_old_o512_abs_err": max(r["old_o512_abs_err"] for r in records),
            "max_new_o512_abs_err": max(r["new_o512_abs_err"] for r in records),
            "gate_ok": bool(all(r["gate_ok"] for r in records)),
        }
    return {"tolerances": {"abs": tol_abs, "scale_rel": tol_rel},
            "orders": orders, "gate_order": 512,
            "mpmath_nodes": nodes, "cases": cases, "gate_ok": bool(all_ok_gate)}


def run_moments(proto: dict):
    pt = proto["phase1"]
    mp.mp.dps = int(pt["mpmath_dps"])
    nodes = [-12, -4, -1, 0, 1, 4, 12]
    d1_orders = [int(o) for o in pt["gh_orders"]]
    new_d1 = int(pt["gh_order_new_d1"])
    old_gate_d1 = int(pt["gh_order_old_gate_d1"])
    tol1 = pt["moments_tolerances_d1"]
    d2_old = int(pt["gh_order_old_gate_d2"])
    d2_new = int(pt["gh_order_new_d2"])
    tol2 = pt["moments_tolerances_d2"]
    out = {"d1": {"cases": {}}, "d2": {"cases": {}}, "gate_ok": True}
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        case, params = _case_params(proto, name)
        ref = stationary_ref_mp(params, case["model"], nodes)
        records = []
        for u in sorted(ref):
            rec = {"neuron": int(u), "ref_mean": ref[u]["mean"],
                   "ref_var": ref[u]["var"]}
            for order in d1_orders:
                old_res = K.stationary_moments_stable(
                    params, case["model"], order=order, dt=N.DT, lmax=N.LMAX)
                for stat in ("mean", "var"):
                    val = float(old_res[stat][u])
                    refv = rec[f"ref_{stat}"]
                    ae = abs(val - refv)
                    rec[f"old_o{order}_{stat}"] = val
                    rec[f"old_o{order}_{stat}_abs_err"] = float(ae)
                    rec[f"old_o{order}_{stat}_scale_rel"] = float(
                        ae / max(abs(refv), 1e-12))
            new_res = stationary_moments_new(params, case["model"], order=new_d1)
            for stat in ("mean", "var"):
                val = float(new_res[stat][u])
                refv = rec[f"ref_{stat}"]
                ae = abs(val - refv)
                rec[f"new_o{new_d1}_{stat}"] = val
                rec[f"new_o{new_d1}_{stat}_abs_err"] = float(ae)
                rec[f"new_o{new_d1}_{stat}_scale_rel"] = float(
                    ae / max(abs(refv), 1e-12))
            ok = True
            for stat in ("mean", "var"):
                for lbl in (f"old_o{old_gate_d1}", f"new_o{new_d1}"):
                    if (rec[f"{lbl}_{stat}_abs_err"] > float(tol1["abs"])
                            or rec[f"{lbl}_{stat}_scale_rel"] > float(tol1["scale_rel"])):
                        ok = False
            rec["gate_ok"] = bool(ok)
            records.append(rec)
        out["d1"]["cases"][name] = {
            "records": records,
            "max_old_gate_abs_err": max(
                max(r[f"old_o{old_gate_d1}_{s}_abs_err"] for s in ("mean", "var"))
                for r in records),
            "max_new_gate_abs_err": max(
                max(r[f"new_o{new_d1}_{s}_abs_err"] for s in ("mean", "var"))
                for r in records),
            "gate_ok": bool(all(r["gate_ok"] for r in records)),
        }
        out["gate_ok"] = out["gate_ok"] and bool(all(r["gate_ok"] for r in records))
    out["d1"]["old_gate_order"] = old_gate_d1
    out["d1"]["new_order"] = new_d1
    out["d1"]["orders"] = d1_orders
    out["d1"]["tolerances"] = tol1
    for name in ("P_ref_d2_T2_n2_E1", "P_ref_d2_T2_n2_E3"):
        case, params = _case_params(proto, name)
        ref = stationary_ref_d2_tensor(params, case["model"], order=256)
        records = []
        for u in range(len(ref["mean"])):
            rec = {"neuron": int(u), "ref_mean": float(ref["mean"][u]),
                   "ref_var": float(ref["var"][u])}
            old_res = K.stationary_moments_stable(
                params, case["model"], order=d2_old, dt=N.DT, lmax=N.LMAX)
            for stat in ("mean", "var"):
                val = float(old_res[stat][u])
                refv = rec[f"ref_{stat}"]
                ae = abs(val - refv)
                rec[f"old_o{d2_old}_{stat}"] = val
                rec[f"old_o{d2_old}_{stat}_abs_err"] = float(ae)
                rec[f"old_o{d2_old}_{stat}_scale_rel"] = float(
                    ae / max(abs(refv), 1e-12))
            new_res = stationary_moments_new(params, case["model"], order=d2_new)
            for stat in ("mean", "var"):
                val = float(new_res[stat][u])
                refv = rec[f"ref_{stat}"]
                ae = abs(val - refv)
                rec[f"new_o{d2_new}_{stat}"] = val
                rec[f"new_o{d2_new}_{stat}_abs_err"] = float(ae)
                rec[f"new_o{d2_new}_{stat}_scale_rel"] = float(
                    ae / max(abs(refv), 1e-12))
            ok = True
            for stat in ("mean", "var"):
                for lbl in (f"old_o{d2_old}", f"new_o{d2_new}"):
                    if (rec[f"{lbl}_{stat}_abs_err"] > float(tol2["abs"])
                            or rec[f"{lbl}_{stat}_scale_rel"] > float(tol2["scale_rel"])):
                        ok = False
            rec["gate_ok"] = bool(ok)
            records.append(rec)
        out["d2"]["cases"][name] = {
            "records": records,
            "ref_nodes": int(ref["nodes"]), "ref_order_per_dim": int(ref["order"]),
            "max_old_gate_abs_err": max(
                max(r[f"old_o{d2_old}_{s}_abs_err"] for s in ("mean", "var"))
                for r in records),
            "max_new_gate_abs_err": max(
                max(r[f"new_o{d2_new}_{s}_abs_err"] for s in ("mean", "var"))
                for r in records),
            "gate_ok": bool(all(r["gate_ok"] for r in records)),
        }
        out["gate_ok"] = out["gate_ok"] and bool(all(r["gate_ok"] for r in records))
    out["d2"]["old_gate_order"] = d2_old
    out["d2"]["new_order"] = d2_new
    out["d2"]["reference"] = {
        "library": "numpy.polynomial.hermite.hermgauss(256) tensor product",
        "nodes_total_per_case": 256 * 256,
    }
    out["d2"]["tolerances"] = tol2
    return out


def run_generative_moments(proto: dict):
    pt = proto["phase1"]
    prefix = str(proto["common"]["seed_prefix_phase1"])
    Nsim = int(pt["sim_n"])
    z_tol = float(pt["sim_z_tol"])
    rel_tol = float(pt["sim_rel_tol"])
    out = {"N": Nsim, "z_tol": z_tol, "rel_tol": rel_tol, "cases": {}}
    gate_ok = True
    case_names = ("E1_d1_T6_n2", "E3_d1_T6_n2", "P_ref_d2_T2_n2_E1", "P_ref_d2_T2_n2_E3")
    for name in case_names:
        case, params = _case_params(proto, name)
        k = int(case["k"])
        model = str(case["model"])
        A = np.asarray(params["A"], dtype=np.float64)
        Q = np.asarray(params["Q"], dtype=np.float64)
        Cm = np.asarray(params["C"], dtype=np.float64)
        b = np.asarray(params["b"], dtype=np.float64)
        Pinf = solve_discrete_lyapunov(A, Q)
        L = np.linalg.cholesky(0.5 * (Pinf + Pinf.T))
        if k == 1:
            ref = stationary_ref_mp(params, model, [-12, -4, -1, 0, 1, 4, 12])
            ref_mean = np.asarray([ref[u]["mean"] for u in range(len(b))])
            ref_var = np.asarray([ref[u]["var"] for u in range(len(b))])
        else:
            ref = stationary_ref_d2_tensor(params, model, order=256)
            ref_mean = ref["mean"]
            ref_var = ref["var"]
        rng = np.random.default_rng(N.seed_for(prefix, "gen_moments", name))
        eps = rng.standard_normal((Nsim, k))
        Z = eps @ L.T
        eta = Z @ Cm.T + b[None, :]
        lam = np.clip(N.DT * softplus_np(eta), 0.0, 1e7)
        if model == "E1":
            Ysim = rng.poisson(lam).astype(np.float64)
        else:
            r = np.asarray(params["r"], dtype=np.float64)
            Ysim = np.empty_like(lam)
            for u in range(lam.shape[1]):
                rate = rng.gamma(shape=float(r[u]), scale=lam[:, u] / float(r[u]))
                Ysim[:, u] = rng.poisson(np.clip(rate, 0.0, 1e7))
        recs = []
        for u in range(lam.shape[1]):
            ym = Ysim[:, u]
            sample_mean = float(np.mean(ym))
            sample_var = float(np.var(ym, ddof=1))
            m4 = float(np.mean((ym - sample_mean) ** 4))
            se_mean = float(math.sqrt(max(ref_var[u], 0.0) / Nsim))
            se_var = float(math.sqrt(max(m4 - sample_var ** 2, 0.0) / Nsim))
            se_mean_safe = max(se_mean, 1e-15)
            se_var_safe = max(se_var, 1e-15)
            mean_err = abs(sample_mean - float(ref_mean[u]))
            var_err = abs(sample_var - float(ref_var[u]))
            z_mean = (sample_mean - float(ref_mean[u])) / se_mean_safe
            z_var = (sample_var - float(ref_var[u])) / se_var_safe
            mean_tol = rel_tol * max(abs(float(ref_mean[u])), 1.0)
            var_tol = rel_tol * max(abs(float(ref_var[u])), 1.0)
            ok = bool(mean_err <= mean_tol and var_err <= var_tol
                      and abs(z_mean) <= z_tol and abs(z_var) <= z_tol)
            gate_ok = gate_ok and ok
            recs.append({
                "neuron": u, "ref_mean": float(ref_mean[u]),
                "ref_var": float(ref_var[u]), "sample_mean": sample_mean,
                "sample_var": sample_var, "se_mean": se_mean, "se_var": se_var,
                "mean_abs_err": mean_err, "var_abs_err": var_err,
                "mean_tol": mean_tol, "var_tol": var_tol,
                "z_mean": float(z_mean), "z_var": float(z_var),
                "ok": ok,
            })
        out["cases"][name] = {
            "model": model, "k": k, "records": recs,
            "max_abs_z": max(max(abs(r["z_mean"]), abs(r["z_var"])) for r in recs),
            "max_mean_abs_err": max(r["mean_abs_err"] for r in recs),
            "max_var_abs_err": max(r["var_abs_err"] for r in recs),
            "ok": bool(all(r["ok"] for r in recs)),
        }
    out["gate_ok"] = bool(gate_ok)
    return out


def run_posterior_grid(proto: dict):
    pt = proto["phase1"]
    g1 = pt["grid_d1"]
    g2 = pt["grid_d2"]
    out = {"d1": {"cases": {}}, "d2": {"cases": {}}, "laplace_cov": {},
           "gate_ok": True}
    # d=1 grids
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        case, params = _case_params(proto, name)
        coarse = posterior_grid_d1(case["Y"], params, case["model"],
                                   int(g1["M_coarse"]), g1["range"])
        fine = posterior_grid_d1(case["Y"], params, case["model"],
                                 int(g1["M_fine"]), g1["range"])
        diff = max(float(np.max(np.abs(fine["mean"] - coarse["mean"]))),
                   float(np.max(np.abs(fine["var"] - coarse["var"]))))
        finite = bool(np.isfinite(fine["mean"]).all()
                      and np.isfinite(fine["var"]).all()
                      and np.isfinite(coarse["mean"]).all()
                      and np.isfinite(coarse["var"]).all())
        ok = bool(diff <= float(g1["refine_abs_tol"]) and finite)
        out["d1"]["cases"][name] = {
            "M_coarse": int(g1["M_coarse"]), "M_fine": int(g1["M_fine"]),
            "coarse": coarse, "fine": fine, "grid_refine_diff": diff,
            "refine_abs_tol": float(g1["refine_abs_tol"]), "finite": finite,
            "ok": ok,
        }
        out["gate_ok"] = out["gate_ok"] and ok
        out["laplace_cov"][name] = _laplace_covariance_diag(name, case, fine)
    # d=2 grids
    for name in ("P_ref_d2_T2_n2_E1", "P_ref_d2_T2_n2_E3"):
        case, params = _case_params(proto, name)
        coarse = posterior_grid_d2(case["Y"], params, case["model"],
                                   int(g2["M_coarse"]), g2["range"])
        fine = posterior_grid_d2(case["Y"], params, case["model"],
                                 int(g2["M_fine"]), g2["range"])
        diff = max(float(np.max(np.abs(fine["mean"] - coarse["mean"]))),
                   float(np.max(np.abs(fine["var"] - coarse["var"]))))
        finite = bool(np.isfinite(fine["mean"]).all()
                      and np.isfinite(fine["var"]).all()
                      and np.isfinite(coarse["mean"]).all()
                      and np.isfinite(coarse["var"]).all())
        ok = bool(diff <= float(g2["refine_abs_tol"]) and finite)
        out["d2"]["cases"][name] = {
            "M_coarse": int(g2["M_coarse"]), "M_fine": int(g2["M_fine"]),
            "coarse": coarse, "fine": fine, "grid_refine_diff": diff,
            "refine_abs_tol": float(g2["refine_abs_tol"]), "finite": finite,
            "ok": ok,
        }
        out["gate_ok"] = out["gate_ok"] and ok
        out["laplace_cov"][name] = _laplace_covariance_diag(name, case, fine)
    lap_ok = True
    for name, rec in out["laplace_cov"].items():
        for hm in ("exact", "fisher"):
            m = rec[hm]
            good = bool(m.get("H_finite") and m.get("cov_finite")
                        and m.get("positive")
                        and math.isfinite(m.get("cov_min_eig", float("nan")))
                        and m.get("cov_min_eig", -1.0) > 0.0
                        and math.isfinite(m.get("H_min_eig", float("nan")))
                        and m.get("H_min_eig", -1.0) > 0.0
                        and math.isfinite(m.get("mean_diff_max", float("nan")))
                        and math.isfinite(m.get("var_diff_max", float("nan"))))
            m["ok"] = good
            lap_ok = lap_ok and good
    out["laplace_cov_ok"] = bool(lap_ok)
    out["gate_ok"] = bool(out["gate_ok"] and lap_ok)
    return out


def _simulate_oracle_trajectory(rng, truth: dict, T: int, k: int, n: int):
    A = np.asarray(truth["A"], dtype=np.float64)
    Q = np.asarray(truth["Q"], dtype=np.float64)
    V0 = np.asarray(truth["V0"], dtype=np.float64)
    mu0 = np.asarray(truth["mu0"], dtype=np.float64)
    Cm = np.asarray(truth["C"], dtype=np.float64)
    b = np.asarray(truth["b"], dtype=np.float64)
    Lq = np.linalg.cholesky(Q)
    Lv = np.linalg.cholesky(V0)
    z = np.empty((T, k), dtype=np.float64)
    z[0] = mu0 + Lv @ rng.standard_normal(k)
    for t in range(1, T):
        z[t] = A @ z[t - 1] + Lq @ rng.standard_normal(k)
    lam = N.DT * softplus_np(z @ Cm.T + b)
    Y = rng.poisson(lam).astype(np.float64)
    return z, Y


def run_oracle(proto: dict):
    pt = proto["phase1"]["oracle"]
    T = int(pt["T"])
    R = int(pt["R"])
    k = int(pt["k"])
    n = int(pt["n"])
    model = str(pt["model"])
    tol = {kk: float(vv) for kk, vv in pt["tol"].items()}
    truth = pt["truth"]
    prefix = str(proto["common"]["seed_prefix_phase1"])
    Z = np.empty((R, T, k), dtype=np.float64)
    Y = np.empty((R, T, n), dtype=np.float64)
    for r in range(R):
        rng = np.random.default_rng(N.seed_for(prefix, "oracle", r, 0))
        z, y = _simulate_oracle_trajectory(rng, truth, T, k, n)
        Z[r] = z
        Y[r] = y
    # latent block estimators
    A_hat_r = []
    Q_hat_r = []
    for r in range(R):
        zp = Z[r, :-1, 0]
        zn = Z[r, 1:, 0]
        denom = float(np.sum(zp * zp))
        ar = float(np.sum(zp * zn) / denom)
        res = zn - ar * zp
        qr = float(np.mean(res * res))
        A_hat_r.append(ar)
        Q_hat_r.append(qr)
    A_hat_r = np.asarray(A_hat_r)
    Q_hat_r = np.asarray(Q_hat_r)
    A_hat = float(np.mean(A_hat_r))
    Q_hat = float(np.mean(Q_hat_r))
    z0s = Z[:, 0, 0]
    mu0_hat = float(np.mean(z0s))
    V0_hat = float(np.mean((z0s - mu0_hat) ** 2))
    stats = {
        "A_hat": A_hat, "Q_hat": Q_hat, "mu0_hat": mu0_hat, "V0_hat": V0_hat,
        "A_se": float(np.std(A_hat_r, ddof=1) / math.sqrt(R)),
        "Q_se": float(np.std(Q_hat_r, ddof=1) / math.sqrt(R)),
        "mu0_se": float(np.std(z0s, ddof=1) / math.sqrt(R)),
        "V0_se": float(np.std((z0s - mu0_hat) ** 2, ddof=1) / math.sqrt(R)),
        "A_bias": A_hat - float(np.asarray(truth["A"]).ravel()[0]),
        "Q_bias": Q_hat - float(np.asarray(truth["Q"]).ravel()[0]),
        "mu0_bias": mu0_hat - float(np.asarray(truth["mu0"]).ravel()[0]),
        "V0_bias": V0_hat - float(np.asarray(truth["V0"]).ravel()[0]),
    }
    # emission block MLE: fixed true z, optimize (C,b) Poisson NLL
    Z_all = Z.reshape(-1, k)
    Y_all = Y.reshape(-1, n)
    C_true = np.asarray(truth["C"], dtype=np.float64)
    b_true = np.asarray(truth["b"], dtype=np.float64)
    y_const = np.sum(gammaln(Y_all + 1.0))

    def nll_grad(w):
        cvec = np.asarray(w[:n], dtype=np.float64)
        bvec = np.asarray(w[n:], dtype=np.float64)
        eta = Z_all @ cvec[None, :] + bvec[None, :]  # (RT, n)
        g, l1 = link_and_l1(eta, model)
        lam = np.maximum(N.DT * g, 0.0)
        lam_safe = np.maximum(lam, 1e-300)
        logpmf = Y_all * np.log(lam_safe) - lam - gammaln(Y_all + 1.0)
        nll = -float(np.sum(logpmf))
        diff = (lam - Y_all) * l1  # d nll / d eta summed at each RT
        gc = np.sum(diff * Z_all, axis=0)
        gb = np.sum(diff, axis=0)
        return nll, np.concatenate([gc, gb])

    w0 = np.concatenate([C_true[:, 0], b_true])
    res = minimize(lambda w: nll_grad(w)[0], w0, jac=lambda w: nll_grad(w)[1],
                   method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-15,
                                               "gtol": 1e-10, "maxls": 50})
    wh = np.asarray(res.x, dtype=np.float64)
    C_hat = wh[:n].reshape(n, k)
    b_hat = wh[n:]
    # numerical Hessian of NLL for SE
    D = wh.size
    eps_h = 1e-5
    H = np.zeros((D, D), dtype=np.float64)
    for j in range(D):
        wp = wh.copy(); wp[j] += eps_h
        wm = wh.copy(); wm[j] -= eps_h
        H[:, j] = (nll_grad(wp)[1] - nll_grad(wm)[1]) / (2.0 * eps_h)
    H = 0.5 * (H + H.T)
    evH = np.linalg.eigvalsh(H)
    cov = np.linalg.pinv(H)
    se_w = np.sqrt(np.maximum(np.diag(cov), 0.0))
    C_se = se_w[:n].reshape(n, k)
    b_se = se_w[n:]
    emit = {
        "C_hat": C_hat, "b_hat": b_hat,
        "C_bias": C_hat - C_true, "b_bias": b_hat - b_true,
        "C_se": C_se, "b_se": b_se,
        "C_max_abs_bias": float(np.max(np.abs(C_hat - C_true))),
        "b_max_abs_bias": float(np.max(np.abs(b_hat - b_true))),
        "success": bool(res.success), "status": int(res.status),
        "message": str(res.message), "nit": int(res.nit),
        "fun": float(res.fun), "grad_inf": float(np.max(np.abs(nll_grad(wh)[1]))),
        "hessian_min_eig": float(evH[0]), "hessian_max_eig": float(evH[-1]),
    }
    checks = {
        "A": abs(A_hat - float(np.asarray(truth["A"]).ravel()[0])) <= tol["A_abs"],
        "Q": abs(Q_hat - float(np.asarray(truth["Q"]).ravel()[0])) <= tol["Q_abs"],
        "V0": abs(V0_hat - float(np.asarray(truth["V0"]).ravel()[0])) <= tol["V0_abs"],
        "mu0": abs(mu0_hat - float(np.asarray(truth["mu0"]).ravel()[0])) <= tol["mu0_abs"],
        "C": emit["C_max_abs_bias"] <= tol["C_abs"],
        "b": emit["b_max_abs_bias"] <= tol["b_abs"],
    }
    finite = bool(np.isfinite(wh).all() and np.isfinite(A_hat_r).all()
                  and np.isfinite(Q_hat_r).all() and np.isfinite(z0s).all())
    out = {
        "config": {"model": model, "T": T, "R": R, "k": k, "n": n,
                   "seed_prefix": prefix, "tol": tol},
        "truth": truth, "latent": stats, "emission": emit,
        "checks": {kk: bool(vv) for kk, vv in checks.items()},
        "finite": finite, "ok": bool(finite and all(checks.values())),
    }
    return out


def _load_laplace_reference():
    info = N.load_json(LAPLACE_SCORE_PATH)
    val = N.load_json(LAPLACE_VALIDATION_PATH)
    sha = N.sha_file(LAPLACE_SCORE_PATH)
    val_sha = N.sha_file(LAPLACE_VALIDATION_PATH)
    gates = info.get("gates", {})
    ref = {
        "score_path": LAPLACE_SCORE_PATH,
        "score_sha256": sha,
        "validation_path": LAPLACE_VALIDATION_PATH,
        "validation_sha256": val_sha,
        "validation_all_checks_pass": bool(val.get("all_checks_pass")),
        "gates": {
            "P1-LAPLACE-AD": bool(gates.get("P1-LAPLACE-AD", False)),
            "P1-UCLA-LOCATE": bool(gates.get("P1-UCLA-LOCATE", False)),
            "P1-I3-DIAG": bool(gates.get("P1-I3-DIAG", False)),
        },
        "protocol_sha256": info.get("protocol_sha256"),
        "design_sha256": info.get("design_sha256"),
    }
    return ref


def compute_gates(proto: dict, emission: dict, predictive: dict, moments: dict,
                  generative: dict, posterior: dict, oracle: dict, lap_ref: dict):
    quad_ok = bool(predictive["gate_ok"] and moments["gate_ok"])
    gates = {
        "P1-EMIT-REF": bool(emission["gate_ok"]),
        "P1-QUAD-REF": quad_ok,
        "P1-LAPLACE-AD": bool(lap_ref["gates"]["P1-LAPLACE-AD"]),
        "P1-UCLA-LOCATE": bool(lap_ref["gates"]["P1-UCLA-LOCATE"]),
        "P1-POSTERIOR-GRID": bool(posterior["gate_ok"]),
        "P1-GEN-MOMENTS": bool(generative["gate_ok"]),
        "P1-ORACLE": bool(oracle["ok"]),
        "P1-I3-DIAG": bool(lap_ref["gates"]["P1-I3-DIAG"]),
    }
    gates["P1-ALL"] = bool(all(gates[g] for g in proto["gates"]["phase1"]))
    return gates


def _top_common(proto_sha: str, design_sha: str, fchecks: dict):
    return {
        "schema": N.SCHEMA + ".phase1",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "protocol_sha256": proto_sha,
        "design_sha256": design_sha,
        "frozen_checks": {
            "frozen_count": fchecks["frozen_count"],
            "old_readonly_count": fchecks["old_readonly_count"],
            "frozen_all_ok": bool(fchecks["frozen_all_ok"]),
            "old_all_ok": bool(fchecks["old_all_ok"]),
        },
    }


def run() -> int:
    t0 = time.time()
    proto, fchecks = N.load_protocol()
    proto_sha = N.sha_file(N.PROTOCOL_PATH)
    design_sha = N.sha_file(N.DESIGN_DOC)
    print("[phase1] protocol/design frozen checks ok; running emission...", flush=True)
    emission = run_emission(proto)
    print(f"[phase1] emission done gate={emission['gate_ok']} "
          f"t={time.time() - t0:.2f}s", flush=True)
    print("[phase1] running predictive mixture...", flush=True)
    predictive = run_predictive(proto)
    print(f"[phase1] predictive done gate={predictive['gate_ok']} "
          f"t={time.time() - t0:.2f}s", flush=True)
    print("[phase1] running stationary moments...", flush=True)
    moments = run_moments(proto)
    print(f"[phase1] moments done gate={moments['gate_ok']} "
          f"t={time.time() - t0:.2f}s", flush=True)
    print("[phase1] running generative moments...", flush=True)
    generative = run_generative_moments(proto)
    print(f"[phase1] generative done gate={generative['gate_ok']} "
          f"t={time.time() - t0:.2f}s", flush=True)
    print("[phase1] running posterior grids + Laplace covariance diag...", flush=True)
    posterior = run_posterior_grid(proto)
    print(f"[phase1] posterior done gate={posterior['gate_ok']} "
          f"t={time.time() - t0:.2f}s", flush=True)
    print("[phase1] running oracle block estimator...", flush=True)
    oracle = run_oracle(proto)
    print(f"[phase1] oracle done gate={oracle['ok']} "
          f"t={time.time() - t0:.2f}s", flush=True)
    lap_ref = _load_laplace_reference()
    gates = compute_gates(proto, emission, predictive, moments, generative,
                          posterior, oracle, lap_ref)
    doc = _top_common(proto_sha, design_sha, fchecks)
    doc.update({
        "elapsed_sec": float(time.time() - t0),
        "mpmath_version": str(mp.__version__),
        "emission": emission,
        "predictive_mixture": predictive,
        "stationary_moments": moments,
        "generative_moments": generative,
        "posterior_grid": posterior,
        "oracle": oracle,
        "laplace_reference": lap_ref,
        "gates": gates,
    })
    doc["gate_protocol_phase1_names"] = list(proto["gates"]["phase1"])
    doc["all_finite"] = bool(N.all_finite(
        {k: v for k, v in doc.items() if k != "all_finite"}))
    N.require_top_level(doc)
    N.write_json(SCORE_PATH, doc)
    print(f"[phase1] wrote {SCORE_PATH} gates={gates} all_finite={doc['all_finite']}",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# Validation: structural/independent recomputation of summary consistency
# ---------------------------------------------------------------------------
def _recompute_emission(doc_em, proto):
    tol = proto["phase1"]["emit_tolerances"]
    ok_all = True
    probs = []
    for kind in ("poisson", "nb"):
        recs = doc_em.get(kind, [])
        if not recs:
            probs.append(f"emission {kind} empty")
            ok_all = False
        for idx, r in enumerate(recs):
            cross_ok = (r["tail_cross_abs"] <= 1e-30 and r["pmf_cross_abs"] <= 1e-30)
            ok = cross_ok
            for lbl in ("old_tail", "old_pmf", "new_tail", "new_pmf"):
                ref = r["ref_tail"] if "tail" in lbl else r["ref_pmf"]
                ae = abs(r[lbl] - ref)
                sr = ae / max(abs(ref), 1e-12)
                if abs(ae - r[lbl + "_abs_err"]) > 1e-15 * max(1.0, ae):
                    probs.append(f"emission {kind}[{idx}] {lbl} abs_err mismatch")
                if abs(sr - r[lbl + "_scale_rel"]) > 1e-13 * max(1.0, sr):
                    probs.append(f"emission {kind}[{idx}] {lbl} scale_rel mismatch")
                if not (ae <= float(tol["abs"]) and sr <= float(tol["scale_rel"])):
                    ok = False
            if bool(r["ok"]) != bool(ok) or bool(r["cross_ok"]) != bool(cross_ok):
                probs.append(f"emission {kind}[{idx}] stored ok mismatch")
            ok_all = ok_all and ok
    return bool(ok_all), probs


def _recompute_predictive(doc_pred, proto):
    tol = proto["phase1"]["predictive_tolerances"]
    probs = []
    all_ok = True
    for name, case in doc_pred.get("cases", {}).items():
        recs = case.get("records", [])
        if not recs:
            probs.append(f"predictive {name} empty")
            all_ok = False
            continue
        for idx, r in enumerate(recs):
            ok = True
            for lbl in ("old", "new"):
                for order in (64, 512):
                    ref = r["ref_prob"]
                    val = r[f"{lbl}_o{order}"]
                    ae = abs(val - ref)
                    sr = ae / max(abs(ref), 1e-12)
                    if abs(ae - r[f"{lbl}_o{order}_abs_err"]) > 1e-14 * max(1.0, ae):
                        probs.append(f"predictive {name}[{idx}] {lbl} o{order} err mismatch")
                    if abs(sr - r[f"{lbl}_o{order}_scale_rel"]) > 1e-12 * max(1.0, sr):
                        probs.append(f"predictive {name}[{idx}] {lbl} o{order} rel mismatch")
                    if order == 512 and not (ae <= float(tol["abs"]) and sr <= float(tol["scale_rel"])):
                        ok = False
            if bool(r["gate_ok"]) != bool(ok):
                probs.append(f"predictive {name}[{idx}] stored gate mismatch")
            all_ok = all_ok and ok
        if bool(case["gate_ok"]) != bool(all(r["gate_ok"] for r in recs)):
            probs.append(f"predictive {name} case gate mismatch")
    return bool(all_ok), probs


def _recompute_moments(doc_mom, proto):
    p = proto["phase1"]
    probs = []
    all_ok = True
    for group, old_order, new_order, tol in (
            ("d1", int(p["gh_order_old_gate_d1"]), int(p["gh_order_new_d1"]),
             p["moments_tolerances_d1"]),
            ("d2", int(p["gh_order_old_gate_d2"]), int(p["gh_order_new_d2"]),
             p["moments_tolerances_d2"])):
        for name, case in doc_mom.get(group, {}).get("cases", {}).items():
            recs = case.get("records", [])
            if not recs:
                probs.append(f"moments {group} {name} empty")
                all_ok = False
                continue
            for idx, r in enumerate(recs):
                ok = True
                for stat in ("mean", "var"):
                    ref = r[f"ref_{stat}"]
                    for lbl in (f"old_o{old_order}", f"new_o{new_order}"):
                        val = r[f"{lbl}_{stat}"]
                        ae = abs(val - ref)
                        sr = ae / max(abs(ref), 1e-12)
                        if abs(ae - r[f"{lbl}_{stat}_abs_err"]) > 1e-14 * max(1.0, ae):
                            probs.append(f"moments {group} {name}[{idx}] {lbl}_{stat} err mismatch")
                        if abs(sr - r[f"{lbl}_{stat}_scale_rel"]) > 1e-12 * max(1.0, sr):
                            probs.append(f"moments {group} {name}[{idx}] {lbl}_{stat} rel mismatch")
                        if not (ae <= float(tol["abs"]) and sr <= float(tol["scale_rel"])):
                            ok = False
                if bool(r["gate_ok"]) != bool(ok):
                    probs.append(f"moments {group} {name}[{idx}] gate mismatch")
                all_ok = all_ok and ok
    return bool(all_ok), probs


def _recompute_generative(doc_gen, proto):
    pt = proto["phase1"]
    z_tol = float(pt["sim_z_tol"])
    rel_tol = float(pt["sim_rel_tol"])
    probs = []
    all_ok = True
    for name, case in doc_gen.get("cases", {}).items():
        for idx, r in enumerate(case.get("records", [])):
            rec_ok = True
            for stat in ("mean", "var"):
                se = max(r[f"se_{stat}"], 1e-15)
                z = (r[f"sample_{stat}"] - r[f"ref_{stat}"]) / se
                ae = abs(r[f"sample_{stat}"] - r[f"ref_{stat}"])
                tol = rel_tol * max(abs(r[f"ref_{stat}"]), 1.0)
                if abs(z - r[f"z_{stat}"]) > 1e-10 * max(1.0, abs(z)):
                    probs.append(f"gen {name}[{idx}] z_{stat} mismatch")
                if abs(ae - r[f"{stat}_abs_err"]) > 1e-12 * max(1.0, ae):
                    probs.append(f"gen {name}[{idx}] {stat} err mismatch")
                if not (ae <= tol and abs(z) <= z_tol):
                    rec_ok = False
            if bool(r["ok"]) != bool(rec_ok):
                probs.append(f"gen {name}[{idx}] stored ok mismatch")
            all_ok = all_ok and rec_ok
        if bool(case.get("ok")) != bool(all(r["ok"] for r in case.get("records", []))):
            probs.append(f"gen {name} case ok mismatch")
    return bool(all_ok), probs


def _recompute_posterior(doc_post, proto):
    probs = []
    all_ok = True
    p = proto["phase1"]
    for group, key in (("d1", "grid_d1"), ("d2", "grid_d2")):
        tol = float(p[key]["refine_abs_tol"])
        for name, case in doc_post.get(group, {}).get("cases", {}).items():
            fine = case["fine"]
            coarse = case["coarse"]
            diff = max(float(np.max(np.abs(np.asarray(fine["mean"]) - np.asarray(coarse["mean"])))),
                       float(np.max(np.abs(np.asarray(fine["var"]) - np.asarray(coarse["var"])))))
            if abs(diff - case["grid_refine_diff"]) > 1e-12 * max(1.0, diff):
                probs.append(f"posterior {name} refine diff mismatch")
            ok = bool(diff <= tol and np.isfinite(fine["mean"]).all()
                      and np.isfinite(fine["var"]).all())
            if bool(case["ok"]) != ok:
                probs.append(f"posterior {name} ok mismatch")
            all_ok = all_ok and ok
    lap_ok = True
    for name, rec in doc_post.get("laplace_cov", {}).items():
        for hm in ("exact", "fisher"):
            m = rec[hm]
            good = bool(m.get("H_finite") and m.get("cov_finite")
                        and m.get("H_min_eig", -1.0) > 0.0
                        and m.get("cov_min_eig", -1.0) > 0.0)
            if bool(m.get("ok")) != good:
                probs.append(f"laplace_cov {name} {hm} ok mismatch")
            lap_ok = lap_ok and good
    return bool(all_ok and lap_ok), probs


def _recompute_oracle(doc_or, proto):
    pt = proto["phase1"]["oracle"]
    tol = pt["tol"]
    truth = pt["truth"]
    lat = doc_or["latent"]
    em = doc_or["emission"]
    probs = []
    checks = {
        "A": abs(lat["A_hat"] - float(np.asarray(truth["A"]).ravel()[0])) <= float(tol["A_abs"]),
        "Q": abs(lat["Q_hat"] - float(np.asarray(truth["Q"]).ravel()[0])) <= float(tol["Q_abs"]),
        "V0": abs(lat["V0_hat"] - float(np.asarray(truth["V0"]).ravel()[0])) <= float(tol["V0_abs"]),
        "mu0": abs(lat["mu0_hat"] - float(np.asarray(truth["mu0"]).ravel()[0])) <= float(tol["mu0_abs"]),
        "C": abs(np.max(np.abs(np.asarray(em["C_hat"]) - np.asarray(truth["C"])))) <= float(tol["C_abs"]),
        "b": abs(np.max(np.abs(np.asarray(em["b_hat"]) - np.asarray(truth["b"])))) <= float(tol["b_abs"]),
    }
    for kk, vv in checks.items():
        if bool(doc_or["checks"].get(kk)) != bool(vv):
            probs.append(f"oracle check {kk} mismatch")
    ok = bool(all(checks.values()) and doc_or.get("finite"))
    if bool(doc_or["ok"]) != ok:
        probs.append("oracle stored ok mismatch")
    return ok, probs


def validate() -> int:
    proto, fchecks = N.load_protocol()
    doc = N.load_json(SCORE_PATH)
    problems = []
    proto_sha = N.sha_file(N.PROTOCOL_PATH)
    design_sha = N.sha_file(N.DESIGN_DOC)
    try:
        N.require_top_level(doc)
    except Exception as exc:
        problems.append(f"top-level violation: {exc}")
    if doc.get("protocol_sha256") != proto_sha:
        problems.append("protocol_sha256 mismatch")
    if doc.get("design_sha256") != design_sha:
        problems.append("design_sha256 mismatch")
    fc = doc.get("frozen_checks", {})
    if not (fc.get("frozen_all_ok") and fc.get("old_all_ok")):
        problems.append("frozen_checks not all ok")
    if int(fc.get("frozen_count", -1)) != int(fchecks["frozen_count"]):
        problems.append("frozen_count mismatch")
    if int(fc.get("old_readonly_count", -1)) != int(fchecks["old_readonly_count"]):
        problems.append("old_readonly_count mismatch")
    if not N.all_finite({k: v for k, v in doc.items() if k != "all_finite"}):
        problems.append("non-finite value in score")
    if doc.get("all_finite") is not True:
        problems.append("all_finite flag false")
    emit_ok, p = _recompute_emission(doc.get("emission", {}), proto)
    problems.extend(p)
    pred_ok, p = _recompute_predictive(doc.get("predictive_mixture", {}), proto)
    problems.extend(p)
    mom_ok, p = _recompute_moments(doc.get("stationary_moments", {}), proto)
    problems.extend(p)
    quad_ok = bool(pred_ok and mom_ok)
    gen_ok, p = _recompute_generative(doc.get("generative_moments", {}), proto)
    problems.extend(p)
    post_ok, p = _recompute_posterior(doc.get("posterior_grid", {}), proto)
    problems.extend(p)
    ora_ok, p = _recompute_oracle(doc.get("oracle", {}), proto)
    problems.extend(p)
    lap_ref = doc.get("laplace_reference", {})
    lap_doc = N.load_json(LAPLACE_SCORE_PATH)
    lap_val = N.load_json(LAPLACE_VALIDATION_PATH)
    if lap_ref.get("score_sha256") != N.sha_file(LAPLACE_SCORE_PATH):
        problems.append("laplace score sha mismatch")
    if lap_ref.get("validation_sha256") != N.sha_file(LAPLACE_VALIDATION_PATH):
        problems.append("laplace validation sha mismatch")
    if lap_ref.get("protocol_sha256") != proto_sha:
        problems.append("laplace protocol sha mismatch")
    if lap_ref.get("design_sha256") != design_sha:
        problems.append("laplace design sha mismatch")
    if not lap_val.get("all_checks_pass"):
        problems.append("laplace validation all_checks_pass false")
    for g in ("P1-LAPLACE-AD", "P1-UCLA-LOCATE", "P1-I3-DIAG"):
        if bool(lap_ref.get("gates", {}).get(g)) != bool(lap_doc.get("gates", {}).get(g)):
            problems.append(f"laplace gate {g} mismatch")
    expected_gates = {
        "P1-EMIT-REF": bool(emit_ok),
        "P1-QUAD-REF": bool(quad_ok),
        "P1-LAPLACE-AD": bool(lap_doc.get("gates", {}).get("P1-LAPLACE-AD", False)),
        "P1-UCLA-LOCATE": bool(lap_doc.get("gates", {}).get("P1-UCLA-LOCATE", False)),
        "P1-POSTERIOR-GRID": bool(post_ok),
        "P1-GEN-MOMENTS": bool(gen_ok),
        "P1-ORACLE": bool(ora_ok),
        "P1-I3-DIAG": bool(lap_doc.get("gates", {}).get("P1-I3-DIAG", False)),
    }
    expected_gates["P1-ALL"] = bool(all(expected_gates[g] for g in proto["gates"]["phase1"]))
    stored_gates = doc.get("gates", {})
    for g, v in expected_gates.items():
        if bool(stored_gates.get(g)) != bool(v):
            problems.append(f"gate {g} stored={stored_gates.get(g)} recomputed={v}")
    val = _top_common(proto_sha, design_sha, fchecks)
    val.update({
        "schema": N.SCHEMA + ".phase1.validation",
        "score_path": SCORE_PATH,
        "score_sha256": N.sha_file(SCORE_PATH),
        "recomputed_gates": expected_gates,
        "stored_gates": {k: bool(v) for k, v in stored_gates.items()},
        "problems": problems,
        "all_checks_pass": bool(len(problems) == 0),
    })
    val["all_finite"] = bool(N.all_finite(
        {k: v for k, v in val.items() if k != "all_finite"}))
    N.require_top_level(val)
    N.write_json(VALIDATION_PATH, val)
    print(f"[phase1] validation all_checks_pass={val['all_checks_pass']} "
          f"problems={len(problems)}", flush=True)
    return 0 if val["all_checks_pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "validate"])
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return run()
    return validate()


if __name__ == "__main__":
    sys.exit(main())
