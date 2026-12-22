"""Independent STCA v1 P1-NB synthetic oracle and Softplus-NB Laplace-EM.

All NB primitives, E-step, M-step, EM fitting, filtering, forecasting and
predictive metrics below are implemented from scratch for STCA v1. No old
p0defg/p0k/m6 Python helper is imported or called. Read-only source inspection
was used only to confirm mathematical semantics.

The E-step Hessian is the Fisher-scoring (expected) weight, not the exact
observed Hessian; this is labelled explicitly in every fit and filter result.
No silent Hessian jitter or floor is used: Cholesky failures raise, while the
explicit M-step prior floors (1e-6), initial floor (1e-8), spectral cap 0.995
and P1 recovery bounds are recorded.
"""

import hashlib
import math
import numpy as np
import torch
from scipy.linalg import cho_solve, solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import betainc, gammaln, logsumexp

from experiments.magi_hg_round import stca_v1_common as R

NB_GAMMA_CLIP = 1e7


def _sym(M):
    return 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)


def _sfe(M, floor):
    out, _ = R.sym_floor_explicit(M, floor)
    return out


def _softplus_np(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _softplus_deriv_np(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _softplus_torch(x):
    return torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))


def _nb_logpmf_torch(y, lam, r):
    return (torch.special.gammaln(y + r) - torch.special.gammaln(r)
            - torch.special.gammaln(y + 1.0) + r * torch.log(r)
            + y * torch.log(torch.clamp(lam, min=1e-300))
            - (r + y) * torch.log(r + lam))


def _rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def truth_and_data_stca(panel, protocol):
    nb = protocol["nb"]
    k = int(nb["k_dim"])
    n = int(nb["n_units"])
    Tt = int(nb["T_train"])
    Te = int(nb["T_eval"])
    dt = float(nb["dt"])
    r_true = np.asarray(nb["r_true"], dtype=np.float64)
    theta = float(nb["thetas"][panel])
    rho = float(nb["rho"])
    A = rho * _rotation(theta)
    Q = np.diag(np.asarray(nb["Q_diag"], dtype=np.float64))
    Pinf = _sym(solve_discrete_lyapunov(A, Q))
    Pinf = _sfe(Pinf, 1e-12)
    mu0 = np.zeros(k, dtype=np.float64)
    params_seed = R.stca_seed(nb["sim_seed_prefix"], panel, "params")
    rngp = np.random.default_rng(params_seed)
    C0 = rngp.normal(size=(n, k))
    scales = np.asarray(nb["C_scales"], dtype=np.float64)
    Cmat = C0 / np.maximum(np.linalg.norm(C0, axis=1, keepdims=True), 1e-12) * scales[:, None]
    target_means = np.asarray(nb["target_means"], dtype=np.float64)
    rate = target_means / dt
    b = np.log(np.expm1(np.maximum(rate, 1e-6)))
    true = {"A": A, "Q": Q, "Pinf": Pinf, "mu0": mu0, "V0": Pinf.copy(),
            "C": Cmat, "b": b, "r": r_true.copy(), "theta": theta, "rho": rho}

    def simulate(seed, T):
        rng = np.random.default_rng(seed)
        Lp = np.linalg.cholesky(Pinf)
        Lq = np.linalg.cholesky(Q)
        z = np.empty((T, k), dtype=np.float64)
        z[0] = Lp @ rng.standard_normal(k)
        for t in range(1, T):
            z[t] = A @ z[t - 1] + Lq @ rng.standard_normal(k)
        eta = z @ Cmat.T + b[None, :]
        g = _softplus_np(eta)
        lam = dt * g
        out = np.zeros((T, n), dtype=np.int64)
        gamma_clip = 0
        for u in range(n):
            rr = float(r_true[u])
            lu = lam[:, u]
            scale = np.where(lu > 0.0, lu / rr, 1.0)
            gdraw = rng.gamma(shape=rr, scale=scale)
            ldraw = np.where(lu > 0.0, np.minimum(gdraw, NB_GAMMA_CLIP), 0.0)
            gamma_clip += int(np.sum((lu > 0.0) & (gdraw > NB_GAMMA_CLIP)))
            out[:, u] = rng.poisson(ldraw)
        return out, z, lam, {"gamma_clip_count": gamma_clip}

    train_seed = R.stca_seed(nb["sim_seed_prefix"], panel, "train")
    eval_seed = R.stca_seed(nb["sim_seed_prefix"], panel, "eval")
    Y_train, z_train, lam_train, tinfo = simulate(train_seed, Tt)
    Y_eval, z_eval, lam_eval, einfo = simulate(eval_seed, Te)
    data_info = {
        "simulation_formula": "z0=L_Pinf@N(0,I); z_t=A@z_{t-1}+L_Q@N(0,I); eta=z@C.T+b; "
                              "lam=dt*softplus(eta); lam_draw~Gamma(shape=r, scale=lam/r) "
                              "clipped at 1e7; Y~Poisson(lam_draw); E3 softplus-NB",
        "gamma_clip_limit": NB_GAMMA_CLIP,
        "train_gamma_clip_count": int(tinfo["gamma_clip_count"]),
        "eval_gamma_clip_count": int(einfo["gamma_clip_count"]),
        "T_init_global": int(nb["T_init_global"]),
        "init_semantics": (
            "Independent STCA rule: moment/SVD initialization on first T_init_global=60 bins of "
            "Y_train (log1p rate PCA, ridge 1e-6, spectral cap 0.995, Q floor 1e-8, V0=1.1Q); "
            "softplus E3 intercepts solved by scalar bisection to match first-60-bin mean rates; "
            "r initialized by moment method on first 60 bins clipped to [0.1,100], then K0 freezes "
            "r and K1 updates r in the expected-complete GH M-step on full T_train=240."
        ),
        "train_sha256_raw_float64": R.B.raw_float64_sha(Y_train.astype(np.float64)),
        "eval_sha256_raw_float64": R.B.raw_float64_sha(Y_eval.astype(np.float64)),
        "train_counts_sha256": hashlib.sha256(
            np.ascontiguousarray(Y_train, dtype=np.int64).tobytes()).hexdigest(),
        "eval_counts_sha256": hashlib.sha256(
            np.ascontiguousarray(Y_eval, dtype=np.int64).tobytes()).hexdigest(),
        "params_seed": int(params_seed),
        "train_seed": int(train_seed),
        "eval_seed": int(eval_seed),
        "seed_rule": "stca_seed(prefix, panel, tag); prefix=protocol.nb.sim_seed_prefix",
    }
    return {"panel": panel, "true": true, "train": Y_train, "eval": Y_eval,
            "z_train": z_train, "z_eval": z_eval,
            "lam_train": lam_train, "lam_eval": lam_eval, "data_info": data_info}


def nb_logpmf(y, lam, r):
    y_a, lam_a, r_a = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64),
        np.maximum(np.asarray(lam, dtype=np.float64), 0.0),
        np.asarray(r, dtype=np.float64))
    positive = lam_a > 0.0
    log_lam = np.where(positive, np.log(np.where(positive, lam_a, 1.0)), 0.0)
    out = (gammaln(y_a + r_a) - gammaln(r_a) - gammaln(y_a + 1.0)
           + r_a * (np.log(r_a) - np.log(r_a + lam_a)) + y_a * (log_lam - np.log(r_a + lam_a)))
    out = np.where((~positive) & (y_a == 0.0), 0.0, out)
    out = np.where((~positive) & (y_a > 0.0), -np.inf, out)
    return out


def poisson_logpmf(y, lam):
    y_a, lam_a = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64),
        np.maximum(np.asarray(lam, dtype=np.float64), 0.0))
    positive = lam_a > 0.0
    out = y_a * np.where(positive, np.log(np.where(positive, lam_a, 1.0)), 0.0) - lam_a - gammaln(y_a + 1.0)
    out = np.where((~positive) & (y_a == 0.0), 0.0, out)
    out = np.where((~positive) & (y_a > 0.0), -np.inf, out)
    return out


def softplus_link(eta, lmax=500.0):
    del lmax
    x = np.asarray(eta, dtype=np.float64)
    g = _softplus_np(x)
    s = _softplus_deriv_np(x)
    l1 = np.where(x < -30.0, 1.0, s / np.maximum(g, 1e-300))
    return g, l1


def nb_emission_terms(Y, params, z, dt, lmax=500.0):
    Y = np.asarray(Y, dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    r = np.asarray(params["r"], dtype=np.float64)
    eta = z @ C.T + b[None, :]
    g, l1 = softplus_link(eta, lmax)
    lam = float(dt) * g
    logp = nb_logpmf(Y, lam, r[None, :])
    grad_eta = r[None, :] * (Y - lam) / (r[None, :] + lam) * l1
    weight = r[None, :] * lam / (r[None, :] + lam) * (l1 ** 2)
    return {"eta": eta, "g": g, "l1": l1, "lam": lam, "logp": logp,
            "grad_eta": grad_eta, "weight": weight}


def _checked_chol(M, what):
    Ms = _sym(M)
    try:
        L = np.linalg.cholesky(Ms)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"cholesky failed for {what}: {exc}") from exc
    logdet = float(2.0 * np.sum(np.log(np.diag(L))))
    return L, logdet


def _checked_inv(M, what):
    L, ld = _checked_chol(M, what)
    k = L.shape[0]
    inv = cho_solve((L, True), np.eye(k, dtype=np.float64), check_finite=True)
    return _sym(inv), ld


def _logjoint(Y, z, params, dt, lmax):
    Y = np.asarray(Y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = _sfe(params["Q"], 1e-12)
    V0 = _sfe(params["V0"], 1e-12)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    T = z.shape[0]
    Qinv, logdetQ = _checked_inv(Q, "Q")
    V0inv, logdetV0 = _checked_inv(V0, "V0")
    et = nb_emission_terms(Y, params, z, dt, lmax)
    ll = float(np.sum(et["logp"]))
    d0 = z[0] - mu0
    ll += -0.5 * float(d0 @ (V0inv @ d0)) - 0.5 * (logdetV0 + k * math.log(2.0 * math.pi))
    if T > 1:
        Rr = z[1:] - z[:-1] @ A.T
        ll += -0.5 * float(np.sum(Rr * (Rr @ Qinv))) - 0.5 * (T - 1) * (logdetQ + k * math.log(2.0 * math.pi))
    return float(ll)


def _block_factor(D, E):
    T, k, _ = D.shape
    E = E.reshape(max(T - 1, 0), k, k)
    chols = []
    invS = np.empty((T, k, k), dtype=np.float64)
    Ys = np.empty((max(T - 1, 0), k, k), dtype=np.float64)
    logdet = 0.0
    per = []
    for t in range(T):
        St = _sym(D[t])
        if t > 0:
            St = _sym(St - E[t - 1].T @ Ys[t - 1])
        L, ld = _checked_chol(St, f"block {t}")
        chols.append(L)
        logdet += ld
        per.append(ld)
        invS[t] = cho_solve((L, True), np.eye(k, dtype=np.float64), check_finite=True)
        if t < T - 1:
            Ys[t] = cho_solve((L, True), E[t], check_finite=True)
    return {"chols": chols, "invS": invS, "Ys": Ys, "logdet": float(logdet),
            "per_block_logdet": per}


def _block_solve(fac, E, rhs):
    T, k = rhs.shape
    E = E.reshape(max(T - 1, 0), k, k)
    y = np.empty((T, k), dtype=np.float64)
    y[0] = cho_solve((fac["chols"][0], True), rhs[0], check_finite=True)
    for t in range(1, T):
        y[t] = cho_solve((fac["chols"][t], True), rhs[t] - E[t - 1].T @ y[t - 1], check_finite=True)
    x = np.empty((T, k), dtype=np.float64)
    x[T - 1] = y[T - 1]
    for t in range(T - 2, -1, -1):
        x[t] = y[t] - fac["Ys"][t] @ x[t + 1]
    return x


def _block_cov(fac):
    invS = fac["invS"]
    Ys = fac["Ys"]
    T, k, _ = invS.shape
    Sig = np.empty((T, k, k), dtype=np.float64)
    cross = np.empty((max(T - 1, 0), k, k), dtype=np.float64)
    Sig[T - 1] = _sym(invS[T - 1])
    for t in range(T - 2, -1, -1):
        Sig[t] = _sym(invS[t] + Ys[t] @ Sig[t + 1] @ Ys[t].T)
        cross[t] = -Ys[t] @ Sig[t + 1]
    return Sig, cross


def _e_terms(Y, z, params, dt, lmax):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = _sfe(params["Q"], 1e-12)
    V0 = _sfe(params["V0"], 1e-12)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    k = A.shape[0]
    T = z.shape[0]
    Qinv, logdetQ = _checked_inv(Q, "Q")
    V0inv, logdetV0 = _checked_inv(V0, "V0")
    et = nb_emission_terms(Y, params, z, dt, lmax)
    grad_obs = et["grad_eta"] @ C
    w = np.maximum(et["weight"], 0.0)
    D = np.einsum("tu,ui,uj->tij", w, C, C, optimize=True)
    D = 0.5 * (D + np.swapaxes(D, 1, 2))
    ATQinvA = _sym(A.T @ Qinv @ A)
    Eblock = -A.T @ Qinv
    if T > 1:
        D[:-1] += ATQinvA[None]
        D[1:] += Qinv[None]
    D[0] += V0inv
    E = np.broadcast_to(Eblock, (max(T - 1, 0), k, k)).copy()
    grad = grad_obs.copy()
    grad[0] += -V0inv @ (z[0] - mu0)
    if T > 1:
        Rr = z[1:] - z[:-1] @ A.T
        RQ = Rr @ Qinv
        grad[:-1] += RQ @ A
        grad[1:] -= RQ
    logjoint = float(np.sum(et["logp"]))
    d0 = z[0] - mu0
    logjoint += -0.5 * float(d0 @ (V0inv @ d0)) - 0.5 * (logdetV0 + k * math.log(2.0 * math.pi))
    if T > 1:
        Rr = z[1:] - z[:-1] @ A.T
        logjoint += -0.5 * float(np.sum(Rr * (Rr @ Qinv))) - 0.5 * (T - 1) * (logdetQ + k * math.log(2.0 * math.pi))
    return {"grad": grad, "D": D, "E": E, "logjoint": float(logjoint)}


def fisher_scoring_e_step(Y, params, dt, max_newton=500, tol=1e-9,
                          lmax=500.0, z_init=None):
    Y = np.asarray(Y, dtype=np.float64)
    A = np.asarray(params["A"], dtype=np.float64)
    k = A.shape[0]
    T = Y.shape[0]
    z = np.zeros((T, k), dtype=np.float64) if z_init is None else np.array(z_init, dtype=np.float64, copy=True)
    conv = False
    nit = 0
    max_delta = None
    for nit in range(1, int(max_newton) + 1):
        terms = _e_terms(Y, z, params, dt, lmax)
        fac = _block_factor(terms["D"], terms["E"])
        delta = _block_solve(fac, terms["E"], terms["grad"])
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite E-step Newton delta")
        max_delta = float(np.max(np.abs(delta)))
        if max_delta < tol:
            z = z + delta
            conv = True
            break
        gd = float(np.sum(terms["grad"] * delta))
        step = 1.0
        accepted = False
        for _ in range(25):
            z_try = z + step * delta
            lj_try = _logjoint(Y, z_try, params, dt, lmax)
            if lj_try >= terms["logjoint"] + 1e-4 * step * gd or lj_try >= terms["logjoint"]:
                z = z_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            z = z + step * delta
        if float(np.max(np.abs(step * delta))) < tol:
            conv = True
            break
    terms = _e_terms(Y, z, params, dt, lmax)
    fac = _block_factor(terms["D"], terms["E"])
    delta_final = _block_solve(fac, terms["E"], terms["grad"])
    final_grad_inf = float(np.max(np.abs(terms["grad"])))
    final_delta_inf = float(np.max(np.abs(delta_final)))
    if final_delta_inf < tol:
        conv = True
    Sig, cross = _block_cov(fac)
    loglik = terms["logjoint"] - 0.5 * fac["logdet"] + 0.5 * T * k * math.log(2.0 * math.pi)
    min_eig = float(np.min(np.linalg.eigvalsh(Sig))) if np.isfinite(Sig).all() else -math.inf
    return {
        "mode": z, "Sigma": Sig, "cross": cross,
        "loglik": float(loglik), "logjoint": float(terms["logjoint"]),
        "logdet": float(fac["logdet"]),
        "newton_iters": int(nit), "newton_converged": bool(conv),
        "newton_max_delta": float(max_delta) if max_delta is not None else None,
        "final_grad_inf": final_grad_inf, "final_delta_inf": final_delta_inf,
        "min_sigma_eig": min_eig,
        "hessian_type": "fisher_scoring", "exact_observed_hessian": False,
        "logdet_per_block": fac["per_block_logdet"],
    }


def _expected_complete_emission(Y, mode, Sig, params, r_gh_order, dt, joint_r,
                                r_bounds, maxiter=80):
    Y = np.asarray(Y, dtype=np.float64)
    T, n = Y.shape
    k = mode.shape[1]
    C0 = np.asarray(params["C"], dtype=np.float64)
    b0 = np.asarray(params["b"], dtype=np.float64)
    r0 = np.asarray(params["r"], dtype=np.float64)
    z_np, w_np, _lw = R.gh_nodes(int(r_gh_order))
    dtype = torch.float64
    Y_t = torch.tensor(Y, dtype=dtype)
    m_t = torch.tensor(mode, dtype=dtype)
    Sig_t = torch.tensor(Sig, dtype=dtype)
    z_t = torch.tensor(z_np, dtype=dtype)
    w_t = torch.tensor(np.log(w_np), dtype=dtype)
    lo_r, hi_r = float(r_bounds[0]), float(r_bounds[1])
    lo_logr, hi_logr = math.log(lo_r), math.log(hi_r)

    def _emission_value(C_t, b_t, r_t):
        eta = m_t @ C_t.T + b_t[None, :]
        v = torch.einsum("ui,tij,uj->tu", C_t, Sig_t, C_t)
        sqrt_v = torch.sqrt(torch.clamp(torch.clamp(v, min=0.0), min=1e-30))
        eta_node = eta[:, :, None] + sqrt_v[:, :, None] * z_t[None, None, :]
        lam = float(dt) * _softplus_torch(eta_node)
        rr = r_t[None, :, None]
        lp = _nb_logpmf_torch(Y_t[:, :, None], lam, rr) + w_t[None, None, :]
        lse = torch.logsumexp(lp, dim=-1)
        return -torch.sum(lse)

    def _cb_fg(x, r_fixed):
        C_t = torch.tensor(x[:n * k].reshape(n, k), dtype=dtype, requires_grad=True)
        b_t = torch.tensor(x[n * k:], dtype=dtype, requires_grad=True)
        r_t = torch.tensor(r_fixed, dtype=dtype)
        val = _emission_value(C_t, b_t, r_t)
        val.backward()
        g = np.concatenate([
            C_t.grad.reshape(-1).detach().numpy(),
            b_t.grad.detach().numpy(),
        ])
        return float(val.detach().item()), g

    def _r_fg(x, C_fixed, b_fixed):
        logr_t = torch.tensor(x, dtype=dtype, requires_grad=True)
        r_t = torch.exp(logr_t)
        C_t = torch.tensor(C_fixed, dtype=dtype)
        b_t = torch.tensor(b_fixed, dtype=dtype)
        val = _emission_value(C_t, b_t, r_t)
        val.backward()
        return float(val.detach().item()), logr_t.grad.detach().numpy()

    r_new = np.clip(r0.copy(), lo_r, hi_r)
    r_bound_hits = 0
    r_clamped = 0
    r_optimizer = None
    if joint_r:
        x_r0 = np.log(r_new)
        res_r = minimize(_r_fg, x_r0, args=(C0, b0), jac=True, method="L-BFGS-B",
                         bounds=[(lo_logr, hi_logr)] * n,
                         options={"maxiter": int(maxiter), "ftol": 1e-14, "gtol": 1e-8,
                                  "maxls": 30, "maxcor": 20})
        x_r = np.asarray(res_r.x, dtype=np.float64)
        raw_r = np.exp(x_r)
        r_new = np.clip(raw_r, lo_r, hi_r)
        r_bound_hits = int(np.sum((x_r <= lo_logr + 1e-9) | (x_r >= hi_logr - 1e-9)))
        r_clamped = int(np.sum((raw_r < lo_r) | (raw_r > hi_r)) + r_bound_hits)
        r_optimizer = {
            "success": bool(res_r.success), "status": int(res_r.status),
            "message": str(res_r.message), "nit": int(getattr(res_r, "nit", -1)),
            "nfev": int(getattr(res_r, "nfev", -1)),
            "negative_expected_loglik": float(res_r.fun),
        }

    x_cb0 = np.concatenate([C0.reshape(-1), b0])
    cb_bounds = [(-30.0, 30.0)] * (n * k) + [(-80.0, 80.0)] * n
    res_cb = minimize(_cb_fg, x_cb0, args=(r_new,), jac=True, method="L-BFGS-B",
                      bounds=cb_bounds,
                      options={"maxiter": int(maxiter), "ftol": 1e-14, "gtol": 1e-8,
                               "maxls": 30, "maxcor": 20})
    x_cb = np.asarray(res_cb.x, dtype=np.float64)
    C_new = x_cb[:n * k].reshape(n, k)
    b_new = x_cb[n * k:]
    cb_success = bool(res_cb.success)
    r_success = True if r_optimizer is None else bool(r_optimizer["success"])
    return {
        "C": C_new, "b": b_new, "r": r_new,
        "optimizer_success": bool(cb_success and r_success),
        "optimizer_status": int(res_cb.status),
        "optimizer_message": str(res_cb.message),
        "optimizer_nit": int(getattr(res_cb, "nit", -1)),
        "optimizer_nfev": int(getattr(res_cb, "nfev", -1)),
        "negative_expected_loglik": float(res_cb.fun),
        "block_coordinate": True,
        "block_order": ["r", "C_b"] if joint_r else ["C_b"],
        "cb_optimizer": {
            "success": cb_success, "status": int(res_cb.status),
            "message": str(res_cb.message), "nit": int(getattr(res_cb, "nit", -1)),
            "nfev": int(getattr(res_cb, "nfev", -1)),
            "negative_expected_loglik": float(res_cb.fun),
        },
        "r_optimizer": r_optimizer,
        "c_bound_hits": int(np.sum(np.abs(C_new) >= 30.0 - 1e-7)),
        "b_bound_hits": int(np.sum(np.abs(b_new) >= 80.0 - 1e-7)),
        "b_optimizer_bounds": [-80.0, 80.0],
        "r_bound_hits": int(r_bound_hits),
        "r_clamped_count": int(r_clamped), "joint_r": bool(joint_r),
        "r_gh_order": int(r_gh_order),
        "mstep_method": "block-coordinate expected-complete NB loglik under fixed Laplace "
                        "Fisher-scoring posterior; GH quadrature; torch autograd + L-BFGS-B; "
                        "order r then C/b",
    }


def nb_mstep_expected_complete(Y, est, params, protocol, joint_r):
    nb = protocol["nb"]
    Y = np.asarray(Y, dtype=np.float64)
    m = np.asarray(est["mode"], dtype=np.float64)
    Sig = np.asarray(est["Sigma"], dtype=np.float64)
    cross = np.asarray(est["cross"], dtype=np.float64)
    T, n = Y.shape
    k = m.shape[1]
    ridge = 1e-6
    floor = 1e-6
    spectral_cap = 0.995
    Ezz = Sig + np.einsum("ti,tj->tij", m, m, optimize=True)
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    Exy = cross.sum(axis=0) + m[:-1].T @ m[1:]
    A_raw = np.linalg.solve(Sxx + ridge * np.eye(k), Exy).T
    svals = np.linalg.svd(A_raw, compute_uv=False)
    A_capped = False
    if float(np.max(svals)) > spectral_cap:
        U, s, Vt = np.linalg.svd(A_raw)
        A = (U * np.minimum(s, spectral_cap)) @ Vt
        A_capped = True
    else:
        A = A_raw
    Q_raw = (Syy - Exy.T @ A.T - A @ Exy + A @ Sxx @ A.T) / float(T - 1)
    Q = _sfe(Q_raw, floor)
    Q_floored = bool(np.min(np.linalg.eigvalsh(_sym(Q_raw))) < floor)
    mu0 = m[0].copy()
    V0_raw = _sym(Sig[0])
    V0 = _sfe(V0_raw, floor)
    V0_floored = bool(np.min(np.linalg.eigvalsh(V0_raw)) < floor)
    em = _expected_complete_emission(Y, m, Sig, params, int(nb["r_gh_order"]),
                                     float(nb["dt"]), joint_r,
                                     tuple(nb["r_bounds"]), maxiter=80)
    C_new = em["C"]
    b_new = em["b"]
    r_new = np.asarray(em["r"], dtype=np.float64)
    Ezz_mean = float(np.mean(np.trace(Sig, axis1=1, axis2=2)) + np.mean(np.sum(m * m, axis=1)))
    gauge_s = 1.0
    if np.isfinite(Ezz_mean) and Ezz_mean > 1e-12:
        gauge_s = float(math.sqrt(k / Ezz_mean))
        if gauge_s > 0.0 and np.isfinite(gauge_s):
            Q = _sfe(Q * (gauge_s ** 2), floor)
            V0 = _sfe(V0 * (gauge_s ** 2), floor)
            mu0 = mu0 * gauge_s
            C_new = C_new / gauge_s
        else:
            gauge_s = 1.0
    out = {"A": A, "Q": Q, "mu0": mu0, "V0": V0, "C": C_new, "b": b_new, "r": r_new}
    info = {
        "mstep_semantics": "closed-form expected-complete A/Q/V0/mu0 with ridge=1e-6, floor=1e-6, "
                           "spectral_cap=0.995, exact gauge normalization; C/b/(r) via expected-complete "
                           "NB emission under Fisher-scoring posterior with GH order r_gh_order",
        "A_raw_max_singular": float(np.max(svals)), "A_capped": A_capped,
        "Q_raw_min_eig": float(np.min(np.linalg.eigvalsh(_sym(Q_raw)))),
        "Q_floored": Q_floored, "V0_raw_min_eig": float(np.min(np.linalg.eigvalsh(V0_raw))),
        "V0_floored": V0_floored, "ridge": ridge, "floor": floor,
        "spectral_cap": spectral_cap, "gauge_s": gauge_s, "emission": em,
    }
    return {"params": out, "info": info}


def _interp(p0, p1, alpha):
    out = {}
    for key in ("A", "Q", "mu0", "V0", "C", "b", "r"):
        out[key] = (1.0 - alpha) * np.asarray(p0[key], dtype=np.float64) + \
                   alpha * np.asarray(p1[key], dtype=np.float64)
    out["Q"] = _sym(out["Q"])
    out["V0"] = _sym(out["V0"])
    return out


def _cap_spectral(M, cap):
    U, s, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    if float(np.max(s)) > cap:
        return (U * np.minimum(s, cap)) @ Vt, True
    return np.asarray(M, dtype=np.float64), False


def nb_init_stca(Y, protocol):
    nb = protocol["nb"]
    k = int(nb["k_dim"])
    dt = float(nb["dt"])
    T_init = int(nb["T_init_global"])
    Y_init = np.asarray(Y[:T_init], dtype=np.float64)
    T, n = Y_init.shape
    rates = Y_init / dt
    X = np.log1p(rates)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:k].T.copy()
    for j in range(k):
        idx = int(np.argmax(np.abs(V[:, j])))
        if V[idx, j] < 0.0:
            V[:, j] *= -1.0
    Z = Xc @ V
    Z0, Z1 = Z[:-1], Z[1:]
    ridge = 1e-6
    A_raw = np.linalg.solve(Z0.T @ Z0 + ridge * np.eye(k), Z0.T @ Z1).T
    A, capped = _cap_spectral(A_raw, 0.995)
    W = Z1 - Z0 @ A.T
    Q = _sfe((W.T @ W) / max(T - 1, 1) + 1e-8 * np.eye(k), 1e-8)
    mu0 = Z.mean(axis=0)
    V0 = _sfe(1.1 * Q, 1e-8)
    C = V.copy()
    eta_base = Z @ C.T
    mean_rate = Y_init.mean(axis=0) / dt
    b = np.empty(n, dtype=np.float64)
    b_match_err = np.empty(n, dtype=np.float64)
    for u in range(n):
        base = eta_base[:, u]
        lo, hi = -80.0, 80.0
        target = float(mean_rate[u])
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            val = float(np.mean(_softplus_np(mid + base)))
            if val < target:
                lo = mid
            else:
                hi = mid
        b[u] = 0.5 * (lo + hi)
        b_match_err[u] = abs(float(np.mean(_softplus_np(b[u] + base))) - target)
    mean = Y_init.mean(axis=0)
    var = Y_init.var(axis=0, ddof=0)
    denom = np.maximum(var - mean, 0.1 * mean + 1e-3)
    r = np.where(mean > 1e-6, mean * mean / denom, 1.0)
    r = np.clip(r, 0.1, 100.0)
    params = {"A": A, "Q": Q, "mu0": mu0, "V0": V0, "C": C, "b": b, "r": r}
    return {
        "params": params,
        "info": {
            "T_init_global": T_init, "fit_window": "Y_train[:T_init_global]",
            "log1p_pca_k": k, "ridge": ridge, "A_capped": capped,
            "Q_floor_min": 1e-8, "b_softplus_bisection_iters": 100,
            "b_softplus_bisection_bounds": [-80.0, 80.0],
            "b_mean_rate_max_abs_err": float(np.max(b_match_err)),
            "r_rule": "mean^2/max(var-mean,0.1*mean+1e-3) clipped [0.1,100]",
            "r_bounds_init_clip": [0.1, 100.0],
            "sqrt_r_init": [float(x) for x in np.sqrt(r)],
            "init_semantics": "first T_init_global=60 bins for moment initialization only; EM uses full T_train=240",
        },
    }


def fit_em_stca(Y, protocol, init_params, joint_r=False):
    nb = protocol["nb"]
    Y = np.asarray(Y, dtype=np.float64)
    params = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    init_snapshot = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    max_iter = int(nb["em_max_iter"])
    rel_tol = float(nb["em_rel_tol"])
    newton_max = int(nb["newton_max_iter"])
    newton_tol = float(nb["newton_tol"])
    lmax = float(nb["lmax"])
    dt = float(nb["dt"])
    r_lo, r_hi = float(nb["r_bounds"][0]), float(nb["r_bounds"][1])
    est0 = fisher_scoring_e_step(Y, params, dt, newton_max, newton_tol, lmax, None)
    F_initial = float(est0["loglik"])
    est = est0
    best_F = F_initial
    best_params = {key: np.array(val, copy=True) for key, val in params.items()}
    z_warm = est["mode"].copy()
    history = []
    accepted_conv = []
    all_conv = [bool(est0["newton_converged"])]
    r_update_count = 0
    r_updated = False
    converged = False
    accepted = False
    for it in range(1, max_iter + 1):
        F_cur = float(est["loglik"])
        z_warm = est["mode"]
        mres = nb_mstep_expected_complete(Y, est, params, protocol, joint_r)
        proposal = mres["params"]
        accepted = False
        finite_try = False
        alpha_used = 0.0
        F_try_full = None
        F_accept = F_cur
        new_params = params
        est_acc = est
        m_info = mres["info"]
        for ai in range(13):
            alpha = 1.0 / (2 ** ai)
            cand = proposal if ai == 0 else _interp(params, proposal, alpha)
            cand["A"], _ = _cap_spectral(cand["A"], 0.995)
            cand["Q"] = _sfe(cand["Q"], 1e-6)
            cand["V0"] = _sfe(cand["V0"], 1e-6)
            cand["r"] = np.clip(cand["r"], r_lo, r_hi)
            try:
                est_try = fisher_scoring_e_step(Y, cand, dt, newton_max, newton_tol, lmax, z_warm)
                all_conv.append(bool(est_try["newton_converged"]))
                F_try = float(est_try["loglik"])
            except Exception:
                F_try = -math.inf
                est_try = None
            if ai == 0:
                F_try_full = F_try if math.isfinite(F_try) else None
            if math.isfinite(F_try):
                finite_try = True
            if math.isfinite(F_try) and F_try >= F_cur:
                accepted = True
                alpha_used = alpha
                new_params = cand
                est_acc = est_try
                F_accept = F_try
                break
        rec = {
            "iter": int(it), "F_before": float(F_cur),
            "F_full_proposal": float(F_try_full) if F_try_full is not None else None,
            "proposal_delta": float(F_try_full - F_cur) if F_try_full is not None else None,
            "alpha": float(alpha_used), "accepted": bool(accepted),
            "F_accept": float(F_accept), "accepted_delta": float(F_accept - F_cur),
            "newton_converged": bool(est_acc.get("newton_converged")),
            "newton_iters": int(est_acc.get("newton_iters", 0)),
            "min_sigma_eig": float(est_acc.get("min_sigma_eig", float("nan"))),
            "mstep_info": {
                "A_capped": bool(m_info.get("A_capped")),
                "Q_floored": bool(m_info.get("Q_floored")),
                "V0_floored": bool(m_info.get("V0_floored")),
                "emission_optimizer_success": bool(m_info["emission"]["optimizer_success"]),
                "emission_optimizer_nit": int(m_info["emission"]["optimizer_nit"]),
            },
        }
        history.append(rec)
        if not accepted:
            if finite_try and F_try_full is not None:
                converged = True
            break
        accepted_conv.append(bool(est_acc["newton_converged"]))
        if joint_r and float(np.max(np.abs(new_params["r"] - params["r"]))) > 1e-10:
            r_update_count += 1
            r_updated = True
        params = new_params
        est = est_acc
        if F_accept > best_F:
            best_F = F_accept
            best_params = {key: np.array(val, copy=True) for key, val in params.items()}
        if F_accept - F_cur < rel_tol * max(1.0, abs(F_cur)) and F_accept >= F_cur:
            converged = True
            break
    conv_fraction = float(np.mean(accepted_conv)) if accepted_conv else float(est0["newton_converged"])
    all_frac = float(np.mean(all_conv)) if all_conv else 0.0
    r_final = np.asarray(best_params["r"], dtype=np.float64)
    return {
        "params": best_params, "final_params": params,
        "F_initial": float(F_initial), "F_final": float(best_F),
        "iterations": int(len(history)), "converged": bool(converged),
        "history": history, "F_initial_est": est0,
        "e_step_newton_converged_fraction": conv_fraction,
        "e_step_all_calls_newton_converged_fraction": all_frac,
        "e_step_final_newton_converged": bool(est["newton_converged"]),
        "e_step_final_newton_iters": int(est["newton_iters"]),
        "e_step_hessian_type": "fisher_scoring",
        "e_step_exact_observed_hessian": False,
        "r_updated": bool(r_updated), "r_update_count": int(r_update_count),
        "r_in_bounds": bool(np.all(r_final >= r_lo) and np.all(r_final <= r_hi)),
        "joint_r": bool(joint_r),
        "init_params_max_abs_diff": float(max(
            float(np.max(np.abs(np.asarray(init_snapshot[k]) - np.asarray(init_params[k]))))
            for k in init_snapshot)),
        "fit_returned_finite": bool(R.all_finite({k: np.asarray(v) for k, v in best_params.items()})),
        "solver_history_finite": bool(R.all_finite(history)),
        "mstep_semantics": "expected-complete GH M-step under Fisher-scoring posterior",
    }


def _filter_step(Y_row, m_prior, P_prior, params, dt, newton_max, newton_tol, lmax):
    k = np.asarray(params["A"], dtype=np.float64).shape[0]
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    r = np.asarray(params["r"], dtype=np.float64)
    P_prior = _sfe(P_prior, 1e-12)
    Pinv, _ = _checked_inv(P_prior, "P_prior")
    z = np.array(m_prior, dtype=np.float64, copy=True)

    def lj(zz):
        eta = C @ zz + b
        g, _ = softplus_link(eta, lmax)
        lam = dt * g
        lp = float(np.sum(nb_logpmf(Y_row, lam, r)))
        d = zz - m_prior
        return lp - 0.5 * float(d @ (Pinv @ d))

    f_cur = lj(z)
    conv = False
    nit = 0
    for nit in range(1, int(newton_max) + 1):
        eta = C @ z + b
        g, l1 = softplus_link(eta, lmax)
        lam = dt * g
        grad_eta = r * (Y_row - lam) / (r + lam) * l1
        w = np.maximum(r * lam / (r + lam) * (l1 ** 2), 0.0)
        H = _sym(Pinv + C.T @ (w[:, None] * C))
        grad = C.T @ grad_eta - Pinv @ (z - m_prior)
        L, _ = _checked_chol(H, "filter Hessian")
        delta = cho_solve((L, True), grad, check_finite=True)
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite filter Newton delta")
        if float(np.max(np.abs(delta))) < newton_tol:
            z = z + delta
            conv = True
            break
        gd = float(grad @ delta)
        step = 1.0
        accepted = False
        for _ in range(25):
            z_try = z + step * delta
            f_try = lj(z_try)
            if f_try >= f_cur + 1e-4 * step * gd or f_try >= f_cur:
                z = z_try
                f_cur = f_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            z = z + step * delta
            f_cur = lj(z)
        if float(np.max(np.abs(step * delta))) < newton_tol:
            conv = True
            break
    eta = C @ z + b
    g, l1 = softplus_link(eta, lmax)
    lam = dt * g
    w = np.maximum(r * lam / (r + lam) * (l1 ** 2), 0.0)
    H = _sym(Pinv + C.T @ (w[:, None] * C))
    L, _ = _checked_chol(H, "filter final Hessian")
    grad_final = C.T @ (r * (Y_row - lam) / (r + lam) * l1) - Pinv @ (z - m_prior)
    delta_final = cho_solve((L, True), grad_final, check_finite=True)
    if float(np.max(np.abs(delta_final))) < newton_tol:
        conv = True
    Sigma = cho_solve((L, True), np.eye(k), check_finite=True)
    return (z, _sym(Sigma), bool(conv), int(nit),
            float(np.min(np.linalg.eigvalsh(Sigma))),
            float(np.max(np.abs(delta_final))), float(f_cur))


def nb_filter_stca(Y, params, protocol, n_steps, arm="E3"):
    nb = protocol["nb"]
    Y = np.asarray(Y, dtype=np.float64)
    T = Y.shape[0]
    n_steps = min(int(n_steps), T)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = _sfe(params["Q"], 1e-12)
    V0 = _sfe(params["V0"], 1e-12)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    ms = np.empty((n_steps, k), dtype=np.float64)
    Ps = np.empty((n_steps, k, k), dtype=np.float64)
    conv_flags = []
    iters = []
    floor_count = 0
    min_eig = math.inf
    max_delta = 0.0
    ok = True
    err = None
    try:
        m_pred = mu0.copy()
        P_pred = V0.copy()
        for t in range(n_steps):
            if t > 0:
                m_pred = A @ ms[t - 1]
                P_pred = _sym(A @ Ps[t - 1] @ A.T + Q)
                if float(np.min(np.linalg.eigvalsh(P_pred))) < 1e-12:
                    floor_count += 1
                    P_pred = _sfe(P_pred, 1e-12)
            z, Sig, conv, nit, mineig, delta_inf, _ = _filter_step(
                Y[t], m_pred, P_pred, params, float(nb["dt"]),
                int(nb["newton_max_iter"]), float(nb["newton_tol"]), float(nb["lmax"]))
            ms[t] = z
            Ps[t] = Sig
            conv_flags.append(conv)
            iters.append(nit)
            min_eig = min(min_eig, mineig)
            max_delta = max(max_delta, delta_inf)
    except Exception as exc:
        ok = False
        err = str(exc)
    info = {
        "arm": arm, "n_steps": int(n_steps), "ok": bool(ok), "error": err,
        "newton_converged_fraction": float(np.mean(conv_flags)) if conv_flags else 0.0,
        "newton_all_converged": bool(all(conv_flags)) if conv_flags else False,
        "max_newton_iters": int(max(iters)) if iters else 0,
        "min_sigma_eig": float(min_eig) if math.isfinite(min_eig) else None,
        "final_max_delta_inf": float(max_delta),
        "predictive_floor_count": int(floor_count),
        "predictive_floor_value": 1e-12,
        "hessian_type": "fisher_scoring", "exact_observed_hessian": False,
        "newton_max_iter": int(nb["newton_max_iter"]),
        "newton_tol": float(nb["newton_tol"]), "lmax": float(nb["lmax"]),
    }
    if not ok:
        return {"ms": None, "Ps": None, "info": info}
    return {"ms": ms, "Ps": Ps, "info": info}


def nb_forecast_stca(ms, Ps, params, origins, horizon):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    O = len(origins)
    n = C.shape[0]
    eta = np.empty((O, int(horizon), n), dtype=np.float64)
    v = np.empty((O, int(horizon), n), dtype=np.float64)
    for oi, r0 in enumerate(origins):
        m = ms[int(r0) - 1].copy()
        P = _sym(Ps[int(r0) - 1].copy())
        for h in range(int(horizon)):
            m = A @ m
            P = _sym(A @ P @ A.T + Q)
            eta[oi, h] = C @ m + b
            v[oi, h] = np.maximum(np.einsum("ui,ij,uj->u", C, P, C), 0.0)
    return eta, v


def nb_mixture_predictive_stca(eta_pred, v_pred, obs, r_vec, order=64,
                               dt=0.25, lmax=500.0):
    eta_a = np.asarray(eta_pred, dtype=np.float64)
    v_a = np.broadcast_to(np.asarray(v_pred, dtype=np.float64), eta_a.shape)
    obs_a = np.asarray(obs, dtype=np.float64)
    r_a = np.asarray(r_vec, dtype=np.float64)
    z_nodes, w_nodes, _lw = R.gh_nodes(int(order))
    logw = np.log(w_nodes)
    eta_node = eta_a[..., None] + np.sqrt(np.maximum(v_a, 0.0))[..., None] * z_nodes
    g, _ = softplus_link(eta_node, lmax)
    lam = float(dt) * g
    rr = r_a.reshape((1,) * (eta_a.ndim - 1) + (len(r_a), 1))
    yy = obs_a[..., None]
    lp_node = nb_logpmf(yy, lam, rr)
    logpmf = logsumexp(lp_node + logw, axis=-1)
    pmf = np.exp(logpmf)
    mean = np.sum(lam * w_nodes, axis=-1)
    var = np.sum((lam + lam ** 2 / rr) * w_nodes, axis=-1)
    cdf_prev_node = np.where(yy > 0.0, betainc(rr, yy, lam / (lam + rr)), 0.0)
    cdf_prev = np.sum(cdf_prev_node * w_nodes, axis=-1)
    return {"logpmf": logpmf, "pmf": pmf, "nll": -logpmf,
            "mean": mean, "var": var, "cdf_prev": cdf_prev}


def nb_pit_stats_stca(eta_pred, v_pred, obs, r_vec, order, dt, lmax,
                      seed_prefix, seed_parts):
    eta_a = np.asarray(eta_pred, dtype=np.float64)
    v_a = np.broadcast_to(np.asarray(v_pred, dtype=np.float64), eta_a.shape)
    obs_a = np.asarray(obs, dtype=np.float64)
    r_a = np.asarray(r_vec, dtype=np.float64)
    O, H, n = eta_a.shape
    z_nodes, w_nodes, _lw = R.gh_nodes(int(order))
    eta_node = eta_a[..., None] + np.sqrt(np.maximum(v_a, 0.0))[..., None] * z_nodes
    g, _ = softplus_link(eta_node, lmax)
    lam = float(dt) * g
    rr = r_a[None, None, :, None]
    yy = obs_a[..., None]
    lp = nb_logpmf(yy, lam, rr)
    pmf = np.sum(np.exp(lp) * w_nodes, axis=-1)
    cdf_prev_node = np.where(yy > 0.0, betainc(rr, yy, lam / (lam + rr)), 0.0)
    cdf_prev = np.sum(cdf_prev_node * w_nodes, axis=-1)
    u = np.empty((O, H, n), dtype=np.float64)
    for oi in range(O):
        for hi in range(H):
            for ui in range(n):
                rng = np.random.default_rng(R.stca_seed(seed_prefix, *seed_parts, oi, hi + 1, ui))
                u[oi, hi, ui] = rng.random()
    pit_raw = cdf_prev + u * pmf
    pit = np.clip(pit_raw, 0.0, 1.0)
    flat = np.sort(pit.reshape(-1))
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N))) if N else None
    return {
        "pit_mean": float(np.mean(flat)), "pit_var": float(np.var(flat)),
        "pit_ks": ks, "pit_min": float(flat[0]), "pit_max": float(flat[-1]),
        "pit_clipped_count": int(np.sum((pit_raw < 0.0) | (pit_raw > 1.0))),
        "pit_raw_min": float(np.min(pit_raw)), "pit_raw_max": float(np.max(pit_raw)),
        "definition": "marginal GH-pmf CDF_prev + U*pmf with independent deterministic U "
                      "from stca_seed(seed_prefix, seed_parts..., origin_index, horizon, probe); "
                      "CDF_prev=E_GH[betainc(r,y,lam/(lam+r))] for y>0 else 0",
        "seed_prefix": seed_prefix,
    }


def nb_eval_params_stca(Y_eval, params, protocol, panel):
    nb = protocol["nb"]
    origins = [int(x) for x in nb["eval_origins"]]
    H = int(nb["eval_horizon"])
    dt = float(nb["dt"])
    lmax = float(nb["lmax"])
    filt = nb_filter_stca(Y_eval, params, protocol, n_steps=max(origins), arm="E3")
    if not filt["info"]["ok"]:
        return {"ok": False, "filter": filt["info"], "nll": None, "all_finite": False}
    ms, Ps = filt["ms"], filt["Ps"]
    eta_pred, v_pred = nb_forecast_stca(ms, Ps, params, origins, H)
    obs_future = np.stack([Y_eval[int(r0):int(r0) + H, :] for r0 in origins], axis=0)
    pred = nb_mixture_predictive_stca(eta_pred, v_pred, obs_future, params["r"],
                                      order=int(nb["T_eval_gh_order"]), dt=dt, lmax=lmax)
    nll = float(np.mean(pred["nll"]))
    mae = float(np.mean(np.abs(pred["mean"] - obs_future)))
    rel_mean = float(mae / max(float(np.mean(obs_future)), 1e-12))
    emp_var = np.var(obs_future, axis=0, ddof=1)
    pred_var_mean = np.mean(pred["var"], axis=0)
    var_err = float(np.mean(np.abs(pred_var_mean - emp_var)))
    var_rel = float(np.mean(np.abs(pred_var_mean - emp_var) / np.maximum(emp_var, 1e-12)))
    pit = nb_pit_stats_stca(eta_pred, v_pred, obs_future, params["r"],
                            order=int(nb["T_eval_gh_order"]), dt=dt, lmax=lmax,
                            seed_prefix="magi_hg.stca_v1.nb_pit|", seed_parts=(panel,))
    return {
        "ok": True, "nll": nll, "cond_mean_mae": mae,
        "cond_mean_rel_err": rel_mean, "cond_var_abs_err": var_err,
        "cond_var_rel_err": var_rel, "pit": pit,
        "filter_finite": True,
        "filter_newton_converged_fraction": float(filt["info"]["newton_converged_fraction"]),
        "filter_newton_all_converged": bool(filt["info"]["newton_all_converged"]),
        "filter_max_newton_iters": int(filt["info"]["max_newton_iters"]),
        "filter_info": filt["info"], "origins": origins, "horizon": H,
        "predictive_gh_order": int(nb["T_eval_gh_order"]),
        "pit_seed_prefix": "magi_hg.stca_v1.nb_pit|",
        "all_finite": bool(R.all_finite({
            "nll": nll, "mae": mae, "rel_mean": rel_mean, "var_err": var_err,
            "var_rel": var_rel, "eta": eta_pred, "v": v_pred,
            "mean": pred["mean"], "var": pred["var"], "logpmf": pred["logpmf"]})),
    }


def closure_cov_stca(params, h):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = _sfe(params["Q"], 1e-12)
    C = np.asarray(params["C"], dtype=np.float64)
    Pinf = _sym(solve_discrete_lyapunov(A, Q))
    Pinf = _sfe(Pinf, 1e-12)
    Ah = np.linalg.matrix_power(A, int(h))
    return C @ Ah @ Pinf @ C.T


def rankdata_stca(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    n = x.size
    i = 0
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman_stca(a, b):
    val, n, reason = R.pearson(rankdata_stca(a), rankdata_stca(b))
    if val is None:
        raise ValueError(f"spearman unavailable: {reason} (n={n})")
    return float(val)


def nb_arm_metrics_stca(arm_res, data, protocol):
    truth = data["true"]
    params = arm_res["params"]
    r_true = np.asarray(truth["r"], dtype=np.float64)
    r_hat = np.asarray(params["r"], dtype=np.float64)
    log_ratio = np.log(np.maximum(r_hat, 1e-300) / r_true)
    ratio = r_hat / r_true
    K0_true = closure_cov_stca(truth, 0)
    K0_hat = closure_cov_stca(params, 0)
    lag_err = {}
    for h in [1, 2, 4, 8]:
        lag_err[str(h)] = R.rel_frob(closure_cov_stca(params, h), closure_cov_stca(truth, h))
    ev = nb_eval_params_stca(data["eval"], params, protocol, data["panel"])
    r_pearson_val, r_pearson_n, r_pearson_reason = R.pearson(r_hat, r_true)
    return {
        "r_hat": [float(x) for x in r_hat],
        "r_true": [float(x) for x in r_true],
        "r_ratio": [float(x) for x in ratio],
        "r_mean_abs_log_err": float(np.mean(np.abs(log_ratio))),
        "r_max_abs_log_err": float(np.max(np.abs(log_ratio))),
        "r_relative_abs_error": [float(abs(x - 1.0)) for x in ratio],
        "r_mean_relative_abs_error": float(np.mean(np.abs(ratio - 1.0))),
        "r_max_relative_abs_error": float(np.max(np.abs(ratio - 1.0))),
        "r_pearson": float(r_pearson_val) if r_pearson_val is not None else None,
        "r_pearson_valid_n": int(r_pearson_n),
        "r_pearson_reason": r_pearson_reason,
        "r_spearman": float(spearman_stca(r_hat, r_true)),
        "r_ranking_monotone_match": bool(np.array_equal(np.argsort(r_hat), np.argsort(r_true))),
        "cov0_obs_frobenius_rel_err": float(R.rel_frob(K0_hat, K0_true)),
        "lag_cov_frobenius_rel_err": lag_err,
        "lag_cov_mean_frobenius_rel_err": float(np.mean(list(lag_err.values()))),
        "eval_nll": float(ev["nll"]) if ev.get("nll") is not None else None,
        "eval": ev,
        "F_final": float(arm_res["F_final"]),
        "F_initial": float(arm_res["F_initial"]),
        "iterations": int(arm_res["iterations"]),
        "converged": bool(arm_res["converged"]),
        "e_step_newton_converged_fraction": float(arm_res["e_step_newton_converged_fraction"]),
        "e_step_final_newton_converged": bool(arm_res["e_step_final_newton_converged"]),
        "r_updated": bool(arm_res["r_updated"]),
        "r_update_count": int(arm_res["r_update_count"]),
        "r_in_bounds": bool(arm_res["r_in_bounds"]),
        "fit_returned_finite": bool(arm_res["fit_returned_finite"]),
        "solver_history_finite": bool(arm_res["solver_history_finite"]),
        "joint_r": bool(arm_res["joint_r"]),
        "e_step_hessian_type": arm_res["e_step_hessian_type"],
        "e_step_exact_observed_hessian": arm_res["e_step_exact_observed_hessian"],
        "mstep_semantics": arm_res["mstep_semantics"],
        "history_summary": [
            {k: h[k] for k in ("iter", "F_before", "alpha", "accepted", "F_accept",
                               "newton_converged", "newton_iters")}
            for h in arm_res["history"]
        ],
    }


def run_nb_stca(protocol, quick=False):
    nb = protocol["nb"]
    out = {"panels": {}, "config": {
        "panels": list(nb["panels"]), "model": nb["model"],
        "e_step_hessian": "fisher_scoring",
        "e_step_exact_observed_hessian": False,
        "mstep": "expected-complete GH under Fisher-scoring posterior",
        "newton_max_iter": int(nb["newton_max_iter"]),
        "newton_tol": float(nb["newton_tol"]),
        "em_max_iter": int(nb["em_max_iter"]), "em_rel_tol": float(nb["em_rel_tol"]),
        "r_bounds": list(nb["r_bounds"]), "r_gh_order": int(nb["r_gh_order"]),
        "T_eval_gh_order": int(nb["T_eval_gh_order"]),
        "T_init_global": int(nb["T_init_global"]),
        "init_semantics": "first T_init_global=60 bins for moment/SVD/softplus-intercept/r init; EM full T_train=240",
        "recovery_gates": dict(nb["recovery_gates"]),
    }, "all_finite": True}
    for panel in nb["panels"]:
        data = truth_and_data_stca(panel, protocol)
        init = nb_init_stca(data["train"], protocol)
        Y_train = data["train"]
        if quick:
            Y_use = Y_train[:60]
            init_use = {**init, "params": {k: np.array(v) for k, v in init["params"].items()}}
        else:
            Y_use = Y_train
            init_use = init
        k0_res = fit_em_stca(Y_use, protocol, init_use["params"], joint_r=False)
        k1_res = fit_em_stca(Y_use, protocol, init_use["params"], joint_r=True)
        k0_met = nb_arm_metrics_stca(k0_res, data, protocol)
        k1_met = nb_arm_metrics_stca(k1_res, data, protocol)
        k0_met["k0_frozen_r_stayed"] = bool(np.allclose(
            k0_met["r_hat"], np.asarray(init_use["params"]["r"], dtype=np.float64),
            rtol=0.0, atol=1e-12))
        gates_cfg = nb["recovery_gates"]
        rec = {
            "r_error_rel_reduction": float(
                (k0_met["r_mean_abs_log_err"] - k1_met["r_mean_abs_log_err"])
                / max(k0_met["r_mean_abs_log_err"], 1e-12)),
            "F_non_decreasing_K0": bool(k0_met["F_final"] - k0_met["F_initial"] >= float(gates_cfg["F_final_minus_initial_min"])),
            "F_non_decreasing_K1": bool(k1_met["F_final"] - k1_met["F_initial"] >= float(gates_cfg["F_final_minus_initial_min"])),
            "cov0_K1_not_worse": bool(
                k1_met["cov0_obs_frobenius_rel_err"]
                <= (1.0 + float(gates_cfg["cov0_frobenius_allow_increase"])) * k0_met["cov0_obs_frobenius_rel_err"]),
            "e_step_converged_K0": bool(
                k0_met["e_step_newton_converged_fraction"] >= float(gates_cfg["e_step_converged_fraction_min"])),
            "e_step_converged_K1": bool(
                k1_met["e_step_newton_converged_fraction"] >= float(gates_cfg["e_step_converged_fraction_min"])),
            "eval_nll_K1_not_worse": bool(
                k1_met["eval_nll"] <= (1.0 + float(gates_cfg["eval_nll_allow_increase"])) * k0_met["eval_nll"]),
            "lag_cov_K1_not_worse": bool(
                k1_met["lag_cov_mean_frobenius_rel_err"]
                <= (1.0 + float(gates_cfg["lag_cov_mean_frobenius_allow_increase"]))
                * k0_met["lag_cov_mean_frobenius_rel_err"]),
        }
        rec["joint_r_error_rel_reduction_pass"] = bool(
            rec["r_error_rel_reduction"] >= float(gates_cfg["joint_r_error_rel_reduction_min"]))
        out["panels"][panel] = {
            "panel": panel, "data_info": data["data_info"],
            "true_params": {
                "A": data["true"]["A"].tolist(), "Q": data["true"]["Q"].tolist(),
                "Pinf": data["true"]["Pinf"].tolist(), "mu0": data["true"]["mu0"].tolist(),
                "V0": data["true"]["V0"].tolist(), "C": data["true"]["C"].tolist(),
                "b": data["true"]["b"].tolist(), "r": data["true"]["r"].tolist(),
                "theta": float(data["true"]["theta"]), "rho": float(data["true"]["rho"]),
            },
            "init_info": init["info"],
            "init_params": {k: np.asarray(v).tolist() for k, v in init_use["params"].items()},
            "arms": {
                "K0_frozen": {"metrics": k0_met,
                              "fit_meta": {k: k0_res[k] for k in (
                                  "F_initial", "F_final", "iterations", "converged",
                                  "e_step_newton_converged_fraction",
                                  "e_step_all_calls_newton_converged_fraction",
                                  "e_step_final_newton_converged", "e_step_final_newton_iters",
                                  "e_step_hessian_type", "e_step_exact_observed_hessian",
                                  "r_updated", "r_update_count", "r_in_bounds",
                                  "fit_returned_finite", "solver_history_finite",
                                  "mstep_semantics")}},
                "K1_joint": {"metrics": k1_met,
                             "fit_meta": {k: k1_res[k] for k in (
                                 "F_initial", "F_final", "iterations", "converged",
                                 "e_step_newton_converged_fraction",
                                 "e_step_all_calls_newton_converged_fraction",
                                 "e_step_final_newton_converged", "e_step_final_newton_iters",
                                 "e_step_hessian_type", "e_step_exact_observed_hessian",
                                 "r_updated", "r_update_count", "r_in_bounds",
                                 "fit_returned_finite", "solver_history_finite",
                                 "mstep_semantics")}},
            },
            "recovery_checks": rec,
            "quick_truncated_train_bins": 60 if quick else None,
            "all_finite": bool(R.all_finite({
                "k0": k0_met, "k1": k1_met, "init": init_use["params"]})),
        }
        out["all_finite"] = bool(out["all_finite"] and out["panels"][panel]["all_finite"])
    out["completion"] = {
        "panels_complete": bool(all(p in out["panels"] for p in nb["panels"])),
        "all_panels_finite": bool(out["all_finite"]),
        "truth_and_data_recorded": bool(all(
            out["panels"][p]["data_info"].get("train_counts_sha256") for p in nb["panels"])),
        "em_and_eval_complete": bool(all(
            out["panels"][p]["arms"][arm]["metrics"].get("eval_nll") is not None
            for p in nb["panels"] for arm in ("K0_frozen", "K1_joint"))),
    }
    return out
