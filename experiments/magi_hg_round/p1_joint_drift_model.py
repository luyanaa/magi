"""Joint shared-PLDS + independent-drift Poisson-lognormal Laplace-EM core.

New P1 identifiability model (does not modify or reuse archived P1 joint
stochastic realization scores).  All fitting is performed on the frozen fit
window only.  Numerical conventions follow the frozen P1 Laplace E-step:
block tridiagonal precision with upper block E[t], lower block E[t].T; all
observations use eta clipped to +/-40 before exp.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cho_solve, solve_banded, solve_discrete_lyapunov
from scipy.special import gammaln

ETA_CLIP = 40.0


def sym(M):
    return 0.5 * (M + M.T)


def sym_floor(M, floor):
    M = sym(np.asarray(M, dtype=np.float64))
    w, V = np.linalg.eigh(M)
    w = np.maximum(w, floor)
    return (V * w) @ V.T


def cap_spectral(A, cap):
    if cap is None or cap <= 0:
        return A
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if rho > cap:
        A = A * (cap / rho)
    return A


def block_factor(D, E, need_inv=False):
    T, k, _ = D.shape
    Ls = np.empty((T, k, k))
    Ys = np.empty((max(T - 1, 0), k, k))
    invS = np.empty((T, k, k)) if need_inv else None
    logdet = 0.0
    eye = np.eye(k)
    for t in range(T):
        if t == 0:
            S = np.array(D[0], copy=True)
        else:
            S = D[t] - E[t - 1].T @ Ys[t - 1]
        S = 0.5 * (S + S.T)
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            S = sym_floor(S, 1e-10)
            L = np.linalg.cholesky(S)
        Ls[t] = L
        logdet += float(2.0 * np.log(np.diag(L)).sum())
        if need_inv:
            invS[t] = sym(cho_solve((L, True), eye, check_finite=False))
        if t < T - 1:
            Ys[t] = cho_solve((L, True), E[t], check_finite=False)
    return Ls, Ys, invS, logdet


def block_solve(Ls, Ys, E, rhs):
    T, k = rhs.shape
    rp = np.empty((T, k))
    rp[0] = cho_solve((Ls[0], True), rhs[0], check_finite=False)
    for t in range(1, T):
        b = rhs[t] - E[t - 1].T @ rp[t - 1]
        rp[t] = cho_solve((Ls[t], True), b, check_finite=False)
    x = np.empty((T, k))
    x[T - 1] = rp[T - 1]
    for t in range(T - 2, -1, -1):
        x[t] = rp[t] - Ys[t] @ x[t + 1]
    return x


def block_cov(invS, Ys):
    T, k, _ = invS.shape
    Sig = np.empty((T, k, k))
    cross = np.empty((max(T - 1, 0), k, k))
    Sig[T - 1] = sym(invS[T - 1])
    for t in range(T - 2, -1, -1):
        Sig[t] = sym(invS[t] + Ys[t] @ Sig[t + 1] @ Ys[t].T)
        cross[t] = -Ys[t] @ Sig[t + 1]
    return Sig, cross


def make_ctx(Y, params, dt):
    T, n = Y.shape
    A = np.asarray(params["A"], dtype=np.float64)
    k = A.shape[0]
    Q = sym_floor(params["Q"], 1e-12)
    V0 = sym_floor(params["V0"], 1e-12)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    phi = np.asarray(params["phi"], dtype=np.float64)
    sigma2 = np.maximum(np.asarray(params["sigma2"], dtype=np.float64), 1e-12)
    v0 = np.maximum(np.asarray(params["v0"], dtype=np.float64), 1e-12)
    K = k + n
    F = np.zeros((K, K))
    F[:k, :k] = A
    F[k:, k:] = np.diag(phi)
    Qx = np.zeros((K, K))
    Qx[:k, :k] = Q
    Qx[k:, k:] = np.diag(sigma2)
    V0x = np.zeros((K, K))
    V0x[:k, :k] = V0
    V0x[k:, k:] = np.diag(v0)
    m0x = np.zeros(K)
    m0x[:k] = mu0
    Qxinv = np.linalg.inv(Qx)
    V0xinv = np.linalg.inv(V0x)
    M = np.zeros((n, K))
    M[:, :k] = C
    M[:, k:] = np.eye(n)
    logdetQ = float(np.linalg.slogdet(Q)[1])
    logdetV0 = float(np.linalg.slogdet(V0)[1])
    logdetQx = float(np.sum(np.log(sigma2)))
    logdetV0x = float(np.sum(np.log(v0)))
    return dict(
        T=T, n=n, k=k, K=K, A=A, Q=Q, V0=V0, mu0=mu0, C=C, b=b,
        phi=phi, sigma2=sigma2, v0=v0, F=F, Qx=Qx, V0x=V0x,
        m0x=m0x, Qxinv=Qxinv, V0xinv=V0xinv, M=M, dt=float(dt),
        log_dt=float(np.log(dt)), gammaln_y1=float(gammaln(Y + 1.0).sum()),
        logdetQ=logdetQ, logdetV0=logdetV0,
        logdetQx=logdetQx, logdetV0x=logdetV0x,
        FTQinv=F.T @ Qxinv, FTQinvF=sym(F.T @ Qxinv @ F),
    )


def log_joint(Y, X, ctx):
    T, k, K = Y.shape[0], ctx["k"], ctx["K"]
    dt = ctx["dt"]
    M, b = ctx["M"], ctx["b"]
    eta = b[None, :] + X @ M.T
    eta_c = np.clip(eta, -ETA_CLIP, ETA_CLIP)
    mu = dt * np.exp(eta_c)
    obs = float(np.sum(Y * (eta_c + ctx["log_dt"]) - mu) - ctx["gammaln_y1"])
    dz = X[:, :k]
    Qinv = np.linalg.inv(ctx["Q"])
    V0inv = np.linalg.inv(ctx["V0"])
    diff0 = dz[0] - ctx["mu0"]
    lp = -0.5 * (k * math.log(2.0 * math.pi) + ctx["logdetV0"] + float(diff0 @ V0inv @ diff0))
    if T > 1:
        Rz = dz[1:] - dz[:-1] @ ctx["A"].T
        lp += -0.5 * (
            (T - 1) * (k * math.log(2.0 * math.pi) + ctx["logdetQ"])
            + float(np.sum((Rz @ Qinv) * Rz))
        )
    du = X[:, k:]
    lp += -0.5 * float(np.sum(math.log(2.0 * math.pi) + np.log(ctx["v0"]) + du[0] ** 2 / ctx["v0"]))
    if T > 1:
        Rd = du[1:] - du[:-1] * ctx["phi"][None, :]
        lp += -0.5 * (
            (T - 1) * (ctx["n"] * math.log(2.0 * math.pi) + float(np.sum(np.log(ctx["sigma2"]))))
            + float(np.sum(Rd ** 2 / ctx["sigma2"][None, :]))
        )
    return float(obs + lp)


def grad_hess(Y, X, ctx):
    T, k, K = Y.shape[0], ctx["k"], ctx["K"]
    dt = ctx["dt"]
    M, b = ctx["M"], ctx["b"]
    eta = b[None, :] + X @ M.T
    eta_c = np.clip(eta, -ETA_CLIP, ETA_CLIP)
    mu = dt * np.exp(eta_c)
    r = Y - mu
    grad = r @ M
    D = np.einsum("tu,ui,uj->tij", mu, M, M, optimize=True)
    grad[0] += -ctx["V0xinv"] @ (X[0] - ctx["m0x"])
    if T > 1:
        R = X[1:] - X[:-1] @ ctx["F"].T
        RQ = R @ ctx["Qxinv"]
        grad[:-1] += RQ @ ctx["F"]
        grad[1:] -= RQ
        D[:-1] += ctx["FTQinvF"][None]
        D[1:] += ctx["Qxinv"][None]
    D[0] += ctx["V0xinv"]
    E = np.broadcast_to(-ctx["FTQinv"], (max(T - 1, 0), K, K))
    return grad, D, E


def laplace_estep(Y, params, dt, x_init=None, max_newton=50, tol=1e-8):
    ctx = make_ctx(Y, params, dt)
    T, K = Y.shape[0], ctx["K"]
    X = np.zeros((T, K)) if x_init is None else np.asarray(x_init, dtype=np.float64).copy()
    f_cur = log_joint(Y, X, ctx)
    conv = False
    nit = 0
    for nit in range(1, max_newton + 1):
        grad, D, E = grad_hess(Y, X, ctx)
        Ls, Ys, _, _ = block_factor(D, E, need_inv=False)
        delta = block_solve(Ls, Ys, E, grad)
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite Newton delta")
        if float(np.max(np.abs(delta))) < tol:
            conv = True
            break
        gd = float(np.sum(grad * delta))
        step = 1.0
        accepted = False
        for _ in range(25):
            if np.max(np.abs(step * delta)) < tol:
                accepted = True
                X = X + step * delta
                f_cur = log_joint(Y, X, ctx)
                conv = True
                break
            Xt = X + step * delta
            ft = log_joint(Y, Xt, ctx)
            if ft >= f_cur + 1e-4 * step * gd or ft >= f_cur:
                X = Xt
                f_cur = ft
                accepted = True
                break
            step *= 0.5
        if not accepted:
            X = X + step * delta
            f_cur = log_joint(Y, X, ctx)
        if conv:
            break
    grad, D, E = grad_hess(Y, X, ctx)
    Ls, Ys, invS, logdet = block_factor(D, E, need_inv=True)
    Sig, cross = block_cov(invS, Ys)
    lj = log_joint(Y, X, ctx)
    ll = lj - 0.5 * logdet + 0.5 * T * K * math.log(2.0 * math.pi)
    return dict(
        X=X, Sigma=Sig, cross=cross, loglik=float(ll), logjoint=float(lj),
        logdet=float(logdet), newton_iters=nit, newton_converged=conv,
    )


def update_emission(Y, X, Sigma, C_old, b_old, dt, k, inner=15, tol=1e-7):
    T, n = Y.shape
    mz = X[:, :k]
    mu_u = X[:, k:]
    Szz = Sigma[:, :k, :k]
    Szu_i = np.transpose(Sigma[:, :k, k:], (0, 2, 1))
    Suu_diag = np.diagonal(Sigma[:, k:, k:], axis1=1, axis2=2)
    C = C_old.copy()
    b = b_old.copy()

    def obj(Cc, bb):
        eta_lin = mz @ Cc.T + bb[None, :] + mu_u
        SzzC = np.einsum("tij,uj->tui", Szz, Cc, optimize=True)
        var_c = (
            np.einsum("ui,tui->tu", Cc, SzzC, optimize=True)
            + 2.0 * np.einsum("ui,tui->tu", Cc, Szu_i, optimize=True)
            + Suu_diag
        )
        quad = 0.5 * np.maximum(var_c, 0.0)
        eta = np.clip(eta_lin + quad, -ETA_CLIP, ETA_CLIP)
        mu = dt * np.exp(eta)
        return np.sum(Y * eta_lin - mu, axis=0)

    L_cur = obj(C, b)
    for _ in range(inner):
        SzzC = np.einsum("tij,uj->tui", Szz, C, optimize=True)
        var_c = (
            np.einsum("ui,tui->tu", C, SzzC, optimize=True)
            + 2.0 * np.einsum("ui,tui->tu", C, Szu_i, optimize=True)
            + Suu_diag
        )
        quad = 0.5 * np.maximum(var_c, 0.0)
        eta_lin = mz @ C.T + b[None, :] + mu_u
        eta = np.clip(eta_lin + quad, -ETA_CLIP, ETA_CLIP)
        mu = dt * np.exp(eta)
        x_c = mz[:, None, :] + SzzC + Szu_i
        grad_c = np.einsum("tu,tj->uj", Y, mz, optimize=True) - np.einsum("tu,tuj->uj", mu, x_c, optimize=True)
        grad_b = np.sum(Y - mu, axis=0)
        grad = np.concatenate([grad_c, grad_b[:, None]], axis=1)
        P_cc = np.einsum("tu,tui,tuj->uij", mu, x_c, x_c, optimize=True) + np.einsum("tu,tij->uij", mu, Szz, optimize=True)
        P_cb = np.einsum("tu,tui->ui", mu, x_c, optimize=True)
        P = np.empty((n, k + 1, k + 1))
        P[:, :k, :k] = P_cc
        P[:, :k, k] = P_cb
        P[:, k, :k] = P_cb
        P[:, k, k] = np.sum(mu, axis=0)
        delta = np.empty_like(grad)
        for u in range(n):
            try:
                delta[u] = np.linalg.solve(P[u] + 1e-10 * np.eye(k + 1), grad[u])
            except np.linalg.LinAlgError:
                delta[u] = np.linalg.lstsq(P[u] + 1e-10 * np.eye(k + 1), grad[u], rcond=None)[0]
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite emission delta")
        step = np.ones(n)
        for _ in range(20):
            Cc = C + step[:, None] * delta[:, :k]
            bb = b + step * delta[:, k]
            L_try = obj(Cc, bb)
            bad = L_try < L_cur - 1e-10 * np.maximum(1.0, np.abs(L_cur))
            if not np.any(bad):
                break
            step[bad] *= 0.5
        C = C + step[:, None] * delta[:, :k]
        b = b + step * delta[:, k]
        L_cur = obj(C, b)
        if np.max(np.abs(step[:, None] * delta)) < tol:
            break
    return C, b


def m_step(Y, est, params, dt, cfg):
    T, n = Y.shape
    k = params["A"].shape[0]
    X = est["X"]
    Sig = est["Sigma"]
    cross = est["cross"]
    ridge = float(cfg["ridge"])
    floor = max(ridge, 1e-8)
    mz = X[:, :k]
    Szz = Sig[:, :k, :k]
    Ezz = Szz + np.einsum("ti,tj->tij", mz, mz, optimize=True)
    Sxx = Ezz[:-1].sum(0)
    Syy = Ezz[1:].sum(0)
    cross_z = cross[:, :k, :k]
    E_xy = cross_z.sum(0) + mz[:-1].T @ mz[1:]
    Syx = E_xy.T
    A = np.linalg.solve(Sxx + ridge * np.eye(k), Syx.T).T
    A = cap_spectral(A, cfg["spectral_cap"])
    Q_raw = (Syy - Syx @ A.T - A @ Syx.T + A @ Sxx @ A.T) / float(T - 1)
    Q = sym_floor(Q_raw, floor)
    mu0 = mz[0].copy()
    V0 = sym_floor(Szz[0], floor)
    mu_u = X[:, k:]
    Suu = np.diagonal(Sig[:, k:, k:], axis1=1, axis2=2)
    cross_u = np.diagonal(cross[:, k:, k:], axis1=1, axis2=2)
    E_prev = np.sum(Suu[:-1] + mu_u[:-1] ** 2, axis=0)
    E_next = np.sum(Suu[1:] + mu_u[1:] ** 2, axis=0)
    E_cross = np.sum(cross_u + mu_u[:-1] * mu_u[1:], axis=0)
    phi = np.where(E_prev > 1e-12, E_cross / np.maximum(E_prev, 1e-12), 0.0)
    phi = np.clip(phi, 0.0, float(cfg["phi_max"]))
    sig_raw = (E_next - 2.0 * phi * E_cross + phi ** 2 * E_prev) / float(T - 1)
    sigma2 = np.maximum(sig_raw, float(cfg["sigma2_floor"]))
    v0 = np.maximum(Suu[0] + mu_u[0] ** 2, float(cfg["v0_floor"]))
    C, b = update_emission(
        Y, X, Sig, params["C"], params["b"], dt, k,
        inner=int(cfg["m_inner"]), tol=float(cfg["m_tol"]),
    )
    newp = dict(A=A, Q=Q, mu0=mu0, V0=V0, C=C, b=b, phi=phi, sigma2=sigma2, v0=v0)
    Ezz_mean = float(np.mean(np.trace(Szz, axis1=1, axis2=2) + np.sum(mz * mz, axis=1)))
    if np.isfinite(Ezz_mean) and Ezz_mean > 1e-12:
        s = float(np.sqrt(k / Ezz_mean))
        if s > 0 and np.isfinite(s):
            newp["Q"] = sym_floor(newp["Q"] * s * s, floor)
            newp["V0"] = sym_floor(newp["V0"] * s * s, floor)
            newp["mu0"] = newp["mu0"] * s
            newp["C"] = newp["C"] / s
    return newp


def copy_params(p):
    return {k: (np.asarray(v, dtype=float).copy() if not np.isscalar(v) else float(v)) for k, v in p.items()}


def blend(old, new, alpha):
    return {k: (1.0 - alpha) * old[k] + alpha * new[k] for k in old}


def fit_unit_null(y, dt, cfg, init=None, iters=60, offset=None):
    y = np.asarray(y, float)
    T = len(y)
    off = np.zeros(T) if offset is None else np.asarray(offset, float)
    if init is None:
        b = 0.0 if offset is not None else float(np.log(max(y.mean(), 1e-6) / dt))
        u = np.zeros(T)
        r = np.log((y + 0.5) / dt) - off - b
        r = r - r.mean()
        var = float(np.mean(r * r))
        phi = float(np.clip(np.mean(r[1:] * r[:-1]) / max(var, 1e-8), 0.05, 0.95))
        sig2 = float(np.clip(var * (1 - phi * phi) * 0.5, 1e-3, 0.5))
        v0 = float(np.clip(var * 0.5, 1e-3, 1.0))
    else:
        b, phi, sig2, v0, u = init
    phi_max = cfg.get("phi_max", 0.995)
    sig_floor = cfg.get("sigma2_floor", 1e-4)
    v0_floor = cfg.get("v0_floor", 1e-4)
    clip = ETA_CLIP
    max_newton = int(cfg.get("max_newton", 40))
    tol = float(cfg.get("newton_tol", 1e-8))
    obs_const = float(np.sum(y * np.log(dt) - gammaln(y + 1.0)))

    def lj(u, b, phi, sig2, v0):
        eta = np.clip(off + b + u, -clip, clip)
        mu = dt * np.exp(eta)
        return float(
            np.sum(y * eta - mu) + obs_const
            - 0.5 * (u[0] ** 2 / v0 + np.sum((u[1:] - phi * u[:-1]) ** 2 / sig2))
        )

    for it in range(iters):
        for _ in range(max_newton):
            eta = np.clip(off + b + u, -clip, clip)
            mu = dt * np.exp(eta)
            g = y - mu
            dd = mu.copy()
            g[0] += -u[0] / v0
            dd[0] += 1.0 / v0
            R = u[1:] - phi * u[:-1]
            g[:-1] += phi * R / sig2
            g[1:] += -R / sig2
            dd[:-1] += phi * phi / sig2
            dd[1:] += 1.0 / sig2
            step = solve_banded((1, 1), _tridiag_ab(dd, -phi / sig2), g)
            f0 = lj(u, b, phi, sig2, v0)
            st = 1.0
            for _ in range(20):
                ut = u + st * step
                ft = lj(ut, b, phi, sig2, v0)
                if ft >= f0 + 1e-4 * st * float(np.sum(g * step)) or ft >= f0:
                    u = ut
                    break
                st *= 0.5
            if float(np.max(np.abs(st * step))) < tol:
                break
        eta = np.clip(off + b + u, -clip, clip)
        mu = dt * np.exp(eta)
        gb = float(np.sum(y - mu))
        hb = float(np.sum(mu))
        if hb > 0:
            stepb = gb / hb
            f0 = lj(u, b, phi, sig2, v0)
            st = 1.0
            for _ in range(20):
                bt = b + st * stepb
                ft = lj(u, bt, phi, sig2, v0)
                if ft >= f0:
                    b = bt
                    break
                st *= 0.5
        eta = np.clip(off + b + u, -clip, clip)
        mu = dt * np.exp(eta)
        dd = mu.copy()
        dd[0] += 1.0 / v0
        dd[:-1] += phi * phi / sig2
        dd[1:] += 1.0 / sig2
        P = _tridiag_matrix(dd, -phi / sig2)
        Sig = np.linalg.inv(P)
        diag = np.diag(Sig)
        cd = np.diag(Sig, 1)
        Eprev = float(np.sum(diag[:-1] + u[:-1] ** 2))
        Enext = float(np.sum(diag[1:] + u[1:] ** 2))
        Ecross = float(np.sum(cd + u[:-1] * u[1:]))
        phi = float(np.clip(Ecross / max(Eprev, 1e-30), 0.0, phi_max))
        sig2 = float(max((Enext - 2.0 * phi * Ecross + phi * phi * Eprev) / (T - 1), sig_floor))
        v0 = float(max(diag[0] + u[0] ** 2, v0_floor))
    eta = np.clip(off + b + u, -clip, clip)
    mu = dt * np.exp(eta)
    dd = mu.copy()
    dd[0] += 1.0 / v0
    dd[:-1] += phi * phi / sig2
    dd[1:] += 1.0 / sig2
    P = _tridiag_matrix(dd, -phi / sig2)
    logjoint = float(
        np.sum(y * eta - mu) + obs_const
        - 0.5 * (
            u[0] ** 2 / v0
            + np.sum((u[1:] - phi * u[:-1]) ** 2 / sig2)
            + T * np.log(2.0 * np.pi)
            + np.log(v0)
            + np.log(sig2) * (T - 1)
        )
    )
    L = np.linalg.cholesky(P)
    logdetP = 2.0 * float(np.sum(np.log(np.diag(L))))
    ll = logjoint - 0.5 * logdetP + 0.5 * T * np.log(2.0 * np.pi)
    return dict(b=b, u=u, phi=phi, sigma2=sig2, v0=v0, loglik=float(ll), iters=it + 1)


def _tridiag_ab(diag, off):
    T = len(diag)
    ab = np.zeros((3, T))
    ab[1] = diag
    ab[0, 1:] = off
    ab[2, :-1] = off
    return ab


def _tridiag_matrix(diag, off):
    T = len(diag)
    P = np.diag(diag)
    idx = np.arange(T - 1)
    P[idx, idx + 1] = off
    P[idx + 1, idx] = off
    return P


def spectral_init(Y, k, dt, ridge=1e-3, spectral_cap=0.995):
    T, n = Y.shape
    r = np.log((Y + 0.5) / dt)
    r = r - r.mean(0, keepdims=True)
    S = (r.T @ r) / (T - 1)
    w, V = np.linalg.eigh(S)
    idx = np.argsort(w)[::-1][:k]
    w = np.maximum(w[idx], 1e-6)
    V = V[:, idx]
    L = V * np.sqrt(w)[None, :]
    F = (r @ V) / np.sqrt(w)[None, :]
    X = F[:-1]
    Yn = F[1:]
    G = X.T @ X + ridge * np.eye(k)
    A = (np.linalg.solve(G, X.T @ Yn)).T
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if rho > spectral_cap:
        A = A * (spectral_cap / rho)
    R = Yn - X @ A.T
    Q = (R.T @ R) / max(len(R) - 1, 1) + 1e-3 * np.eye(k)
    V0 = (F.T @ F) / T + 1e-3 * np.eye(k)
    C = L.copy()
    lam = np.exp(np.clip(F @ C.T, -ETA_CLIP, ETA_CLIP))
    b = np.log((Y.mean(0) + 1e-6) / (dt * lam.mean(0) + 1e-12))
    return dict(A=A, Q=Q, mu0=F.mean(0), V0=V0, C=C, b=b)


def fit_coord(Y, k, dt, cfg, init=None, max_iter=None, coord_iters=None, verbose=False):
    Y = np.asarray(Y, dtype=float)
    max_iter = int(cfg.get("max_iterations", 40) if max_iter is None else max_iter)
    coord_iters = int(cfg.get("coord_iters", 25) if coord_iters is None else coord_iters)
    cap = float(cfg.get("spectral_cap", 0.995))
    phi_max = float(cfg.get("phi_max", 0.995))
    sfloor = float(cfg.get("sigma2_floor", 1e-4))
    vfloor = float(cfg.get("v0_floor", 1e-4))
    e_newton = int(cfg.get("e_step_max_newton", 50))
    e_tol = float(cfg.get("e_step_tol", 1e-8))
    rel_tol = float(cfg.get("rel_tol", 1e-7))
    if init is None:
        sd = spectral_init(Y, k, dt, ridge=float(cfg.get("spec_ridge", 1e-3)), spectral_cap=cap)
        nres = [fit_unit_null(Y[:, j], dt, cfg, iters=int(cfg.get("null_iters", 60))) for j in range(Y.shape[1])]
        init = dict(
            A=sd["A"], Q=sd["Q"], mu0=sd["mu0"], V0=sd["V0"], C=sd["C"], b=sd["b"],
            phi=np.array([r["phi"] for r in nres]),
            sigma2=np.array([r["sigma2"] for r in nres]),
            v0=np.array([r["v0"] for r in nres]),
        )
    params = copy_params(init)
    X = None
    hist = []
    best = None
    prev_ll = None
    converged = False
    stop_reason = "max_iter"
    phase1_stop = "max_iter"
    for _ in range(1, max_iter + 1):
        est = laplace_estep(Y, params, dt, x_init=X, max_newton=e_newton, tol=e_tol)
        X = est["X"]
        ll = float(est["loglik"])
        hist.append(ll)
        if best is None or ll > best[0]:
            best = (ll, copy_params(params), X.copy())
        cand = m_step(Y, est, params, dt, cfg)
        alpha = 1.0
        accepted = False
        est_acc = None
        for _ in range(16):
            tr = blend(params, cand, alpha)
            tr["A"] = cap_spectral(tr["A"], cap)
            tr["phi"] = np.clip(tr["phi"], 0.0, phi_max)
            tr["sigma2"] = np.maximum(tr["sigma2"], sfloor)
            tr["v0"] = np.maximum(tr["v0"], vfloor)
            et = laplace_estep(Y, tr, dt, x_init=X, max_newton=e_newton, tol=e_tol)
            if et["loglik"] >= ll - 1e-8 * max(1.0, abs(ll)):
                params = tr
                X = et["X"]
                accepted = True
                est_acc = et
                break
            alpha *= 0.5
        if verbose:
            print(f"phase1 ll={ll:.3f} alpha={alpha:.5g} acc={accepted}")
        if not accepted:
            stop_reason = "phase1_line_search_failed"
            phase1_stop = "line_search_failed"
            break
        ll_new = float(est_acc["loglik"])
        if prev_ll is not None and abs(ll_new - prev_ll) <= rel_tol * max(1.0, abs(prev_ll)):
            converged = True
            stop_reason = "phase1_rel_tol"
            phase1_stop = "rel_tol"
            prev_ll = ll_new
            break
        prev_ll = ll_new
    groups = {
        "nob": [q for q in params if q != "b"],
        "drift": ["phi", "sigma2", "v0"],
        "C": ["C"],
        "dyn": ["A", "Q", "mu0", "V0"],
        "b": ["b"],
        "all": list(params),
    }
    est = laplace_estep(Y, params, dt, x_init=X, max_newton=e_newton, tol=e_tol)
    X = est["X"]
    ll = float(est["loglik"])
    if best is None or ll > best[0]:
        best = (ll, copy_params(params), X.copy())
    coord_steps = 0
    coord_stop = "max_coord"
    for _ in range(1, coord_iters + 1):
        est = laplace_estep(Y, params, dt, x_init=X, max_newton=e_newton, tol=e_tol)
        X = est["X"]
        ll = float(est["loglik"])
        cand = m_step(Y, est, params, dt, cfg)
        besttrial = None
        for nm, keys in groups.items():
            alpha = 1.0
            for _ in range(8):
                tr = blend(params, cand, alpha)
                for q in params:
                    if q not in keys:
                        tr[q] = params[q]
                tr["A"] = cap_spectral(tr["A"], cap)
                tr["phi"] = np.clip(tr["phi"], 0.0, phi_max)
                tr["sigma2"] = np.maximum(tr["sigma2"], sfloor)
                tr["v0"] = np.maximum(tr["v0"], vfloor)
                et = laplace_estep(Y, tr, dt, x_init=X, max_newton=e_newton, tol=e_tol)
                if et["loglik"] > ll + 1e-7:
                    besttrial = (float(et["loglik"]), nm, tr, et["X"], alpha)
                    break
                alpha *= 0.5
            if besttrial is not None:
                break
        if besttrial is None:
            coord_stop = "no_improvement"
            converged = True
            break
        ll_new, nm, params, X, alpha = besttrial
        coord_steps += 1
        if verbose:
            print(f"phase2 group={nm} alpha={alpha:.5g} ll={ll_new:.3f}")
        if ll_new > best[0]:
            best = (ll_new, copy_params(params), X.copy())
        if abs(ll_new - ll) <= rel_tol * max(1.0, abs(ll)):
            converged = True
            coord_stop = "rel_tol"
            break
    bp = best[1]
    est = laplace_estep(Y, bp, dt, x_init=best[2], max_newton=e_newton, tol=e_tol)
    ll = float(est["loglik"])
    return dict(
        params=bp, X=est["X"], loglik=ll, history=hist + [ll], iterations=len(hist),
        converged=converged, stop_reason=stop_reason, phase1_stop=phase1_stop,
        coord_stop=coord_stop, coord_steps=coord_steps,
        newton_converged=bool(est["newton_converged"]), newton_iters=int(est["newton_iters"]),
        best=(ll, bp, est["X"].copy()),
    )


def plugin_drift(Y, fs, dt, cfg, iters=50):
    ps = fs["params"]
    k = ps["A"].shape[0]
    est = laplace_estep(
        Y, ps, dt, x_init=fs["X"],
        max_newton=int(cfg.get("e_step_max_newton", 50)),
        tol=float(cfg.get("e_step_tol", 1e-8)),
    )
    X = est["X"]
    off = ps["b"][None, :] + (X[:, :k] @ ps["C"].T)
    ph = []
    sg = []
    v0 = []
    br = []
    for j in range(Y.shape[1]):
        r = fit_unit_null(Y[:, j], dt, cfg, iters=iters, offset=off[:, j])
        ph.append(r["phi"])
        sg.append(r["sigma2"])
        v0.append(r["v0"])
        br.append(r["b"])
    out = copy_params(ps)
    out["phi"] = np.array(ph)
    out["sigma2"] = np.array(sg)
    out["v0"] = np.array(v0)
    return out, est, dict(b_resid=np.array(br))


def fit_estimator(Y, k, dt, cfg):
    fs = fit_coord(Y, k, dt, cfg)
    pp, _, extra = plugin_drift(Y, fs, dt, cfg, iters=int(cfg.get("plugin_iters", 50)))
    est_final = laplace_estep(
        Y, pp, dt, x_init=fs["X"],
        max_newton=int(cfg.get("e_step_max_newton", 50)),
        tol=float(cfg.get("e_step_tol", 1e-8)),
    )
    return pp, est_final, fs, extra


def simulate_template_truth(base, shared, kind, seed, phi_grid, tau_grid, rw_grid):
    T, n = shared.shape
    rng = np.random.default_rng(seed)
    sh = shared.copy() if kind.startswith("T_SHARED") else np.zeros_like(shared)
    if kind == "T_SHARED":
        u = np.zeros((T, n))
        phi = np.zeros(n)
        tau = np.zeros(n)
        sigma = np.zeros(n)
    elif kind in ("T_IND_OU", "T_SHARED_OU"):
        phi = np.array([phi_grid[i % len(phi_grid)] for i in range(n)])
        tau = np.array([tau_grid[(i + 2) % len(tau_grid)] for i in range(n)])
        sigma = tau * np.sqrt(np.maximum(1.0 - phi * phi, 1e-12))
        u = np.empty((T, n))
        u[0] = rng.standard_normal(n) * tau
        for t in range(T - 1):
            u[t + 1] = phi * u[t] + sigma * rng.standard_normal(n)
    elif kind == "T_SHARED_RW":
        rw = np.array([rw_grid[i % len(rw_grid)] for i in range(n)])
        phi = np.ones(n)
        tau = np.zeros(n)
        sigma = rw.copy()
        u = np.empty((T, n))
        u[0] = 0.0
        for t in range(T - 1):
            u[t + 1] = u[t] + rw * rng.standard_normal(n)
    else:
        raise ValueError(f"unknown truth kind: {kind}")
    eta = np.clip(base[None, :] + sh + u, -ETA_CLIP, ETA_CLIP)
    Y = rng.poisson(0.25 * np.exp(eta)).astype(np.float64)
    return Y, dict(shared=sh, u=u, phi=phi, tau=tau, sigma=sigma)


def stationary_shared_var(params):
    Pz = solve_discrete_lyapunov(params["A"], sym_floor(params["Q"], 1e-12))
    C = np.asarray(params["C"], dtype=float)
    return np.maximum(np.einsum("ui,ij,uj->u", C, Pz, C), 0.0)
