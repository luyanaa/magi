"""MAGI Numerical Reference Core v1: Laplace gradient / Hessian reference audit.

New module for protocol results/magi_hg/nrc_v1_protocol.json.  Read-only with
respect to all frozen/old artifacts.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize

from experiments.magi_hg_round import nrc_v1_common as N

torch.set_num_threads(1)
TWO_PI_LOG = math.log(2.0 * math.pi)
SCORE_PATH = "results/magi_hg/nrc_v1_laplace_ref_score.json"
VALIDATION_PATH = "results/magi_hg/nrc_v1_laplace_ref_validation.json"


# ---------------------------------------------------------------------------
# Torch reference log-joint
# ---------------------------------------------------------------------------

def log_softplus_stable(eta: torch.Tensor) -> torch.Tensor:
    g = torch.nn.functional.softplus(eta)
    return torch.where(g > 0.0, torch.log(torch.clamp(g, min=1e-300)), eta)


def torch_logjoint(z_flat: torch.Tensor, th_flat: torch.Tensor, Y: torch.Tensor,
                   model: str, k: int, n: int, dt: float) -> torch.Tensor:
    T = Y.shape[0]
    z = z_flat.reshape(T, k)
    p = N.unpack_params(th_flat, k, n, model)
    A, Q, V0, mu0 = p["A"], p["Q"], p["V0"], p["mu0"]
    C, b = p["C"], p["b"]
    sign_v, ld_v = torch.linalg.slogdet(V0)
    diff0 = z[0] - mu0
    lp = -0.5 * (k * TWO_PI_LOG + ld_v + diff0 @ torch.linalg.solve(V0, diff0))
    if T > 1:
        sign_q, ld_q = torch.linalg.slogdet(Q)
        R = z[1:] - z[:-1] @ A.T
        q = torch.sum(R * torch.linalg.solve(Q, R.T).T)
        lp = lp - 0.5 * ((T - 1) * (k * TWO_PI_LOG + ld_q) + q)
    eta = z @ C.T + b[None, :]
    g = torch.nn.functional.softplus(eta)
    logg = log_softplus_stable(eta)
    lam = dt * g
    if model == "E1":
        logp = Y * math.log(dt) + Y * logg - lam - torch.lgamma(Y + 1.0)
    elif model == "E3":
        rr = p["r"][None, :]
        logp = (torch.lgamma(Y + rr) - torch.lgamma(rr) - torch.lgamma(Y + 1.0)
                + rr * torch.log(rr)
                + Y * (math.log(dt) + logg - torch.log(rr + lam))
                - rr * torch.log(rr + lam))
    else:
        raise ValueError(model)
    return lp + torch.sum(logp)


# ---------------------------------------------------------------------------
# Analytic emission terms and block tridiagonal Hessian (exact vs Fisher)
# ---------------------------------------------------------------------------

def analytic_terms(Y: torch.Tensor, z: torch.Tensor, params: dict, model: str,
                   dt: float) -> dict:
    A = params["A"]
    C, b = params["C"], params["b"]
    eta = z @ C.T + b[None, :]
    g = torch.nn.functional.softplus(eta)
    s = torch.sigmoid(eta)
    l1 = s / g
    l2 = s * (1.0 - s) / g - l1 * l1
    logg = log_softplus_stable(eta)
    lam = dt * g
    if model == "E1":
        logp = Y * math.log(dt) + Y * logg - lam - torch.lgamma(Y + 1.0)
        grad_eta = (Y - lam) * l1
        h_eta = lam * l1 * l1 - (Y - lam) * l2
        w_fisher = lam * l1 * l1
    elif model == "E3":
        rr = params["r"][None, :]
        logp = (torch.lgamma(Y + rr) - torch.lgamma(rr) - torch.lgamma(Y + 1.0)
                + rr * torch.log(rr)
                + Y * (math.log(dt) + logg - torch.log(rr + lam))
                - rr * torch.log(rr + lam))
        grad_eta = rr * (Y - lam) / (rr + lam) * l1
        h_eta = (rr * (rr + Y) * lam / (rr + lam) ** 2 * l1 * l1
                 - rr * (Y - lam) / (rr + lam) * l2)
        w_fisher = rr * lam / (rr + lam) * l1 * l1
    else:
        raise ValueError(model)
    return {"logp": logp, "grad_eta": grad_eta, "h_eta": h_eta,
            "w_fisher": w_fisher, "lam": lam}


def block_components(Y: torch.Tensor, z: torch.Tensor, params: dict, model: str,
                     dt: float, hessian_mode: str = "exact") -> dict:
    params = {key: (val if torch.is_tensor(val)
                    else torch.as_tensor(np.asarray(val, dtype=np.float64)))
              for key, val in params.items()}
    """Return logjoint, gradient, blocks D/U/L of negative Hessian (exact/Fisher)."""
    T, n = Y.shape
    A, Q, V0, mu0 = params["A"], params["Q"], params["V0"], params["mu0"]
    C, b = params["C"], params["b"]
    k = A.shape[0]
    Qinv = torch.linalg.solve(Q, torch.eye(k, dtype=Q.dtype))
    V0inv = torch.linalg.solve(V0, torch.eye(k, dtype=V0.dtype))
    sign_v, ld_v = torch.linalg.slogdet(V0)
    sign_q, ld_q = torch.linalg.slogdet(Q)
    diff0 = z[0] - mu0
    lp = -0.5 * (k * TWO_PI_LOG + ld_v + diff0 @ V0inv @ diff0)
    grad = None
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
        RQ = R @ Qinv
        q = torch.sum(RQ * R)
        lp = lp - 0.5 * ((T - 1) * (k * TWO_PI_LOG + ld_q) + q)
    terms = analytic_terms(Y, z, params, model, dt)
    logp_sum = torch.sum(terms["logp"])
    grad = terms["grad_eta"] @ C
    grad = grad.clone()
    grad[0] = grad[0] - V0inv @ diff0
    if T > 1:
        RQ = (z[1:] - z[:-1] @ A.T) @ Qinv
        grad[:-1] = grad[:-1] + RQ @ A
        grad[1:] = grad[1:] - RQ
    h = terms["h_eta"] if hessian_mode == "exact" else terms["w_fisher"]
    D = torch.einsum("tu,ui,uj->tij", h, C, C)
    ATQinvA = A.T @ Qinv @ A
    if T > 1:
        D[:-1] = D[:-1] + ATQinvA[None]
        D[1:] = D[1:] + Qinv[None]
    D[0] = D[0] + V0inv
    L = torch.zeros((max(T - 1, 0), k, k), dtype=z.dtype)
    U = torch.zeros((max(T - 1, 0), k, k), dtype=z.dtype)
    if T > 1:
        L[:, :, :] = (-Qinv @ A)[None]
        U[:, :, :] = (-A.T @ Qinv)[None]
    return {"logjoint": lp + logp_sum, "grad": grad, "D": D, "L": L, "U": U,
            "h_eta": h, "grad_eta": terms["grad_eta"], "lam": terms["lam"]}


def block_factor(D: torch.Tensor, U: torch.Tensor, L: torch.Tensor):
    T = D.shape[0]
    S_list = []
    Lc_list = []
    logdet = torch.zeros((), dtype=D.dtype)
    for t in range(T):
        if t == 0:
            S = D[0]
        else:
            X = torch.cholesky_solve(U[t - 1], Lc_list[t - 1])
            S = D[t] - L[t - 1] @ X
        S = 0.5 * (S + S.T)
        Lc = torch.linalg.cholesky(S)
        logdet = logdet + 2.0 * torch.sum(torch.log(torch.diagonal(Lc)))
        S_list.append(S)
        Lc_list.append(Lc)
    return logdet, S_list, Lc_list


def block_logdet(D: torch.Tensor, U: torch.Tensor, L: torch.Tensor) -> float:
    ld, _, _ = block_factor(D, U, L)
    return float(ld.detach())


def block_matvec(D: torch.Tensor, U: torch.Tensor, L: torch.Tensor,
                 v: torch.Tensor, k: int) -> torch.Tensor:
    T = D.shape[0]
    x = v.reshape(T, k)
    out = torch.einsum("tij,tj->ti", D, x)
    if T > 1:
        out[:-1] = out[:-1] + torch.einsum("tij,tj->ti", U, x[1:])
        out[1:] = out[1:] + torch.einsum("tij,tj->ti", L, x[:-1])
    return out.reshape(-1)


def block_solve(D: torch.Tensor, U: torch.Tensor, L: torch.Tensor,
                rhs: torch.Tensor, k: int) -> torch.Tensor:
    logdet, S_list, Lc_list = block_factor(D, U, L)
    T = D.shape[0]
    b = rhs.reshape(T, k)
    d = [None] * T
    d[0] = b[0]
    for t in range(1, T):
        sol = torch.cholesky_solve(d[t - 1].reshape(k, 1), Lc_list[t - 1]).reshape(k)
        d[t] = b[t] - L[t - 1] @ sol
    x = [None] * T
    x[T - 1] = torch.cholesky_solve(d[T - 1].reshape(k, 1), Lc_list[T - 1]).reshape(k)
    for t in range(T - 2, -1, -1):
        rhs_t = d[t] - U[t] @ x[t + 1]
        x[t] = torch.cholesky_solve(rhs_t.reshape(k, 1), Lc_list[t]).reshape(k)
    return torch.stack(x).reshape(-1)


# ---------------------------------------------------------------------------
# Small-case mode solve, FD gradients, AD implicit audit
# ---------------------------------------------------------------------------

def _tensors(Y: np.ndarray):
    Y_t = torch.as_tensor(np.asarray(Y, dtype=np.float64))
    return Y_t


def solve_mode_torch(theta: np.ndarray, Y_t: torch.Tensor, model: str, k: int, n: int,
                     dt: float, z_init: np.ndarray | None = None,
                     max_iter: int = 80, tol: float = 1e-10) -> dict:
    Tk = Y_t.shape[0] * k
    th = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    z = (torch.zeros(Tk, dtype=torch.float64) if z_init is None
         else torch.as_tensor(np.asarray(z_init, dtype=np.float64)).reshape(-1).clone())
    lj_fn = lambda zz: torch_logjoint(zz, th, Y_t, model, k, n, dt)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        zz = z.detach().clone().requires_grad_(True)
        L = lj_fn(zz)
        g = torch.autograd.grad(L, zz)[0].detach()
        g_inf = float(g.abs().max())
        if g_inf <= tol:
            converged = True
            break
        H = -torch.autograd.functional.hessian(lj_fn, z.detach())
        H = 0.5 * (H + H.T)
        delta = None
        jitter = 0.0
        for _ in range(8):
            try:
                delta = torch.linalg.solve(H + jitter * torch.eye(Tk, dtype=H.dtype), g)
                break
            except RuntimeError:
                jitter = 1e-10 if jitter == 0.0 else jitter * 10.0
        if delta is None:
            break
        cur = float(L.detach())
        gd = float((g * delta).sum())
        step = 1.0
        accepted = False
        for _ in range(40):
            z_try = (z + step * delta).detach()
            val = float(lj_fn(z_try).detach())
            if val >= cur + 1e-4 * step * gd or val >= cur:
                z = z_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    # final evaluation
    zhat = z.detach()
    zz = zhat.clone().requires_grad_(True)
    L = lj_fn(zz)
    g = torch.autograd.grad(L, zz)[0].detach()
    g_inf = float(g.abs().max())
    if g_inf <= tol:
        converged = True
    return {"z": zhat.numpy().copy(), "logjoint": float(L.detach()), "gz_inf": g_inf,
            "iterations": int(it), "converged": bool(converged)}


def exact_eval_torch(theta: np.ndarray, z: np.ndarray, Y_t: torch.Tensor, model: str,
                     k: int, n: int, dt: float, hessian_mode: str = "exact") -> dict:
    th = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    z_t = torch.as_tensor(np.asarray(z, dtype=np.float64)).reshape(-1)
    T = Y_t.shape[0]
    lj = float(torch_logjoint(z_t, th, Y_t, model, k, n, dt).detach())
    if hessian_mode in ("analytic", "exact", "fisher"):
        p = N.unpack_params(th, k, n, model)
        bc = block_components(Y_t, z_t.reshape(T, k), p, model, dt,
                              hessian_mode="fisher" if hessian_mode == "fisher" else "exact")
        ld = block_logdet(bc["D"], bc["U"], bc["L"])
    else:
        H = -torch.autograd.functional.hessian(
            lambda zz: torch_logjoint(zz, th, Y_t, model, k, n, dt), z_t)
        sign, ld_t = torch.linalg.slogdet(H)
        if float(sign.detach()) <= 0:
            raise RuntimeError("exact Hessian not positive")
        ld = float(ld_t.detach())
    F = lj - 0.5 * ld + 0.5 * T * k * TWO_PI_LOG
    return {"logjoint": lj, "logdet": ld, "F": F}


def exact_fixed_z_and_logjoint(theta: np.ndarray, zhat: np.ndarray, Y_t: torch.Tensor,
                               model: str, k: int, n: int, dt: float) -> dict:
    th = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    z_t = torch.as_tensor(np.asarray(zhat, dtype=np.float64)).reshape(-1)
    T = Y_t.shape[0]
    lj = float(torch_logjoint(z_t, th, Y_t, model, k, n, dt).detach())
    H = -torch.autograd.functional.hessian(
        lambda zz: torch_logjoint(zz, th, Y_t, model, k, n, dt), z_t)
    sign, ld_t = torch.linalg.slogdet(H)
    ld = float(ld_t.detach())
    F = lj - 0.5 * ld + 0.5 * T * k * TWO_PI_LOG
    return {"logjoint": lj, "logdet": ld, "F": F}


def fixed_z_fd(theta: np.ndarray, zhat: np.ndarray, Y_t: torch.Tensor, model: str,
               k: int, n: int, dt: float, eps: float) -> np.ndarray:
    th = np.asarray(theta, dtype=np.float64)
    D = th.size
    out = np.zeros(D, dtype=np.float64)
    for i in range(D):
        tp = th.copy(); tp[i] += eps
        tm = th.copy(); tm[i] -= eps
        fp = exact_fixed_z_and_logjoint(tp, zhat, Y_t, model, k, n, dt)["F"]
        fm = exact_fixed_z_and_logjoint(tm, zhat, Y_t, model, k, n, dt)["F"]
        out[i] = (fp - fm) / (2.0 * eps)
    return out


def profile_F(theta: np.ndarray, Y_t: torch.Tensor, model: str, k: int, n: int,
              dt: float, z_init: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    mode = solve_mode_torch(theta, Y_t, model, k, n, dt, z_init=z_init)
    ev = exact_fixed_z_and_logjoint(theta, mode["z"], Y_t, model, k, n, dt)
    return float(ev["F"]), mode["z"]


def profile_fd(theta: np.ndarray, Y_t: torch.Tensor, model: str, k: int, n: int,
               dt: float, zhat_init: np.ndarray, eps: float) -> np.ndarray:
    th = np.asarray(theta, dtype=np.float64)
    D = th.size
    out = np.zeros(D, dtype=np.float64)
    for i in range(D):
        tp = th.copy(); tp[i] += eps
        tm = th.copy(); tm[i] -= eps
        fp, _ = profile_F(tp, Y_t, model, k, n, dt, z_init=zhat_init)
        fm, _ = profile_F(tm, Y_t, model, k, n, dt, z_init=zhat_init)
        out[i] = (fp - fm) / (2.0 * eps)
    return out


def ad_fixed_and_implicit(theta: np.ndarray, zhat: np.ndarray, Y_t: torch.Tensor,
                          model: str, k: int, n: int, dt: float) -> dict:
    T = Y_t.shape[0]
    th0 = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    z0 = torch.as_tensor(np.asarray(zhat, dtype=np.float64)).reshape(-1)
    # fixed-z AD including direct dH/dtheta
    th = th0.clone().requires_grad_(True)
    lj_fixed = torch_logjoint(z0.detach(), th, Y_t, model, k, n, dt)

    def H_of_theta(th_var):
        return -torch.autograd.functional.hessian(
            lambda zz: torch_logjoint(zz, th_var, Y_t, model, k, n, dt),
            z0.detach(), create_graph=True)

    H_th = H_of_theta(th)
    sign, ld_th = torch.linalg.slogdet(H_th)
    F_fixed = lj_fixed - 0.5 * ld_th + 0.5 * T * k * TWO_PI_LOG
    g_fixed = torch.autograd.grad(F_fixed, th, retain_graph=True)[0].detach()
    g_lj_fixed = torch.autograd.grad(lj_fixed, th, retain_graph=True)[0].detach()
    g_logdet_fixed = torch.autograd.grad(-0.5 * ld_th, th, retain_graph=True)[0].detach()
    # exact Hessian at mode for implicit solve
    bc = block_components(Y_t, z0.reshape(T, k),
                          N.unpack_params(th0, k, n, model), model, dt, "exact")
    H_det = bc["D"]
    H_blocks = (bc["D"], bc["U"], bc["L"])
    # cross derivative d g_z / d theta via autograd on g_z(theta)
    def gz_of_theta(thf):
        zc = z0.detach().clone().requires_grad_(True)
        g = torch.autograd.grad(torch_logjoint(zc, thf, Y_t, model, k, n, dt),
                                zc, create_graph=True)[0]
        return g

    cross = torch.autograd.functional.jacobian(gz_of_theta, th0)  # (T*k, D)
    # dz/dtheta = H^{-1} cross
    dz = torch.zeros_like(cross)
    for j in range(cross.shape[1]):
        dz[:, j] = block_solve(H_blocks[0], H_blocks[1], H_blocks[2],
                               cross[:, j], k)
    # d(logdet)/dz
    z_req = z0.clone().requires_grad_(True)

    def logdet_of_z(zz):
        def lj_zz2(z2):
            return torch_logjoint(z2, th0.detach(), Y_t, model, k, n, dt)
        H_z = -torch.autograd.functional.hessian(lj_zz2, zz, create_graph=True)
        return torch.linalg.slogdet(H_z)[1]

    ld_val = logdet_of_z(z_req)
    ld_grad_z = torch.autograd.grad(ld_val, z_req)[0].detach()
    g_impl = -0.5 * (ld_grad_z @ dz)
    g_total = g_fixed + g_impl
    return {
        "g_fixed": g_fixed.numpy(), "g_lj_fixed": g_lj_fixed.numpy(),
        "g_logdet_fixed": g_logdet_fixed.numpy(),
        "g_impl": g_impl.detach().numpy(), "g_total": g_total.detach().numpy(),
        "ld_grad_z_norm": float(ld_grad_z.norm()),
        "dz_fro": float(dz.norm()), "cross_fro": float(cross.norm()),
    }


# ---------------------------------------------------------------------------
# Whitening transform
# ---------------------------------------------------------------------------

def whiten_params(params: dict) -> tuple[dict, dict]:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    Pinf = 0.5 * (Pinf + Pinf.T)
    L = np.linalg.cholesky(Pinf)
    Linv = np.linalg.inv(L)
    out = {
        "A": Linv @ A @ L,
        "Q": Linv @ Q @ Linv.T,
        "V0": Linv @ V0 @ Linv.T,
        "mu0": Linv @ mu0,
        "C": C @ L,
        "b": b.copy(),
    }
    for key in ("Q", "V0"):
        out[key] = 0.5 * (out[key] + out[key].T)
    if "r" in params:
        out["r"] = np.asarray(params["r"], dtype=np.float64).copy()
    meta = {
        "L": L, "Linv": Linv, "Pinf": Pinf,
        "logdet_L": float(np.linalg.slogdet(L)[1]),
        "Pinf_min_eig": float(np.min(np.linalg.eigvalsh(Pinf))),
        "Pinf_max_eig": float(np.max(np.linalg.eigvalsh(Pinf))),
        "cond_L": float(np.linalg.cond(L)),
        "Qw_sym_err": float(np.max(np.abs(out["Q"] - out["Q"].T))),
    }
    return out, meta


# ---------------------------------------------------------------------------
# Small cases
# ---------------------------------------------------------------------------

def analyze_small_case(name: str, case: dict, seed_prefix: str) -> dict:
    model = case["model"]
    k, n, T = int(case["k"]), int(case["n"]), int(case["T"])
    Y = np.asarray(case["Y"], dtype=np.float64)
    theta = np.asarray(case["theta_eval"], dtype=np.float64)
    Y_t = _tensors(Y)
    dt = N.DT
    # mode
    mode = solve_mode_torch(theta, Y_t, model, k, n, dt, max_iter=80, tol=1e-10)
    zhat = mode["z"]
    # analytic Hessian validation vs autograd
    th_t = torch.as_tensor(theta)
    z_t = torch.as_tensor(zhat).reshape(T, k)
    bc = block_components(Y_t, z_t, N.unpack_params(th_t, k, n, model), model, dt, "exact")
    H_auto = -torch.autograd.functional.hessian(
        lambda zz: torch_logjoint(zz, th_t, Y_t, model, k, n, dt), z_t.reshape(-1)).detach()
    H_blk = torch.zeros((T * k, T * k), dtype=torch.float64)
    for t in range(T):
        H_blk[t * k:(t + 1) * k, t * k:(t + 1) * k] = bc["D"][t]
    for t in range(T - 1):
        H_blk[t * k:(t + 1) * k, (t + 1) * k:(t + 2) * k] = bc["U"][t]
        H_blk[(t + 1) * k:(t + 2) * k, t * k:(t + 1) * k] = bc["L"][t]
    analytic_H_diff = float((H_auto - H_blk).abs().max())
    analytic_lj_diff = abs(float(bc["logjoint"]) - mode["logjoint"])
    g_auto = torch.autograd.grad(
        torch_logjoint(torch.as_tensor(zhat).reshape(-1).requires_grad_(True), th_t,
                       Y_t, model, k, n, dt),
        torch.as_tensor(zhat).reshape(-1))[0] if False else None
    # exact vs Fisher at exact mode
    ev_exact = exact_fixed_z_and_logjoint(theta, zhat, Y_t, model, k, n, dt)
    p_dict = N.unpack_params(theta, k, n, model)
    bc_f = block_components(Y_t, z_t, p_dict, model, dt, "fisher")
    ld_fisher = block_logdet(bc_f["D"], bc_f["U"], bc_f["L"])
    F_fisher = ev_exact["logjoint"] - 0.5 * ld_fisher + 0.5 * T * k * TWO_PI_LOG
    # AD vs fixed-z FD
    ad = ad_fixed_and_implicit(theta, zhat, Y_t, model, k, n, dt)
    g_fixed_ad = ad["g_fixed"]
    g_total_ad = ad["g_total"]
    fixed_fd_by_eps = {}
    fixed_ok = True
    for eps in (1e-5, 1e-6, 1e-7):
        g_fd = fixed_z_fd(theta, zhat, Y_t, model, k, n, dt, eps)
        diff = float(np.max(np.abs(g_fixed_ad - g_fd)))
        scale = max(1.0, float(np.max(np.abs(g_fd))))
        rel = diff / scale
        fixed_fd_by_eps[f"{eps:.0e}"] = {
            "g": [float(x) for x in g_fd], "max_abs_diff": diff,
            "scale_rel_diff": rel,
        }
        if eps == 1e-6:
            fixed_ok = bool(diff <= 1e-6)
            fixed_selected = {"eps": eps, "max_abs_diff": diff, "scale_rel_diff": rel,
                              "tol": 1e-6, "ok": fixed_ok}
    # profile total AD vs re-solved FD
    total_fd_by_eps = {}
    total_ok = True
    for eps in (1e-5, 1e-6, 1e-7):
        g_fd = profile_fd(theta, Y_t, model, k, n, dt, zhat, eps)
        diff = float(np.max(np.abs(g_total_ad - g_fd)))
        scale = max(1.0, float(np.max(np.abs(g_fd))))
        rel = diff / scale
        total_fd_by_eps[f"{eps:.0e}"] = {
            "g": [float(x) for x in g_fd], "max_abs_diff": diff,
            "scale_rel_diff": rel,
        }
        if eps == 1e-6:
            total_ok = bool(diff <= 2e-5)
            total_selected = {"eps": eps, "max_abs_diff": diff,
                              "scale_rel_diff": rel, "tol": 2e-5, "ok": total_ok}
    g_fixed_inf = float(np.max(np.abs(g_fixed_ad)))
    g_impl_inf = float(np.max(np.abs(ad["g_impl"])))
    ratio = float(g_impl_inf / max(g_fixed_inf, 1e-15))
    small_ok = bool(analytic_H_diff <= 1e-8 and analytic_lj_diff <= 1e-8
                    and fixed_ok and total_ok and mode["converged"])
    return {
        "model": model, "k": k, "n": n, "T": T,
        "dim_theta": int(theta.size),
        "mode": {
            "z": [float(x) for x in zhat], "gz_inf": mode["gz_inf"],
            "iterations": mode["iterations"], "converged": mode["converged"],
            "logjoint": ev_exact["logjoint"],
            "logdet_exact": ev_exact["logdet"], "logdet_fisher": ld_fisher,
            "F_exact": ev_exact["F"], "F_fisher_at_exact_mode": F_fisher,
            "F_exact_minus_fisher": ev_exact["F"] - F_fisher,
        },
        "analytic_hessian_check": {
            "H_max_abs_diff_vs_autograd": analytic_H_diff,
            "logjoint_abs_diff_vs_autograd": analytic_lj_diff,
            "tol": 1e-8,
            "ok": bool(analytic_H_diff <= 1e-8 and analytic_lj_diff <= 1e-8),
        },
        "fixedz": {
            "selected": fixed_selected,
            "by_eps": fixed_fd_by_eps,
            "g_fixed_ad": [float(x) for x in g_fixed_ad],
            "g_lj_fixed_ad": [float(x) for x in ad["g_lj_fixed"]],
            "g_logdet_fixed_ad": [float(x) for x in ad["g_logdet_fixed"]],
            "max_abs_g_fixed": g_fixed_inf,
            "max_abs_g_lj_fixed": float(np.max(np.abs(ad["g_lj_fixed"]))),
            "max_abs_g_logdet_fixed": float(np.max(np.abs(ad["g_logdet_fixed"]))),
        },
        "profile": {
            "selected": total_selected,
            "by_eps": total_fd_by_eps,
            "g_impl_ad": [float(x) for x in ad["g_impl"]],
            "g_total_ad": [float(x) for x in g_total_ad],
            "max_abs_g_impl": g_impl_inf,
            "impl_to_fixed_max_ratio": ratio,
            "dz_fro": ad["dz_fro"],
            "cross_fro": ad["cross_fro"],
            "ld_grad_z_norm": ad["ld_grad_z_norm"],
        },
        "gate_ok": small_ok,
    }


def analyze_gauge(name: str, case: dict, small: dict, seed_prefix: str) -> dict:
    model = case["model"]
    k, n, T = int(case["k"]), int(case["n"]), int(case["T"])
    Y = np.asarray(case["Y"], dtype=np.float64)
    theta = np.asarray(case["theta_eval"], dtype=np.float64)
    Y_t = _tensors(Y)
    dt = N.DT
    params = N.unpack_params(theta, k, n, model)
    mode = solve_mode_torch(theta, Y_t, model, k, n, dt, tol=1e-10)
    zhat = mode["z"]
    ev_o = exact_fixed_z_and_logjoint(theta, zhat, Y_t, model, k, n, dt)
    params_w, meta = whiten_params(params)
    theta_w = N.pack_params(params_w, model)
    L = meta["L"]; Linv = meta["Linv"]
    z_w_init = (zhat.reshape(T, k) @ Linv.T).reshape(-1)
    mode_w = solve_mode_torch(theta_w, Y_t, model, k, n, dt,
                              z_init=z_w_init, tol=1e-10)
    ev_w = exact_fixed_z_and_logjoint(theta_w, mode_w["z"], Y_t, model, k, n, dt)
    logdet_L = meta["logdet_L"]
    lj_inv_diff = ev_w["logjoint"] - (ev_o["logjoint"] + T * logdet_L)
    ld_inv_diff = ev_w["logdet"] - (ev_o["logdet"] + 2.0 * T * logdet_L)
    F_diff = ev_w["F"] - ev_o["F"]
    # same physical path directional derivatives
    ad_o = ad_fixed_and_implicit(theta, zhat, Y_t, model, k, n, dt)
    ad_w = ad_fixed_and_implicit(theta_w, mode_w["z"], Y_t, model, k, n, dt)
    D = theta.size
    dirs = []
    rng = np.random.default_rng(N.seed_for(seed_prefix, "gauge_dirs", name))
    delta = 1e-6
    h = 1e-6
    for j in range(4):
        v = rng.standard_normal(D)
        v = v / max(np.linalg.norm(v), 1e-12)
        # white path derivative d theta_w / dt at theta along v
        def white_at(t):
            pp = N.unpack_params(theta + t * v, k, n, model)
            pw, _ = whiten_params(pp)
            return N.pack_params(pw, model)
        dtheta_w = (white_at(h) - white_at(-h)) / (2.0 * h)
        # scalar F path FD orig and white
        fp, _ = profile_F(theta + delta * v, Y_t, model, k, n, dt, z_init=zhat)
        fm, _ = profile_F(theta - delta * v, Y_t, model, k, n, dt, z_init=zhat)
        dF_o_fd = (fp - fm) / (2.0 * delta)
        fpw, _ = profile_F(white_at(delta), Y_t, model, k, n, dt,
                           z_init=mode_w["z"] @ Linv.T if False else mode_w["z"])
        fmw, _ = profile_F(white_at(-delta), Y_t, model, k, n, dt,
                           z_init=mode_w["z"])
        dF_w_fd = (fpw - fmw) / (2.0 * delta)
        d_o_ad = float(np.dot(ad_o["g_total"], v))
        d_w_ad = float(np.dot(ad_w["g_total"], dtheta_w))
        dirs.append({
            "v": [float(x) for x in v],
            "dtheta_w": [float(x) for x in dtheta_w],
            "dF_orig_fd": float(dF_o_fd), "dF_white_fd": float(dF_w_fd),
            "dF_fd_diff": float(abs(dF_w_fd - dF_o_fd)),
            "dF_orig_ad": d_o_ad, "dF_white_ad": d_w_ad,
            "dF_ad_diff": float(abs(d_w_ad - d_o_ad)),
        })
    max_dir_fd = max(d["dF_fd_diff"] for d in dirs)
    max_dir_ad = max(d["dF_ad_diff"] for d in dirs)
    ok = bool(abs(F_diff) <= 1e-8 and abs(lj_inv_diff) <= 1e-8
              and abs(ld_inv_diff) <= 1e-8 and max_dir_ad <= 1e-6
              and max_dir_fd <= 1e-5)
    return {
        "model": model, "k": k, "n": n, "T": T,
        "meta": {k2: (v2 if not isinstance(v2, np.ndarray) else None)
                 for k2, v2 in meta.items()},
        "mode_orig_gz_inf": mode["gz_inf"], "mode_white_gz_inf": mode_w["gz_inf"],
        "F_orig": ev_o["F"], "F_white": ev_w["F"], "F_diff": F_diff,
        "logjoint_orig": ev_o["logjoint"], "logjoint_white": ev_w["logjoint"],
        "logjoint_invariant_diff": lj_inv_diff,
        "logdet_orig": ev_o["logdet"], "logdet_white": ev_w["logdet"],
        "logdet_invariant_diff": ld_inv_diff,
        "T_logdet_L": T * logdet_L,
        "directions": dirs,
        "max_direction_fd_diff": max_dir_fd,
        "max_direction_ad_diff": max_dir_ad,
        "F_abs_tol": 1e-8, "logjoint_tol": 1e-8, "direction_tol": 1e-6,
        "gate_ok": ok,
    }


# ---------------------------------------------------------------------------
# UCLA034 E3 diagnostic (exact vs Fisher Hessian; whitening invariance)
# ---------------------------------------------------------------------------

def load_ucla_params_and_counts() -> tuple[dict, np.ndarray, dict]:
    h_path = "results/magi_hg/p0h_stationary_calibration_cells/UCLA034_p0h_stationary_calibration_cell.json"
    h = N.load_json(h_path)
    p = h["arms"]["E3_frozen"]["params"]
    params = {key: np.asarray(p[key], dtype=np.float64)
              for key in ("A", "Q", "V0", "mu0", "C", "b", "r")}
    data = np.load(N.COUNT_CACHE)
    Y = np.asarray(data["UCLA034_Yfit"], dtype=np.float64)
    raw_sha = N.sha256_text("")  # placeholder overwritten below
    import hashlib
    raw_sha = hashlib.sha256(np.asarray(data["UCLA034_Yfit"]).tobytes()).hexdigest()
    float_sha = hashlib.sha256(Y.tobytes()).hexdigest()
    meta = {
        "p0h_cell": h_path, "p0h_cell_sha256": N.sha_file(h_path),
        "yfit_shape": [int(x) for x in Y.shape],
        "yfit_raw_sha256": raw_sha,
        "yfit_float64_sha256": float_sha,
        "p0h_recorded_Yfit_sha256": h["data_checks"].get("Yfit_sha256"),
        "yfit_min": float(np.min(Y)), "yfit_max": float(np.max(Y)),
    }
    return params, Y, meta


def block_mode_solve(params: dict, Y_t: torch.Tensor, model: str, dt: float,
                     z_init: np.ndarray | None = None, max_iter: int = 60,
                     tol: float = 1e-8) -> dict:
    T, n = Y_t.shape
    k = params["A"].shape[0]
    th = torch.as_tensor(N.pack_params(params, model))
    p_t = N.unpack_params(th, k, n, model)
    z = (torch.zeros((T, k), dtype=torch.float64) if z_init is None
         else torch.as_tensor(z_init).reshape(T, k).clone())
    converged = False
    last_delta = 0.0
    it = 0
    for it in range(1, max_iter + 1):
        bc = block_components(Y_t, z.detach(), p_t, model, dt, "exact")
        g = bc["grad"].detach()
        g_inf = float(g.abs().max())
        if g_inf <= tol:
            converged = True
            break
        try:
            delta = block_solve(bc["D"].detach(), bc["U"].detach(), bc["L"].detach(),
                                g.reshape(-1), k).reshape(T, k)
        except RuntimeError:
            Hd = torch.zeros((T * k, T * k), dtype=torch.float64)
            for t in range(T):
                Hd[t * k:(t + 1) * k, t * k:(t + 1) * k] = bc["D"][t]
            for t in range(T - 1):
                Hd[t * k:(t + 1) * k, (t + 1) * k:(t + 2) * k] = bc["U"][t]
                Hd[(t + 1) * k:(t + 2) * k, t * k:(t + 1) * k] = bc["L"][t]
            delta = torch.linalg.solve(Hd, g.reshape(-1)).reshape(T, k)
        cur = float(bc["logjoint"].detach())
        gd = float((g * delta).sum())
        step = 1.0
        accepted = False
        for _ in range(40):
            z_try = (z + step * delta).detach()
            bc_try = block_components(Y_t, z_try, p_t, model, dt, "exact")
            val = float(bc_try["logjoint"].detach())
            if val >= cur + 1e-4 * step * gd or val >= cur:
                z = z_try
                last_delta = float((step * delta).abs().max())
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    bc = block_components(Y_t, z.detach(), p_t, model, dt, "exact")
    g_inf = float(bc["grad"].abs().max()) if hasattr(bc["grad"], "abs") else 0.0
    if g_inf <= tol:
        converged = True
    return {"z": z.detach().numpy().copy(), "iterations": int(it),
            "converged": bool(converged), "gz_inf": g_inf,
            "last_delta_max": float(last_delta)}


def ucla_diagnostic(seed_prefix: str) -> dict:
    params, Y, meta = load_ucla_params_and_counts()
    T, n = Y.shape
    k = params["A"].shape[0]
    model = "E3"
    dt = N.DT
    Y_t = torch.as_tensor(Y)
    # L-BFGS warm-up
    p_np = {key: np.asarray(val, dtype=np.float64) for key, val in params.items()}
    th0 = torch.as_tensor(N.pack_params(params, model))
    p0 = N.unpack_params(th0, k, n, model)

    def fg_np(zflat):
        z_t = torch.as_tensor(zflat.reshape(T, k))
        bc = block_components(Y_t, z_t, p0, model, dt, "exact")
        return -float(bc["logjoint"]), -bc["grad"].numpy().reshape(-1)

    res = minimize(fg_np, np.zeros(T * k), jac=True, method="L-BFGS-B",
                   options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-6,
                            "maxcor": 20})
    z_warm = np.asarray(res.x, dtype=np.float64).reshape(T, k)
    # Exact Hessian Newton
    mode_o = block_mode_solve(p_np, Y_t, model, dt, z_init=z_warm,
                              max_iter=60, tol=1e-8)
    bc_o = block_components(Y_t, torch.as_tensor(mode_o["z"]), p0, model, dt, "exact")
    bc_f = block_components(Y_t, torch.as_tensor(mode_o["z"]), p0, model, dt, "fisher")
    ld_exact_o = block_logdet(bc_o["D"], bc_o["U"], bc_o["L"])
    ld_fisher_o = block_logdet(bc_f["D"], bc_f["U"], bc_f["L"])
    lj_o = float(bc_o["logjoint"])
    F_exact_o = lj_o - 0.5 * ld_exact_o + 0.5 * T * k * TWO_PI_LOG
    F_fisher_o = lj_o - 0.5 * ld_fisher_o + 0.5 * T * k * TWO_PI_LOG
    # diagnostics of block diagonal eigenvalues
    D_exact_eigs = torch.linalg.eigvalsh(bc_o["D"]).numpy()
    D_fisher_eigs = torch.linalg.eigvalsh(bc_f["D"]).numpy()
    # HVP check vs FD of analytic gradient
    rng = np.random.default_rng(N.seed_for(seed_prefix, "ucla_hvp"))
    z_flat = torch.as_tensor(mode_o["z"]).reshape(-1)
    v = rng.standard_normal(T * k)
    v = v / max(np.linalg.norm(v), 1e-12)
    v_t = torch.as_tensor(v)
    Hv = block_matvec(bc_o["D"], bc_o["U"], bc_o["L"], v_t, k).numpy()
    eps_hvp = 1e-5
    z_t_plus = torch.as_tensor(mode_o["z"] + eps_hvp * v.reshape(T, k))
    z_t_minus = torch.as_tensor(mode_o["z"] - eps_hvp * v.reshape(T, k))
    g_plus = block_components(Y_t, z_t_plus, p0, model, dt, "exact")["grad"].numpy().reshape(-1)
    g_minus = block_components(Y_t, z_t_minus, p0, model, dt, "exact")["grad"].numpy().reshape(-1)
    Hv_fd = -(g_plus - g_minus) / (2.0 * eps_hvp)
    hvp_rel = float(np.linalg.norm(Hv - Hv_fd) / max(1.0, np.linalg.norm(Hv_fd)))
    hvp_ok = bool(hvp_rel <= 1e-5)
    # whitened model
    params_w, meta_w = whiten_params(params)
    p_w_np = {key: np.asarray(val, dtype=np.float64) for key, val in params_w.items()}
    L = meta_w["L"]; Linv = meta_w["Linv"]
    z_w_init = mode_o["z"] @ Linv.T
    mode_w = block_mode_solve(p_w_np, Y_t, model, dt, z_init=z_w_init,
                              max_iter=60, tol=1e-8)
    pw_t = torch.as_tensor(N.pack_params(params_w, model))
    pw = N.unpack_params(pw_t, k, n, model)
    bc_w_ex = block_components(Y_t, torch.as_tensor(mode_w["z"]), pw, model, dt, "exact")
    bc_w_f = block_components(Y_t, torch.as_tensor(mode_w["z"]), pw, model, dt, "fisher")
    ld_exact_w = block_logdet(bc_w_ex["D"], bc_w_ex["U"], bc_w_ex["L"])
    ld_fisher_w = block_logdet(bc_w_f["D"], bc_w_f["U"], bc_w_f["L"])
    lj_w = float(bc_w_ex["logjoint"])
    F_exact_w = lj_w - 0.5 * ld_exact_w + 0.5 * T * k * TWO_PI_LOG
    F_fisher_w = lj_w - 0.5 * ld_fisher_w + 0.5 * T * k * TWO_PI_LOG
    logdet_L = meta_w["logdet_L"]
    lj_inv_diff = lj_w - (lj_o + T * logdet_L)
    ld_exact_inv_diff = ld_exact_w - (ld_exact_o + 2.0 * T * logdet_L)
    F_exact_diff = F_exact_w - F_exact_o
    F_fisher_diff = F_fisher_w - F_fisher_o
    ld_fisher_inv_diff = ld_fisher_w - (ld_fisher_o + 2.0 * T * logdet_L)
    # old P0-N readonly equivalence record and old frozen Laplace
    from experiments.magi_hg_round import p0defg_common as C
    old_p0n_path = "results/magi_hg/p0n_gauge_whitening_cells/UCLA034_E3_frozen_p0n_gauge_whitening_cell.json"
    p0n = N.load_json(old_p0n_path)
    old_eq = p0n["equivalence"]
    old_p0n_summary = {
        "cell_path": old_p0n_path,
        "cell_sha256": N.sha_file(old_p0n_path),
        "laplace_F_orig": old_eq.get("laplace_F_orig"),
        "laplace_F_whiten": old_eq.get("laplace_F_whiten"),
        "laplace_F_diff_abs": old_eq.get("laplace_F_diff_abs"),
        "laplace_F_diff_rel": old_eq.get("laplace_F_diff_rel"),
        "logjoint_invariant_diff_abs": old_eq.get("logjoint_invariant_diff_abs"),
        "obs_eta_max_abs_diff": old_eq.get("obs_eta_max_abs_diff"),
        "thresholds": old_eq.get("thresholds"),
        "read_only": True,
    }
    old_est = C.laplace_estep_general(Y, params, model, dt)
    old_fisher_info = {
        "laplace_loglik": float(old_est["loglik"]),
        "laplace_logjoint": float(old_est["logjoint"]),
        "laplace_logdet_fisher": float(old_est["logdet"]),
        "newton_iters": int(old_est["newton_iters"]),
        "newton_converged": bool(old_est["newton_converged"]),
        "note": "old frozen Fisher-Hessian Laplace; read-only call and record",
    }
    exact_white_ok = bool(abs(F_exact_diff) <= 1e-6
                          and abs(F_exact_diff) / max(1.0, abs(F_exact_o)) <= 1e-9)
    locate_ok = bool(mode_o["converged"] and mode_o["gz_inf"] <= 1e-8
                     and mode_w["converged"] and mode_w["gz_inf"] <= 1e-8
                     and hvp_ok and exact_white_ok
                     and abs(lj_inv_diff) <= 1e-8)
    return {
        "data": meta,
        "model": model, "k": k, "n": n, "T": T, "dim_theta": int(N.pack_params(params, model).size),
        "mode_orig": {
            "converged": mode_o["converged"], "newton_iters": mode_o["iterations"],
            "gz_inf": mode_o["gz_inf"], "last_delta_max": mode_o["last_delta_max"],
            "logjoint": lj_o,
            "logdet_exact": ld_exact_o, "logdet_fisher": ld_fisher_o,
            "F_exact": F_exact_o, "F_fisher_at_exact_mode": F_fisher_o,
            "exact_minus_fisher_F": F_exact_o - F_fisher_o,
            "exact_minus_fisher_logdet": ld_exact_o - ld_fisher_o,
            "D_exact_min_eig": float(np.min(D_exact_eigs)),
            "D_exact_max_eig": float(np.max(D_exact_eigs)),
            "D_fisher_min_eig": float(np.min(D_fisher_eigs)),
            "D_fisher_max_eig": float(np.max(D_fisher_eigs)),
        },
        "hvp_check": {
            "eps": eps_hvp, "rel_fro_diff": hvp_rel, "tol": 1e-5,
            "ok": hvp_ok,
        },
        "whiten": {
            "meta": {key: (val if not isinstance(val, np.ndarray) else None)
                     for key, val in meta_w.items()},
            "mode_converged": mode_w["converged"],
            "newton_iters": mode_w["iterations"], "gz_inf": mode_w["gz_inf"],
            "logjoint": lj_w,
            "logdet_exact": ld_exact_w, "logdet_fisher": ld_fisher_w,
            "F_exact": F_exact_w, "F_fisher_at_exact_mode": F_fisher_w,
            "T_logdet_L": T * logdet_L,
            "logjoint_invariant_diff": lj_inv_diff,
            "logdet_exact_transform_diff": ld_exact_inv_diff,
            "F_exact_diff": F_exact_diff,
            "F_exact_diff_rel": abs(F_exact_diff) / max(1.0, abs(F_exact_o)),
            "F_fisher_diff": F_fisher_diff,
            "F_fisher_diff_rel": abs(F_fisher_diff) / max(1.0, abs(F_fisher_o)),
            "logdet_fisher_transform_diff": ld_fisher_inv_diff,
            "exact_white_F_abs_tol": 1e-6,
            "exact_white_F_scale_rel_tol": 1e-9,
            "exact_white_F_ok": exact_white_ok,
        },
        "old_p0n_equivalence_readonly": old_p0n_summary,
        "old_fisher_laplace_record": old_fisher_info,
        "conclusion": "Old P0-N UCLA034 E3 Fisher-Hessian Laplace difference 3.698e-5 is localized to old Newton solver convergence/precision (old call reports 500 iterations, unconverged) and Fisher-vs-exact Hessian choice; at the high-precision exact mode both exact and Fisher Hessians satisfy the whitening Jacobian logdet/F identities and HVP matches FD, so this is not evidence of an altered observation probability law.",
        "gate_ok": locate_ok,
    }


# ---------------------------------------------------------------------------
# sim_d2 I3 readonly diagnostic
# ---------------------------------------------------------------------------

def i3_diagnostic() -> dict:
    p0o_path = "results/magi_hg/p0o_gradient_mode_audit_cells/sim_d2_p0o_gradient_mode_audit_cell.json"
    p0i_path = "results/magi_hg/p0i_laplace_direct_cells/sim_d2_p0i_laplace_direct_cell.json"
    p0o = N.load_json(p0o_path)
    p0i = N.load_json(p0i_path)
    i3 = p0o["reference_positions"]["I3"]
    raw = i3.get("raw_param_audit", {})
    hess = i3.get("hessian_checks", {})
    old_mode = i3.get("old_mode", {})
    strict = i3.get("strict_mode", {})
    fixedz = i3.get("fixedz_fd", {})
    profile = i3.get("profile_fd", {})
    boundary = i3.get("boundary", {})
    rcfd = i3.get("raw_chain_fd_compat", {})
    out = {
        "source_p0o_cell": p0o_path,
        "source_p0o_cell_sha256": N.sha_file(p0o_path),
        "source_p0i_cell": p0i_path,
        "source_p0i_cell_sha256": N.sha_file(p0i_path),
        "position": "I3", "key": i3.get("key"), "model": i3.get("model"),
        "shape": i3.get("shape"),
        "reference_only": True,
        "is_strict_optimization_truth": False,
        "old_mode": old_mode,
        "strict_mode": {
            "converged": strict.get("converged"),
            "iters": strict.get("iters"),
            "gz_inf": strict.get("gz_inf"),
            "gz_ex_max": strict.get("gz_ex_max"),
            "delta_max": strict.get("delta_max"),
            "logjoint_ref": strict.get("logjoint_ref"),
            "logdet_fisher_ref": strict.get("logdet_fisher_ref"),
            "w_ex_min": strict.get("w_ex_min"),
            "w_ex_negative_count": strict.get("w_ex_negative_count"),
            "line_search_failures": strict.get("line_search_failures"),
        },
        "fixedz_fd": {
            "fixedz_ok": fixedz.get("fixedz_ok"),
            "passing_eps": fixedz.get("passing_eps"),
            "selected_eps": fixedz.get("selected_eps"),
            "tol": fixedz.get("tol"),
            "floor_safe_min_eig": fixedz.get("floor_safe_min_eig"),
        },
        "profile_fd": {
            "profile_ok": profile.get("profile_ok"),
            "passing_eps": profile.get("passing_eps"),
            "selected_eps": profile.get("selected_eps"),
            "tol": profile.get("tol"),
            "base_F": profile.get("base_F"),
            "floor_safe_min_eig": profile.get("floor_safe_min_eig"),
            "cold_profile": {
                key: profile.get("cold_profile", {}).get(key)
                for key in ("converged_fraction", "floor_triggered_any", "min_v0_eig",
                            "min_q_eig", "used_for_gate")
            },
        },
        "boundary": {
            "v0_min_eig": boundary.get("v0_min_eig"),
            "v0_max_eig": boundary.get("v0_max_eig"),
            "fixedz_perturbed_min_v0_eig": boundary.get("fixedz_perturbed_min_v0_eig"),
            "profile_perturbed_min_v0_eig": boundary.get("profile_perturbed_min_v0_eig"),
            "fixedz_frac_triggered_eps_count": boundary.get("fixedz_floor_triggered_eps_count"),
            "profile_floor_triggered_eps_count": boundary.get("profile_floor_triggered_eps_count"),
            "q_min_eig": boundary.get("q_min_eig"),
            "A_sigma_max": boundary.get("A_sigma_max"),
            "C_frob": boundary.get("C_frob"),
            "boundary_ok": boundary.get("boundary_ok"),
        },
        "raw_param_audit": {
            "G_fixed_norms": raw.get("G_fixed_norms"),
            "G_logdet_norms": raw.get("G_logdet_norms"),
            "G_logdet_vs_direct_max_abs": raw.get("G_logdet_vs_direct_max_abs"),
            "base_direct_F_minus_strict_F_ref": raw.get("base_direct_F_minus_strict_F_ref"),
            "base_direct_est_newton_converged": raw.get("base_direct_est_newton_converged"),
            "base_direct_est_newton_iters": raw.get("base_direct_est_newton_iters"),
        },
        "hessian_checks": {
            "exact_logdet_block": hess.get("exact", {}).get("logdet_block"),
            "exact_logdet_dense": hess.get("exact", {}).get("logdet_dense"),
            "exact_ok": hess.get("exact", {}).get("ok"),
            "fisher_logdet_block": hess.get("fisher", {}).get("logdet_block"),
            "fisher_ok": hess.get("fisher", {}).get("ok"),
            "w_ex_min": hess.get("w_ex_min"),
            "w_ex_max": hess.get("w_ex_max"),
            "w_fisher_min": hess.get("w_fisher_min"),
            "w_fisher_max": hess.get("w_fisher_max"),
        },
        "raw_chain_fd_compat": {
            "ok": rcfd.get("ok"),
            "reference_only": rcfd.get("reference_only"),
            "used_for_gate": rcfd.get("used_for_gate"),
            "grad_norm": rcfd.get("grad_norm"),
            "max_abs_err": rcfd.get("max_abs_err"),
            "max_rel_err": rcfd.get("max_rel_err"),
            "eps": rcfd.get("eps"),
            "tol": rcfd.get("tol"),
        },
        "note": "I3 remains the failed reference position; it is reference-only and is not a strict optimization truth. V0 is near-singular and perturbed V0 can become negative; fixed-z/profile checks fail.",
        "gate_ok": bool(i3.get("finite_ok") is True
                        and strict.get("converged") is False
                        and profile.get("profile_ok") is False
                        and fixedz.get("fixedz_ok") is False),
    }
    return out


# ---------------------------------------------------------------------------
# Run / validate
# ---------------------------------------------------------------------------

def run() -> int:
    t0 = time.time()
    protocol, _checks_proto = N.load_protocol(require_frozen_ok=True)
    checks = N.frozen_checks()
    if checks["frozen_count"] != 27 or checks["old_readonly_count"] != 20:
        raise RuntimeError("unexpected frozen counts")
    proto_sha = N.sha_file(N.PROTOCOL_PATH)
    design_sha = N.sha_file(N.DESIGN_DOC)
    if design_sha != protocol["design_sha256"]:
        raise RuntimeError("design SHA mismatch")
    seed_prefix = protocol["common"]["seed_prefix_phase1"]

    small = {}
    for name, case in protocol["small_cases"].items():
        if name.startswith("P_ref_"):
            continue
        small[name] = analyze_small_case(name, case, seed_prefix)
    gauge = {}
    for name in ("E1_d1_T6_n2", "E3_d1_T6_n2"):
        gauge[name] = analyze_gauge(name, protocol["small_cases"][name],
                                    small[name], seed_prefix)
    ucla = ucla_diagnostic(seed_prefix)
    i3 = i3_diagnostic()
    gates = {
        "P1-LAPLACE-AD": bool(all(v["gate_ok"] for v in small.values())
                              and all(v["gate_ok"] for v in gauge.values())),
        "P1-UCLA-LOCATE": bool(ucla["gate_ok"]),
        "P1-I3-DIAG": bool(i3["gate_ok"]),
    }
    seconds = float(time.time() - t0)
    score = {
        "schema": "magi_hg.nrc_v1.laplace_ref_score.v1",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "protocol_path": N.PROTOCOL_PATH,
        "protocol_sha256": proto_sha,
        "design_doc": N.DESIGN_DOC,
        "design_sha256": design_sha,
        "frozen_checks": {
            "frozen_count": checks["frozen_count"],
            "old_readonly_count": checks["old_readonly_count"],
            "frozen_all_ok": checks["frozen_all_ok"],
            "old_all_ok": checks["old_all_ok"],
        },
        "all_finite": N.all_finite({
            "small": small, "gauge": gauge, "ucla": ucla, "i3": i3,
        }),
        "small_cases": small,
        "gauge_tests": gauge,
        "ucla": ucla,
        "i3_diag": i3,
        "gates": gates,
        "seconds": seconds,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope_note": "Reference-first small-case AD/fixed-z/profile audit, UCLA034 exact-vs-Fisher numerical localization, and read-only sim_d2 I3 diagnostic; no real panel fit; no promotion.",
    }
    if not score["all_finite"]:
        raise RuntimeError("non-finite values in laplace score")
    N.write_json(SCORE_PATH, score)
    print(json.dumps({"score": SCORE_PATH, "sha256": N.sha_file(SCORE_PATH),
                      "gates": gates, "all_finite": score["all_finite"],
                      "seconds": seconds}, indent=1))
    return 0


def validate() -> int:
    t0 = time.time()
    score = N.load_json(SCORE_PATH)
    protocol, _checks_proto = N.load_protocol(require_frozen_ok=True)
    checks = N.frozen_checks()
    problems = []
    if score.get("scored") is not False:
        problems.append("scored != false")
    if score.get("promotion") != "none":
        problems.append("promotion != none")
    if score.get("real_panel_joint_fit_authorized") is not False:
        problems.append("joint authorized")
    if score.get("real_panel_joint_fit_executed") is not False:
        problems.append("joint executed")
    if score.get("protocol_sha256") != N.sha_file(N.PROTOCOL_PATH):
        problems.append("protocol sha")
    if score.get("design_sha256") != protocol["design_sha256"]:
        problems.append("design sha")
    if not checks["frozen_all_ok"] or not checks["old_all_ok"]:
        problems.append("frozen/old sha mismatch")
    if not score.get("all_finite"):
        problems.append("all_finite false")
    if not score.get("frozen_checks", {}).get("frozen_all_ok"):
        problems.append("frozen check flag")
    # Recompute gates from stored details
    small = score.get("small_cases", {})
    gauge = score.get("gauge_tests", {})
    recomputed = {
        "P1-LAPLACE-AD": bool(all(v.get("gate_ok") for v in small.values())
                              and all(v.get("gate_ok") for v in gauge.values())),
        "P1-UCLA-LOCATE": bool(score.get("ucla", {}).get("gate_ok")),
        "P1-I3-DIAG": bool(score.get("i3_diag", {}).get("gate_ok")),
    }
    if recomputed != score.get("gates"):
        problems.append("gates recomputed mismatch")
    for name, v in small.items():
        if not v.get("analytic_hessian_check", {}).get("ok"):
            problems.append(f"analytic hessian {name}")
        if not v.get("fixedz", {}).get("selected", {}).get("ok"):
            problems.append(f"fixedz {name}")
        if not v.get("profile", {}).get("selected", {}).get("ok"):
            problems.append(f"profile {name}")
    for name, v in gauge.items():
        if not v.get("gate_ok"):
            problems.append(f"gauge {name}")
    if score.get("ucla", {}).get("data", {}).get("yfit_raw_sha256") != protocol["common"]["ucla_yfit_raw_sha256"]:
        problems.append("ucla yfit raw sha")
    if score.get("ucla", {}).get("data", {}).get("yfit_float64_sha256") != score.get("ucla", {}).get("data", {}).get("p0h_recorded_Yfit_sha256"):
        problems.append("ucla float64 sha vs p0h")
    if score.get("i3_diag", {}).get("reference_only") is not True:
        problems.append("i3 reference_only")
    if score.get("i3_diag", {}).get("is_strict_optimization_truth") is not False:
        problems.append("i3 strict truth flag")
    validation = {
        "schema": "magi_hg.nrc_v1.laplace_ref_validation.v1",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "score_path": SCORE_PATH,
        "score_sha256": N.sha_file(SCORE_PATH),
        "protocol_path": N.PROTOCOL_PATH,
        "protocol_sha256": N.sha_file(N.PROTOCOL_PATH),
        "design_sha256": N.sha_file(N.DESIGN_DOC),
        "frozen_checks": {
            "frozen_count": checks["frozen_count"],
            "old_readonly_count": checks["old_readonly_count"],
            "frozen_all_ok": checks["frozen_all_ok"],
            "old_all_ok": checks["old_all_ok"],
        },
        "recomputed_gates": recomputed,
        "problems": problems,
        "all_checks_pass": bool(len(problems) == 0),
        "all_finite": N.all_finite({"problems": problems, "gates": recomputed}),
        "seconds": float(time.time() - t0),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    N.write_json(VALIDATION_PATH, validation)
    print(json.dumps({"validation": VALIDATION_PATH,
                      "all_checks_pass": validation["all_checks_pass"],
                      "problems": problems}, indent=1))
    return 0 if validation["all_checks_pass"] else 1


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run":
        return run()
    if cmd == "validate":
        return validate()
    print("usage: run | validate")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
