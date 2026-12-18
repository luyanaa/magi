"""Shared deterministic helpers for P0-D/E/F/G new artifacts.

Read-only with respect to all frozen P0/P1 archives.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import expit, gammaincc, gammaln, logsumexp

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds as m6

PROTOCOL_PATH = "results/magi_hg/p0defg_protocol.json"
PROTOCOL_SHA256 = "5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2"
DESIGN_DOC = "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md"
DESIGN_DOC_SHA256 = "ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6"
PROTOCOL_SCHEMA = "magi_hg.p0defg.protocol.v1"

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
PRIORITY_ANIMALS = ("CSH_ZAD_029", "KS094")
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
ORIGINS = tuple(480 + 4 * i for i in range(48))
HORIZON = 8
H1S = 4
H2S = 8
N_GRID = 200
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = (1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24,
        25, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39)
TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
NLL_FLOOR = 1e-300
ETA_CLIP = 40.0
SEED_PREFIX = "magi_hg.p0defg.v1|"
TWO_PI_LOG = math.log(2.0 * math.pi)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha_file(rel: str) -> str:
    return hashlib.sha256((contract.ROOT / rel).read_bytes()).hexdigest()


def load_json(rel: str) -> dict:
    path = contract.ROOT / rel
    require(path.is_file(), f"missing file: {rel}")
    return json.loads(path.read_text(encoding="utf-8"))


def json_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_native(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    return obj


def write_json(rel: str, obj: Any) -> None:
    path = contract.ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(json_native(obj), indent=1, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def all_finite(obj: Any) -> bool:
    if isinstance(obj, dict):
        return all(all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_finite(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, (str, bool, int, np.integer, np.bool_)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    return True


def seed_for(*parts: Any) -> int:
    payload = SEED_PREFIX + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def verify_protocol() -> tuple[dict, dict]:
    raw = (contract.ROOT / PROTOCOL_PATH).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256, "protocol sha mismatch")
    proto = json.loads(raw.decode("utf-8"))
    refs = proto.get("references", {})
    mismatch = []
    for k, rec in refs.items():
        path = rec.get("path", "")
        if not path or sha_file(path) != rec.get("sha256"):
            mismatch.append(k)
    checks = {
        "schema": proto.get("schema") == PROTOCOL_SCHEMA,
        "physical_sha": hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256,
        "design_doc": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha": proto.get("design_doc_sha256") == DESIGN_DOC_SHA256,
        "design_file_sha": sha_file(DESIGN_DOC) == DESIGN_DOC_SHA256,
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
        "refs_match": len(mismatch) == 0,
        "joint_hold": proto.get("scope", {}).get("real_panel_joint_fit_authorized") is False
        and proto.get("scope", {}).get("real_panel_joint_fit_executed") is False,
    }
    info = {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "references_count": len(refs),
        "references_mismatch": mismatch,
        "design_sha256": proto.get("design_doc_sha256"),
    }
    return proto, info


# ---------------------------------------------------------------------------
# Link functions and emission likelihoods
# ---------------------------------------------------------------------------

def link_eval(eta: np.ndarray, link: str, lmax: float = 500.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (g, log_g, dlogg_deta, d2logg_deta2) for positive link g(eta)."""
    raw = np.asarray(eta, dtype=np.float64)
    if link == "softplus":
        # Softplus grows linearly for large eta (needed when observed counts
        # exceed dt * ETA_CLIP); clipping eta at 40 destroys the link tail and
        # creates inconsistent gradients.  Evaluate stably without clipping.
        e = raw
        pos = e > 0.0
        g = np.empty_like(e)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            g[pos] = e[pos] + np.log1p(np.exp(-e[pos]))
            g[~pos] = np.log1p(np.exp(e[~pos]))
        logg = np.empty_like(e)
        mid = (e > -30.0) & (e <= 30.0)
        logg[mid] = np.log(g[mid])
        logg[e > 30.0] = np.log(e[e > 30.0])
        logg[e <= -30.0] = e[e <= -30.0]
        s = expit(e)
        lo = e < -30.0
        l1 = np.empty_like(e)
        l2 = np.empty_like(e)
        l1[lo] = 1.0
        l2[lo] = 0.0
        hi = ~lo
        gs = np.maximum(g[hi], 1e-300)
        l1[hi] = s[hi] / gs
        l2[hi] = s[hi] * (1.0 - s[hi]) / gs - l1[hi] * l1[hi]
        return g, logg, l1, l2
    e = np.clip(raw, -ETA_CLIP, ETA_CLIP)
    if link == "exp":
        g = np.exp(e)
        return g, e, np.ones_like(e), np.zeros_like(e)
    if link == "bounded":
        s = 1.0 / (1.0 + np.exp(-e))
        g = lmax * s
        l1 = 1.0 - s
        l2 = -s * (1.0 - s)
        return g, math.log(lmax) + np.log(s), l1, l2
    raise ValueError(f"unknown link {link}")


def emission_terms(Y: np.ndarray, eta: np.ndarray, family: str, link: str, dt: float,
                   r: np.ndarray | None = None, lmax: float = 500.0) -> dict:
    """Elementwise emission loglik, eta-gradient, Fisher weight, mean lambda."""
    y = np.asarray(Y, dtype=np.float64)
    raw = np.asarray(eta, dtype=np.float64)
    e = raw if link == "softplus" else np.clip(raw, -ETA_CLIP, ETA_CLIP)
    g, logg, l1, l2 = link_eval(e, link, lmax)
    lam = dt * g
    if family == "poisson":
        logp = y * (math.log(dt) + logg) - lam - gammaln(y + 1.0)
        grad = (y - lam) * l1
        wgt = lam * l1 * l1
    elif family == "nb":
        require(r is not None, "NB r missing")
        rr = np.asarray(r, dtype=np.float64)[None, :]
        logp = (gammaln(y + rr) - gammaln(rr) - gammaln(y + 1.0)
                + rr * np.log(rr) + y * (math.log(dt) + logg - np.log(rr + lam))
                - rr * np.log(rr + lam))
        grad = rr * (y - lam) / (rr + lam) * l1
        wgt = rr * lam / (rr + lam) * l1 * l1
    else:
        raise ValueError(family)
    return {"logp": logp, "grad_eta": grad, "weight": wgt, "lam": lam, "g": g}


def gyro_logjoint_general(Y: np.ndarray, z: np.ndarray, params: dict, model: str, dt: float) -> float:
    link, family = model_link_family(model)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    eta = z @ C.T + b[None, :]
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    et = emission_terms(Y, eta, family, link, dt, r)
    obs = float(np.sum(et["logp"]))
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    T = z.shape[0]
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    diff0 = z[0] - mu0
    lp = -0.5 * (k * TWO_PI_LOG + float(np.linalg.slogdet(V0)[1]) + float(diff0 @ V0inv @ diff0))
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
        q = float(np.sum((R @ Qinv) * R))
        lp += -0.5 * ((T - 1) * (k * TWO_PI_LOG + float(np.linalg.slogdet(Q)[1])) + q)
    return obs + lp


def model_link_family(model: str) -> tuple[str, str]:
    if model == "E0":
        return "exp", "poisson"
    if model == "E1":
        return "softplus", "poisson"
    if model == "E2":
        return "bounded", "poisson"
    if model == "E3":
        return "softplus", "nb"
    if model == "E4":
        return "exp", "poisson"
    raise ValueError(model)


def projection_penalty(params: dict, reg: float) -> float:
    if reg <= 0.0:
        return 0.0
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    C = np.asarray(params["C"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    Pinf = 0.5 * (Pinf + Pinf.T)
    return float(0.5 * reg * np.sum(np.einsum("ui,ij,uj->u", C, Pinf, C)))


def _block_banded_solve(D: np.ndarray, E: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a symmetric block-tridiagonal system (lower-offdiag = E[t].T) fast."""
    T, k, _ = D.shape
    n = T * k
    ab = np.zeros((2 * k, n), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1):
            ab[i - j, j::k] = D[:, i, j]
    if T > 1:
        cols = np.arange(T - 1, dtype=np.int64) * k
        for i in range(k):
            for j in range(k):
                ab[k + j - i, cols + i] = E[:, i, j]
    chol = cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)
    x = cho_solve_banded((chol, True), np.asarray(rhs, dtype=np.float64).reshape(-1),
                         check_finite=False)
    return x.reshape(T, k)


def laplace_estep_general(Y: np.ndarray, params: dict, model: str, dt: float,
                          z_init: np.ndarray | None = None, max_newton: int = 500,
                          tol: float = 1e-9, lmax: float = 500.0) -> dict:
    link, family = model_link_family(model)
    Y = np.asarray(Y, dtype=np.float64)
    T, n = Y.shape
    A = np.asarray(params["A"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    ATQinvA = m6._sym(A.T @ Qinv @ A)
    Eblock = -A.T @ Qinv
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    z = np.zeros((T, k)) if z_init is None else np.array(z_init, dtype=np.float64, copy=True)
    f_cur = gyro_logjoint_general(Y, z, params, model, dt)
    conv = False
    nit = 0
    for nit in range(1, max_newton + 1):
        eta = z @ C.T + b[None, :]
        et = emission_terms(Y, eta, family, link, dt, r, lmax)
        grad_obs = et["grad_eta"] @ C
        w = np.maximum(et["weight"], 0.0)
        D = np.einsum("tu,ui,uj->tij", w, C, C, optimize=True)
        D = 0.5 * (D + np.swapaxes(D, 1, 2))
        if T > 1:
            D[:-1] += ATQinvA[None]
            D[1:] += Qinv[None]
        D[0] += V0inv
        E = np.broadcast_to(Eblock, (max(T - 1, 0), k, k))
        grad = grad_obs.copy()
        grad[0] += -V0inv @ (z[0] - mu0)
        if T > 1:
            R = z[1:] - z[:-1] @ A.T
            RQ = R @ Qinv
            grad[:-1] += RQ @ A
            grad[1:] -= RQ
        try:
            delta = _block_banded_solve(D, E, grad)
        except Exception:
            Ls, Ys, _, _ = m6._block_factor(D, E, need_inv=False)
            delta = m6._block_solve(Ls, Ys, E, grad)
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite E-step Newton delta")
        if float(np.max(np.abs(delta))) < tol:
            z = z + delta
            f_cur = gyro_logjoint_general(Y, z, params, model, dt)
            conv = True
            break
        gd = float(np.sum(grad * delta))
        step = 1.0
        accepted = False
        for _ in range(25):
            z_try = z + step * delta
            f_try = gyro_logjoint_general(Y, z_try, params, model, dt)
            if f_try >= f_cur + 1e-4 * step * gd or f_try >= f_cur:
                z = z_try
                f_cur = f_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            z = z + step * delta
            f_cur = gyro_logjoint_general(Y, z, params, model, dt)
        if float(np.max(np.abs(step * delta))) < tol:
            conv = True
            break
    # Final Hessian at mode
    eta = z @ C.T + b[None, :]
    et = emission_terms(Y, eta, family, link, dt, r, lmax)
    w = np.maximum(et["weight"], 0.0)
    D = np.einsum("tu,ui,uj->tij", w, C, C, optimize=True)
    if T > 1:
        D[:-1] += ATQinvA[None]
        D[1:] += Qinv[None]
    D[0] += V0inv
    E = np.broadcast_to(Eblock, (max(T - 1, 0), k, k))
    Ls, Ys, invS, logdet = m6._block_factor(D, E, need_inv=True)
    Sigma, cross = m6._block_cov(invS, Ys)
    logjoint = gyro_logjoint_general(Y, z, params, model, dt)
    ll = logjoint - 0.5 * logdet + 0.5 * T * k * TWO_PI_LOG
    return {
        "mode": z, "Sigma": Sigma, "cross": cross,
        "loglik": float(ll), "logjoint": float(logjoint),
        "logdet": float(logdet), "newton_iters": int(nit),
        "newton_converged": bool(conv),
        "min_sigma_eig": float(np.min(np.linalg.eigvalsh(Sigma))) if np.isfinite(Sigma).all() else -math.inf,
    }


def _emission_mstep(Y: np.ndarray, m: np.ndarray, params: dict, model: str, dt: float,
                    lmax: float = 500.0, reg: float = 0.0,
                    m_inner: int = 60, m_tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    link, family = model_link_family(model)
    T, n = Y.shape
    k = m.shape[1]
    C_old = np.asarray(params["C"], dtype=np.float64)
    b_old = np.asarray(params["b"], dtype=np.float64)
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    Pinf = None
    if model == "E4" and reg > 0.0:
        A = np.asarray(params["A"], dtype=np.float64)
        Q = m6._sym_floor(params["Q"], 1e-12)
        Pinf = solve_discrete_lyapunov(A, Q)
        Pinf = 0.5 * (Pinf + Pinf.T)
    C_new = C_old.copy()
    b_new = b_old.copy()
    for u in range(n):
        y = Y[:, u]

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            c = theta[:k]
            bb = theta[k]
            eta = m @ c + bb
            et = emission_terms(y[:, None], eta[:, None], family, link, dt,
                                None if r is None else r[u:u + 1], lmax)
            val = float(np.sum(et["logp"]))
            ge = et["grad_eta"][:, 0]
            gc = m.T @ ge
            gb = float(np.sum(ge))
            if Pinf is not None:
                Pc = Pinf @ c
                val -= 0.5 * reg * float(c @ Pc)
                gc = gc - reg * Pc
            return -val, -np.concatenate([gc, [gb]])

        x0 = np.concatenate([C_old[u], [b_old[u]]])
        res = minimize(obj, x0, jac=True, method="L-BFGS-B",
                       bounds=[(-30.0, 30.0)] * k + [(-40.0, 40.0)],
                       options={"maxiter": int(m_inner), "ftol": 1e-12, "gtol": float(m_tol)})
        if np.isfinite(res.x).all() and np.isfinite(res.fun):
            C_new[u] = res.x[:k]
            b_new[u] = res.x[k]
    return C_new, b_new


def mstep_general(Y: np.ndarray, est: dict, params: dict, model: str, dt: float,
                  cfg: dict) -> dict:
    m = est["mode"]
    Sig = est["Sigma"]
    cross = est["cross"]
    T, n = Y.shape
    k = m.shape[1]
    ridge = float(cfg.get("ridge", 1e-6))
    floor = max(ridge, 1e-8)
    Ezz = Sig + np.einsum("ti,tj->tij", m, m, optimize=True)
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    Exy = cross.sum(axis=0) + m[:-1].T @ m[1:]
    Syx = Exy.T
    A = np.linalg.solve(Sxx + ridge * np.eye(k), Syx.T).T
    A = m6._cap_spectral(A, float(cfg.get("spectral_cap", 0.995)))
    Q_raw = (Syy - Syx @ A.T - A @ Syx.T + A @ Sxx @ A.T) / float(T - 1)
    Q = m6._sym_floor(Q_raw, floor)
    mu0 = m[0].copy()
    V0 = m6._sym_floor(Sig[0], floor)
    reg = float(cfg.get("e4_reg", 0.0)) if model == "E4" else 0.0
    C_new, b_new = _emission_mstep(Y, m, params, model, dt,
                                   float(cfg.get("lmax", 500.0)), reg,
                                   int(cfg.get("m_inner", 60)), float(cfg.get("m_tol", 1e-6)))
    out = {"A": A, "Q": Q, "mu0": mu0, "V0": V0, "C": C_new, "b": b_new}
    if "r" in params:
        out["r"] = np.array(params["r"], dtype=np.float64, copy=True)
    # Exact gauge normalization (preserves eta and Gaussian distributions).
    Ezz_mean = float(np.mean(np.trace(Sig, axis1=1, axis2=2)) + np.mean(np.sum(m * m, axis=1)))
    if np.isfinite(Ezz_mean) and Ezz_mean > 1e-12:
        s = float(np.sqrt(k / Ezz_mean))
        if s > 0.0 and np.isfinite(s):
            out["Q"] = m6._sym_floor(out["Q"] * (s * s), floor)
            out["V0"] = m6._sym_floor(out["V0"] * (s * s), floor)
            out["mu0"] = out["mu0"] * s
            out["C"] = out["C"] / s
    return out


def interpolate_params(p0: dict, p1: dict, alpha: float) -> dict:
    out = {}
    for key in ("A", "Q", "mu0", "V0", "C", "b"):
        out[key] = (1.0 - alpha) * np.asarray(p0[key], dtype=np.float64) + alpha * np.asarray(p1[key], dtype=np.float64)
    out["Q"] = 0.5 * (out["Q"] + out["Q"].T)
    out["V0"] = 0.5 * (out["V0"] + out["V0"].T)
    if "r" in p0:
        out["r"] = (1.0 - alpha) * np.asarray(p0["r"], dtype=np.float64) + alpha * np.asarray(p1["r"], dtype=np.float64)
    return out


def generalized_objective(Y: np.ndarray, params: dict, model: str, dt: float, reg: float = 0.0) -> tuple[float, dict]:
    est = laplace_estep_general(Y, params, model, dt)
    return float(est["loglik"] - projection_penalty(params, reg if model == "E4" else 0.0)), est


def init_general(Y: np.ndarray, k: int, model: str, dt: float, lmax: float = 500.0,
                 rng: np.random.Generator | None = None) -> dict:
    Y = np.asarray(Y, dtype=np.float64)
    T, n = Y.shape
    base = m6.initialize(Y, k, dt, "moment", rng)
    params = {key: np.array(val, dtype=np.float64, copy=True) for key, val in base.items()}
    link, family = model_link_family(model)
    if link != "exp":
        rate = np.maximum(Y.mean(axis=0) / dt, 1e-6)
        # Shift b so that g(b_i + c_i . mu0) approximately matches mean rate,
        # then adjust intercept so average over posterior modes would match.
        z0 = np.asarray(params["mu0"], dtype=np.float64)
        lin = params["C"] @ z0
        for i in range(n):
            target = rate[i]
            if link == "softplus":
                b_lin = math.log(max(math.expm1(min(target, 1e6)), 1e-12))
            else:
                p = min(max(target / lmax, 1e-6), 0.999)
                b_lin = math.log(p / (1.0 - p))
            params["b"][i] = float(np.clip(b_lin - lin[i], -30.0, 30.0))
    if family == "nb":
        mean = Y.mean(axis=0)
        var = Y.var(axis=0)
        denom = np.maximum(var - mean, 0.1 * mean + 1e-3)
        r = np.where(mean > 1e-6, mean * mean / denom, 1.0)
        params["r"] = np.clip(r, 0.1, 100.0)
    return params


def fit_general(Y: np.ndarray, k: int, model: str, dt: float, cfg: dict,
                init_params: dict | None = None, rng: np.random.Generator | None = None) -> dict:
    Y = np.asarray(Y, dtype=np.float64)
    params = (init_general(Y, k, model, dt, float(cfg.get("lmax", 500.0)), rng)
              if init_params is None else {key: np.array(val, dtype=np.float64, copy=True)
                                           for key, val in init_params.items()})
    reg = float(cfg.get("e4_reg", 0.0)) if model == "E4" else 0.0
    max_it = int(cfg.get("max_iterations", 35))
    rel_tol = float(cfg.get("rel_tol", 1e-8))
    history = []
    z_warm = None
    est = laplace_estep_general(Y, params, model, dt, z_init=None)
    F_old = float(est["loglik"] - projection_penalty(params, reg))
    converged = False
    best_F = F_old
    best_params = {key: np.array(val, copy=True) for key, val in params.items()}
    z_warm = est["mode"]
    for it in range(1, max_it + 1):
        est = laplace_estep_general(Y, params, model, dt, z_init=z_warm)
        z_warm = est["mode"]
        F_cur = float(est["loglik"] - projection_penalty(params, reg))
        proposal = mstep_general(Y, est, params, model, dt, cfg)
        # Candidate objective; alpha backtracking keeps monotone acceptance.
        accepted = False
        alpha_used = 0.0
        F_try_full = None
        F_accept = F_cur
        new_params = params
        est_acc = est
        for ai in range(int(cfg.get("alpha_max_halvings", 12)) + 1):
            alpha = 1.0 / (2 ** ai)
            cand = proposal if ai == 0 else interpolate_params(params, proposal, alpha)
            cand["A"] = m6._cap_spectral(cand["A"], float(cfg.get("spectral_cap", 0.995)))
            cand["Q"] = m6._sym_floor(cand["Q"], max(float(cfg.get("ridge", 1e-6)), 1e-8))
            cand["V0"] = m6._sym_floor(cand["V0"], max(float(cfg.get("ridge", 1e-6)), 1e-8))
            try:
                est_try = laplace_estep_general(Y, cand, model, dt, z_init=est["mode"])
                F_try = float(est_try["loglik"] - projection_penalty(cand, reg))
            except Exception:
                F_try = -math.inf
                est_try = None
            if ai == 0:
                F_try_full = F_try
            if math.isfinite(F_try) and F_try >= F_cur:
                accepted = True
                alpha_used = alpha
                new_params = cand
                est_acc = est_try
                F_accept = F_try
                break
        delta_prop = (F_try_full - F_cur) if F_try_full is not None and math.isfinite(F_try_full) else None
        rec = {
            "iter": it,
            "F_before": float(F_cur),
            "F_full_proposal": float(F_try_full) if F_try_full is not None and math.isfinite(F_try_full) else None,
            "proposal_delta": float(delta_prop) if delta_prop is not None else None,
            "alpha": float(alpha_used),
            "accepted": bool(accepted),
            "F_accept": float(F_accept),
            "accepted_delta": float(F_accept - F_cur),
            "newton_converged": bool(est.get("newton_converged")),
            "newton_iters": int(est.get("newton_iters", 0)),
            "min_sigma_eig": float(est.get("min_sigma_eig", float("nan"))),
        }
        history.append(rec)
        if not accepted:
            break
        params = new_params
        if F_accept > best_F:
            best_F = F_accept
            best_params = {key: np.array(val, copy=True) for key, val in params.items()}
        if F_accept - F_cur < rel_tol * max(1.0, abs(F_cur)) and F_accept >= F_cur:
            converged = True
            break
    return {
        "params": best_params,
        "objective": float(best_F),
        "iterations": len(history),
        "converged": bool(converged),
        "history": history,
        "finite": bool(all_finite(best_params)),
    }


# ---------------------------------------------------------------------------
# Deterministic 1D quadrature and exact moment helpers
# ---------------------------------------------------------------------------

def gh_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    u, w = np.polynomial.hermite.hermgauss(int(order))
    return u, w / math.sqrt(math.pi)


def quadrature_marginal_batch(log_mean: np.ndarray, v: np.ndarray, y: np.ndarray,
                               order: int) -> tuple[np.ndarray, np.ndarray]:
    """log q(y|m,v) and E[Y] via Gauss-Hermite; all arrays 1D."""
    m = np.asarray(log_mean, dtype=np.float64)
    vv = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    yy = np.asarray(y, dtype=np.float64)
    u, w = gh_nodes(order)
    sd = np.sqrt(2.0 * vv)
    eta = m[:, None] + sd[:, None] * u[None, :]
    lam = np.exp(np.clip(eta, -700.0, 700.0))
    logp = yy[:, None] * eta - lam - gammaln(yy[:, None] + 1.0)
    logp = logp + np.log(np.maximum(w[None, :], 1e-300))
    logq = logsumexp(logp, axis=1)
    mean = np.sum(lam * w[None, :], axis=1)
    return logq, mean


def quadrature_tail_batch(log_mean: np.ndarray, v: np.ndarray, thresholds: tuple[int, ...],
                          order: int) -> np.ndarray:
    """P(Y >= k | m,v) for each threshold via upper incomplete gamma."""
    m = np.asarray(log_mean, dtype=np.float64)
    vv = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    u, w = gh_nodes(order)
    sd = np.sqrt(2.0 * vv)
    eta = m[:, None] + sd[:, None] * u[None, :]
    lam = np.exp(np.clip(eta, -700.0, 700.0))
    out = np.empty((m.size, len(thresholds)), dtype=np.float64)
    for ki, k in enumerate(thresholds):
        out[:, ki] = np.sum(gammaincc(float(k), lam) * w[None, :], axis=1)
    return out


def adaptive_logprob(log_mean: np.ndarray, v: np.ndarray, y: np.ndarray,
                     orders: tuple[int, ...], tol: float) -> dict:
    vals = []
    for order in orders:
        lq, _ = quadrature_marginal_batch(log_mean, v, y, order)
        vals.append(lq)
        if len(vals) >= 2:
            diff = float(np.max(np.abs(vals[-1] - vals[-2])))
            if diff <= tol:
                return {"logq": vals[-1], "order_used": int(order), "max_refine_diff": diff,
                        "converged": True}
    diff = float(np.max(np.abs(vals[-1] - vals[-2]))) if len(vals) >= 2 else float("inf")
    return {"logq": vals[-1], "order_used": int(orders[-1]), "max_refine_diff": diff,
            "converged": bool(diff <= tol)}


def adaptive_tail(log_mean: np.ndarray, v: np.ndarray, thresholds: tuple[int, ...],
                  orders: tuple[int, ...], tol: float) -> dict:
    vals = []
    for order in orders:
        ar = quadrature_tail_batch(log_mean, v, thresholds, order)
        vals.append(ar)
        if len(vals) >= 2:
            diff = float(np.max(np.abs(vals[-1] - vals[-2])))
            if diff <= tol:
                return {"tail": vals[-1], "order_used": int(order), "max_refine_diff": diff,
                        "converged": True}
    diff = float(np.max(np.abs(vals[-1] - vals[-2]))) if len(vals) >= 2 else float("inf")
    return {"tail": vals[-1], "order_used": int(orders[-1]), "max_refine_diff": diff,
            "converged": bool(diff <= tol)}
