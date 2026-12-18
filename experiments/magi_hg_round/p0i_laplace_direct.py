"""MAGI-HG P0-I: Laplace direct-objective optimization audit (I0/I1/I2/I3).

New module only; all frozen files are read-only.  Parameters are mapped from
unconstrained raw coordinates to a bounded spectral-radius Gaussian model, and
the Laplace objective is differentiated analytically (implicit envelope theorem)
with a finite-difference audit including the log-det term and mu0.
"""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from experiments.magi_hg_round import m6_plds as m6
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0g_optimizer_audit as G
from experiments.magi_hg_round import p0hij_common as H

SCHEMA_CELL = "magi_hg.p0i.cell.v1"
SCHEMA_SCORE = "magi_hg.p0i.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0i.validation.v1"
CELL_DIR = "results/magi_hg/p0i_laplace_direct_cells"
SCORE_PATH = "results/magi_hg/p0i_laplace_direct_score.json"
VALIDATION_PATH = "results/magi_hg/p0i_laplace_direct_validation.json"
DT = H.DT
LMAX = H.LMAX
PARAM_KEYS = ("A", "Q", "V0", "mu0", "C", "b")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sym(M) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    return 0.5 * (M + M.T)


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "P0-I Laplace direct-objective optimizer audit; exploratory only; "
            "not scored and no promotion. Frozen files untouched. Real panel joint "
            "fit remains HOLD (real_panel_joint_fit_authorized=false, "
            "real_panel_joint_fit_executed=false)."
        ),
    }


def _cell_key(animal: str | None, d: int | None) -> str:
    return f"sim_d{int(d)}" if animal is None else str(animal)


def _cell_path(key: str):
    return H.ROOT / CELL_DIR / f"{key}_p0i_laplace_direct_cell.json"


# ---------------------------------------------------------------------------
# Direct Laplace objective and analytic gradient (validated by FD)
# ---------------------------------------------------------------------------

def make_D_E(params: dict, model: str, dt: float, weights: np.ndarray):
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    k = A.shape[0]
    T = weights.shape[0]
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    ATQinvA = _sym(A.T @ Qinv @ A)
    Eblock = -A.T @ Qinv
    D = np.einsum("tu,ui,uj->tij", weights, Cmat, Cmat, optimize=True)
    D = 0.5 * (D + np.swapaxes(D, 1, 2))
    if T > 1:
        D[:-1] += ATQinvA[None]
        D[1:] += Qinv[None]
    D[0] += V0inv
    E = np.broadcast_to(Eblock, (max(T - 1, 0), k, k))
    return D, E


def logdet_only(Y: np.ndarray, params: dict, model: str, z: np.ndarray,
                dt: float, lmax: float = LMAX):
    link, family = C.model_link_family(model)
    eta = z @ np.asarray(params["C"], dtype=np.float64).T + np.asarray(params["b"], dtype=np.float64)[None, :]
    et = C.emission_terms(Y, eta, family, link, dt, None, lmax)
    w = np.maximum(et["weight"], 0.0)
    D, E = make_D_E(params, model, dt, w)
    _, _, _, logdet = m6._block_factor(D, E, need_inv=False)
    return float(logdet), et


def direct_obj_grad(Y: np.ndarray, params: dict, model: str, dt: float,
                    z_init: np.ndarray | None = None, cfg: dict | None = None,
                    lmax: float = LMAX, need_grad: bool = True) -> dict:
    cfg = {} if cfg is None else cfg
    est = C.laplace_estep_general(
        Y, params, model, dt, z_init=z_init,
        max_newton=int(cfg.get("max_newton", 500)),
        tol=float(cfg.get("newton_tol", 1e-9)), lmax=lmax)
    z = est["mode"]
    T, k = z.shape
    link, family = C.model_link_family(model)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    eta = z @ Cmat.T + b[None, :]
    et = C.emission_terms(Y, eta, family, link, dt, None, lmax)
    e_clip = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    _, _, l1, l2 = C.link_eval(e_clip, link, lmax)
    lam = et["lam"]
    w = et["weight"]
    ge = et["grad_eta"]
    diff0 = z[0] - mu0
    gz = ge @ Cmat
    gz[0] += -V0inv @ diff0
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
        RQ = R @ Qinv
        gz[:-1] += RQ @ A
        gz[1:] -= RQ
    else:
        R = np.zeros((0, k))
        RQ = np.zeros((0, k))
    F = float(est["loglik"])
    out = {
        "F": F, "est": est, "z": z, "gz": gz, "w": w, "et": et,
        "l1": l1, "l2": l2, "lam": lam,
    }
    if not need_grad:
        return out
    Sigma = est["Sigma"]
    cross = est["cross"]
    if family != "poisson":
        raise ValueError("P0-I direct gradient supports Poisson only")
    if link == "exp":
        w1 = lam.copy()
    elif link == "softplus":
        w1 = lam * l1 * (l1 * l1 + 2.0 * l2)
    else:
        raise ValueError(f"unsupported link {link}")
    w_ex = w - (Y - lam) * l2
    s = np.einsum("ui,tij,uj->tu", Cmat, Sigma, Cmat, optimize=True)
    coef_w = w1 * s
    SigC = np.einsum("tij,uj->tui", Sigma, Cmat, optimize=True)
    G_C_logdet = coef_w.T @ z + 2.0 * np.einsum("tu,tui->ui", w, SigC, optimize=True)
    G_b_logdet = coef_w.sum(axis=0)
    G_A_logdet = 2.0 * (Qinv @ (A @ Sigma[:-1].sum(axis=0))) - 2.0 * (Qinv @ cross.sum(axis=0).T)
    G_mu0_logdet = np.zeros(k)
    G_V0_logdet = -V0inv @ Sigma[0] @ V0inv
    M = _sym(Sigma[1:].sum(axis=0) + A @ Sigma[:-1].sum(axis=0) @ A.T - 2.0 * (A @ cross.sum(axis=0)))
    G_Q_logdet = -Qinv @ M @ Qinv

    G_C_L = ge.T @ z
    G_b_L = ge.sum(axis=0)
    G_mu0_L = V0inv @ diff0
    G_V0_L = 0.5 * (V0inv @ np.outer(diff0, diff0) @ V0inv - V0inv)
    if T > 1:
        S = np.einsum("ti,tj->ij", R, R)
        G_Q_L = 0.5 * (Qinv @ S @ Qinv - (T - 1) * Qinv)
        G_A_L = Qinv @ (R.T @ z[:-1])
    else:
        G_Q_L = np.zeros((k, k))
        G_A_L = np.zeros((k, k))

    v = coef_w @ Cmat
    q = 0.5 * v - gz
    D_ex, E_ex = make_D_E(params, model, dt, w_ex)
    Ls, Ys, _, _ = m6._block_factor(D_ex, E_ex, need_inv=False)
    w_adj = m6._block_solve(Ls, Ys, E_ex, q)

    w0 = w_adj[0]
    aV = V0inv @ w0
    bV = V0inv @ diff0
    G_V0_S = _sym(np.outer(aV, bV))
    G_mu0_S = aV
    a = w_adj @ Cmat.T
    G_C_S = ge.T @ w_adj - (a * w_ex).T @ z
    G_b_S = -(a * w_ex).sum(axis=0)
    if T > 1:
        vvec = w_adj[:-1] @ A.T - w_adj[1:]
        Svec = R @ Qinv
        Avec = vvec @ Qinv
        G_A_S = Svec.T @ w_adj[:-1] - Avec.T @ z[:-1]
        G_Q_S = -_sym(Svec.T @ Avec)
    else:
        G_A_S = np.zeros((k, k))
        G_Q_S = np.zeros((k, k))
    grads = {
        "A": G_A_L - 0.5 * G_A_logdet - G_A_S,
        "Q": _sym(G_Q_L - 0.5 * G_Q_logdet - G_Q_S),
        "mu0": G_mu0_L - 0.5 * G_mu0_logdet - G_mu0_S,
        "V0": _sym(G_V0_L - 0.5 * G_V0_logdet - G_V0_S),
        "C": G_C_L - 0.5 * G_C_logdet - G_C_S,
        "b": G_b_L - 0.5 * G_b_logdet - G_b_S,
    }
    out["grads"] = grads
    out["q"] = q
    out["v"] = v
    out["w_adj"] = w_adj
    out["G_logdet"] = {
        "A": G_A_logdet, "Q": G_Q_logdet, "mu0": G_mu0_logdet,
        "V0": G_V0_logdet, "C": G_C_logdet, "b": G_b_logdet,
    }
    return out


def fd_param_check(Y: np.ndarray, params: dict, model: str, dt: float,
                   eps: float, tol: float) -> dict:
    """Central-difference audit of direct objective and fixed-z log-det gradients."""
    p0 = _canonical_params(params)
    base = direct_obj_grad(Y, p0, model, dt, z_init=None, need_grad=True)
    zbase = base["z"]
    grads = base["grads"]
    G_logdet = base["G_logdet"]
    per = {}
    all_ok = True
    for key in PARAM_KEYS:
        P = np.asarray(p0[key], dtype=np.float64)
        g = np.asarray(grads[key], dtype=np.float64)
        gl = np.asarray(G_logdet[key], dtype=np.float64)
        fd = np.zeros_like(P)
        fdl = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            pp = {kk: np.array(vv, dtype=np.float64, copy=True) for kk, vv in p0.items()}
            pm = {kk: np.array(vv, dtype=np.float64, copy=True) for kk, vv in p0.items()}
            pp[key][idx] += eps
            pm[key][idx] -= eps
            lp, _ = logdet_only(Y, pp, model, zbase, dt)
            lm, _ = logdet_only(Y, pm, model, zbase, dt)
            fdl[idx] = (lp - lm) / (2.0 * eps)
            fp = direct_obj_grad(Y, pp, model, dt, z_init=zbase, need_grad=False)["F"]
            fm = direct_obj_grad(Y, pm, model, dt, z_init=zbase, need_grad=False)["F"]
            fd[idx] = (fp - fm) / (2.0 * eps)
            it.iternext()
        err = g - fd
        err_l = gl - fdl
        rel_frob = float(np.linalg.norm(err) / max(np.linalg.norm(fd), 1e-12))
        scaled_max = float(np.max(np.abs(err)) / max(1.0, float(np.max(np.abs(fd)))))
        rel_frob_l = float(np.linalg.norm(err_l) / max(np.linalg.norm(fdl), 1e-12))
        scaled_max_l = float(np.max(np.abs(err_l)) / max(1.0, float(np.max(np.abs(fdl)))))
        ok = bool(
            np.isfinite(g).all() and np.isfinite(fd).all()
            and np.isfinite(gl).all() and np.isfinite(fdl).all()
            and rel_frob <= tol and scaled_max <= tol
            and rel_frob_l <= tol and scaled_max_l <= tol
        )
        all_ok = all_ok and ok
        per[key] = {
            "ok": ok,
            "size": list(P.shape),
            "grad_max_abs": float(np.max(np.abs(g))),
            "fd_max_abs": float(np.max(np.abs(fd))),
            "grad_fd_rel_frob": rel_frob,
            "grad_fd_scaled_max": scaled_max,
            "logdet_grad_max_abs": float(np.max(np.abs(gl))),
            "logdet_fd_rel_frob": rel_frob_l,
            "logdet_fd_scaled_max": scaled_max_l,
        }
    return {
        "ok": bool(all_ok),
        "eps": float(eps),
        "tol": float(tol),
        "F": float(base["F"]),
        "logdet": float(base["est"]["logdet"]),
        "per_param": per,
        "max_grad_rel_frob": float(max(v["grad_fd_rel_frob"] for v in per.values())),
        "max_logdet_rel_frob": float(max(v["logdet_fd_rel_frob"] for v in per.values())),
    }


# ---------------------------------------------------------------------------
# Raw parameterization: C fixed Frobenius norm, A spectral-radius cap,
# Q/V0 lower Cholesky with floor + exp(diag), mu0/b unconstrained.
# ---------------------------------------------------------------------------

def _canonical_params(params: dict) -> dict:
    out = H.params_np(params)
    for key in PARAM_KEYS:
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float64).copy()
    return out


class RawParam:
    def __init__(self, k: int, n: int, c0: float, cap: float = 0.995,
                 floor: float = 1e-6, raw_bounds: tuple[float, float] = (-40.0, 40.0),
                 diag_bounds: tuple[float, float] = (-20.0, 10.0)):
        self.k = int(k)
        self.n = int(n)
        self.c0 = float(c0)
        self.cap = float(cap)
        self.floor = float(floor)
        self.off_pairs = [(i, j) for i in range(1, self.k) for j in range(i)]
        names = [
            ("A", self.k * self.k),
            ("LQ_diag", self.k),
            ("LQ_off", len(self.off_pairs)),
            ("LV0_diag", self.k),
            ("LV0_off", len(self.off_pairs)),
            ("mu0", self.k),
            ("C", self.n * self.k),
            ("b", self.n),
        ]
        self.slices = {}
        off = 0
        for name, size in names:
            self.slices[name] = slice(off, off + size)
            off += int(size)
        self.dim = off
        lo = np.full(self.dim, float(raw_bounds[0]))
        hi = np.full(self.dim, float(raw_bounds[1]))
        lo[self.slices["LQ_diag"]] = float(diag_bounds[0])
        hi[self.slices["LQ_diag"]] = float(diag_bounds[1])
        lo[self.slices["LV0_diag"]] = float(diag_bounds[0])
        hi[self.slices["LV0_diag"]] = float(diag_bounds[1])
        self.low = lo
        self.high = hi

    # -- raw -> params ------------------------------------------------------

    def _decode_A(self, xA: np.ndarray):
        R = xA.reshape(self.k, self.k)
        r = float(np.linalg.norm(R))
        if r < 1e-15:
            return np.zeros((self.k, self.k)), {"r": r, "smax": 0.0, "mag": 0.0, "svd": None}
        U, sv, Vt = np.linalg.svd(R, full_matrices=False)
        sm = float(sv[0])
        if sm < 1e-15:
            return np.zeros((self.k, self.k)), {"r": r, "smax": sm, "mag": 0.0, "svd": (U, sv, Vt)}
        mag = self.cap * math.tanh(r / self.cap)
        A = mag * (R / sm)
        return A, {"r": r, "smax": sm, "mag": mag, "svd": (U, sv, Vt)}

    def _decode_chol(self, diag_raw: np.ndarray, off_raw: np.ndarray):
        k = self.k
        L = np.zeros((k, k))
        diag = self.floor + np.exp(diag_raw)
        L[np.diag_indices(k)] = diag
        for p, (i, j) in enumerate(self.off_pairs):
            L[i, j] = off_raw[p]
        M = L @ L.T
        M = 0.5 * (M + M.T)
        return M, L, diag

    def decode(self, x: np.ndarray) -> dict:
        x = np.asarray(x, dtype=np.float64)
        k, n = self.k, self.n
        A, _ = self._decode_A(x[self.slices["A"]])
        Q, _, _ = self._decode_chol(x[self.slices["LQ_diag"]], x[self.slices["LQ_off"]])
        V0, _, _ = self._decode_chol(x[self.slices["LV0_diag"]], x[self.slices["LV0_off"]])
        mu0 = x[self.slices["mu0"]].copy()
        rawC = x[self.slices["C"]].reshape(n, k)
        rc = float(np.linalg.norm(rawC))
        if rc < 1e-15:
            Cmat = np.zeros((n, k))
        else:
            Cmat = self.c0 * rawC / rc
        b = x[self.slices["b"]].copy()
        return {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": Cmat, "b": b}

    # -- params -> raw ------------------------------------------------------

    def encode(self, params: dict) -> tuple[np.ndarray, dict]:
        p = _canonical_params(params)
        Cmat = p["C"]
        cn = float(np.linalg.norm(Cmat))
        t = 1.0
        if cn > 1e-15:
            t = self.c0 / cn
        info = {"gauge_t": float(t), "C_norm_target": cn}
        p2 = {kk: np.array(vv, dtype=np.float64, copy=True) for kk, vv in p.items()}
        if cn > 1e-15:
            p2["C"] = t * Cmat
            p2["Q"] = p["Q"] / (t * t)
            p2["V0"] = p["V0"] / (t * t)
            p2["mu0"] = p["mu0"] / t
        # A encode with spectral cap
        A = np.asarray(p2["A"], dtype=np.float64)
        sigma = float(np.linalg.svd(A, compute_uv=False)[0]) if A.size else 0.0
        nf = float(np.linalg.norm(A))
        representable = True
        adjust = 0.0
        if nf > 1e-15:
            target_sigma = sigma
            if sigma > self.cap * (1.0 + 1e-12):
                representable = False
                target_sigma = self.cap * (1.0 - 1e-12)
                adjust = target_sigma - sigma
            elif sigma >= self.cap * (1.0 - 1e-12):
                target_sigma = self.cap * (1.0 - 1e-12)
                adjust = target_sigma - sigma
            if target_sigma <= 0.0:
                rawA = np.zeros_like(A)
            else:
                r = self.cap * math.atanh(min(target_sigma / self.cap, 1.0 - 1e-15))
                rawA = A * (r / nf)
        else:
            rawA = np.zeros_like(A)
        # Cholesky encode
        x = np.zeros(self.dim, dtype=np.float64)
        x[self.slices["A"]] = rawA.reshape(-1)
        bounds_clipped = False

        def _encode_chol(M, keys):
            nonlocal bounds_clipped
            M = H.sym_floor(M, 1e-12)
            L = np.linalg.cholesky(M)
            diag = np.diag(L)
            raw_diag = np.log(np.maximum(diag - self.floor, 1e-300))
            raw_diag = np.clip(raw_diag, self.low[self.slices[keys + "_diag"]],
                               self.high[self.slices[keys + "_diag"]])
            x[self.slices[keys + "_diag"]] = raw_diag
            off = np.array([L[i, j] for (i, j) in self.off_pairs], dtype=np.float64)
            x[self.slices[keys + "_off"]] = off
            if off.size and np.any(np.abs(off) > self.high[self.slices[keys + "_off"]][0]):
                bounds_clipped = True
            return L

        _encode_chol(p2["Q"], "LQ")
        _encode_chol(p2["V0"], "LV0")
        x[self.slices["mu0"]] = p2["mu0"]
        x[self.slices["C"]] = p2["C"].reshape(-1)
        x[self.slices["b"]] = p2["b"]
        pre_clip = x.copy()
        x = np.clip(x, self.low, self.high)
        info.update({
            "A_sigma": float(sigma),
            "A_frob": float(nf),
            "A_representable": bool(representable),
            "A_target_sigma": float(sigma + adjust) if nf > 1e-15 else 0.0,
            "A_sigma_adjustment": float(adjust),
            "bounds_clipped": bool(np.any(pre_clip != x)),
            "encoded_norm_C": float(np.linalg.norm(p2["C"])),
            "raw_norm": float(np.linalg.norm(x)),
            "all_in_bounds": bool(np.all(x >= self.low) and np.all(x <= self.high)),
        })
        return x, info

    # -- chain rule raw gradient -------------------------------------------

    def chain_grad(self, x: np.ndarray, grads: dict) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        k, n = self.k, self.n
        gx = np.zeros(self.dim, dtype=np.float64)
        # A
        rawA = x[self.slices["A"]].reshape(k, k)
        r = float(np.linalg.norm(rawA))
        if r > 1e-15:
            U, sv, Vt = np.linalg.svd(rawA, full_matrices=False)
            sm = float(sv[0])
            if sm > 1e-15:
                mag = self.cap * math.tanh(r / self.cap)
                B = rawA / sm
                G = np.asarray(grads["A"], dtype=np.float64)
                dot = float(np.sum(G * B))
                sech2 = 1.0 / (math.cosh(r / self.cap) ** 2)
                term1 = (sech2 * dot / r) * rawA
                u = U[:, 0]
                v = Vt[0, :]
                term2 = (mag / sm) * (G - dot * np.outer(u, v))
                gx[self.slices["A"]] = (term1 + term2).reshape(-1)
        # Q, V0 Cholesky
        for key, sk in (("Q", "LQ"), ("V0", "LV0")):
            G = np.asarray(grads[key], dtype=np.float64)
            diag_raw = x[self.slices[sk + "_diag"]]
            off_raw = x[self.slices[sk + "_off"]]
            L = np.zeros((k, k))
            exp_diag = np.exp(diag_raw)
            L[np.diag_indices(k)] = self.floor + exp_diag
            for p, (i, j) in enumerate(self.off_pairs):
                L[i, j] = off_raw[p]
            gdiag = np.zeros(k)
            for i in range(k):
                gdiag[i] = 2.0 * exp_diag[i] * float(L[:, i] @ G[:, i])
            goff = np.zeros(len(self.off_pairs))
            for p, (i, j) in enumerate(self.off_pairs):
                goff[p] = 2.0 * float(G[i, :] @ L[:, j])
            gx[self.slices[sk + "_diag"]] = gdiag
            gx[self.slices[sk + "_off"]] = goff
        # mu0, b
        gx[self.slices["mu0"]] = np.asarray(grads["mu0"], dtype=np.float64)
        gx[self.slices["b"]] = np.asarray(grads["b"], dtype=np.float64)
        # C
        rawC = x[self.slices["C"]].reshape(n, k)
        rc = float(np.linalg.norm(rawC))
        if rc > 1e-15:
            uC = rawC / rc
            G = np.asarray(grads["C"], dtype=np.float64)
            dot = float(np.sum(G * uC))
            gC = (self.c0 / rc) * (G - dot * uC)
            gx[self.slices["C"]] = gC.reshape(-1)
        return gx


def _projected_grad_inf(x: np.ndarray, g: np.ndarray, low: np.ndarray,
                        high: np.ndarray, tol: float = 1e-8) -> tuple[float, np.ndarray]:
    """Projected gradient of F for maximization with box bounds."""
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    p = g.copy()
    at_low = x <= low + tol
    at_high = x >= high - tol
    p[at_low] = np.maximum(g[at_low], 0.0)
    p[at_high] = np.minimum(g[at_high], 0.0)
    both = at_low & at_high
    p[both] = 0.0
    return float(np.max(np.abs(p))) if p.size else 0.0, p


def raw_chain_fd_check(dec: RawParam, Y: np.ndarray, x: np.ndarray, model: str,
                       dt: float, eps: float = 1e-5, tol: float = 1e-3,
                       n_dirs: int = 8, seed: int = 0) -> dict:
    """Directional central-difference audit of raw-coordinate chain rule."""
    x = np.asarray(x, dtype=np.float64)
    base = direct_obj_grad(Y, dec.decode(x), model, dt, need_grad=True)
    gx = dec.chain_grad(x, base["grads"])
    rng = np.random.default_rng(int(seed))
    dirs = []
    for _ in range(int(n_dirs)):
        v = rng.standard_normal(dec.dim)
        v /= max(float(np.linalg.norm(v)), 1e-15)
        dirs.append(v)
    rels = []
    abs_errs = []
    for v in dirs:
        xp = np.clip(x + eps * v, dec.low, dec.high)
        xm = np.clip(x - eps * v, dec.low, dec.high)
        fp = direct_obj_grad(Y, dec.decode(xp), model, dt, need_grad=False)["F"]
        fm = direct_obj_grad(Y, dec.decode(xm), model, dt, need_grad=False)["F"]
        fdv = float((xp - xm) @ gx / max(float(np.linalg.norm(xp - xm)), 1e-30)) if False else None
        # direct directional derivative using central step length along original v
        denom = float(np.linalg.norm(xp - xm))
        if denom <= 0.0:
            continue
        fd = float(fp - fm) / denom
        an = float(v @ gx) * (denom / (2.0 * eps)) if False else float(v @ gx)
        # if clipping altered the step, compare along actual displacement direction
        v_eff = (xp - xm) / denom
        an_eff = float(v_eff @ gx)
        err = abs(fd - an_eff)
        rel = err / max(1.0, abs(fd), abs(an_eff))
        rels.append(float(rel))
        abs_errs.append(float(err))
    ok = bool(rels and max(rels) <= tol)
    return {
        "ok": ok,
        "eps": float(eps),
        "tol": float(tol),
        "n_dirs": len(rels),
        "max_rel_err": float(max(rels)) if rels else None,
        "max_abs_err": float(max(abs_errs)) if abs_errs else None,
        "grad_norm": float(np.linalg.norm(gx)),
    }


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------

def _trace_m6_fit(Y: np.ndarray, init_params: dict, d: int, dt: float, cfg: dict) -> dict:
    """Re-run the frozen m6 Poisson fit loop to capture accepted-step history."""
    params = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    params.pop("r", None)
    params["A"] = m6._cap_spectral(params["A"], float(cfg.get("spectral_cap", 0.995)))
    params["Q"] = m6._sym_floor(params["Q"], max(float(cfg.get("ridge", 1e-6)), 1e-10))
    params["V0"] = m6._sym_floor(params["V0"], max(float(cfg.get("ridge", 1e-6)), 1e-10))
    cfg_m = {
        "max_iterations": int(cfg.get("max_iterations", 50)),
        "rel_tol": float(cfg.get("rel_tol", 1e-5)),
        "ridge": float(cfg.get("ridge", 1e-6)),
        "spectral_cap": float(cfg.get("spectral_cap", 0.995)),
        "m_inner": int(cfg.get("m_inner", 25)),
        "m_tol": float(cfg.get("m_tol", 1e-8)),
        "r_inner": int(cfg.get("r_inner", 30)),
        "r_min": float(cfg.get("r_min", 1e-2)),
        "r_max": float(cfg.get("r_max", 1e3)),
    }
    max_newton = int(cfg.get("max_newton", 50))
    newton_tol = float(cfg.get("newton_tol", 1e-9))
    z_warm = None
    ll_prev = None
    converged = False
    history = []
    est = None
    ll = None
    em_iter = 0
    for it in range(1, cfg_m["max_iterations"] + 1):
        est = m6._laplace_estep(Y, params, "poisson", dt, z_init=z_warm,
                                max_newton=max_newton, tol=newton_tol)
        z_warm = est["mode"]
        ll = float(est["loglik"])
        em_iter = it
        if ll_prev is not None:
            delta = ll - ll_prev
            history.append({
                "iter": it - 1,
                "F_before": float(ll_prev),
                "F_after": float(ll),
                "delta": float(delta),
                "accepted": True,
                "alpha": 1.0,
            })
            rel = abs(delta) / max(1.0, abs(ll_prev))
            if rel < cfg_m["rel_tol"]:
                converged = True
                break
        ll_prev = ll
        if it == cfg_m["max_iterations"]:
            break
        params = m6._m_step(Y, est, params, "poisson", dt, cfg_m)
    return {
        "params": params,
        "F_final": float(ll),
        "em_iterations": int(em_iter),
        "converged": bool(converged),
        "history": history,
        "final_est": None if est is None else {
            "newton_converged": bool(est["newton_converged"]),
            "newton_iters": int(est["newton_iters"]),
        },
    }


def _fit_original_em_general(Y: np.ndarray, init_params: dict, model: str, dt: float,
                             cfg: dict) -> dict:
    """Unmodified Laplace-EM loop for real E1: alpha=1, no backtracking/rejection."""
    params = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    params["A"] = m6._cap_spectral(params["A"], float(cfg.get("spectral_cap", 0.995)))
    params["Q"] = m6._sym_floor(params["Q"], max(float(cfg.get("ridge", 1e-6)), 1e-8))
    params["V0"] = m6._sym_floor(params["V0"], max(float(cfg.get("ridge", 1e-6)), 1e-8))
    max_it = int(cfg.get("max_iterations", 35))
    rel_tol = float(cfg.get("rel_tol", 1e-8))
    max_newton = int(cfg.get("max_newton", 500))
    newton_tol = float(cfg.get("newton_tol", 1e-9))
    lmax = float(cfg.get("lmax", 500.0))
    z_warm = None
    ll_prev = None
    converged = False
    history = []
    est = None
    ll = None
    em_iter = 0
    for it in range(1, max_it + 1):
        est = C.laplace_estep_general(Y, params, model, dt, z_init=z_warm,
                                      max_newton=max_newton, tol=newton_tol, lmax=lmax)
        z_warm = est["mode"]
        ll = float(est["loglik"])
        em_iter = it
        if ll_prev is not None:
            delta = ll - ll_prev
            history.append({
                "iter": it - 1,
                "F_before": float(ll_prev),
                "F_after": float(ll),
                "delta": float(delta),
                "accepted": True,
                "alpha": 1.0,
                "newton_converged": bool(est["newton_converged"]),
                "newton_iters": int(est["newton_iters"]),
                "min_sigma_eig": float(est["min_sigma_eig"]),
            })
            rel = abs(delta) / max(1.0, abs(ll_prev))
            if rel < rel_tol:
                converged = True
                break
        ll_prev = ll
        if it == max_it:
            break
        params = C.mstep_general(Y, est, params, model, dt, cfg)
    return {
        "params": params,
        "F_final": float(ll),
        "em_iterations": int(em_iter),
        "converged": bool(converged),
        "history": history,
        "final_est": None if est is None else {
            "newton_converged": bool(est["newton_converged"]),
            "newton_iters": int(est["newton_iters"]),
        },
    }


def _optimize_direct(Y: np.ndarray, dec: RawParam, x0: np.ndarray, model: str,
                     dt: float, cfg_fit: dict, maxiter: int, gtol: float,
                     ftol: float, maxls: int, mono_tol: float,
                     projected_grad_tol: float, cache_tag: str = "") -> dict:
    """Run L-BFGS-B on -F(raw) with analytic gradients."""
    x0 = np.asarray(x0, dtype=np.float64).copy()
    p0 = dec.decode(x0)
    base0 = direct_obj_grad(Y, p0, model, dt, cfg=cfg_fit, need_grad=False)
    F0 = float(base0["F"])
    cache = {}
    cb_F = []
    errors = []

    def fg(x):
        x = np.asarray(x, dtype=np.float64)
        try:
            params = dec.decode(x)
            out = direct_obj_grad(Y, params, model, dt, cfg=cfg_fit, need_grad=True)
            F = float(out["F"])
            gx = dec.chain_grad(x, out["grads"])
            if not (math.isfinite(F) and np.isfinite(gx).all()):
                errors.append("nonfinite")
                return 1e100, np.zeros_like(x)
            cache[x.tobytes()] = F
            return -F, -gx
        except Exception as exc:  # optimize line search may probe invalid points
            errors.append(f"{type(exc).__name__}:{exc}")
            return 1e100, np.zeros_like(x)

    def cb(xk):
        xk = np.asarray(xk, dtype=np.float64)
        key = xk.tobytes()
        F = cache.get(key)
        if F is None:
            try:
                F = float(direct_obj_grad(Y, dec.decode(xk), model, dt,
                                          cfg=cfg_fit, need_grad=False)["F"])
                cache[key] = F
            except Exception:
                F = float("nan")
        cb_F.append(float(F))

    t0 = time.time()
    res = minimize(
        fg, x0, jac=True, method="L-BFGS-B",
        bounds=list(zip(dec.low.tolist(), dec.high.tolist())),
        callback=cb,
        options={"maxiter": int(maxiter), "gtol": float(gtol),
                 "ftol": float(ftol), "maxls": int(maxls)},
    )
    elapsed = time.time() - t0
    xf = np.asarray(res.x, dtype=np.float64)
    pf = dec.decode(xf)
    outf = direct_obj_grad(Y, pf, model, dt, cfg=cfg_fit, need_grad=True)
    Ff = float(outf["F"])
    gxf = dec.chain_grad(xf, outf["grads"])
    proj_inf, proj_vec = _projected_grad_inf(xf, gxf, dec.low, dec.high)
    g_res = -np.asarray(res.jac, dtype=np.float64)
    proj_res_inf, _ = _projected_grad_inf(xf, g_res, dec.low, dec.high)
    seq = [F0] + cb_F
    deltas = [seq[i] - seq[i - 1] for i in range(1, len(seq))]
    mono_ok = bool(
        all(d >= -mono_tol for d in deltas)
        and Ff >= F0 - mono_tol
    )
    terminate_ok = bool(res.success)
    stationary_ok = bool(np.isfinite(proj_inf) and proj_inf <= projected_grad_tol)
    raw_meta = {
        "success": bool(res.success),
        "message": str(res.message),
        "status": int(res.status),
        "nit": int(getattr(res, "nit", 0)),
        "nfev": int(getattr(res, "nfev", 0)),
        "njev": int(getattr(res, "njev", 0)),
        "maxiter": int(maxiter),
        "gtol": float(gtol),
        "ftol": float(ftol),
        "maxls": int(maxls),
        "elapsed_s": float(elapsed),
        "errors": errors[:10],
        "n_errors": len(errors),
    }
    rec = {
        "arm": "I2",
        "method": "L-BFGS-B",
        "F_initial": F0,
        "F_final": Ff,
        "params": pf,
        "raw_x": xf,
        "raw_grad": gxf,
        "res_jac": np.asarray(res.jac, dtype=np.float64),
        "raw_projected_grad_inf": float(proj_inf),
        "raw_projected_grad_vec": proj_vec,
        "raw_projected_grad_res_inf": float(proj_res_inf),
        "projected_grad_tol": float(projected_grad_tol),
        "mono_tol": float(mono_tol),
        "F_iterates": seq,
        "step_deltas": deltas,
        "min_step_delta": float(min(deltas)) if deltas else 0.0,
        "mono_ok": mono_ok,
        "terminate_ok": terminate_ok,
        "stationary_ok": stationary_ok,
        "optimizer": raw_meta,
        "cache_tag": cache_tag,
    }
    rec["stationary"] = {
        "representable": True,
        "raw_projected_grad_inf": float(proj_inf),
        "raw_projected_grad_res_inf": float(proj_res_inf),
        "ok": stationary_ok,
        "reason": "ok" if stationary_ok else "projected_grad_exceeds_tol",
    }
    return rec


def _evaluate_arm_common(Y: np.ndarray, params: dict, dec: RawParam, model: str,
                         dt: float, cfg_fit: dict, initial_F: float,
                         history: list[dict], converged: bool, arm_kind: str,
                         mono_tol: float, projected_grad_tol: float) -> dict:
    """Common final evaluation for an EM arm (stationary + monotonicity)."""
    p = _canonical_params(params)
    out = direct_obj_grad(Y, p, model, dt, cfg=cfg_fit, need_grad=True)
    Ff = float(out["F"])
    hist = list(history)
    deltas = [float(h.get("delta", h.get("accepted_delta", 0.0))) for h in hist]
    neg_steps = [h for h in hist if float(h.get("delta", h.get("accepted_delta", 0.0))) < -mono_tol]
    if arm_kind == "I0":
        terminate_ok = bool(
            converged and len(hist) > 0 and deltas[-1] >= -mono_tol
        )
        mono_ok = bool(
            len(hist) > 0
            and all(d >= -mono_tol for d in deltas)
            and Ff >= initial_F - mono_tol
        )
    elif arm_kind == "I1":
        last_accepted = bool(hist and hist[-1].get("accepted", False))
        terminate_ok = bool(converged and last_accepted)
        accepted_deltas = [float(h.get("accepted_delta", 0.0)) for h in hist if h.get("accepted", False)]
        mono_ok = bool(
            all(d >= -mono_tol for d in accepted_deltas)
            and Ff >= initial_F - mono_tol
        )
    else:
        raise ValueError(arm_kind)
    # G-STATIONARY: encode final params (gauge-rescaled to c0) and evaluate
    x_enc, enc_info = dec.encode(p)
    if not enc_info["A_representable"]:
        stationary = {
            "representable": False,
            "ok": False,
            "reason": "A_spectral_norm_exceeds_cap",
            "raw_projected_grad_inf": None,
            "A_sigma": enc_info["A_sigma"],
            "A_sigma_adjustment": enc_info["A_sigma_adjustment"],
        }
    else:
        p_dec = dec.decode(x_enc)
        out_dec = direct_obj_grad(Y, p_dec, model, dt, cfg=cfg_fit, need_grad=True)
        gx = dec.chain_grad(x_enc, out_dec["grads"])
        proj_inf, proj_vec = _projected_grad_inf(x_enc, gx, dec.low, dec.high)
        ok = bool(np.isfinite(proj_inf) and proj_inf <= projected_grad_tol)
        stationary = {
            "representable": True,
            "ok": ok,
            "reason": "ok" if ok else "projected_grad_exceeds_tol",
            "raw_projected_grad_inf": float(proj_inf),
            "raw_projected_grad_vec": proj_vec,
            "raw_x": x_enc,
            "F_encoded": float(out_dec["F"]),
            "F_minus_encoded": float(Ff - out_dec["F"]),
            "A_sigma": enc_info["A_sigma"],
            "A_sigma_adjustment": enc_info["A_sigma_adjustment"],
            "gauge_t": enc_info["gauge_t"],
        }
    return {
        "arm": arm_kind,
        "F_initial": float(initial_F),
        "F_final": Ff,
        "params": p,
        "iterations": len(hist),
        "converged": bool(converged),
        "history": hist,
        "history_deltas": deltas,
        "negative_delta_steps": len(neg_steps),
        "min_step_delta": float(min(deltas)) if deltas else 0.0,
        "terminate_ok": terminate_ok,
        "mono_ok": mono_ok,
        "stationary": stationary,
        "param_stationary_direct_grad_max": float(max(np.max(np.abs(out["grads"][kk])) for kk in PARAM_KEYS)),
    }


# ---------------------------------------------------------------------------
# Exact marginal references for I3 (d=1 grid HMM; d=2 bootstrap PF)
# ---------------------------------------------------------------------------

def _grid_loglik_1d(Y: np.ndarray, Cmat: np.ndarray, b: np.ndarray, model: str,
                    dt: float, z: np.ndarray) -> np.ndarray:
    link, family = C.model_link_family(model)
    eta = z[:, None] * Cmat[:, 0][None, :] + b[None, :]
    et = C.emission_terms(Y[:, None, :], eta[None, :, :], family, link, dt, None, LMAX)
    return np.sum(et["logp"], axis=2)


def grid_hmm_loglik(Y: np.ndarray, params: dict, model: str, dt: float,
                    points: int, span_sd: float = 8.0) -> dict:
    p = _canonical_params(params)
    link, family = C.model_link_family(model)
    a = float(np.asarray(p["A"])[0, 0])
    Q = m6._sym_floor(p["Q"], 1e-12)
    V0 = m6._sym_floor(p["V0"], 1e-12)
    q = float(Q[0, 0])
    v0 = float(V0[0, 0])
    mu0 = float(np.asarray(p["mu0"])[0])
    sd0 = math.sqrt(max(v0, 1e-300))
    pinf = q / max(1.0 - a * a, 1e-12)
    sd_stat = math.sqrt(max(pinf, 1e-300))
    mean_stat = mu0 / max(1.0 - a, 1e-12)
    sd_scale = max(sd0, sd_stat)
    # Cover both prior mean +/- span SD and stationary mean +/- span SD,
    # plus the Laplace mode trajectory with a two-sd_scale margin.  This
    # covers "prior +/- 8 SD" while remaining valid when V0 collapses.
    base = direct_obj_grad(Y, p, model, dt, need_grad=False)
    zm = np.asarray(base["z"][:, 0], dtype=np.float64)
    lo = min(mu0 - span_sd * sd_scale, mean_stat - span_sd * sd_scale,
             float(np.min(zm)) - 2.0 * sd_scale)
    hi = max(mu0 + span_sd * sd_scale, mean_stat + span_sd * sd_scale,
             float(np.max(zm)) + 2.0 * sd_scale)
    delta = (hi - lo) / float(points)
    z = lo + delta * (np.arange(int(points), dtype=np.float64) + 0.5)
    Cmat = np.asarray(p["C"], dtype=np.float64).reshape(-1, 1)
    b = np.asarray(p["b"], dtype=np.float64)
    logL = _grid_loglik_1d(Y, Cmat, b, model, dt, z)  # T x G
    # t=0: Gauss-Hermite integration over prior N(mu0,V0), robust as V0->0.
    gh_x, gh_w = np.polynomial.hermite.hermgauss(64)
    z0_nodes = mu0 + math.sqrt(2.0 * max(v0, 0.0)) * gh_x
    eta0 = z0_nodes[:, None] * Cmat[:, 0][None, :] + b[None, :]
    et0 = C.emission_terms(np.broadcast_to(Y[0][None, :], eta0.shape), eta0,
                           family, link, dt, None, LMAX)
    logL0 = np.sum(et0["logp"], axis=1)
    a0 = np.log(gh_w) - 0.5 * math.log(math.pi) + logL0
    norm = float(logsumexp(a0))
    logZ = norm
    if Y.shape[0] > 1:
        q0 = np.exp(a0 - norm)
        log_q0 = np.full_like(q0, -np.inf)
        pos = q0 > 0.0
        log_q0[pos] = np.log(q0[pos])
        diff = z[None, :] - a * z0_nodes[:, None]
        log_pred = logsumexp(log_q0[:, None]
                             - 0.5 * math.log(2.0 * math.pi * q)
                             - diff * diff / (2.0 * q), axis=0) + math.log(delta)
        log_T = (-0.5 * math.log(2.0 * math.pi * q)
                 - (z[None, :] - a * z[:, None]) ** 2 / (2.0 * q) + math.log(delta))
        Tmat = np.exp(log_T)
        la = log_pred + logL[1]
        norm = float(logsumexp(la))
        logZ += norm
        alpha = np.exp(la - norm)
        for t in range(2, Y.shape[0]):
            pred = alpha @ Tmat
            pred = np.maximum(pred, 1e-300)
            la = np.log(pred) + logL[t]
            norm = float(logsumexp(la))
            logZ += norm
            alpha = np.exp(la - norm)
    return {
        "points": int(points),
        "delta": float(delta),
        "z_min": float(lo),
        "z_max": float(hi),
        "z_center_prior": float(mu0),
        "sd_scale": float(sd_scale),
        "logZ": float(logZ),
        "t0_mix_quadrature": "gauss_hermite_64",
    }


def _pf_emission_loglik(Yt: np.ndarray, Cmat: np.ndarray, b: np.ndarray,
                        model: str, dt: float, z: np.ndarray) -> np.ndarray:
    link, family = C.model_link_family(model)
    if link == "exp" and family == "poisson":
        eta = z @ Cmat.T + b[None, :]
        e = np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
        lam = dt * np.exp(e)
        yt = Yt[None, :]
        lp = yt * (math.log(dt) + e) - lam - np.array([math.lgamma(v + 1.0) for v in Yt])[None, :]
        return np.sum(lp, axis=1)
    eta = z @ Cmat.T + b[None, :]
    et = C.emission_terms(np.broadcast_to(Yt, eta.shape), eta, family, link, dt, None, LMAX)
    return np.sum(et["logp"], axis=1)


def _systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    N = len(w)
    u = (rng.random() + np.arange(N, dtype=np.float64)) / float(N)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, u)


def bootstrap_pf_loglik(Y: np.ndarray, params: dict, model: str, dt: float,
                        n_particles: int, seed: int) -> dict:
    p = _canonical_params(params)
    A = np.asarray(p["A"], dtype=np.float64)
    Q = H.sym_floor(p["Q"], 1e-12)
    V0 = H.sym_floor(p["V0"], 1e-12)
    mu0 = np.asarray(p["mu0"], dtype=np.float64)
    Cmat = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    k = A.shape[0]
    T = Y.shape[0]
    N = int(n_particles)
    rng = np.random.default_rng(int(seed))
    Lq = np.linalg.cholesky(Q)
    L0 = np.linalg.cholesky(V0)
    z = mu0[None, :] + rng.standard_normal((N, k)) @ L0.T
    logZ = 0.0
    ess_fracs = []
    for t in range(T):
        if t > 0:
            z = z @ A.T + rng.standard_normal((N, k)) @ Lq.T
        logp = _pf_emission_loglik(Y[t], Cmat, b, model, dt, z)
        mx = float(np.max(logp))
        w = np.exp(logp - mx)
        mean_w = float(np.mean(w))
        if not (math.isfinite(mean_w) and mean_w > 0.0):
            raise ValueError("nonfinite PF weight")
        logZ += mx + math.log(mean_w)
        w_sum = float(np.sum(w))
        w = w / w_sum
        ess = 1.0 / float(np.sum(w * w))
        ess_fracs.append(ess / float(N))
        if t < T - 1:
            idx = _systematic_resample(w, rng)
            z = z[idx]
    ess_arr = np.asarray(ess_fracs, dtype=np.float64)
    return {
        "logZ": float(logZ),
        "ess_min_fraction": float(np.min(ess_arr)),
        "ess_mean_fraction": float(np.mean(ess_arr)),
        "ess_frac_below_min": float(np.mean(ess_arr < 0.05)),
        "n_steps": int(T),
    }


def _reference_inference(Y: np.ndarray, theta_ref: dict, d: int, F_ref: float,
                         model: str, dt: float, proto_p0i: dict) -> dict:
    ri = proto_p0i["reference_inference"]
    if int(d) == 1:
        grid_cfg = ri["d1_grid"]
        pts = [int(x) for x in grid_cfg["grid_points_check"]]
        span = float(grid_cfg["state_sd_span"])
        results = {}
        for npt in pts:
            results[str(npt)] = grid_hmm_loglik(Y, theta_ref, model, dt, npt, span)
        ref_key = str(max(pts)) if str(max(pts)) in results else str(pts[-1])
        logZ_ref = float(results[ref_key]["logZ"])
        diffs = {str(n): float(abs(results[str(n)]["logZ"] - logZ_ref)) for n in pts}
        max_diff = float(max(diffs.values()))
        ok = bool(max_diff <= float(grid_cfg["grid_diff_tol"]))
        return {
            "kind": "d1_grid_hmm",
            "applicable": True,
            "grid_points": pts,
            "state_sd_span": span,
            "grid_diff_tol": float(grid_cfg["grid_diff_tol"]),
            "per_grid": results,
            "reference_points": int(ref_key),
            "grid_diffs": diffs,
            "grid_max_diff": max_diff,
            "ok": ok,
            "logZ_ref": logZ_ref,
            "laplace_loglik_at_theta_ref": float(F_ref),
            "laplace_error": float(logZ_ref - F_ref),
        }
    if int(d) == 2:
        pf_cfg = ri["d2_particle"]
        seeds = int(pf_cfg["seeds"])
        prefix = pf_cfg["seed_prefix"]
        N = int(pf_cfg["n_particles"])
        ess_min = float(pf_cfg["ess_min_fraction"])
        reps = []
        for rep in range(seeds):
            seed = C.seed_for(prefix, d, rep)
            r = bootstrap_pf_loglik(Y, theta_ref, model, dt, N, seed)
            r.update({"rep": rep, "seed": int(seed)})
            reps.append(r)
        logzs = np.array([r["logZ"] for r in reps], dtype=np.float64)
        mean_logz = float(np.mean(logzs))
        std_logz = float(np.std(logzs, ddof=1)) if len(logzs) > 1 else 0.0
        min_ess = float(min(r["ess_min_fraction"] for r in reps))
        ess_ok = bool(min_ess >= ess_min)
        return {
            "kind": "d2_bootstrap_pf",
            "applicable": True,
            "n_particles": N,
            "seeds": seeds,
            "seed_prefix": prefix,
            "ess_min_fraction": ess_min,
            "replicates": reps,
            "logZ_mean": mean_logz,
            "logZ_std": std_logz,
            "min_ess_fraction": min_ess,
            "ok": ess_ok,
            "logZ_ref": mean_logz,
            "laplace_loglik_at_theta_ref": float(F_ref),
            "laplace_error": float(mean_logz - F_ref),
        }
    return {"kind": "none", "applicable": False, "ok": True, "reason": "reference only d=1,2"}


# ---------------------------------------------------------------------------
# Recovery metrics (simulation only)
# ---------------------------------------------------------------------------

def recovery_metrics(fit_params: dict, truth_params: dict, model: str,
                     dt: float, rec_cfg: dict) -> dict:
    mf = H.stationary_moments(fit_params, model, dt, order=H.GH_ORDER, lmax=LMAX)
    mt = H.stationary_moments(truth_params, model, dt, order=H.GH_ORDER, lmax=LMAX)
    mean_rel = np.abs(mf["mean"] - mt["mean"]) / np.maximum(np.abs(mt["mean"]), 1e-12)
    var_rel = np.abs(mf["var"] - mt["var"]) / np.maximum(np.abs(mt["var"]), 1e-12)
    gf = H.stationary_geometry(fit_params)
    gt = H.stationary_geometry(truth_params)
    Cf = np.asarray(fit_params["C"], dtype=np.float64)
    Ct = np.asarray(truth_params["C"], dtype=np.float64)
    Af = np.asarray(fit_params["A"], dtype=np.float64)
    At = np.asarray(truth_params["A"], dtype=np.float64)
    Pf = gf["Pinf"]
    Pt = gt["Pinf"]
    proj_f = Cf @ Pf @ Cf.T
    proj_t = Ct @ Pt @ Ct.T
    lag_f = Cf @ Af @ Pf @ Cf.T
    lag_t = Ct @ At @ Pt @ Ct.T
    proj_rel = float(np.linalg.norm(proj_f - proj_t) / max(np.linalg.norm(proj_t), 1e-12))
    lag_rel = float(np.linalg.norm(lag_f - lag_t) / max(np.linalg.norm(lag_t), 1e-12))
    mean_max = float(np.max(mean_rel))
    var_mean = float(np.mean(var_rel))
    mean_ok = bool(mean_max <= float(rec_cfg["mean_rel_tol"]))
    var_ok = bool(var_mean <= float(rec_cfg["var_rel_tol"]))
    proj_ok = bool(proj_rel <= float(rec_cfg["proj_cov_rel_tol"]))
    lag_ok = bool(lag_rel <= float(rec_cfg["lag1_cov_rel_tol"]))
    return {
        "mean_rel_err": mean_rel,
        "var_rel_err": var_rel,
        "mean_max_rel_err": mean_max,
        "var_mean_rel_err": var_mean,
        "proj_cov_rel_err": proj_rel,
        "lag1_cov_rel_err": lag_rel,
        "mean_ok": mean_ok,
        "var_ok": var_ok,
        "proj_ok": proj_ok,
        "lag_ok": lag_ok,
        "ok": bool(mean_ok and var_ok and proj_ok and lag_ok),
        "tol": {
            "mean_rel_tol": float(rec_cfg["mean_rel_tol"]),
            "var_rel_tol": float(rec_cfg["var_rel_tol"]),
            "proj_cov_rel_tol": float(rec_cfg["proj_cov_rel_tol"]),
            "lag1_cov_rel_tol": float(rec_cfg["lag1_cov_rel_tol"]),
        },
    }


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def _sim_setup(proto: dict, d: int):
    p0i = proto["p0i"]
    truth, Y, meta = G._make_truth(int(d), p0i["sim_seed_label"])
    init = C.init_general(
        Y, int(d), p0i["sim_model"], DT, LMAX,
        rng=np.random.default_rng(C.seed_for(p0i["sim_init_seed_prefix"], int(d))))
    return truth, Y, meta, init


def _real_setup(proto: dict, animal: str):
    p0i = proto["p0i"]
    prep = H.fit_slice_prep(animal)
    Yfit = np.asarray(prep["Yfit"], dtype=np.float64)
    k = int(p0i["latent_dim_real"])
    init = C.init_general(
        Yfit, k, p0i["real_model"], DT, LMAX,
        rng=np.random.default_rng(C.seed_for(p0i["real_init_seed_prefix"], animal, p0i["real_model"])))
    return prep, Yfit, init


def _make_data_checks_sim(proto: dict, d: int, Y: np.ndarray, truth: dict,
                          meta: dict) -> dict:
    p0i = proto["p0i"]
    expected_seed = C.seed_for(p0i["sim_truth_internal_prefix"], int(d), p0i["sim_seed_label"])
    checks = {
        "Y_shape": list(Y.shape),
        "Y_shape_expected": [int(p0i["sim_T"]), int(p0i["sim_n_units"])],
        "Y_finite": bool(H.all_finite(Y)),
        "Y_nonnegative": bool(np.all(Y >= 0.0)),
        "truth_finite": bool(H.all_finite(truth)),
        "meta": H.json_native(meta),
        "meta_seed_expected": int(expected_seed),
        "meta_seed_ok": bool(int(meta.get("seed", -1)) == int(expected_seed)),
        "meta_seed_label_ok": bool(meta.get("seed_label") == p0i["sim_seed_label"]),
        "meta_d_ok": bool(int(meta.get("d", -1)) == int(d)),
        "meta_T_ok": bool(int(meta.get("T", -1)) == int(p0i["sim_T"])),
        "meta_n_ok": bool(int(meta.get("n", -1)) == int(p0i["sim_n_units"])),
        "seed_label": p0i["sim_seed_label"],
        "internal_seed_prefix": p0i["sim_truth_internal_prefix"],
        "init_seed_prefix": p0i["sim_init_seed_prefix"],
        "train_only": True,
        "train_window": [0, int(p0i["sim_T"])],
    }
    checks["ok"] = bool(
        checks["Y_shape"] == checks["Y_shape_expected"]
        and checks["Y_finite"] and checks["Y_nonnegative"]
        and checks["truth_finite"] and checks["meta_seed_ok"]
        and checks["meta_seed_label_ok"] and checks["meta_d_ok"]
        and checks["meta_T_ok"] and checks["meta_n_ok"]
    )
    return checks


def _make_data_checks_real(proto: dict, animal: str, prep: dict, Yfit: np.ndarray) -> dict:
    p0i = proto["p0i"]
    Yprobes = np.asarray(prep["Yprobes"], dtype=np.float64)
    fit_slice = Yprobes[:H.FIT_BINS]
    checks = {
        "Yfit_shape": list(Yfit.shape),
        "Yfit_shape_expected": [int(H.FIT_BINS), len(H.PROBES)],
        "Yfit_finite": bool(H.all_finite(Yfit)),
        "Yfit_nonnegative": bool(np.all(Yfit >= 0.0)),
        "Yfit_equals_probe_prefix": bool(np.array_equal(Yfit, fit_slice)),
        "fit_bins": int(H.FIT_BINS),
        "n_probes": len(H.PROBES),
        "probes": list(H.PROBES),
        "probe_slice": True,
        "eval_window_used_for_fit": False,
        "eval_window": [int(H.FIT_BINS), int(H.TOTAL_BINS)],
        "init_seed_prefix": p0i["real_init_seed_prefix"],
        "model": p0i["real_model"],
        "animal": animal,
        "train_only": True,
        "Yfit_mean": prep["Yfit_mean"],
        "Yfit_var": prep["Yfit_var"],
    }
    checks["ok"] = bool(
        checks["Yfit_shape"] == checks["Yfit_shape_expected"]
        and checks["Yfit_finite"] and checks["Yfit_nonnegative"]
        and checks["Yfit_equals_probe_prefix"] and checks["train_only"]
        and not checks["eval_window_used_for_fit"]
    )
    return checks


def _finalize_arms(cell: dict, proto: dict, cell_key: str, sim: bool) -> dict:
    p0i = proto["p0i"]
    direct = p0i["direct"]
    rec_cfg = p0i["recovery"]
    gate_arm = list(p0i["gates_arm"])
    arms = cell["arms"]
    names = [a for a in ("I0", "I1", "I2", "I3") if a in arms]
    F_ref = None
    if sim:
        F_ref = float(arms["I3"]["F_ref"])
        F_ref_arm = float(arms["I3"]["F_final"])
        reference = {"kind": "sim_ref_vs_arms", "F_ref": F_ref,
                     "tol": float(direct["reference_tol_sim"]), "arms": {}}
    else:
        F_ref = None
        reference = {"kind": "real_I2_vs_EM_arms", "tol": float(direct["reference_tol_real"]),
                     "arms": {}}
    F_i2 = float(arms["I2"]["F_final"]) if "I2" in arms else None
    if not sim:
        max_em = max(float(arms["I0"]["F_final"]), float(arms["I1"]["F_final"]))
        for a in names:
            if a == "I2":
                ok = bool(F_i2 >= max_em - float(direct["reference_tol_real"]))
                reference["arms"][a] = {
                    "report_only": False, "ok": ok,
                    "F_arm": F_i2, "max_em_F": float(max_em),
                    "F_arm_minus_max_em": float(F_i2 - max_em),
                    "tol": float(direct["reference_tol_real"]),
                }
            else:
                reference["arms"][a] = {
                    "report_only": True, "ok": None,
                    "F_arm": float(arms[a]["F_final"]),
                    "F_I2": float(F_i2),
                    "F_arm_minus_F_I2": float(arms[a]["F_final"] - F_i2),
                    "note": "real panel EM arm comparison report-only per protocol",
                }
    truth = cell.get("_truth_private")
    for a in names:
        rec = arms[a]
        # G-REFERENCE
        if sim:
            diff = float(F_ref - rec["F_final"])
            ref_ok = bool(diff <= float(direct["reference_tol_sim"]))
            ref_info = {
                "report_only": False, "ok": ref_ok, "F_ref": F_ref,
                "F_arm": float(rec["F_final"]), "diff_F_ref_minus_F_arm": diff,
                "tol": float(direct["reference_tol_sim"]),
            }
            reference["arms"][a] = ref_info
        else:
            ref_info = reference["arms"][a]
            ref_ok = ref_info.get("ok")
        # G-RECOVERY
        if sim:
            rec_info = recovery_metrics(rec["params"], truth, p0i["sim_model"], DT, rec_cfg)
            rec_ok = bool(rec_info["ok"])
        else:
            rec_info = {
                "applicable": False,
                "ok": None,
                "reason": "G-RECOVERY simulation-only; real panel latent truth unavailable",
            }
            rec_ok = None
        gates = {
            "G-TERMINATE": bool(rec["terminate_ok"]),
            "G-MONO": bool(rec["mono_ok"]),
            "G-STATIONARY": bool(rec["stationary"]["ok"]),
            "G-REFERENCE": ref_ok,
            "G-RECOVERY": rec_ok,
        }
        rec["gates"] = gates
        rec["reference"] = ref_info
        rec["recovery"] = rec_info
    cell["reference"] = reference
    cell["arms_run"] = names
    cell["_truth_private"] = None
    # cell checks & all finite
    arms_clean = {a: {k: v for k, v in arms[a].items()} for a in names}
    finite_obj = {
        "data_checks": cell["data_checks"],
        "fd_checks": cell["fd_checks"],
        "reference_inference": cell.get("reference_inference", {}),
        "arms": arms_clean,
    }
    all_fin = bool(H.all_finite(finite_obj))
    fd_ok = bool(cell["fd_checks"].get("ok", False))
    ref_app = cell.get("reference_inference", {})
    ref_ok_cell = bool(ref_app.get("ok", True)) if ref_app.get("applicable", False) else True
    cell["checks"] = {
        "protocol_ok": bool(cell["protocol_ok"]),
        "data_checks_ok": bool(cell["data_checks"]["ok"]),
        "train_only": bool(cell["data_checks"]["train_only"]),
        "fd_ok": fd_ok,
        "reference_ok": ref_ok_cell,
        "all_finite": all_fin,
        "ok": bool(
            cell["protocol_ok"] and cell["data_checks"]["ok"]
            and cell["data_checks"]["train_only"] and fd_ok and ref_ok_cell and all_fin
        ),
    }
    cell["all_finite"] = all_fin
    return cell


def _run_sim_cell(proto: dict, d: int) -> dict:
    t0 = time.time()
    p0i = proto["p0i"]
    direct = p0i["direct"]
    fit_cfg = p0i["fit_cfg"]
    model = p0i["sim_model"]
    proto_info = H.sha_check_protocol(proto)
    truth, Y, meta, init = _sim_setup(proto, int(d))
    data_checks = _make_data_checks_sim(proto, int(d), Y, truth, meta)
    k = int(d)
    n = Y.shape[1]
    c0 = float(np.linalg.norm(init["C"]))
    dec = RawParam(k, n, c0, cap=float(direct["spectral_cap"]),
                   floor=float(direct["chol_floor"]),
                   raw_bounds=tuple(direct["raw_bounds"]),
                   diag_bounds=tuple(direct["raw_diag_bounds"]))
    x0, init_enc = dec.encode(init)
    init_dec = dec.decode(x0)
    F_init = float(direct_obj_grad(Y, init, model, DT, need_grad=False)["F"])
    F_init_dec = float(direct_obj_grad(Y, init_dec, model, DT, need_grad=False)["F"])
    fd_eps = float(direct["grad_fd_eps"])
    fd_tol = float(direct["grad_fd_tol"])
    fd_init = fd_param_check(Y, init, model, DT, fd_eps, fd_tol)
    fd_truth = fd_param_check(Y, truth, model, DT, fd_eps, fd_tol)
    raw_fd_init = raw_chain_fd_check(dec, Y, x0, model, DT, eps=fd_eps, tol=1e-3,
                                     n_dirs=12, seed=C.seed_for("p0i_raw_fd_v1", int(d), "sim"))
    fd_checks = {
        "init": fd_init,
        "truth": fd_truth,
        "raw_chain_init": raw_fd_init,
        "ok": bool(fd_init["ok"] and fd_truth["ok"] and raw_fd_init["ok"]),
        "eps": fd_eps,
        "tol": fd_tol,
        "raw_chain_tol": 1e-3,
    }
    # I0: frozen m6 fit_plds + traced loop
    m6_cfg = dict(fit_cfg)
    m6_cfg.update({
        "init_params": init,
        "max_iterations": int(fit_cfg["max_iterations"]),
        "rel_tol": float(fit_cfg["rel_tol"]),
        "ridge": float(fit_cfg["ridge"]),
        "spectral_cap": float(fit_cfg["spectral_cap"]),
        "m_inner": int(fit_cfg["m_inner"]),
        "m_tol": float(fit_cfg["m_tol"]),
        "max_newton": int(fit_cfg["max_newton"]),
        "newton_tol": float(fit_cfg["newton_tol"]),
    })
    res0 = m6.fit_plds(Y, k, DT, "poisson", m6_cfg, None)
    p0 = H.params_np(res0.params)
    trace0 = _trace_m6_fit(Y, init, k, DT, m6_cfg)
    trace_diff = float(max(np.max(np.abs(np.asarray(p0[kk]) - np.asarray(trace0["params"][kk])))
                           for kk in p0))
    arm0 = _evaluate_arm_common(
        Y, p0, dec, model, DT, fit_cfg, F_init, trace0["history"],
        trace0["converged"], "I0", float(direct["mono_tol"]),
        float(direct["projected_grad_tol"]))
    arm0.update({
        "fit_loglik_laplace": float(res0.fit_loglik_laplace),
        "em_iterations_frozen": int(res0.em_iterations),
        "final_est": trace0["final_est"],
        "trace_param_max_abs_diff": trace_diff,
        "trace_ok": bool(trace_diff <= 1e-8),
    })
    # I1: frozen fit_general
    res1 = C.fit_general(Y, k, model, DT, fit_cfg, init_params=init, rng=None)
    p1 = H.params_np(res1["params"])
    arm1 = _evaluate_arm_common(
        Y, p1, dec, model, DT, fit_cfg, F_init, res1["history"],
        bool(res1["converged"]), "I1", float(direct["mono_tol"]),
        float(direct["projected_grad_tol"]))
    arm1.update({
        "objective_fit_general": float(res1["objective"]),
        "iterations_fit_general": int(res1["iterations"]),
        "finite_fit_general": bool(res1["finite"]),
    })
    # I2: direct L-BFGS-B from common init
    arm2 = _optimize_direct(
        Y, dec, x0, model, DT, fit_cfg,
        int(direct["maxiter_sim"]), float(direct["gtol"]), float(direct["ftol"]),
        int(direct["maxls"]), float(direct["mono_tol"]),
        float(direct["projected_grad_tol"]), cache_tag=f"sim_d{d}_I2")
    # I3: reference multistart (4 starts)
    starts = {}
    starts["common_init"] = np.array(x0, dtype=np.float64)
    x_truth, truth_enc = dec.encode(truth)
    starts["truth"] = np.array(x_truth, dtype=np.float64)
    jitter_info = {}
    for idx, label in enumerate(("jitter_a", "jitter_b")):
        rng = np.random.default_rng(C.seed_for(direct["jitter_seed_prefix"], int(d), idx))
        noise = rng.normal(0.0, float(direct["jitter_scale"]), size=dec.dim)
        xj = np.clip(x0 + noise, dec.low, dec.high)
        starts[label] = xj
        jitter_info[label] = {
            "seed": int(C.seed_for(direct["jitter_seed_prefix"], int(d), idx)),
            "std": float(direct["jitter_scale"]), "idx": idx,
            "noise_norm": float(np.linalg.norm(noise)),
            "F_start": float(direct_obj_grad(Y, dec.decode(xj), model, DT, need_grad=False)["F"]),
        }
    i3_starts = {}
    for label in direct["reference_starts"]:
        if label not in starts:
            raise ValueError(f"unknown reference start {label}")
        r = _optimize_direct(
            Y, dec, starts[label], model, DT, fit_cfg,
            int(direct["maxiter_ref"]), float(direct["ref_gtol"]), float(direct["ref_ftol"]),
            int(direct["maxls"]), float(direct["mono_tol"]),
            float(direct["projected_grad_tol"]), cache_tag=f"sim_d{d}_I3_{label}")
        r["start"] = label
        if label in jitter_info:
            r["jitter"] = jitter_info[label]
        i3_starts[label] = r
    best_label = max(i3_starts, key=lambda lab: i3_starts[lab]["F_final"])
    best = i3_starts[best_label]
    arm3 = dict(best)
    arm3["arm"] = "I3"
    arm3["selected_start"] = best_label
    arm3["starts"] = i3_starts
    arm3["F_ref"] = float(best["F_final"])
    arm3["theta_ref"] = best["params"]
    arm3["start_encoding"] = {
        "truth": truth_enc,
        "common_init": init_enc,
        "jitter_info": jitter_info,
    }
    # reference marginal inference at theta_ref (same as I3 best params)
    ref_inf = _reference_inference(Y, arm3["theta_ref"], int(d), arm3["F_ref"], model, DT, p0i)
    cell = _base_doc(SCHEMA_CELL)
    cell.update({
        "kind": "simulation",
        "cell_key": f"sim_d{d}",
        "animal": None,
        "d": int(d),
        "model": model,
        "seed_label": p0i["sim_seed_label"],
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_doc_sha256": proto_info["design_sha256"],
        "protocol_ok": bool(proto_info["ok"]),
        "protocol_checks": proto_info["checks"],
        "data_checks": data_checks,
        "init_info": {
            "c0": c0, "encode": init_enc,
            "F_init": F_init, "F_init_decoded": F_init_dec,
            "init_decode_max_abs_diff": float(max(np.max(np.abs(np.asarray(init[kk]) - np.asarray(init_dec[kk]))) for kk in PARAM_KEYS)),
        },
        "fd_checks": fd_checks,
        "reference_inference": ref_inf,
        "arms": {"I0": arm0, "I1": arm1, "I2": arm2, "I3": arm3},
        "_truth_private": truth,
        "raw_param": {
            "c0": c0, "cap": float(direct["spectral_cap"]),
            "floor": float(direct["chol_floor"]), "dim": dec.dim,
            "A_map": "cap*tanh(||raw||_F/cap) * raw/||raw||_2 (spectral norm cap)",
        },
    })
    cell = _finalize_arms(cell, proto, cell["cell_key"], sim=True)
    cell["seconds"] = float(time.time() - t0)
    del cell["_truth_private"]
    cell = {k: v for k, v in cell.items() if not k.startswith("_")}
    cell["all_finite"] = bool(H.all_finite(cell))
    cell["checks"]["all_finite"] = cell["all_finite"]
    cell["checks"]["ok"] = bool(all(v for kk, v in cell["checks"].items() if kk != "ok"))
    return cell


def _run_real_cell(proto: dict, animal: str) -> dict:
    t0 = time.time()
    p0i = proto["p0i"]
    direct = p0i["direct"]
    fit_cfg = p0i["fit_cfg"]
    model = p0i["real_model"]
    proto_info = H.sha_check_protocol(proto)
    prep, Yfit, init = _real_setup(proto, animal)
    data_checks = _make_data_checks_real(proto, animal, prep, Yfit)
    k = int(p0i["latent_dim_real"])
    n = Yfit.shape[1]
    c0 = float(np.linalg.norm(init["C"]))
    dec = RawParam(k, n, c0, cap=float(direct["spectral_cap"]),
                   floor=float(direct["chol_floor"]),
                   raw_bounds=tuple(direct["raw_bounds"]),
                   diag_bounds=tuple(direct["raw_diag_bounds"]))
    x0, init_enc = dec.encode(init)
    init_dec = dec.decode(x0)
    F_init = float(direct_obj_grad(Yfit, init, model, DT, need_grad=False)["F"])
    F_init_dec = float(direct_obj_grad(Yfit, init_dec, model, DT, need_grad=False)["F"])
    fd_eps = float(direct["grad_fd_eps"])
    fd_tol = float(direct["grad_fd_tol"])
    fd_init = fd_param_check(Yfit, init, model, DT, fd_eps, fd_tol)
    raw_fd_init = raw_chain_fd_check(dec, Yfit, x0, model, DT, eps=fd_eps, tol=1e-3,
                                     n_dirs=12, seed=C.seed_for("p0i_raw_fd_v1", animal))
    fd_checks = {
        "init": fd_init,
        "raw_chain_init": raw_fd_init,
        "ok": bool(fd_init["ok"] and raw_fd_init["ok"]),
        "eps": fd_eps,
        "tol": fd_tol,
        "raw_chain_tol": 1e-3,
    }
    # I0: original Laplace-EM (alpha=1, no backtracking)
    em0 = _fit_original_em_general(Yfit, init, model, DT, fit_cfg)
    arm0 = _evaluate_arm_common(
        Yfit, em0["params"], dec, model, DT, fit_cfg, F_init, em0["history"],
        bool(em0["converged"]), "I0", float(direct["mono_tol"]),
        float(direct["projected_grad_tol"]))
    arm0.update({
        "em_iterations": int(em0["em_iterations"]),
        "final_est": em0["final_est"],
        "algorithm": "original Laplace-EM alpha=1 no backtracking/no rejection",
    })
    # I1: frozen fit_general (monotone backtracking)
    res1 = C.fit_general(Yfit, k, model, DT, fit_cfg, init_params=init, rng=None)
    p1 = H.params_np(res1["params"])
    arm1 = _evaluate_arm_common(
        Yfit, p1, dec, model, DT, fit_cfg, F_init, res1["history"],
        bool(res1["converged"]), "I1", float(direct["mono_tol"]),
        float(direct["projected_grad_tol"]))
    arm1.update({
        "objective_fit_general": float(res1["objective"]),
        "iterations_fit_general": int(res1["iterations"]),
        "finite_fit_general": bool(res1["finite"]),
        "algorithm": "fit_general monotonically accepted backtracking",
    })
    # I2: direct L-BFGS-B
    arm2 = _optimize_direct(
        Yfit, dec, x0, model, DT, fit_cfg,
        int(direct["maxiter_real"]), float(direct["gtol"]), float(direct["ftol"]),
        int(direct["maxls"]), float(direct["mono_tol"]),
        float(direct["projected_grad_tol"]), cache_tag=f"{animal}_I2")
    cell = _base_doc(SCHEMA_CELL)
    cell.update({
        "kind": "real",
        "cell_key": animal,
        "animal": animal,
        "d": k,
        "model": model,
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_doc_sha256": proto_info["design_sha256"],
        "protocol_ok": bool(proto_info["ok"]),
        "protocol_checks": proto_info["checks"],
        "data_checks": data_checks,
        "init_info": {
            "c0": c0, "encode": init_enc,
            "F_init": F_init, "F_init_decoded": F_init_dec,
            "init_decode_max_abs_diff": float(max(np.max(np.abs(np.asarray(init[kk]) - np.asarray(init_dec[kk]))) for kk in PARAM_KEYS)),
        },
        "fd_checks": fd_checks,
        "reference_inference": {
            "applicable": False, "ok": True,
            "reason": "I3 exact marginal reference is simulation-only (d=1,2)",
        },
        "arms": {"I0": arm0, "I1": arm1, "I2": arm2},
        "i3_not_run_reason": "protocol I3 reference starts only for d=1,2 simulations",
        "raw_param": {
            "c0": c0, "cap": float(direct["spectral_cap"]),
            "floor": float(direct["chol_floor"]), "dim": dec.dim,
            "A_map": "cap*tanh(||raw||_F/cap) * raw/||raw||_2 (spectral norm cap)",
        },
    })
    cell = _finalize_arms(cell, proto, animal, sim=False)
    cell["seconds"] = float(time.time() - t0)
    cell = {k2: v for k2, v in cell.items() if not k2.startswith("_")}
    cell["all_finite"] = bool(H.all_finite(cell))
    cell["checks"]["all_finite"] = cell["all_finite"]
    cell["checks"]["ok"] = bool(all(v for kk, v in cell["checks"].items() if kk != "ok"))
    return cell


def _cell_key_for_arg(arg: str) -> tuple[str | None, int | None]:
    if arg.startswith("sim_d"):
        return None, int(arg.split("sim_d")[1])
    return arg, None


def cmd_cell(arg: str) -> dict:
    proto = H.require_protocol()
    p0i = proto["p0i"]
    animal, d = _cell_key_for_arg(arg)
    if animal is None:
        if int(d) not in [int(x) for x in p0i["sim_dims"]]:
            raise ValueError(f"unknown sim dim {d}")
        cell = _run_sim_cell(proto, int(d))
        key = f"sim_d{d}"
    else:
        if animal not in p0i["real_animals"]:
            raise ValueError(f"unknown animal {animal}")
        cell = _run_real_cell(proto, animal)
        key = animal
    path = H.write_json(_cell_path(key), cell)
    return {"ok": bool(cell["checks"]["ok"]), "key": key, "path": str(path),
            "seconds": cell.get("seconds")}


# ---------------------------------------------------------------------------
# Aggregate / validate / check
# ---------------------------------------------------------------------------

def _cell_keys(proto: dict) -> list[str]:
    p0i = proto["p0i"]
    return [f"sim_d{int(d)}" for d in p0i["sim_dims"]] + list(p0i["real_animals"])


def _arm_i2_gate_all(cell: dict) -> bool:
    arm = cell["arms"]["I2"]
    gates = arm["gates"]
    return bool(all(v is True for v in gates.values()))


def cmd_aggregate() -> dict:
    proto = H.require_protocol()
    p0i = proto["p0i"]
    proto_info = H.sha_check_protocol(proto)
    keys = _cell_keys(proto)
    cells = {}
    cell_meta = {}
    for key in keys:
        path = _cell_path(key)
        if not path.is_file():
            raise FileNotFoundError(f"missing cell {path}")
        c = H.load_json(path)
        cells[key] = c
        cell_meta[key] = {"path": str(path.relative_to(H.ROOT)), "sha256": H.sha_file(path)}
    core = {
        "I-PROTO": bool(
            proto_info["ok"] and all(c.get("protocol_ok") for c in cells.values())
        ),
        "I-DATA": bool(all(
            c["data_checks"]["ok"] and c["data_checks"].get("train_only", False)
            and c["checks"].get("reference_ok", False) for c in cells.values()
        )),
        "I-GRAD-FD": bool(all(c["fd_checks"]["ok"] for c in cells.values())),
        "I-FINITE": bool(all(c.get("all_finite") and c["checks"].get("all_finite") for c in cells.values())),
    }
    i2_gates = {}
    arm_gate_summary = {}
    for key, c in cells.items():
        gates = c["arms"]["I2"]["gates"]
        i2_gates[key] = {
            "gates": gates,
            "all_pass_non_na": bool(all(v is True for kk, v in gates.items() if v is not None)),
            "applicable_keys": [kk for kk, v in gates.items() if v is not None],
        }
    for arm in p0i["arms"]:
        arm_gate_summary[arm] = {}
        for key, c in cells.items():
            if arm in c["arms"]:
                arm_gate_summary[arm][key] = c["arms"][arm]["gates"]
    i2_all = bool(all(v["all_pass_non_na"] for v in i2_gates.values()))
    core_pass = bool(all(core.values()))
    verdict = "PASS" if (core_pass and i2_all) else "FAIL"
    real_medians = {}
    for arm in p0i["arms"]:
        vals = {"F_final": [], "projected_grad_inf": []}
        for key in p0i["real_animals"]:
            c = cells[key]
            if arm in c["arms"]:
                vals["F_final"].append(float(c["arms"][arm]["F_final"]))
                pg = c["arms"][arm].get("stationary", {}).get("raw_projected_grad_inf")
                if pg is not None:
                    vals["projected_grad_inf"].append(float(pg))
        if vals["F_final"]:
            real_medians[arm] = {
                "F_final": vals["F_final"],
                "F_final_median": float(np.median(vals["F_final"])),
                "projected_grad_inf": vals["projected_grad_inf"],
            }
    score = _base_doc(SCHEMA_SCORE)
    score.update({
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_doc_sha256": proto_info["design_sha256"],
        "protocol_ok": bool(proto_info["ok"]),
        "protocol_checks": proto_info["checks"],
        "cells": cell_meta,
        "cell_keys": keys,
        "gates_core": core,
        "gates": core,
        "i2_gates": i2_gates,
        "arm_gate_summary": arm_gate_summary,
        "i2_all_pass": i2_all,
        "core_all_pass": core_pass,
        "verdict": verdict,
        "real_medians": real_medians,
        "gates_arm_definition": list(p0i["gates_arm"]),
        "gates_core_definition": list(p0i["gates_core"]),
        "reference_tolerances": {
            "sim": float(p0i["direct"]["reference_tol_sim"]),
            "real": float(p0i["direct"]["reference_tol_real"]),
        },
    })
    path = H.write_json(SCORE_PATH, score)
    return {"ok": True, "verdict": verdict, "path": str(path)}


def _validate_from_doc(score: dict, proto: dict) -> dict:
    proto_info = H.sha_check_protocol(proto)
    checks = {}
    checks["protocol_ok"] = bool(proto_info["ok"])
    checks["scored_false"] = score.get("scored") is False
    checks["promotion_none"] = score.get("promotion") == "none"
    keys = _cell_keys(proto)
    checks["cell_keys_match"] = list(score.get("cell_keys", [])) == keys
    cells = {}
    for key in keys:
        path = _cell_path(key)
        exists = path.is_file()
        checks[f"cell_exists_{key}"] = bool(exists)
        if not exists:
            continue
        c = H.load_json(path)
        cells[key] = c
        sha_ok = H.sha_file(path) == score.get("cells", {}).get(key, {}).get("sha256")
        checks[f"cell_sha_{key}"] = bool(sha_ok)
        checks[f"cell_scored_{key}"] = bool(c.get("scored") is False)
        checks[f"cell_promotion_{key}"] = bool(c.get("promotion") == "none")
        checks[f"cell_finite_{key}"] = bool(c.get("all_finite") is True and c.get("checks", {}).get("all_finite") is True)
        ck = c.get("checks", {})
        core_ck = {kk: vv for kk, vv in ck.items()
                   if kk in ("protocol_ok", "data_checks_ok", "train_only",
                             "fd_ok", "reference_ok", "all_finite")}
        checks[f"cell_checks_{key}"] = bool(
            len(core_ck) == 6 and all(isinstance(v, bool) for v in core_ck.values())
        )
    checks["core_gates_consistency"] = bool(
        all(score.get("gates_core", {}).get(k) == score.get("gates", {}).get(k)
            for k in proto["p0i"]["gates_core"])
    )
    recomputed_core = {
        "I-PROTO": bool(proto_info["ok"] and all(c.get("protocol_ok") for c in cells.values())),
        "I-DATA": bool(all(c["data_checks"]["ok"] and c["data_checks"].get("train_only", False)
                           and c["checks"].get("reference_ok", False) for c in cells.values())),
        "I-GRAD-FD": bool(all(c["fd_checks"]["ok"] for c in cells.values())),
        "I-FINITE": bool(all(c.get("all_finite") and c["checks"].get("all_finite") for c in cells.values())),
    }
    checks["core_gates_recomputed"] = bool(recomputed_core == score.get("gates_core"))
    i2_all = all(
        all(v is True for kk, v in cells[k]["arms"]["I2"]["gates"].items() if v is not None)
        for k in keys
    )
    expected_verdict = "PASS" if (all(recomputed_core.values()) and i2_all) else "FAIL"
    checks["verdict_consistency"] = bool(score.get("verdict") == expected_verdict)
    checks["i2_all_consistency"] = bool(score.get("i2_all_pass") == bool(i2_all))
    checks["all_checks_pass"] = bool(all(checks.values()))
    return {
        "schema": SCHEMA_VALIDATION,
        "created_utc": _now(),
        "scored": False,
        "promotion": "none",
        "score_path": SCORE_PATH,
        "score_sha256": H.sha_file(SCORE_PATH),
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
    }


def cmd_validate() -> dict:
    proto = H.require_protocol()
    score = H.load_json(SCORE_PATH)
    val = _validate_from_doc(score, proto)
    H.write_json(VALIDATION_PATH, val)
    return {"ok": val["all_checks_pass"], "path": f"{H.ROOT / VALIDATION_PATH}",
            "checks": val["checks"]}


def cmd_check() -> dict:
    proto = H.load_json(H.PROTOCOL_PATH)
    info = H.sha_check_protocol(proto)
    out = {
        "protocol_ok": bool(info["ok"]),
        "protocol_checks": info["checks"],
        "tail_direction": H.check_tail_direction(),
        "p0i_protocol": proto.get("p0i"),
        "p0h_score_exists": (H.ROOT / "results/magi_hg/p0h_stationary_calibration_score.json").is_file(),
        "p0h_validation_exists": (H.ROOT / "results/magi_hg/p0h_stationary_calibration_validation.json").is_file(),
        "p0e_cells_count": len(list((H.ROOT / "results/magi_hg/p0e_emission_ablation_cells").glob("*_cell.json"))),
        "p0g_truth_helper": bool(hasattr(G, "_make_truth")),
    }
    out["ok"] = bool(
        out["protocol_ok"] and out["tail_direction"]["ok"]
        and out["p0h_score_exists"] and out["p0h_validation_exists"]
        and out["p0e_cells_count"] == len(proto["p0i"]["real_animals"])
        and out["p0g_truth_helper"]
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="p0i_laplace_direct")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    pc = sub.add_parser("cell")
    pc.add_argument("key", help="sim_d1, sim_d2, or animal id")
    sub.add_parser("aggregate")
    sub.add_parser("validate")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        res = cmd_check()
    elif args.cmd == "cell":
        res = cmd_cell(args.key)
    elif args.cmd == "aggregate":
        res = cmd_aggregate()
    elif args.cmd == "validate":
        res = cmd_validate()
    else:
        raise ValueError(args.cmd)
    import json
    print(json.dumps(H.json_native(res), indent=1, sort_keys=True))
    return 0 if res.get("ok", True) is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
