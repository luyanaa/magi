"""MAGI-HG ETGI v2 Real-Mouse Phase 1 (etgi_v2_real1) inference & oracle engines.

Reuses verified Numba kernels from D1-R Phase 1/2/3 with explicit dt parameterization,
zero privileged neurons, unified Mode error certificates, and zero silent jitter/fallbacks:
  - 1D unit_pinf Exp-Poisson / Exp-NB: lap1, exact O(T) lap2, exact 1D HMM grid
  - 2D exact P_inf=I_2 orthogonal Exp-Poisson / Exp-NB: lap1_2d, exact O(T) Sym^3 lap2_2d
  - R5 non-log-concave NB audit (softplus_nb, exp_linear_nb): LM exact-H lap1 vs exact grid
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

from experiments.magi_hg_round import etgi_v2_d1r_common as P1
from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1
from experiments.magi_hg_round import etgi_v2_d1r2_1d as M1
from experiments.magi_hg_round import etgi_v2_d1r2_2d as M2
from experiments.magi_hg_round import etgi_v2_d1r2_r5 as R5
from experiments.magi_hg_round import etgi_v2_d1r3_2d_lap2 as M2G
from experiments.magi_hg_round import etgi_v2_d1r3_common as R3
from experiments.magi_hg_round import etgi_v2_d1r3_r5_lm as R5LM
from experiments.magi_hg_round import etgi_v2_real1_common as RC

LOG2PI = math.log(2.0 * math.pi)
_GH64_X, _GH64_W = np.polynomial.hermite_e.hermegauss(RC.GH_MOMENT_ORDER)
_GH64_W = _GH64_W / float(np.sum(_GH64_W))
_GH24_X, _GH24_W = np.polynomial.hermite_e.hermegauss(RC.GH_LAG_ORDER)
_GH24_W = _GH24_W / float(np.sum(_GH24_W))


def _A_from_alpha(alpha: float) -> float:
    return float(RC.RHO_MAX * math.tanh(float(alpha)))


def _dA_dalpha(alpha: float) -> float:
    t = math.tanh(float(alpha))
    return float(RC.RHO_MAX * (1.0 - t * t))


def _alpha_from_A(A: float) -> float:
    return float(math.atanh(float(np.clip(A / RC.RHO_MAX, -0.999999, 0.999999))))


def _svd_loadings(Y_fit: np.ndarray, rank: int) -> np.ndarray:
    X = np.log(np.asarray(Y_fit, dtype=np.float64) + 0.5)
    X = X - np.mean(X, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt[:rank].T  # (M, rank)
    return 0.35 * V


def _mom_log_r(Y_fit: np.ndarray) -> np.ndarray:
    mu = np.maximum(np.mean(Y_fit, axis=0), 1.0e-6)
    va = np.var(Y_fit, axis=0)
    out = np.empty(Y_fit.shape[1], dtype=np.float64)
    for j in range(Y_fit.shape[1]):
        if va[j] > mu[j] * 1.05:
            r0 = float(np.clip((mu[j] * mu[j]) / (va[j] - mu[j]), 0.5, 20.0))
        else:
            r0 = 5.0
        out[j] = math.log(r0)
    return out


def _central_fd_grad(fun, x: np.ndarray, bounds: np.ndarray, eps: float) -> np.ndarray:
    g = np.empty_like(x)
    for i in range(x.size):
        lo, hi = float(bounds[i, 0]), float(bounds[i, 1])
        if x[i] + eps <= hi and x[i] - eps >= lo:
            xp = x.copy(); xp[i] += eps
            xm = x.copy(); xm[i] -= eps
            g[i] = (fun(xp) - fun(xm)) / (2.0 * eps)
        elif x[i] + eps <= hi:
            xp = x.copy(); xp[i] += eps
            g[i] = (fun(xp) - fun(x)) / eps
        else:
            xm = x.copy(); xm[i] -= eps
            g[i] = (fun(x) - fun(xm)) / eps
    return g


# ---------------------------------------------------------------------------
# 1D dt-exact strictly log-concave Exp-Poisson / Exp-NB (zero privileged unit)
# ---------------------------------------------------------------------------

def build_layout_1d_real(M: int, family: str) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    blocks: list[tuple[str, int, int]] = [
        ("alpha", 0, 1),
        ("C_all", 1, 1 + M),
        ("b", 1 + M, 1 + 2 * M),
    ]
    bnds = [RC.ALPHA_BOUNDS] + [RC.C_FREE_BOUNDS] * M + [RC.B_BOUNDS] * M
    if family == "nb":
        blocks.append(("log_r", 1 + 2 * M, 1 + 3 * M))
        bnds.extend([RC.LOG_R_BOUNDS] * M)
    return blocks, np.asarray(bnds, dtype=np.float64)


def decode_1d_real(raw: np.ndarray, blocks, family: str) -> dict[str, Any]:
    x = np.asarray(raw, dtype=np.float64)
    A = 0.0; alpha = 0.0; C = None; b = None; r = None
    for name, s, e in blocks:
        if name == "alpha":
            alpha = float(x[s]); A = _A_from_alpha(alpha)
        elif name == "C_all":
            C = x[s:e].copy()
        elif name == "b":
            b = x[s:e].copy()
        elif name == "log_r":
            r = np.exp(x[s:e])
    return {
        "family": family,
        "alpha": alpha,
        "A": A,
        "Q": max(1.0 - A * A, 1.0e-15),
        "mu0": 0.0,
        "V0": 1.0,
        "C": C,
        "b": b,
        "r": r,
    }


def encode_1d_real(p: dict[str, Any], blocks, bounds: np.ndarray) -> np.ndarray:
    x = np.empty(bounds.shape[0], dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha":
            x[s] = _alpha_from_A(float(p["A"]))
        elif name == "C_all":
            x[s:e] = np.asarray(p["C"], dtype=np.float64)
        elif name == "b":
            x[s:e] = np.asarray(p["b"], dtype=np.float64)
        elif name == "log_r":
            x[s:e] = np.log(np.maximum(np.asarray(p["r"], dtype=np.float64), 1.0e-30))
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def serialize_params_1d(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "family": str(p["family"]),
        "A": float(p["A"]),
        "Q": float(p["Q"]),
        "mu0": 0.0,
        "V0": 1.0,
        "C": [float(v) for v in p["C"]],
        "b": [float(v) for v in p["b"]],
        "r": ([float(v) for v in p["r"]] if p.get("r") is not None else None),
    }


class Model1DReal:
    def __init__(self, Y: np.ndarray, family: str, dt: float) -> None:
        self.Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
        self.T, self.M = self.Y.shape
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = build_layout_1d_real(self.M, self.family)
        self._warm_z: np.ndarray | None = None

    def _unpack_r(self, p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_nb:
            return np.ones(self.M, dtype=np.float64), np.zeros(self.M, dtype=np.float64), self.y_lf
        rv = np.ascontiguousarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        yc = np.ascontiguousarray(self.y_lf + gammaln(rv)[None, :] - gammaln(self.Y + rv[None, :]))
        return rv, lrv, yc

    def eval_laplace(
        self,
        raw: np.ndarray,
        need_grad: bool = True,
        need_lap2: bool = False,
        warm: bool = False,
        z_init_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        p = decode_1d_real(raw, self.blocks, self.family)
        A = float(p["A"]); Q = float(p["Q"])
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        rv, lrv, yc = self._unpack_r(p)
        if z_init_override is not None:
            zi = np.ascontiguousarray(z_init_override, dtype=np.float64)
        elif warm and self._warm_z is not None:
            zi = np.ascontiguousarray(self._warm_z, dtype=np.float64)
        else:
            zi = np.zeros(self.T, dtype=np.float64)
        ok, rc, nit, zn, fn, g_inf, scg, sti, nde, n_bt, spd, Ld, Ls = M1._solve_mode_1d(
            zi, self.Y, yc, A, Q, 0.0, 1.0, C, b, self.logdt, RC.ETA_EXP_CAP, self.is_nb, rv, lrv,
            RC.MODE_MAX_ITER, RC.MODE_NEWTON_DEC_ERR_TOL, RC.MODE_STEP_INF_TOL,
            RC.MODE_SCALED_GRAD_INF_TOL, RC.MODE_ARMIJO_C1, RC.MODE_MAX_BACKTRACKS,
        )
        if not ok or not spd:
            raise RuntimeError(f"1d mode cert failed rc={rc} spd={spd} nit={nit} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
        if warm and z_init_override is None:
            self._warm_z = zn.copy()
        ld = 2.0 * float(np.sum(np.log(Ld)))
        ll_lap1 = -(float(fn) + 0.5 * ld - 0.5 * float(self.T) * LOG2PI)

        grad_raw = None
        if need_grad:
            psi_r = digamma(rv) if self.is_nb else np.zeros(self.M, dtype=np.float64)
            psi_yr = digamma(self.Y + rv[None, :]) if self.is_nb else np.zeros((1, 1), dtype=np.float64)
            _, gA, gQ, _, _, gC, gb, glogr = M1._traj_lap1_grad_nb_numba(
                zn, self.Y, yc, A, Q, 0.0, 1.0, C, b, self.logdt, self.is_nb, rv, lrv, psi_r, psi_yr, Ld, Ls,
            )
            grad_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
            gA_tot = float(gA) + float(gQ) * (-2.0 * A)
            for name, s, e in self.blocks:
                if name == "alpha":
                    grad_raw[s] = gA_tot * _dA_dalpha(p["alpha"])
                elif name == "C_all":
                    grad_raw[s:e] = gC
                elif name == "b":
                    grad_raw[s:e] = gb
                elif name == "log_r":
                    grad_raw[s:e] = glogr

        ll_lap2 = c2 = b4 = b31 = b32 = None
        if need_lap2:
            ok2, c2v, b4v, b31v, b32v = M1._traj_lap2_correction_numba(
                zn, self.Y, yc, C, b, self.logdt, self.is_nb, rv, lrv, Ld, Ls,
            )
            if not ok2 or not math.isfinite(c2v) or abs(c2v) > RC.LAP2_ABS_CORR_CAP:
                raise RuntimeError(f"1d lap2 out of range ok={ok2} c2={c2v}")
            c2 = float(c2v); b4 = float(b4v); b31 = float(b31v); b32 = float(b32v)
            ll_lap2 = float(ll_lap1 + c2)

        return {
            "ll_lap1": float(ll_lap1),
            "ll_lap2": ll_lap2,
            "c2": c2,
            "b4": b4,
            "b31": b31,
            "b32": b32,
            "grad_raw": grad_raw,
            "z_mode": zn,
            "params": p,
            "mode_cert": {
                "cert_ok": True,
                "hess_spd_ok": True,
                "nit": int(nit),
                "n_backtracks": int(n_bt),
                "grad_inf": float(g_inf),
                "scaled_grad_inf": float(scg),
                "step_inf": float(sti),
                "newton_dec_err": float(nde),
            },
        }


class Grid1DReal:
    def __init__(self, Y: np.ndarray, family: str, dt: float, z_grid: np.ndarray) -> None:
        self.Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
        self.T, self.M = self.Y.shape
        self.y_lf_sum = float(np.sum(gammaln(self.Y + 1.0)))
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.z_grid = np.ascontiguousarray(z_grid, dtype=np.float64)
        self.G = int(self.z_grid.shape[0])
        self.blocks, self.bounds = build_layout_1d_real(self.M, self.family)

    def eval_obj_grad(self, raw: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
        p = decode_1d_real(raw, self.blocks, self.family)
        A = float(p["A"]); Q = float(p["Q"])
        C = p["C"]; b = p["b"]
        eta = self.z_grid[:, None] * C[None, :] + b[None, :]
        if np.any(eta > RC.ETA_EXP_CAP) or not np.isfinite(eta).all():
            raise RuntimeError("eta overflow in 1d grid")
        loglam = self.logdt + eta
        if not self.is_nb:
            lam = np.exp(loglam)
            ll_tab = np.ascontiguousarray((self.Y @ loglam.T) - np.sum(lam, axis=1)[None, :])
            y_const = self.y_lf_sum
        else:
            rv = p["r"]
            diff = loglam - np.log(rv)[None, :]
            p_nb = expit(diff)
            q_nb = 1.0 - p_nb
            log_p = -np.logaddexp(0.0, -diff)
            log_q = -np.logaddexp(0.0, diff)
            ll_tab = np.ascontiguousarray((self.Y @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
            y_const = self.y_lf_sum + float(self.T * np.sum(gammaln(rv)) - np.sum(gammaln(self.Y + rv[None, :])))
        T_mat, pi0, diff_T, _ = G1.build_transition_and_prior(self.z_grid, A, Q, 0.0, 1.0)
        T_c = np.ascontiguousarray(T_mat)
        pi0_c = np.ascontiguousarray(pi0)
        ll_nc, gam, bm, u_fb, ap = G1._hmm_fb_traj_numba(ll_tab, T_c, pi0_c)
        G_sum = np.sum(gam, axis=0)
        GY = gam.T @ self.Y
        xi_sum = (ap.T @ u_fb) * T_c if self.T > 1 else np.zeros_like(T_c)
        log_marg = float(ll_nc - y_const)

        if not self.is_nb:
            score_eta = GY - G_sum[:, None] * lam
            dl_dlogr = np.zeros(self.M, dtype=np.float64)
        else:
            score_eta = GY * q_nb - G_sum[:, None] * (rv[None, :] * p_nb)
            psi_part = np.sum(digamma(self.Y + rv[None, :]), axis=0) - float(self.T) * digamma(rv)
            dl_dlogr = rv * (psi_part + np.sum(G_sum[:, None] * (log_q + p_nb), axis=0)) - np.sum(GY * q_nb, axis=0)
        dl_db = np.sum(score_eta, axis=0)
        dl_dC = np.sum(score_eta * self.z_grid[:, None], axis=0)

        dl_dA = dl_dQ = 0.0
        if self.T > 1:
            row_xi = np.sum(xi_sum, axis=1)
            dlogT_A = (diff_T * self.z_grid[:, None]) / Q
            dl_dA = float(np.sum(xi_sum * dlogT_A) - np.sum(row_xi * np.sum(T_c * dlogT_A, axis=1)))
            dlogT_Q = 0.5 * (diff_T * diff_T) / (Q * Q)
            dl_dQ = float(np.sum(xi_sum * dlogT_Q) - np.sum(row_xi * np.sum(T_c * dlogT_Q, axis=1)))

        gA_tot = (-dl_dA) + (-dl_dQ) * (-2.0 * A)
        g_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
        for name, s, e in self.blocks:
            if name == "alpha":
                g_raw[s] = gA_tot * _dA_dalpha(p["alpha"])
            elif name == "C_all":
                g_raw[s:e] = -dl_dC
            elif name == "b":
                g_raw[s:e] = -dl_db
            elif name == "log_r":
                g_raw[s:e] = -dl_dlogr
        return float(-log_marg), g_raw, {
            "log_marg_lik": log_marg,
            "max_boundary_mass": float(bm),
            "params": p,
        }


def eval_1d_grid_ll_only(Y: np.ndarray, p: dict[str, Any], family: str, dt: float, zmax: float = RC.GRID_ZMAX, G: int = RC.GRID_G) -> dict[str, float]:
    Ya = np.asarray(Y, dtype=np.float64)
    T, M = Ya.shape
    A = float(p["A"]); Q = max(1.0 - A * A, 1.0e-15)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    z_grid = G1.make_grid(zmax, G)
    eta = z_grid[:, None] * C[None, :] + b[None, :]
    loglam = math.log(dt) + np.minimum(eta, RC.ETA_EXP_CAP)
    y_lf = gammaln(Ya + 1.0)
    if family == "poisson":
        lam = np.exp(loglam)
        ll_tab = np.ascontiguousarray((Ya @ loglam.T) - np.sum(lam, axis=1)[None, :])
        y_c = float(np.sum(y_lf))
    else:
        rv = np.asarray(p["r"], dtype=np.float64)
        diff = loglam - np.log(rv)[None, :]
        log_p = -np.logaddexp(0.0, -diff)
        log_q = -np.logaddexp(0.0, diff)
        ll_tab = np.ascontiguousarray((Ya @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
        y_c = float(np.sum(y_lf) + T * np.sum(gammaln(rv)) - np.sum(gammaln(Ya + rv[None, :])))
    T_mat, pi0, _, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, 1.0)
    ll_nc, _, bm = G1._hmm_fwd_only_numba(ll_tab, np.ascontiguousarray(T_mat), np.ascontiguousarray(pi0))
    ll = float(ll_nc - y_c)
    if bm > RC.GRID_BOUNDARY_MASS_TOL and G < RC.GRID_G_REF:
        return eval_1d_grid_ll_only(Ya, p, family, dt, zmax=2.0 * zmax, G=RC.GRID_G_REF)
    return {
        "log_marg_lik": ll,
        "nll_per_cell": float(-ll / float(T * M)),
        "max_boundary_mass": float(bm),
        "grid_G": int(G),
    }


def make_1d_multistarts(Y_fit: np.ndarray, family: str, dt: float, seed_prefix: tuple[Any, ...], n_starts: int = RC.N_STARTS_R1A) -> list[np.ndarray]:
    blocks, bounds = build_layout_1d_real(Y_fit.shape[1], family)
    M = Y_fit.shape[1]
    c_svd = _svd_loadings(Y_fit, 1)[:, 0]
    b0 = np.log(np.maximum(np.mean(Y_fit, axis=0) / dt, 1.0e-3))
    lr0 = _mom_log_r(Y_fit)
    a_sched = (0.55, 0.85, 0.96)
    starts: list[np.ndarray] = []
    for k in range(n_starts):
        rng = np.random.default_rng(RC.real1_seed("init1d", *seed_prefix, k))
        x = np.empty(bounds.shape[0], dtype=np.float64)
        ck = c_svd * (1.0 if k != 1 else -1.0) + 0.08 * np.clip(rng.standard_normal(M), -2.0, 2.0)
        bk = b0 + 0.05 * np.clip(rng.standard_normal(M), -2.0, 2.0)
        for name, s, e in blocks:
            if name == "alpha":
                x[s] = _alpha_from_A(a_sched[k % len(a_sched)])
            elif name == "C_all":
                x[s:e] = ck
            elif name == "b":
                x[s:e] = bk
            elif name == "log_r":
                x[s:e] = lr0 + 0.15 * np.clip(rng.standard_normal(M), -2.0, 2.0)
        starts.append(np.clip(x, bounds[:, 0], bounds[:, 1]))
    return starts


def fit_1d_real(Y_fit: np.ndarray, family: str, dt: float, engine: str, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    if engine == "grid":
        z_grid = G1.make_grid(RC.GRID_ZMAX, RC.GRID_G)
        prob = Grid1DReal(Y_fit, family, dt, z_grid)
        x0 = np.clip(np.asarray(raw0, dtype=np.float64), prob.bounds[:, 0], prob.bounds[:, 1])

        def fg(x):
            try:
                f, g, _ = prob.eval_obj_grad(x)
                if not (math.isfinite(f) and np.isfinite(g).all()):
                    return 1.0e300, np.zeros_like(x)
                return f, g
            except Exception:
                return 1.0e300, np.zeros_like(x)

        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=prob.bounds,
                       options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, prob.bounds[:, 0], prob.bounds[:, 1])
        ff, gf, mf = prob.eval_obj_grad(xf)
        widened = False
        if mf["max_boundary_mass"] > RC.GRID_BOUNDARY_MASS_TOL:
            widened = True
            prob_w = Grid1DReal(Y_fit, family, dt, G1.make_grid(2.0 * RC.GRID_ZMAX, RC.GRID_G_REF))
            def fg_w(x):
                try:
                    fw, gw, _ = prob_w.eval_obj_grad(x)
                    if not (math.isfinite(fw) and np.isfinite(gw).all()):
                        return 1.0e300, np.zeros_like(x)
                    return fw, gw
                except Exception:
                    return 1.0e300, np.zeros_like(x)
            res = minimize(fg_w, xf, method="L-BFGS-B", jac=True, bounds=prob_w.bounds,
                           options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
            prob = prob_w
            xf = np.clip(res.x, prob.bounds[:, 0], prob.bounds[:, 1])
            ff, gf, mf = prob.eval_obj_grad(xf)
        pf = mf["params"]
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        ok = bool(mf["max_boundary_mass"] <= RC.GRID_BOUNDARY_MASS_TOL and math.isfinite(ff))
        return {
            "engine": "grid", "ok": ok, "cert_ok": ok,
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit),
            "log_marg_lik_final": float(-ff), "ll_grid_at_final": float(-ff),
            "projected_grad_inf": L1.projected_grad_inf(gf, xf, prob.bounds),
            "max_boundary_mass": float(mf["max_boundary_mass"]), "grid_widened": widened,
            "params": serialize_params_1d(pf),
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    mod = Model1DReal(Y_fit, family, dt)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    if engine == "lap1":
        def fg(x):
            try:
                ev = mod.eval_laplace(x, need_grad=True, need_lap2=False, warm=True)
                fv = -ev["ll_lap1"]; gv = ev["grad_raw"]
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                       options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=True, need_lap2=True, warm=False)
        gr = eval_1d_grid_ll_only(Y_fit, evf["params"], family, dt)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        ok = bool(evf["mode_cert"]["cert_ok"] and math.isfinite(evf["ll_lap1"]))
        return {
            "engine": "lap1", "ok": ok, "cert_ok": bool(evf["mode_cert"]["cert_ok"]),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit),
            "log_marg_lik_final": float(evf["ll_lap1"]),
            "ll_lap2_at_final": float(evf["ll_lap2"]),
            "ll_grid_at_final": float(gr["log_marg_lik"]),
            "c2_at_final": float(evf["c2"]),
            "projected_grad_inf": L1.projected_grad_inf(evf["grad_raw"], xf, mod.bounds),
            "mode_cert": evf["mode_cert"],
            "params": serialize_params_1d(evf["params"]),
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    if engine == "lap2":
        bounds = mod.bounds
        def fg2(x):
            try:
                ev0 = mod.eval_laplace(x, need_grad=False, need_lap2=True, warm=True)
                fv = -ev0["ll_lap2"]
                if not math.isfinite(fv):
                    return 1.0e300, np.zeros_like(x)
                zb = ev0["z_mode"]
                def f_sub(zx):
                    return -mod.eval_laplace(zx, need_grad=False, need_lap2=True, warm=False, z_init_override=zb)["ll_lap2"]
                gv = _central_fd_grad(f_sub, x, bounds, RC.LAP2_FD_EPS)
                if not np.isfinite(gv).all():
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg2, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": RC.LAP2_MAXITER, "ftol": RC.LAP2_FTOL, "gtol": RC.LAP2_GTOL, "maxcor": 20})
        xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=False, need_lap2=True, warm=False)
        gr = eval_1d_grid_ll_only(Y_fit, evf["params"], family, dt)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        ok = bool(evf["mode_cert"]["cert_ok"] and math.isfinite(evf["ll_lap2"]))
        return {
            "engine": "lap2", "ok": ok, "cert_ok": bool(evf["mode_cert"]["cert_ok"]),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit),
            "log_marg_lik_final": float(evf["ll_lap2"]),
            "ll_lap1_at_final": float(evf["ll_lap1"]),
            "ll_grid_at_final": float(gr["log_marg_lik"]),
            "c2_at_final": float(evf["c2"]),
            "b4": float(evf["b4"]), "b31": float(evf["b31"]), "b32": float(evf["b32"]),
            "mode_cert": evf["mode_cert"],
            "params": serialize_params_1d(evf["params"]),
            "runtime_seconds": float(time.perf_counter() - t0),
        }
    raise ValueError(f"unknown 1d engine: {engine}")


def _gh_zero_and_tails_from_loglam(loglam_gm: np.ndarray, weights: np.ndarray, family: str, r: np.ndarray | None, tail_ks: tuple[int, ...]) -> tuple[list[float], dict[str, list[float]]]:
    G, M = loglam_gm.shape
    zero_p = np.zeros(M, dtype=np.float64)
    kmax = max(tail_ks)
    cdf_mat = np.zeros((kmax, M), dtype=np.float64)
    if family == "poisson":
        for j in range(M):
            ll = loglam_gm[:, j]
            safe = ll < 40.0
            lam = np.exp(np.minimum(ll, 40.0))
            p0 = np.where(safe, np.exp(-np.minimum(lam, 745.0)), 0.0)
            zero_p[j] = float(np.dot(weights, p0))
            for y in range(kmax):
                lpy = np.where(safe, y * ll - lam - float(gammaln(y + 1.0)), -1.0e9)
                py = np.where(lpy > -745.0, np.exp(np.maximum(lpy, -745.0)), 0.0)
                cdf_mat[y, j] = float(np.dot(weights, py))
    else:
        rv = np.asarray(r, dtype=np.float64)
        lrv = np.log(rv)
        for j in range(M):
            rj = float(rv[j]); lrj = float(lrv[j])
            gr = float(gammaln(rj))
            diff = loglam_gm[:, j] - lrj
            log_p = -np.logaddexp(0.0, -diff)
            log_q = -np.logaddexp(0.0, diff)
            lp0 = rj * log_q
            p0 = np.where(lp0 > -745.0, np.exp(np.maximum(lp0, -745.0)), 0.0)
            zero_p[j] = float(np.dot(weights, p0))
            for y in range(kmax):
                lpy = float(gammaln(y + rj)) - gr - float(gammaln(y + 1.0)) + rj * log_q + y * log_p
                py = np.where(lpy > -745.0, np.exp(np.maximum(lpy, -745.0)), 0.0)
                cdf_mat[y, j] = float(np.dot(weights, py))
    cum = np.cumsum(cdf_mat, axis=0)
    tails = {str(k): np.clip(1.0 - cum[k - 1], 0.0, 1.0).tolist() for k in tail_ks}
    return np.clip(zero_p, 0.0, 1.0).tolist(), tails


def eval_1d_real(Y_eval: np.ndarray, p: dict[str, Any], family: str, dt: float, tail_ks: tuple[int, ...]) -> dict[str, Any]:
    ev = eval_1d_grid_ll_only(Y_eval, p, family, dt)
    A = float(p["A"])
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    r = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    mu_exp = math.log(dt) + b + 0.5 * (C * C)
    if float(np.max(mu_exp)) > 200.0:
        moments = {"overflow": True, "stat_mean": None, "stat_var": None, "stat_fano": None, "stat_cov": None, "lag_covs": None}
    else:
        mu = np.exp(mu_exp)
        cc = np.outer(C, C)
        mu_mu = np.outer(mu, mu)
        cov0 = mu_mu * np.expm1(cc) + np.diag(mu)
        if r is not None:
            cov0 = cov0 + np.diag((mu * mu) * np.exp(C * C) / r)
        lag_covs = {str(k): (mu_mu * np.expm1(cc * (A ** int(k)))).tolist() for k in RC.LAGS}
        var0 = np.diag(cov0)
        moments = {
            "overflow": False,
            "stat_mean": mu.tolist(),
            "stat_var": var0.tolist(),
            "stat_fano": (var0 / np.maximum(mu, 1.0e-300)).tolist(),
            "stat_cov": cov0.tolist(),
            "lag_covs": lag_covs,
        }
    loglam_gm = math.log(dt) + _GH64_X[:, None] * C[None, :] + b[None, :]
    zero_p, tails = _gh_zero_and_tails_from_loglam(loglam_gm, _GH64_W, family, r, tail_ks)
    moments["zero_rate"] = zero_p
    moments["tail_ge_k"] = tails
    return {
        "eval_nll": ev["nll_per_cell"],
        "eval_log_marg_lik": ev["log_marg_lik"],
        "eval_max_boundary_mass": ev["max_boundary_mass"],
        "eval_grid_G": ev["grid_G"],
        "moments": moments,
    }


# ---------------------------------------------------------------------------
# 2D exact P_inf = I_2 orthogonal gauge Exp-Poisson / Exp-NB
# ---------------------------------------------------------------------------

def build_layout_2d_pinf(M: int, family: str) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    blocks: list[tuple[str, int, int]] = [
        ("u12", 0, 2),
        ("phi", 2, 3),
        ("C", 3, 3 + 2 * M),
        ("b", 3 + 2 * M, 3 + 3 * M),
    ]
    bnds = [RC.ALPHA_BOUNDS, RC.ALPHA_BOUNDS, RC.PHI_BOUNDS] + [RC.C_FREE_BOUNDS] * (2 * M) + [RC.B_BOUNDS] * M
    if family == "nb":
        blocks.append(("log_r", 3 + 3 * M, 3 + 4 * M))
        bnds.extend([RC.LOG_R_BOUNDS] * M)
    return blocks, np.asarray(bnds, dtype=np.float64)


def decode_2d_pinf(raw: np.ndarray, M: int, blocks, family: str) -> dict[str, Any]:
    x = np.asarray(raw, dtype=np.float64)
    u1, u2 = float(x[0]), float(x[1])
    phi = float(x[2])
    s1 = _A_from_alpha(u1)
    s2 = _A_from_alpha(u2)
    cp, sp = math.cos(phi), math.sin(phi)
    R = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)
    S_diag = np.array([s1, s2], dtype=np.float64)
    A = S_diag[:, None] * R
    Q = np.diag([max(1.0 - s1 * s1, 1.0e-15), max(1.0 - s2 * s2, 1.0e-15)])
    C = b = r = None
    for name, s, e in blocks:
        if name == "C":
            C = x[s:e].reshape(M, 2).copy()
        elif name == "b":
            b = x[s:e].copy()
        elif name == "log_r":
            r = np.exp(x[s:e])
    return {
        "family": family,
        "u1": u1, "u2": u2, "phi": phi,
        "s1": s1, "s2": s2, "R": R,
        "A": A, "Q": Q,
        "mu0": np.zeros(2, dtype=np.float64),
        "V0": np.eye(2, dtype=np.float64),
        "C": C, "b": b, "r": r,
    }


def encode_2d_pinf(p: dict[str, Any], blocks, bounds: np.ndarray) -> np.ndarray:
    x = np.empty(bounds.shape[0], dtype=np.float64)
    for name, s, e in blocks:
        if name == "u12":
            x[s] = _alpha_from_A(float(p["s1"]))
            x[s + 1] = _alpha_from_A(float(p["s2"]))
        elif name == "phi":
            x[s] = float(p["phi"])
        elif name == "C":
            x[s:e] = np.asarray(p["C"], dtype=np.float64).reshape(-1)
        elif name == "b":
            x[s:e] = np.asarray(p["b"], dtype=np.float64)
        elif name == "log_r":
            x[s:e] = np.log(np.maximum(np.asarray(p["r"], dtype=np.float64), 1.0e-30))
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def serialize_params_2d(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "family": str(p["family"]),
        "s1": float(p["s1"]),
        "s2": float(p["s2"]),
        "phi": float(p["phi"]),
        "A": np.asarray(p["A"], dtype=np.float64).tolist(),
        "Q": np.asarray(p["Q"], dtype=np.float64).tolist(),
        "mu0": [0.0, 0.0],
        "V0": [[1.0, 0.0], [0.0, 1.0]],
        "C": np.asarray(p["C"], dtype=np.float64).tolist(),
        "b": [float(v) for v in p["b"]],
        "r": ([float(v) for v in p["r"]] if p.get("r") is not None else None),
    }


class Model2DPinf:
    def __init__(self, Y: np.ndarray, family: str, dt: float) -> None:
        self.Y = np.ascontiguousarray(np.asarray(Y, dtype=np.float64))
        self.T, self.M = self.Y.shape
        self.family = str(family)
        self.is_nb = self.family == "nb"
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.y_lf = np.ascontiguousarray(gammaln(self.Y + 1.0))
        self.blocks, self.bounds = build_layout_2d_pinf(self.M, self.family)
        self._warm_z: np.ndarray | None = None

    def _unpack_r(self, p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_nb:
            return np.ones(self.M, dtype=np.float64), np.zeros(self.M, dtype=np.float64), self.y_lf
        rv = np.ascontiguousarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        yc = np.ascontiguousarray(self.y_lf + gammaln(rv)[None, :] - gammaln(self.Y + rv[None, :]))
        return rv, lrv, yc

    def eval_laplace(
        self,
        raw: np.ndarray,
        need_grad: bool = True,
        need_lap2: bool = False,
        warm: bool = False,
        z_init_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        p = decode_2d_pinf(raw, self.M, self.blocks, self.family)
        A = np.ascontiguousarray(p["A"], dtype=np.float64)
        Q = np.ascontiguousarray(p["Q"], dtype=np.float64)
        invQ = np.ascontiguousarray(np.diag([1.0 / Q[0, 0], 1.0 / Q[1, 1]]))
        logQ = float(math.log(Q[0, 0]) + math.log(Q[1, 1]))
        mu0 = np.zeros(2, dtype=np.float64)
        invV0 = np.eye(2, dtype=np.float64)
        C = np.ascontiguousarray(p["C"], dtype=np.float64)
        b = np.ascontiguousarray(p["b"], dtype=np.float64)
        rv, lrv, yc = self._unpack_r(p)
        if z_init_override is not None:
            zi = np.ascontiguousarray(z_init_override, dtype=np.float64)
        elif warm and self._warm_z is not None:
            zi = np.ascontiguousarray(self._warm_z, dtype=np.float64)
        else:
            zi = np.zeros((self.T, 2), dtype=np.float64)
        ok, rc, nit, zn, fn, nde, sti, scg, spd, Ld, Ls = M2G._solve_mode_2d_gen(
            zi, self.Y, yc, A, invQ, logQ, mu0, invV0, 0.0, C, b, self.logdt, RC.ETA_EXP_CAP, self.is_nb, rv, lrv,
            RC.MODE_MAX_ITER, RC.MODE_NEWTON_DEC_ERR_TOL, RC.MODE_STEP_INF_TOL,
            RC.MODE_SCALED_GRAD_INF_TOL, RC.MODE_ARMIJO_C1, RC.MODE_MAX_BACKTRACKS,
        )
        if not ok or not spd:
            raise RuntimeError(f"2d mode cert failed rc={rc} spd={spd} nit={nit} nd={nde:.2e} st={sti:.2e} sg={scg:.2e}")
        if warm and z_init_override is None:
            self._warm_z = zn.copy()
        ld = 2.0 * float(np.sum(np.log(Ld[:, 0, 0]) + np.log(Ld[:, 1, 1])))
        ll_lap1 = -(float(fn) + 0.5 * ld - float(self.T) * LOG2PI)

        grad_raw = None
        if need_grad:
            T = self.T
            S, Roff = M2._block2_takahashi(Ld, Ls)
            G_A = np.zeros((2, 2), dtype=np.float64)
            G_Q = np.zeros((2, 2), dtype=np.float64)
            G_C = np.zeros((self.M, 2), dtype=np.float64)
            G_b = np.zeros(self.M, dtype=np.float64)
            G_logr = np.zeros(self.M, dtype=np.float64)
            if T > 1:
                S_sum0 = np.sum(S[:T - 1], axis=0)
                S_sum1 = np.sum(S[1:], axis=0)
                R_sum = np.sum(Roff, axis=0)
                Res = zn[1:] - zn[:-1] @ A.T
                G_A -= (invQ @ Res.T) @ zn[:-1]
                G_A += invQ @ (A @ S_sum0 - R_sum)
                Sres = Res.T @ Res
                G_Q += 0.5 * ((T - 1) * invQ - invQ @ Sres @ invQ)
                G_Q += 0.5 * (-invQ @ S_sum1 @ invQ - invQ @ (A @ S_sum0 @ A.T) @ invQ
                              + invQ @ (R_sum @ A.T + A @ R_sum.T) @ invQ)
            eta = zn @ C.T + b[None, :]
            loglam = self.logdt + eta
            Adiag = np.einsum("ij,tjk,ik->ti", C, S, C)
            if not self.is_nb:
                d1 = np.exp(loglam) - self.Y
                d2 = np.exp(loglam)
                d3 = d2
            else:
                psi_r = digamma(rv)
                diff = loglam - lrv[None, :]
                p_nb = expit(diff)
                q_nb = 1.0 - p_nb
                log_q = -np.logaddexp(0.0, diff)
                yr = self.Y + rv[None, :]
                d1 = yr * p_nb - self.Y
                d2 = yr * (p_nb * q_nb)
                d3 = d2 * (1.0 - 2.0 * p_nb)
                psi_yr = digamma(yr)
                G_logr += np.sum(
                    rv[None, :] * (psi_r[None, :] - psi_yr - log_q) + self.Y * q_nb - rv[None, :] * p_nb,
                    axis=0,
                )
                d1_dlogr = p_nb * (rv[None, :] - yr * q_nb)
                d2_dlogr = (p_nb * q_nb) * (rv[None, :] - yr * (1.0 - 2.0 * p_nb))
                G_logr += 0.5 * np.sum(Adiag * d2_dlogr, axis=0)
            G_C += d1.T @ zn
            G_b += np.sum(d1, axis=0)
            for t in range(T):
                G_C += d2[t][:, None] * (C @ S[t])
            G_C += (0.5 * Adiag * d3).T @ zn
            G_b += 0.5 * np.sum(Adiag * d3, axis=0)
            ell_z = (0.5 * Adiag * d3) @ C
            w = M2._block2_solve(Ld, Ls, np.ascontiguousarray(ell_z))
            if T > 1:
                v = w[1:] - w[:-1] @ A.T
                G_A += (invQ @ v.T) @ zn[:-1] + (invQ @ Res.T) @ w[:-1]
                gvq = (invQ @ v.T) @ (Res @ invQ)
                G_Q += 0.5 * (gvq + gvq.T)
            u_obs = w @ C.T
            G_C -= (d2 * u_obs).T @ zn + d1.T @ w
            G_b -= np.sum(d2 * u_obs, axis=0)
            if self.is_nb:
                G_logr -= np.sum(u_obs * d1_dlogr, axis=0)

            G_Q = 0.5 * (G_Q + G_Q.T)
            s1, s2 = float(p["s1"]), float(p["s2"])
            u1, u2 = float(p["u1"]), float(p["u2"])
            R = p["R"]
            J = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
            S_mat = np.diag([s1, s2])
            grad_raw = np.empty(self.bounds.shape[0], dtype=np.float64)
            grad_raw[0] = (float(np.dot(G_A[0], R[0])) - 2.0 * s1 * float(G_Q[0, 0])) * _dA_dalpha(u1)
            grad_raw[1] = (float(np.dot(G_A[1], R[1])) - 2.0 * s2 * float(G_Q[1, 1])) * _dA_dalpha(u2)
            grad_raw[2] = float(np.sum(G_A * (S_mat @ J @ R)))
            for name, s, e in self.blocks:
                if name == "C":
                    grad_raw[s:e] = G_C.reshape(-1)
                elif name == "b":
                    grad_raw[s:e] = G_b
                elif name == "log_r":
                    grad_raw[s:e] = G_logr

        ll_lap2 = c2 = b4 = b31 = b32 = None
        if need_lap2:
            ok2, c2v, b4v, b31v, b32v = M2G._traj_lap2_2d_numba(
                zn, self.Y, yc, C, b, self.logdt, self.is_nb, rv, lrv, Ld, Ls,
            )
            if not ok2 or not math.isfinite(c2v) or abs(c2v) > RC.LAP2_ABS_CORR_CAP:
                raise RuntimeError(f"2d lap2 out of range ok={ok2} c2={c2v}")
            c2 = float(c2v); b4 = float(b4v); b31 = float(b31v); b32 = float(b32v)
            ll_lap2 = float(ll_lap1 + c2)

        return {
            "ll_lap1": float(ll_lap1),
            "ll_lap2": ll_lap2,
            "c2": c2, "b4": b4, "b31": b31, "b32": b32,
            "grad_raw": grad_raw,
            "z_mode": zn,
            "params": p,
            "mode_cert": {
                "cert_ok": True, "hess_spd_ok": True,
                "nit": int(nit),
                "newton_dec_err": float(nde), "step_inf": float(sti), "scaled_grad_inf": float(scg),
            },
        }


def make_2d_multistarts(Y_fit: np.ndarray, family: str, dt: float, seed_prefix: tuple[Any, ...], n_starts: int = RC.N_STARTS_R1B) -> list[np.ndarray]:
    M = Y_fit.shape[1]
    blocks, bounds = build_layout_2d_pinf(M, family)
    C_svd = _svd_loadings(Y_fit, 2)
    b0 = np.log(np.maximum(np.mean(Y_fit, axis=0) / dt, 1.0e-3))
    lr0 = _mom_log_r(Y_fit)
    sched = ((0.85, 0.55, 0.15), (0.95, 0.40, -0.25))
    starts: list[np.ndarray] = []
    for k in range(n_starts):
        rng = np.random.default_rng(RC.real1_seed("init2d", *seed_prefix, k))
        s1, s2, phi = sched[k % len(sched)]
        x = np.empty(bounds.shape[0], dtype=np.float64)
        Ck = C_svd + 0.08 * np.clip(rng.standard_normal((M, 2)), -2.0, 2.0)
        bk = b0 + 0.05 * np.clip(rng.standard_normal(M), -2.0, 2.0)
        for name, s, e in blocks:
            if name == "u12":
                x[s] = _alpha_from_A(s1); x[s + 1] = _alpha_from_A(s2)
            elif name == "phi":
                x[s] = phi
            elif name == "C":
                x[s:e] = Ck.reshape(-1)
            elif name == "b":
                x[s:e] = bk
            elif name == "log_r":
                x[s:e] = lr0 + 0.15 * np.clip(rng.standard_normal(M), -2.0, 2.0)
        starts.append(np.clip(x, bounds[:, 0], bounds[:, 1]))
    return starts


def fit_2d_pinf(Y_fit: np.ndarray, family: str, dt: float, engine: str, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = Model2DPinf(Y_fit, family, dt)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
    if engine == "lap1_2d":
        def fg(x):
            try:
                ev = mod.eval_laplace(x, need_grad=True, need_lap2=False, warm=True)
                fv = -ev["ll_lap1"]; gv = ev["grad_raw"]
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                       options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, mod.bounds[:, 0], mod.bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=True, need_lap2=True, warm=False)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        ok = bool(evf["mode_cert"]["cert_ok"] and math.isfinite(evf["ll_lap1"]))
        return {
            "engine": "lap1_2d", "ok": ok, "cert_ok": bool(evf["mode_cert"]["cert_ok"]),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit),
            "log_marg_lik_final": float(evf["ll_lap1"]),
            "ll_lap2_at_final": float(evf["ll_lap2"]),
            "c2_at_final": float(evf["c2"]),
            "b4": float(evf["b4"]), "b31": float(evf["b31"]), "b32": float(evf["b32"]),
            "projected_grad_inf": L1.projected_grad_inf(evf["grad_raw"], xf, mod.bounds),
            "mode_cert": evf["mode_cert"],
            "params": serialize_params_2d(evf["params"]),
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    if engine == "lap2_2d":
        bounds = mod.bounds
        def fg2(x):
            try:
                ev0 = mod.eval_laplace(x, need_grad=False, need_lap2=True, warm=True)
                fv = -ev0["ll_lap2"]
                if not math.isfinite(fv):
                    return 1.0e300, np.zeros_like(x)
                zb = ev0["z_mode"]
                def f_sub(zx):
                    return -mod.eval_laplace(zx, need_grad=False, need_lap2=True, warm=False, z_init_override=zb)["ll_lap2"]
                gv = _central_fd_grad(f_sub, x, bounds, RC.LAP2_FD_EPS)
                if not np.isfinite(gv).all():
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg2, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": RC.LAP2_MAXITER, "ftol": RC.LAP2_FTOL, "gtol": RC.LAP2_GTOL, "maxcor": 25})
        xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        evf = mod.eval_laplace(xf, need_grad=False, need_lap2=True, warm=False)
        msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
        ok = bool(evf["mode_cert"]["cert_ok"] and math.isfinite(evf["ll_lap2"]))
        return {
            "engine": "lap2_2d", "ok": ok, "cert_ok": bool(evf["mode_cert"]["cert_ok"]),
            "optimizer_success": bool(res.success), "optimizer_message": msg[:120],
            "optimizer_nit": int(res.nit),
            "log_marg_lik_final": float(evf["ll_lap2"]),
            "ll_lap1_at_final": float(evf["ll_lap1"]),
            "c2_at_final": float(evf["c2"]),
            "b4": float(evf["b4"]), "b31": float(evf["b31"]), "b32": float(evf["b32"]),
            "mode_cert": evf["mode_cert"],
            "params": serialize_params_2d(evf["params"]),
            "runtime_seconds": float(time.perf_counter() - t0),
        }
    raise ValueError(f"unknown 2d engine: {engine}")


def eval_2d_smc_causal_nll(
    Y_eval: np.ndarray, p: dict[str, Any], family: str, dt: float, seed_key: tuple[Any, ...], n_particles: int
) -> float:
    Y = np.asarray(Y_eval, dtype=np.float64)
    T, M = Y.shape
    rng = np.random.default_rng(RC.real1_seed("smc2d", family, *seed_key, n_particles))
    A = np.asarray(p["A"], dtype=np.float64)
    Q = np.asarray(p["Q"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    logdt = math.log(dt)
    y_lf = gammaln(Y + 1.0)
    is_nb = family == "nb"
    if is_nb:
        rv = np.asarray(p["r"], dtype=np.float64)
        lrv = np.log(rv)
        y_c = np.sum(y_lf + gammaln(rv)[None, :] - gammaln(Y + rv[None, :]), axis=1)
    else:
        y_c = np.sum(y_lf, axis=1)
    Z = rng.standard_normal((n_particles, 2))  # exact V0 = I_2
    ll = 0.0
    for t in range(T):
        if t > 0:
            Z = Z @ A.T + rng.standard_normal((n_particles, 2)) @ Lq.T
        loglam = np.minimum(logdt + Z @ C.T + b[None, :], RC.ETA_EXP_CAP)
        if not is_nb:
            lw = loglam @ Y[t] - np.sum(np.exp(loglam), axis=1) - y_c[t]
        else:
            diff = loglam - lrv[None, :]
            log_p = -np.logaddexp(0.0, -diff)
            log_q = -np.logaddexp(0.0, diff)
            lw = log_p @ Y[t] + np.sum(rv[None, :] * log_q, axis=1) - y_c[t]
        mx = float(np.max(lw))
        w = np.exp(lw - mx)
        s = float(np.sum(w))
        ll += mx + math.log(max(s, 1.0e-300) / float(n_particles))
        w /= max(s, 1.0e-300)
        u0 = rng.random() / float(n_particles)
        cdf = np.cumsum(w)
        pts = u0 + np.arange(n_particles, dtype=np.float64) / float(n_particles)
        idx = np.clip(np.searchsorted(cdf, pts), 0, n_particles - 1)
        Z = Z[idx]
    return float(-ll / float(T * M))


def eval_2d_pinf(Y_eval: np.ndarray, p: dict[str, Any], family: str, dt: float, tail_ks: tuple[int, ...], seed_key: tuple[Any, ...]) -> dict[str, Any]:
    nlls_2048 = [eval_2d_smc_causal_nll(Y_eval, p, family, dt, (*seed_key, s), RC.SMC_PARTICLES) for s in RC.SMC_SEEDS]
    nll_4096 = eval_2d_smc_causal_nll(Y_eval, p, family, dt, (*seed_key, "ref4096"), RC.SMC_REF_PARTICLES)
    mean_2048 = float(np.mean(nlls_2048))
    std_2048 = float(np.std(nlls_2048))
    A = np.asarray(p["A"], dtype=np.float64)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    r = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    diag_cc = np.sum(C * C, axis=1)
    mu_exp = math.log(dt) + b + 0.5 * diag_cc
    if float(np.max(mu_exp)) > 200.0:
        moments: dict[str, Any] = {"overflow": True, "stat_mean": None, "stat_var": None, "stat_fano": None, "stat_cov": None, "lag_covs": None}
    else:
        mu = np.exp(mu_exp)
        CCt = C @ C.T
        mu_mu = np.outer(mu, mu)
        cov0 = mu_mu * np.expm1(CCt) + np.diag(mu)
        if r is not None:
            cov0 = cov0 + np.diag((mu * mu) * np.exp(diag_cc) / r)
        lag_covs = {}
        Ak = np.eye(2, dtype=np.float64)
        for k in RC.LAGS:
            Ak = np.linalg.matrix_power(A, int(k))
            lag_covs[str(k)] = (mu_mu * np.expm1(C @ Ak @ C.T)).tolist()
        var0 = np.diag(cov0)
        moments = {
            "overflow": False,
            "stat_mean": mu.tolist(),
            "stat_var": var0.tolist(),
            "stat_fano": (var0 / np.maximum(mu, 1.0e-300)).tolist(),
            "stat_cov": cov0.tolist(),
            "lag_covs": lag_covs,
        }
    # Rao-Blackwellized stationary MC draws for zero_rate and tail_ge_k
    rng = np.random.default_rng(RC.real1_seed("freegen2d", family, *seed_key))
    Zmc = rng.standard_normal((RC.MC_FREEGEN_DRAWS, 2))
    loglam_mc = math.log(dt) + Zmc @ C.T + b[None, :]
    n_capped = int(np.sum(loglam_mc > RC.MC_RATE_CAP))
    loglam_c = np.minimum(loglam_mc, RC.MC_RATE_CAP)
    M = C.shape[0]
    kmax = max(tail_ks)
    zero_p = np.zeros(M, dtype=np.float64)
    cdf_mat = np.zeros((kmax, M), dtype=np.float64)
    if family == "poisson":
        lam_mc = np.exp(loglam_c)
        zero_p = np.mean(np.exp(-np.minimum(lam_mc, 745.0)), axis=0)
        for y in range(kmax):
            lpy = y * loglam_c - lam_mc - float(gammaln(y + 1.0))
            cdf_mat[y] = np.mean(np.where(lpy > -745.0, np.exp(np.maximum(lpy, -745.0)), 0.0), axis=0)
    else:
        rv = np.asarray(r, dtype=np.float64)
        diff = loglam_c - np.log(rv)[None, :]
        log_p = -np.logaddexp(0.0, -diff)
        log_q = -np.logaddexp(0.0, diff)
        lp0 = rv[None, :] * log_q
        zero_p = np.mean(np.where(lp0 > -745.0, np.exp(np.maximum(lp0, -745.0)), 0.0), axis=0)
        gr = gammaln(rv)
        for y in range(kmax):
            lpy = gammaln(y + rv)[None, :] - gr[None, :] - float(gammaln(y + 1.0)) + rv[None, :] * log_q + y * log_p
            cdf_mat[y] = np.mean(np.where(lpy > -745.0, np.exp(np.maximum(lpy, -745.0)), 0.0), axis=0)
    cum = np.cumsum(cdf_mat, axis=0)
    moments["zero_rate"] = np.clip(zero_p, 0.0, 1.0).tolist()
    moments["tail_ge_k"] = {str(k): np.clip(1.0 - cum[k - 1], 0.0, 1.0).tolist() for k in tail_ks}
    moments["mc_n_rate_capped"] = n_capped
    return {
        "eval_nll": mean_2048,
        "eval_nll_seeds_2048": nlls_2048,
        "eval_nll_std_2048": std_2048,
        "eval_nll_4096": float(nll_4096),
        "smc_abs_diff_4096_vs_2048": float(abs(nll_4096 - mean_2048)),
        "moments": moments,
    }


# ---------------------------------------------------------------------------
# R5 dt-exact non-log-concave NB phantom-peak guardrail audit (d=1)
# ---------------------------------------------------------------------------

def build_layout_r5_real(M: int, link_name: str) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    blocks: list[tuple[str, int, int]] = [
        ("alpha", 0, 1),
        ("C_all", 1, 1 + M),
        ("b", 1 + M, 1 + 2 * M),
        ("log_r", 1 + 2 * M, 1 + 3 * M),
    ]
    bnds = [RC.ALPHA_BOUNDS] + [RC.C_FREE_BOUNDS] * M + [RC.B_BOUNDS] * M + [RC.LOG_R_BOUNDS] * M
    if link_name == "exp_linear_nb":
        blocks.append(("tau", 1 + 3 * M, 2 + 3 * M))
        bnds.append(RC.TAU_BOUNDS)
    return blocks, np.asarray(bnds, dtype=np.float64)


def decode_r5_real(raw: np.ndarray, blocks, link_name: str) -> dict[str, Any]:
    x = np.asarray(raw, dtype=np.float64)
    A = 0.0; alpha = 0.0; C = b = r = None; tau = 0.0
    for name, s, e in blocks:
        if name == "alpha":
            alpha = float(x[s]); A = _A_from_alpha(alpha)
        elif name == "C_all":
            C = x[s:e].copy()
        elif name == "b":
            b = x[s:e].copy()
        elif name == "log_r":
            r = np.exp(x[s:e])
        elif name == "tau":
            tau = float(x[s])
    return {
        "link_name": link_name, "alpha": alpha, "A": A, "Q": max(1.0 - A * A, 1.0e-15),
        "mu0": 0.0, "V0": 1.0, "C": C, "b": b, "r": r, "gain": 1.0, "tau": tau,
    }


def serialize_params_r5(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "link_name": str(p["link_name"]),
        "A": float(p["A"]),
        "Q": float(p["Q"]),
        "C": [float(v) for v in p["C"]],
        "b": [float(v) for v in p["b"]],
        "r": [float(v) for v in p["r"]],
        "tau": (float(p["tau"]) if p["link_name"] == "exp_linear_nb" else None),
    }


def eval_grid_r5_dt_obj_grad(y: np.ndarray, raw: np.ndarray, blocks, link_name: str, dt: float, z_grid: np.ndarray) -> tuple[float, np.ndarray, float]:
    T, M = y.shape
    p = decode_r5_real(raw, blocks, link_name)
    A, Q = float(p["A"]), float(p["Q"])
    C, b, rv = p["C"], p["b"], p["r"]
    tau = float(p["tau"])
    eta = z_grid[:, None] * C[None, :] + b[None, :]
    _, logg, l1, _ = R3.link_eval_r5(eta, link_name, gain=1.0, tau=tau)
    loglam = math.log(dt) + logg
    diff = loglam - np.log(rv)[None, :]
    p_nb = expit(diff)
    q_nb = 1.0 - p_nb
    log_p = -np.logaddexp(0.0, -diff)
    log_q = -np.logaddexp(0.0, diff)
    ll_tab = np.ascontiguousarray((y @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
    y_c = float(np.sum(gammaln(y + 1.0)) + T * np.sum(gammaln(rv)) - np.sum(gammaln(y + rv[None, :])))
    T_mat, pi0, diff_T, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, 1.0)
    T_c = np.ascontiguousarray(T_mat)
    pi0_c = np.ascontiguousarray(pi0)
    ll_nc, gam, bm, u_fb, ap = G1._hmm_fb_traj_numba(ll_tab, T_c, pi0_c)
    G_sum = np.sum(gam, axis=0)
    GY = gam.T @ y
    xi_sum = (ap.T @ u_fb) * T_c if T > 1 else np.zeros_like(T_c)
    log_marg = float(ll_nc - y_c)

    score_loglam = GY * q_nb - G_sum[:, None] * (rv[None, :] * p_nb)
    score_eta = score_loglam * l1
    dl_db = np.sum(score_eta, axis=0)
    dl_dC = np.sum(score_eta * z_grid[:, None], axis=0)
    psi_part = np.sum(digamma(y + rv[None, :]), axis=0) - float(T) * digamma(rv)
    dl_dlogr = rv * (psi_part + np.sum(G_sum[:, None] * (log_q + p_nb), axis=0)) - np.sum(GY * q_nb, axis=0)
    dl_dtau = float(np.sum(score_loglam * (1.0 - l1))) if link_name == "exp_linear_nb" else 0.0

    dl_dA = dl_dQ = 0.0
    if T > 1:
        row_xi = np.sum(xi_sum, axis=1)
        dlogT_A = (diff_T * z_grid[:, None]) / Q
        dl_dA = float(np.sum(xi_sum * dlogT_A) - np.sum(row_xi * np.sum(T_c * dlogT_A, axis=1)))
        dlogT_Q = 0.5 * (diff_T * diff_T) / (Q * Q)
        dl_dQ = float(np.sum(xi_sum * dlogT_Q) - np.sum(row_xi * np.sum(T_c * dlogT_Q, axis=1)))

    gA_tot = (-dl_dA) + (-dl_dQ) * (-2.0 * A)
    g_raw = np.empty(raw.shape[0], dtype=np.float64)
    for name, s, e in blocks:
        if name == "alpha": g_raw[s] = gA_tot * _dA_dalpha(p["alpha"])
        elif name == "C_all": g_raw[s:e] = -dl_dC
        elif name == "b": g_raw[s:e] = -dl_db
        elif name == "log_r": g_raw[s:e] = -dl_dlogr
        elif name == "tau": g_raw[s] = -dl_dtau
    return float(-log_marg), g_raw, float(bm)


def eval_r5_grid_ll_only(Y: np.ndarray, p: dict[str, Any], link_name: str, dt: float, zmax: float = RC.GRID_ZMAX, G: int = RC.GRID_G) -> dict[str, float]:
    Ya = np.asarray(Y, dtype=np.float64)
    T, M = Ya.shape
    A = float(p["A"]); Q = max(1.0 - A * A, 1.0e-15)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64)
    tau = float(p["tau"]) if p.get("tau") is not None else 0.0
    z_grid = G1.make_grid(zmax, G)
    eta = z_grid[:, None] * C[None, :] + b[None, :]
    _, logg, _, _ = R3.link_eval_r5(eta, link_name, gain=1.0, tau=tau)
    loglam = math.log(dt) + np.minimum(logg, RC.ETA_EXP_CAP)
    diff = loglam - np.log(rv)[None, :]
    log_p = -np.logaddexp(0.0, -diff)
    log_q = -np.logaddexp(0.0, diff)
    ll_tab = np.ascontiguousarray((Ya @ log_p.T) + np.sum(rv[None, :] * log_q, axis=1)[None, :])
    y_c = float(np.sum(gammaln(Ya + 1.0)) + T * np.sum(gammaln(rv)) - np.sum(gammaln(Ya + rv[None, :])))
    T_mat, pi0, _, _ = G1.build_transition_and_prior(z_grid, A, Q, 0.0, 1.0)
    ll_nc, _, bm = G1._hmm_fwd_only_numba(ll_tab, np.ascontiguousarray(T_mat), np.ascontiguousarray(pi0))
    ll = float(ll_nc - y_c)
    if bm > RC.GRID_BOUNDARY_MASS_TOL and G < RC.GRID_G_REF:
        return eval_r5_grid_ll_only(Ya, p, link_name, dt, zmax=2.0 * zmax, G=RC.GRID_G_REF)
    return {
        "log_marg_lik": ll,
        "nll_per_cell": float(-ll / float(T * M)),
        "max_boundary_mass": float(bm),
        "grid_G": int(G),
    }


def make_r5_multistarts(Y_fit: np.ndarray, link_name: str, dt: float, seed_prefix: tuple[Any, ...], n_starts: int = RC.N_STARTS_R1C) -> list[np.ndarray]:
    M = Y_fit.shape[1]
    blocks, bounds = build_layout_r5_real(M, link_name)
    C_svd = _svd_loadings(Y_fit, 1)[:, 0]
    rates = np.maximum(np.mean(Y_fit, axis=0) / dt, 1.0e-3)
    if link_name == "softplus_nb":
        b0 = np.array([rt if rt > 30.0 else math.log(max(math.expm1(rt), 1.0e-12)) for rt in rates], dtype=np.float64)
    else:
        b0 = np.log(rates)
    lr0 = _mom_log_r(Y_fit)
    a_sched = (0.65, 0.90)
    tau_sched = (1.5, 0.5)
    starts: list[np.ndarray] = []
    for k in range(n_starts):
        rng = np.random.default_rng(RC.real1_seed("initr5", link_name, *seed_prefix, k))
        x = np.empty(bounds.shape[0], dtype=np.float64)
        for name, s, e in blocks:
            if name == "alpha": x[s] = _alpha_from_A(a_sched[k % len(a_sched)])
            elif name == "C_all": x[s:e] = C_svd + 0.08 * np.clip(rng.standard_normal(M), -2.0, 2.0)
            elif name == "b": x[s:e] = b0 + 0.05 * np.clip(rng.standard_normal(M), -2.0, 2.0)
            elif name == "log_r": x[s:e] = lr0 + 0.15 * np.clip(rng.standard_normal(M), -2.0, 2.0)
            elif name == "tau": x[s] = tau_sched[k % len(tau_sched)]
        starts.append(np.clip(x, bounds[:, 0], bounds[:, 1]))
    return starts


def fit_r5_real(Y_fit: np.ndarray, link_name: str, dt: float, engine: str, raw0: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    y = np.ascontiguousarray(np.asarray(Y_fit, dtype=np.float64))
    T, M = y.shape
    y_lf = gammaln(y + 1.0)
    blocks, bounds = build_layout_r5_real(M, link_name)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), bounds[:, 0], bounds[:, 1])
    lcode = R5.LINK_CODE[link_name]
    logdt = math.log(dt)
    z_grid = G1.make_grid(RC.GRID_ZMAX, RC.GRID_G)

    if engine == "exact_grid":
        def fg_g(x):
            try:
                fv, gv, _ = eval_grid_r5_dt_obj_grad(y, x, blocks, link_name, dt, z_grid)
                if not (math.isfinite(fv) and np.isfinite(gv).all()):
                    return 1.0e300, np.zeros_like(x)
                return fv, gv
            except Exception:
                return 1.0e300, np.zeros_like(x)
        res = minimize(fg_g, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": RC.OPT_MAXITER, "ftol": RC.OPT_FTOL, "gtol": RC.OPT_GTOL, "maxcor": 30})
        xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
        ff, _, bm = eval_grid_r5_dt_obj_grad(y, xf, blocks, link_name, dt, z_grid)
        pf = decode_r5_real(xf, blocks, link_name)
        ok = bool(bm <= RC.GRID_BOUNDARY_MASS_TOL and math.isfinite(ff))
        if bm > RC.GRID_BOUNDARY_MASS_TOL:
            gr_w = eval_r5_grid_ll_only(y, pf, link_name, dt, zmax=2.0 * RC.GRID_ZMAX, G=RC.GRID_G_REF)
            ff = -gr_w["log_marg_lik"]; bm = gr_w["max_boundary_mass"]
            ok = bool(bm <= RC.GRID_BOUNDARY_MASS_TOL and math.isfinite(ff))
        return {
            "engine": "exact_grid", "ok": ok, "optimizer_success": bool(res.success),
            "failure_code": ("ok" if ok else "eval_overflow"),
            "indefinite_at_mode": False, "used_fisher_logdet": False,
            "n_lm_damped_steps": 0, "n_mode_indef_during_opt": 0,
            "log_marg_lik_final": float(-ff), "ll_grid_at_final": float(-ff),
            "phantom_gap_nats": 0.0, "is_phantom": False, "min_diag_H_exact": None,
            "max_boundary_mass": float(bm),
            "params": serialize_params_r5(pf),
            "runtime_seconds": float(time.perf_counter() - t0),
        }

    # lm_exact_hess_laplace: zero silent Fisher fallback!
    tot_damped = [0]; tot_indef_opt = [0]; first_bad = [None]; warm_z = [None]

    def _eval_obj(x, track=True):
        p = decode_r5_real(x, blocks, link_name)
        rv = np.ascontiguousarray(p["r"], dtype=np.float64); lrv = np.log(rv)
        yc = np.ascontiguousarray(y_lf + gammaln(rv)[None, :] - gammaln(y + rv[None, :]))
        zi = np.ascontiguousarray(warm_z[0]) if warm_z[0] is not None else np.zeros(T, dtype=np.float64)
        ok, rc, bad_t, zn, fn, nde, scg, n_dmp, n_ind, Ld = R5LM._solve_r5_mode_lm(
            zi, y, yc, float(p["A"]), float(p["Q"]), np.ascontiguousarray(p["C"]), np.ascontiguousarray(p["b"]),
            rv, lrv, lcode, 1.0, float(p["tau"]), RC.EXP_LINEAR_SMOOTH_WIDTH, logdt,
            RC.R5_LM_MAX_ITER, RC.MODE_NEWTON_DEC_ERR_TOL, RC.MODE_STEP_INF_TOL,
            RC.MODE_SCALED_GRAD_INF_TOL, RC.R5_LM_STATIONARY_SCG_TOL,
        )
        if track:
            tot_damped[0] += int(n_dmp)
            tot_indef_opt[0] += int(n_ind)
            if first_bad[0] is None and bad_t >= 0:
                first_bad[0] = int(bad_t)
        if ok:
            warm_z[0] = zn
            ld = 2.0 * float(np.sum(np.log(Ld)))
            return float(fn + 0.5 * ld - 0.5 * T * LOG2PI), 0, False, -1, p, zn
        return 1.0e300, int(rc), (rc == 2), int(bad_t), None, zn

    def fg_l(x):
        fv, rc, _, _, _, _ = _eval_obj(x, track=True)
        if rc != 0 or not math.isfinite(fv):
            return 1.0e300, np.zeros_like(x)
        zb = warm_z[0]
        def f_sub(zx):
            val, rcs, _, _, _, _ = _eval_obj(zx, track=False)
            warm_z[0] = zb
            if rcs != 0 or not math.isfinite(val):
                raise RuntimeError("fd_fail")
            return val
        try:
            gv = _central_fd_grad(f_sub, x, bounds, RC.LAP2_FD_EPS)
        except Exception:
            return 1.0e300, np.zeros_like(x)
        if not np.isfinite(gv).all():
            return 1.0e300, np.zeros_like(x)
        return fv, gv

    fv0, rc0, indef0, bad0, _, _ = _eval_obj(x0, track=True)
    if rc0 != 0 or not math.isfinite(fv0):
        return {
            "engine": "lm_exact_hess_laplace", "ok": False, "optimizer_success": False,
            "failure_code": R5LM.RC_TO_CODE.get(rc0, "mode_maxiter"),
            "indefinite_at_mode": bool(indef0), "used_fisher_logdet": False,
            "n_lm_damped_steps": int(tot_damped[0]), "n_mode_indef_during_opt": int(tot_indef_opt[0]),
            "log_marg_lik_final": None, "ll_grid_at_final": None,
            "phantom_gap_nats": None, "is_phantom": False, "min_diag_H_exact": None,
            "params": None, "runtime_seconds": float(time.perf_counter() - t0),
        }

    res = minimize(fg_l, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": RC.R5_OPT_MAXITER, "ftol": RC.R5_OPT_FTOL, "gtol": RC.R5_OPT_GTOL, "maxcor": 20})
    xf = np.clip(res.x, bounds[:, 0], bounds[:, 1])
    warm_z[0] = None
    ff, rcf, indeff, badf, pf, zf = _eval_obj(xf, track=False)
    if rcf == 0 and math.isfinite(ff) and pf is not None:
        ll_lm = float(-ff)
        gr = eval_r5_grid_ll_only(y, pf, link_name, dt)
        ll_gr = float(gr["log_marg_lik"])
        gap = float(ll_lm - ll_gr)
        rv = np.ascontiguousarray(pf["r"], dtype=np.float64); lrv = np.log(rv)
        yc = np.ascontiguousarray(y_lf + gammaln(rv)[None, :] - gammaln(y + rv[None, :]))
        okh, _, _, diag_h, _ = R5._eval_r5_fgh(
            zf, y, yc, float(pf["A"]), float(pf["Q"]), np.ascontiguousarray(pf["C"]),
            np.ascontiguousarray(pf["b"]), rv, lrv, lcode, 1.0, float(pf["tau"]), RC.EXP_LINEAR_SMOOTH_WIDTH, logdt, False,
        )
        min_dh = float(np.min(diag_h)) if okh else None
        return {
            "engine": "lm_exact_hess_laplace", "ok": True, "optimizer_success": bool(res.success),
            "failure_code": "ok",
            "indefinite_at_mode": bool(indeff), "used_fisher_logdet": False,
            "n_lm_damped_steps": int(tot_damped[0]), "n_mode_indef_during_opt": int(tot_indef_opt[0]),
            "log_marg_lik_final": ll_lm, "ll_grid_at_final": ll_gr,
            "phantom_gap_nats": gap, "is_phantom": bool(gap > RC.PHANTOM_GAP_NATS),
            "min_diag_H_exact": min_dh,
            "params": serialize_params_r5(pf),
            "runtime_seconds": float(time.perf_counter() - t0),
        }
    return {
        "engine": "lm_exact_hess_laplace", "ok": False, "optimizer_success": False,
        "failure_code": R5LM.RC_TO_CODE.get(rcf, "mode_maxiter"),
        "indefinite_at_mode": bool(indeff), "used_fisher_logdet": False,
        "n_lm_damped_steps": int(tot_damped[0]), "n_mode_indef_during_opt": int(tot_indef_opt[0]),
        "log_marg_lik_final": None, "ll_grid_at_final": None,
        "phantom_gap_nats": None, "is_phantom": False, "min_diag_H_exact": None,
        "params": None, "runtime_seconds": float(time.perf_counter() - t0),
    }


def eval_r5_real(Y_eval: np.ndarray, p: dict[str, Any], link_name: str, dt: float, tail_ks: tuple[int, ...]) -> dict[str, Any]:
    ev = eval_r5_grid_ll_only(Y_eval, p, link_name, dt)
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    rv = np.asarray(p["r"], dtype=np.float64)
    tau = float(p["tau"]) if p.get("tau") is not None else 0.0
    eta = _GH64_X[:, None] * C[None, :] + b[None, :]
    _, logg, _, _ = R3.link_eval_r5(eta, link_name, gain=1.0, tau=tau)
    loglam = math.log(dt) + logg
    overflow = bool(float(np.max(loglam)) > 200.0)
    if overflow:
        moments: dict[str, Any] = {"overflow": True, "stat_mean": None, "stat_var": None, "stat_fano": None, "stat_cov": None}
    else:
        lam = np.exp(loglam)
        mu = _GH64_W @ lam
        ex2 = (lam * _GH64_W[:, None]).T @ lam
        cov0 = ex2 - np.outer(mu, mu) + np.diag(mu + np.diag(ex2) / rv)
        var0 = np.diag(cov0)
        moments = {
            "overflow": False,
            "stat_mean": mu.tolist(),
            "stat_var": var0.tolist(),
            "stat_fano": (var0 / np.maximum(mu, 1.0e-300)).tolist(),
            "stat_cov": cov0.tolist(),
        }
    zero_p, tails = _gh_zero_and_tails_from_loglam(np.minimum(loglam, RC.ETA_EXP_CAP), _GH64_W, "nb", rv, tail_ks)
    moments["zero_rate"] = zero_p
    moments["tail_ge_k"] = tails
    return {
        "eval_nll": ev["nll_per_cell"],
        "eval_log_marg_lik": ev["log_marg_lik"],
        "eval_max_boundary_mass": ev["max_boundary_mass"],
        "moments": moments,
    }


# ---------------------------------------------------------------------------
# R1-R0 numerical oracle verification suite
# ---------------------------------------------------------------------------

def run_r0_oracle(panels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    # 1. R0-DATA-SEAL
    data_ok = True
    data_details = {}
    for a, pd in sorted(panels.items()):
        ok_a = (
            pd["ap_pass"]
            and abs(pd["gap_s"] - RC.FIT_EVAL_GAP_S) <= RC.GAP_TOL_S
            and pd["conservation_diff"] == 0
            and pd["fit_spikes_min_m8"] >= RC.ACTIVE_FIT_MIN_SPIKES
        )
        data_ok = data_ok and ok_a
        data_details[a] = {
            "ok": bool(ok_a),
            "gap_s": pd["gap_s"],
            "conservation_diff": pd["conservation_diff"],
            "fit_spikes_min_m8": pd["fit_spikes_min_m8"],
        }

    # 2. R0-1D-DT-GRAD-LAP2 (dt=0.05 & 0.25, poisson & nb)
    rng = np.random.default_rng(RC.real1_seed("r0_1d"))
    Y_syn = rng.poisson(0.8, size=(24, 3)).astype(np.float64)
    r0_1d_checks = {}
    r0_1d_ok = True
    for dt in (RC.DT_50MS, RC.DT_250MS):
        for fam in ("poisson", "nb"):
            mod = Model1DReal(Y_syn, fam, dt)
            x = np.zeros(mod.bounds.shape[0], dtype=np.float64)
            x[0] = _alpha_from_A(0.7)
            x[1:4] = [0.4, -0.3, 0.25]
            x[4:7] = [0.5, -0.2, 0.1]
            if fam == "nb":
                x[7:10] = [math.log(1.8), math.log(3.5), math.log(0.9)]
            ev = mod.eval_laplace(x, need_grad=True, need_lap2=True)
            fd_l = _central_fd_grad(lambda z: -mod.eval_laplace(z, need_grad=False, need_lap2=False)["ll_lap1"], x, mod.bounds, 1.0e-6)
            lap1_err = float(np.max(np.abs(ev["grad_raw"] - fd_l)))
            # Dense Laplace-2 reference
            p = ev["params"]
            # Direct dense ref with explicit dt
            dense_c2 = _lap2_1d_dense_ref_dt(ev["z_mode"], Y_syn, float(p["A"]), float(p["Q"]), p["C"], p["b"], fam, p["r"], dt)
            lap2_err = float(abs(ev["c2"] - dense_c2))
            # Grid analytic gradient vs FD
            gr = Grid1DReal(Y_syn, fam, dt, G1.make_grid(RC.GRID_ZMAX, RC.GRID_G))
            _, gg, _ = gr.eval_obj_grad(x)
            fd_g = _central_fd_grad(lambda z: gr.eval_obj_grad(z)[0], x, gr.bounds, 1.0e-6)
            grid_err = float(np.max(np.abs(gg - fd_g)))
            ok_c = bool(lap1_err < 1.0e-5 and lap2_err < 1.0e-12 and grid_err < 1.0e-6)
            r0_1d_ok = r0_1d_ok and ok_c
            r0_1d_checks[f"{fam}_dt{dt}"] = {
                "ok": ok_c, "lap1_grad_err": lap1_err, "lap2_dense_err": lap2_err, "grid_grad_err": grid_err,
            }

    # 3. R0-2D-PINF-GAUGE (Lyapunov, Lap1 grad, Sym^3 Lap2 dense, rank-1 2D vs 1D + SMC vs Grid)
    r0_2d_checks = {}
    r0_2d_ok = True
    for fam in ("poisson", "nb"):
        dt = RC.DT_250MS
        mod2 = Model2DPinf(Y_syn, fam, dt)
        x2 = np.zeros(mod2.bounds.shape[0], dtype=np.float64)
        x2[0] = _alpha_from_A(0.75); x2[1] = _alpha_from_A(0.45); x2[2] = 0.25
        C2 = np.array([[0.35, -0.15], [-0.25, 0.30], [0.20, 0.25]], dtype=np.float64)
        x2[3:9] = C2.reshape(-1)
        x2[9:12] = [0.4, -0.1, 0.2]
        if fam == "nb":
            x2[12:15] = [math.log(2.0), math.log(4.0), math.log(1.2)]
        ev2 = mod2.eval_laplace(x2, need_grad=True, need_lap2=True)
        p2 = ev2["params"]
        lyap_err = float(np.max(np.abs(p2["A"] @ p2["A"].T + p2["Q"] - np.eye(2))))
        fd2 = _central_fd_grad(lambda z: -mod2.eval_laplace(z, need_grad=False, need_lap2=False)["ll_lap1"], x2, mod2.bounds, 1.0e-6)
        lap1_2d_err = float(np.max(np.abs(ev2["grad_raw"] - fd2)))
        dense2 = _lap2_2d_dense_ref_dt(ev2["z_mode"], Y_syn, p2["A"], p2["Q"], p2["C"], p2["b"], fam, p2["r"], dt)
        lap2_2d_err = float(abs(ev2["c2"] - dense2))
        # Rank-1 2D vs 1D equivalence
        c1 = np.array([0.4, -0.3, 0.25], dtype=np.float64)
        b1 = np.array([0.5, -0.2, 0.1], dtype=np.float64)
        r1 = np.array([1.8, 3.5, 0.9], dtype=np.float64) if fam == "nb" else None
        mod1 = Model1DReal(Y_syn, fam, dt)
        x1 = encode_1d_real({"A": 0.7, "C": c1, "b": b1, "r": r1}, mod1.blocks, mod1.bounds)
        ev1 = mod1.eval_laplace(x1, need_grad=False, need_lap2=True)
        xr = encode_2d_pinf({
            "s1": 0.7, "s2": 0.3, "phi": 0.0,
            "C": np.column_stack([c1, np.zeros(3)]), "b": b1, "r": r1,
        }, mod2.blocks, mod2.bounds)
        ev2r = mod2.eval_laplace(xr, need_grad=False, need_lap2=True)
        r1_lap1_diff = float(abs(ev2r["ll_lap1"] - ev1["ll_lap1"]))
        r1_lap2_diff = float(abs(ev2r["ll_lap2"] - ev1["ll_lap2"]))
        gr1 = eval_1d_grid_ll_only(Y_syn, ev1["params"], fam, dt)["nll_per_cell"]
        smc2 = eval_2d_smc_causal_nll(Y_syn, ev2r["params"], fam, dt, ("r0_rank1", fam), RC.SMC_REF_PARTICLES)
        smc_grid_diff = float(abs(smc2 - gr1))
        ok_2d = bool(
            lyap_err < 1.0e-14 and lap1_2d_err < 1.0e-5 and lap2_2d_err < 1.0e-12
            and r1_lap1_diff < 1.0e-10 and r1_lap2_diff < 1.0e-10 and smc_grid_diff < 0.005
        )
        r0_2d_ok = r0_2d_ok and ok_2d
        r0_2d_checks[fam] = {
            "ok": ok_2d, "lyap_err": lyap_err, "lap1_grad_err": lap1_2d_err, "lap2_dense_err": lap2_2d_err,
            "rank1_lap1_diff": r1_lap1_diff, "rank1_lap2_diff": r1_lap2_diff, "smc_vs_grid_diff": smc_grid_diff,
        }

    # 4. R0-R5-DT-GRAD
    r0_r5_checks = {}
    r0_r5_ok = True
    z_grid = G1.make_grid(RC.GRID_ZMAX, RC.GRID_G)
    for dt in (RC.DT_50MS, RC.DT_250MS):
        for link in RC.LINKS_R1C:
            blocks, bounds = build_layout_r5_real(3, link)
            xr5 = np.zeros(bounds.shape[0], dtype=np.float64)
            xr5[0] = _alpha_from_A(0.7)
            xr5[1:4] = [0.35, -0.25, 0.2]
            xr5[4:7] = [0.6, -0.1, 0.3]
            xr5[7:10] = [math.log(2.0), math.log(1.5), math.log(4.0)]
            if link == "exp_linear_nb":
                xr5[10] = 1.0
            _, gg, _ = eval_grid_r5_dt_obj_grad(Y_syn, xr5, blocks, link, dt, z_grid)
            fd_g = _central_fd_grad(lambda z: eval_grid_r5_dt_obj_grad(Y_syn, z, blocks, link, dt, z_grid)[0], xr5, bounds, 1.0e-6)
            err = float(np.max(np.abs(gg - fd_g)))
            ok_r5 = bool(err < 1.0e-5)
            r0_r5_ok = r0_r5_ok and ok_r5
            r0_r5_checks[f"{link}_dt{dt}"] = {"ok": ok_r5, "grid_grad_err": err}

    return {
        "all_ok": bool(data_ok and r0_1d_ok and r0_2d_ok and r0_r5_ok),
        "R0_DATA_SEAL": {"ok": data_ok, "animals": data_details},
        "R0_1D_DT_GRAD_LAP2": {"ok": r0_1d_ok, "checks": r0_1d_checks},
        "R0_2D_PINF_GAUGE": {"ok": r0_2d_ok, "checks": r0_2d_checks},
        "R0_R5_DT_GRAD": {"ok": r0_r5_ok, "checks": r0_r5_checks},
    }


def _lap2_1d_dense_ref_dt(z: np.ndarray, y: np.ndarray, A: float, Q: float, C: np.ndarray, b: np.ndarray, family: str, r: np.ndarray | None, dt: float) -> float:
    T, M = y.shape
    is_nb = family == "nb"
    logdt = math.log(dt)
    rv = np.ones(M, dtype=np.float64) if not is_nb else np.asarray(r, dtype=np.float64)
    lrv = np.log(rv)
    yc = M1._y_const_arr(y[None, :, :], is_nb, rv)[0]
    ok, _, _, diag, sub = M1._traj_eval_fgh_1d(
        np.ascontiguousarray(z), np.ascontiguousarray(y), yc, A, Q, 0.0, 1.0,
        np.ascontiguousarray(C), np.ascontiguousarray(b), logdt, RC.ETA_EXP_CAP, is_nb, rv, lrv,
    )
    if not ok:
        raise RuntimeError("dense 1d ref eval failed")
    H = np.diag(diag) + np.diag(sub, 1) + np.diag(sub, -1)
    Sig = np.linalg.inv(H)
    g3 = np.zeros(T, dtype=np.float64)
    g4 = np.zeros(T, dtype=np.float64)
    for t in range(T):
        for j in range(M):
            eta = C[j] * z[t] + b[j]
            _, _, _, _, d3, d4 = M1._obs_nll_derivs(y[t, j], logdt + eta, is_nb, rv[j], lrv[j], yc[t, j])
            g3[t] += (C[j] ** 3) * d3
            g4[t] += (C[j] ** 4) * d4
    dS = np.diag(Sig)
    b4 = -0.125 * float(np.sum(g4 * dS * dS))
    v = g3 * dS
    b31 = 0.125 * float(v @ Sig @ v)
    b32 = float((g3 @ (Sig ** 3) @ g3) / 12.0)
    return b4 + b31 + b32


def _lap2_2d_dense_ref_dt(z: np.ndarray, y: np.ndarray, A: np.ndarray, Q: np.ndarray, C: np.ndarray, b: np.ndarray, family: str, r: np.ndarray | None, dt: float) -> float:
    T, M = y.shape
    is_nb = family == "nb"
    logdt = math.log(dt)
    rv = np.ones(M, dtype=np.float64) if not is_nb else np.asarray(r, dtype=np.float64)
    lrv = np.log(rv)
    yc = M1._y_const_arr(y[None, :, :], is_nb, rv)[0]
    invQ = np.ascontiguousarray(np.linalg.inv(Q))
    _, logQ = np.linalg.slogdet(Q)
    ok, _, _, Hdiag, off = M2G._eval_fgh_2d_gen(
        np.ascontiguousarray(z), np.ascontiguousarray(y), yc,
        np.ascontiguousarray(A), invQ, float(logQ), np.zeros(2), np.eye(2), 0.0,
        np.ascontiguousarray(C), np.ascontiguousarray(b), logdt, RC.ETA_EXP_CAP, is_nb, rv, lrv,
    )
    if not ok:
        raise RuntimeError("dense 2d ref eval failed")
    H = np.zeros((2 * T, 2 * T), dtype=np.float64)
    for t in range(T):
        H[2 * t:2 * t + 2, 2 * t:2 * t + 2] = Hdiag[t]
        if t < T - 1:
            H[2 * (t + 1):2 * (t + 1) + 2, 2 * t:2 * t + 2] = off[t]
            H[2 * t:2 * t + 2, 2 * (t + 1):2 * (t + 1) + 2] = off[t].T
    Sig = np.linalg.inv(H)
    g3 = np.zeros((T, M), dtype=np.float64)
    g4 = np.zeros((T, M), dtype=np.float64)
    for t in range(T):
        for j in range(M):
            eta = float(C[j] @ z[t] + b[j])
            _, _, _, _, d3, d4 = M1._obs_nll_derivs(y[t, j], logdt + eta, is_nb, rv[j], lrv[j], yc[t, j])
            g3[t, j] = d3
            g4[t, j] = d4
    b4 = 0.0
    v = np.zeros(2 * T, dtype=np.float64)
    for t in range(T):
        St = Sig[2 * t:2 * t + 2, 2 * t:2 * t + 2]
        for j in range(M):
            stj = float(C[j] @ St @ C[j])
            b4 -= 0.125 * g4[t, j] * stj * stj
            v[2 * t:2 * t + 2] += g3[t, j] * stj * C[j]
    b31 = 0.125 * float(v @ Sig @ v)
    C_blk = np.zeros((T * M, 2 * T), dtype=np.float64)
    for t in range(T):
        C_blk[t * M:(t + 1) * M, 2 * t:2 * t + 2] = C
    U = C_blk @ Sig @ C_blk.T
    g3f = g3.reshape(-1)
    b32 = float((g3f @ (U ** 3) @ g3f) / 12.0)
    return b4 + b31 + b32
