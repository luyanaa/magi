"""Exact 1D HMM grid reference likelihood, Fisher-identity gradient, CRLB, and moments.

Preserves exact -sum(gammaln(Y + 1)) constants so Delta_Laplace(theta) =
l_Lap(theta) - l_ref(theta) is exact on the absolute nat scale.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln

from experiments.magi_hg_round import etgi_v1_common as C1
from experiments.magi_hg_round import etgi_v2_d1r_common as R
from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1


# ---------------------------------------------------------------------------
# Grid construction & Numba HMM forward-backward core
# ---------------------------------------------------------------------------

def make_grid(zmax: float, M_grid: int) -> np.ndarray:
    return np.linspace(-float(zmax), float(zmax), int(M_grid), dtype=np.float64)


def default_zmax(gauge: str, truth_params: dict[str, Any]) -> float:
    if gauge == "unit_pinf":
        return float(R.GRID_ZMAX_UNIT)
    A = float(truth_params["A"])
    Q = float(truth_params["Q"])
    p_inf = Q / max(1.0 - A * A, 1.0e-12)
    return float(R.GRID_ZMAX_CANON_MULT * math.sqrt(max(p_inf, 1.0e-6)))


def build_transition_and_prior(
    z_grid: np.ndarray,
    A: float,
    Q: float,
    mu0: float,
    V0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (T_mat, pi0, diff_T, diff_pi0) on fixed grid."""
    diff_T = z_grid[None, :] - A * z_grid[:, None]  # (G, G): z_j - A z_i
    logT = -0.5 * (diff_T * diff_T) / Q
    logT -= np.max(logT, axis=1, keepdims=True)
    T_un = np.exp(logT)
    T_mat = T_un / np.sum(T_un, axis=1, keepdims=True)

    diff_pi = z_grid - mu0
    logp = -0.5 * (diff_pi * diff_pi) / V0
    logp -= np.max(logp)
    p_un = np.exp(logp)
    pi0 = p_un / np.sum(p_un)
    return T_mat, pi0, diff_T, diff_pi


@njit(cache=True)
def _hmm_fb_traj_numba(ll_tab, T_mat, pi0):
    """Forward-backward for a single trajectory; returns (loglik_no_const, gamma, max_bmass, u_shift, alpha_prev)."""
    T = ll_tab.shape[0]
    G = pi0.shape[0]
    alpha = np.empty((T, G), dtype=np.float64)
    scale = np.empty(T, dtype=np.float64)
    mshift = np.empty(T, dtype=np.float64)
    ll_sum = 0.0
    max_bmass = 0.0

    p = pi0.copy()
    for t in range(T):
        if t > 0:
            p = alpha[t - 1] @ T_mat
        row = ll_tab[t]
        mx = row[0]
        for j in range(1, G):
            if row[j] > mx:
                mx = row[j]
        s = 0.0
        w = np.empty(G, dtype=np.float64)
        for j in range(G):
            wj = p[j] * math.exp(row[j] - mx)
            w[j] = wj
            s += wj
        if s <= 1.0e-200 or not math.isfinite(s):
            # Log-domain fallback if prior assigns negligible mass at emission peak
            lp_max = -1.0e300
            lp = np.empty(G, dtype=np.float64)
            for j in range(G):
                pj = p[j]
                val = (math.log(pj) if pj > 1.0e-300 else -700.0) + row[j]
                lp[j] = val
                if val > lp_max:
                    lp_max = val
            s_fb = 0.0
            for j in range(G):
                wj = math.exp(lp[j] - lp_max)
                w[j] = wj
                s_fb += wj
            inv_s = 1.0 / s_fb
            for j in range(G):
                alpha[t, j] = w[j] * inv_s
            ll_sum += math.log(s_fb) + lp_max
            # Encode fallback with negative scale so backward uses ratio directly
            mshift[t] = lp_max
            scale[t] = -s_fb
        else:
            inv_s = 1.0 / s
            for j in range(G):
                alpha[t, j] = w[j] * inv_s
            ll_sum += math.log(s) + mx
            mshift[t] = mx
            scale[t] = s
        bm = alpha[t, 0] + alpha[t, G - 1]
        if bm > max_bmass:
            max_bmass = bm

    beta = np.ones(G, dtype=np.float64)
    gamma = np.empty((T, G), dtype=np.float64)
    for j in range(G):
        gamma[T - 1, j] = alpha[T - 1, j]
    u_mat = np.empty((max(T - 1, 0), G), dtype=np.float64)

    for t in range(T - 2, -1, -1):
        row = ll_tab[t + 1]
        st = scale[t + 1]
        mt = mshift[t + 1]
        if st > 0.0:
            inv_s = 1.0 / st
            for j in range(G):
                u_mat[t, j] = math.exp(row[j] - mt) * beta[j] * inv_s
            beta_new = T_mat @ u_mat[t]
        else:
            # Safe fallback using log-ratio normalized via alpha[t+1] / p[t+1]
            p_next = alpha[t] @ T_mat
            beta_new = np.zeros(G, dtype=np.float64)
            u_row = np.empty(G, dtype=np.float64)
            mx_u = 0.0
            for j in range(G):
                pj = p_next[j]
                uj = (alpha[t + 1, j] * beta[j] / pj) if pj > 1.0e-300 else 0.0
                u_row[j] = uj
                if uj > mx_u:
                    mx_u = uj
            if mx_u <= 0.0 or not math.isfinite(mx_u):
                mx_u = 1.0
            for j in range(G):
                u_mat[t, j] = u_row[j]
            beta_new = T_mat @ u_row
        # Renormalize beta gently if extreme to avoid float overflow; gamma re-normalized
        for j in range(G):
            gj = alpha[t, j] * beta_new[j]
            gamma[t, j] = gj
            beta[j] = beta_new[j]
        # Rescale gamma[t] strictly to sum 1 for numerical cleanliness
        gs = 0.0
        for j in range(G):
            gs += gamma[t, j]
        if gs > 0.0 and math.isfinite(gs):
            inv_gs = 1.0 / gs
            for j in range(G):
                gamma[t, j] *= inv_gs
    return ll_sum, gamma, max_bmass, u_mat, alpha[: max(T - 1, 0)].copy()


@njit(cache=True)
def _hmm_fwd_only_numba(ll_tab, T_mat, pi0):
    """Forward filter returning (loglik_no_const, pred_dists, max_bmass)."""
    T = ll_tab.shape[0]
    G = pi0.shape[0]
    pred = np.empty((T, G), dtype=np.float64)
    ll_sum = 0.0
    max_bmass = 0.0
    alpha = pi0.copy()
    for t in range(T):
        if t == 0:
            p = pi0.copy()
        else:
            p = alpha @ T_mat
        pred[t] = p
        row = ll_tab[t]
        mx = row[0]
        for j in range(1, G):
            if row[j] > mx:
                mx = row[j]
        s = 0.0
        w = np.empty(G, dtype=np.float64)
        for j in range(G):
            wj = p[j] * math.exp(row[j] - mx)
            w[j] = wj
            s += wj
        if s <= 1.0e-200 or not math.isfinite(s):
            lp_max = -1.0e300
            lp = np.empty(G, dtype=np.float64)
            for j in range(G):
                pj = p[j]
                val = (math.log(pj) if pj > 1.0e-300 else -700.0) + row[j]
                lp[j] = val
                if val > lp_max:
                    lp_max = val
            s_fb = 0.0
            for j in range(G):
                wj = math.exp(lp[j] - lp_max)
                w[j] = wj
                s_fb += wj
            alpha = w / s_fb
            ll_sum += math.log(s_fb) + lp_max
        else:
            alpha = w / s
            ll_sum += math.log(s) + mx
        bm = alpha[0] + alpha[G - 1]
        if bm > max_bmass:
            max_bmass = bm
    return ll_sum, pred, max_bmass


# ---------------------------------------------------------------------------
# Grid problem class & Fisher-identity exact gradient
# ---------------------------------------------------------------------------

class ExpPoisson1DGridProblem:
    """Exact 1D HMM grid problem with Fisher-identity analytic gradients."""

    def __init__(
        self,
        Y: np.ndarray,
        base_params: dict[str, Any],
        gauge: str,
        stationary_init: bool,
        fit_flags: dict[str, bool],
        z_grid: np.ndarray,
        dt: float = R.DT,
    ) -> None:
        Y_arr = np.asarray(Y, dtype=np.float64)
        if Y_arr.ndim == 2:
            Y_arr = Y_arr[None, :, :]
        if Y_arr.ndim != 3:
            raise ValueError(f"Y must be (N, T, M), got {Y_arr.shape}")
        self.Y = np.ascontiguousarray(Y_arr)
        self.N, self.T, self.M = self.Y.shape
        self.Y_flat = np.ascontiguousarray(self.Y.reshape(self.N * self.T, self.M))
        self.y_const = float(np.sum(gammaln(self.Y + 1.0)))
        self.gauge = str(gauge)
        self.stationary_init = bool(stationary_init)
        self.fit_flags = dict(fit_flags)
        self.dt = float(dt)
        self.logdt = math.log(self.dt)
        self.z_grid = np.ascontiguousarray(z_grid, dtype=np.float64)
        self.G = int(self.z_grid.shape[0])
        self.base = {
            "A": float(base_params["A"]),
            "Q": float(base_params["Q"]),
            "mu0": float(base_params["mu0"]),
            "V0": float(base_params["V0"]),
            "C": np.asarray(base_params["C"], dtype=np.float64).copy(),
            "b": np.asarray(base_params["b"], dtype=np.float64).copy(),
        }
        self.blocks, self.bounds = L1.build_param_layout(self.M, self.gauge, self.fit_flags)
        self.n_raw = int(self.bounds.shape[0])

    def encode(self, params: dict[str, Any]) -> np.ndarray:
        return L1.encode_params(params, self.blocks, self.bounds, self.gauge)

    def decode(self, raw: np.ndarray) -> dict[str, Any]:
        return L1.decode_params(raw, self.base, self.blocks, self.gauge, self.stationary_init)

    def eval_obj_grad(self, raw: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Return (neg_exact_log_marg_lik, grad_raw, meta)."""
        p = self.decode(raw)
        A, Q, mu0, V0 = p["A"], p["Q"], p["mu0"], p["V0"]
        C = np.asarray(p["C"], dtype=np.float64)
        b = np.asarray(p["b"], dtype=np.float64)
        if Q <= 0.0 or V0 <= 0.0:
            raise RuntimeError("non-positive Q or V0 in grid eval")

        eta = self.z_grid[:, None] * C[None, :] + b[None, :]  # (G, M)
        if np.any(eta > R.ETA_EXP_CAP) or not np.isfinite(eta).all():
            raise RuntimeError("eta overflow in grid eval")
        loglam = self.logdt + eta
        lam = np.exp(loglam)
        if not np.isfinite(lam).all():
            raise RuntimeError("lambda overflow in grid eval")
        lam_sum = np.sum(lam, axis=1)  # (G,)
        # Emission log-lik table without -gammaln(y+1) constant (added at end)
        ll_all = (self.Y_flat @ loglam.T) - lam_sum[None, :]
        ll_3d = ll_all.reshape(self.N, self.T, self.G)

        T_mat, pi0, diff_T, diff_pi = build_transition_and_prior(self.z_grid, A, Q, mu0, V0)
        T_mat_c = np.ascontiguousarray(T_mat)
        pi0_c = np.ascontiguousarray(pi0)

        ll_sum = 0.0
        max_bmass = 0.0
        G_sum = np.zeros(self.G, dtype=np.float64)
        gamma0_sum = np.zeros(self.G, dtype=np.float64)
        gamma_flat = np.empty((self.N * self.T, self.G), dtype=np.float64)
        xi_acc = np.zeros((self.G, self.G), dtype=np.float64)

        for n in range(self.N):
            ll_n, gamma_n, bm_n, u_n, ap_n = _hmm_fb_traj_numba(
                np.ascontiguousarray(ll_3d[n]), T_mat_c, pi0_c
            )
            ll_sum += float(ll_n)
            if bm_n > max_bmass:
                max_bmass = float(bm_n)
            gamma_flat[n * self.T : (n + 1) * self.T] = gamma_n
            G_sum += np.sum(gamma_n, axis=0)
            gamma0_sum += gamma_n[0]
            if self.T > 1:
                # Single BLAS matmul: sum_t alpha[t, i] * u[t, j]
                xi_acc += ap_n.T @ u_n

        xi_sum = xi_acc * T_mat_c
        log_marg_lik = ll_sum - self.y_const

        # Exact Fisher-identity gradients wrt log_marg_lik (then negate for minimization)
        # Observation: GY[i, j] = sum_{n,t} gamma_{n,t}(i) y_{n,t,j}
        GY = gamma_flat.T @ self.Y_flat  # (G, M)
        score_eta = GY - G_sum[:, None] * lam  # (G, M)
        dl_db = np.sum(score_eta, axis=0)
        dl_dC = np.sum(score_eta * self.z_grid[:, None], axis=0)

        # Transition (discrete row-normalized HMM exact score)
        dl_dA = 0.0
        dl_dQ = 0.0
        if self.T > 1:
            row_xi = np.sum(xi_sum, axis=1)  # (G,)
            dlogT_A = (diff_T * self.z_grid[:, None]) / Q
            mean_dT_A = np.sum(T_mat_c * dlogT_A, axis=1)
            dl_dA = float(np.sum(xi_sum * dlogT_A) - np.sum(row_xi * mean_dT_A))

            dlogT_Q = 0.5 * (diff_T * diff_T) / (Q * Q)
            mean_dT_Q = np.sum(T_mat_c * dlogT_Q, axis=1)
            dl_dQ = float(np.sum(xi_sum * dlogT_Q) - np.sum(row_xi * mean_dT_Q))

        # Initial distribution (discrete normalized HMM exact score)
        dlogp_mu0 = diff_pi / V0
        dl_dmu0 = float(np.sum(gamma0_sum * (dlogp_mu0 - np.sum(pi0_c * dlogp_mu0))))

        dlogp_V0 = 0.5 * (diff_pi * diff_pi) / (V0 * V0)
        dl_dV0 = float(np.sum(gamma0_sum * (dlogp_V0 - np.sum(pi0_c * dlogp_V0))))

        obj = -log_marg_lik
        g_raw = L1.chain_struct_grad_to_raw(
            -dl_dA, -dl_dQ, -dl_dmu0, -dl_dV0, -dl_dC, -dl_db,
            p, self.blocks, self.gauge, self.stationary_init,
        )
        if not (math.isfinite(obj) and np.isfinite(g_raw).all()):
            raise RuntimeError("non-finite grid objective or gradient")
        meta = {
            "log_marg_lik": float(log_marg_lik),
            "max_boundary_mass": float(max_bmass),
            "zmin": float(self.z_grid[0]),
            "zmax": float(self.z_grid[-1]),
            "M_grid": int(self.G),
            "params": p,
        }
        return float(obj), g_raw, meta

    def eval_loglik_only(self, raw: np.ndarray) -> float:
        p = self.decode(raw)
        A, Q, mu0, V0 = p["A"], p["Q"], p["mu0"], p["V0"]
        C = np.asarray(p["C"], dtype=np.float64)
        b = np.asarray(p["b"], dtype=np.float64)
        eta = self.z_grid[:, None] * C[None, :] + b[None, :]
        if np.any(eta > R.ETA_EXP_CAP) or not np.isfinite(eta).all():
            raise RuntimeError("eta overflow in grid loglik")
        loglam = self.logdt + eta
        lam = np.exp(loglam)
        lam_sum = np.sum(lam, axis=1)
        ll_3d = ((self.Y_flat @ loglam.T) - lam_sum[None, :]).reshape(self.N, self.T, self.G)
        T_mat, pi0, _, _ = build_transition_and_prior(self.z_grid, A, Q, mu0, V0)
        T_mat_c = np.ascontiguousarray(T_mat)
        pi0_c = np.ascontiguousarray(pi0)
        ll_sum = 0.0
        for n in range(self.N):
            ll_n, _, _ = _hmm_fwd_only_numba(np.ascontiguousarray(ll_3d[n]), T_mat_c, pi0_c)
            ll_sum += float(ll_n)
        return float(ll_sum - self.y_const)


def _run_grid_lbfgsb(
    problem: ExpPoisson1DGridProblem,
    x0: np.ndarray,
    maxiter: int,
    ftol: float,
    gtol: float,
) -> tuple[Any, np.ndarray, float | None, np.ndarray | None, dict[str, Any] | None, int, list[str]]:
    last_eval: dict[str, Any] = {"x": None, "f": None, "g": None, "meta": None}
    n_fail = [0]
    msgs: list[str] = []

    def fun_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        xc = np.asarray(x, dtype=np.float64)
        if last_eval["x"] is not None and np.array_equal(xc, last_eval["x"]):
            return last_eval["f"], last_eval["g"]
        try:
            f, g, meta = problem.eval_obj_grad(xc)
        except Exception as exc:
            n_fail[0] += 1
            if len(msgs) < 10:
                msgs.append(str(exc)[:200])
            return 1.0e300, np.zeros_like(xc)
        last_eval.update({"x": xc.copy(), "f": f, "g": g.copy(), "meta": meta})
        return f, g

    res = minimize(
        fun_grad, x0, method="L-BFGS-B", jac=True, bounds=problem.bounds,
        options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxcor": 30},
    )
    x_fin = np.clip(np.asarray(res.x, dtype=np.float64), problem.bounds[:, 0], problem.bounds[:, 1])
    try:
        f_fin, g_fin, meta_fin = problem.eval_obj_grad(x_fin)
    except Exception as exc:
        f_fin, g_fin, meta_fin = None, None, None
        msgs.append(f"final_eval_failed:{exc}"[:200])
    return res, x_fin, f_fin, g_fin, meta_fin, n_fail[0], msgs


def fit_grid_mle_1d(
    Y: np.ndarray,
    base_params: dict[str, Any],
    gauge: str,
    stationary_init: bool,
    fit_flags: dict[str, bool],
    raw0: np.ndarray,
    zmax: float,
    M_grid: int = R.GRID_M_DEFAULT,
    maxiter: int = R.OPT_MAXITER,
    ftol: float = R.OPT_FTOL,
    gtol: float = R.OPT_GTOL,
) -> dict[str, Any]:
    """Fit exact 1D grid MLE on fixed grid; widen once if max_boundary_mass > tol."""
    t0 = time.perf_counter()
    z_grid = make_grid(zmax, M_grid)
    prob = ExpPoisson1DGridProblem(Y, base_params, gauge, stationary_init, fit_flags, z_grid)
    x0 = np.clip(np.asarray(raw0, dtype=np.float64), prob.bounds[:, 0], prob.bounds[:, 1])
    try:
        f_init, _, meta_init = prob.eval_obj_grad(x0)
        ll_init = -float(f_init)
        b_init = float(meta_init["max_boundary_mass"])
    except Exception:
        ll_init, b_init = None, None

    res, x_fin, f_fin, g_fin, meta_fin, n_fail, msgs = _run_grid_lbfgsb(
        prob, x0, maxiter, ftol, gtol
    )
    grid_widened = False
    if (meta_fin is not None and meta_fin["max_boundary_mass"] > R.GRID_BOUNDARY_MASS_TOL):
        grid_widened = True
        z_grid_w = make_grid(2.0 * zmax, R.GRID_M_WIDENED)
        prob_w = ExpPoisson1DGridProblem(Y, base_params, gauge, stationary_init, fit_flags, z_grid_w)
        res_w, x_w, f_w, g_w, meta_w, nf_w, msgs_w = _run_grid_lbfgsb(
            prob_w, x_fin, maxiter, ftol, gtol
        )
        prob, res, x_fin, f_fin, g_fin, meta_fin = prob_w, res_w, x_w, f_w, g_w, meta_w
        n_fail += nf_w
        msgs.extend(msgs_w)

    final_ok = bool(f_fin is not None and g_fin is not None and meta_fin is not None)
    kkt = L1.projected_grad_inf(g_fin, x_fin, prob.bounds) if final_ok else None
    b_hits = L1.count_boundary_hits(x_fin, prob.bounds, prob.blocks) if final_ok else None
    bmass = float(meta_fin["max_boundary_mass"]) if final_ok else None
    msg = res.message.decode("utf-8", "replace") if isinstance(res.message, bytes) else str(res.message)
    return {
        "engine": "grid",
        "ok": bool(final_ok and bmass is not None and bmass <= R.GRID_BOUNDARY_MASS_TOL),
        "optimizer_success": bool(res.success),
        "optimizer_status": int(res.status),
        "optimizer_message": msg[:200],
        "optimizer_nit": int(res.nit),
        "optimizer_nfev": int(res.nfev),
        "n_eval_failures": int(n_fail),
        "failure_messages": msgs[:10],
        "raw0": x0,
        "raw_final": x_fin,
        "log_marg_lik_init": ll_init,
        "init_boundary_mass": b_init,
        "log_marg_lik_final": (-float(f_fin) if final_ok else None),
        "obj_final": (float(f_fin) if final_ok else None),
        "projected_grad_inf": kkt,
        "grad_inf": (float(np.max(np.abs(g_fin))) if final_ok and g_fin.size else None),
        "max_boundary_mass": bmass,
        "boundary_mass_ok": (bool(bmass <= R.GRID_BOUNDARY_MASS_TOL) if bmass is not None else False),
        "grid_widened": bool(grid_widened),
        "zmax_used": float(prob.z_grid[-1]),
        "M_grid_used": int(prob.G),
        "params": (meta_fin["params"] if final_ok else None),
        "boundary_hits": b_hits,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Three predictive NLL metrics & exact closed-form moments / lag autocovariance
# ---------------------------------------------------------------------------

def eval_predictive_nlls(
    Y_test: np.ndarray,
    params: dict[str, Any],
    zmax: float = R.GRID_ZMAX_UNIT,
    M_grid: int = R.GRID_M_DEFAULT,
    dt: float = R.DT,
) -> dict[str, Any]:
    """Evaluate causal joint NLL, causal marginal NLL, and legacy stationary univariate NLL."""
    Y = np.asarray(Y_test, dtype=np.float64)
    if Y.ndim == 3:
        Y = Y[0]
    T, M = Y.shape
    A = float(params["A"])
    Q = float(params["Q"])
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    p_inf = Q / max(1.0 - A * A, 1.0e-15)
    # Test sequence starts from stationary distribution of the model
    mu0_s = 0.0
    V0_s = p_inf
    z_grid = make_grid(zmax, M_grid)
    logdt = math.log(float(dt))
    eta = z_grid[:, None] * C[None, :] + b[None, :]
    if np.any(eta > R.ETA_EXP_CAP) or not np.isfinite(eta).all():
        return {"ok": False, "causal_joint_nll": None, "causal_marginal_nll": None, "stationary_univariate_nll": None}
    loglam = logdt + eta
    lam = np.exp(loglam)
    lam_sum = np.sum(lam, axis=1)
    y_lf = gammaln(Y + 1.0)
    ll_tab = np.ascontiguousarray((Y @ loglam.T) - lam_sum[None, :])
    T_mat, pi0, _, _ = build_transition_and_prior(z_grid, A, Q, mu0_s, V0_s)
    ll_no_c, pred_dists, bm = _hmm_fwd_only_numba(ll_tab, np.ascontiguousarray(T_mat), np.ascontiguousarray(pi0))
    ll_joint = float(ll_no_c) - float(np.sum(y_lf))
    causal_joint_nll = -ll_joint / float(T * M)

    # Causal marginal predictive NLL: -mean_{t,j} log E_{z_t | y_{0:t-1}}[p(y_{t,j} | z_t)]
    marg_ll = 0.0
    log_pred = np.log(np.maximum(pred_dists, 1.0e-300))
    for j in range(M):
        # (T, G)
        lp_cell = Y[:, j:j + 1] * loglam[:, j][None, :] - lam[:, j][None, :] - y_lf[:, j:j + 1]
        a = log_pred + lp_cell
        mx = np.max(a, axis=1)
        marg_ll += float(np.sum(mx + np.log(np.sum(np.exp(a - mx[:, None]), axis=1))))
    causal_marginal_nll = -marg_ll / float(T * M)

    # Legacy stationary univariate marginal NLL (GH-128, matches D1)
    v_stat = (C * C) * p_inf
    pm = C1.predictive_mixture(
        "exp", "poisson", b[None, :], v_stat[None, :], Y,
        order=R.GH_LEGACY_ORDER, dt=dt, need_tails=False,
    )
    stat_uni_nll = float(np.mean(pm["nll"]))
    return {
        "ok": bool(math.isfinite(causal_joint_nll) and math.isfinite(causal_marginal_nll) and math.isfinite(stat_uni_nll)),
        "causal_joint_nll": float(causal_joint_nll),
        "causal_marginal_nll": float(causal_marginal_nll),
        "stationary_univariate_nll": float(stat_uni_nll),
        "max_boundary_mass": float(bm),
    }


def exact_moments_and_lags(
    params: dict[str, Any],
    dt: float = R.DT,
    lags: tuple[int, ...] = R.LAGS,
) -> dict[str, Any]:
    """Closed-form exact initial & stationary mean, var, cov, and lag-k autocovariance."""
    A = float(params["A"])
    Q = float(params["Q"])
    mu0 = float(params["mu0"])
    V0 = float(params["V0"])
    C = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    p_inf = Q / max(1.0 - A * A, 1.0e-15)

    def _gauss_poisson_mom(m_z: float, v_z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        log_mu = math.log(float(dt)) + b + C * m_z + 0.5 * (C * C) * v_z
        if np.any(log_mu > R.ETA_EXP_CAP):
            raise OverflowError("moment overflow")
        mu = np.exp(log_mu)
        cc = np.outer(C, C)
        cov = np.outer(mu, mu) * np.expm1(cc * v_z) + np.diag(mu)
        var = np.diag(cov).copy()
        return mu, var, cov

    stat_mu, stat_var, stat_cov = _gauss_poisson_mom(0.0, p_inf)
    init_mu, init_var, init_cov = _gauss_poisson_mom(mu0, V0)
    cc = np.outer(C, C)
    mu_mu = np.outer(stat_mu, stat_mu)
    lag_covs: dict[str, np.ndarray] = {}
    for k in lags:
        ak = A ** int(k)
        lag_covs[str(k)] = mu_mu * np.expm1(cc * (ak * p_inf))
    return {
        "stat_mean": stat_mu,
        "stat_var": stat_var,
        "stat_cov": stat_cov,
        "init_mean": init_mu,
        "init_var": init_var,
        "init_cov": init_cov,
        "lag_covs": lag_covs,
        "p_inf": float(p_inf),
        "latent_var_frac": ((stat_var - stat_mu) / np.maximum(stat_var, 1.0e-30)),
    }


def moment_recovery_metrics(
    fit_params: dict[str, Any],
    truth_params: dict[str, Any],
    dt: float = R.DT,
    lags: tuple[int, ...] = R.LAGS,
) -> dict[str, Any]:
    try:
        mf = exact_moments_and_lags(fit_params, dt=dt, lags=lags)
        mt = exact_moments_and_lags(truth_params, dt=dt, lags=lags)
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}

    def _rel_set(prefix: str) -> dict[str, float]:
        fm, tm = mf[f"{prefix}_mean"], mt[f"{prefix}_mean"]
        fv, tv = mf[f"{prefix}_var"], mt[f"{prefix}_var"]
        fc, tc = mf[f"{prefix}_cov"], mt[f"{prefix}_cov"]
        mean_rel = float(np.max(np.abs(fm - tm) / np.maximum(np.abs(tm), 1.0e-12)))
        var_rel = float(np.max(np.abs(fv - tv) / np.maximum(np.abs(tv), 1.0e-12)))
        cov_frob_rel = float(np.linalg.norm(fc - tc) / max(float(np.linalg.norm(tc)), 1.0e-12))
        return {"mean_rel": mean_rel, "var_rel": var_rel, "cov_frob_rel": cov_frob_rel}

    stat = _rel_set("stat")
    init = _rel_set("init")
    lag_rel = {}
    for k in lags:
        sk = str(k)
        fc, tc = mf["lag_covs"][sk], mt["lag_covs"][sk]
        lag_rel[sk] = float(np.linalg.norm(fc - tc) / max(float(np.linalg.norm(tc)), 1.0e-12))
    return {
        "ok": True,
        "stationary": stat,
        "init": init,
        "lag_cov_frob_rel": lag_rel,
        "stat_pass_d1_tol": bool(
            stat["mean_rel"] <= R.REC_MEAN_REL_TOL
            and stat["var_rel"] <= R.REC_VAR_REL_TOL
            and stat["cov_frob_rel"] <= R.REC_COV_FROB_TOL
        ),
        "init_pass_d1_tol": bool(
            init["mean_rel"] <= R.REC_MEAN_REL_TOL
            and init["var_rel"] <= R.REC_VAR_REL_TOL
            and init["cov_frob_rel"] <= R.REC_COV_FROB_TOL
        ),
    }


def compute_crlb_grid(
    problem: ExpPoisson1DGridProblem,
    raw_truth: np.ndarray,
    eps: float = 1.0e-4,
) -> dict[str, Any]:
    """Numerical observed Fisher Hessian of -log p_ref at truth -> CRLB std errs."""
    x = np.asarray(raw_truth, dtype=np.float64)
    p_dim = x.size
    H = np.zeros((p_dim, p_dim), dtype=np.float64)
    try:
        # Use central FD of the EXACT analytic gradient (O(eps^2) and much more accurate than 2nd diff of obj)
        for i in range(p_dim):
            ei = np.zeros(p_dim, dtype=np.float64)
            ei[i] = eps
            _, gp, _ = problem.eval_obj_grad(x + ei)
            _, gm, _ = problem.eval_obj_grad(x - ei)
            H[:, i] = (gp - gm) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        evals = np.linalg.eigvalsh(H)
        min_ev = float(evals[0])
        max_ev = float(evals[-1])
        cond = float(max_ev / min_ev) if min_ev > 0.0 else None
        if min_ev <= 0.0:
            return {
                "ok": False, "min_eig": min_ev, "max_eig": max_ev, "cond": cond,
                "std_raw": None, "names": _raw_param_names(problem.blocks),
            }
        cov = np.linalg.inv(H)
        std_raw = np.sqrt(np.maximum(np.diag(cov), 0.0))
        return {
            "ok": True,
            "min_eig": min_ev,
            "max_eig": max_ev,
            "cond": cond,
            "std_raw": [float(v) for v in std_raw],
            "names": _raw_param_names(problem.blocks),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


def _raw_param_names(blocks: list[tuple[str, int, int]]) -> list[str]:
    names: list[str] = []
    for name, s, e in blocks:
        if e - s == 1:
            names.append(name)
        else:
            for k in range(e - s):
                names.append(f"{name}[{k}]")
    return names
