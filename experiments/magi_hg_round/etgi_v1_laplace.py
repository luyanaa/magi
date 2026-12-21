"""ETGI v1 Laplace marginal / direct-gradient engine (new implementation).

Model:
    z_0 ~ N(mu0, V0)
    z_t = A z_{t-1} + e_t,  e_t ~ N(0, Q)
    eta_t = C z_t + b
    lambda_t = dt * g(eta_t; link, gain, tau)
    y_tj | lambda_tj ~ Poisson(lambda_tj)  or  NB(mean=lambda_tj, dispersion=r_j)

Optimization objective is the standard Laplace negative log marginal
    F(theta) = f(theta, z*(theta)) + 0.5 logdet H(theta, z*(theta))
               - 0.5 * (T*d) * log(2*pi),
where f(theta,z) = -log p(y,z|theta), z*(theta) is the exact joint mode
(H = d^2 f / dz^2 at z*).  The analytic gradient uses implicit
differentiation of the mode and the logdet term:
    dF/dtheta = d_theta f + 0.5 tr(H^{-1} d_theta H|_z)
                - 0.5 w^T d_theta g_z,    H w = d_z logdet H,
with g_z = d_z f and H w = d_z logdet H evaluated at fixed z*.  The Hessian
is factored without jitter or flooring; a block Cholesky failure is reported
explicitly.  No silent Hessian jitter or flooring is used.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import digamma, gammaln

from experiments.magi_hg_round import etgi_v1_common as C

LOG2PI = math.log(2.0 * math.pi)


def _link_l3(x, link, gain=1.0, tau=0.0):
    """Third derivative l3 = d^3 log g(x) / dx^3 for supported links."""
    x = np.asarray(x, dtype=np.float64)
    if link == "exp":
        return np.zeros_like(x)
    if link in ("softplus", "gain_softplus"):
        s = C.sigmoid(x)
        g = C.softplus(x)
        gs = np.maximum(g, 1e-300)
        g3 = s * (1.0 - s) * (1.0 - 2.0 * s)
        l1 = s / gs
        l2 = s * (1.0 - s) / gs - l1 * l1
        return g3 / gs - 3.0 * l1 * l2 - l1 * l1 * l1
    if link == "exp_linear":
        t = float(tau)
        high = x > t
        safe = np.where(high, 1.0 + x - t, 1.0)
        return np.where(high, 2.0 / (safe ** 3), 0.0)
    raise ValueError(f"unknown link: {link}")


EXP_LINEAR_SMOOTH_WIDTH = 0.05


def _exp_linear_smooth_eval(x, tau, width=EXP_LINEAR_SMOOTH_WIDTH):
    """C-infinity smoothing of exp_linear for the Laplace engine.

    The frozen exp_linear link is C^1 but has a discontinuous second
    derivative at eta=tau, which makes the Laplace logdet term jump.  Write
    d=x-tau and u=width*softplus(d/width), so u -> max(d,0) as width -> 0.
    Then h(d)=d-u+log(1+u) matches d on the exponential side and log(1+d) on
    the linear side, and log g = tau + h(d) is C-infinity with exact first-
    order limit as width -> 0.  Return g, logg, l1, l2, l3.
    """
    x = np.asarray(x, dtype=np.float64)
    w = float(width)
    d = x - float(tau)
    z = d / w
    u = w * C.softplus(z)
    up = C.sigmoid(z)
    upp = up * (1.0 - up) / w
    uppp = up * (1.0 - up) * (1.0 - 2.0 * up) / (w * w)
    inv1 = 1.0 / (1.0 + u)
    f1 = u * inv1
    f2 = inv1 * inv1
    logg = float(tau) + d - u + np.log1p(u)
    l1 = 1.0 - up * f1
    l2 = -(upp * f1 + (up * up) * f2)
    l3 = -(uppp * f1 + 3.0 * up * upp * f2 - 2.0 * (up ** 3) * f2 * inv1)
    g = np.exp(logg)
    return g, logg, l1, l2, l3


def canonicalize_model_params(params, hidden_var=None, pivot_rows=None):
    """Transform (A, Q, V0, mu0, C, b) to the pre-registered canonical gauge.

    d <= m: pivot rows of C (selected by minimum condition number unless
    given) form R = C[pivot, :], so C'@R has identity rows at pivot and the
    latent state is z' = R z.  d > m (=d-1 only): first R0 = [C; null(C)],
    then a lower shear+scale S fixing the observed coordinates and setting
    Q'' = blockdiag(Q_obs, h) with h = PARAM_Q_HIDDEN_VAR = 1.
    """
    import itertools
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    d = Cm.shape[1]
    m = Cm.shape[0]
    h = float(C.PARAM_Q_HIDDEN_VAR if hidden_var is None else hidden_var)
    if d <= m:
        if pivot_rows is None:
            if d == m:
                piv = tuple(range(d))
            else:
                best = None
                for comb in itertools.combinations(range(m), d):
                    Rtry = Cm[list(comb), :]
                    if abs(float(np.linalg.det(Rtry))) <= 1e-12:
                        continue
                    cond = float(np.linalg.cond(Rtry))
                    if not math.isfinite(cond):
                        continue
                    if best is None or cond < best[0] - 1e-12:
                        best = (cond, comb)
                if best is None:
                    raise ValueError("no nonsingular canonical pivot subset")
                piv = tuple(int(x) for x in best[1])
        else:
            piv = tuple(int(x) for x in pivot_rows)
            if len(piv) != d or len(set(piv)) != d or min(piv) < 0 or max(piv) >= m:
                raise ValueError("invalid canonical pivot_rows")
        R = Cm[list(piv), :].copy()
        if abs(float(np.linalg.det(R))) <= 1e-12:
            raise ValueError("base C pivot block is singular for canonical gauge")
        Rinv = np.linalg.inv(R)
        Rtot = R
        out = {
            "A": Rtot @ A @ Rinv,
            "Q": C.sym(Rtot @ Q @ Rtot.T),
            "V0": C.sym(Rtot @ V0 @ Rtot.T),
            "mu0": Rtot @ mu0,
            "C": Cm @ Rinv,
            "b": np.asarray(params["b"], dtype=np.float64).copy(),
        }
        out["C"][list(piv), :] = np.eye(d)
        out["pivot_rows"] = piv
    else:
        if d != m + 1:
            raise ValueError("canonical gauge supports d-m <= 1")
        if np.linalg.matrix_rank(Cm, tol=1e-10) < m:
            raise ValueError("base C is rank deficient for canonical gauge")
        u, s, vh = np.linalg.svd(Cm.astype(np.float64), full_matrices=True)
        vh_h = np.asarray(vh[-1], dtype=np.float64).copy()
        sign_idx = int(np.argmax(np.abs(vh_h)))
        if vh_h[sign_idx] < 0.0:
            vh_h = -vh_h
        R0 = np.vstack([Cm, vh_h[None, :]])
        if abs(float(np.linalg.det(R0))) <= 1e-12:
            raise ValueError("failed to complete canonical basis")
        Qp = R0 @ Q @ R0.T
        Qoo = C.sym(Qp[:m, :m])
        Qoh = Qp[:m, m]
        schur = float(Qp[m, m] - Qoh @ np.linalg.solve(Qoo, Qoh))
        if not math.isfinite(schur) or schur <= 1e-12:
            raise ValueError("non-positive hidden Schur complement in canonical gauge")
        alpha = math.sqrt(h / schur)
        svec = -alpha * np.linalg.solve(Qoo, Qoh)
        S = np.zeros((d, d), dtype=np.float64)
        S[:m, :m] = np.eye(m)
        S[m, :m] = svec
        S[m, m] = alpha
        Rtot = S @ R0
        Rinv = np.linalg.inv(Rtot)
        out = {
            "A": Rtot @ A @ Rinv,
            "Q": C.sym(Rtot @ Q @ Rtot.T),
            "V0": C.sym(Rtot @ V0 @ Rtot.T),
            "mu0": Rtot @ mu0,
            "C": np.zeros((m, d), dtype=np.float64),
            "b": np.asarray(params["b"], dtype=np.float64).copy(),
        }
        out["C"][:, :m] = np.eye(m)
        Qoo = C.sym((Rtot @ Q @ Rtot.T)[:m, :m])
        out["Q"] = np.zeros((d, d), dtype=np.float64)
        out["Q"][:m, :m] = Qoo
        out["Q"][m, m] = h
        out["pivot_rows"] = tuple(range(m))
    for key in ("r", "gain", "tau"):
        if key in params:
            out[key] = params[key]
    return out


class LaplaceProblem:
    def __init__(self, Y, spec):
        self.Y = np.asarray(Y, dtype=np.float64)
        self.spec = dict(spec)
        self.T, self.m = self.Y.shape
        self.d = int(spec["d"])
        self.family = str(spec["family"])
        self.link = str(spec["link"])
        self.dt = float(spec.get("dt", C.DT))
        self.base = {k: (np.asarray(v, dtype=np.float64) if k in ("A", "Q", "V0", "mu0", "C", "b", "r")
                         else float(v)) for k, v in spec["base"].items()}
        self.fit_order = [k for k in ("A", "Q", "V0", "mu0", "C", "b", "r", "gain", "tau")
                          if bool(spec.get(f"fit_{k}", False))]
        if self.family not in ("poisson", "nb"):
            raise ValueError(f"unknown family {self.family}")
        if self.link not in ("exp", "softplus", "gain_softplus", "exp_linear"):
            raise ValueError(f"unknown link {self.link}")
        if "r" in self.fit_order and self.family != "nb":
            raise ValueError("fit_r requires family='nb'")
        if "gain" in self.fit_order and self.link != "gain_softplus":
            raise ValueError("fit_gain requires link='gain_softplus'")
        if "tau" in self.fit_order and self.link != "exp_linear":
            raise ValueError("fit_tau requires link='exp_linear'")
        self.gauge_mode = str(spec.get("gauge_mode", spec.get("gauge", "free")))
        if self.gauge_mode not in ("free", "canonical"):
            raise ValueError(f"unknown gauge_mode {self.gauge_mode}")
        self.canonical_gauge = bool(self.gauge_mode == "canonical")
        self.hidden_q = max(0, int(self.d - self.m))
        if self.canonical_gauge:
            if "C" not in self.fit_order:
                raise ValueError("canonical gauge requires fit_C=True")
            if self.hidden_q > 1:
                raise ValueError("canonical gauge supports d-m <= 1")
            if self.hidden_q > 0 and "Q" not in self.fit_order:
                raise ValueError("canonical gauge with d>m requires fit_Q=True")
        self.fix_C_norm = bool(spec.get("fix_C_norm", C.PARAM_C_FIX_NORM)) and not self.canonical_gauge
        self.c_norm_target = float(spec.get("c_norm_target", C.C_NORM_TARGET_DEFAULT))
        self.r_min = float(spec.get("r_min", C.PARAM_R_BOUNDS[0]))
        self.r_max = float(spec.get("r_max", C.PARAM_R_BOUNDS[1]))
        self.gain_min = float(spec.get("gain_min", C.PARAM_GAIN_BOUNDS[0]))
        self.gain_max = float(spec.get("gain_max", C.PARAM_GAIN_BOUNDS[1]))
        self.pivot_rows = None
        if self.canonical_gauge:
            cp = canonicalize_model_params(self.base)
            self.pivot_rows = tuple(cp.pop("pivot_rows"))
            self.base = cp
        self._build_layout()
        self._warm_z = None

    # ------------------------------------------------------------------
    # Raw layout
    # ------------------------------------------------------------------
    def _build_layout(self):
        self.slices = {}
        self.bounds = []
        self.init_parts = []
        pos = 0
        d, m = self.d, self.m
        for name in self.fit_order:
            if name == "A":
                n = d * d
                self.slices[name] = (pos, pos + n)
                b = np.array(self.base["A"], dtype=np.float64).reshape(-1, order="C")
                self.init_parts.append(b)
                self.bounds.append(np.stack([np.full(n, float(C.PARAM_A_BOUNDS[0])),
                                             np.full(n, float(C.PARAM_A_BOUNDS[1]))], axis=1))
            elif name in ("Q", "V0"):
                q_dim = self.m if (name == "Q" and self.canonical_gauge and self.hidden_q > 0) else d
                n = q_dim * (q_dim + 1) // 2
                self.slices[name] = (pos, pos + n)
                cov_init = np.asarray(self.base[name], dtype=np.float64)
                if name == "Q" and q_dim != d:
                    cov_init = cov_init[:self.m, :self.m]
                vals = self._raw_from_cov(cov_init)
                self.init_parts.append(vals)
                bd = []
                diag_bounds = (C.PARAM_Q_LOG_SCALE_BOUNDS if name == "Q"
                               else C.PARAM_V0_LOG_SCALE_BOUNDS)
                for i in range(q_dim):
                    for j in range(i + 1):
                        if i == j:
                            bd.append([float(diag_bounds[0]), float(diag_bounds[1])])
                        else:
                            bd.append([float(C.PARAM_CORR_RAW_BOUNDS[0]),
                                       float(C.PARAM_CORR_RAW_BOUNDS[1])])
                self.bounds.append(np.asarray(bd, dtype=np.float64))
            elif name == "mu0":
                n = d
                self.slices[name] = (pos, pos + n)
                self.init_parts.append(np.asarray(self.base["mu0"], dtype=np.float64).ravel())
                self.bounds.append(np.stack([np.full(n, float(C.PARAM_MU0_BOUNDS[0])),
                                             np.full(n, float(C.PARAM_MU0_BOUNDS[1]))], axis=1))
            elif name == "C":
                if self.canonical_gauge:
                    if self.hidden_q > 0:
                        n = 0
                        self.slices[name] = (pos, pos)
                        self.init_parts.append(np.zeros(0, dtype=np.float64))
                        self.bounds.append(np.zeros((0, 2), dtype=np.float64))
                    else:
                        n = (m - d) * d
                        self.slices[name] = (pos, pos + n)
                        Cb = np.asarray(self.base["C"], dtype=np.float64)
                        if n > 0:
                            mask = np.ones(m, dtype=bool)
                            mask[list(self.pivot_rows)] = False
                            free = Cb[mask, :]
                        else:
                            free = np.zeros((0, d), dtype=np.float64)
                        self.init_parts.append(free.reshape(-1, order="C"))
                        self.bounds.append(np.stack([np.full(n, float(C.PARAM_C_BOUNDS[0])),
                                                     np.full(n, float(C.PARAM_C_BOUNDS[1]))], axis=1))
                else:
                    n = m * d
                    self.slices[name] = (pos, pos + n)
                    Cb = np.asarray(self.base["C"], dtype=np.float64)
                    if self.fix_C_norm:
                        norm = max(float(np.linalg.norm(Cb)), 1e-12)
                        raw = Cb * (self.c_norm_target / norm)
                    else:
                        raw = Cb.copy()
                    self.init_parts.append(raw.reshape(-1, order="C"))
                    self.bounds.append(np.stack([np.full(n, float(C.PARAM_C_BOUNDS[0])),
                                                 np.full(n, float(C.PARAM_C_BOUNDS[1]))], axis=1))
            elif name == "b":
                n = m
                self.slices[name] = (pos, pos + n)
                self.init_parts.append(np.asarray(self.base["b"], dtype=np.float64).ravel())
                self.bounds.append(np.stack([np.full(n, float(C.PARAM_B_BOUNDS[0])),
                                             np.full(n, float(C.PARAM_B_BOUNDS[1]))], axis=1))
            elif name == "r":
                n = m
                self.slices[name] = (pos, pos + n)
                rb = np.asarray(self.base.get("r", np.full(m, 2.0)), dtype=np.float64)
                rb = np.broadcast_to(rb, (m,))
                self.init_parts.append(np.log(np.clip(rb, self.r_min, self.r_max)))
                self.bounds.append(np.stack([np.full(n, math.log(self.r_min)),
                                             np.full(n, math.log(self.r_max))], axis=1))
            elif name == "gain":
                n = 1
                self.slices[name] = (pos, pos + n)
                gb = max(float(self.base.get("gain", 1.0)), 1e-6)
                self.init_parts.append(np.array([math.log(gb)]))
                self.bounds.append(np.array([[math.log(self.gain_min), math.log(self.gain_max)]]))
            elif name == "tau":
                n = 1
                self.slices[name] = (pos, pos + n)
                self.init_parts.append(np.array([float(self.base.get("tau", 0.0))]))
                self.bounds.append(np.array([[float(C.PARAM_TAU_BOUNDS[0]),
                                              float(C.PARAM_TAU_BOUNDS[1])]]))
            else:
                raise ValueError(f"unknown field {name}")
            pos += n
        self.n_raw = pos
        if pos:
            self._raw_bounds = np.vstack(self.bounds)
        else:
            self._raw_bounds = np.zeros((0, 2), dtype=np.float64)

    @staticmethod
    def _raw_from_cov(cov):
        d = np.asarray(cov).shape[0]
        L = np.linalg.cholesky(C.sym(cov))
        c = float(C.PARAM_CORR_CHOL_MAX)
        vals = []
        for i in range(d):
            for j in range(i + 1):
                if i == j:
                    vals.append(math.log(max(float(L[i, j]), 1e-300)))
                else:
                    u = float(L[i, j]) / max(float(L[j, j]), 1e-300)
                    ratio = max(-0.999999999, min(0.999999999, u / c))
                    vals.append(float(np.arctanh(ratio)))
        return np.asarray(vals, dtype=np.float64)

    @staticmethod
    def _scale_and_chol_raw(rv, d=None):
        rv = np.asarray(rv, dtype=np.float64)
        if d is None:
            # d from triangular length n = d(d+1)/2
            d = int(round((math.sqrt(1.0 + 8.0 * rv.size) - 1.0) / 2.0))
        c = float(C.PARAM_CORR_CHOL_MAX)
        scales = np.empty(d, dtype=np.float64)
        pos = 0
        for i in range(d):
            for j in range(i + 1):
                if i == j:
                    scales[i] = math.exp(float(rv[pos]))
                pos += 1
        L = np.zeros((d, d), dtype=np.float64)
        pos = 0
        for i in range(d):
            for j in range(i + 1):
                if i == j:
                    L[i, j] = scales[i]
                else:
                    L[i, j] = scales[j] * c * math.tanh(float(rv[pos]))
                pos += 1
        return scales, L

    @classmethod
    def _cov_from_raw(cls, rv, d=None):
        scales, L = cls._scale_and_chol_raw(rv, d=d)
        return C.sym(L @ L.T)

    def init_raw(self, params=None):
        if params is None or not self.fit_order:
            return np.concatenate(self.init_parts) if self.init_parts else np.zeros(0)
        if self.canonical_gauge:
            params = canonicalize_model_params(params, pivot_rows=self.pivot_rows)
        vals = []
        for name in self.fit_order:
            p = params
            if name == "A":
                vals.append(np.asarray(p["A"], dtype=np.float64).reshape(-1, order="C"))
            elif name in ("Q", "V0"):
                cov = np.asarray(p[name], dtype=np.float64)
                if name == "Q" and self.canonical_gauge and self.hidden_q > 0:
                    cov = cov[:self.m, :self.m]
                vals.append(self._raw_from_cov(cov))
            elif name == "mu0":
                vals.append(np.asarray(p["mu0"], dtype=np.float64).ravel())
            elif name == "C":
                Cb = np.asarray(p["C"], dtype=np.float64)
                if self.canonical_gauge:
                    if self.hidden_q > 0 or (self.m - self.d) * self.d == 0:
                        vals.append(np.zeros(0, dtype=np.float64))
                    else:
                        mask = np.ones(self.m, dtype=bool)
                        mask[list(self.pivot_rows)] = False
                        vals.append(Cb[mask, :].reshape(-1, order="C"))
                else:
                    if self.fix_C_norm:
                        Cb = Cb * (self.c_norm_target / max(float(np.linalg.norm(Cb)), 1e-12))
                    vals.append(Cb.reshape(-1, order="C"))
            elif name == "b":
                vals.append(np.asarray(p["b"], dtype=np.float64).ravel())
            elif name == "r":
                rb = np.broadcast_to(np.asarray(p.get("r", 2.0), dtype=np.float64), (self.m,))
                vals.append(np.log(np.clip(rb, self.r_min, self.r_max)))
            elif name == "gain":
                vals.append(np.array([math.log(max(float(p.get("gain", 1.0)), 1e-8))]))
            elif name == "tau":
                vals.append(np.array([float(p.get("tau", 0.0))]))
        return np.concatenate(vals)

    @property
    def raw_bounds(self):
        return self._raw_bounds.copy()

    def decode_raw(self, raw):
        raw = np.asarray(raw, dtype=np.float64).ravel()
        if raw.size != self.n_raw:
            raise ValueError(f"raw size {raw.size} != {self.n_raw}")
        p = {}
        self._current_raw = raw.copy()
        # fixed base values
        for k, v in self.base.items():
            if k in ("A", "Q", "V0", "mu0", "C", "b"):
                p[k] = np.asarray(v, dtype=np.float64).copy()
        if self.family == "nb":
            p["r"] = np.broadcast_to(np.asarray(self.base.get("r", 2.0), dtype=np.float64), (self.m,)).copy()
        p["gain"] = float(self.base.get("gain", 1.0))
        p["tau"] = float(self.base.get("tau", 0.0))
        ctx = {"C_norm_raw": None, "C_unit": None, "raw": raw.copy()}
        for name in self.fit_order:
            s, e = self.slices[name]
            rv = raw[s:e]
            if name == "A":
                p["A"] = rv.reshape((self.d, self.d), order="C")
            elif name in ("Q", "V0"):
                if name == "Q" and self.canonical_gauge and self.hidden_q > 0:
                    q_dim = self.m
                    Qm = np.zeros((self.d, self.d), dtype=np.float64)
                    Qm[:self.m, :self.m] = self._cov_from_raw(rv, d=q_dim)
                    hq = float(C.PARAM_Q_HIDDEN_VAR)
                    for hi in range(self.hidden_q):
                        Qm[self.m + hi, self.m + hi] = hq
                    p["Q"] = Qm
                else:
                    p[name] = self._cov_from_raw(rv, d=self.d)
            elif name == "mu0":
                p["mu0"] = rv.copy()
            elif name == "C":
                if self.canonical_gauge:
                    Cm = np.zeros((self.m, self.d), dtype=np.float64)
                    if self.hidden_q > 0:
                        Cm[:, :self.m] = np.eye(self.m)
                    else:
                        Cm[list(self.pivot_rows), :] = np.eye(self.d)
                        if self.m > self.d:
                            mask = np.ones(self.m, dtype=bool)
                            mask[list(self.pivot_rows)] = False
                            Cm[mask, :] = rv.reshape((self.m - self.d, self.d), order="C")
                    p["C"] = Cm
                else:
                    Cm = rv.reshape((self.m, self.d), order="C")
                    if self.fix_C_norm:
                        norm = max(float(np.linalg.norm(Cm)), 1e-12)
                        ctx["C_norm_raw"] = norm
                        ctx["C_unit"] = Cm / norm
                        p["C"] = self.c_norm_target * Cm / norm
                    else:
                        p["C"] = Cm.copy()
            elif name == "b":
                p["b"] = rv.copy()
            elif name == "r":
                p["r"] = np.exp(rv)
            elif name == "gain":
                p["gain"] = float(math.exp(float(rv[0])))
            elif name == "tau":
                p["tau"] = float(rv[0])
        return p, ctx

    # ------------------------------------------------------------------
    # Observation terms and gradients
    # ------------------------------------------------------------------
    def _obs_terms(self, p, z):
        T, m, d = self.T, self.m, self.d
        Y = self.Y
        Cm, bm = p["C"], p["b"]
        eta = z @ Cm.T + bm[None, :]
        if not np.isfinite(eta).all():
            raise ValueError("non-finite eta in observation terms")
        if self.link == "exp" and float(np.max(eta)) > 200.0:
            raise ValueError("exp link eta exceeds numerical domain")
        if self.link == "exp_linear":
            g_eval, logg, l1, l2, l3 = _exp_linear_smooth_eval(
                eta, float(p.get("tau", 0.0)))
            lam = self.dt * g_eval
        else:
            lam, logg, l1, l2 = C.link_eval(
                eta, self.link, p.get("gain", 1.0), p.get("tau", 0.0))
            lam = self.dt * lam
            l3 = None
        if not (np.isfinite(lam).all() and np.isfinite(l1).all() and np.isfinite(l2).all()):
            raise ValueError("non-finite link evaluation")
        if float(np.max(lam)) > 1.0e90:
            raise ValueError("observation rate exceeds numerical domain")
        lam_safe = np.maximum(lam, 1e-300)
        if self.family == "poisson":
            ll = Y * np.log(lam_safe) - lam - gammaln(Y + 1.0)
            score_eta = (Y - lam) * l1
            hess_eta = -lam * (l1 * l1) + (Y - lam) * l2
            score_loglam = Y - lam
            extra_r = None
        elif self.family == "nb":
            rr = np.asarray(p["r"], dtype=np.float64)
            rr2 = rr[None, :]
            if np.any(rr <= 0.0):
                raise ValueError("non-positive r")
            L = lam_safe
            q = rr2 + L
            invq = 1.0 / q
            rq = L * invq
            Ym = Y - L
            ll = C.nb_logpmf(Y, L, rr2)
            score_eta = rr2 * Ym * invq * l1
            BL2 = -Y + (rr2 + Y) * (rq * rq)
            AL = rr2 * Ym * invq
            hess_eta = BL2 * (l1 * l1) + AL * (l1 * l1 + l2)
            score_loglam = rr2 * Ym * invq
            # d ll / d r per cell, stabilized for large r and integer counts.
            Yi = np.rint(Y)
            if np.all(Y == Yi):
                dig_ratio = np.zeros_like(L, dtype=np.float64)
                ymax = int(np.max(Yi)) if Yi.size else 0
                for k in range(ymax):
                    dig_ratio += np.where(Yi > k, 1.0 / (rr2 + k), 0.0)
            else:
                dig_ratio = digamma(Y + rr2) - digamma(rr2)
            extra_r = (dig_ratio - np.log1p(L / rr2)
                       + (L - Y) * invq)
        else:
            raise ValueError(f"unknown family {self.family}")
        # Higher derivatives needed by the Laplace marginal gradient.
        if l3 is None:
            l3 = _link_l3(eta, self.link, p.get("gain", 1.0), p.get("tau", 0.0))
        K = l1 * l1 + l2
        if self.family == "poisson":
            B2 = -Y
            C3L3 = 2.0 * Y
            AL = Y - lam
            w_deta = -(C3L3 * (l1 ** 3)
                       + 3.0 * B2 * l1 * K
                       + AL * (l1 ** 3 + 3.0 * l1 * l2 + l3))
            w_dloggain = None
            w_dlogr = None
            if self.link == "gain_softplus":
                w_dloggain = lam * K
            w_dtau = None
            dscore_dloggain = None
            dscore_dtau = None
            dscore_dlogr = None
            if self.link == "exp_linear":
                gt = 1.0 - l1
                l1_t = -l2
                l2_t = -l3
                dlt = gt * l1 + l1_t
                K_tau = 2.0 * l1 * l1_t + l2_t
                d_hess_dtau = (C3L3 * gt * (l1 * l1)
                               + 2.0 * B2 * l1 * dlt
                               + B2 * gt * K + AL * (gt * K + K_tau))
                w_dtau = -d_hess_dtau
                dscore_dtau = B2 * gt * l1 + AL * dlt
            if self.link == "gain_softplus":
                dscore_dloggain = -lam * l1
        elif self.family == "nb":
            rr_cell = rr2
            BL2 = -Y + (rr_cell + Y) * (rq * rq)
            AL = rr_cell * (Y - L) * invq
            C3L3 = 2.0 * Y - 2.0 * (rr_cell + Y) * (rq ** 3)
            w_deta = -(C3L3 * (l1 ** 3)
                       + 3.0 * BL2 * l1 * K
                       + AL * (l1 ** 3 + 3.0 * l1 * l2 + l3))
            dw_dr = (-(L - rr_cell - 2.0 * Y) * (rq * rq) * invq * (l1 * l1)
                     - (Y - L) * rq * invq * K)
            w_dlogr = rr_cell * dw_dr
            w_dloggain = None
            dscore_dloggain = None
            dscore_dlogr = rr_cell * (Y - L) * rq * invq * l1
            if self.link == "gain_softplus":
                d_hess_dL = (rr_cell * (rr_cell + Y) * (invq * invq)
                             * (2.0 * rq * (l1 * l1) - K))
                w_dloggain = -lam * d_hess_dL
                dscore_dloggain = (-lam * rr_cell * (rr_cell + Y)
                                   * (invq * invq) * l1)
            w_dtau = None
            dscore_dtau = None
            if self.link == "exp_linear":
                gt = 1.0 - l1
                l1_t = -l2
                l2_t = -l3
                dlt = gt * l1 + l1_t
                K_tau = 2.0 * l1 * l1_t + l2_t
                d_hess_dtau = (C3L3 * gt * (l1 * l1)
                               + 2.0 * BL2 * l1 * dlt
                               + BL2 * gt * K + AL * (gt * K + K_tau))
                w_dtau = -d_hess_dtau
                dscore_dtau = BL2 * gt * l1 + AL * dlt
        else:
            raise ValueError(f"unknown family: {self.family}")
        # (exp_linear uses the C-infinity Laplace surrogate defined above.)
        return {
            "eta": eta, "lam": lam, "ll": ll, "score_eta": score_eta,
            "hess_eta": hess_eta, "score_loglam": score_loglam,
            "extra_r": extra_r, "l1": l1, "l2": l2, "l3": l3,
            "w": -hess_eta, "w_deta": w_deta,
            "w_dloggain": w_dloggain, "w_dtau": w_dtau,
            "w_dlogr": w_dlogr,
            "dscore_dloggain": dscore_dloggain,
            "dscore_dtau": dscore_dtau,
            "dscore_dlogr": dscore_dlogr,
        }

    # ------------------------------------------------------------------
    # Gaussian prior / objective helpers
    # ------------------------------------------------------------------
    def _gaussian_cache(self, p):
        A = p["A"]
        Q = C.sym(p["Q"])
        V0 = C.sym(p["V0"])
        mu0 = p["mu0"]
        invQ = np.linalg.inv(Q)
        invV0 = np.linalg.inv(V0)
        logdetQ = float(np.linalg.slogdet(Q)[1])
        logdetV0 = float(np.linalg.slogdet(V0)[1])
        return {"invQ": invQ, "invV0": invV0, "logdetQ": logdetQ, "logdetV0": logdetV0,
                "A": A, "Q": Q, "V0": V0, "mu0": mu0}

    def _joint_nll(self, z, obs, gc, T=None):
        T = self.T if T is None else T
        d = self.d
        A = gc["A"]
        r0 = z[0] - gc["mu0"]
        val = 0.5 * float(r0 @ gc["invV0"] @ r0) + 0.5 * gc["logdetV0"]
        if T > 1:
            R = z[1:] - z[:-1] @ A.T
            Qinv_R = R @ gc["invQ"].T
            val += 0.5 * float(np.sum(R * Qinv_R))
            val += 0.5 * (T - 1) * gc["logdetQ"]
        val += 0.5 * d * T * LOG2PI
        val -= float(np.sum(obs["ll"]))
        return val

    def _z_grad_hess(self, z, obs, gc):
        T, m, d = self.T, self.m, self.d
        A = gc["A"]
        invQ = gc["invQ"]
        invV0 = gc["invV0"]
        Cm = obs["C_used"]
        score_eta = obs["score_eta"]
        hess_eta = obs["hess_eta"]
        grad = np.empty((T, d), dtype=np.float64)
        Hdiag = np.zeros((T, d, d), dtype=np.float64)
        off = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
        if T > 1:
            R = z[1:] - z[:-1] @ A.T
            Qinv_R = R @ invQ.T  # (T-1,d)
            AT_invQ = A.T @ invQ
            invQ_A = invQ @ A
            off = -np.broadcast_to(invQ_A, (T - 1, d, d)).copy()
        else:
            R = None
            Qinv_R = None
            AT_invQ = None
        # diag blocks
        for t in range(T):
            H = np.zeros((d, d), dtype=np.float64)
            if t == 0:
                H += invV0
                g = invV0 @ (z[0] - gc["mu0"])
            else:
                H += invQ
                g = Qinv_R[t - 1].copy()
            if t < T - 1:
                H += A.T @ invQ @ A
                g -= AT_invQ @ R[t]
            # obs
            w = -hess_eta[t]  # negative log-likelihood Hessian weights
            H += (Cm.T * w[None, :]) @ Cm
            g -= Cm.T @ score_eta[t]
            Hdiag[t] = 0.5 * (H + H.T)
            grad[t] = g
        return grad, Hdiag, off

    # ------------------------------------------------------------------
    # Block tridiagonal Cholesky (no jitter)
    # ------------------------------------------------------------------
    @staticmethod
    def _block_solve(Hdiag, off, rhs, need_factor=False):
        T = Hdiag.shape[0]
        d = Hdiag.shape[1]
        factors = []
        Ls = [None] * T
        for t in range(T):
            if t == 0:
                S = Hdiag[0]
            else:
                # L_t = off[t-1] @ D_{t-1}^{-1}
                prev_f = factors[t - 1]
                inv_offT = cho_solve(prev_f, off[t - 1].T)  # D^{-1} off^T
                L_t = inv_offT.T  # E D^{-1} = (D^{-1} E^T)^T
                Ls[t] = L_t
                S = Hdiag[t] - L_t @ off[t - 1].T
            S = 0.5 * (S + S.T)
            try:
                cf = cho_factor(S, lower=True, check_finite=False)
            except np.linalg.LinAlgError as exc:
                raise np.linalg.LinAlgError(f"block Cholesky failed at t={t}: {exc}")
            factors.append(cf)
        y = np.empty_like(rhs)
        y[0] = rhs[0]
        for t in range(1, T):
            y[t] = rhs[t] - Ls[t] @ y[t - 1]
        u = np.empty_like(rhs)
        for t in range(T):
            u[t] = cho_solve(factors[t], y[t], check_finite=False)
        x = np.empty_like(rhs)
        x[T - 1] = u[T - 1]
        for t in range(T - 2, -1, -1):
            x[t] = u[t] - Ls[t + 1].T @ x[t + 1]
        if need_factor:
            return x, {"factors": factors, "Ls": Ls}
        return x

    def mode_solve(self, p, z_init=None, grad_tol=1e-8, step_tol=1e-10,
                   max_iter=80, warm=True, return_hessian=False):
        gc = self._gaussian_cache(p)
        if z_init is not None:
            z = np.asarray(z_init, dtype=np.float64).reshape(self.T, self.d).copy()
        elif warm and self._warm_z is not None:
            z = self._warm_z.copy()
        else:
            z = np.zeros((self.T, self.d), dtype=np.float64)
            z[0] = gc["mu0"]
            for t in range(1, self.T):
                z[t] = gc["A"] @ z[t - 1]
        # attach C for _z_grad_hess
        info = {"converged": False, "iterations": 0, "max_grad": None,
                "max_step": None, "reason": None, "n_backtracks": 0,
                "n_hessian_fail": 0, "n_grad_fallback": 0,
                "n_newton_line_fail": 0, "n_obs_reject": 0,
                "last_obs_error": None}
        last_obj = None
        for it in range(int(max_iter)):
            try:
                obs = self._obs_terms(p, z)
                obs["C_used"] = p["C"]
                obj = self._joint_nll(z, obs, gc)
            except (ValueError, FloatingPointError, OverflowError) as exc:
                info["reason"] = "obs_eval_failed"
                info["last_obs_error"] = str(exc)
                return {"z": z, "info": info, "gc": gc, "hessian": None}
            grad, Hdiag, off = self._z_grad_hess(z, obs, gc)
            gnorm = float(np.max(np.abs(grad))) if grad.size else 0.0
            info["iterations"] = it
            info["max_grad"] = gnorm
            last_obj = obj
            if not math.isfinite(obj) or not np.isfinite(grad).all():
                info["reason"] = "nonfinite_mode_eval"
                return {"z": z, "info": info, "gc": gc, "hessian": None}
            if gnorm <= grad_tol:
                info["converged"] = True
                info["reason"] = "grad_tol"
                info["max_grad"] = gnorm
                if warm:
                    self._warm_z = z.copy()
                hess = None
                if return_hessian:
                    hess = {"Hdiag": Hdiag, "off": off}
                return {"z": z, "info": info, "gc": gc, "hessian": hess}
            directions = []
            hess_failed = False
            try:
                sol = self._block_solve(Hdiag, off, -grad, need_factor=return_hessian)
                dz = sol[0] if return_hessian else sol
                if np.isfinite(dz).all():
                    gT = float(np.sum(grad * dz))
                    if gT < 0.0:
                        directions.append(("newton", dz, gT))
                    else:
                        hess_failed = True
                else:
                    hess_failed = True
            except np.linalg.LinAlgError as exc:
                hess_failed = True
                info["last_hessian_error"] = str(exc)
            if hess_failed:
                info["n_hessian_fail"] += 1
            # Explicit diagonal-scaled negative-gradient direction, available
            # both as the Hessian-failure fallback and as a backup when a
            # Newton line search fails. No Hessian jitter is ever added.
            diag = np.diagonal(Hdiag, axis1=1, axis2=2)
            scale = 1.0 / np.maximum(np.abs(diag), 1.0)
            dzg = -grad * scale
            gt = float(np.sum(grad * dzg))
            if not (np.isfinite(dzg).all() and gt < 0.0):
                dzg = -grad / max(1.0, float(np.max(np.abs(grad))))
                gt = float(np.sum(grad * dzg))
            if hess_failed:
                directions.append(("grad_fallback", dzg, gt))
                info["n_grad_fallback"] += 1
            else:
                directions.append(("newton", dz, float(np.sum(grad * dz))))
                directions.append(("grad_fallback", dzg, gt))
            accepted = False
            used_kind = None
            step_norm = None
            for dkind, dvec, gT in directions:
                if dkind == "grad_fallback" and not hess_failed:
                    info["n_grad_fallback"] += 1
                alpha = 1.0
                dir_accepted = False
                for bt in range(30):
                    z_try = z + alpha * dvec
                    try:
                        obs_try = self._obs_terms(p, z_try)
                        obj_try = self._joint_nll(z_try, obs_try, gc)
                    except (ValueError, FloatingPointError, OverflowError) as exc:
                        info["n_obs_reject"] += 1
                        info["last_obs_error"] = str(exc)
                        obj_try = float("inf")
                    if (math.isfinite(obj_try)
                            and obj_try <= obj + 1e-4 * alpha * min(gT, 0.0)
                            + 1e-12 * max(1.0, abs(obj))):
                        accepted = True
                        dir_accepted = True
                        z = z_try
                        used_kind = dkind
                        step_norm = float(alpha * (np.max(np.abs(dvec)) if dvec.size else 0.0))
                        break
                    alpha *= 0.5
                    info["n_backtracks"] += 1
                if dir_accepted:
                    break
                if dkind == "newton":
                    info["n_newton_line_fail"] = info.get("n_newton_line_fail", 0) + 1
            if not accepted:
                info["reason"] = "line_search_failed"
                info["max_grad"] = gnorm
                return {"z": z, "info": info, "gc": gc, "hessian": None}
            info["last_step_kind"] = used_kind
            info["max_step"] = step_norm
        # final check
        try:
            obs = self._obs_terms(p, z)
            obs["C_used"] = p["C"]
            grad, Hdiag, off = self._z_grad_hess(z, obs, gc)
        except (ValueError, FloatingPointError, OverflowError) as exc:
            info["reason"] = "obs_eval_failed"
            info["last_obs_error"] = str(exc)
            return {"z": z, "info": info, "gc": gc, "hessian": None}
        gnorm = float(np.max(np.abs(grad))) if grad.size else 0.0
        info["iterations"] = int(max_iter)
        if gnorm <= grad_tol:
            info["converged"] = True
            info["reason"] = "grad_tol"
        else:
            info["reason"] = "max_iter"
        if warm:
            self._warm_z = z.copy()
        hess = {"Hdiag": Hdiag, "off": off} if return_hessian else None
        return {"z": z, "info": info, "gc": gc, "hessian": hess}

    # ------------------------------------------------------------------
    # Partial objective gradient wrt params at fixed mode
    # ------------------------------------------------------------------
    def _partial_grad(self, z, p, obs, gc, ctx):
        T, m, d = self.T, self.m, self.d
        A = p["A"]
        Q = gc["Q"]
        V0 = gc["V0"]
        invQ = gc["invQ"]
        invV0 = gc["invV0"]
        Cm = p["C"]
        grad_p = {}
        # V0 / mu0
        r0 = z[0] - p["mu0"]
        if "mu0" in self.fit_order:
            grad_p["mu0"] = invV0 @ (p["mu0"] - z[0])
        if "V0" in self.fit_order:
            G_V0 = 0.5 * (invV0 - np.outer(invV0 @ r0, invV0 @ r0))
            grad_p["V0"] = G_V0
        # A / Q transitions
        if T > 1:
            R = z[1:] - z[:-1] @ A.T
            if "A" in self.fit_order:
                G_A = np.zeros((d, d), dtype=np.float64)
                # dJ/dA = - sum_t invQ r_t z_{t-1}^T
                for t in range(T - 1):
                    G_A -= np.outer(invQ @ R[t], z[t])
                grad_p["A"] = G_A
            if "Q" in self.fit_order:
                S = R.T @ R
                G_Q = 0.5 * ((T - 1) * invQ - invQ @ S @ invQ)
                grad_p["Q"] = G_Q
        else:
            if "A" in self.fit_order:
                grad_p["A"] = np.zeros((d, d), dtype=np.float64)
            if "Q" in self.fit_order:
                grad_p["Q"] = np.zeros((d, d), dtype=np.float64)
        # obs C/b
        if "C" in self.fit_order:
            # -sum_t score_eta_t z_t^T
            grad_p["C"] = -(obs["score_eta"].T @ z)
        if "b" in self.fit_order:
            grad_p["b"] = -np.sum(obs["score_eta"], axis=0)
        if "r" in self.fit_order and self.family == "nb":
            rr = p["r"]
            # gradient wrt log(r)
            grad_p["r"] = -rr * np.sum(obs["extra_r"], axis=0)
        if "gain" in self.fit_order:
            # gradient wrt log(gain)
            grad_p["gain"] = -float(np.sum(obs["score_loglam"]))
        if "tau" in self.fit_order:
            if self.link == "exp_linear":
                dlogg_dtau = 1.0 - obs["l1"]
            else:
                eta = obs["eta"]
                tau = float(p["tau"])
                high = eta > tau
                dlogg_dtau = np.where(
                    high, (eta - tau) / np.maximum(1.0 + eta - tau, 1e-300), 0.0)
            grad_p["tau"] = -float(np.sum(obs["score_loglam"] * dlogg_dtau))
        return grad_p

    def _backprop_raw(self, grad_p, p, ctx):
        if self.n_raw == 0:
            return np.zeros(0)
        out = np.zeros(self.n_raw, dtype=np.float64)
        d, m = self.d, self.m
        for name in self.fit_order:
            s, e = self.slices[name]
            if name in ("mu0", "b"):
                out[s:e] = grad_p[name].ravel()
            elif name == "A":
                out[s:e] = grad_p["A"].reshape(-1, order="C")
            elif name in ("Q", "V0"):
                q_dim = self.m if (name == "Q" and self.canonical_gauge and self.hidden_q > 0) else d
                G = np.asarray(grad_p[name], dtype=np.float64)
                if q_dim != d:
                    G = G[:self.m, :self.m]
                s0, e0 = self.slices[name]
                rv = ctx["raw"][s0:e0]
                scales, L = self._scale_and_chol_raw(rv, d=q_dim)
                G_L = (G + G.T) @ L
                diag_grad = np.zeros(q_dim, dtype=np.float64)
                for j in range(q_dim):
                    diag_grad[j] = float(np.sum(G_L[j:, j] * L[j:, j]))
                idx = 0
                for i in range(q_dim):
                    for j in range(i + 1):
                        if i == j:
                            out[s + idx] = diag_grad[i]
                        else:
                            t = math.tanh(float(rv[idx]))
                            du = C.PARAM_CORR_CHOL_MAX * (1.0 - t * t)
                            out[s + idx] = G_L[i, j] * scales[j] * du
                        idx += 1
            elif name == "C":
                G = grad_p["C"]
                if self.canonical_gauge:
                    if self.hidden_q == 0 and self.m > self.d:
                        mask = np.ones(m, dtype=bool)
                        mask[list(self.pivot_rows)] = False
                        out[s:e] = np.asarray(G, dtype=np.float64)[mask, :].reshape(-1, order="C")
                elif self.fix_C_norm:
                    norm = ctx["C_norm_raw"]
                    unit = ctx["C_unit"].reshape(-1, order="C")
                    gflat = G.reshape(-1, order="C")
                    out[s:e] = (self.c_norm_target / norm) * (
                        gflat - unit * float(np.dot(unit, gflat)))
                else:
                    out[s:e] = G.reshape(-1, order="C")
            elif name == "r":
                out[s:e] = grad_p["r"]
            elif name == "gain":
                out[s] = grad_p["gain"]
            elif name == "tau":
                out[s] = grad_p["tau"]
        return out

    def _block_inverse_blocks(self, Hdiag, off, factors, Ls):
        """Compute diagonal and lower-adjacent inverse blocks of H."""
        T, d = self.T, self.d
        # cho_factor returns a triangular factor c with S = c @ c.T (lower=True)
        invD = []
        for t in range(T):
            c = factors[t][0]
            invD.append(cho_solve((c, True), np.eye(d)))
        Sdiag = [None] * T
        Sdiag[T - 1] = invD[T - 1].copy()
        for t in range(T - 2, -1, -1):
            Lnext = Ls[t + 1]
            Sdiag[t] = invD[t] + Lnext.T @ Sdiag[t + 1] @ Lnext
        Roff = []
        for t in range(T - 1):
            Roff.append(-Sdiag[t + 1] @ Ls[t + 1])
        return Sdiag, Roff

    def _laplace_terms(self, p, z, obs, gc, ms=None):
        """Evaluate f, logdet H_mode, and all parameter-space derivatives."""
        T, m, d = self.T, self.m, self.d
        if ms is not None and ms.get("hessian") is not None:
            Hdiag = ms["hessian"]["Hdiag"]
            off = ms["hessian"]["off"]
        else:
            obs2 = self._obs_terms(p, z)
            obs2["C_used"] = p["C"]
            grad_chk, Hdiag, off = self._z_grad_hess(z, obs2, gc)
        rhs_zero = np.zeros((T, d), dtype=np.float64)
        sol_dummy, fac = self._block_solve(Hdiag, off, rhs_zero, need_factor=True)
        factors, Ls = fac["factors"], fac["Ls"]
        logdet_H = 0.0
        for t in range(T):
            c = factors[t][0]
            diag = np.diag(c)
            if np.any(diag <= 0.0):
                raise np.linalg.LinAlgError("non-positive Cholesky diagonal")
            logdet_H += 2.0 * float(np.sum(np.log(diag)))
        Sdiag, Roff = self._block_inverse_blocks(Hdiag, off, factors, Ls)
        Cm, invQ, invV0, A = p["C"], gc["invQ"], gc["invV0"], gc["A"]
        V0 = gc["V0"]
        S_sum0 = np.sum(Sdiag[:T - 1], axis=0) if T > 1 else np.zeros((d, d))
        S_sum1 = np.sum(Sdiag[1:], axis=0) if T > 1 else np.zeros((d, d))
        R_sum = np.sum(Roff, axis=0) if T > 1 else np.zeros((d, d))
        R_sum_T = R_sum.T

        # ---- logdet explicit parameter derivatives at fixed z ----
        ld_p = {}
        if "mu0" in self.fit_order:
            ld_p["mu0"] = np.zeros(d)
        if "V0" in self.fit_order:
            ld_p["V0"] = -invV0 @ Sdiag[0] @ invV0
        if T > 1:
            if "Q" in self.fit_order:
                # trace(H^{-1} dH/dQ) with dQ symmetric; coefficient convention
                ld_p["Q"] = (-invQ @ S_sum1 @ invQ
                             - invQ @ A @ S_sum0 @ A.T @ invQ
                             + 2.0 * invQ @ R_sum @ A.T @ invQ)
            if "A" in self.fit_order:
                ld_p["A"] = 2.0 * invQ @ (A @ S_sum0 - R_sum)
        else:
            if "Q" in self.fit_order:
                ld_p["Q"] = np.zeros((d, d))
            if "A" in self.fit_order:
                ld_p["A"] = np.zeros((d, d))

        # observation diagonal blocks: Hdiag_t += C^T diag(w_t) C
        w = obs["w"]
        w_deta = obs["w_deta"]
        Adiag = np.empty((T, m), dtype=np.float64)
        for t in range(T):
            M = Cm @ Sdiag[t] @ Cm.T
            Adiag[t] = np.diag(M)
        if "C" in self.fit_order:
            G_C = np.zeros((m, d), dtype=np.float64)
            for t in range(T):
                G_C += 2.0 * (w[t][:, None] * (Cm @ Sdiag[t]))
            # w dependence through eta = C z + b
            q_eta = Adiag * w_deta
            G_C += q_eta.T @ z
            ld_p["C"] = G_C
        else:
            q_eta = Adiag * w_deta
        if "b" in self.fit_order:
            ld_p["b"] = np.sum(q_eta, axis=0)
        if "r" in self.fit_order and self.family == "nb":
            ld_p["r"] = np.sum(Adiag * obs["w_dlogr"], axis=0)
        if "gain" in self.fit_order:
            ld_p["gain"] = float(np.sum(Adiag * obs["w_dloggain"]))
        if "tau" in self.fit_order:
            ld_p["tau"] = float(np.sum(Adiag * obs["w_dtau"]))

        # ---- z gradient of logdet H, then adjoint solve H w = ell_z ----
        ell_z = q_eta @ Cm
        # reuse factors/Ls to solve; local copy of _block_solve back-substitution
        y = np.empty((T, d), dtype=np.float64)
        y[0] = ell_z[0]
        for t in range(1, T):
            y[t] = ell_z[t] - Ls[t] @ y[t - 1]
        u = np.empty((T, d), dtype=np.float64)
        for t in range(T):
            c = factors[t][0]
            u[t] = cho_solve((c, True), y[t])
        w_adj = np.empty((T, d), dtype=np.float64)
        w_adj[T - 1] = u[T - 1]
        for t in range(T - 2, -1, -1):
            w_adj[t] = u[t] - Ls[t + 1].T @ w_adj[t + 1]

        # ---- implicit gradient: -0.5 * w_adj^T d_theta g_z ----
        g_imp = {}
        if "mu0" in self.fit_order:
            g_imp["mu0"] = 0.5 * (invV0 @ w_adj[0])
        if "V0" in self.fit_order:
            r0 = z[0] - gc["mu0"]
            a = invV0 @ r0
            b = invV0 @ w_adj[0]
            G = 0.5 * np.outer(a, b)
            g_imp["V0"] = 0.5 * (G + G.T)
        if T > 1:
            v = np.empty((T - 1, d), dtype=np.float64)
            res = np.empty((T - 1, d), dtype=np.float64)
            for t in range(1, T):
                v[t - 1] = w_adj[t] - A @ w_adj[t - 1]
                res[t - 1] = z[t] - A @ z[t - 1]
            if "A" in self.fit_order:
                G_A = np.zeros((d, d), dtype=np.float64)
                for t in range(1, T):
                    G_A += 0.5 * (np.outer(invQ @ v[t - 1], z[t - 1])
                                  + np.outer(invQ @ res[t - 1], w_adj[t - 1]))
                g_imp["A"] = G_A
            if "Q" in self.fit_order:
                G_Q = np.zeros((d, d), dtype=np.float64)
                for t in range(1, T):
                    G_Q += 0.5 * np.outer(invQ @ v[t - 1], invQ @ res[t - 1])
                g_imp["Q"] = 0.5 * (G_Q + G_Q.T)
        else:
            if "A" in self.fit_order:
                g_imp["A"] = np.zeros((d, d))
            if "Q" in self.fit_order:
                g_imp["Q"] = np.zeros((d, d))
        u_obs = w_adj @ Cm.T  # (T,m) = C w_t
        hess_eta = obs["hess_eta"]
        score_eta = obs["score_eta"]
        if "C" in self.fit_order:
            G_C = np.zeros((m, d), dtype=np.float64)
            for t in range(T):
                G_C += 0.5 * (np.outer(hess_eta[t] * u_obs[t], z[t])
                              + np.outer(score_eta[t], w_adj[t]))
            g_imp["C"] = G_C
        if "b" in self.fit_order:
            g_imp["b"] = 0.5 * np.sum(hess_eta * u_obs, axis=0)
        if "r" in self.fit_order and self.family == "nb":
            g_imp["r"] = 0.5 * np.sum(obs["dscore_dlogr"] * u_obs, axis=0)
        if "gain" in self.fit_order:
            g_imp["gain"] = 0.5 * float(np.sum(obs["dscore_dloggain"] * u_obs))
        if "tau" in self.fit_order:
            g_imp["tau"] = 0.5 * float(np.sum(obs["dscore_dtau"] * u_obs))

        return {"logdet_H": logdet_H, "Sdiag": Sdiag, "Roff": Roff,
                "ld_p": ld_p, "g_imp": g_imp, "w_adj": w_adj,
                "ell_z": ell_z}

    def _laplace_objective_grad(self, raw, warm=True, z_init=None):
        p, ctx = self.decode_raw(raw)
        ms = self.mode_solve(p, z_init=z_init, warm=warm,
                             grad_tol=C.D_MODE_GRAD_TOL, step_tol=C.D_MODE_TOL,
                             max_iter=400, return_hessian=True)
        z = ms["z"]
        if not ms["info"]["converged"]:
            raise RuntimeError(f"Laplace mode did not converge: {ms['info']}")
        obs = self._obs_terms(p, z)
        obs["C_used"] = p["C"]
        gc = ms["gc"]
        f_joint = self._joint_nll(z, obs, gc)
        lt = self._laplace_terms(p, z, obs, gc, ms=ms)
        N = self.T * self.d
        obj = f_joint + 0.5 * lt["logdet_H"] - 0.5 * N * LOG2PI
        grad_p = self._partial_grad(z, p, obs, gc, ctx)
        for name in list(grad_p):
            if name in lt["ld_p"]:
                grad_p[name] = grad_p[name] + 0.5 * lt["ld_p"][name]
            if name in lt["g_imp"]:
                grad_p[name] = grad_p[name] + lt["g_imp"][name]
            elif name not in lt["ld_p"]:
                pass
        # Any implicit-only names (should not happen; all fit names have partial)
        for name, val in lt["g_imp"].items():
            if name not in grad_p:
                grad_p[name] = val
        grad_raw = self._backprop_raw(grad_p, p, ctx)
        if not (math.isfinite(obj) and np.isfinite(grad_raw).all()):
            raise RuntimeError("nonfinite objective or raw gradient")
        return obj, grad_raw, {"mode_info": ms["info"], "z": z, "params": p,
                               "logdet_H": lt["logdet_H"], "hessian": ms["hessian"]}

    # ------------------------------------------------------------------
    # Public objective / gradient
    # ------------------------------------------------------------------
    def objective_grad_raw(self, raw, warm=True, z_init=None):
        return self._laplace_objective_grad(raw, warm=warm, z_init=z_init)

    def objective_grad_fresh(self, raw):
        self._warm_z = None
        return self.objective_grad_raw(raw, warm=False)

    def eval_mode(self, raw, return_hessian=True, warm=False):
        p, ctx = self.decode_raw(raw)
        ms = self.mode_solve(p, warm=warm, grad_tol=C.D_MODE_GRAD_TOL,
                             step_tol=C.D_MODE_TOL, max_iter=400,
                             return_hessian=return_hessian)
        return p, ctx, ms

    def posterior_at_mode(self, ms, p):
        """Posterior covariance blocks at the lower-bound mode (with obs curvature)."""
        z = ms["z"]
        obs = self._obs_terms(p, z)
        obs["C_used"] = p["C"]
        grad, Hdiag, off = self._z_grad_hess(z, obs, ms["gc"])
        return Hdiag, off

    def raw_fd_direction(self, raw, direction, eps):
        """Central finite difference of profile objective in raw direction."""
        f_plus, _, _ = self.objective_grad_fresh(raw + eps * direction)
        f_minus, _, _ = self.objective_grad_fresh(raw - eps * direction)
        return (f_plus - f_minus) / (2.0 * eps)


def spec_default(Y, base, family, link, fit_flags, d=None, fix_C_norm=None,
                 c_norm_target=None, gauge_mode=None):
    if fix_C_norm is None:
        fix_C_norm = bool(C.PARAM_C_FIX_NORM)
    if c_norm_target is None:
        c_norm_target = float(C.C_NORM_TARGET_DEFAULT)
    if gauge_mode is None:
        joint_C = bool(fit_flags.get("C")) and (bool(fit_flags.get("A")) or bool(fit_flags.get("Q")))
        gauge_mode = str(C.PARAM_C_GAUGE_DEFAULT) if joint_C else "free"
    if gauge_mode not in ("free", "canonical"):
        raise ValueError(f"unknown gauge_mode {gauge_mode}")
    if gauge_mode == "canonical":
        fix_C_norm = False
    T, m = np.asarray(Y).shape
    d = int(d if d is not None else np.asarray(base["A"]).shape[0])
    spec = {"d": d, "m": m, "family": family, "link": link,
            "base": {k: (np.asarray(v, dtype=np.float64).copy() if k in ("A", "Q", "V0", "mu0", "C", "b", "r")
                         else float(v)) for k, v in base.items()},
            "fix_C_norm": bool(fix_C_norm), "c_norm_target": float(c_norm_target),
            "gauge_mode": str(gauge_mode)}
    for k in ("A", "Q", "V0", "mu0", "C", "b", "r", "gain", "tau"):
        spec[f"fit_{k}"] = bool(fit_flags.get(k, False))
    if family != "nb":
        spec["fit_r"] = False
    if link == "gain_softplus" and "gain" not in base:
        spec["base"]["gain"] = 1.0
    if link == "exp_linear" and "tau" not in base:
        spec["base"]["tau"] = 0.0
    return spec


def _two_loop_direction(g, mem, free=None):
    """L-BFGS two-loop recursion; mem entries are (s, y, rho).

    When ``free`` is given, the recursion is restricted to free coordinates
    (projected-gradient active-set face) and active direction components are 0.
    """
    g = np.asarray(g, dtype=np.float64)
    if free is None:
        free = np.ones(g.shape, dtype=bool)
    else:
        free = np.asarray(free, dtype=bool)
    q = np.where(free, g, 0.0)
    alphas = []
    for s, y, rho in reversed(mem):
        sm = np.where(free, s, 0.0)
        ym = np.where(free, y, 0.0)
        a = rho * float(np.dot(sm, q))
        alphas.append(a)
        q = q - a * ym
    if mem:
        s_last, y_last, _ = mem[-1]
        sm_last = np.where(free, s_last, 0.0)
        ym_last = np.where(free, y_last, 0.0)
        yy = float(np.dot(ym_last, ym_last))
        gamma = float(np.dot(sm_last, ym_last)) / yy if yy > 1e-300 else 1.0
        gamma = max(min(gamma, 10.0), 1e-4)
    else:
        gamma = 1.0
    r = gamma * q
    for (s, y, rho), a in zip(mem, reversed(alphas)):
        sm = np.where(free, s, 0.0)
        ym = np.where(free, y, 0.0)
        b = rho * float(np.dot(ym, r))
        r = r + sm * (a - b)
    return np.where(free, -r, 0.0)


def fit_laplace(problem, raw0=None, maxiter=120, ftol=1e-11, gtol=1e-6,
                verbose=False, step_cap=None, memory=None):
    """Projected L-BFGS fit with Armijo backtracking and explicit failures.

    The optimizer is deliberately self-contained: failed mode evaluations or
    non-finite trial points are rejected during backtracking and recorded, not
    converted into a synthetic smooth penalty that could falsely satisfy a
    relative-reduction stopping rule.  No Hessian jitter is used.
    """
    if raw0 is None:
        raw0 = problem.init_raw()
    raw0 = np.asarray(raw0, dtype=np.float64).ravel()
    if raw0.size != problem.n_raw:
        raise ValueError(f"raw0 size {raw0.size} != {problem.n_raw}")
    bounds = problem.raw_bounds
    lo = bounds[:, 0] if bounds.size else np.zeros(0)
    hi = bounds[:, 1] if bounds.size else np.zeros(0)
    x = np.clip(raw0.copy(), lo, hi) if raw0.size else raw0.copy()
    cap = float(C.FIT_STEP_CAP_RAW if step_cap is None else step_cap)
    mem_size = int(C.FIT_LBFGS_MEMORY if memory is None else memory)
    c1 = float(C.FIT_ARMIJO_C1)
    ls_max = int(C.FIT_LS_MAX_BACKTRACKS)
    ftol_streak_limit = int(C.FIT_FTOL_STREAK)

    problem._warm_z = None
    nfev = [0]
    njev = [0]
    n_rejected = [0]
    fail_msgs = []
    cache = {}

    def _record_failure(exc):
        n_rejected[0] += 1
        if len(fail_msgs) < 20:
            fail_msgs.append(str(exc))
        elif len(fail_msgs) == 20 and fail_msgs:
            fail_msgs[-1] = "additional failures suppressed"

    def _eval(xv, warm=True):
        key = np.asarray(xv, dtype=np.float64).tobytes()
        if key in cache:
            return cache[key]
        try:
            f, g, meta = problem.objective_grad_raw(xv, warm=warm)
            if not (math.isfinite(float(f)) and np.isfinite(g).all()):
                raise RuntimeError("nonfinite objective or gradient in optimizer")
            val = (float(f), np.asarray(g, dtype=np.float64).copy(), meta)
            cache[key] = val
            return val
        except Exception as exc:
            _record_failure(exc)
            raise

    # Initial point must be evaluable.
    try:
        f, g, meta = _eval(x, warm=True)
        nfev[0] += 1
        njev[0] += 1
    except Exception as exc:
        base_fail = {
            "optimizer_success": False, "optimizer_status": -1,
            "optimizer_message": f"initial evaluation failed: {exc}",
            "optimizer_nit": 0, "optimizer_nfev": 0, "optimizer_njev": 0,
            "optimizer_reason": "initial_eval_failed", "fun": None,
            "raw_final": x, "optimizer_gtol_reached": False,
            "optimizer_kkt_history": [], "optimizer_objective_history": [],
            "failure_messages": fail_msgs[:20], "n_failure_messages": n_rejected[0],
            "final_eval_ok": False, "final_error": str(exc), "objective_final": None,
            "mode_converged": False, "mode_iterations": None, "mode_max_grad": None,
            "mode_reason": "initial_eval_failed", "mode_info": None,
            "projected_grad_inf": None, "grad_inf": None, "params": None,
            "ctx": None, "mode_z": None, "hessian": None, "all_finite": False,
        }
        return base_fail

    mem = []
    nit = 0
    stop_reason = "max_iter"
    stop_status = 1
    ftol_streak = 0
    kkt_hist = []
    obj_hist = []
    for it in range(int(maxiter)):
        gp = project_gradient(g, x, bounds)
        kkt = float(np.max(np.abs(gp))) if gp.size else 0.0
        kkt_hist.append(kkt)
        obj_hist.append(float(f))
        if kkt <= float(gtol):
            stop_reason = "gtol"
            stop_status = 0
            break
        active = (((x <= lo + 1e-10) & (g > 0.0))
                  | ((x >= hi - 1e-10) & (g < 0.0)))
        free = ~active
        p = _two_loop_direction(g, mem, free) if mem else np.where(free, -g, 0.0)
        if not np.isfinite(p).all():
            mem = []
            p = np.where(free, -g, 0.0)
        else:
            if mem and float(np.dot(g, p)) >= -1e-14 * max(1.0, float(np.linalg.norm(g))):
                mem = []
                p = np.where(free, -g, 0.0)
        if not p.size:
            stop_reason = "zero_dimension"
            stop_status = 0
            break
        mx = float(np.max(np.abs(p)))
        if mx > cap:
            p = p * (cap / mx)
        # Never move in a non-descent direction.
        if float(np.dot(g, p)) >= 0.0:
            mem = []
            p = np.where(free, -g, 0.0)
            mx = float(np.max(np.abs(p)))
            if mx > cap:
                p = p * (cap / mx)
        if not np.any(p):
            stop_reason = "gtol"
            stop_status = 0
            break
        accepted = False
        best_try = None
        alpha = 1.0
        for ls in range(ls_max):
            xt = np.clip(x + alpha * p, lo, hi)
            dx = xt - x
            if not np.any(dx):
                alpha *= 0.5
                continue
            try:
                ft, gt, metat = _eval(xt, warm=True)
                nfev[0] += 1
                njev[0] += 1
            except Exception:
                alpha *= 0.25
                continue
            gd_dx = float(np.dot(g, dx))
            # Armijo condition with only machine-representation tolerance.
            tol = 1e-14 * max(1.0, abs(float(f)))
            if math.isfinite(ft) and ft <= f + c1 * gd_dx + tol:
                accepted = True
                break
            if best_try is None or ft < best_try[0]:
                best_try = (ft, gt, metat, xt, alpha)
            alpha *= 0.5
        if not accepted:
            # If an L-BFGS direction failed, reset to steepest descent once.
            if mem:
                mem = []
                p = np.where(free, -g, 0.0)
                mx = float(np.max(np.abs(p)))
                if mx > cap:
                    p = p * (cap / mx)
                alpha = 1.0
                for ls in range(ls_max):
                    xt = np.clip(x + alpha * p, lo, hi)
                    dx = xt - x
                    if not np.any(dx):
                        alpha *= 0.5
                        continue
                    try:
                        ft, gt, metat = _eval(xt, warm=True)
                        nfev[0] += 1
                        njev[0] += 1
                    except Exception:
                        alpha *= 0.25
                        continue
                    gd_dx = float(np.dot(g, dx))
                    tol = 1e-14 * max(1.0, abs(float(f)))
                    if math.isfinite(ft) and ft <= f + c1 * gd_dx + tol:
                        accepted = True
                        break
                    alpha *= 0.5
            if not accepted:
                # A small-step relative function reduction can be a legitimate
                # ftol stop only if projected gradient is correspondingly small;
                # otherwise report line-search failure explicitly.
                stop_reason = "line_search_failed"
                stop_status = 2
                break
        s_vec = xt - x
        y_vec = gt - g
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-12 * max(1.0, float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec))):
            rho = 1.0 / sy
            mem.append((s_vec.copy(), y_vec.copy(), rho))
            if len(mem) > mem_size:
                mem.pop(0)
        else:
            mem = []
        rel_red = (f - ft) / max(1.0, abs(float(f)))
        x, f, g, meta = xt, ft, gt, metat
        nit += 1
        kkt_now = float(np.max(np.abs(project_gradient(g, x, bounds)))) if x.size else 0.0
        ftol_ok = bool(rel_red <= float(ftol))
        if ftol_ok and (not C.FIT_FTOL_REQUIRE_GTOL or kkt_now <= float(gtol)):
            ftol_streak += 1
        else:
            ftol_streak = 0
        if verbose:
            print(f"  fit it={nit} f={f:.8g} kkt={kkt_now:.3e} alpha={alpha:.3g} rel={rel_red:.3e}")
        if ftol_streak >= ftol_streak_limit:
            stop_reason = "ftol"
            stop_status = 0
            break

    gp_final = project_gradient(g, x, bounds)
    kkt_opt = float(np.max(np.abs(gp_final))) if gp_final.size else 0.0
    if nit == 0 and kkt_opt <= float(gtol):
        stop_reason = "gtol"
        stop_status = 0
    base_info = {
        "optimizer_success": bool(stop_status == 0),
        "optimizer_status": int(stop_status),
        "optimizer_message": str(stop_reason),
        "optimizer_nit": int(nit),
        "optimizer_nfev": int(nfev[0]),
        "optimizer_njev": int(njev[0]),
        "optimizer_reason": str(stop_reason),
        "fun": float(f),
        "raw_final": x.copy(),
        "optimizer_gtol_reached": bool(kkt_opt <= float(gtol)),
        "optimizer_kkt_history": [float(v) for v in kkt_hist[-20:]],
        "optimizer_objective_history": [float(v) for v in obj_hist[-20:]],
        "failure_messages": fail_msgs[:20],
        "n_failure_messages": int(n_rejected[0]),
    }
    try:
        p, ctx, ms = problem.eval_mode(x, return_hessian=True, warm=False)
        if not ms["info"]["converged"]:
            raise RuntimeError(f"final Laplace mode did not converge: {ms['info']}")
        z = ms["z"]
        gc = ms["gc"]
        obj, g_final, meta_final = problem.objective_grad_raw(x, warm=False)
        projected = project_gradient(g_final, x, bounds)
        kkt = float(np.max(np.abs(projected))) if projected.size else 0.0
        base_info.update({
            "final_eval_ok": True,
            "objective_final": float(obj),
            "mode_converged": True,
            "mode_iterations": int(ms["info"]["iterations"]),
            "mode_max_grad": float(ms["info"]["max_grad"]) if ms["info"]["max_grad"] is not None else None,
            "mode_reason": ms["info"]["reason"],
            "mode_info": ms["info"],
            "projected_grad_inf": kkt,
            "grad_inf": float(np.max(np.abs(g_final))) if g_final.size else 0.0,
            "params": p,
            "ctx": ctx,
            "mode_z": z,
            "hessian": ms["hessian"],
            "all_finite": bool(np.isfinite(x).all() and np.isfinite(g_final).all()
                               and math.isfinite(float(obj))),
        })
    except Exception as exc:
        _record_failure(exc)
        base_info.update({
            "final_eval_ok": False,
            "final_error": str(exc),
            "objective_final": None,
            "mode_converged": False,
            "mode_iterations": None,
            "mode_max_grad": None,
            "mode_reason": "final_eval_failed",
            "mode_info": None,
            "projected_grad_inf": None,
            "grad_inf": None,
            "params": None,
            "ctx": None,
            "mode_z": None,
            "hessian": None,
            "failure_messages": fail_msgs[:20],
            "n_failure_messages": int(n_rejected[0]),
            "all_finite": False,
        })
    return base_info

def project_gradient(g, x, bounds):
    g = np.asarray(g, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    lo = np.asarray(bounds)[:, 0]
    hi = np.asarray(bounds)[:, 1]
    out = g.copy()
    at_lo = x <= lo + 1e-10
    at_hi = x >= hi - 1e-10
    # For minimization with L-BFGS projected gradient: if at lower bound and grad > 0, projected = 0;
    # if at upper bound and grad < 0, projected = 0.
    out[at_lo & (g > 0)] = 0.0
    out[at_hi & (g < 0)] = 0.0
    return out
