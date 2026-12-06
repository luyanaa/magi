"""Minimal deterministic slow-fast macro dynamics and equivariant stimulus kernel."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np


def _fit_var2_ridge(
    z_seq: np.ndarray,
    step_frames: int,
    eta: float,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form ridge VAR(2) at physical lag H = step_frames: z_{t+H} = A1 z_t + A2 z_{t-H} + b."""
    T, d = z_seq.shape
    lo = step_frames if start_idx is None else max(int(start_idx), step_frames)
    hi = (T - step_frames) if end_idx is None else min(int(end_idx), T - step_frames)
    if hi <= lo:
        raise ValueError("insufficient samples to fit VAR(2)")
    idx = np.arange(lo, hi, dtype=np.int64)
    z_curr = z_seq[idx]
    z_prev = z_seq[idx - step_frames]
    z_next = z_seq[idx + step_frames]
    X = np.concatenate([z_curr, z_prev, np.ones((idx.size, 1), dtype=np.float64)], axis=1)
    p = X.shape[1]
    reg = np.eye(p, dtype=np.float64) * float(eta)
    reg[-1, -1] = 0.0  # do not shrink intercept
    XtX = X.T @ X + reg
    XtY = X.T @ z_next
    W = np.linalg.solve(XtX, XtY)  # (2d+1, d)
    A1 = W[:d, :].T
    A2 = W[d : 2 * d, :].T
    b = W[-1, :]
    return A1, A2, b


def _roll_var2(
    A1: np.ndarray,
    A2: np.ndarray,
    b: np.ndarray,
    z0: np.ndarray,
    z_prev: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Open-loop VAR(2) rollout for n_steps >= 1."""
    d = z0.shape[0]
    out = np.empty((n_steps, d), dtype=np.float64)
    curr = np.asarray(z0, dtype=np.float64).copy()
    prev = np.asarray(z_prev, dtype=np.float64).copy()
    for step in range(n_steps):
        nxt = A1 @ curr + A2 @ prev + b
        out[step] = nxt
        prev = curr
        curr = nxt
    return out


class SlowFastLinearMacro:
    """Dual-branch deterministic VAR(2) macro backbone (Raw + Huber-Fast) from Stage IV C17."""

    def __init__(
        self,
        step_frames: int,
        eta_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
        alpha_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ):
        self.step_frames = int(step_frames)
        self.eta_grid = tuple(float(e) for e in eta_grid)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.raw_params_: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.fast_params_: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.eta_raw_: Optional[float] = None
        self.eta_fast_: Optional[float] = None
        self.alpha_blend_: float = 0.5

    def fit(
        self,
        x_full: np.ndarray,
        s_full: np.ndarray,
        o_full: np.ndarray,
        fit_end: int,
        cal_end: int,
        eval_steps: Sequence[int] = (4, 5, 6),
    ) -> "SlowFastLinearMacro":
        """Fit VAR(2) branches strictly on [0, fit_end) and select eta + alpha on [fit_end, cal_end)."""
        H = self.step_frames
        n_roll = max(eval_steps)
        step_idx = np.asarray([k - 1 for k in eval_steps], dtype=np.int64)
        cal_origins = np.arange(max(fit_end, H), cal_end - n_roll * H, H, dtype=np.int64)
        if cal_origins.size == 0:
            cal_origins = np.arange(max(fit_end, H), max(fit_end + 1, cal_end - n_roll * H), dtype=np.int64)

        best_raw_err = float("inf")
        best_fast_err = float("inf")
        best_raw = None
        best_fast = None

        for eta in self.eta_grid:
            raw_p = _fit_var2_ridge(x_full, H, eta, start_idx=H, end_idx=fit_end)
            fast_p = _fit_var2_ridge(s_full, H, eta, start_idx=H, end_idx=fit_end)
            if cal_origins.size > 0:
                err_r = 0.0
                err_f = 0.0
                for u in cal_origins:
                    pred_r = _roll_var2(*raw_p, x_full[u], x_full[u - H], n_roll)[step_idx]
                    pred_s = _roll_var2(*fast_p, s_full[u], s_full[u - H], n_roll)[step_idx]
                    pred_h = pred_s + o_full[u][None, :]
                    tgt = x_full[u + np.asarray(eval_steps) * H]
                    err_r += float(np.mean((pred_r - tgt) ** 2))
                    err_f += float(np.mean((pred_h - tgt) ** 2))
                err_r /= float(cal_origins.size)
                err_f /= float(cal_origins.size)
            else:
                err_r = err_f = 0.0
            if err_r < best_raw_err:
                best_raw_err = err_r
                best_raw = (eta, raw_p)
            if err_f < best_fast_err:
                best_fast_err = err_f
                best_fast = (eta, fast_p)

        self.eta_raw_, self.raw_params_ = best_raw  # type: ignore[misc]
        self.eta_fast_, self.fast_params_ = best_fast  # type: ignore[misc]

        if cal_origins.size > 0:
            raw_preds = []
            fast_preds = []
            tgts = []
            for u in cal_origins:
                raw_preds.append(_roll_var2(*self.raw_params_, x_full[u], x_full[u - H], n_roll)[step_idx])
                fast_preds.append(
                    _roll_var2(*self.fast_params_, s_full[u], s_full[u - H], n_roll)[step_idx]
                    + o_full[u][None, :]
                )
                tgts.append(x_full[u + np.asarray(eval_steps) * H])
            R = np.stack(raw_preds, axis=0)
            F = np.stack(fast_preds, axis=0)
            Y = np.stack(tgts, axis=0)
            best_a = 0.5
            best_a_err = float("inf")
            for a in self.alpha_grid:
                err = float(np.mean(((1.0 - a) * R + a * F - Y) ** 2))
                if err < best_a_err:
                    best_a_err = err
                    best_a = a
            self.alpha_blend_ = float(best_a)
        return self

    def rollout_autonomous(
        self,
        x0: np.ndarray,
        x_prev: np.ndarray,
        s0: np.ndarray,
        s_prev: np.ndarray,
        o0: np.ndarray,
        n_steps: int,
        alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Autonomous open-loop rollout (zero future observations)."""
        if self.raw_params_ is None or self.fast_params_ is None:
            raise RuntimeError("SlowFastLinearMacro must be fitted before rollout")
        a = self.alpha_blend_ if alpha is None else float(alpha)
        x_raw = _roll_var2(*self.raw_params_, x0, x_prev, n_steps)
        s_hat = _roll_var2(*self.fast_params_, s0, s_prev, n_steps)
        o_hat = np.repeat(o0[None, :], n_steps, axis=0)
        x_blend = (1.0 - a) * x_raw + a * (s_hat + o_hat)
        # Reconcile blended macro fast component around frozen anchor o0
        s_blend = x_blend - o_hat
        return x_blend, s_blend, o_hat


class EquivariantTargetOptoKernel:
    """O(d)-equivariant isotropic target-lag kernel with explicit target/origin separation.

    Reflects C21b + C23 SVD audit: under pre-event anchors u = s - 1, origin_lag columns
    lie in the exact nullspace of the design; only target_lag bins are identifiable and
    reference trace normalization must preserve the intended effective penalty scaling.
    """

    def __init__(
        self,
        n_bins: int = 6,
        lam_grid: Sequence[float] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
        include_origin_lags: bool = False,
    ):
        self.n_bins = int(n_bins)
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.include_origin_lags = bool(include_origin_lags)
        self.theta_: Optional[np.ndarray] = None
        self.lam_: Optional[float] = None

    def fit(self, phi_target: np.ndarray, residuals: np.ndarray, lam: float = 0.1) -> "EquivariantTargetOptoKernel":
        """Fit isotropic scalar kernel weights from (N, d, B) design tensor to (N, d) residuals."""
        N, d, B = phi_target.shape
        X = phi_target.reshape(N * d, B)
        y = residuals.reshape(N * d)
        G = (X.T @ X) / float(max(N * d, 1))
        r = (X.T @ y) / float(max(N * d, 1))
        rank_ref = max(float(B), 1.0)
        alpha = float(lam) * float(np.trace(G)) / rank_ref
        self.theta_ = np.linalg.solve(G + np.eye(B, dtype=np.float64) * max(alpha, 1e-12), r)
        self.lam_ = float(lam)
        return self

    def predict(self, phi_target: np.ndarray) -> np.ndarray:
        if self.theta_ is None:
            raise RuntimeError("EquivariantTargetOptoKernel must be fitted before predict")
        return np.einsum("ndb,b->nd", phi_target, self.theta_)
