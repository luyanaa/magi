"""Causal orthogonal-complement slow anchor for MAGI-D D2.

The anchor models only the slow, non-stationary component of the channel-space
residual outside the d-dimensional PCA chart.  It is deliberately causal: at
frame t it may use y_t (the Oracle state estimate), but never y_{t+1}.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np

from .chart import CausalPCAChart


def orthogonal_residual_std(chart: CausalPCAChart, y_std: np.ndarray) -> np.ndarray:
    """Return y_std - P P^T y_std, the component outside the PCA chart."""
    arr = np.asarray(y_std, dtype=np.float64)
    x = chart.project_std(arr)
    return arr - chart.inverse_standard(x)


class CausalOrthogonalAnchor:
    """Per-channel causal Huber/EWMA slow anchor on the PCA orthogonal complement.

    The timescale tau and clip kappa are selected on calibration data by one-step
    predictive MSE (predict z_t from the previous slow state), which prevents the
    degenerate tau -> 0 solution that would simply copy the current observation.
    """

    def __init__(
        self,
        tau_grid: Sequence[float] = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0),
        kappa_grid: Sequence[float] = (1.0, 1.5, 2.0),
        std_floor: float = 1e-6,
        phi_clip: float = 0.995,
    ):
        self.tau_grid = tuple(float(t) for t in tau_grid)
        self.kappa_grid = tuple(float(k) for k in kappa_grid)
        self.std_floor = float(std_floor)
        self.phi_clip = float(phi_clip)

        self.dt_: Optional[float] = None
        self.tau_: Optional[float] = None
        self.kappa_: Optional[float] = None
        self.alpha_: Optional[float] = None
        self.thr_: Optional[np.ndarray] = None
        self.mu_: Optional[np.ndarray] = None
        self.phi_: Optional[np.ndarray] = None
        self.innov_std_: Optional[np.ndarray] = None
        self.orthogonal_variance_ratio_: Optional[np.ndarray] = None
        self.one_step_mse_: Optional[float] = None

    def _filter(
        self,
        z: np.ndarray,
        alpha: float,
        thr: np.ndarray,
        o0: Optional[np.ndarray] = None,
        collect: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        T, C = z.shape
        out = np.empty((T, C), dtype=np.float64) if collect else np.empty((0, C), dtype=np.float64)
        if T == 0:
            state = np.zeros(C, dtype=np.float64) if o0 is None else np.asarray(o0, dtype=np.float64).copy()
            return out, state
        state = z[0].copy() if o0 is None else np.asarray(o0, dtype=np.float64).copy()
        if o0 is None:
            # Mirror CausalHuberDecomposer: first frame initializes the anchor.
            if collect:
                out[0] = state.copy()
            start = 1
        else:
            state = state + alpha * np.clip(z[0] - state, -thr, thr)
            if collect:
                out[0] = state.copy()
            start = 1
        for t in range(start, T):
            state = state + alpha * np.clip(z[t] - state, -thr, thr)
            if collect:
                out[t] = state
        return out, state

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
    ) -> "CausalOrthogonalAnchor":
        self.dt_ = float(dt)
        z_fit = orthogonal_residual_std(chart, y_std_fit)
        z_cal = orthogonal_residual_std(chart, y_std_cal)
        med = np.median(z_fit, axis=0)
        mad = np.median(np.abs(z_fit - med[None, :]), axis=0)
        sigma = np.maximum(1.4826 * mad, self.std_floor)
        self.thr_ = 1.5 * sigma
        self.mu_ = np.mean(z_fit, axis=0)

        best_mse = float("inf")
        best = None
        # Evaluate one-step prediction on cal: predict z_cal[t] from o_{t-1}.
        for tau in self.tau_grid:
            alpha = 1.0 - float(np.exp(-float(dt) / max(float(tau), 1e-9)))
            for kappa in self.kappa_grid:
                thr = float(kappa) * sigma
                # Warm the state through fit; score only on cal.
                _, state = self._filter(z_fit, alpha, thr, collect=False)
                if z_cal.size == 0:
                    pred_err = z_fit[1:] - z_fit[:-1]
                else:
                    preds = np.empty_like(z_cal)
                    state_prev = state.copy()
                    for t in range(z_cal.shape[0]):
                        preds[t] = state_prev
                        state_prev = state_prev + alpha * np.clip(z_cal[t] - state_prev, -thr, thr)
                    pred_err = z_cal - preds
                # Normalize per channel by fit variance so high-variance channels do not dominate.
                scale = np.maximum(np.var(z_fit, axis=0), self.std_floor)
                mse = float(np.mean((pred_err * pred_err) / scale[None, :]))
                if mse < best_mse:
                    best_mse = mse
                    best = (float(tau), float(kappa), alpha, thr.copy())
        if best is None:
            raise RuntimeError("CausalOrthogonalAnchor could not select a timescale")
        self.tau_, self.kappa_, self.alpha_, self.thr_ = best
        self.one_step_mse_ = float(best_mse)

        o_fit, _ = self.predict_sequence(z_fit)
        self.orthogonal_variance_ratio_ = np.var(o_fit, axis=0) / np.maximum(
            np.var(z_fit, axis=0), self.std_floor
        )
        # OU-style autonomous parameters from the fit-prefix anchor.
        x = o_fit - o_fit.mean(axis=0, keepdims=True)
        if x.shape[0] >= 3:
            num = np.sum(x[1:] * x[:-1], axis=0)
            den = np.sum(x[:-1] * x[:-1], axis=0) + 1e-12
            phi = np.clip(num / den, 0.0, self.phi_clip)
            err = x[1:] - phi[None, :] * x[:-1]
            innov = np.maximum(np.std(err, axis=0), self.std_floor)
        else:
            phi = np.zeros(z_fit.shape[1], dtype=np.float64)
            innov = np.maximum(np.std(x, axis=0), self.std_floor)
        self.phi_ = phi
        self.innov_std_ = innov
        return self

    def transform_sequence(
        self,
        z_perp: np.ndarray,
        o0: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the post-update anchor states o_t (used for state evolution)."""
        if self.alpha_ is None or self.thr_ is None:
            raise RuntimeError("CausalOrthogonalAnchor must be fitted before transform")
        return self._filter(z_perp, float(self.alpha_), self.thr_, o0=o0, collect=True)

    def predict_sequence(
        self,
        z_perp: np.ndarray,
        o0: Optional[np.ndarray] = None,
        alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return lagged one-step anchor predictions o_{t-1} for the mean at t.

        This is the fair Oracle state: current orthogonal noise cannot be copied
        into the current mean.  The returned second value is the post-update state
        after the last frame, suitable as the next call's ``o0``.
        """
        if self.alpha_ is None or self.thr_ is None or self.mu_ is None:
            raise RuntimeError("CausalOrthogonalAnchor must be fitted before predict")
        a = float(self.alpha_) if alpha is None else float(alpha)
        z = np.asarray(z_perp, dtype=np.float64)
        T, C = z.shape
        out = np.empty((T, C), dtype=np.float64)
        state = self.mu_.copy() if o0 is None else np.asarray(o0, dtype=np.float64).copy()
        for t in range(T):
            out[t] = state
            state = state + a * np.clip(z[t] - state, -self.thr_, self.thr_)
        return out, state

    def step(self, o_prev: np.ndarray, z_t: np.ndarray) -> np.ndarray:
        if self.alpha_ is None or self.thr_ is None:
            raise RuntimeError("CausalOrthogonalAnchor must be fitted before step")
        return np.asarray(o_prev, dtype=np.float64) + float(self.alpha_) * np.clip(
            np.asarray(z_t, dtype=np.float64) - np.asarray(o_prev, dtype=np.float64),
            -self.thr_,
            self.thr_,
        )

    def rollout(
        self,
        o0: np.ndarray,
        n_steps: int,
        rng: Optional[np.random.Generator] = None,
        persist: bool = False,
    ) -> np.ndarray:
        """Autonomous anchor rollout.

        ``persist=True`` carries the current anchor state forward (the correct
        mean forecast for a random-walk slow drift); otherwise a fitted OU
        mean-reverting forecast is used.
        """
        if self.mu_ is None or self.phi_ is None or self.innov_std_ is None:
            raise RuntimeError("CausalOrthogonalAnchor must be fitted before rollout")
        out = np.empty((int(n_steps), o0.size), dtype=np.float64)
        state = np.asarray(o0, dtype=np.float64).copy()
        for t in range(int(n_steps)):
            if not persist:
                state = self.mu_ + self.phi_ * (state - self.mu_)
            if rng is not None:
                state = state + self.innov_std_ * rng.standard_normal(state.size)
            out[t] = state
        return out

    def slow_variance_ratio_by_tau(self, z: np.ndarray) -> dict[str, float]:
        """Diagnostic: fraction of z variance captured by each anchor timescale."""
        if self.dt_ is None or self.thr_ is None:
            raise RuntimeError("CausalOrthogonalAnchor must be fitted before diagnostics")
        z = np.asarray(z, dtype=np.float64)
        var = np.maximum(np.var(z, axis=0), self.std_floor)
        out: dict[str, float] = {}
        for tau in self.tau_grid:
            alpha = 1.0 - float(np.exp(-float(self.dt_) / max(float(tau), 1e-9)))
            o, _ = self.predict_sequence(z, alpha=alpha)
            ratio = np.var(o, axis=0) / var
            out[f"tau_{tau:g}"] = float(np.mean(ratio))
        return out
