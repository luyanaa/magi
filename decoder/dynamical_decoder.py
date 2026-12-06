"""Whole-brain generative decoders for MAGI-D (D1–D2 family).

All decoders operate in fit-standardized channel coordinates (compatible with
CausalPCAChart.destandardize for raw calcium units) and obey strict causal fit/cal
separation: weights are fit on `fit_slice` only; regularization, temperature,
rank, and reporter time constants are selected on `cal_slice`.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np

from .chart import CausalPCAChart
from .state import ObservationDistribution, RealizationState


def _macro_feature_matrix(s: np.ndarray, s_prev: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Construct macro design matrix [s_t, s_{t-1}, o_t, 1] of shape (T, 3d+1)."""
    T = s.shape[0]
    return np.concatenate([s, s_prev, o, np.ones((T, 1), dtype=np.float64)], axis=1)


def _solve_ridge_multioutput(F: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    """Solve ridge regression (F^T F + alpha I_no_bias) W = F^T Y; returns (P, C)."""
    P = F.shape[1]
    reg = np.eye(P, dtype=np.float64) * float(alpha)
    reg[-1, -1] = 0.0
    FtF = F.T @ F + reg
    FtY = F.T @ Y
    return np.linalg.solve(FtF, FtY)


def _fit_ar1_and_lowrank_noise(
    res_fit: np.ndarray,
    res_cal: np.ndarray,
    rank_grid: Sequence[int] = (0, 4, 8, 16),
    temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    use_ar1: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], float]:
    """Fit AR(1) residual filter and low-rank spatial innovation cov on fit, calibrate on cal."""
    T_fit, C = res_fit.shape
    if use_ar1 and T_fit >= 4:
        num = np.sum(res_fit[1:] * res_fit[:-1], axis=0)
        den = np.sum(res_fit[:-1] * res_fit[:-1], axis=0) + 1e-8
        ar1_phi = np.clip(num / den, 0.0, 0.98)
        stat_scale = np.sqrt(np.maximum(1.0 - ar1_phi * ar1_phi, 1e-4))
        innov_fit = np.vstack([res_fit[:1] * stat_scale[None, :], res_fit[1:] - ar1_phi[None, :] * res_fit[:-1]])
    else:
        ar1_phi = None
        innov_fit = res_fit

    cov_fit = (innov_fit.T @ innov_fit) / float(max(innov_fit.shape[0], 1))
    cov_fit = 0.5 * (cov_fit + cov_fit.T)
    evals, evecs = np.linalg.eigh(cov_fit)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    diag_full = np.maximum(np.diag(cov_fit), 1e-4)

    best_nll = float("inf")
    best_cfg: Optional[Tuple[np.ndarray, Optional[np.ndarray], float]] = None

    for r in rank_grid:
        r_eff = min(int(r), C - 1) if C > 1 else 0
        if r_eff > 0:
            # Factor covariance cov ~ B B^T + diag(d_var); keep residual diagonal >= 1e-4
            lr_evals = np.maximum(evals[:r_eff] - np.median(evals[r_eff:]) if r_eff < C else evals[:r_eff], 0.0)
            B0 = evecs[:, :r_eff] * np.sqrt(lr_evals)[None, :]
            lr_diag = np.sum(B0 * B0, axis=1)
            d_var0 = np.maximum(diag_full - lr_diag, 1e-4)
        else:
            B0 = None
            d_var0 = diag_full

        for temp in temp_grid:
            d_std = np.sqrt(d_var0 * float(temp))
            B_t = None if B0 is None else B0 * np.sqrt(float(temp))
            dist = ObservationDistribution(
                mean=np.zeros_like(res_cal),
                diag_std=d_std,
                low_rank_factor=B_t,
                ar1_phi=ar1_phi,
            )
            nll = float(-np.mean(dist.log_prob_sequence(res_cal, mean_seq=np.zeros_like(res_cal))))
            if nll < best_nll:
                best_nll = nll
                best_cfg = (d_std, B_t, float(temp))

    assert best_cfg is not None
    return best_cfg[0], best_cfg[1], ar1_phi, best_cfg[2]


class PCAInverseDecoder:
    """D1-A: Frozen PCA inverse reconstruction from macro state x_t."""

    name = "D1-A_PCAInverse"

    def __init__(self, chart: CausalPCAChart):
        self.chart = chart
        self.diag_std_: Optional[np.ndarray] = None

    def fit(
        self,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_fit: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
    ) -> "PCAInverseDecoder":
        pred_fit = self.chart.inverse_standard(x_fit)
        self.diag_std_ = np.maximum(np.std(y_std_fit - pred_fit, axis=0), 1e-3)
        return self

    def predict_mean_sequence(
        self,
        x_seq: np.ndarray,
        s_seq: np.ndarray,
        o_seq: np.ndarray,
        dt: float,
        r0: Optional[np.ndarray] = None,
        s_prev_init: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        mean = self.chart.inverse_standard(x_seq)
        return mean, mean[-1].copy()

    def distribution(self, mean_seq: np.ndarray) -> ObservationDistribution:
        assert self.diag_std_ is not None
        return ObservationDistribution(mean=mean_seq, diag_std=self.diag_std_)


class RidgeLinearDecoder:
    """D1-B: Closed-form ridge linear readout from [s_t, s_{t-1}, o_t, 1] -> y_std_t."""

    name = "D1-B_RidgeLinear"

    def __init__(self, alpha_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0)):
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.W_: Optional[np.ndarray] = None
        self.alpha_: Optional[float] = None
        self.diag_std_: Optional[np.ndarray] = None

    def _fit_weights(
        self,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_fit: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        y_std_cal: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        s_prev_fit = np.vstack([s_fit[:1], s_fit[:-1]])
        s_prev_cal = np.vstack([s_cal[:1], s_cal[:-1]])
        F_fit = _macro_feature_matrix(s_fit, s_prev_fit, o_fit)
        F_cal = _macro_feature_matrix(s_cal, s_prev_cal, o_cal)

        best_mse = float("inf")
        best_W = None
        best_alpha = self.alpha_grid[0]
        for a in self.alpha_grid:
            W = _solve_ridge_multioutput(F_fit, y_std_fit, a)
            mse = float(np.mean((F_cal @ W - y_std_cal) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_W = W
                best_alpha = a
        assert best_W is not None
        self.W_ = best_W
        self.alpha_ = float(best_alpha)
        return F_fit @ best_W, F_cal @ best_W

    def fit(
        self,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_fit: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
    ) -> "RidgeLinearDecoder":
        pred_fit, _ = self._fit_weights(s_fit, o_fit, y_std_fit, s_cal, o_cal, y_std_cal)
        self.diag_std_ = np.maximum(np.std(y_std_fit - pred_fit, axis=0), 1e-3)
        return self

    def predict_mean_sequence(
        self,
        x_seq: np.ndarray,
        s_seq: np.ndarray,
        o_seq: np.ndarray,
        dt: float,
        r0: Optional[np.ndarray] = None,
        s_prev_init: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.W_ is not None
        first_prev = s_seq[:1] if s_prev_init is None else np.asarray(s_prev_init, dtype=np.float64)[None, :]
        s_prev = np.vstack([first_prev, s_seq[:-1]])
        F = _macro_feature_matrix(s_seq, s_prev, o_seq)
        mean = F @ self.W_
        return mean, mean[-1].copy()

    def distribution(self, mean_seq: np.ndarray) -> ObservationDistribution:
        assert self.diag_std_ is not None
        return ObservationDistribution(mean=mean_seq, diag_std=self.diag_std_)


class IndependentGaussianDecoder(RidgeLinearDecoder):
    """D1-C: Ridge linear mean + calibrated per-channel independent Gaussian noise."""

    name = "D1-C_IndepGaussian"

    def __init__(
        self,
        alpha_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    ):
        super().__init__(alpha_grid=alpha_grid)
        self.temp_grid = tuple(float(t) for t in temp_grid)
        self.temp_: float = 1.0

    def fit(
        self,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_fit: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
    ) -> "IndependentGaussianDecoder":
        pred_fit, pred_cal = self._fit_weights(s_fit, o_fit, y_std_fit, s_cal, o_cal, y_std_cal)
        res_fit = y_std_fit - pred_fit
        res_cal = y_std_cal - pred_cal
        d_std, _, _, temp = _fit_ar1_and_lowrank_noise(
            res_fit, res_cal, rank_grid=(0,), temp_grid=self.temp_grid, use_ar1=False
        )
        self.diag_std_ = d_std
        self.temp_ = temp
        return self


class LowRankColoredDecoder(RidgeLinearDecoder):
    """D1-D: Ridge linear mean + AR(1) temporal filter + low-rank spatial covariance."""

    name = "D1-D_LowRankColored"

    def __init__(
        self,
        alpha_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
        rank_grid: Sequence[int] = (0, 4, 8, 16),
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    ):
        super().__init__(alpha_grid=alpha_grid)
        self.rank_grid = tuple(int(r) for r in rank_grid)
        self.temp_grid = tuple(float(t) for t in temp_grid)
        self.low_rank_factor_: Optional[np.ndarray] = None
        self.ar1_phi_: Optional[np.ndarray] = None
        self.temp_: float = 1.0

    def fit(
        self,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_fit: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
    ) -> "LowRankColoredDecoder":
        pred_fit, pred_cal = self._fit_weights(s_fit, o_fit, y_std_fit, s_cal, o_cal, y_std_cal)
        res_fit = y_std_fit - pred_fit
        res_cal = y_std_cal - pred_cal
        d_std, B_t, phi, temp = _fit_ar1_and_lowrank_noise(
            res_fit, res_cal, rank_grid=self.rank_grid, temp_grid=self.temp_grid, use_ar1=True
        )
        self.diag_std_ = d_std
        self.low_rank_factor_ = B_t
        self.ar1_phi_ = phi
        self.temp_ = temp
        return self

    def distribution(self, mean_seq: np.ndarray) -> ObservationDistribution:
        assert self.diag_std_ is not None
        return ObservationDistribution(
            mean=mean_seq,
            diag_std=self.diag_std_,
            low_rank_factor=self.low_rank_factor_,
            ar1_phi=self.ar1_phi_,
        )


def _filter_features_first_order(F: np.ndarray, decay: float, r0: Optional[np.ndarray] = None) -> np.ndarray:
    """Causal 1st-order reporter low-pass: r[t] = decay * r[t-1] + (1 - decay) * F[t]."""
    if decay <= 0.0:
        return F.copy()
    T, P = F.shape
    out = np.empty((T, P), dtype=np.float64)
    state = F[0].copy() if r0 is None else np.asarray(r0, dtype=np.float64).copy()
    out[0] = decay * state + (1.0 - decay) * F[0] if r0 is not None else F[0].copy()
    one_minus = 1.0 - decay
    for t in range(1, T):
        out[t] = decay * out[t - 1] + one_minus * F[t]
    return out


class StatefulCalciumDecoder:
    """D1-E: Conditional Dynamical Decoder with explicit GCaMP reporter state r_t.

    Reporter state update:
        a_t = W [s_t, s_{t-1}, o_t, 1]
        r_t = decay * r_{t-1} + (1 - decay) * a_t,   decay_c = exp(-dt / tau_c)
        y_t ~ N(r_t, Sigma_innov) (+ optional AR(1) innovation residual)

    Passing macro basis F_t through the same linear 1st-order causal filter allows
    exact closed-form fit on fit_slice and exact per-channel (tau_c, alpha_c) selection
    on cal_slice with zero lookahead leakage.
    """

    name = "D1-E_StatefulCalcium"

    def __init__(
        self,
        tau_grid: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0),
        alpha_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
        rank_grid: Sequence[int] = (0, 4, 8, 16),
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
        use_ar1_residual: bool = True,
    ):
        self.tau_grid = tuple(float(t) for t in tau_grid)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.rank_grid = tuple(int(r) for r in rank_grid)
        self.temp_grid = tuple(float(t) for t in temp_grid)
        self.use_ar1_residual = bool(use_ar1_residual)

        self.W_: Optional[np.ndarray] = None  # (P, C)
        self.tau_per_channel_: Optional[np.ndarray] = None  # (C,)
        self.decay_per_channel_: Optional[np.ndarray] = None  # (C,)
        self.diag_std_: Optional[np.ndarray] = None
        self.low_rank_factor_: Optional[np.ndarray] = None
        self.ar1_phi_: Optional[np.ndarray] = None
        self.temp_: float = 1.0

    def fit(
        self,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_fit: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
    ) -> "StatefulCalciumDecoder":
        T_fit, C = y_std_fit.shape
        s_prev_fit = np.vstack([s_fit[:1], s_fit[:-1]])
        s_prev_cal = np.vstack([s_cal[:1], s_cal[:-1]])
        F_fit = _macro_feature_matrix(s_fit, s_prev_fit, o_fit)
        F_cal = _macro_feature_matrix(s_cal, s_prev_cal, o_cal)
        P = F_fit.shape[1]

        best_mse_c = np.full(C, float("inf"), dtype=np.float64)
        best_W = np.zeros((P, C), dtype=np.float64)
        best_tau = np.zeros(C, dtype=np.float64)
        best_pred_fit = np.zeros_like(y_std_fit)
        best_pred_cal = np.zeros_like(y_std_cal)

        for tau in self.tau_grid:
            decay = 0.0 if tau <= 0.0 else float(np.exp(-float(dt) / tau))
            rF_fit = _filter_features_first_order(F_fit, decay)
            # Initialize cal filter causally from end of fit filter state
            rF_cal = _filter_features_first_order(F_cal, decay, r0=rF_fit[-1])
            for alpha in self.alpha_grid:
                W = _solve_ridge_multioutput(rF_fit, y_std_fit, alpha)
                pred_cal = rF_cal @ W
                mse_c = np.mean((pred_cal - y_std_cal) ** 2, axis=0)
                improved = mse_c < best_mse_c
                if np.any(improved):
                    pred_fit = rF_fit @ W
                    best_mse_c[improved] = mse_c[improved]
                    best_W[:, improved] = W[:, improved]
                    best_tau[improved] = tau
                    best_pred_fit[:, improved] = pred_fit[:, improved]
                    best_pred_cal[:, improved] = pred_cal[:, improved]

        self.W_ = best_W
        self.tau_per_channel_ = best_tau
        self.decay_per_channel_ = np.where(
            best_tau > 0.0, np.exp(-float(dt) / np.maximum(best_tau, 1e-6)), 0.0
        )
        res_fit = y_std_fit - best_pred_fit
        res_cal = y_std_cal - best_pred_cal
        d_std, B_t, phi, temp = _fit_ar1_and_lowrank_noise(
            res_fit,
            res_cal,
            rank_grid=self.rank_grid,
            temp_grid=self.temp_grid,
            use_ar1=self.use_ar1_residual,
        )
        self.diag_std_ = d_std
        self.low_rank_factor_ = B_t
        self.ar1_phi_ = phi
        self.temp_ = temp
        return self

    def step(self, state: RealizationState, dt: float) -> Tuple[RealizationState, ObservationDistribution]:
        """Advance explicit reporter state r_t one step from RealizationState (s, s_prev, o)."""
        assert self.W_ is not None and self.tau_per_channel_ is not None and self.diag_std_ is not None
        F = np.concatenate([state.s, state.s_prev, state.o, np.ones(1, dtype=np.float64)])
        drive = F @ self.W_  # (C,)
        decay = np.where(
            self.tau_per_channel_ > 0.0,
            np.exp(-float(dt) / np.maximum(self.tau_per_channel_, 1e-6)),
            0.0,
        )
        r_prev = drive if state.r is None else state.r
        r_next = decay * r_prev + (1.0 - decay) * drive
        next_state = state.copy()
        next_state.r = r_next
        dist = ObservationDistribution(
            mean=r_next,
            diag_std=self.diag_std_,
            low_rank_factor=self.low_rank_factor_,
            ar1_phi=self.ar1_phi_,
        )
        return next_state, dist

    def predict_mean_sequence(
        self,
        x_seq: np.ndarray,
        s_seq: np.ndarray,
        o_seq: np.ndarray,
        dt: float,
        r0: Optional[np.ndarray] = None,
        s_prev_init: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run explicit causal reporter dynamics over a macro trajectory; returns (mean_seq, r_last)."""
        assert self.W_ is not None and self.tau_per_channel_ is not None
        first_prev = s_seq[:1] if s_prev_init is None else np.asarray(s_prev_init, dtype=np.float64)[None, :]
        s_prev = np.vstack([first_prev, s_seq[:-1]])
        F = _macro_feature_matrix(s_seq, s_prev, o_seq)
        drives = F @ self.W_  # (T, C)
        decay = np.where(
            self.tau_per_channel_ > 0.0,
            np.exp(-float(dt) / np.maximum(self.tau_per_channel_, 1e-6)),
            0.0,
        )
        T, C = drives.shape
        out = np.empty((T, C), dtype=np.float64)
        if r0 is None:
            out[0] = drives[0]
        else:
            out[0] = decay * np.asarray(r0, dtype=np.float64) + (1.0 - decay) * drives[0]
        one_minus = 1.0 - decay
        for t in range(1, T):
            out[t] = decay * out[t - 1] + one_minus * drives[t]
        return out, out[-1].copy()

    def distribution(self, mean_seq: np.ndarray) -> ObservationDistribution:
        assert self.diag_std_ is not None
        return ObservationDistribution(
            mean=mean_seq,
            diag_std=self.diag_std_,
            low_rank_factor=self.low_rank_factor_,
            ar1_phi=self.ar1_phi_,
        )
