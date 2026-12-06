"""D2 whole-brain decoders: orthogonal slow anchor + coupled colored residual."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np

from .chart import CausalPCAChart
from .colored_residual import CoupledFactorResidual, FactorStateSpaceDistribution
from .dynamical_decoder import (
    StatefulCalciumDecoder,
    _fit_ar1_and_lowrank_noise,
)
from .orthogonal_anchor import CausalOrthogonalAnchor, orthogonal_residual_std
from .state import ObservationDistribution


class _D2Base:
    """Shared fit/predict plumbing for D2-A and D2-B."""

    name = "D2-base"

    def __init__(
        self,
        tau_grid: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0),
        anchor_tau_grid: Sequence[float] = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0),
        anchor_kappa_grid: Sequence[float] = (1.0, 1.5, 2.0),
        rank_grid: Sequence[int] = (4, 8, 16),
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    ):
        self.anchor = CausalOrthogonalAnchor(
            tau_grid=anchor_tau_grid,
            kappa_grid=anchor_kappa_grid,
        )
        self.stateful = StatefulCalciumDecoder(
            tau_grid=tau_grid,
            rank_grid=(0,),
            temp_grid=(1.0,),
            use_ar1_residual=False,
        )
        self.rank_grid = tuple(int(r) for r in rank_grid)
        self.temp_grid = tuple(float(t) for t in temp_grid)
        self.diag_std_: Optional[np.ndarray] = None
        self.low_rank_factor_: Optional[np.ndarray] = None
        self.ar1_phi_: Optional[np.ndarray] = None
        self.temp_: float = 1.0
        self.slow_variance_ratio_: dict[str, float] = {}
        self.orthogonal_variance_ratio_: float = 0.0

    def _anchor_sequences(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        y_std_cal: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_fit = orthogonal_residual_std(chart, y_std_fit)
        z_cal = orthogonal_residual_std(chart, y_std_cal)
        o_fit, state_fit = self.anchor.predict_sequence(z_fit)
        o_cal, state_cal = self.anchor.predict_sequence(z_cal, o0=state_fit)
        return o_fit, o_cal, state_cal

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit_macro: np.ndarray,
        y_std_cal: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal_macro: np.ndarray,
        dt: float,
    ) -> "_D2Base":
        self.anchor.fit(chart, y_std_fit, y_std_cal, dt=dt)
        o_perp_fit, o_perp_cal, _ = self._anchor_sequences(chart, y_std_fit, y_std_cal)
        y_res_fit = y_std_fit - o_perp_fit
        y_res_cal = y_std_cal - o_perp_cal

        self.stateful.fit(
            x_fit, s_fit, o_fit_macro, y_res_fit,
            x_cal, s_cal, o_cal_macro, y_res_cal,
            dt=dt,
        )
        pred_fit, _ = self.stateful.predict_mean_sequence(
            x_fit, s_fit, o_fit_macro, dt=dt, s_prev_init=s_fit[0]
        )
        pred_cal, _ = self.stateful.predict_mean_sequence(
            x_cal, s_cal, o_cal_macro, dt=dt, s_prev_init=s_cal[0]
        )
        res_fit = y_res_fit - pred_fit
        res_cal = y_res_cal - pred_cal
        self._fit_residual(res_fit, res_cal)
        ovr = self.anchor.orthogonal_variance_ratio_
        self.orthogonal_variance_ratio_ = float(
            np.mean(ovr) if ovr is not None and np.size(ovr) else 0.0
        )
        z_fit = orthogonal_residual_std(chart, y_std_fit)
        self.slow_variance_ratio_ = self.anchor.slow_variance_ratio_by_tau(z_fit)
        return self

    def _fit_residual(self, res_fit: np.ndarray, res_cal: np.ndarray) -> None:
        raise NotImplementedError

    def predict_mean_sequence(
        self,
        chart: CausalPCAChart,
        y_std_seq: np.ndarray,
        x_seq: np.ndarray,
        s_seq: np.ndarray,
        o_seq_macro: np.ndarray,
        dt: float,
        o_perp0: Optional[np.ndarray] = None,
        r0: Optional[np.ndarray] = None,
        s_prev_init: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        z_seq = orthogonal_residual_std(chart, y_std_seq)
        o_perp_seq, o_perp_last = self.anchor.predict_sequence(z_seq, o0=o_perp0)
        r_seq, r_last = self.stateful.predict_mean_sequence(
            x_seq, s_seq, o_seq_macro, dt=dt, r0=r0, s_prev_init=s_prev_init
        )
        return r_seq + o_perp_seq, (r_last, o_perp_last)

    def distribution(self, mean_seq: np.ndarray):
        raise NotImplementedError

    @property
    def tau_per_channel_(self):
        return self.stateful.tau_per_channel_

    @property
    def selected_rank(self) -> int:
        if getattr(self, "residual", None) is not None:
            return int(self.residual.rank_)
        return 0 if self.low_rank_factor_ is None else int(self.low_rank_factor_.shape[1])

    @property
    def phi_spectral_radius(self) -> float:
        if getattr(self, "residual", None) is not None:
            return float(self.residual.phi_spectral_radius_)
        return 0.0


class OrthogonalStatefulDecoder(_D2Base):
    """D2-A: o_perp slow anchor + StatefulCalcium + D1-style diagonal AR(1) noise."""

    name = "D2-A_OrthogonalStateful"

    def _fit_residual(self, res_fit: np.ndarray, res_cal: np.ndarray) -> None:
        d_std, B_t, phi, temp = _fit_ar1_and_lowrank_noise(
            res_fit,
            res_cal,
            rank_grid=self.rank_grid,
            temp_grid=self.temp_grid,
            use_ar1=True,
        )
        self.diag_std_ = d_std
        self.low_rank_factor_ = B_t
        self.ar1_phi_ = phi
        self.temp_ = float(temp)

    def distribution(self, mean_seq: np.ndarray) -> ObservationDistribution:
        if self.diag_std_ is None:
            raise RuntimeError("D2-A decoder must be fitted before distribution")
        return ObservationDistribution(
            mean=np.asarray(mean_seq, dtype=np.float64),
            diag_std=self.diag_std_,
            low_rank_factor=self.low_rank_factor_,
            ar1_phi=self.ar1_phi_,
        )


class OrthogonalCoupledDecoder(_D2Base):
    """D2-B: o_perp slow anchor + StatefulCalcium + spatially coupled factor noise."""

    name = "D2-B_OrthogonalCoupled"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual = CoupledFactorResidual(
            rank_grid=self.rank_grid,
            temp_grid=self.temp_grid,
        )

    def _fit_residual(self, res_fit: np.ndarray, res_cal: np.ndarray) -> None:
        self.residual.fit(res_fit, res_cal)

    def distribution(self, mean_seq: np.ndarray) -> FactorStateSpaceDistribution:
        return self.residual.distribution(mean_seq)


class CoupledNoAnchorDecoder(_D2Base):
    """D2-B-noanchor ablation: coupled factor residual without the slow anchor."""

    name = "D2-B-noanchor"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual = CoupledFactorResidual(
            rank_grid=self.rank_grid,
            temp_grid=self.temp_grid,
        )

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit_macro: np.ndarray,
        y_std_cal: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal_macro: np.ndarray,
        dt: float,
    ) -> "CoupledNoAnchorDecoder":
        self.stateful.fit(
            x_fit, s_fit, o_fit_macro, y_std_fit,
            x_cal, s_cal, o_cal_macro, y_std_cal,
            dt=dt,
        )
        pred_fit, _ = self.stateful.predict_mean_sequence(
            x_fit, s_fit, o_fit_macro, dt=dt, s_prev_init=s_fit[0]
        )
        pred_cal, _ = self.stateful.predict_mean_sequence(
            x_cal, s_cal, o_cal_macro, dt=dt, s_prev_init=s_cal[0]
        )
        self.residual.fit(y_std_fit - pred_fit, y_std_cal - pred_cal)
        self.orthogonal_variance_ratio_ = 0.0
        self.slow_variance_ratio_ = {}
        return self

    def predict_mean_sequence(
        self,
        chart: CausalPCAChart,
        y_std_seq: np.ndarray,
        x_seq: np.ndarray,
        s_seq: np.ndarray,
        o_seq_macro: np.ndarray,
        dt: float,
        o_perp0: Optional[np.ndarray] = None,
        r0: Optional[np.ndarray] = None,
        s_prev_init: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        r_seq, r_last = self.stateful.predict_mean_sequence(
            x_seq, s_seq, o_seq_macro, dt=dt, r0=r0, s_prev_init=s_prev_init
        )
        return r_seq, (r_last, np.zeros_like(r_last))

    def distribution(self, mean_seq: np.ndarray) -> FactorStateSpaceDistribution:
        return self.residual.distribution(mean_seq)
