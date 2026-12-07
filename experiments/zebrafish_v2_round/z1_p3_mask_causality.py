"""Z1-P3: replay delivered raw ROI packets through isolated preprocessing states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import z1_p_preprocessing_causality as z1p, z1_x_budget_and_sync as zx
from decoder.zebrafish_observation_filter import update_latent_blocks


@dataclass(frozen=True)
class MaskCausalReplay:
    receiver_mean: np.ndarray
    receiver_covariance: np.ndarray
    reference_mean: np.ndarray
    commands: np.ndarray
    receiver_observations: np.ndarray  # command order; NaN at undelivered frames
    switch_rate: float


@dataclass
class _ROIReader:
    raw: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    baseline: np.ndarray | None
    weight: float

    def read(self, frame: int, channels: np.ndarray | slice) -> np.ndarray:
        y = self.raw[frame, channels]
        if self.baseline is not None:
            y = np.asarray(y, dtype=np.float64)
            b = self.weight * y + (1.0 - self.weight) * self.baseline[channels]
            self.baseline[channels] = b
            y = z1p._relative_fluorescence(y, b)
        return (y - self.center[channels]) / self.scale[channels]


class MaskCausalROIRecovery:
    """Calibrate on dense ROI history, then replay independent sparse receive windows.

    No eval data enters calibration. Each window starts both branches from the
    last calibration baseline and a stationary OU prior. A missing ROI holds its
    baseline; re-observation applies exactly one EWMA update at the volume cadence.
    """

    def __init__(
        self, raw_calibration: np.ndarray, arm: str, *, rank: int = z1p.RANK,
        slow_rank: int = z1p.SLOW_RANK, dt_s: float = z1p.DT_S, seed: int = z1p.SEED,
    ):
        if arm == "causal_ewma":
            raw = np.asarray(raw_calibration, dtype=np.float64)
            baseline = z1p._causal_ewma_baseline(raw, dt_s, z1p.EWMA_TAU_S)
            train = z1p._relative_fluorescence(raw, baseline)
            self._baseline = baseline[-1].copy()
            self._weight = z1p._ewma_weight(dt_s, z1p.EWMA_TAU_S)
        elif arm == "raw_slow_drift":
            train = raw_calibration
            self._baseline = None
            self._weight = 0.0
        else:
            raise ValueError(f"Unknown Z1-P3 arm: {arm}")

        fit = z1p.fit_arm_chart_and_ou(train, arm, len(train), rank=rank, slow_rank=slow_rank, dt_s=dt_s, seed=seed)
        self._center, self._scale = fit["center"], fit["scale"]
        model = fit["model"]
        self._loading = fit["V"]
        self._decay = model.transition.diagonal()
        self._stationary = model.stationary
        noise = fit["noise"]
        self._inv_noise = 1.0 / noise

        dense = z1p._projection(self._loading, noise, np.ones(len(noise), dtype=bool))
        self._dense_readout = dense.inverse_sd[:, None] * dense.orthogonal
        self._dense_loading = dense.loading
        self._dense_noise = np.ones(len(self._decay))
        self._dense_available = np.ones(len(self._decay), dtype=bool)
        self._design = z1p.RecoveryDesign(
            self._decay, model.innovation, self._loading * dense.inverse_sd[:, None], np.eye(len(self._decay)),
        )

    def _reader(self, raw: np.ndarray) -> _ROIReader:
        baseline = self._baseline.copy() if self._baseline is not None else None
        return _ROIReader(raw, self._center, self._scale, baseline, self._weight)

    def _restore_belief(self, reader: _ROIReader, prefix: int, gap: int) -> tuple[np.ndarray, np.ndarray]:
        mean, cov = np.zeros(len(self._decay)), self._stationary
        for t in range(prefix - gap):
            y = reader.read(t, slice(None)) @ self._dense_readout
            mean, cov, _, _ = update_latent_blocks(
                self._decay * mean, self._design.scale * cov + self._design.noise,
                [(self._dense_loading, y, self._dense_noise, self._dense_available)],
            )
        if gap:
            decay = self._decay**gap
            scale = decay[:, None] * decay
            mean = decay * mean
            cov = scale * cov + (1.0 - scale) * self._stationary
        return mean, cov

    def replay(
        self, raw_receiver: np.ndarray, raw_reference: np.ndarray, plan: np.ndarray, *, gap: int,
        arrivals: np.ndarray | None = None, advance_on_ack: bool = False,
    ) -> MaskCausalReplay:
        """Replay one (time, ROI) window, with recovery aligned to its final len(plan) frames.

        The receiver reads only the dense prefix before the gap and delivered
        command rows during recovery. The reference reads a separate clean stream
        with no gap or misses, on the same commands. Scoring truth is not an input.
        """
        if raw_receiver.shape != raw_reference.shape or raw_receiver.shape[1:] != self._center.shape:
            raise ValueError("Receiver and reference must share the calibrated (time, ROI) layout")
        frames, budget = plan.shape
        prefix = len(raw_receiver) - frames
        if not 0 <= gap <= prefix:
            raise ValueError("Gap must fit between the start of the window and recovery")
        if arrivals is not None and arrivals.shape != (frames,):
            raise ValueError("Arrivals must follow the recovery frame clock")

        receiver, reference = self._reader(raw_receiver), self._reader(raw_reference)
        m_g, P_g = self._restore_belief(receiver, prefix, gap)
        m_r, P_r = self._restore_belief(reference, prefix, 0)
        inputs = zx.PairedRecoveryInputs(
            receiver=lambda t, cells: receiver.read(prefix + t, cells)[None, :],
            reference=lambda t, cells: reference.read(prefix + t, cells)[None, :],
        )
        delivered = np.empty((frames, budget))
        covariances = np.empty((frames, len(self._decay), len(self._decay)))

        def record(t: int, packet: np.ndarray | None, cov: np.ndarray) -> None:
            delivered[t] = np.nan if packet is None else packet[0]
            covariances[t] = cov

        path, commands, switch_rate = zx.walk_with_arrivals(
            self._design, self._decay, self._loading, self._inv_noise, inputs,
            np.stack((m_g, m_r))[:, None, :], np.stack((P_g, P_r)), plan,
            arrivals=arrivals, advance_on_ack=advance_on_ack, record_actual=record,
        )
        return MaskCausalReplay(path[0, 0], covariances, path[1, 0], commands, delivered, switch_rate)
