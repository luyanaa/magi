"""Causal per-recording whitened PCA chart and slow-fast Huber decomposer."""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


class CausalPCAChart:
    """Fit-only whitened PCA coordinate chart with O(d)-equivariant target loadings."""

    def __init__(self, dim: int = 3, std_floor: float = 1e-6, eig_floor: float = 1e-8):
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = int(dim)
        self.std_floor = float(std_floor)
        self.eig_floor = float(eig_floor)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # (C, d)
        self.eigenvalues_: Optional[np.ndarray] = None  # (d,)
        self.explained_variance_ratio_: Optional[float] = None

    def fit(self, y_fit: np.ndarray) -> "CausalPCAChart":
        y = np.asarray(y_fit, dtype=np.float64)
        if y.ndim != 2 or y.shape[0] < 2:
            raise ValueError("y_fit must be 2D (T, C) with T >= 2")
        T, C = y.shape
        if C < self.dim:
            raise ValueError(f"channel count {C} < chart dim {self.dim}")
        self.mean_ = np.mean(y, axis=0)
        self.std_ = np.maximum(np.std(y, axis=0), self.std_floor)
        y_std = (y - self.mean_[None, :]) / self.std_[None, :]
        # SVD of centered standardized fit matrix
        _, svals, vt = np.linalg.svd(y_std, full_matrices=False)
        evals_all = (svals * svals) / float(max(T - 1, 1))
        total_var = float(np.sum(evals_all))
        self.components_ = np.ascontiguousarray(vt[: self.dim].T, dtype=np.float64)  # (C, d)
        self.eigenvalues_ = np.maximum(evals_all[: self.dim], self.eig_floor)
        self.explained_variance_ratio_ = (
            float(np.sum(evals_all[: self.dim]) / total_var) if total_var > 0.0 else 0.0
        )
        return self

    def _require_fitted(self) -> None:
        if self.mean_ is None or self.std_ is None or self.components_ is None or self.eigenvalues_ is None:
            raise RuntimeError("CausalPCAChart must be fitted before calling transform methods")

    def standardize(self, y: np.ndarray) -> np.ndarray:
        self._require_fitted()
        arr = np.asarray(y, dtype=np.float64)
        return (arr - self.mean_) / self.std_

    def destandardize(self, y_std: np.ndarray) -> np.ndarray:
        self._require_fitted()
        arr = np.asarray(y_std, dtype=np.float64)
        return arr * self.std_ + self.mean_

    def project_std(self, y_std: np.ndarray) -> np.ndarray:
        self._require_fitted()
        arr = np.asarray(y_std, dtype=np.float64)
        return (arr @ self.components_) / np.sqrt(self.eigenvalues_)

    def project(self, y: np.ndarray) -> np.ndarray:
        return self.project_std(self.standardize(y))

    def inverse_standard(self, x: np.ndarray) -> np.ndarray:
        self._require_fitted()
        arr = np.asarray(x, dtype=np.float64)
        return (arr * np.sqrt(self.eigenvalues_)) @ self.components_.T

    def inverse_raw(self, x: np.ndarray) -> np.ndarray:
        return self.destandardize(self.inverse_standard(x))

    def target_loading(self, channel_idx: int) -> np.ndarray:
        """Return O(d)-equivariant whitened loading vector v_k = P e_k in R^d."""
        self._require_fitted()
        return self.components_[int(channel_idx)] / np.sqrt(self.eigenvalues_)

    def orthogonal_projection_std(self, y_std: np.ndarray) -> np.ndarray:
        """Return component in the orthogonal complement of the d-dim chart."""
        arr = np.asarray(y_std, dtype=np.float64)
        return arr - self.inverse_standard(self.project_std(arr))


class CausalHuberDecomposer:
    """Strictly causal Huber slow-anchor / fast-deviation decomposer (zero lookahead)."""

    def __init__(self, tau_cycles: float = 1.0, clip_sigma: float = 1.5, sigma_floor: float = 1e-4):
        self.tau_cycles = float(tau_cycles)
        self.clip_sigma = float(clip_sigma)
        self.sigma_floor = float(sigma_floor)
        self.alpha_: Optional[float] = None
        self.thr_: Optional[np.ndarray] = None

    def fit(self, x_fit: np.ndarray, cycle_frames: int) -> "CausalHuberDecomposer":
        x = np.asarray(x_fit, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("x_fit must be (T, d) with T >= 2")
        med = np.median(x, axis=0)
        mad = np.median(np.abs(x - med[None, :]), axis=0)
        sigma = np.maximum(1.4826 * mad, self.sigma_floor)
        self.thr_ = self.clip_sigma * sigma
        denom = max(float(cycle_frames) * self.tau_cycles + 1.0, 1.0)
        self.alpha_ = 2.0 / denom
        return self

    def transform(self, x_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute strictly causal slow anchor o_t and fast state s_t = x_t - o_t."""
        if self.alpha_ is None or self.thr_ is None:
            raise RuntimeError("CausalHuberDecomposer must be fitted first")
        x = np.asarray(x_seq, dtype=np.float64)
        T, _ = x.shape
        o = np.empty_like(x)
        o[0] = x[0]
        for t in range(1, T):
            diff = np.clip(x[t - 1] - o[t - 1], -self.thr_, self.thr_)
            o[t] = o[t - 1] + self.alpha_ * diff
        s = x - o
        return s, o

    def step(self, o_prev: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
        """Single strictly causal anchor update using t-1 observation only."""
        if self.alpha_ is None or self.thr_ is None:
            raise RuntimeError("CausalHuberDecomposer must be fitted first")
        diff = np.clip(x_prev - o_prev, -self.thr_, self.thr_)
        return o_prev + self.alpha_ * diff
