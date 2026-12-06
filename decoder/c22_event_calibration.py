"""Strictly causal event-heteroscedastic covariance scaling for C22/D2 validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

Z_50 = 0.6744897501960817
Z_80 = 1.2815515655446004
Z_90 = 1.6448536269514722


def latest_matured_q(
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    stream_errors: np.ndarray,
    H_step: int,
    maturity_steps: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the latest matured H-step squared residual norm at each eval origin.

    Mirrors C22's ``v + 6*H_step <= u`` rule.  Returns ``(q, valid)``.
    """
    eval_origins = np.asarray(eval_origins, dtype=np.int64)
    stream_origins = np.asarray(stream_origins, dtype=np.int64)
    stream_errors = np.asarray(stream_errors, dtype=np.float64)
    q = np.full(eval_origins.size, np.nan, dtype=np.float64)
    if stream_origins.size == 0:
        return q, np.zeros(eval_origins.size, dtype=bool)
    matured_at = stream_origins + int(maturity_steps) * int(H_step)
    latest = np.searchsorted(matured_at, eval_origins, side="right") - 1
    valid = latest >= 0
    if np.any(valid):
        q[valid] = np.sum(stream_errors[latest[valid]] ** 2, axis=1)
    return q, valid


def rank_auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    if scores.size == 0 or np.all(labels) or not np.any(labels):
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # Average ties.
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:
        j = i + 1
        while j < scores.size and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = np.mean(np.arange(i + 1, j + 1, dtype=np.float64))
        i = j
    n_pos = int(np.sum(labels))
    n_neg = int(labels.size - n_pos)
    return float((np.sum(ranks[labels]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass
class EventHeteroscedasticScale:
    """log s_t = b0 + b1 * log(1 + q_t/q_scale) + b2 * active_t."""

    beta: Optional[np.ndarray] = None
    q_scale: float = 1.0
    clip_min: float = 0.25
    clip_max: float = 25.0
    ridge: float = 0.01

    def fit(
        self,
        q_cal: np.ndarray,
        active_cal: np.ndarray,
        errors_cal: np.ndarray,
        sigma0: np.ndarray,
    ) -> "EventHeteroscedasticScale":
        q = np.asarray(q_cal, dtype=np.float64)
        active = np.asarray(active_cal, dtype=np.float64)
        errors = np.asarray(errors_cal, dtype=np.float64)
        if errors.ndim != 2:
            raise ValueError("errors_cal must be (n, d)")
        valid = np.isfinite(q)
        if not np.any(valid):
            q = np.zeros_like(q)
            valid = np.ones(q.size, dtype=bool)
        q = np.where(valid, q, np.median(q[valid]))
        self.q_scale = float(max(np.median(q[valid]), 1e-8))
        qn = np.log1p(np.maximum(q, 0.0) / self.q_scale)
        active = np.clip(active, 0.0, 1.0)
        d = errors.shape[1]
        chol = np.linalg.cholesky(np.asarray(sigma0, dtype=np.float64))
        from scipy.linalg import solve_triangular

        z = solve_triangular(chol, errors.T, lower=True, check_finite=False).T
        quad = np.sum(z * z, axis=1)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        const = -0.5 * (d * np.log(2.0 * np.pi) + logdet)

        def objective(beta: np.ndarray) -> float:
            b0, b1, b2 = beta
            log_s = b0 + b1 * qn + b2 * active
            s = np.clip(np.exp(log_s), self.clip_min, self.clip_max)
            nll = -float(np.mean(const - 0.5 * (d * np.log(s) + quad / s)))
            return nll + self.ridge * float(b1 * b1 + b2 * b2)

        result = minimize(
            objective,
            x0=np.array([0.0, 0.2, 0.2], dtype=np.float64),
            method="L-BFGS-B",
            bounds=((-3.0, 3.0), (-1.0, 2.0), (-1.0, 2.0)),
        )
        if not result.success:
            raise RuntimeError(f"event-scale fit failed: {result.message}")
        self.beta = np.asarray(result.x, dtype=np.float64)
        return self

    def scale(self, q: np.ndarray, active: np.ndarray) -> np.ndarray:
        if self.beta is None:
            raise RuntimeError("EventHeteroscedasticScale must be fitted before scale")
        q = np.asarray(q, dtype=np.float64)
        q = np.where(np.isfinite(q), q, 0.0)
        active = np.clip(np.asarray(active, dtype=np.float64), 0.0, 1.0)
        log_s = self.beta[0] + self.beta[1] * np.log1p(np.maximum(q, 0.0) / self.q_scale) + self.beta[2] * active
        return np.clip(np.exp(log_s), self.clip_min, self.clip_max)

    @staticmethod
    def scores(
        errors: np.ndarray,
        sigma0: np.ndarray,
        scales: np.ndarray,
        labels: Optional[np.ndarray] = None,
        cal_p90: Optional[float] = None,
    ) -> dict:
        errors = np.asarray(errors, dtype=np.float64)
        scales = np.asarray(scales, dtype=np.float64)
        n, d = errors.shape
        chol = np.linalg.cholesky(np.asarray(sigma0, dtype=np.float64))
        from scipy.linalg import solve_triangular

        z = solve_triangular(chol, errors.T, lower=True, check_finite=False).T
        quad = np.sum(z * z, axis=1)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        nll = 0.5 * (d * np.log(2.0 * np.pi) + logdet + d * np.log(scales) + quad / scales)
        diag_sigma0 = np.maximum(np.diag(np.asarray(sigma0, dtype=np.float64)), 1e-12)
        marginal_sd = np.sqrt(scales[:, None] * diag_sigma0[None, :])
        abs_z = np.abs(errors) / np.maximum(marginal_sd, 1e-12)
        marginal90 = float(np.mean(abs_z <= Z_90))
        joint90 = float(np.mean(quad / scales <= float(chi2.ppf(0.90, df=d))))
        width90 = float(np.mean(2.0 * Z_90 * marginal_sd))
        out = {
            "n": int(n),
            "nll": float(np.mean(nll)),
            "marginal90": marginal90,
            "joint90": joint90,
            "width90": width90,
            "mean_scale": float(np.mean(scales)),
        }
        if labels is not None and cal_p90 is not None:
            out["auroc_high_error"] = rank_auc(scales, np.asarray(labels, dtype=bool))
        if cal_p90 is not None:
            err_sq = np.sum(errors * errors, axis=1)
            out["high_error_rate"] = float(np.mean(err_sq > cal_p90))
        return out
