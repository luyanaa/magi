#!/usr/bin/env python3
"""Analytic projection-memory oracle for a Gaussian VAR(1) source.

Given the fitted source ``X_{t+1} = F X_t + eps``, ``eps ~ N(0, Q)`` and the
least-squares TDE-RICA projector ``Z_t = C_m H_t`` (H_t the m-frame delay
window, frame-major), this computes -- without any simulation:

* the projected stationary autocovariance ``R_Z(k) = Cov(Z_{t+k}, Z_t)``
  via the filter representation ``Z_t = sum_d B_d X_{t-d}`` (no m*N x m*N
  augmented covariance is ever built);
* the Gaussian Markov defect ``||R_Z(k+1) - R_Z(1) R_Z(0)^-1 R_Z(k)||``;
* the oracle conditional gains for predicting ``Y = Z_{t+tau}`` from
  ``Z_t`` alone versus ``Z_t`` plus history:
  ``dMSE = tr(Sigma0 - SigmaH)`` and ``dNLL = 0.5 logdet(Sigma0/SigmaH)``
  (= I(Z_{t+tau}; H | Z_t) for the linear-Gaussian null);
* the strong lumpability defect ``||C_m S|_ker C_m|| / ||C_m S||``
  (kernel invariance of the discarded directions under the shift map);
* the linear retention ``tr(Omega0' R_Z(0)^-1 Omega0)/tr(Sigma_X)``, the
  fraction of raw-channel variance linearly recoverable from ``Z_t``.

Validation built in: one synthetic draw is generated with the same F, Q and
projected with the same C_m, and the empirical autocovariances / conditional
gains are compared with the analytic ones.  Simulated ladder numbers from
``projection_memory_null.json`` are loaded for comparison when present.

Self-contained on purpose: local manifest/calcium readers avoid importing the
torch-bearing module chain (the same readers live in
``tools/audit_projection_memory_null.py``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from toyoshima_transfer import (  # noqa: E402
    nearest_native_lag,
    shared_basis_projection,
    split_raw_time,
)


def _parse_args() -> argparse.Namespace:
    profile_default = ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--profile", type=Path, default=profile_default)
    parser.add_argument("--widths", type=int, nargs="+", default=[30, 60, 120, 300])
    parser.add_argument("--lags-s", type=float, nargs="+", default=[2.0, 5.0, 10.0])
    parser.add_argument("--history-count", type=int, default=3)
    parser.add_argument("--markov-defect-lags", type=int, default=5)
    parser.add_argument("--multi-horizon-s", type=float, nargs="+", default=None,
                        help="A3b joint horizons; defaults to --lags-s")
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-frames", type=int, default=4000)
    parser.add_argument("--validation-draws", type=int, default=16)
    parser.add_argument("--simulated-json", type=Path, default=None,
                        help="projection_memory_null.json for comparison")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


# --------------------------------------------------------------------------
# local, torch-free data access
# --------------------------------------------------------------------------
def _load_recording_local(data_root: Path, row: dict[str, str]) -> dict[str, Any]:
    calcium = np.asarray(
        np.load((data_root / row["calcium_file"]).resolve(), allow_pickle=False),
        dtype=np.float64)
    names = tuple(
        value.strip()
        for value in (data_root / row["calcium_ids_file"]).resolve()
        .read_text(encoding="utf-8").splitlines()
        if value.strip())
    stimulus = np.asarray(
        np.load((data_root / row["stimulus_file"]).resolve(), allow_pickle=False),
        dtype=np.float64)
    if stimulus.ndim == 2 and stimulus.shape[0] == 1:
        stimulus = stimulus[0]
    trials = tuple(
        (int(lo), int(hi))
        for lo, hi in json.loads(
            (data_root / row["stimulus_trials_file"]).resolve()
            .read_text(encoding="utf-8")))
    if calcium.shape[0] != len(names):
        raise ValueError("calcium and channel IDs do not align")
    return {
        "calcium": calcium,
        "names": names,
        "stimulus": stimulus,
        "trials": trials,
        "dt_s": float(row["dt_s"]),
    }


def _fit_single_recording_basis(
    calcium_train: np.ndarray, channel_names: tuple[str, ...],
    embed_width: int, components: int, seed: int, max_iter: int,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import decompose

    data = np.ascontiguousarray(calcium_train.T[:, :, None])
    _, coefficients, _ = decompose(
        data, dim_embed=embed_width, n_components=components, subsample=1,
        cache_dir=None, lambda_=0.001, max_iter=max_iter, tol=1e-6,
        whiten=False, random_state=seed)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    return coefficients, list(channel_names), {
        "mode": "train_prefix_single_recording_tderica",
        "fit_frames": int(calcium_train.shape[1]),
        "embed_width_frames": int(embed_width),
        "components": int(coefficients.shape[0]),
        "channels": int(coefficients.shape[2]),
    }


# --------------------------------------------------------------------------
# analytic core
# --------------------------------------------------------------------------
def _fit_var1(calcium: np.ndarray, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    x0 = calcium[:, :-1]
    x1 = calcium[:, 1:]
    c0 = x0 @ x0.T / x0.shape[1]
    c1 = x1 @ x0.T / x0.shape[1]
    penalty = ridge * float(np.trace(c0)) / c0.shape[0] * np.eye(c0.shape[0])
    operator = c1 @ np.linalg.solve(c0 + penalty, np.eye(c0.shape[0]))
    residual = x1 - operator @ x0
    covariance = residual @ residual.T / residual.shape[1]
    return operator, (covariance + covariance.T) * 0.5


def _regularize_psd(matrix: np.ndarray, relative_scale: float = 1e-10) -> np.ndarray:
    """Symmetrize and make a (near-)PSD matrix numerically decomposable.

    Schur complements of near-deterministic processes lose precision to
    cancellation and can come out slightly indefinite; escalate the jitter
    until a Cholesky succeeds, then fall back to eigenvalue clipping.
    """
    symmetric = (matrix + matrix.T) * 0.5
    scale = max(float(np.trace(symmetric)) / max(symmetric.shape[0], 1), 0.0)
    jitter = max(scale, 1e-300) * relative_scale
    candidate = symmetric + jitter * np.eye(symmetric.shape[0])
    for _ in range(8):
        try:
            np.linalg.cholesky(candidate)
            return candidate
        except np.linalg.LinAlgError:
            jitter *= 10.0
            candidate = symmetric + jitter * np.eye(symmetric.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    floor = max(float(eigenvalues.max()), 1e-300) * 1e-8
    return (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T


def _logdet(matrix: np.ndarray, floor_scale: float = 1e-12) -> float:
    """Eigenvalue-floored log-determinant (near-singular conditionals occur
    when the projected process is nearly deterministic along some direction)."""
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) * 0.5)
    floor = max(float(eigenvalues.max()), 1e-300) * floor_scale
    return float(np.log(np.maximum(eigenvalues, floor)).sum())


class AnalyticProjection:
    """Analytic autocovariance and oracle gains for Z_t = C_m H_t."""

    def __init__(self, operator: np.ndarray, covariance: np.ndarray,
                 projector: np.ndarray, embed_width: int):
        if projector.shape[0] != embed_width * operator.shape[0]:
            raise ValueError(
                "projector rows must equal embed_width * channels")
        self.operator = np.asarray(operator, dtype=np.float64)
        self.covariance = np.asarray(covariance, dtype=np.float64)
        self.projector = np.asarray(projector, dtype=np.float64)
        self.embed_width = int(embed_width)
        self.channels = int(operator.shape[0])
        self.components = int(projector.shape[1])
        self.stationary = solve_discrete_lyapunov(
            self.operator, self.covariance)
        self.stationary = (self.stationary + self.stationary.T) * 0.5
        # filter taps: Z_t = sum_{d=0}^{m-1} B_d X_{t-d}
        blocks = self.projector.T.reshape(
            self.components, self.embed_width, self.channels).transpose(1, 0, 2)
        self.taps = blocks[::-1].copy()          # B_d = C^{(m-1-d)}

    def _omega(self, max_lag: int) -> np.ndarray:
        """Omega(s) = Cov(Z_t, X_{t-s}) for s = 0..max_lag.

        Z_t = sum_e B_e X_{t-e}, so for s < m the sum splits into taps at or
        before the lag (``A_s Sigma_X``) and taps strictly after it, which
        contribute the transposed cross-covariance
        ``sum_{e>s} B_e Sigma_X (F^T)^{e-s}``.  Both parts are linear
        recurrences in s (no m*N x m*N matrices).
        """
        m = self.embed_width
        forward = np.zeros((max_lag + 1, self.components, self.channels))
        running = np.zeros((self.components, self.channels))
        for s in range(max_lag + 1):
            running = running @ self.operator
            if s < m:
                running = running + self.taps[s]
            forward[s] = running @ self.stationary
        backward = np.zeros((min(max_lag, m - 1) + 1, self.components,
                             self.channels))
        tail = np.zeros((self.components, self.channels))
        for s in range(m - 2, -1, -1):
            tail = self.taps[s + 1] @ self.stationary @ self.operator.T \
                + tail @ self.operator.T
            if s <= max_lag:
                backward[s] = tail
        forward[: len(backward)] += backward
        return forward

    def autocovariance(self, max_lag: int) -> np.ndarray:
        """R_Z(k) for k = 0..max_lag (analytic, no augmented matrix)."""
        omega = self._omega(max_lag + self.embed_width)
        result = np.empty((max_lag + 1, self.components, self.components))
        for k in range(max_lag + 1):
            total = np.zeros((self.components, self.components))
            for d in range(self.embed_width):
                total = total + omega[k + d] @ self.taps[d].T
            result[k] = total
        return result

    def retention(self) -> float:
        """Fraction of raw variance linearly recoverable from Z_t."""
        omega0 = self._omega(0)[0]
        r0 = self.autocovariance(0)[0]
        explained = np.trace(omega0.T @ np.linalg.solve(r0, omega0))
        return float(explained / np.trace(self.stationary))

    def oracle_gains(
        self, tau: int, history_lags: list[int],
    ) -> dict[str, Any]:
        """dMSE/dNLL for predicting Z_{t+tau} from Z_t + {Z_{t-l}}.

        Uses the same validated conditional-block assembly as
        ``innovation_analysis`` (a single route, no duplicated block algebra).
        """
        if history_lags:
            sigma0, sigma_h, _, _ = self._conditional_blocks(
                tau, history_lags)
        else:
            sigma0, _, _, _ = self._conditional_blocks(tau, [1])
            sigma_h = sigma0
        delta_mse = float(np.trace(sigma0 - sigma_h))
        delta_nll = float(0.5 * (_logdet(sigma0) - _logdet(sigma_h)))
        return {
            "tau_frames": int(tau),
            "history_lags_frames": [int(lag) for lag in history_lags],
            "oracle_delta_mse": delta_mse,
            "oracle_normalized_delta_mse": float(delta_mse / np.trace(sigma0)),
            "oracle_delta_nll": delta_nll,
            "sigma0_trace": float(np.trace(sigma0)),
        }

    def _conditional_blocks(
        self, tau: int, history_lags: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Conditional blocks via the well-conditioned joint assembly.

        Returns ``(Sigma0, SigmaH, cross, SigmaH_hist)``:

        * ``Sigma0 = Cov(Y | Z_t)`` (K x K),
        * ``SigmaH = Cov(Y | Z_t, H)`` (K x K) -- computed as the Schur
          complement of the joint (Z_t, H) covariance, which stays
          well-conditioned even when the conditional history covariance is
          near-singular,
        * ``cross = Cov(Y, H | Z_t)`` (K x hK),
        * ``SigmaH_hist = Cov(H | Z_t)`` (hK x hK), possibly near-singular.
        """
        components = self.components
        h = len(history_lags)
        lags = [tau] + [tau + lag for lag in history_lags]
        rz = self.autocovariance(max(lags))
        r0 = rz[0]
        r0_inv = np.linalg.inv(r0)
        # joint covariance of A = [Z_t, H]
        index_lags = [0] + list(history_lags)
        n = len(index_lags)
        sigma_a = np.empty((n * components, n * components))
        for a, i in enumerate(index_lags):
            for b, j in enumerate(index_lags):
                # Cov(Z_{t-i}, Z_{t-j}) = R_Z(j-i) if i < j, else R_Z(i-j)^T
                block = rz[abs(i - j)]
                if i > j:
                    block = block.T
                sigma_a[a * components:(a + 1) * components,
                        b * components:(b + 1) * components] = block
        r_y_a = np.concatenate(
            [rz[tau]] + [rz[tau + lag] for lag in history_lags], axis=1)
        sigma0 = rz[0] - rz[tau] @ r0_inv @ rz[tau].T
        sigma0 = (sigma0 + sigma0.T) * 0.5
        sigma_h = rz[0] - r_y_a @ np.linalg.solve(sigma_a, r_y_a.T)
        sigma_h = (sigma_h + sigma_h.T) * 0.5
        # Cov(H, Z_t) = R_Z(l)^T; Cov(H, H) blocks
        r_h_z = np.concatenate([rz[lag].T for lag in history_lags], axis=0)
        r_h_h = np.empty((h * components, h * components))
        for a, li in enumerate(history_lags):
            for b, lj in enumerate(history_lags):
                block = rz[abs(li - lj)]
                if li > lj:
                    block = block.T
                r_h_h[a * components:(a + 1) * components,
                      b * components:(b + 1) * components] = block
        sigma_h_hist = r_h_h - r_h_z @ r0_inv @ r_h_z.T
        sigma_h_hist = (sigma_h_hist + sigma_h_hist.T) * 0.5
        cross = (
            np.concatenate([rz[tau + lag] for lag in history_lags], axis=1)
            - rz[tau] @ r0_inv @ r_h_z.T)
        return sigma0, sigma_h, cross, sigma_h_hist

    def joint_covariance(
        self, tau: int, history_lags: list[int],
    ) -> np.ndarray:
        """Joint covariance of ``[Z_t, H, Y]`` (one auditable assembly).

        Blocks: ``Cov(Z_{t-i}, Z_{t-j}) = R_Z(|i-j|)`` (transposed when
        ``i > j``), ``Cov(Z_{t-i}, Y) = R_Z(tau + i)``, ``Cov(Y, Y) = R_Z(0)``.
        """
        lags = [0] + list(history_lags)
        max_lag = max([tau + lag for lag in lags]
                      + [abs(i - j) for i in lags for j in lags])
        rz = self.autocovariance(max_lag)
        components = self.components
        n = len(lags)
        size = (n + 1) * components
        joint = np.empty((size, size))
        for a, i in enumerate(lags):
            for b, j in enumerate(lags):
                block = rz[abs(i - j)]
                if i > j:
                    block = block.T
                joint[a * components:(a + 1) * components,
                      b * components:(b + 1) * components] = block
        for a, i in enumerate(lags):
            # Cov(Z_{t-i}, Z_{t+tau}) = R_Z(tau + i)^T (the history entry is
            # the earlier time, so the cross-covariance is transposed)
            block = rz[tau + i]
            joint[a * components:(a + 1) * components,
                  n * components:(n + 1) * components] = block.T
            joint[n * components:(n + 1) * components,
                  a * components:(a + 1) * components] = block
        joint[n * components:(n + 1) * components,
              n * components:(n + 1) * components] = rz[0]
        return joint

    def cholesky_conditional_blocks(
        self, tau: int, history_lags: list[int], jitter_scale: float = 1e-12,
    ) -> dict[str, Any]:
        """Conditional blocks from the joint Cholesky (no cancellation).

        With ``L = chol([Z_t, H, Y])`` (single consistent regularization on
        the *joint* covariance), the trailing block gives
        ``Cov(H|Z) = L_HH L_HH'``, ``Cov(Y,H|Z) = L_YY L_YH'`` and
        ``Cov(Y|Z) = L_YH L_YH' + L_YY L_YY'``, while ``Cov(Y|Z,H) = L_YY
        L_YY'`` -- all without forming Schur complements by subtraction.
        """
        joint = self.joint_covariance(tau, history_lags)
        components = self.components
        h = len(history_lags)
        n = h + 1
        eigenvalues = np.linalg.eigvalsh(joint)
        scale = max(float(np.trace(joint)) / joint.shape[0], 0.0)
        jitter = max(scale, 1e-300) * jitter_scale
        escalations = 0
        while True:
            candidate = joint + jitter * np.eye(joint.shape[0])
            try:
                cholesky = np.linalg.cholesky(candidate)
                break
            except np.linalg.LinAlgError:
                escalations += 1
                if escalations > 14:
                    raise
                jitter *= 10.0
        # conditional covariance of (H, Y) given Z_t is the trailing block of
        # the joint Cholesky after the Z_t rows (K rows, not (h+1)K)
        trailing = cholesky[components:, components:]
        l_hh = trailing[:h * components, :h * components]
        l_yh = trailing[h * components:, :h * components]
        l_yy = trailing[h * components:, h * components:]
        sigma_h_hist = l_hh @ l_hh.T
        cross = l_yh @ l_hh.T
        sigma0 = l_yh @ l_yh.T + l_yy @ l_yy.T
        sigma_h = l_yy @ l_yy.T
        return {
            "sigma0": sigma0,
            "sigma_h": sigma_h,
            "cross": cross,
            "sigma_h_hist": sigma_h_hist,
            "joint_min_eigenvalue": float(eigenvalues.min()),
            "joint_max_eigenvalue": float(eigenvalues.max()),
            "joint_relative_min_eigenvalue": float(
                eigenvalues.min() / max(eigenvalues.max(), 1e-300)),
            "jitter": float(jitter),
            "jitter_relative_to_mean_diagonal": float(
                jitter / max(scale, 1e-300)),
            "jitter_escalations": int(escalations),
        }

    def covariance_audit(
        self, tau: int, history_lags: list[int],
    ) -> dict[str, Any]:
        """Numerical audit: subtraction vs Cholesky conditioning.

        Quantifies (i) the raw joint conditioning, (ii) the eigenvalues the
        subtraction route produces before any repair, (iii) the relative
        change of the conditional blocks and of dMSE / dNLL between the
        subtraction route, the PSD-clipped variant and the Cholesky route.
        """
        joint = self.joint_covariance(tau, history_lags)
        eigenvalues = np.linalg.eigvalsh(joint)
        cholesky_route = self.cholesky_conditional_blocks(tau, history_lags)
        sigma0_sub, sigma_h_sub, _, sigma_h_hist_sub = self._conditional_blocks(
            tau, history_lags)
        sigma0_clip = _regularize_psd(sigma0_sub)
        sigma_h_clip = _regularize_psd(sigma_h_sub)
        entries = {
            "subtraction": (sigma0_sub, sigma_h_sub),
            "psd_clipped": (sigma0_clip, sigma_h_clip),
            "cholesky": (cholesky_route["sigma0"], cholesky_route["sigma_h"]),
        }
        reference0 = cholesky_route["sigma0"]
        reference_h = cholesky_route["sigma_h"]
        values = {}
        for name, (sigma0, sigma_h) in entries.items():
            values[name] = {
                "delta_mse": float(np.trace(sigma0 - sigma_h)),
                "delta_nll": float(0.5 * (_logdet(sigma0) - _logdet(sigma_h))),
                "sigma0_min_eigenvalue": float(np.linalg.eigvalsh(sigma0).min()),
                "sigma_h_min_eigenvalue": float(np.linalg.eigvalsh(sigma_h).min()),
                "sigma0_relative_change": float(
                    np.linalg.norm(sigma0 - reference0)
                    / max(np.linalg.norm(reference0), 1e-300)),
                "sigma_h_relative_change": float(
                    np.linalg.norm(sigma_h - reference_h)
                    / max(np.linalg.norm(reference_h), 1e-300)),
            }
        sigma_h_hist = cholesky_route["sigma_h_hist"]
        largest = max(float(np.linalg.eigvalsh(sigma_h_hist).max()), 1e-300)
        return {
            "tau_frames": int(tau),
            "history_lags_frames": [int(lag) for lag in history_lags],
            "joint_dimension": int(joint.shape[0]),
            "joint_min_eigenvalue": float(eigenvalues.min()),
            "joint_max_eigenvalue": float(eigenvalues.max()),
            "joint_relative_min_eigenvalue": float(
                eigenvalues.min() / max(eigenvalues.max(), 1e-300)),
            "joint_is_psd_before_repair": bool(eigenvalues.min() >= 0.0),
            "cholesky_jitter": cholesky_route["jitter"],
            "cholesky_jitter_relative_to_mean_diagonal": cholesky_route[
                "jitter_relative_to_mean_diagonal"],
            "cholesky_jitter_escalations": cholesky_route[
                "jitter_escalations"],
            "subtraction_sigma_h_hist_min_eigenvalue": float(
                np.linalg.eigvalsh(sigma_h_hist_sub).min()),
            "cholesky_sigma_h_hist_min_eigenvalue": float(
                np.linalg.eigvalsh(sigma_h_hist).min()),
            "sigma_h_hist_condition_number": float(
                np.linalg.eigvalsh(sigma_h_hist).max()
                / max(float(np.linalg.eigvalsh(sigma_h_hist).min()), 1e-300)),
            "sigma_h_hist_regularized_min_eigenvalue_at_1e-6": float(
                np.linalg.eigvalsh(
                    sigma_h_hist + 1e-6 * largest * np.eye(
                        sigma_h_hist.shape[0])).min()),
            "routes": values,
            "note": (
                "the Cholesky route is the exact-oracle reference; the "
                "subtraction route is reported to quantify cancellation, and "
                "the PSD-clipped variant to quantify the previous repair"),
        }

    def multi_horizon_joint_covariance(
        self, future_lags: list[int], history_lags: list[int],
    ) -> np.ndarray:
        """Joint covariance of ``[Z_t, H, Y+]`` for stacked futures."""
        lags = [0] + list(history_lags)
        futures = list(future_lags)
        max_lag = max(
            [abs(fi - fj) for fi in futures for fj in futures]
            + [fi + lag for fi in futures for lag in lags]
            + [abs(i - j) for i in lags for j in lags])
        rz = self.autocovariance(max_lag)
        components = self.components
        n = len(lags)
        m = len(futures)
        size = (n + m) * components
        joint = np.empty((size, size))
        for a, i in enumerate(lags):
            for b, j in enumerate(lags):
                block = rz[abs(i - j)]
                if i > j:
                    block = block.T
                joint[a * components:(a + 1) * components,
                      b * components:(b + 1) * components] = block
        # Cov(Z_{t-i}, Z_{t+tau}) = R_Z(tau + i)^T (history entry is earlier)
        for a, i in enumerate(lags):
            for f_index, tau in enumerate(futures):
                block = rz[tau + i]
                row = (n + f_index) * components
                joint[a * components:(a + 1) * components,
                      row:row + components] = block.T
                joint[row:row + components,
                      a * components:(a + 1) * components] = block
        # Cov(Z_{t+tau_i}, Z_{t+tau_j}) = R_Z(tau_i - tau_j) or its transpose
        for f_index, tau_i in enumerate(futures):
            for g_index, tau_j in enumerate(futures):
                block = rz[abs(tau_i - tau_j)]
                if tau_i < tau_j:
                    block = block.T
                row_i = (n + f_index) * components
                row_j = (n + g_index) * components
                joint[row_i:row_i + components,
                      row_j:row_j + components] = block
        return joint

    def multi_horizon_conditional_blocks(
        self, future_lags: list[int], history_lags: list[int],
        jitter_scale: float = 1e-12,
        joint_perturbation: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """``S = Cov(H|Z_t)``, ``T = Cov(Y+|Z_t)``, ``C = Cov(Y+,H|Z_t)`` via
        the joint Cholesky (same single consistent regularization)."""
        joint = self.multi_horizon_joint_covariance(future_lags, history_lags)
        if joint_perturbation is not None:
            joint = joint + joint_perturbation
        components = self.components
        h = len(history_lags)
        m = len(future_lags)
        eigenvalues = np.linalg.eigvalsh(joint)
        scale = max(float(np.trace(joint)) / joint.shape[0], 0.0)
        jitter = max(scale, 1e-300) * jitter_scale
        escalations = 0
        while True:
            candidate = joint + jitter * np.eye(joint.shape[0])
            try:
                cholesky = np.linalg.cholesky(candidate)
                break
            except np.linalg.LinAlgError:
                escalations += 1
                if escalations > 14:
                    raise
                jitter *= 10.0
        trailing = cholesky[components:, components:]
        l_hh = trailing[:h * components, :h * components]
        l_yh = trailing[h * components:, :h * components]
        l_yy = trailing[h * components:, h * components:]
        return {
            "S": l_hh @ l_hh.T,
            "C": l_yh @ l_hh.T,
            "T": l_yh @ l_yh.T + l_yy @ l_yy.T,
            "T_conditional": l_yy @ l_yy.T,
            "joint_min_eigenvalue": float(eigenvalues.min()),
            "joint_relative_min_eigenvalue": float(
                eigenvalues.min() / max(eigenvalues.max(), 1e-300)),
            "jitter": float(jitter),
            "jitter_escalations": int(escalations),
            "future_lags_frames": [int(tau) for tau in future_lags],
            "history_lags_frames": [int(lag) for lag in history_lags],
        }

    def joint_history_analysis(
        self, future_lags: list[int], history_lags: list[int],
        horizon_weights: tuple[float, ...] | None = None,
        epsilons: tuple[float, ...] = (0.05, 0.10),
        ranks: tuple[int, ...] = (1, 2, 4, 8, 14),
        regularization_scale: float = 1e-6,
        perturbation_scale: float = 1e-4,
        perturbation_seed: int = 17,
        joint_perturbation: np.ndarray | None = None,
        subspace_rank: int | None = None,
        expose_history_covariance: bool = False,
    ) -> dict[str, Any]:
        """A3b: joint multi-horizon linear predictive-state oracle.

        Weighted MSE spectrum from ``C^T W C v = sigma^2 S v``; the rank-r
        summary is ``V_r' S^-1/2 (H - E[H|Z_t])``; joint Gaussian information
        from ``C S^-1 C^T u = rho^2 T u``.  Reports the pre-registered
        constraint check ``r*_joint(all horizons) >= max_j r*_j`` and
        S-whitened spectral-cluster angles with a declared covariance
        perturbation.
        """
        import scipy.linalg

        blocks = self.multi_horizon_conditional_blocks(
            future_lags, history_lags, joint_perturbation=joint_perturbation)
        components = self.components
        h = len(history_lags)
        m = len(future_lags)
        s_matrix = _regularize_psd(blocks["S"])
        c_matrix = blocks["C"]
        t_matrix = _regularize_psd(blocks["T"])
        t_conditional = blocks["T_conditional"]
        weights = (
            np.asarray(horizon_weights, dtype=np.float64)
            if horizon_weights is not None
            else np.full(m, 1.0 / m))
        if weights.shape != (m,):
            raise ValueError("horizon weights must match the horizon count")
        weight_matrix = np.kron(np.diag(weights), np.eye(components))
        # ---- weighted MSE spectrum ---------------------------------------
        largest_s = max(float(np.linalg.eigvalsh(s_matrix).max()), 1e-300)
        s_regularized = s_matrix + max(regularization_scale, 1e-12) \
            * largest_s * np.eye(s_matrix.shape[0])
        weighted = c_matrix.T @ weight_matrix @ c_matrix
        mu, vectors = scipy.linalg.eigh(weighted, s_regularized)
        order = np.argsort(mu)[::-1]
        sigma_squared = np.clip(mu[order], 0.0, None)
        summary_basis = vectors[:, order]           # S-orthonormal columns
        total_mse = float(sigma_squared.sum())
        # symmetric square roots so the u-space (whitened) convention is
        # unambiguous: S^{1/2} V is u-orthonormal when V' S V = I
        eigenvalues_s, eigenvectors_s = np.linalg.eigh(s_regularized)
        root_s = (eigenvectors_s * np.sqrt(
            np.maximum(eigenvalues_s, 1e-300))) @ eigenvectors_s.T
        inverse_root_s = (eigenvectors_s / np.sqrt(
            np.maximum(eigenvalues_s, 1e-300))) @ eigenvectors_s.T
        whitened = c_matrix @ inverse_root_s        # C S^-1/2 (u-space rows)
        per_horizon_full = []
        for f_index in range(m):
            block = whitened[f_index * components:(f_index + 1) * components]
            per_horizon_full.append(float(np.sum(block ** 2)))
        # ---- joint information spectrum ----------------------------------
        information_numerator = c_matrix @ np.linalg.solve(
            s_regularized, c_matrix.T)
        information_numerator = (information_numerator
                                 + information_numerator.T) * 0.5
        rho_squared = scipy.linalg.eigvalsh(information_numerator, t_matrix)
        rho_squared = np.sort(np.clip(rho_squared, 0.0, 1.0 - 1e-15))[::-1]
        rho = np.sqrt(rho_squared)
        information = -0.5 * np.log1p(-rho_squared)
        total_information = float(information.sum())
        joint_information_logdets = float(
            0.5 * (_logdet(t_matrix) - _logdet(_regularize_psd(t_conditional))))
        # ---- per-horizon single-horizon baselines (A3a) -------------------
        per_horizon = {}
        single_horizon_subspaces = {}
        for f_index, tau in enumerate(future_lags):
            single = self.linear_history_curve(
                tau, history_lags, epsilons=epsilons, ranks=ranks,
                regularization_scale=regularization_scale)
            block = whitened[f_index * components:(f_index + 1) * components]
            _, _, vh = np.linalg.svd(block, full_matrices=False)
            single_horizon_subspaces[int(tau)] = vh.T
            per_horizon[str(int(tau))] = {
                "single_horizon_total_mse_gain": single[
                    "total_mse_gain_stable_schur"],
                "single_horizon_r_star": single["min_rank_for_residual"],
                "single_horizon_mse_gap_top1_over_top2": single[
                    "mse_spectral_gap_top1_over_top2"],
                "single_horizon_rho_gap_top1_minus_top2": single[
                    "canonical_rho_gap_top1_minus_top2"],
            }
        # ---- rank curve for the common summary ----------------------------
        def residual_fraction(r: int) -> float:
            return float(sigma_squared[r:].sum() / max(total_mse, 1e-300))
        def information_residual_fraction(r: int) -> float:
            return float((total_information - information[:r].sum())
                         / max(total_information, 1e-300))
        curve = {}
        for r in ranks:
            r_eff = min(int(r), len(sigma_squared))
            gain = float(sigma_squared[:r_eff].sum())
            info_gain = float(information[:r_eff].sum())
            basis = root_s @ summary_basis[:, :r_eff]   # u-space, orthonormal
            horizon_gains = []
            for f_index in range(m):
                block = whitened[f_index * components:(f_index + 1) * components]
                projected = block @ basis
                horizon_gains.append({
                    "horizon_s": float(future_lags[f_index]),
                    "gain": float(np.sum(projected ** 2)),
                    "fraction_of_horizon_gain": float(
                        np.sum(projected ** 2)
                        / max(per_horizon_full[f_index], 1e-300)),
                    "fraction_of_horizon_mse_q0": float(
                        np.sum(projected ** 2)
                        / max(float(np.trace(t_matrix[
                            f_index * components:(f_index + 1) * components,
                            f_index * components:(f_index + 1) * components])),
                              1e-300)),
                })
            curve[str(int(r))] = {
                "mse_gain": gain,
                "mse_gain_fraction": (
                    gain / total_mse if total_mse > 0 else float("nan")),
                "nll_gain_nats": info_gain,
                "nll_gain_fraction": (
                    info_gain / total_information
                    if total_information > 0 else float("nan")),
                "per_horizon": horizon_gains,
            }
        # boundary definition: when the history carries no predictive signal
        # the minimal predictive summary is empty (r* = 0), not 1
        future_variance_total = float(np.trace(weight_matrix @ t_matrix))
        no_mse_signal = bool(
            total_mse <= 1e-10 * max(future_variance_total, 1e-300))
        no_information_signal = bool(
            abs(joint_information_logdets) <= 1e-10
            and total_information <= 1e-10)

        def min_rank_for(residual_of) -> int:
            for r in range(1, len(sigma_squared) + 1):
                if residual_of(r) <= 0.0:
                    return r
            return len(sigma_squared)
        thresholds = {}
        for epsilon in epsilons:
            thresholds[f"mse_epsilon_{epsilon:g}"] = (
                0 if no_mse_signal else min_rank_for(
                    lambda r: residual_fraction(r) - epsilon))
            thresholds[f"nll_epsilon_{epsilon:g}"] = (
                0 if no_information_signal else min_rank_for(
                    lambda r: information_residual_fraction(r) - epsilon))
        # all-horizons criterion: every horizon keeps >= 1 - epsilon of its
        # own explainable gain (must be >= max_j r*_j by construction)
        all_horizon_ranks = {}
        for epsilon in epsilons:
            if no_mse_signal:
                all_horizon_ranks[f"all_horizons_epsilon_{epsilon:g}"] = 0
                continue
            target = 1.0 - epsilon
            rank_needed = len(sigma_squared)
            for r in range(1, len(sigma_squared) + 1):
                basis = root_s @ summary_basis[:, :r]
                ok = True
                for f_index in range(m):
                    block = whitened[
                        f_index * components:(f_index + 1) * components]
                    fraction = float(
                        np.sum((block @ basis) ** 2)
                        / max(per_horizon_full[f_index], 1e-300))
                    if fraction < target:
                        ok = False
                        break
                if ok:
                    rank_needed = r
                    break
            all_horizon_ranks[f"all_horizons_epsilon_{epsilon:g}"] = rank_needed
        max_single_rank = max(
            per_horizon[str(int(tau))]["single_horizon_r_star"][
                f"mse_epsilon_{epsilons[0]:g}"]
            for tau in future_lags)
        # optional: expose the joint summary subspace at a requested rank
        # (-1 = the computed r*(epsilons[0])), with its per-horizon gains
        subspace_at_rank = None
        if subspace_rank is not None:
            requested = (thresholds[f"mse_epsilon_{epsilons[0]:g}"]
                         if int(subspace_rank) < 0 else int(subspace_rank))
            # r* = 0 is a legitimate boundary (no history signal): the minimal
            # predictive summary is empty, so the basis is (n x 0)
            r_sub = 0 if int(requested) <= 0 else min(
                int(requested), len(sigma_squared))
            basis_sub = root_s @ summary_basis[:, :r_sub]
            horizon_fractions = []
            for f_index, tau in enumerate(future_lags):
                block = whitened[
                    f_index * components:(f_index + 1) * components]
                gain = float(np.sum((block @ basis_sub) ** 2))
                horizon_fractions.append({
                    "horizon_s": float(tau),
                    "gain_fraction": gain / max(per_horizon_full[f_index],
                                                1e-300),
                    "mse_gain": gain,
                })
            subspace_at_rank = {
                "rank": int(r_sub),
                "basis_u_space": basis_sub.tolist(),
                "basis_coefficient_space": summary_basis[:, :r_sub].tolist(),
                "future_cross_covariance": c_matrix.tolist(),
                "future_conditional_covariance": t_conditional.tolist(),
                "per_horizon_gain_fraction": horizon_fractions,
                "whitening": "S^{1/2} (history conditional metric); "
                             "identical across history schemes at fixed "
                             "window/projector",
            }
        # ---- S-whitened cluster angles between horizons -------------------
        angle_matrix = {}
        for i, tau_i in enumerate(future_lags):
            for j, tau_j in enumerate(future_lags):
                if i >= j:
                    continue
                r_i = per_horizon[str(int(tau_i))]["single_horizon_r_star"][
                    f"mse_epsilon_{epsilons[0]:g}"]
                r_j = per_horizon[str(int(tau_j))]["single_horizon_r_star"][
                    f"mse_epsilon_{epsilons[0]:g}"]
                basis_i, _ = np.linalg.qr(
                    single_horizon_subspaces[int(tau_i)][:, :r_i])
                basis_j, _ = np.linalg.qr(
                    single_horizon_subspaces[int(tau_j)][:, :r_j])
                angles = np.linalg.svd(
                    basis_i.T @ basis_j, compute_uv=False)
                angle_matrix[f"{int(tau_i)}_vs_{int(tau_j)}"] = {
                    "ranks": [int(r_i), int(r_j)],
                    "angles_deg": np.degrees(
                        np.arccos(np.clip(angles, -1.0, 1.0))).tolist(),
                    "whitening": "S^{1/2} (history conditional metric)",
                }
        # ---- declared perturbation stability ------------------------------
        stability = {"perturbation_relative_frobenius": float(perturbation_scale)}
        if joint_perturbation is not None or perturbation_scale <= 0.0:
            stability = None
        else:
            rng = np.random.default_rng(perturbation_seed)
            base = self.multi_horizon_joint_covariance(
                future_lags, history_lags)
            perturbation = rng.standard_normal(base.shape)
            perturbation = (perturbation + perturbation.T) * 0.5
            perturbation *= (perturbation_scale * np.linalg.norm(base)
                             / max(np.linalg.norm(perturbation), 1e-300))
            perturbed_result = self.joint_history_analysis(
                future_lags, history_lags, horizon_weights=weights,
                epsilons=epsilons, ranks=ranks,
                regularization_scale=regularization_scale,
                perturbation_scale=0.0,
                joint_perturbation=perturbation)
            stability = {
            "perturbation_relative_frobenius": float(perturbation_scale),
            "perturbed_total_mse_gain": perturbed_result[
                "total_mse_gain_weighted"],
            "total_mse_relative_change": float(
                abs(perturbed_result["total_mse_gain_weighted"] - total_mse)
                / max(total_mse, 1e-300)),
            "perturbed_r_star": perturbed_result["min_rank_for_residual"],
            "perturbed_joint_information": perturbed_result[
                "joint_information_nats"],
            "joint_information_relative_change": float(
                abs(perturbed_result["joint_information_nats"]
                    - joint_information_logdets)
                / max(abs(joint_information_logdets), 1e-300)),
            }
        return {
            "future_lags_frames": [int(tau) for tau in future_lags],
            "history_lags_frames": [int(lag) for lag in history_lags],
            "joint_subspace_at_rank": subspace_at_rank,
            "history_covariance_regularized": (
                s_regularized.tolist() if expose_history_covariance else None),
            "no_history_signal": {
                "mse": no_mse_signal,
                "information": no_information_signal,
                "definition": "r* = 0 when the history carries no predictive "
                              "signal (denominator-free boundary)",
            },
            "horizon_weights": weights.tolist(),
            "regularization_scale": float(regularization_scale),
            "joint_covariance": {
                "min_eigenvalue": blocks["joint_min_eigenvalue"],
                "relative_min_eigenvalue": blocks[
                    "joint_relative_min_eigenvalue"],
                "jitter_escalations": blocks["jitter_escalations"],
            },
            "mse_singular_values": np.sqrt(sigma_squared).tolist(),
            "total_mse_gain_weighted": total_mse,
            "mse_spectral_gap_top1_over_top2": float(
                sigma_squared[0] / max(sigma_squared[1], 1e-300)
                if len(sigma_squared) > 1 else float("inf")),
            "joint_information_nats": joint_information_logdets,
            "joint_information_from_spectrum_nats": total_information,
            "canonical_correlations": rho.tolist(),
            "canonical_rho_gap_top1_minus_top2": float(
                rho[0] - rho[1] if len(rho) > 1 else float("nan")),
            "max_useful_rank": int(min(components * m, h * components)),
            "rank_curve": curve,
            "min_rank_for_residual": thresholds,
            "all_horizons_min_rank": all_horizon_ranks,
            "max_single_horizon_r_star": int(max_single_rank),
            "pre_registered_constraint": (
                "all_horizons_min_rank >= max_single_horizon_r_star"),
            "per_horizon": per_horizon,
            "per_horizon_subspace_angles_S_whitened": angle_matrix,
            "contract_checks": self.joint_contract_checks(
                future_lags, history_lags, horizon_weights=weights,
                regularization_scale=regularization_scale),
            "perturbation_stability": stability,
            "note": (
                "stacked-future NLL is a joint-distribution quantity, not the "
                "sum of per-horizon NLLs; the all-horizons rank criterion is "
                "the pre-registered one for 'reusable directions'"),
        }

    def joint_contract_checks(
        self, future_lags: list[int], history_lags: list[int],
        horizon_weights: tuple[float, ...] | None = None,
        regularization_scale: float = 1e-6,
    ) -> dict[str, Any]:
        """Contract checks that must hold for one fixed conditioning set.

        With the *same* ``Z_t`` and ``H``:

        * ``I(Y+; H | Z_t) >= max_j I(Y_j; H | Z_t)`` (chain rule);
        * ``dMSE_joint = sum_j w_j dMSE_j`` for the weighted objective;
        * the per-horizon totals agree with the A3a route under the same
          ``H`` (cross-route consistency).

        These identities fail only if the conditioning sets or the
        regularization differ between the two computations.
        """
        blocks = self.multi_horizon_conditional_blocks(
            future_lags, history_lags)
        components = self.components
        h = len(history_lags)
        m = len(future_lags)
        s_matrix = _regularize_psd(blocks["S"])
        c_matrix = blocks["C"]
        t_matrix = _regularize_psd(blocks["T"])
        t_conditional = _regularize_psd(blocks["T_conditional"])
        weights = (
            np.asarray(horizon_weights, dtype=np.float64)
            if horizon_weights is not None
            else np.full(m, 1.0 / m))
        largest_s = max(float(np.linalg.eigvalsh(s_matrix).max()), 1e-300)
        s_regularized = s_matrix + max(regularization_scale, 1e-12) \
            * largest_s * np.eye(s_matrix.shape[0])
        weight_matrix = np.kron(np.diag(weights), np.eye(components))
        # joint and marginal weighted-MSE totals
        delta_joint = float(np.trace(
            weight_matrix @ c_matrix @ np.linalg.solve(
                s_regularized, c_matrix.T)))
        delta_marginals = []
        information_marginals = []
        for f_index in range(m):
            block = c_matrix[
                f_index * components:(f_index + 1) * components]
            delta_marginals.append(float(np.trace(
                block @ np.linalg.solve(s_regularized, block.T))))
            t_block = t_matrix[
                f_index * components:(f_index + 1) * components,
                f_index * components:(f_index + 1) * components]
            t_cond_block = t_conditional[
                f_index * components:(f_index + 1) * components,
                f_index * components:(f_index + 1) * components]
            information_marginals.append(float(0.5 * (
                _logdet(t_block) - _logdet(t_cond_block))))
        information_joint = float(
            0.5 * (_logdet(t_matrix) - _logdet(t_conditional)))
        weighted_marginal_sum = float(np.dot(weights, delta_marginals))
        # cross-route: A3a with the same history set
        cross_route = {}
        for f_index, tau in enumerate(future_lags):
            single = self.linear_history_curve(
                tau, history_lags, ranks=(1,),
                regularization_scale=regularization_scale)
            cross_route[str(int(tau))] = {
                "a3a_total_mse_gain": single["total_mse_gain_stable_schur"],
                "a3b_marginal_total": delta_marginals[f_index],
                "relative_difference": float(
                    abs(single["total_mse_gain_stable_schur"]
                        - delta_marginals[f_index])
                    / max(abs(delta_marginals[f_index]), 1e-300)),
            }
        tolerance = 1e-9
        return {
            "conditioning_set": {
                "current": "Z_t",
                "history_lags_frames": [int(lag) for lag in history_lags],
                "future_lags_frames": [int(tau) for tau in future_lags],
            },
            "information_joint_nats": information_joint,
            "information_marginals_nats": information_marginals,
            "information_marginal_max_nats": float(
                max(information_marginals)),
            "information_joint_minus_marginal_max": float(
                information_joint - max(information_marginals)),
            "information_chain_rule_holds": bool(
                information_joint >= max(information_marginals) - tolerance),
            "delta_mse_joint_weighted": delta_joint,
            "delta_mse_marginals": delta_marginals,
            "delta_mse_weighted_marginal_sum": weighted_marginal_sum,
            "delta_mse_identity_residual": float(
                abs(delta_joint - weighted_marginal_sum)
                / max(abs(delta_joint), 1e-300)),
            "delta_mse_identity_holds": bool(
                abs(delta_joint - weighted_marginal_sum)
                <= tolerance * max(abs(delta_joint), 1.0)),
            "cross_route_a3a_same_history": cross_route,
            "cross_route_max_relative_difference": float(max(
                entry["relative_difference"] for entry in cross_route.values())),
        }


    def innovation_analysis(
        self, tau: int, history_lags: list[int],
        floor_scales: tuple[float, ...] = (0.0, 1e-8, 1e-6, 1e-4, 1e-2),
    ) -> dict[str, Any]:
        """Innovation-normalized memory spectrum with a declared regularization.

        The primary information value uses the well-conditioned Schur
        complements (``I = 0.5 (logdet Sigma0 - logdet SigmaH)``).  The partial
        canonical correlations ``rho_j`` are the square roots of the
        generalized eigenvalues of ``(cross SigmaH_hist^+ cross^T)`` against
        ``Sigma0``; when the conditional history covariance ``SigmaH_hist`` is
        near-singular the spectrum is only meaningful under a declared
        regularization ``SigmaH_hist + lam * mean(diag) I``, so the whole
        ``lam`` sweep is reported alongside.
        """
        import scipy.linalg

        route = self.cholesky_conditional_blocks(tau, history_lags)
        sigma0 = route["sigma0"]
        sigma_h = route["sigma_h"]
        cross = route["cross"]
        sigma_h_hist = route["sigma_h_hist"]
        eigenvalues0 = np.linalg.eigvalsh(sigma0)
        eigenvalues_hist = np.linalg.eigvalsh(sigma_h_hist)
        information_logdets = float(0.5 * (_logdet(sigma0) - _logdet(sigma_h)))
        largest_hist = max(float(eigenvalues_hist.max()), 1e-300)
        floor_sweep = {}
        spectrum_sweep = {}
        for lam in floor_scales:
            regularization = max(max(lam, 0.0), 1e-12) * largest_hist
            regularized = sigma_h_hist + regularization * np.eye(
                sigma_h_hist.shape[0])
            numerator = cross @ np.linalg.solve(regularized, cross.T)
            numerator = (numerator + numerator.T) * 0.5
            try:
                rho_squared = scipy.linalg.eigvalsh(numerator, sigma0)
            except (np.linalg.LinAlgError, ValueError):
                rho_squared = np.full(self.components, np.nan)
            rho_squared = np.clip(np.sort(rho_squared)[::-1], 0.0,
                                  1.0 - 1e-15)
            rho = np.sqrt(rho_squared)
            spectrum_sweep[f"{lam:g}"] = {
                "canonical_correlations": rho.tolist(),
                "information_from_spectrum_nats": float(
                    -0.5 * np.log1p(-rho_squared).sum()),
            }
            floor_sweep[f"{lam:g}"] = float(0.5 * (
                _logdet(sigma0, floor_scale=max(lam, 1e-300))
                - _logdet(sigma_h, floor_scale=max(lam, 1e-300))))
        reference = spectrum_sweep[f"{floor_scales[0]:g}"]
        return {
            "tau_frames": int(tau),
            "history_lags_frames": [int(lag) for lag in history_lags],
            "information_nats": information_logdets,
            "information_nats_by_floor_scale": floor_sweep,
            "canonical_correlations": reference["canonical_correlations"],
            "canonical_correlation_squares": (
                np.asarray(reference["canonical_correlations"]) ** 2).tolist(),
            "information_from_spectrum_nats": reference[
                "information_from_spectrum_nats"],
            "spectrum_by_regularization": spectrum_sweep,
            "innovation_normalized_defect_frobenius": float(
                np.linalg.norm(reference["canonical_correlations"])),
            "sigma0_trace": float(np.trace(sigma0)),
            "sigma0_min_eigenvalue": float(eigenvalues0.min()),
            "sigma0_condition_number": float(
                eigenvalues0.max() / max(eigenvalues0.min(), 1e-300)),
            "sigma_h_hist_min_eigenvalue": float(eigenvalues_hist.min()),
            "sigma_h_hist_condition_number": float(
                eigenvalues_hist.max() / max(eigenvalues_hist.min(), 1e-300)),
            "sigma_h_trace": float(np.trace(sigma_h)),
            "schur_complement_min_eigenvalue": float(
                np.linalg.eigvalsh(sigma_h).min()),
            "schur_complement_psd": bool(
                np.linalg.eigvalsh(sigma_h).min()
                >= -1e-12 * max(float(eigenvalues0.max()), 1.0)),
            "interpretation": (
                "for the fitted stationary Gaussian VAR null, a positive "
                "information value strictly implies P(Z_{t+tau} | Z_t, H) != "
                "P(Z_{t+tau} | Z_t) at this discrete lag; it does not bear on "
                "the real animal's latent dynamics, and the canonical spectrum "
                "requires SigmaH_hist to be positive definite (see the "
                "regularization sweep)"),
        }

    def linear_history_curve(
        self, tau: int, history_lags: list[int],
        epsilons: tuple[float, ...] = (0.05, 0.10),
        ranks: tuple[int, ...] = (1, 2, 4, 8, 14),
        regularization_scale: float = 1e-6,
    ) -> dict[str, Any]:
        """Analytic optimal rank-r linear history summaries for one horizon.

        MSE-optimal directions maximize ``sum_{j<=r} sigma_j^2`` where
        ``sigma_j^2`` solve ``cross^T cross v = sigma^2 SigmaH_hist v``;
        NLL-optimal directions maximize ``-1/2 sum_{j<=r} log(1 - rho_j^2)``
        with ``rho_j^2`` from ``cross SigmaH_hist^-1 cross^T v = rho^2 Sigma0 v``.
        ``SigmaH_hist`` is regularized by the declared
        ``regularization_scale * mean(diag)`` (the history is nearly
        deterministic given ``Z_t`` at long windows); the regularized totals
        are reported next to the unregularized Schur-complement value.
        """
        import scipy.linalg

        route = self.cholesky_conditional_blocks(tau, history_lags)
        sigma0 = route["sigma0"]
        sigma_h = route["sigma_h"]
        cross = route["cross"]
        sigma_h_hist = route["sigma_h_hist"]
        largest_hist = max(
            float(np.linalg.eigvalsh(sigma_h_hist).max()), 1e-300)
        regularized = sigma_h_hist + max(regularization_scale, 1e-12) \
            * largest_hist * np.eye(sigma_h_hist.shape[0])
        mu, mse_vectors = scipy.linalg.eigh(cross.T @ cross, regularized)
        sigma_squared = np.sort(np.clip(mu, 0.0, None))[::-1]
        order = np.argsort(mu)[::-1]
        mse_subspace_full = mse_vectors[:, order]
        numerator = cross @ np.linalg.solve(regularized, cross.T)
        numerator = (numerator + numerator.T) * 0.5
        rho_squared, nll_target_vectors = scipy.linalg.eigh(numerator, sigma0)
        order_nll = np.argsort(
            np.clip(scipy.linalg.eigvalsh(numerator, sigma0), 0.0,
                    1.0 - 1e-15))[::-1]
        rho_squared = np.sort(np.clip(rho_squared, 0.0, 1.0 - 1e-15))[::-1]
        # canonical directions live in the *history* space:
        #   v_j ∝ SigmaH^-1 cross^T u_j  (u_j: target-space eigenvectors)
        nll_history_vectors = np.linalg.solve(
            regularized, cross.T @ nll_target_vectors)
        nll_subspace_full, _ = np.linalg.qr(nll_history_vectors[:, order_nll])
        rho = np.sqrt(rho_squared)
        information = -0.5 * np.log1p(-rho_squared)
        total_mse = float(sigma_squared.sum())
        total_information = float(information.sum())
        stable_mse = float(np.trace(sigma0 - sigma_h))
        curve = {}
        for r in ranks:
            r_eff = min(int(r), len(sigma_squared))
            mse_gain = float(sigma_squared[:r_eff].sum())
            info_gain = float(information[:r_eff].sum())
            basis_mse, _ = np.linalg.qr(mse_subspace_full[:, :r_eff])
            basis_nll, _ = np.linalg.qr(nll_subspace_full[:, :r_eff])
            angles = np.linalg.svd(
                basis_mse.T @ basis_nll, compute_uv=False)
            curve[str(int(r))] = {
                "mse_gain": mse_gain,
                "mse_gain_over_sigma0_trace": float(
                    mse_gain / max(float(np.trace(sigma0)), 1e-300)),
                "mse_gain_fraction": (
                    mse_gain / total_mse if total_mse > 0 else float("nan")),
                "mse_residual_fraction": (
                    float(sigma_squared[r_eff:].sum() / total_mse)
                    if total_mse > 0 else float("nan")),
                "nll_gain_nats": info_gain,
                "nll_gain_fraction": (
                    info_gain / total_information
                    if total_information > 0 else float("nan")),
                "principal_angles_mse_vs_nll_subspace_deg": (
                    np.degrees(np.arccos(np.clip(angles, -1.0, 1.0))).tolist()),
            }

        no_mse_signal = bool(
            total_mse <= 1e-10 * max(float(np.trace(sigma0)), 1e-300))
        no_information_signal = bool(
            abs(total_information) <= 1e-10)

        def _min_rank(residual_of) -> int:
            for r in range(1, len(sigma_squared) + 1):
                if residual_of(r) <= 0.0:
                    return r
            return len(sigma_squared)

        thresholds = {}
        for epsilon in epsilons:
            thresholds[f"mse_epsilon_{epsilon:g}"] = (
                0 if no_mse_signal else _min_rank(
                    lambda r: float(sigma_squared[r:].sum()
                                    / max(total_mse, 1e-300)) - epsilon))
            thresholds[f"nll_epsilon_{epsilon:g}"] = (
                0 if no_information_signal else _min_rank(
                    lambda r: float((total_information - information[:r].sum())
                                    / max(total_information, 1e-300))
                    - epsilon))
        return {
            "tau_frames": int(tau),
            "history_lags_frames": [int(lag) for lag in history_lags],
            "regularization_scale": float(regularization_scale),
            "mse_singular_values": np.sqrt(sigma_squared).tolist(),
            "canonical_correlations": rho.tolist(),
            "total_mse_gain_regularized": total_mse,
            "total_mse_gain_stable_schur": stable_mse,
            "regularized_over_stable_mse_ratio": float(
                total_mse / stable_mse if stable_mse > 0 else float("nan")),
            "total_information_nats": total_information,
            "no_history_signal": {
                "mse": no_mse_signal,
                "information": no_information_signal,
                "definition": "r* = 0 when the history carries no predictive "
                              "signal (denominator-free boundary)",
            },
            "total_mse_gain_over_sigma0_trace": float(
                total_mse / max(float(np.trace(sigma0)), 1e-300)),
            "sigma0_trace": float(np.trace(sigma0)),
            "mse_spectral_gap_top1_over_top2": float(
                sigma_squared[0] / max(sigma_squared[1], 1e-300)
                if len(sigma_squared) > 1 else float("inf")),
            "canonical_rho_gap_top1_minus_top2": float(
                rho[0] - rho[1] if len(rho) > 1 else float("nan")),
            "canonical_rho_gap_top1_over_top2": float(
                rho[0] / max(rho[1], 1e-300) if len(rho) > 1 else float("inf")),
            "rank_curve": curve,
            "min_rank_for_residual": thresholds,
            "max_useful_rank": int(min(self.components, sigma_h_hist.shape[0])),
            "note": (
                "rank <= target dimension; MSE-optimal and NLL-optimal "
                "subspaces coincide only when Sigma0 is isotropic; gains are "
                "regularized lower bounds (see regularization_scale)"),
        }

    def markov_defects(self, lags: int) -> dict[str, float]:
        rz = self.autocovariance(lags + 2)
        r0_inv = np.linalg.inv(rz[0])
        defects = []
        whitened = []
        eigenvalues, eigenvectors = np.linalg.eigh(rz[0])
        floor = max(float(eigenvalues.max()), 1e-300) * 1e-12
        inverse_root = (eigenvectors / np.sqrt(
            np.maximum(eigenvalues, floor))) @ eigenvectors.T
        for k in range(1, lags + 1):
            residual = rz[k + 1] - rz[1] @ r0_inv @ rz[k]
            denominator = max(float(np.linalg.norm(rz[k + 1])), 1e-30)
            defects.append(float(np.linalg.norm(residual) / denominator))
            whitened.append(float(np.linalg.norm(
                inverse_root @ residual @ inverse_root)))
        return {
            "definition": (
                "||R_Z(k+1) - R_Z(1) R_Z(0)^-1 R_Z(k)||_F / ||R_Z(k+1)||_F"),
            "per_lag": defects,
            "max": float(max(defects)) if defects else float("nan"),
            "whitened_definition": (
                "||R_Z(0)^-1/2 (R_Z(k+1) - R_Z(1) R_Z(0)^-1 R_Z(k)) "
                "R_Z(0)^-1/2||_F: scale-free defect in the metric that the "
                "conditional distribution actually uses"),
            "whitened_per_lag": whitened,
            "whitened_max": float(max(whitened)) if whitened else float("nan"),
        }

    # ---- strong lumpability defect ---------------------------------------
    def _apply_shift(self, vector: np.ndarray) -> np.ndarray:
        blocks = vector.reshape(self.embed_width, self.channels)
        shifted = np.empty_like(blocks)
        shifted[:-1] = blocks[1:]
        shifted[-1] = self.operator @ blocks[-1]
        return shifted.reshape(-1)

    def _apply_shift_adjoint(self, vector: np.ndarray) -> np.ndarray:
        blocks = vector.reshape(self.embed_width, self.channels)
        adjoint = np.empty_like(blocks)
        adjoint[0] = 0.0
        adjoint[1:] = blocks[:-1]
        adjoint[-1] = adjoint[-1] + self.operator.T @ blocks[-1]
        return adjoint.reshape(-1)

    def lumpability_defect(self, iterations: int = 60, seed: int = 0) -> dict[str, float]:
        """||C_m S|_ker C_m|| / ||C_m S|| via power iteration on the normal.

        The operators are rectangular (m*C -> K), so the iteration runs on
        ``M^T M`` with explicit adjoints; no m*C x m*C matrix is formed.
        """
        rng = np.random.default_rng(seed)
        pinv = np.linalg.pinv(self.projector.T)   # (m*C, K)

        def kernel_project(vector: np.ndarray) -> np.ndarray:
            return vector - pinv @ (self.projector.T @ vector)

        def restricted_normal(vector: np.ndarray) -> np.ndarray:
            image = self._apply_shift(kernel_project(vector))
            image = self.projector.T @ image          # C_m S K v
            image = self.projector @ image            # C_m^T C_m S K v
            image = self._apply_shift_adjoint(image)  # S^T C_m^T C_m S K v
            return kernel_project(image)              # K S^T C_m^T C_m S K v

        def plain_normal(vector: np.ndarray) -> np.ndarray:
            image = self.projector.T @ self._apply_shift(vector)
            image = self.projector @ image
            return self._apply_shift_adjoint(image)

        def top_singular(normal, size: int) -> float:
            vector = rng.standard_normal(size)
            vector /= max(float(np.linalg.norm(vector)), 1e-30)
            value = 0.0
            for _ in range(iterations):
                image = normal(vector)
                norm = float(np.linalg.norm(image))
                if norm < 1e-14:
                    return 0.0
                vector = image / norm
                value = norm
            return float(np.sqrt(value))

        size = self.embed_width * self.channels
        restricted = top_singular(restricted_normal, size)
        unrestricted = top_singular(plain_normal, size)
        return {
            "definition": (
                "||C_m S restricted to ker C_m|| / ||C_m S||; zero means the "
                "discarded directions never re-enter the retained coordinates"),
            "restricted_top_singular": restricted,
            "unrestricted_top_singular": unrestricted,
            "ratio": float(restricted / max(unrestricted, 1e-30)),
        }


def _empirical_check(
    operator: np.ndarray, covariance: np.ndarray, projector: np.ndarray,
    embed_width: int, frames: int, seed: int, tau: int, history_lags: list[int],
    draws: int = 16, burn_in: int = 1000, chunk: int = 256,
) -> dict[str, Any]:
    """Batched stationary draws; pooled empirical vs analytic autocovariance.

    Draws start from the stationary distribution; windows are projected in
    chunks so the (draws x windows x embed_width*channels) tensor is never
    materialized (it would be tens of GB at embed_width=300).
    """
    rng = np.random.default_rng(seed)
    channels = operator.shape[0]
    stationary = solve_discrete_lyapunov(operator, covariance)
    stationary = (stationary + stationary.T) * 0.5
    start_cholesky = np.linalg.cholesky(
        stationary + np.eye(channels) * 1e-12 * float(np.trace(stationary)))
    noise_cholesky = np.linalg.cholesky(
        covariance + np.eye(channels) * 1e-12 * float(np.trace(covariance)))
    total = frames + burn_in
    states = start_cholesky @ rng.standard_normal((channels, draws))
    samples = np.empty((channels, draws, total))
    for step in range(total):
        states = operator @ states + noise_cholesky @ rng.standard_normal(
            (channels, draws))
        samples[:, :, step] = states
    samples = samples[:, :, burn_in:]                       # (C, draws, T)
    components = projector.shape[1]
    max_lag = max([tau] + [tau + lag for lag in history_lags])
    accumulator = np.zeros((max_lag + 1, components, components))
    counts = np.zeros(max_lag + 1, dtype=np.int64)
    for draw_index in range(draws):
        series = np.ascontiguousarray(samples[:, draw_index, :].T)  # (T, C)
        windows = np.lib.stride_tricks.sliding_window_view(
            series, embed_width, axis=0).transpose(0, 2, 1)          # (W, m, C)
        occurrences = np.empty((len(windows), components))
        for start in range(0, len(windows), chunk):
            stop = min(start + chunk, len(windows))
            block = np.ascontiguousarray(
                windows[start:stop].reshape(stop - start, -1))
            occurrences[start:stop] = block @ projector
        occurrences -= occurrences.mean(axis=0, keepdims=True)
        for k in range(max_lag + 1):
            a = occurrences[k:]
            b = occurrences[: len(occurrences) - k]
            accumulator[k] += a.T @ b
            counts[k] += len(a)
    empirical = accumulator / counts[:, None, None]
    return {"empirical_rz": empirical, "draws": draws,
            "frames_per_draw": frames, "burn_in": burn_in}


def _self_check_empirical(seed: int = 7) -> dict[str, Any]:
    """Tight validation of the analytic R_Z on a fast-mixing synthetic VAR."""
    rng = np.random.default_rng(seed)
    channels, components, embed_width = 6, 3, 8
    operator = 0.75 * np.eye(channels) + 0.1 * rng.standard_normal(
        (channels, channels))
    radius = float(np.abs(np.linalg.eigvals(operator)).max())
    if radius >= 0.95:
        operator *= 0.9 / radius
    noise = rng.standard_normal((channels, channels))
    covariance = (noise @ noise.T) * 0.05 + 0.1 * np.eye(channels)
    projector = rng.standard_normal(
        (embed_width * channels, components)) * 0.1
    analytic = AnalyticProjection(operator, covariance, projector, embed_width)
    check = _empirical_check(
        operator, covariance, projector, embed_width, frames=6000,
        seed=seed + 1, tau=2, history_lags=[2, 4, 6], draws=8, burn_in=500)
    rz_empirical = check["empirical_rz"]
    rz_analytic = analytic.autocovariance(len(rz_empirical) - 1)
    shared = min(len(rz_analytic), len(rz_empirical))
    rz_analytic = rz_analytic[:shared]
    rz_empirical = rz_empirical[:shared]
    raw = float(np.linalg.norm(rz_analytic - rz_empirical)
                / max(np.linalg.norm(rz_empirical), 1e-30))
    normalized = float(np.linalg.norm(
        rz_analytic / np.trace(rz_analytic[0])
        - rz_empirical / np.trace(rz_empirical[0]))
        / max(np.linalg.norm(rz_empirical / np.trace(rz_empirical[0])), 1e-30))
    gains = analytic.oracle_gains(2, [2, 4, 6])
    return {
        "definition": (
            "fast-mixing random VAR (spectral radius "
            f"{float(np.abs(np.linalg.eigvals(operator)).max()):.3f}), random "
            "projector; analytic vs pooled empirical autocovariance"),
        "autocovariance_relative_error": raw,
        "autocovariance_trace_normalized_relative_error": normalized,
        "oracle_delta_nll": gains["oracle_delta_nll"],
    }


def _self_check_high_conditioning(seed: int = 11) -> dict[str, Any]:
    """Stress test beyond the identity case: near-deterministic VAR, narrow
    window, high joint condition number.  Compares the subtraction route and
    the Cholesky route against conditional gains estimated from pooled draws.
    """
    rng = np.random.default_rng(seed)
    channels = 3
    operator = 0.9 * np.eye(channels) + 0.05 * rng.standard_normal(
        (channels, channels))
    radius = float(np.abs(np.linalg.eigvals(operator)).max())
    if radius >= 0.98:
        operator *= 0.95 / radius
    noise = rng.standard_normal((channels, channels))
    covariance = 1e-6 * (noise @ noise.T) + 1e-8 * np.eye(channels)
    embed_width, components = 2, 2
    projector = rng.standard_normal(
        (embed_width * channels, components)) * 0.5
    analytic = AnalyticProjection(operator, covariance, projector, embed_width)
    tau, history_lags = 1, [1, 2]
    cholesky_route = analytic.cholesky_conditional_blocks(tau, history_lags)
    subtraction_route = analytic._conditional_blocks(tau, history_lags)
    def gains(sigma0, sigma_h):
        return (float(np.trace(sigma0 - sigma_h)),
                float(0.5 * (_logdet(sigma0) - _logdet(sigma_h))))
    chol_gains = gains(cholesky_route["sigma0"], cholesky_route["sigma_h"])
    sub_gains = gains(subtraction_route[0], subtraction_route[1])
    # ground truth from pooled stationary draws
    check = _empirical_check(
        operator, covariance, projector, embed_width, frames=4000,
        seed=seed + 1, tau=tau, history_lags=history_lags, draws=24,
        burn_in=800)
    rz = check["empirical_rz"]
    components_k = rz[0].shape[0]
    r0_inv = np.linalg.inv(rz[0])
    index_lags = [0] + list(history_lags)
    n = len(index_lags)
    sigma_a = np.empty((n * components_k, n * components_k))
    for a, i in enumerate(index_lags):
        for b, j in enumerate(index_lags):
            block = rz[abs(i - j)]
            if i > j:
                block = block.T
            sigma_a[a * components_k:(a + 1) * components_k,
                    b * components_k:(b + 1) * components_k] = block
    sigma_y_a = np.concatenate(
        [rz[tau]] + [rz[tau + lag] for lag in history_lags], axis=1)
    sigma0_emp = rz[0] - rz[tau] @ r0_inv @ rz[tau].T
    sigma_h_emp = rz[0] - sigma_y_a @ np.linalg.solve(sigma_a, sigma_y_a.T)
    empirical_gains = gains(sigma0_emp, sigma_h_emp)
    def relative(value, reference):
        return float(abs(value - reference)
                     / max(abs(reference), 1e-12))
    return {
        "definition": (
            "near-deterministic VAR (noise scale 1e-6), embed_width 2, "
            "joint condition number reported; ground truth from pooled draws"),
        "joint_min_eigenvalue": cholesky_route["joint_min_eigenvalue"],
        "joint_max_eigenvalue": cholesky_route["joint_max_eigenvalue"],
        "joint_relative_min_eigenvalue": cholesky_route[
            "joint_relative_min_eigenvalue"],
        "cholesky_jitter_escalations": cholesky_route["jitter_escalations"],
        "cholesky_delta_mse": chol_gains[0],
        "subtraction_delta_mse": sub_gains[0],
        "empirical_delta_mse": empirical_gains[0],
        "cholesky_delta_nll": chol_gains[1],
        "subtraction_delta_nll": sub_gains[1],
        "empirical_delta_nll": empirical_gains[1],
        "cholesky_mse_relative_error_vs_empirical": relative(
            chol_gains[0], empirical_gains[0]),
        "subtraction_mse_relative_error_vs_empirical": relative(
            sub_gains[0], empirical_gains[0]),
        "cholesky_nll_relative_error_vs_empirical": relative(
            chol_gains[1], empirical_gains[1]),
        "subtraction_nll_relative_error_vs_empirical": relative(
            sub_gains[1], empirical_gains[1]),
    }


def _self_check_markov_identity(
    operator: np.ndarray, covariance: np.ndarray,
) -> dict[str, float]:
    """Exact check: Z_t = X_t (m=1, identity) is Markov, so gains are zero."""
    identity = np.eye(operator.shape[0])
    analytic = AnalyticProjection(operator, covariance, identity, 1)
    gains = analytic.oracle_gains(2, [1, 2, 3])
    return {
        "oracle_delta_nll": gains["oracle_delta_nll"],
        "oracle_delta_mse": gains["oracle_delta_mse"],
        "markov_defect_max": analytic.markov_defects(3)["max"],
        "retention": analytic.retention(),
    }


def main() -> None:
    args = _parse_args()
    data_root = args.data_root.resolve()
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    rows = {r["sample_id"]: r for r in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    if args.sample_id not in rows:
        raise SystemExit(f"{args.sample_id} is absent from the manifest")
    recording = _load_recording_local(data_root, rows[args.sample_id])
    split = split_raw_time(
        recording["calcium"], recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    operator, covariance = _fit_var1(recording["calcium"])
    spectral_radius = float(np.abs(np.linalg.eigvals(operator)).max())

    output: dict[str, Any] = {
        "schema": "toyoshima_analytic_projection_oracle_v1",
        "self_check_markov_identity": _self_check_markov_identity(
            operator, covariance),
        "self_check_empirical_autocovariance": _self_check_empirical(),
        "self_check_high_conditioning": _self_check_high_conditioning(),
        "sample": {"sample_id": args.sample_id,
                   "frames": int(recording["calcium"].shape[1]),
                   "channels": int(recording["calcium"].shape[0])},
        "var1": {"spectral_radius": spectral_radius,
                 "stationary_trace": float(
                     np.trace(solve_discrete_lyapunov(operator, covariance)))},
        "widths": {},
        "config": {
            "lags_s": [float(tau) for tau in args.lags_s],
            "history_count": int(args.history_count),
            "markov_defect_lags": int(args.markov_defect_lags),
        },
    }
    simulated = None
    if args.simulated_json is not None and args.simulated_json.is_file():
        simulated = json.loads(args.simulated_json.read_text(encoding="utf-8"))

    print(f"VAR(1): channels {operator.shape[0]}, spectral radius "
          f"{spectral_radius:.4f}")

    for width in args.widths:
        width_key = str(int(width))
        variants: list[tuple[str, np.ndarray, list[str], dict[str, Any]]] = []
        coefficients, basis_names, basis_record = _fit_single_recording_basis(
            split.train_calcium, recording["names"], int(width),
            int(profile["components"]), args.seed, args.rica_max_iter)
        variants.append(("refit_train_prefix", coefficients, basis_names,
                         basis_record))
        if int(width) == int(profile["embed_width"]):
            mat = scipy.io.loadmat(
                (ROOT / profile["basis_mat"]).resolve(),
                variable_names=["coeffEmbed2", "strNamesOrdered"])
            frozen = np.asarray(mat["coeffEmbed2"], dtype=np.float64)
            frozen_names = [str(x[0]) for x in mat["strNamesOrdered"].ravel()]
            variants.append(("frozen_reference", frozen, frozen_names, {
                "mode": "all_cohort_frozen_reference",
                "embed_width_frames": int(frozen.shape[1])}))

        entry: dict[str, Any] = {"basis_variants": {}}
        for variant_name, coefficients, basis_names, basis_record in variants:
            shared_names, projector, rank, condition, _ = shared_basis_projection(
                coefficients, basis_names, (recording["names"],))
            if rank < coefficients.shape[0]:
                entry["basis_variants"][variant_name] = {
                    "status": "projection_rank_deficient"}
                continue
            channel_index = [recording["names"].index(name) for name in shared_names]
            sub_operator = operator[np.ix_(channel_index, channel_index)]
            sub_covariance = covariance[np.ix_(channel_index, channel_index)]
            analytic = AnalyticProjection(
                sub_operator, sub_covariance, projector, int(width))

            variant_entry: dict[str, Any] = {
                "basis": dict(basis_record, shared_channel_count=len(shared_names),
                              projection_rank=int(rank)),
                "retention": analytic.retention(),
                "markov_defect": analytic.markov_defects(
                    args.markov_defect_lags),
                "lumpability_defect": analytic.lumpability_defect(),
                "oracle": {},
                "history_analysis": {},
            }
            tau_values = [nearest_native_lag(recording["dt_s"], tau)[0]
                          for tau in args.lags_s]
            for requested, tau in zip(args.lags_s, tau_values):
                unit_history = list(range(1, args.history_count + 1))
                spaced_history = [tau * step
                                  for step in range(1, args.history_count + 1)]
                variant_entry["oracle"][f"{requested:g}"] = {
                    "unit_lag_history": analytic.oracle_gains(
                        tau, unit_history),
                    "tau_spaced_history": analytic.oracle_gains(
                        tau, spaced_history),
                }
                variant_entry["history_analysis"][f"{requested:g}"] = {
                    "innovation": analytic.innovation_analysis(
                        tau, spaced_history),
                    "linear_history_curve": analytic.linear_history_curve(
                        tau, spaced_history),
                    "covariance_audit": analytic.covariance_audit(
                        tau, spaced_history),
                }
            # A3b: joint multi-horizon predictive-state oracle
            if args.multi_horizon_s is None:
                multi_requested = list(args.lags_s)
            else:
                multi_requested = list(args.multi_horizon_s)
            multi_frames = [
                nearest_native_lag(recording["dt_s"], tau)[0]
                for tau in multi_requested]
            multi_spaced_history = [
                max(multi_frames) * step
                for step in range(1, args.history_count + 1)]
            joint = analytic.joint_history_analysis(
                multi_frames, multi_spaced_history)
            variant_entry["multi_horizon"] = {
                "requested_horizons_s": [float(tau) for tau in multi_requested],
                "time_index_map": {
                    "dt_s": float(recording["dt_s"]),
                    "future_frames": [int(tau) for tau in multi_frames],
                    "future_actual_s": [
                        float(tau * recording["dt_s"]) for tau in multi_frames],
                    "history_frames": [int(lag) for lag in multi_spaced_history],
                    "history_actual_s": [
                        float(lag * recording["dt_s"])
                        for lag in multi_spaced_history],
                    "rounding": (
                        "frames = floor(requested_s / dt_s + 0.5); history is "
                        "spaced at the largest horizon by history_count steps"),
                },
                "analysis": joint,
            }
            print(f"      A3b joint [{', '.join(f'{t:g}s' for t in multi_requested)}]: "
                  f"weighted MSE {joint['total_mse_gain_weighted']:.6f}, "
                  f"joint I {joint['joint_information_nats']:.4f} nats, "
                  f"r* weighted {joint['min_rank_for_residual']['mse_epsilon_0.05']}, "
                  f"all-horizons {joint['all_horizons_min_rank']['all_horizons_epsilon_0.05']}, "
                  f"max single-horizon r* {joint['max_single_horizon_r_star']}")
            for horizon in joint["rank_curve"]["4"]["per_horizon"]:
                pass

            # built-in numerical validation on pooled stationary draws
            tau_check = tau_values[0]
            check = _empirical_check(
                sub_operator, sub_covariance, projector, int(width),
                args.validation_frames, args.seed + 13, tau_check,
                [tau_check * step for step in range(1, args.history_count + 1)],
                draws=args.validation_draws, chunk=256)
            rz_analytic = analytic.autocovariance(
                max([tau_check * args.history_count, tau_check]))
            rz_empirical = check["empirical_rz"]
            shared_lags = min(len(rz_analytic), len(rz_empirical))
            raw_error = float(np.linalg.norm(
                rz_analytic[:shared_lags] - rz_empirical[:shared_lags])
                / max(np.linalg.norm(rz_empirical[:shared_lags]), 1e-30))
            scale_a = float(np.trace(rz_analytic[0]))
            scale_e = float(np.trace(rz_empirical[0]))
            normalized_error = float(np.linalg.norm(
                rz_analytic[:shared_lags] / scale_a
                - rz_empirical[:shared_lags] / scale_e)
                / max(np.linalg.norm(rz_empirical[:shared_lags] / scale_e),
                      1e-30))
            variant_entry["validation"] = {
                "autocovariance_relative_error": raw_error,
                "autocovariance_trace_normalized_relative_error":
                    normalized_error,
                "draws": check["draws"],
                "frames_per_draw": check["frames_per_draw"],
                "burn_in": check["burn_in"],
                "note": (
                    "pooled stationary draws; residual error is Monte Carlo "
                    "plus the near-marginal mixing time, not model error"),
            }
            entry["basis_variants"][variant_name] = variant_entry
            print(f"\n== width {width} [{variant_name}]: "
                  f"shared {len(shared_names)}, retention "
                  f"{variant_entry['retention']:.4f}, "
                  f"lumpability defect "
                  f"{variant_entry['lumpability_defect']['ratio']:.4f}, "
                  f"markov defect max "
                  f"{variant_entry['markov_defect']['max']:.4f} "
                  f"(whitened "
                  f"{variant_entry['markov_defect']['whitened_max']:.4f}), "
                  f"R_Z check raw {raw_error:.2e} / normalized "
                  f"{normalized_error:.2e}")
            for requested, tau in zip(args.lags_s, tau_values):
                gains = variant_entry["oracle"][f"{requested:g}"]
                spaced = gains["tau_spaced_history"]
                print(f"   tau={requested:g}s ({tau} frames): oracle dMSE "
                      f"{spaced['oracle_delta_mse']:.6f} "
                      f"(norm {spaced['oracle_normalized_delta_mse']:.4f}) "
                      f"dNLL {spaced['oracle_delta_nll']:.4f} nats "
                      f"| unit-lag history dNLL "
                      f"{gains['unit_lag_history']['oracle_delta_nll']:.4f}")
                analysis = variant_entry["history_analysis"][f"{requested:g}"]
                innovation = analysis["innovation"]
                curve = analysis["linear_history_curve"]
                rho = innovation["canonical_correlations"]
                print(f"      canonical rho (top3) "
                      f"{[round(value, 3) for value in rho[:3]]}; "
                      f"I {innovation['information_nats']:.4f} nats "
                      f"(spectrum "
                      f"{innovation['information_from_spectrum_nats']:.4f}); "
                      f"min eig Sigma0 "
                      f"{innovation['sigma0_min_eigenvalue']:.2e}; "
                      f"r*(5% MSE) "
                      f"{curve['min_rank_for_residual']['mse_epsilon_0.05']}, "
                      f"r*(5% NLL) "
                      f"{curve['min_rank_for_residual']['nll_epsilon_0.05']} "
                      f"of {curve['max_useful_rank']}; "
                      f"reg/stable MSE "
                      f"{curve['regularized_over_stable_mse_ratio']:.3f}")
        output["widths"][width_key] = entry

    # comparison against the simulated ladder (same generator, finite capacity)
    if simulated is not None:
        comparison = {}
        for width_key, entry in output["widths"].items():
            sim_width = simulated.get("widths", {}).get(width_key, {})
            for variant_name, variant_entry in entry["basis_variants"].items():
                if "oracle" not in variant_entry:
                    continue
                sim_variant = sim_width.get("basis_variants", {}).get(
                    variant_name, {})
                rows_out = {}
                for tau_key, oracle_entry in variant_entry["oracle"].items():
                    simulated_real = None
                    simulated_null = []
                    sources = sim_variant.get("sources", {})
                    if "real" in sources:
                        contrast = sources["real"].get(tau_key, {}).get(
                            "contrasts", {}).get("delta_history", {})
                        if contrast:
                            simulated_real = {
                                "mse": contrast["mean_error"][
                                    "mean_nats_per_transition"],
                                "nll": contrast["nll"][
                                    "mean_nats_per_transition"],
                            }
                    for name, source in sources.items():
                        if not name.startswith("null"):
                            continue
                        contrast = source.get(tau_key, {}).get(
                            "contrasts", {}).get("delta_history", {})
                        if contrast:
                            simulated_null.append({
                                "mse": contrast["mean_error"][
                                    "mean_nats_per_transition"],
                                "nll": contrast["nll"][
                                    "mean_nats_per_transition"],
                            })
                    rows_out[tau_key] = {
                        "oracle_normalized_delta_mse": oracle_entry[
                            "tau_spaced_history"][
                                "oracle_normalized_delta_mse"],
                        "oracle_delta_mse": oracle_entry[
                            "tau_spaced_history"]["oracle_delta_mse"],
                        "simulated_real_delta_history": simulated_real,
                        "simulated_null_delta_history": simulated_null,
                    }
                comparison[f"{width_key}:{variant_name}"] = rows_out
        output["simulated_comparison"] = comparison

    output["note"] = (
        "Analytic oracle for the stationary Gaussian VAR(1) source under the "
        "same least-squares TDE-RICA projector; dNLL equals I(Z_{t+tau}; "
        "history | Z_t) for this linear-Gaussian null. The simulated ladder "
        "uses a finite-capacity estimator on finite draws, so it is expected "
        "to fall below the oracle."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, default=str)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
