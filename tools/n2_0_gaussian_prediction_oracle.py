#!/usr/bin/env python3
"""N2-0: exact H3a finite-circulant Gaussian prediction oracle.

Reconstructs the already frozen H3a spectrum and TDE-RICA projector from the
original training prefix, refusing to proceed unless both SHA-256 identities
match the accepted H3a report.  It does not draw trajectories or fit a VAR,
rSLDS, or KDA model.

The H3a Fourier synthesizer draws CN(0, S_k + 1e-12 I) interior rFFT
coefficients, then takes the real part at DC and Nyquist.  Those two endpoint
second moments are therefore half the complex covariance.  Lag covariances
below use the actual post-realification second moments, not the nominal
unmodified one-sided periodogram.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

HORIZONS = (8, 21, 30, 41)
WIDTH = 30
COMPONENTS = 14
HISTORY = 32
COVARIANCE_JITTER = 1e-12
PRIMARY_PINV_RTOL = 1e-10
PINV_SENSITIVITY_RTOLS = (1e-8, 1e-10, 1e-12)


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _psd_project(cross: np.ndarray) -> np.ndarray:
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    return (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
            ) @ np.conj(np.swapaxes(vectors, 1, 2))


def channel_major_taps(projector: np.ndarray, channels: int,
                       width: int) -> np.ndarray:
    """Return P[a, component, channel] for channel-major flattened windows."""
    projector = np.asarray(projector, dtype=np.float64)
    if projector.ndim != 2 or projector.shape[0] != channels * width:
        raise ValueError("projector must have shape (channels * width, components)")
    taps = np.stack([projector[a::width, :].T for a in range(width)])
    if taps.shape != (width, projector.shape[1], channels):
        raise ValueError("projector tap layout does not match channel-major contract")
    reshaped = projector.reshape(channels, width, projector.shape[1])
    if not np.array_equal(taps, reshaped.transpose(1, 2, 0)):
        raise AssertionError("channel-major tap view differs from frozen row layout")
    return taps


def effective_lag_covariances(
    one_sided_spectrum: np.ndarray,
    n_frames: int,
    max_abs_lag: int,
    *,
    jitter: float = COVARIANCE_JITTER,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return Gamma_X(lag) for |lag|<=max_abs_lag under the H3a synthesizer.

    `one_sided_spectrum` is the frozen PSD-projected S_k.  The generator uses
    S_k + jitter*I for Cholesky, and realifies endpoint Fourier draws by
    discarding their imaginary parts; their effective covariance is
    0.5*Re(S_k + jitter*I).  `irfft` then gives exactly
    Gamma(l) = N^-1 sum_k Q_k exp(+i omega_k l).
    """
    spectrum = np.asarray(one_sided_spectrum, dtype=np.complex128)
    if spectrum.ndim != 3 or spectrum.shape[0] != n_frames // 2 + 1:
        raise ValueError("spectrum must have shape (N//2+1, C, C)")
    if not 0 <= max_abs_lag < n_frames // 2:
        raise ValueError("requested lag range must be shorter than half the cycle")
    channels = spectrum.shape[1]
    if spectrum.shape[2] != channels:
        raise ValueError("cross-spectrum blocks must be square")
    effective = spectrum.copy()
    effective += jitter * np.eye(channels, dtype=np.complex128)[None, :, :]
    effective[0] = 0.5 * effective[0].real
    if n_frames % 2 == 0:
        effective[-1] = 0.5 * effective[-1].real
    circular = np.fft.irfft(effective, n=n_frames, axis=0)
    lags = {
        lag: np.asarray(circular[lag % n_frames], dtype=np.float64)
        for lag in range(-max_abs_lag, max_abs_lag + 1)
    }
    return lags, effective


def projected_covariance(
    left_taps: np.ndarray,
    left_indices: Sequence[int],
    right_taps: np.ndarray,
    right_indices: Sequence[int],
    base_lag: int,
    gamma: Mapping[int, np.ndarray],
) -> np.ndarray:
    """Contract tap blocks using Cov(X_{t+base+a}, X_{t+b})=Gamma(base+a-b)."""
    left_indices = np.asarray(left_indices, dtype=np.int64)
    right_indices = np.asarray(right_indices, dtype=np.int64)
    lag_grid = base_lag + left_indices[:, None] - right_indices[None, :]
    missing = sorted(set(map(int, lag_grid.ravel())) - set(gamma))
    if missing:
        raise ValueError(f"covariance lag(s) outside the frozen range: {missing}")
    raw_blocks = np.stack([gamma[int(lag)] for lag in lag_grid.ravel()])
    raw_blocks = raw_blocks.reshape(
        len(left_indices), len(right_indices), left_taps.shape[2],
        right_taps.shape[2])
    return np.einsum(
        "aic,abcf,bjf->ij", left_taps[left_indices], raw_blocks,
        right_taps[right_indices], optimize=True)


def psd_pseudoinverse(
    matrix: np.ndarray, rtol: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Rank-revealing symmetric PSD pseudoinverse with an explicit cutoff."""
    symmetric = (np.asarray(matrix, dtype=np.float64)
                 + np.asarray(matrix, dtype=np.float64).T) * 0.5
    values, vectors = np.linalg.eigh(symmetric)
    scale = max(float(values[-1]), 0.0)
    psd_tolerance = 1e-9 * max(scale, 1.0)
    if float(values[0]) < -psd_tolerance:
        raise np.linalg.LinAlgError(
            f"covariance has eigenvalue {values[0]:.6g} below PSD tolerance "
            f"{-psd_tolerance:.6g}")
    cutoff = rtol * scale
    keep = values > cutoff
    if not np.any(keep) and scale > 0.0:
        raise np.linalg.LinAlgError("pseudoinverse cutoff removed every positive mode")
    basis = vectors[:, keep]
    inverse = (basis / values[keep]) @ basis.T if np.any(keep) else np.zeros_like(symmetric)
    inverse_sqrt = ((basis / np.sqrt(values[keep])) @ basis.T
                    if np.any(keep) else np.zeros_like(symmetric))
    info: dict[str, float | int] = {
        "rank": int(np.count_nonzero(keep)),
        "dimension": int(matrix.shape[0]),
        "rtol": float(rtol),
        "cutoff": float(cutoff),
        "minimum_eigenvalue": float(values[0]),
        "maximum_eigenvalue": float(values[-1]),
        "psd_tolerance": float(psd_tolerance),
    }
    return inverse, inverse_sqrt, info


def split_future_only_components(
    raw: np.ndarray, taps: np.ndarray, horizon: int,
    current_end_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute K and Y for endpoint-indexed windows, using the frozen tap rule."""
    raw = np.asarray(raw, dtype=np.float64)
    ends = np.asarray(current_end_frames, dtype=np.int64)
    width, components, _ = taps.shape
    known = np.zeros((ends.size, components), dtype=np.float64)
    future = np.zeros_like(known)
    first_tap = max(0, width - horizon)
    for tap_index in range(width):
        frame = ends + horizon - width + 1 + tap_index
        contribution = raw[:, frame].T @ taps[tap_index].T
        if horizon < width and tap_index < first_tap:
            known += contribution
        else:
            future += contribution
    return known, future


def _assemble_occurrence_history(
    taps: np.ndarray, gamma: Mapping[int, np.ndarray], history: int,
) -> np.ndarray:
    components = taps.shape[1]
    count = history + 1
    covariance = np.empty((count * components, count * components), dtype=np.float64)
    all_taps = np.arange(taps.shape[0])
    cache: dict[int, np.ndarray] = {}
    for i in range(count):
        for j in range(count):
            offset = j - i
            if offset not in cache:
                cache[offset] = projected_covariance(
                    taps, all_taps, taps, all_taps, offset, gamma)
            covariance[i * components:(i + 1) * components,
                       j * components:(j + 1) * components] = cache[offset]
    return covariance


def _assemble_future_blocks(
    taps: np.ndarray, gamma: Mapping[int, np.ndarray], horizon: int,
    history: int,
) -> tuple[np.ndarray, np.ndarray]:
    width = taps.shape[0]
    first_tap = max(0, width - horizon)
    future_indices = np.arange(first_tap, width)
    all_taps = np.arange(width)
    components = taps.shape[1]
    sigma_yy = projected_covariance(
        taps, future_indices, taps, future_indices, 0, gamma)
    sigma_yf = np.empty((components, (history + 1) * components), dtype=np.float64)
    for q in range(history + 1):
        block = projected_covariance(
            taps, future_indices, taps, all_taps, horizon + q, gamma)
        sigma_yf[:, q * components:(q + 1) * components] = block
    return sigma_yy, sigma_yf


def _assemble_raw_history_covariance(
    width: int, channels: int, gamma: Mapping[int, np.ndarray],
) -> np.ndarray:
    """Covariance of raw X[t-29:t], in time-major frame order."""
    covariance = np.empty((width * channels, width * channels), dtype=np.float64)
    for i in range(width):
        for j in range(width):
            covariance[i * channels:(i + 1) * channels,
                       j * channels:(j + 1) * channels] = gamma[i - j]
    return (covariance + covariance.T) * 0.5


def _cross_future_raw_history(
    taps: np.ndarray, gamma: Mapping[int, np.ndarray], horizon: int,
) -> np.ndarray:
    """Covariance of Y_h with raw X[t-29:t], in time-major frame order."""
    width, components, channels = taps.shape
    future_indices = np.arange(max(0, width - horizon), width)
    cross = np.empty((components, width * channels), dtype=np.float64)
    for raw_index in range(width):
        block = np.zeros((components, channels), dtype=np.float64)
        for tap_index in future_indices:
            block += taps[tap_index] @ gamma[horizon + tap_index - raw_index]
        cross[:, raw_index * channels:(raw_index + 1) * channels] = block
    return cross


def _conditional_with_inverse(
    sigma_yy: np.ndarray, sigma_yf: np.ndarray, inverse_ff: np.ndarray,
) -> np.ndarray:
    conditional = sigma_yy - sigma_yf @ inverse_ff @ sigma_yf.T
    return (conditional + conditional.T) * 0.5


def _history_context(
    taps: np.ndarray, gamma: Mapping[int, np.ndarray], history: int,
    rtol: float,
) -> dict:
    """Factor shared (Z_t,...,Z_{t-history}) covariance once per cutoff."""
    sigma_ff = _assemble_occurrence_history(taps, gamma, history)
    sigma_ff = (sigma_ff + sigma_ff.T) * 0.5
    components = taps.shape[1]
    sigma_00 = sigma_ff[:components, :components]
    inv00, _, inv00_info = psd_pseudoinverse(sigma_00, rtol)
    invff, _, invff_info = psd_pseudoinverse(sigma_ff, rtol)
    if history:
        sigma_hh = sigma_ff[components:, components:]
        sigma_h0 = sigma_ff[components:, :components]
        sigma_0h = sigma_ff[:components, components:]
        schur_history = sigma_hh - sigma_h0 @ inv00 @ sigma_0h
        schur_history = (schur_history + schur_history.T) * 0.5
        inv_history, inv_sqrt_history, history_info = psd_pseudoinverse(
            schur_history, rtol)
        schur_min_eigenvalue = float(np.linalg.eigvalsh(schur_history)[0])
    else:
        schur_history = np.empty((0, 0), dtype=np.float64)
        inv_history = schur_history.copy()
        inv_sqrt_history = schur_history.copy()
        history_info = {"rank": 0, "dimension": 0, "rtol": float(rtol)}
        schur_min_eigenvalue = 0.0
    return {
        "sigma_ff": sigma_ff,
        "sigma_00": sigma_00,
        "inv00": inv00,
        "invff": invff,
        "inv_history": inv_history,
        "inv_sqrt_history": inv_sqrt_history,
        "schur_history": schur_history,
        "inv00_info": inv00_info,
        "invff_info": invff_info,
        "history_info": history_info,
        "schur_min_eigenvalue": schur_min_eigenvalue,
    }


def _history_oracle(
    taps: np.ndarray, gamma: Mapping[int, np.ndarray], horizon: int,
    history: int, rtol: float, context: dict | None = None,
    validate_contract: bool = True,
) -> dict:
    context = context or _history_context(taps, gamma, history, rtol)
    sigma_ff = context["sigma_ff"]
    inv00 = context["inv00"]
    invff = context["invff"]
    components = taps.shape[1]
    sigma_yy, sigma_yf = _assemble_future_blocks(taps, gamma, horizon, history)
    sigma_y0 = sigma_yf[:, :components]
    risk0_cov = _conditional_with_inverse(sigma_yy, sigma_y0, inv00)
    riskp_cov = _conditional_with_inverse(sigma_yy, sigma_yf, invff)
    risk0_min = float(np.linalg.eigvalsh(risk0_cov)[0])
    riskp_min = float(np.linalg.eigvalsh(riskp_cov)[0])
    risk0 = float(np.trace(risk0_cov))
    riskp = float(np.trace(riskp_cov))
    direct_gain = risk0 - riskp
    if history:
        sigma_0h = sigma_ff[:components, components:]
        conditional_cross = sigma_yf[:, components:] - sigma_y0 @ inv00 @ sigma_0h
        fwl_gain = float(np.trace(
            conditional_cross @ context["inv_history"] @ conditional_cross.T))
    else:
        fwl_gain = 0.0
    residual = float(abs(direct_gain - fwl_gain))
    support_residual = sigma_yf @ (
        np.eye(sigma_ff.shape[0]) - invff @ sigma_ff)
    joint = np.block([[sigma_yy, sigma_yf], [sigma_yf.T, sigma_ff]])
    joint = (joint + joint.T) * 0.5
    result = {
        "R0_current_occurrence": risk0,
        "R32_occurrence_history": riskp,
        "delta_oracle_direct": direct_gain,
        "delta_oracle_fwl": fwl_gain,
        "gain_fraction": direct_gain / risk0 if risk0 > 0.0 else None,
        "future_only_gain_is_zero": bool(
            abs(direct_gain) <= 1e-9 * max(risk0, 1.0)),
        "sigma_yy_trace": float(np.trace(sigma_yy)),
        "R0_conditional_min_eigenvalue": risk0_min,
        "R32_conditional_min_eigenvalue": riskp_min,
        "Sigma_FF_pseudoinverse": context["invff_info"],
        "Sigma_00_pseudoinverse": context["inv00_info"],
        "S_history_given_current_pseudoinverse": context["history_info"],
        "S_history_given_current_minimum_eigenvalue": (
            context["schur_min_eigenvalue"]),
        "FWL_vs_direct_gain_absolute_error": residual,
        "joint_covariance_cross_column_space_relative_residual": float(
            np.linalg.norm(support_residual)
            / max(np.linalg.norm(sigma_yf), 1e-300)),
        "joint_covariance_minimum_eigenvalue": float(np.linalg.eigvalsh(joint)[0]),
    }
    if validate_contract:
        if direct_gain < -1e-8 * max(risk0, 1.0):
            raise AssertionError(f"nested oracle gain is negative: {direct_gain}")
        if direct_gain > risk0 + 1e-8 * max(risk0, 1.0):
            raise AssertionError("history gain exceeds current-only future risk")
        if residual > 1e-7 * max(abs(direct_gain), risk0, 1.0):
            raise AssertionError(f"direct and FWL gains disagree: {residual}")
    return result


def _trace_projected_spectrum(
    taps: np.ndarray, spectrum: np.ndarray, n_frames: int,
    *, jitter: float, realified_endpoints: bool,
) -> float:
    channels = taps.shape[2]
    adjusted = np.asarray(spectrum, dtype=np.complex128).copy()
    if jitter:
        adjusted += jitter * np.eye(channels)[None, :, :]
    weights = np.full(adjusted.shape[0], 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0
    if realified_endpoints:
        weights[[0, -1]] *= 0.5
    omega = 2.0 * np.pi * np.arange(adjusted.shape[0]) / n_frames
    transfer = np.einsum(
        "ka,aic->kic", np.exp(1j * omega[:, None] * np.arange(taps.shape[0])[None, :]),
        taps, optimize=True)
    projected = np.einsum(
        "kic,kcd,kjd->kij", transfer, adjusted, transfer.conj(), optimize=True)
    return float(np.sum(weights * np.trace(projected, axis1=1, axis2=2).real)
                 / n_frames)


def _sensitivity_all(
    taps: np.ndarray, gamma: Mapping[int, np.ndarray],
    horizons: Sequence[int], history: int, rtols: Sequence[float],
) -> dict[str, list[dict]]:
    output = {str(horizon): [] for horizon in horizons}
    for rtol in rtols:
        context = _history_context(taps, gamma, history, rtol)
        for horizon in horizons:
            result = _history_oracle(
                taps, gamma, horizon, history, rtol, context=context,
                validate_contract=False)
            output[str(horizon)].append({
                "rtol": float(rtol),
                "R0": result["R0_current_occurrence"],
                "R32": result["R32_occurrence_history"],
                "delta": result["delta_oracle_direct"],
                "G": result["gain_fraction"],
                "FWL_vs_direct_gain_absolute_error": (
                    result["FWL_vs_direct_gain_absolute_error"]),
                "risk_ordered": (
                    result["R32_occurrence_history"]
                    <= result["R0_current_occurrence"] + 1e-8
                    * max(result["R0_current_occurrence"], 1.0)),
                "gain_nonnegative": result["delta_oracle_direct"] >= (
                    -1e-8 * max(result["R0_current_occurrence"], 1.0)),
                "rank_F": result["Sigma_FF_pseudoinverse"]["rank"],
                "rank_S": result["S_history_given_current_pseudoinverse"]["rank"],
            })
    return output


def _load_h3a_inputs(args: argparse.Namespace) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict]:
    from analytic_projection_oracle import (
        _fit_single_recording_basis, _load_recording_local)
    from toyoshima_transfer import shared_basis_projection, split_raw_time

    contract_path = args.h3a_report.resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    frozen = contract["frozen_versions"]
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    data_root = args.data_root.resolve()
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    if args.sample_id not in rows:
        raise KeyError(f"sample {args.sample_id!r} is absent from manifest")
    recording = _load_recording_local(data_root, rows[args.sample_id])
    raw = np.asarray(recording["calcium"], dtype=np.float64)
    split = split_raw_time(
        raw, recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    coefficients, names, fit_metadata = _fit_single_recording_basis(
        split.train_calcium, recording["names"], args.width,
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank, condition, projection_metadata = shared_basis_projection(
        coefficients, names, (recording["names"],))
    projector_sha = _sha256_array(projector)
    if projector_sha != frozen["projector_sha256"]:
        raise RuntimeError(
            "deterministic TDE-RICA reconstruction does not match the frozen "
            f"projector SHA: {projector_sha} != {frozen['projector_sha256']}")
    train_frames = int(contract["internal_calibration"].get(
        "train_frames", split.train_calcium.shape[1]))
    if split.train_calcium.shape[1] != train_frames:
        raise RuntimeError(
            f"training prefix changed: {split.train_calcium.shape[1]} != "
            f"frozen {train_frames}")
    if raw.shape[1] != 6000 or raw.shape[0] != 50:
        raise RuntimeError(f"unexpected H3a raw shape {raw.shape}; expected (50, 6000)")
    centred = raw[:, :train_frames] - raw[:, :train_frames].mean(axis=1, keepdims=True)
    padded = np.zeros((raw.shape[0], raw.shape[1]), dtype=np.float64)
    padded[:, :train_frames] = centred
    fourier = np.fft.rfft(padded, axis=1)
    spectrum = _psd_project(np.einsum(
        "cf,df->fcd", fourier, np.conj(fourier)) / train_frames)
    spectrum_sha = _sha256_array(spectrum)
    if spectrum_sha != frozen["spectrum_sha256"]:
        raise RuntimeError(
            "reconstructed H3a spectrum does not match its frozen SHA: "
            f"{spectrum_sha} != {frozen['spectrum_sha256']}")
    if int(profile["components"]) != COMPONENTS:
        raise RuntimeError(f"unexpected component count {profile['components']}")
    if projector.shape != (raw.shape[0] * args.width, COMPONENTS):
        raise RuntimeError(f"unexpected frozen projector shape {projector.shape}")
    metadata = {
        "h3a_report": str(contract_path),
        "spectrum_sha256": spectrum_sha,
        "projector_sha256": projector_sha,
        "spectrum_shape": list(spectrum.shape),
        "projector_shape": list(projector.shape),
        "train_frames": int(train_frames),
        "raw_shape_channels_frames": list(raw.shape),
        "split_train_frames": int(split.train_calcium.shape[1]),
        "projector_rank": int(rank),
        "projector_condition": float(condition),
        "frozen_projector_condition": float(frozen["projector_condition"]),
        "fit_metadata": fit_metadata,
        "shared_channels": list(shared),
        "projection_metadata": projection_metadata,
        "reconstruction_note": (
            "No frozen numeric H3a spectrum/projector array was archived; both "
            "were deterministically reconstructed from the original training "
            "prefix and accepted code path, then SHA-256 matched before use. "
            "This is not a new basis selection."
        ),
    }
    return recording, raw, projector, spectrum, metadata


def _sample_identities(raw: np.ndarray, projector: np.ndarray,
                       taps: np.ndarray) -> dict:
    channels, n_frames = raw.shape
    width, components, _ = taps.shape
    windows = np.stack([
        raw[:, start:start + width].reshape(-1)
        for start in range(n_frames - width + 1)
    ])
    direct = windows @ projector
    tap_projection = np.zeros_like(direct)
    for tap_index in range(width):
        tap_projection += raw[:, tap_index:tap_index + direct.shape[0]].T @ taps[tap_index].T
    projection_error = float(np.max(np.abs(direct - tap_projection)))
    if projection_error > 5e-12:
        raise AssertionError(f"channel-major projection identity failed: {projection_error}")
    split_errors = {}
    for horizon in HORIZONS:
        ends = np.arange(width - 1, n_frames - horizon)
        known, future = split_future_only_components(raw, taps, horizon, ends)
        target = direct[ends + horizon - (width - 1)]
        error = float(np.max(np.abs(target - known - future)))
        split_errors[str(horizon)] = {
            "valid_origins": int(ends.size),
            "max_abs_Z_equals_K_plus_Y": error,
            "known_raw_frame_count": int(max(width - horizon, 0)),
            "future_raw_frame_count": int(min(horizon, width)),
        }
        if error > 5e-12:
            raise AssertionError(f"Z=K+Y identity failed at h={horizon}: {error}")
    return {
        "channel_major_projection_max_abs_error": projection_error,
        "projection_rows_match_Pa_layout": True,
        "projection_window_count": int(direct.shape[0]),
        "future_only_decomposition": split_errors,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--h3a-report", type=Path, default=(
        ROOT / "results" / "closure" / "h3" / "h3a_b500_calibration.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--history", type=int, default=HISTORY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--pinv-rtol", type=float, default=PRIMARY_PINV_RTOL)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if args.width != WIDTH or args.history != HISTORY:
        raise ValueError("this frozen N2-0 contract requires width=30 and history=32")
    if args.pinv_rtol <= 0.0:
        raise ValueError("--pinv-rtol must be positive")

    recording, raw, projector, spectrum, provenance = _load_h3a_inputs(args)
    channels, n_frames = raw.shape
    taps = channel_major_taps(projector, channels, args.width)
    required_max_lag = max(HORIZONS) + args.history + (args.width - 1)
    gamma, effective_rfft = effective_lag_covariances(
        spectrum, n_frames, required_max_lag)
    spectral_symmetry_error = max(
        float(np.max(np.abs(gamma[-lag] - gamma[lag].T)))
        for lag in range(1, required_max_lag + 1))
    if spectral_symmetry_error > 2e-11:
        raise AssertionError(f"Gamma(-lag)=Gamma(lag)^T failed: {spectral_symmetry_error}")

    projection_checks = _sample_identities(raw, projector, taps)
    history_context = _history_context(
        taps, gamma, args.history, args.pinv_rtol)
    sigma_ff = history_context["sigma_ff"]
    sigma_zz0 = projected_covariance(
        taps, np.arange(args.width), taps, np.arange(args.width), 0, gamma)
    ff0_error = float(np.max(np.abs(
        sigma_ff[:taps.shape[1], :taps.shape[1]] - sigma_zz0)))
    if ff0_error > 2e-12:
        raise AssertionError("current occurrence block differs from Gamma_Z(0)")

    raw_history_cov = _assemble_raw_history_covariance(args.width, channels, gamma)
    raw_history_inverse, _, raw_history_pinv_info = psd_pseudoinverse(
        raw_history_cov, args.pinv_rtol)
    horizons = {}
    sigma_yf_blocks = []
    for horizon in HORIZONS:
        result = _history_oracle(
            taps, gamma, horizon, args.history, args.pinv_rtol,
            context=history_context)
        sigma_yy, sigma_yf = _assemble_future_blocks(
            taps, gamma, horizon, args.history)
        sigma_yu = _cross_future_raw_history(taps, gamma, horizon)
        raw_support_residual = sigma_yu - (
            sigma_yu @ raw_history_inverse @ raw_history_cov)
        raw_support_relative = float(
            np.linalg.norm(raw_support_residual)
            / max(np.linalg.norm(sigma_yu), 1e-300))
        if raw_support_relative > 1e-8:
            raise np.linalg.LinAlgError(
                f"raw-history cross covariance violates column-space condition at h={horizon}")
        raw_conditional = _conditional_with_inverse(
            sigma_yy, sigma_yu, raw_history_inverse)
        raw_conditional_min = float(np.linalg.eigvalsh(raw_conditional)[0])
        if raw_conditional_min < -1e-8 * max(float(np.trace(sigma_yy)), 1.0):
            raise np.linalg.LinAlgError(
                f"raw-history conditional covariance is not PSD at h={horizon}")
        result["R_raw_history_full_X_t_minus_29_to_t"] = float(
            np.trace(raw_conditional))
        result["raw_history_pseudoinverse"] = {
            **raw_history_pinv_info,
            "conditional_minimum_eigenvalue": raw_conditional_min,
            "cross_column_space_relative_residual": raw_support_relative,
        }
        result["R_raw_le_R0"] = bool(
            result["R_raw_history_full_X_t_minus_29_to_t"]
            <= result["R0_current_occurrence"]
            + 1e-8 * max(result["R0_current_occurrence"], 1.0))
        if not result["R_raw_le_R0"]:
            raise AssertionError(f"raw-history risk exceeds R0 at h={horizon}")
        if horizon >= args.width:
            result["sigma_yy_max_abs_vs_Gamma_Z0"] = float(
                np.max(np.abs(sigma_yy - sigma_zz0)))
            result["sigma_yy_equals_Gamma_Z0"] = (
                result["sigma_yy_max_abs_vs_Gamma_Z0"] <= 2e-12)
            if not result["sigma_yy_equals_Gamma_Z0"]:
                raise AssertionError(f"full-window target identity failed at h={horizon}")
        else:
            result["sigma_yy_max_abs_vs_Gamma_Z0"] = None
            result["sigma_yy_equals_Gamma_Z0"] = None
        horizons[str(horizon)] = result
        sigma_yf_blocks.append(sigma_yf)

    # Rank-threshold sensitivity uses the same frozen covariance and no ridge.
    sensitivity = _sensitivity_all(
        taps, gamma, HORIZONS, args.history, PINV_SENSITIVITY_RTOLS)

    # White raw Gaussian control with H3a's effective lag-zero channel covariance.
    white_gamma = {lag: np.zeros((channels, channels), dtype=np.float64)
                   for lag in range(-required_max_lag, required_max_lag + 1)}
    white_gamma[0] = gamma[0]
    white_context = _history_context(
        taps, white_gamma, args.history, args.pinv_rtol)
    white_control = {
        str(h): _history_oracle(taps, white_gamma, h, args.history,
                                args.pinv_rtol, context=white_context)
        for h in HORIZONS
    }


    # Multi-horizon future-only target Y=[Y_8;Y_21;Y_30;Y_41], equal weights.
    components = taps.shape[1]
    target_covariance = np.empty((len(HORIZONS) * components,
                                  len(HORIZONS) * components), dtype=np.float64)
    target_history = np.empty((len(HORIZONS) * components,
                               (args.history + 1) * components), dtype=np.float64)
    for i, horizon_i in enumerate(HORIZONS):
        target_history[i * components:(i + 1) * components] = sigma_yf_blocks[i]
        for j, horizon_j in enumerate(HORIZONS):
            left_indices = np.arange(max(0, args.width - horizon_i), args.width)
            right_indices = np.arange(max(0, args.width - horizon_j), args.width)
            block = projected_covariance(
                taps, left_indices, taps, right_indices,
                horizon_i - horizon_j, gamma)
            target_covariance[i * components:(i + 1) * components,
                              j * components:(j + 1) * components] = block
    joint_target_cov = np.block([[target_covariance, target_history],
                                 [target_history.T, sigma_ff]])
    joint_target_cov = (joint_target_cov + joint_target_cov.T) * 0.5
    multi_min_eigenvalue = float(np.linalg.eigvalsh(joint_target_cov)[0])
    multi_conditional = _conditional_with_inverse(
        target_covariance, target_history, history_context["invff"])
    multi_cond_min = float(np.linalg.eigvalsh(multi_conditional)[0])
    multi_support_residual = target_history - (
        target_history @ history_context["invff"] @ sigma_ff)
    multi_support_relative = float(
        np.linalg.norm(multi_support_residual)
        / max(np.linalg.norm(target_history), 1e-300))
    if multi_support_relative > 1e-8:
        raise np.linalg.LinAlgError(
            "multi-horizon cross-covariance violates Sigma_FF column-space condition")
    if multi_cond_min < -1e-8 * max(float(np.trace(target_covariance)), 1.0):
        raise np.linalg.LinAlgError("multi-horizon conditional covariance is not PSD")
    components_history = history_context["schur_history"].shape[0]
    sigma_0h = sigma_ff[:components, components:]
    inv00 = history_context["inv00"]
    C = target_history[:, components:] - target_history[:, :components] @ inv00 @ sigma_0h
    S_inv_sqrt = history_context["inv_sqrt_history"]
    S_info = history_context["history_info"]
    whitened_cross = C @ S_inv_sqrt
    predictive_gram = whitened_cross @ whitened_cross.T
    predictive_eigenvalues = np.maximum(np.linalg.eigvalsh(
        (predictive_gram + predictive_gram.T) * 0.5), 0.0)[::-1]
    joint_gain = float(np.sum(predictive_eigenvalues))
    predictive_eigenvalues_mean = predictive_eigenvalues / len(HORIZONS)
    multi_current_conditional = _conditional_with_inverse(
        target_covariance, target_history[:, :components], inv00)
    joint_gain_direct = float(np.trace(multi_current_conditional)
                              - np.trace(multi_conditional))
    joint_gain_sum = float(sum(horizons[str(h)]["delta_oracle_direct"]
                               for h in HORIZONS))
    if abs(joint_gain - joint_gain_direct) > 1e-7 * max(joint_gain, 1.0):
        raise AssertionError("joint predictive spectrum and Schur gain disagree")
    if abs(joint_gain - joint_gain_sum) > 1e-7 * max(joint_gain, 1.0):
        raise AssertionError("joint equal-weight MSE gain does not equal horizon gains")

    def summary_rank(epsilon: float) -> int:
        total = float(predictive_eigenvalues.sum())
        if total <= 1e-15:
            return 0
        return int(np.searchsorted(np.cumsum(predictive_eigenvalues),
                                   (1.0 - epsilon) * total, side="left") + 1)

    # Archive both the nominal G13 trace and the actual post-realification trace.
    nominal_trace = _trace_projected_spectrum(
        taps, spectrum, n_frames, jitter=0.0, realified_endpoints=False)
    effective_trace_formula = _trace_projected_spectrum(
        taps, spectrum, n_frames, jitter=COVARIANCE_JITTER,
        realified_endpoints=True)
    effective_trace_blocks = float(np.trace(sigma_zz0))
    trace_crosscheck_error = abs(effective_trace_formula - effective_trace_blocks)
    if trace_crosscheck_error > 2e-11:
        raise AssertionError(f"frequency/time Gamma_Z(0) mismatch: {trace_crosscheck_error}")
    nominal_trace_error = abs(nominal_trace - 0.22115088038122097)
    if nominal_trace_error > 2e-10:
        raise AssertionError(f"nominal H3a trace differs from G13: {nominal_trace_error}")

    report = {
        "schema": "n2_0_h3a_finite_circulant_gaussian_prediction_oracle_v1",
        "scope": {
            "source": "frozen H3a empirical-spectrum finite-circulant Gaussian reference",
            "not_run": ["Monte Carlo", "VAR fit", "rSLDS fit", "KDA fit", "real assimilation"],
            "target": "future-only Y_{t,h}, not total occurrence Z_{t+h}",
            "mean_handling": "H3a synthesizes zero-mean trajectories: the spectrum uses the demeaned training prefix and the generator does not add the empirical mean; all oracle risks use the centered-process covariance",
            "applied_map_role": "legacy 50x30 train-only RICA control under current channel-major E1 application",
            "projection_layout_status": "confirmed delay-major fit versus channel-major application mismatch",
            "canonical_interpretation": "withheld; original 300-frame MAT basis is primary paper-alignment reference",
        },
        "provenance": provenance,
        "contract": {
            "N_frames": int(n_frames),
            "raw_channels": int(channels),
            "width": int(args.width),
            "components": int(components),
            "history_offsets": list(range(args.history + 1)),
            "horizons": list(HORIZONS),
            "max_abs_lag_required": int(required_max_lag),
            "lag_range_computed": [-required_max_lag, required_max_lag],
            "pinv_rtol_primary": float(args.pinv_rtol),
            "pinv_rtol_sensitivity": list(PINV_SENSITIVITY_RTOLS),
        },
        "spectrum_convention": {
            "base_spectrum_sha256": provenance["spectrum_sha256"],
            "base_spectrum_shape": list(spectrum.shape),
            "synthesis_jitter": COVARIANCE_JITTER,
            "interior_second_moment": "S_k + 1e-12 I",
            "dc_nyquist_second_moment": "0.5 * Re(S_k + 1e-12 I), matching the H3a values[k] = values[k].real step",
            "effective_rfft_sha256": _sha256_array(effective_rfft),
            "gamma_definition": "Gamma_X(l) = N^-1 sum_{k=0}^{N-1} Q_k exp(+i 2pi k l/N), with Q from the actual H3a synthesizer",
            "gamma_negative_transpose_max_abs": spectral_symmetry_error,
            "nominal_full_endpoint_trace_GammaZ0": nominal_trace,
            "effective_post_realification_trace_GammaZ0_frequency": effective_trace_formula,
            "effective_post_realification_trace_GammaZ0_blocks": effective_trace_blocks,
            "effective_trace_vs_frequency_absolute_error": trace_crosscheck_error,
            "archive_G13_expected_trace": 0.22115088038122097,
            "effective_minus_archive_trace": effective_trace_blocks - 0.22115088038122097,
            "endpoint_realification_note": (
                "The archived G13 value is the nominal full-endpoint two-sided "
                "contraction. The H3a generator realifies complex DC/Nyquist "
                "draws, so N2-0 uses their actual half second moments. Both "
                "values are preserved here; the effective simulator covariance "
                "is the oracle target."
            ),
        },
        "projection_and_target_identities": projection_checks,
        "current_occurrence_covariance_trace": float(np.trace(sigma_zz0)),
        "current_occurrence_block_vs_GammaZ0_max_abs": ff0_error,
        "horizon_oracles": horizons,
        "pseudoinverse_sensitivity": sensitivity,
        "white_raw_gaussian_control": white_control,
        "multi_horizon_predictive_summary": {
            "horizon_order": list(HORIZONS),
            "target_dimension": int(len(HORIZONS) * components),
            "history_dimension_excluding_current": int(components_history),
            "risk_aggregation": (
                "stacked unweighted sum over horizon/component squared errors; "
                "the equal-horizon mean is the sum divided by four"
            ),
            "joint_history_gain_horizon_mean": joint_gain / len(HORIZONS),
            "joint_future_only_risk_given_current": float(np.trace(multi_current_conditional)),
            "joint_future_only_risk_given_history_0_to_32": float(np.trace(multi_conditional)),
            "joint_history_gain_from_predictive_eigenvalues": joint_gain,
            "joint_history_gain_direct": joint_gain_direct,
            "sum_single_horizon_gains": joint_gain_sum,
            "joint_gain_additivity_absolute_error": abs(joint_gain - joint_gain_sum),
            "joint_target_F_covariance_minimum_eigenvalue": multi_min_eigenvalue,
            "joint_conditional_covariance_minimum_eigenvalue": multi_cond_min,
            "multi_cross_column_space_relative_residual": multi_support_relative,
            "history_schur_pseudoinverse": S_info,
            "predictive_eigenvalues_descending_sum": predictive_eigenvalues.tolist(),
            "predictive_eigenvalues_descending_horizon_mean": (
                predictive_eigenvalues_mean.tolist()),
            "r_epsilon": {
                "epsilon_0.10": summary_rank(0.10),
                "epsilon_0.05": summary_rank(0.05),
                "epsilon_0.01": summary_rank(0.01),
            },
            "interpretation_limit": (
                "This is a finite-horizon linear predictive-summary rank under "
                "the frozen Gaussian covariance; it is not a recursive or "
                "autonomous state-space realization order."
            ),
        },
        "validation": {
            "projection_identity": True,
            "Z_equals_K_plus_Y": True,
            "lag_covariance_transpose_symmetry": True,
            "all_single_horizon_joint_covariances_psd": all(
                value["joint_covariance_minimum_eigenvalue"] >= -1e-8
                for value in horizons.values()),
            "Schur_and_FWL_gain_identity": all(
                value["FWL_vs_direct_gain_absolute_error"] <= 1e-7
                for value in horizons.values()),
            "nested_oracle_risks_ordered": all(
                value["R32_occurrence_history"] <= value["R0_current_occurrence"] + 1e-8
                for value in horizons.values()),
            "full_future_windows_equal_GammaZ0": all(
                horizons[str(h)]["sigma_yy_equals_Gamma_Z0"] is True
                for h in (30, 41)),
            "white_noise_future_only_gain_zero": all(
                value["future_only_gain_is_zero"] for value in white_control.values()),
            "raw_history_risk_le_current_occurrence": all(
                value["R_raw_le_R0"] for value in horizons.values()),
            "raw_history_cross_column_space_condition": all(
                value["raw_history_pseudoinverse"]["cross_column_space_relative_residual"] <= 1e-8
                for value in horizons.values()),
            "multi_horizon_joint_covariance_psd": multi_min_eigenvalue >= -1e-8,
            "cross_covariance_column_space_condition": all(
                value["joint_covariance_cross_column_space_relative_residual"] <= 1e-8
                for value in horizons.values()),
            "nominal_spectrum_trace_matches_G13": nominal_trace_error <= 2e-10,
            "effective_spectral_trace_matches_GammaZ0": trace_crosscheck_error <= 2e-11,
            "multi_horizon_spectrum_matches_direct_gain": (
                abs(joint_gain - joint_gain_direct) <= 1e-7 * max(joint_gain, 1.0)),
            "multi_horizon_cross_column_space_condition": multi_support_relative <= 1e-8,
        },
    }
    statuses = report["validation"]
    if not all(statuses.values()):
        raise AssertionError(f"one or more N2-0 validation gates failed: {statuses}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    json_path = args.outdir / "n2_0_h3a_gaussian_prediction_oracle.json"
    npz_path = args.outdir / "n2_0_h3a_gaussian_prediction_oracle_arrays.npz"
    np.savez_compressed(
        npz_path,
        lags=np.arange(-required_max_lag, required_max_lag + 1),
        gamma_x=np.stack([gamma[lag] for lag in range(-required_max_lag,
                                                       required_max_lag + 1)]),
        projector_taps=taps,
        horizon_order=np.asarray(HORIZONS),
        horizon_risks=np.asarray([[horizons[str(h)]["R0_current_occurrence"],
                                   horizons[str(h)]["R32_occurrence_history"],
                                   horizons[str(h)]["delta_oracle_direct"],
                                   horizons[str(h)]["gain_fraction"],
                                   horizons[str(h)]["R_raw_history_full_X_t_minus_29_to_t"]]
                                  for h in HORIZONS]),
        multi_horizon_predictive_eigenvalues=predictive_eigenvalues,
        multi_horizon_predictive_eigenvalues_horizon_mean=predictive_eigenvalues_mean,
    )
    report["artifacts"] = {
        "json": str(json_path),
        "npz": str(npz_path),
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "npz_size_bytes": int(npz_path.stat().st_size),
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")

    print("N2-0 H3a Gaussian prediction oracle")
    print(f"projection SHA verified: {provenance['projector_sha256']}")
    print(f"spectrum SHA verified:   {provenance['spectrum_sha256']}")
    print("h   R0*           R32*          Delta         G             R_raw*")
    for h in HORIZONS:
        r = horizons[str(h)]
        print(f"{h:<3d} {r['R0_current_occurrence']:.9f} "
              f"{r['R32_occurrence_history']:.9f} "
              f"{r['delta_oracle_direct']:.9f} "
              f"{r['gain_fraction']:.9f} "
              f"{r['R_raw_history_full_X_t_minus_29_to_t']:.9f}")
    print("validation:", statuses)
    print("effective versus archived tr Gamma_Z(0):",
          effective_trace_blocks, 0.22115088038122097)
    print("multi-horizon r_epsilon:",
          report["multi_horizon_predictive_summary"]["r_epsilon"])
    print(f"wrote {json_path}")
    print(f"wrote {npz_path}")


def main() -> None:
    _main()


if __name__ == "__main__":
    main()
