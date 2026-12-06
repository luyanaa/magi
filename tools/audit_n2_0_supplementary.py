#!/usr/bin/env python3
"""Read-only N2-0 audit of spectral rank, subspace sensitivity, and archives.

This tool does not generate trajectories or refit the frozen projector. It
reconstructs only the accepted empirical spectrum from the original training
prefix, verifies its frozen hash, then recomputes N2-0 quantities from the
archived lag covariance and projector taps.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import n2_0_gaussian_prediction_oracle as n2  # noqa: E402

SAMPLE_ID = "toyoshima_salt__1"
HORIZONS = n2.HORIZONS
WIDTH = n2.WIDTH
HISTORY = n2.HISTORY
RANK_CUTOFFS = (1e-8, 1e-10, 1e-12)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rank_summary(eigenvalues: np.ndarray) -> dict:
    values = np.asarray(eigenvalues, dtype=np.float64)
    top = np.maximum(values[:, -1], 0.0)
    second = np.maximum(values[:, -2], 0.0)
    ratios = second[top > 0.0] / top[top > 0.0]
    summary = {
        "frequency_bins": int(values.shape[0]),
        "matrix_dimension": int(values.shape[1]),
        "minimum_smallest_eigenvalue": float(values[:, 0].min()),
        "minimum_largest_eigenvalue": float(top.min()),
        "maximum_largest_eigenvalue": float(top.max()),
        "second_to_top_eigenvalue_ratio": {
            "median": float(np.median(ratios)),
            "maximum": float(ratios.max()),
            "p99": float(np.percentile(ratios, 99.0)),
        },
        "relative_cutoffs": {},
    }
    for cutoff in RANK_CUTOFFS:
        ranks = np.count_nonzero(values > cutoff * top[:, None], axis=1)
        unique, counts = np.unique(ranks, return_counts=True)
        summary["relative_cutoffs"][f"{cutoff:.0e}"] = {
            "minimum_rank": int(ranks.min()),
            "median_rank": float(np.median(ranks)),
            "maximum_rank": int(ranks.max()),
            "rank_histogram": {str(int(rank)): int(count)
                               for rank, count in zip(unique, counts)},
        }
    return summary


def _epsilon_rank(values: np.ndarray, epsilon: float) -> int:
    total = float(values.sum())
    if total <= 1e-15:
        return 0
    return int(np.searchsorted(np.cumsum(values), (1.0 - epsilon) * total,
                               side="left") + 1)


def _principal_angles(reference: np.ndarray, candidate: np.ndarray,
                      dimension: int) -> dict:
    ref = reference[:, :dimension]
    cand = candidate[:, :dimension]
    cosines = np.linalg.svd(ref.T @ cand, compute_uv=False)
    angles = np.rad2deg(np.arccos(np.clip(cosines, 0.0, 1.0)))
    return {
        "dimension": int(dimension),
        "maximum_principal_angle_degrees": float(angles.max()),
        "rms_principal_angle_degrees": float(np.sqrt(np.mean(angles ** 2))),
        "minimum_canonical_correlation": float(cosines.min()),
    }


def _predictive_summary(taps: np.ndarray, gamma: dict[int, np.ndarray],
                        rtol: float) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    context = n2._history_context(taps, gamma, HISTORY, rtol)
    components = taps.shape[1]
    target_history = np.empty((len(HORIZONS) * components,
                               (HISTORY + 1) * components), dtype=np.float64)
    target_covariance = np.empty((len(HORIZONS) * components,
                                  len(HORIZONS) * components), dtype=np.float64)
    future_indices = [np.arange(max(0, WIDTH - horizon), WIDTH)
                      for horizon in HORIZONS]
    for i, horizon in enumerate(HORIZONS):
        _, sigma_yf = n2._assemble_future_blocks(
            taps, gamma, horizon, HISTORY)
        target_history[i * components:(i + 1) * components] = sigma_yf
        for j, horizon_j in enumerate(HORIZONS):
            block = n2.projected_covariance(
                taps, future_indices[i], taps, future_indices[j],
                horizon - horizon_j, gamma)
            target_covariance[i * components:(i + 1) * components,
                              j * components:(j + 1) * components] = block
    target_covariance = (target_covariance + target_covariance.T) * 0.5
    sigma_ff = context["sigma_ff"]
    sigma_0h = sigma_ff[:components, components:]
    conditional_cross = (
        target_history[:, components:]
        - target_history[:, :components] @ context["inv00"] @ sigma_0h)
    whitened_cross = conditional_cross @ context["inv_sqrt_history"]
    predictive_gram = whitened_cross @ whitened_cross.T
    predictive_gram = (predictive_gram + predictive_gram.T) * 0.5
    eigenvalues = np.maximum(np.linalg.eigvalsh(predictive_gram), 0.0)[::-1]
    left_vectors, singular_values, right_vectors_t = np.linalg.svd(
        whitened_cross, full_matrices=False)
    right_vectors = right_vectors_t.T
    multi_current = n2._conditional_with_inverse(
        target_covariance, target_history[:, :components], context["inv00"])
    multi_history = n2._conditional_with_inverse(
        target_covariance, target_history, context["invff"])
    direct_gain = float(np.trace(multi_current) - np.trace(multi_history))
    summary = {
        "rtol": float(rtol),
        "rank_F": int(context["invff_info"]["rank"]),
        "rank_S": int(context["history_info"]["rank"]),
        "predictive_eigenvalues_descending": eigenvalues,
        "predictive_singular_values_descending": singular_values,
        "r_epsilon": {f"{epsilon:.2f}": _epsilon_rank(eigenvalues, epsilon)
                       for epsilon in (0.10, 0.05, 0.01)},
        "gain_from_eigenvalues": float(eigenvalues.sum()),
        "gain_direct": direct_gain,
        "left_vectors": left_vectors,
        "right_vectors": right_vectors,
        "target_history": target_history,
        "target_covariance": target_covariance,
        "context": context,
    }
    return summary, eigenvalues, left_vectors, right_vectors


def _recalculate_n2(report: dict, arrays: np.lib.npyio.NpzFile,
                    gamma: dict[int, np.ndarray], taps: np.ndarray) -> dict:
    context = n2._history_context(taps, gamma, HISTORY, 1e-10)
    raw_cov = n2._assemble_raw_history_covariance(
        WIDTH, taps.shape[2], gamma)
    raw_inverse, _, raw_info = n2.psd_pseudoinverse(raw_cov, 1e-10)
    risks = []
    max_fwl_error = 0.0
    for horizon in HORIZONS:
        result = n2._history_oracle(
            taps, gamma, horizon, HISTORY, 1e-10, context=context,
            validate_contract=False)
        sigma_yy, _ = n2._assemble_future_blocks(taps, gamma, horizon, HISTORY)
        sigma_yu = n2._cross_future_raw_history(taps, gamma, horizon)
        raw_risk = float(np.trace(n2._conditional_with_inverse(
            sigma_yy, sigma_yu, raw_inverse)))
        risks.append([
            result["R0_current_occurrence"],
            result["R32_occurrence_history"],
            result["delta_oracle_direct"],
            result["gain_fraction"],
            raw_risk,
        ])
        max_fwl_error = max(
            max_fwl_error, result["FWL_vs_direct_gain_absolute_error"])
    recalculated_risks = np.asarray(risks, dtype=np.float64)
    archived_risks = np.asarray(arrays["horizon_risks"], dtype=np.float64)
    json_risks = np.asarray([
        [report["horizon_oracles"][str(h)]["R0_current_occurrence"],
         report["horizon_oracles"][str(h)]["R32_occurrence_history"],
         report["horizon_oracles"][str(h)]["delta_oracle_direct"],
         report["horizon_oracles"][str(h)]["gain_fraction"],
         report["horizon_oracles"][str(h)][
             "R_raw_history_full_X_t_minus_29_to_t"]]
        for h in HORIZONS], dtype=np.float64)
    primary, eigenvalues, _, _ = _predictive_summary(taps, gamma, 1e-10)
    archived_eigenvalues = np.asarray(
        arrays["multi_horizon_predictive_eigenvalues"], dtype=np.float64)
    json_eigenvalues = np.asarray(
        report["multi_horizon_predictive_summary"][
            "predictive_eigenvalues_descending_sum"], dtype=np.float64)
    expected_order = np.asarray(HORIZONS, dtype=np.int64)
    checks = {
        "lag_grid_matches_contract": bool(np.array_equal(
            arrays["lags"], np.arange(-102, 103))),
        "horizon_order_matches_contract": bool(np.array_equal(
            arrays["horizon_order"], expected_order)),
        "recalculated_risks_match_npz": bool(np.allclose(
            recalculated_risks, archived_risks, rtol=1e-8, atol=1e-10)),
        "recalculated_risks_match_json": bool(np.allclose(
            recalculated_risks, json_risks, rtol=1e-8, atol=1e-10)),
        "recalculated_eigenvalues_match_npz": bool(np.allclose(
            eigenvalues, archived_eigenvalues, rtol=1e-8, atol=1e-10)),
        "recalculated_eigenvalues_match_json": bool(np.allclose(
            eigenvalues, json_eigenvalues, rtol=1e-8, atol=1e-10)),
        "all_primary_validation_gates_recorded_true": bool(
            all(report["validation"].values())),
    }
    return {
        "checks": checks,
        "maximum_risk_absolute_error_vs_npz": float(np.max(
            np.abs(recalculated_risks - archived_risks))),
        "maximum_risk_absolute_error_vs_json": float(np.max(
            np.abs(recalculated_risks - json_risks))),
        "maximum_predictive_eigenvalue_absolute_error_vs_npz": float(np.max(
            np.abs(eigenvalues - archived_eigenvalues))),
        "maximum_predictive_eigenvalue_absolute_error_vs_json": float(np.max(
            np.abs(eigenvalues - json_eigenvalues))),
        "maximum_primary_direct_FWL_error": float(max_fwl_error),
        "raw_history_covariance_rank": int(raw_info["rank"]),
        "recalculated_multi_horizon_gain": float(primary["gain_from_eigenvalues"]),
        "recalculated_multi_horizon_gain_direct": float(primary["gain_direct"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample-id", default=SAMPLE_ID)
    parser.add_argument("--report", type=Path, default=(
        ROOT / "results" / "closure" / "n2"
        / "n2_0_h3a_gaussian_prediction_oracle.json"))
    parser.add_argument("--arrays", type=Path, default=(
        ROOT / "results" / "closure" / "n2"
        / "n2_0_h3a_gaussian_prediction_oracle_arrays.npz"))
    parser.add_argument("--out", type=Path, default=(
        ROOT / "results" / "closure" / "n2"
        / "n2_0_supplementary_audit.json"))
    args = parser.parse_args()
    report_path = args.report.resolve()
    arrays_path = args.arrays.resolve()
    n2_report = json.loads(report_path.read_text(encoding="utf-8"))
    arrays = np.load(arrays_path, allow_pickle=False)

    data_root = args.data_root.resolve()
    manifest = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    if args.sample_id not in manifest:
        raise KeyError(f"sample {args.sample_id!r} is absent from manifest")
    raw_path = (data_root / manifest[args.sample_id]["calcium_file"]).resolve()
    raw = np.load(raw_path, allow_pickle=False).astype(np.float64)
    n_frames = int(n2_report["contract"]["N_frames"])
    train_frames = int(n2_report["provenance"]["train_frames"])
    if raw.shape != (int(n2_report["contract"]["raw_channels"]), n_frames):
        raise ValueError(f"raw data shape changed: {raw.shape}")
    if train_frames != int(n2_report["provenance"]["split_train_frames"]):
        raise ValueError("frozen training-prefix length is inconsistent in N2 JSON")
    centered = raw[:, :train_frames] - raw[:, :train_frames].mean(
        axis=1, keepdims=True)
    padded = np.zeros((raw.shape[0], n_frames), dtype=np.float64)
    padded[:, :train_frames] = centered
    fourier = np.fft.rfft(padded, axis=1)
    spectrum = n2._psd_project(np.einsum(
        "cf,df->fcd", fourier, np.conj(fourier)) / train_frames)
    spectrum_sha = n2._sha256_array(spectrum)
    if spectrum_sha != n2_report["provenance"]["spectrum_sha256"]:
        raise RuntimeError("reconstructed H3a spectrum SHA does not match N2-0")
    _, effective_spectrum = n2.effective_lag_covariances(
        spectrum, n_frames, 102)
    effective_sha = n2._sha256_array(effective_spectrum)
    if effective_sha != n2_report["spectrum_convention"][
            "effective_rfft_sha256"]:
        raise RuntimeError("effective H3a rFFT SHA does not match N2-0")

    spectrum_eigenvalues = np.linalg.eigvalsh(spectrum)
    effective_eigenvalues = np.linalg.eigvalsh(effective_spectrum)
    rank_audit = {
        "empirical_spectrum_S_k": _rank_summary(spectrum_eigenvalues),
        "effective_generator_Q_k_after_jitter_and_endpoint_realification": (
            _rank_summary(effective_eigenvalues)),
        "generator_convention": (
            "Q_k=S_k+1e-12 I at interior bins; DC/Nyquist are half the real "
            "second moments after H3a realification"),
    }

    taps = np.asarray(arrays["projector_taps"], dtype=np.float64)
    projector = np.transpose(taps, (2, 0, 1)).reshape(
        taps.shape[2] * taps.shape[0], taps.shape[1])
    projector_sha = n2._sha256_array(projector)
    if projector_sha != n2_report["provenance"]["projector_sha256"]:
        raise RuntimeError("projector reconstructed from NPZ taps has a different SHA")
    lags = np.asarray(arrays["lags"], dtype=np.int64)
    gamma_array = np.asarray(arrays["gamma_x"], dtype=np.float64)
    gamma = {int(lag): gamma_array[index]
             for index, lag in enumerate(lags)}
    if gamma_array.shape != (205, 50, 50):
        raise ValueError(f"unexpected archived Gamma_X shape {gamma_array.shape}")
    if _sha256(arrays_path) != n2_report["artifacts"]["npz_sha256"]:
        raise RuntimeError("N2-0 NPZ file SHA does not match its JSON manifest")

    primary_result = _predictive_summary(taps, gamma, 1e-10)[0]
    primary_ranks = primary_result["r_epsilon"]
    cutoff_results = {}
    reference = primary_result
    for rtol in RANK_CUTOFFS:
        result = primary_result if rtol == 1e-10 else _predictive_summary(
            taps, gamma, rtol)[0]
        cutoff_results[f"{rtol:.0e}"] = {
            "rank_F": result["rank_F"],
            "rank_S": result["rank_S"],
            "r_epsilon": result["r_epsilon"],
            "gain_from_eigenvalues": result["gain_from_eigenvalues"],
            "gain_direct": result["gain_direct"],
            "fixed_primary_rank_subspaces": {
                str(k): {
                    "target_side": _principal_angles(
                        reference["left_vectors"], result["left_vectors"], k),
                    "history_side": _principal_angles(
                        reference["right_vectors"], result["right_vectors"], k),
                }
                for k in sorted(set(primary_ranks.values()))
            },
            "own_epsilon_ranks_vs_primary": {
                epsilon: {
                    "primary_rank": int(primary_ranks[epsilon]),
                    "cutoff_rank": int(result["r_epsilon"][epsilon]),
                }
                for epsilon in primary_ranks
            },
        }

    recalculation = _recalculate_n2(n2_report, arrays, gamma, taps)
    if not all(recalculation["checks"].values()):
        raise AssertionError(
            f"one or more N2-0 archive recalculation checks failed: "
            f"{recalculation['checks']}")
    output = {
        "schema": "n2_0_supplementary_spectral_rank_subspace_archive_audit_v1",
        "scope": "Read-only analysis of the existing H3a spectrum and N2-0 NPZ/JSON; no sampling or projector refit",
        "inputs": {
            "sample_id": args.sample_id,
            "n2_report": str(report_path),
            "n2_report_sha256": _sha256(report_path),
            "n2_arrays": str(arrays_path),
            "n2_arrays_sha256": _sha256(arrays_path),
            "n2_tool_sha256": n2_report["artifacts"]["tool_sha256"],
            "spectrum_sha256_reconstructed": spectrum_sha,
            "effective_rfft_sha256_reconstructed": effective_sha,
            "projector_sha256_reconstructed_from_taps": projector_sha,
            "raw_shape": list(raw.shape),
            "training_prefix_frames": train_frames,
        },
        "spectrum_rank": rank_audit,
        "predictive_subspace_cutoff_sensitivity": {
            "subspace_definition": (
                "left singular subspace in the 56-dimensional stacked target "
                "space and right singular subspace in the 448-dimensional "
                "whitened history-given-current space of C S^{dagger/2}"),
            "primary_cutoff": 1e-10,
            "cutoff_results": cutoff_results,
        },
        "npz_json_recalculation": recalculation,
        "validation": {
            "spectrum_sha_matches_frozen_H3a": True,
            "effective_rfft_sha_matches_N2_0": True,
            "projector_sha_reconstructs_from_archived_taps": True,
            **recalculation["checks"],
        },
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(output, indent=2, sort_keys=True),
                                  encoding="utf-8")
    print(f"empirical S_k rank by relative cutoff: "
          f"{rank_audit['empirical_spectrum_S_k']['relative_cutoffs']}")
    print(f"predictive r_epsilon by cutoff: "
          f"{ {key: value['r_epsilon'] for key, value in cutoff_results.items()} }")
    print(f"all archive recalculation checks passed: {recalculation['checks']}")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
