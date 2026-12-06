#!/usr/bin/env python3
"""Bounded independent replay of actual Card A/B sufficient evidence.

Does not import the producer implementation, refit parameters, or rerun the
production cards. The five source files are fully hash-verified before the
calcium/stimulus NPY payloads are decoded.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

SCRIPT = Path(__file__).resolve()
PILOT = SCRIPT.parents[1]
REPO = PILOT.parents[1]
DATA = (REPO / "../data_ladder/c_elegans_salt").resolve()
RUN_ID = "record6_closure_20261112"
RUN = PILOT / "runs" / RUN_ID
LOGS = PILOT / "execution_logs" / RUN_ID

INPUT_PATHS = {
    "signal": DATA / "calcium/6.npy",
    "labels": DATA / "calcium_ids/6.txt",
    "stimulus": DATA / "stimulus/6.npy",
    "trials": DATA / "stimulus_trials/6.json",
    "manifest": DATA / "manifest.csv",
}


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def close_report(actual: np.ndarray, expected: np.ndarray, *, atol: float = 2e-10, rtol: float = 2e-10) -> dict[str, float]:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError(f"array shape/finite mismatch: {a.shape} versus {b.shape}")
    difference = np.abs(a - b)
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        raise AssertionError(f"numeric mismatch: max_abs={float(np.max(difference))}")
    return {"max_abs_difference": float(np.max(difference)) if difference.size else 0.0}


def gaussian_logpdf_rows(observed: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(observed, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    sigma = np.asarray(covariance, dtype=np.float64)
    lower = np.linalg.cholesky(sigma)
    white = solve_triangular(lower, (y - mu).T, lower=True, check_finite=True)
    quadratic = np.sum(white * white, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(lower)))
    dimension = y.shape[1]
    scores = -0.5 * (dimension * np.log(2.0 * np.pi) + logdet + quadratic)
    return scores, quadratic


def phase_features(frames: np.ndarray, stimulus: np.ndarray, first: float, full_cycle: float) -> np.ndarray:
    frame = np.asarray(frames, dtype=np.int64).reshape(-1)
    phase = 2.0 * np.pi * (frame.astype(np.float64) - first) / full_cycle
    columns = [stimulus[frame].astype(np.float64)]
    for harmonic in range(1, 5):
        columns.extend((np.sin(harmonic * phase), np.cos(harmonic * phase)))
    return np.column_stack(columns)


def raw_one_step_features(
    y: np.ndarray, origins: np.ndarray, target_frames: np.ndarray,
    kind: str, lags: np.ndarray, stimulus: np.ndarray,
    first: float, full_cycle: float,
) -> np.ndarray:
    origins = np.asarray(origins, dtype=np.int64)
    target_frames = np.asarray(target_frames, dtype=np.int64)
    if kind == "phase_only":
        state = np.empty((origins.size, 0), dtype=np.float64)
    elif kind == "current_phase":
        state = np.asarray(y[origins], dtype=np.float64)
    elif kind == "history_arx":
        index = origins[:, None] - np.asarray(lags, dtype=np.int64)[None, :]
        state = np.asarray(y[index, :], dtype=np.float64).reshape(origins.size, -1)
    else:
        raise AssertionError(f"unexpected one-step model kind {kind!r}")
    return np.column_stack((state, phase_features(target_frames, stimulus, first, full_cycle)))


def predict_saved_model(
    arrays: dict[str, np.ndarray], metadata: dict, prefix: str,
    raw_features: np.ndarray,
) -> np.ndarray:
    keys = metadata["array_keys"]
    x_mean = arrays[keys["x_mean"]]
    x_scale = arrays[keys["x_scale"]]
    beta = arrays[keys["beta"]]
    if np.any(x_scale <= 0.0):
        raise AssertionError("saved standardization scale is nonpositive")
    standardized = (np.asarray(raw_features, dtype=np.float64) - x_mean) / x_scale
    return beta[0] + standardized @ beta[1:]


def cycle_edges(frame_count: int, first: float, half_period: float) -> np.ndarray:
    full = 2.0 * half_period
    count = math.floor((frame_count - first) / full)
    return np.asarray([math.floor(first + k * full) for k in range(count + 1)], dtype=np.int64)


def phase_bins(frames: np.ndarray, first: float, full_cycle: float) -> np.ndarray:
    phase = np.mod((np.asarray(frames, dtype=np.float64) - first) / full_cycle, 1.0)
    return np.minimum((phase * 12).astype(np.int64), 11)


def training_reference(y: np.ndarray, edges: np.ndarray, stop_cycle: int, first: float, full_cycle: float) -> dict[str, np.ndarray]:
    frames = np.arange(int(edges[0]), int(edges[stop_cycle]), dtype=np.int64)
    values = np.asarray(y[frames], dtype=np.float64)
    center = np.mean(values, axis=0)
    scale = np.std(values, axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    bins = phase_bins(frames, first, full_cycle)
    phase_mean = np.empty((12, values.shape[1]), dtype=np.float64)
    phase_variance = np.empty_like(phase_mean)
    counts = np.empty(12, dtype=np.int64)
    for group in range(12):
        subset = values[bins == group]
        if not subset.size:
            raise AssertionError(f"training prefix lacks phase bin {group}")
        counts[group] = subset.shape[0]
        phase_mean[group] = np.mean(subset, axis=0)
        phase_variance[group] = np.var(subset, axis=0, ddof=0)
    return {"center": center, "scale": scale, "phase_mean": phase_mean,
            "phase_variance": phase_variance, "counts": counts}


def periodogram_summary(values: np.ndarray, reference: dict[str, np.ndarray], fps: float) -> dict:
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    standardized = (values - reference["center"]) / reference["scale"]
    window = np.hanning(n)
    transform = np.fft.rfft(standardized * window[:, None], axis=0)
    power = (np.abs(transform) ** 2) / max(float(np.sum(window * window)), 1.0)
    frequency = np.fft.rfftfreq(n, d=1.0 / fps)
    result = {"frequency_hz": frequency}
    for name, requested in (("nominal_full_cycle", 1.0 / 60.0), ("nominal_half_cycle", 1.0 / 30.0)):
        index = int(np.argmin(np.abs(frequency - requested)))
        result[name] = {"requested_hz": requested, "nearest_frequency_hz": float(frequency[index]),
                        "per_channel_power": power[index]}
    band = (frequency >= 0.05) & (frequency <= 0.5)
    result["band_0_05_0_5hz"] = {
        "per_channel_integrated_power": np.trapezoid(power[band], frequency[band], axis=0)
    }
    return result


def phase_statistics(values: np.ndarray, frames: np.ndarray, reference: dict[str, np.ndarray], first: float, full_cycle: float) -> dict:
    values = np.asarray(values, dtype=np.float64)
    bins = phase_bins(frames, first, full_cycle)
    means = np.full((12, values.shape[1]), np.nan, dtype=np.float64)
    variances = np.full_like(means, np.nan)
    counts = np.zeros(12, dtype=np.int64)
    for group in range(12):
        subset = values[bins == group]
        counts[group] = subset.shape[0]
        if subset.shape[0]:
            means[group] = np.mean(subset, axis=0)
            variances[group] = np.var(subset, axis=0, ddof=0)
    floor = np.maximum(reference["scale"] ** 2 * 1e-6, 1e-8)[None, :]
    log_var_ratio = np.log((variances + floor) / (reference["phase_variance"] + floor))
    return {
        "counts_per_bin": counts,
        "per_bin_per_channel_mean": means,
        "per_bin_per_channel_variance": variances,
        "mean_phase_mean_deviation_from_training_template_rmse": float(np.sqrt(np.nanmean((means - reference["phase_mean"]) ** 2))),
        "mean_absolute_log_variance_ratio_vs_training_template": float(np.nanmean(np.abs(log_var_ratio))),
    }


def cycle_persistence(values: np.ndarray, frames: np.ndarray, edges: np.ndarray, start_cycle: int, stop_cycle: int,
                      reference: dict[str, np.ndarray], first: float, full_cycle: float) -> dict:
    frame_index = {int(frame): offset for offset, frame in enumerate(frames)}
    patterns: dict[int, np.ndarray] = {}
    values = np.asarray(values, dtype=np.float64)
    for cycle in range(start_cycle, stop_cycle):
        start, stop = int(edges[cycle]), int(edges[cycle + 1])
        if start not in frame_index or stop - 1 not in frame_index:
            continue
        block = values[frame_index[start]:frame_index[stop - 1] + 1]
        bins = phase_bins(np.arange(start, stop, dtype=np.int64), first, full_cycle)
        residual = np.empty((12, values.shape[1]), dtype=np.float64)
        valid = True
        for group in range(12):
            subset = block[bins == group]
            if not subset.shape[0]:
                valid = False
                break
            residual[group] = np.mean(subset, axis=0) - reference["phase_mean"][group]
        if valid:
            patterns[cycle] = residual / reference["scale"][None, :]
    pairs = []
    cycles = sorted(patterns)
    for first_cycle, second_cycle in zip(cycles[:-1], cycles[1:]):
        if second_cycle != first_cycle + 1:
            continue
        left = patterns[first_cycle].reshape(-1)
        right = patterns[second_cycle].reshape(-1)
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        pairs.append({"cycle_pair": [first_cycle, second_cycle],
                      "cosine_similarity": float(np.dot(left, right) / denom) if denom > 0 else None})
    return {"complete_cycle_count": len(patterns), "adjacent_cycle_pairs": pairs}


def main() -> dict:
    preflight = json.loads((PILOT / "preflight_record6.json").read_text())
    expected_inputs = preflight["full_file_sha256_and_bytes"]
    verified_inputs = {}
    # Hash every file first. No NPY payload is loaded before this block passes.
    for name, path in INPUT_PATHS.items():
        actual_hash, actual_bytes = sha256_file(path)
        expected = expected_inputs[name]
        if actual_hash != expected["sha256"] or actual_bytes != expected["bytes"]:
            raise AssertionError(f"input identity mismatch for {name}")
        verified_inputs[name] = {"sha256": actual_hash, "bytes": actual_bytes}

    gate = json.loads((PILOT / "gate1_release.json").read_text())
    protocol = json.loads((PILOT / "protocol.json").read_text())
    source_hashes = {}
    for filename in ("protocol.json", "pilot_core.py", "run_pilot.py", "test_pilot_core.py"):
        digest, size = sha256_file(PILOT / filename)
        source_hashes[filename] = {"sha256": digest, "bytes": size,
                                   "matches_gate1": digest == gate["accepted_sha256"][filename]}

    # The source payload is decoded only after all five full-file hashes pass.
    signal_cf = np.load(INPUT_PATHS["signal"], mmap_mode="r", allow_pickle=False)
    stimulus_raw = np.load(INPUT_PATHS["stimulus"], mmap_mode="r", allow_pickle=False)
    y = signal_cf.T
    stimulus = np.asarray(stimulus_raw[0], dtype=np.float64)
    labels = INPUT_PATHS["labels"].read_text().splitlines()
    if y.shape != (6000, 83) or signal_cf.dtype != np.float32 or stimulus_raw.shape != (1, 6000):
        raise AssertionError("source signal/stimulus structural identity mismatch")
    if len(labels) != 83 or len(set(labels)) != 83:
        raise AssertionError("literal channel labels are not 83 unique rows")
    if not np.isfinite(np.asarray(y)).all() or not np.isfinite(stimulus).all():
        raise AssertionError("verified observation/schedule contains nonfinite values")

    fps = float(protocol["source"]["fps"])
    first = float(protocol["source"]["stimulus_first_frame"])
    half_period = float(protocol["source"]["stimulus_period_frames_half_cycle"])
    full_cycle = 2.0 * half_period
    buffer_length = int(math.ceil(fps * 60.0)) + 1
    edges = cycle_edges(y.shape[0], first, half_period)
    if not np.array_equal(edges, np.asarray(protocol["chronology"]["cycle_boundaries_frames"], dtype=np.int64)):
        raise AssertionError("stored nominal-cycle boundaries do not match protocol")

    a_exec = json.loads((LOGS / "card_A.execution.json").read_text())
    b_exec = json.loads((LOGS / "card_B.execution.json").read_text())
    expected_source_map = (
        ("protocol_sha256", "protocol.json"),
        ("core_sha256", "pilot_core.py"),
        ("cli_sha256", "run_pilot.py"),
        ("tests_sha256", "test_pilot_core.py"),
    )
    for card_name, receipt in (("A", a_exec), ("B", b_exec)):
        identity = receipt["identity"]
        for identity_key, filename in expected_source_map:
            if identity[identity_key] != gate["accepted_sha256"][filename]:
                raise AssertionError(f"Card {card_name} did not use the Gate-1 {filename} hash")
        for input_name, expected in verified_inputs.items():
            if identity["verified_inputs"][input_name] != expected:
                raise AssertionError(f"Card {card_name} recorded a different {input_name} input hash")
    card_a_file = json.loads((RUN / "card_A.json").read_text())
    card_b_file = json.loads((RUN / "card_B.json").read_text())
    frozen_json_file = RUN / "frozen_models.json"
    frozen_npz_file = RUN / "frozen_models.npz"
    frozen_meta = json.loads(frozen_json_file.read_text())
    saved_hashes = {
        "card_A.json": sha256_file(RUN / "card_A.json")[0],
        "card_B.json": sha256_file(RUN / "card_B.json")[0],
        "card_C.json": sha256_file(RUN / "card_C.json")[0],
        "frozen_models.json": sha256_file(frozen_json_file)[0],
        "frozen_models.npz": sha256_file(frozen_npz_file)[0],
    }
    for key, actual in (("card_receipt", saved_hashes["card_A.json"]),
                        ("frozen_models_json", saved_hashes["frozen_models.json"]),
                        ("frozen_models_npz", saved_hashes["frozen_models.npz"])):
        if actual != a_exec["saved_artifacts"][key]["sha256"]:
            raise AssertionError(f"Card A receipt hash mismatch for {key}")
    if saved_hashes["card_B.json"] != b_exec["saved_artifacts"]["card_receipt"]["sha256"]:
        raise AssertionError("Card B receipt hash mismatch")

    with np.load(frozen_npz_file, allow_pickle=False) as bundle:
        arrays = {name: bundle[name].copy() for name in bundle.files}

    fold_checks = []
    direct_symkl = []
    outer_specs = protocol["chronology"]["outer_folds"]
    expected_lags = np.asarray(protocol["state_and_features"]["record6_lags_frames_from_current"], dtype=np.int64)
    for fold_index, spec in enumerate(outer_specs):
        fold_meta = frozen_meta["folds"][str(fold_index)]
        fold_result = card_a_file["result"]["folds"][fold_index]
        test_start_cycle, test_stop_cycle = map(int, spec["heldout_cycles"])
        target_start, target_stop = int(edges[test_start_cycle]), int(edges[test_stop_cycle])
        one_start = max(buffer_length - 1, target_start - 1)
        one_stop = target_stop - 1
        one_origins = np.arange(one_start, one_stop, dtype=np.int64)
        direct_stop = target_stop - 2
        direct_origins = np.arange(one_start, direct_stop, dtype=np.int64)
        if one_origins.size != fold_result["one_step_origin_count"]:
            raise AssertionError("Card A one-step target support count mismatch")
        if direct_origins.size != fold_result["direct_vs_composed_two_frame"]["common_heldout_origin_count"]:
            raise AssertionError("Card A direct/composed common support count mismatch")

        model_objects = {}
        one_step_checks = {}
        per_cycle_log = {}
        for name in ("phase_only", "current_phase", "history_arx"):
            meta = fold_meta[name]
            keys = meta["array_keys"]
            lags = arrays[keys["lags"]]
            if not np.array_equal(lags, expected_lags):
                raise AssertionError(f"{name} delay taps differ from the frozen protocol")
            model_objects[name] = (meta, keys, arrays[keys["covariance"]])
            means = predict_saved_model(
                arrays, meta, name,
                raw_one_step_features(y, one_origins, one_origins + 1, meta["kind"], lags,
                                      stimulus, first, full_cycle),
            )
            observed = np.asarray(y[one_origins + 1], dtype=np.float64)
            scores, mahal2 = gaussian_logpdf_rows(observed, means, arrays[keys["covariance"]])
            saved = fold_result["one_step"][name]
            if saved["n_forecasts"] != one_origins.size:
                raise AssertionError(f"saved {name} forecast count mismatch")
            score_diff = close_report(np.asarray([np.mean(scores)]), np.asarray([saved["mean_joint_log_score"]]))
            coverage = {}
            for level_text, level in (("0.5", 0.50), ("0.8", 0.80), ("0.9", 0.90)):
                coverage[level_text] = float(np.mean(mahal2 <= chi2.ppf(level, 83)))
            coverage_diff = close_report(
                np.asarray([coverage[key] for key in ("0.5", "0.8", "0.9")]),
                np.asarray([saved["joint_coverage_ellipsoid"][key] for key in ("0.5", "0.8", "0.9")]),
            )
            cycles = np.searchsorted(edges, one_origins + 1, side="right") - 1
            per_cycle_log[name] = {str(int(cycle)): float(np.mean(scores[cycles == cycle])) for cycle in np.unique(cycles)}
            one_step_checks[name] = {
                "n": int(one_origins.size),
                "mean_log_score": float(np.mean(scores)),
                "mean_nll_per_new_coordinate": float(-np.mean(scores) / 83.0),
                "saved_mean_log_score_abs_diff": score_diff["max_abs_difference"],
                "joint_coverage_50_80_90": coverage,
                "saved_coverage_max_abs_diff": coverage_diff["max_abs_difference"],
            }

        history_nll = {int(cycle): -value / 83.0 for cycle, value in per_cycle_log["history_arx"].items()}
        current_nll = {int(cycle): -value / 83.0 for cycle, value in per_cycle_log["current_phase"].items()}
        phase_nll = {int(cycle): -value / 83.0 for cycle, value in per_cycle_log["phase_only"].items()}
        cycle_contrasts = {
            str(cycle): {
                "history_minus_current_phase_nll": history_nll[cycle] - current_nll[cycle],
                "history_minus_phase_only_nll": history_nll[cycle] - phase_nll[cycle],
            }
            for cycle in sorted(set(history_nll) & set(current_nll) & set(phase_nll))
        }

        # Direct q2 and analytic q1∘q1 joint law on the exact common origins.
        direct_meta = fold_meta["direct_two_history_arx"]
        direct_keys = direct_meta["array_keys"]
        direct_lags = arrays[direct_keys["lags"]]
        if not np.array_equal(direct_lags, expected_lags):
            raise AssertionError("direct q2 delay taps differ from the frozen protocol")
        state = np.asarray(y[direct_origins[:, None] - direct_lags[None, :], :], dtype=np.float64).reshape(direct_origins.size, -1)
        phase1 = phase_features(direct_origins + 1, stimulus, first, full_cycle)
        phase2 = phase_features(direct_origins + 2, stimulus, first, full_cycle)
        direct_features = np.column_stack((state, phase1, phase2))
        direct_mean = predict_saved_model(arrays, direct_meta, "direct_two_history_arx", direct_features)
        direct_obs = np.concatenate((np.asarray(y[direct_origins + 1], dtype=np.float64),
                                     np.asarray(y[direct_origins + 2], dtype=np.float64)), axis=1)
        direct_cov = arrays[direct_keys["covariance"]]
        direct_scores, _ = gaussian_logpdf_rows(direct_obs, direct_mean, direct_cov)

        q1_meta, q1_keys, q1_cov = model_objects["history_arx"]
        q1_lags = arrays[q1_keys["lags"]]
        mu1 = predict_saved_model(
            arrays, q1_meta, "history_arx",
            raw_one_step_features(y, direct_origins, direct_origins + 1, "history_arx", q1_lags,
                                  stimulus, first, full_cycle),
        )
        mu2_observed = predict_saved_model(
            arrays, q1_meta, "history_arx",
            raw_one_step_features(y, direct_origins + 1, direct_origins + 2, "history_arx", q1_lags,
                                  stimulus, first, full_cycle),
        )
        y1 = np.asarray(y[direct_origins + 1], dtype=np.float64)
        y2 = np.asarray(y[direct_origins + 2], dtype=np.float64)
        beta = arrays[q1_keys["beta"]]
        scales = arrays[q1_keys["x_scale"]]
        H = beta[1:84, :].T / scales[:83][None, :]
        comp_cov = np.block([
            [q1_cov, q1_cov @ H.T],
            [H @ q1_cov, H @ q1_cov @ H.T + q1_cov],
        ])
        comp_mean = np.column_stack((mu1, mu2_observed + (mu1 - y1) @ H.T))
        comp_obs = np.column_stack((y1, y2))
        chain_first, _ = gaussian_logpdf_rows(y1, mu1, q1_cov)
        chain_second, _ = gaussian_logpdf_rows(y2, mu2_observed, q1_cov)
        chain_scores = chain_first + chain_second
        full_comp_scores, _ = gaussian_logpdf_rows(comp_obs, comp_mean, comp_cov)
        direct_summary = fold_result["direct_vs_composed_two_frame"]["direct_two_model"]
        composed_summary = fold_result["direct_vs_composed_two_frame"]["composed_one_step_chain_score"]
        if direct_summary["n_forecasts"] != direct_origins.size:
            raise AssertionError("direct q2 summary is not on common heldout origins")
        direct_score_diff = close_report(np.asarray([np.mean(direct_scores)]),
                                         np.asarray([direct_summary["mean_joint_log_score"]]))
        chain_score_diff = close_report(np.asarray([np.mean(chain_scores)]),
                                        np.asarray([composed_summary["mean_joint_log_score"]]))
        chain_identity_diff = float(np.max(np.abs(chain_scores - full_comp_scores)))
        if chain_identity_diff > 2e-8:
            raise AssertionError(f"chain/full composed joint identity failed: {chain_identity_diff}")
        cross_norm = float(np.linalg.norm(comp_cov[:83, 83:], ord="fro"))
        delta = direct_mean - comp_mean
        trace_direct_in_comp = float(np.trace(np.linalg.solve(comp_cov, direct_cov)))
        trace_comp_in_direct = float(np.trace(np.linalg.solve(direct_cov, comp_cov)))
        quadratic = np.sum(delta * (np.linalg.solve(direct_cov, delta.T).T +
                                    np.linalg.solve(comp_cov, delta.T).T), axis=1)
        symkl = 0.25 * (trace_direct_in_comp + trace_comp_in_direct - 2.0 * 166 + quadratic)
        saved_symkl = fold_result["direct_vs_composed_two_frame"]["distribution_difference"]["mean_symmetric_kl_nats"]
        symkl_diff = close_report(np.asarray([np.mean(symkl)]), np.asarray([saved_symkl]), atol=2e-7, rtol=2e-8)
        direct_cycles = np.searchsorted(edges, direct_origins + 1, side="right") - 1
        direct_nll_cycle = {str(int(cycle)): float(-np.mean(direct_scores[direct_cycles == cycle]) / 166.0)
                            for cycle in np.unique(direct_cycles)}
        comp_nll_cycle = {str(int(cycle)): float(-np.mean(chain_scores[direct_cycles == cycle]) / 166.0)
                          for cycle in np.unique(direct_cycles)}

        # Free-rollout horizons: common origin identities and per-origin statuses.
        rollout = fold_result["multi_horizon_free_run"]
        saved_origins = np.asarray(rollout["origins"], dtype=np.int64)
        rollout_checks = {}
        for horizon in rollout["horizons_frames"]:
            eligible = saved_origins[(saved_origins >= target_start - 1) &
                                     (saved_origins + int(horizon) < target_stop)]
            count_by_model = {}
            for model_name, summary in rollout["models"].items():
                per_h = summary["per_horizon"][str(horizon)]
                count_by_model[model_name] = int(per_h["n_origin_scores"])
                if count_by_model[model_name] != eligible.size:
                    raise AssertionError(f"rollout horizon {horizon} has unmatched support for {model_name}")
                for key, value in per_h.items():
                    if isinstance(value, (int, float)) and value is not None and not math.isfinite(float(value)):
                        raise AssertionError(f"nonfinite saved rollout metric at {model_name}, horizon {horizon}, {key}")
            path_diagnostics = rollout["models"]["history_arx"]["path_diagnostics"]
            if len(path_diagnostics) != saved_origins.size or any(
                row.get("status") != "complete" or row.get("n_paths") != 16 for row in path_diagnostics
            ):
                raise AssertionError("history rollout path diagnostic incomplete; comparisons must be unmatched")
            rollout_checks[str(horizon)] = {
                "eligible_origin_ids": eligible.astype(int).tolist(),
                "scores_by_model": count_by_model,
                "history_paths_all_complete": True,
            }

        fold_checks.append({
            "id": fold_result["id"],
            "one_step_origin_count": int(one_origins.size),
            "direct_common_origin_count": int(direct_origins.size),
            "direct_target_frame_pair_extent": [int(direct_origins[0] + 1), int(direct_origins[-1] + 2)],
            "one_step": one_step_checks,
            "cycle_nll_contrasts": cycle_contrasts,
            "direct_vs_composed": {
                "dimension_each": 166,
                "n_common_origins": int(direct_origins.size),
                "direct_mean_joint_log_score": float(np.mean(direct_scores)),
                "composed_mean_chain_log_score": float(np.mean(chain_scores)),
                "direct_nll_per_new_coordinate": float(-np.mean(direct_scores) / 166.0),
                "composed_nll_per_new_coordinate": float(-np.mean(chain_scores) / 166.0),
                "direct_summary_score_abs_diff": direct_score_diff["max_abs_difference"],
                "composed_summary_score_abs_diff": chain_score_diff["max_abs_difference"],
                "max_chain_vs_full_composed_log_density_abs_diff": chain_identity_diff,
                "composition_cross_covariance_frobenius_norm": cross_norm,
                "saved_cross_norm_abs_diff": abs(cross_norm - fold_result["direct_vs_composed_two_frame"]["distribution_difference"]["composition_cross_covariance_frobenius_norm"]),
                "mean_symmetric_KL_nats": float(np.mean(symkl)),
                "saved_symmetric_KL_abs_diff": symkl_diff["max_abs_difference"],
                "direct_nll_per_cycle": direct_nll_cycle,
                "composed_nll_per_cycle": comp_nll_cycle,
            },
            "free_rollout_support": rollout_checks,
            "history_stability_status": fold_result["history_stability"]["status"],
        })

    # Independent raw-window Card-B observations and summary-structure checks.
    b_folds = []
    for fold_index, spec in enumerate(outer_specs):
        start_cycle, stop_cycle = map(int, spec["heldout_cycles"])
        start, stop = int(edges[start_cycle]), int(edges[stop_cycle])
        frames = np.arange(start, stop, dtype=np.int64)
        observed = np.asarray(y[frames], dtype=np.float64)
        reference = training_reference(y, edges, int(spec["train_cycle_prefix"][1]), first, full_cycle)
        fold_result = card_b_file["result"]["folds"][fold_index]
        model_checks = {}
        for model_name, summary in fold_result["comparisons"].items():
            obs_period = periodogram_summary(observed, reference, fps)
            saved_period = summary["periodogram_observed"]
            period_diffs = close_report(obs_period["frequency_hz"], saved_period["frequency_hz"])
            for key in ("nominal_full_cycle", "nominal_half_cycle"):
                period_diffs[key] = close_report(obs_period[key]["per_channel_power"],
                                                 saved_period[key]["per_channel_power"])["max_abs_difference"]
                if abs(obs_period[key]["nearest_frequency_hz"] - saved_period[key]["nearest_frequency_hz"]) > 1e-12:
                    raise AssertionError("observed PSD nearest-frequency bin mismatch")
            period_diffs["band_0_05_0_5hz"] = close_report(
                obs_period["band_0_05_0_5hz"]["per_channel_integrated_power"],
                saved_period["band_0_05_0_5hz"]["per_channel_integrated_power"],
            )["max_abs_difference"]
            z = (observed - reference["center"]) / reference["scale"]
            cross = z.T @ z / z.shape[0]
            saved_cross = summary["cross_channel_train_standardized_zero_lag_second_moment"]
            cross_diff = close_report(cross, saved_cross["observed_matrix"])
            phase = phase_statistics(observed, frames, reference, first, full_cycle)
            saved_phase = summary["phase_conditional_observed"]
            phase_mean_diff = close_report(phase["per_bin_per_channel_mean"], saved_phase["per_bin_per_channel_mean"])
            phase_var_diff = close_report(phase["per_bin_per_channel_variance"], saved_phase["per_bin_per_channel_variance"])
            if phase["counts_per_bin"].tolist() != saved_phase["counts_per_bin"]:
                raise AssertionError("Card B observed phase-bin counts mismatch")
            phase_metric_diff = close_report(
                np.asarray([phase["mean_phase_mean_deviation_from_training_template_rmse"],
                            phase["mean_absolute_log_variance_ratio_vs_training_template"]]),
                np.asarray([saved_phase["mean_phase_mean_deviation_from_training_template_rmse"],
                            saved_phase["mean_absolute_log_variance_ratio_vs_training_template"]]),
            )
            patterns = cycle_persistence(observed, frames, edges, start_cycle, stop_cycle,
                                         reference, first, full_cycle)
            saved_patterns = summary["cycle_persistence_observed"]
            if patterns["complete_cycle_count"] != saved_patterns["complete_cycle_count"]:
                raise AssertionError("Card B complete observed-cycle count mismatch")
            if patterns["adjacent_cycle_pairs"] != saved_patterns["adjacent_cycle_pairs"]:
                # Ignore only floating serialization noise while retaining exact pair IDs.
                actual_pairs = patterns["adjacent_cycle_pairs"]
                expected_pairs = saved_patterns["adjacent_cycle_pairs"]
                if [x["cycle_pair"] for x in actual_pairs] != [x["cycle_pair"] for x in expected_pairs]:
                    raise AssertionError("Card B observed adjacent-cycle pair identities mismatch")
                close_report(np.asarray([x["cosine_similarity"] for x in actual_pairs]),
                             np.asarray([x["cosine_similarity"] for x in expected_pairs]))
            generated_period = summary["periodogram_generated_mean_over_paths"]
            generated_phase = summary["phase_conditional_generated"]
            generated_cycle = summary["cycle_persistence_generated_mean_over_paths"]
            if summary["n_paths"] != 16 or summary["rollout_diagnostics"].get("status") != "complete":
                raise AssertionError("Card B generated path diagnostic is incomplete")
            if generated_period.get("n_paths") != 16 or generated_cycle.get("n_paths") != 16:
                raise AssertionError("Card B path-level summaries do not report all 16 paths")
            if not summary["path_aggregation"].startswith("PSD and adjacent-cycle persistence computed within each complete generated path"):
                raise AssertionError("Card B path aggregation statement changed")
            gen_counts = np.asarray(generated_phase["counts_per_bin"], dtype=np.int64)
            if not np.array_equal(gen_counts, phase["counts_per_bin"] * 16):
                raise AssertionError("Card B pooled phase draws do not cover all independent path-frame draws")
            gen_cross = np.asarray(saved_cross["generated_matrix"], dtype=np.float64)
            discrepancy = float(np.linalg.norm(gen_cross - cross, ord="fro"))
            relative = discrepancy / max(float(np.linalg.norm(cross, ord="fro")), 1e-12)
            stored_disc = close_report(np.asarray([discrepancy, relative]),
                                       np.asarray([saved_cross["absolute_frobenius_discrepancy"],
                                                   saved_cross["relative_frobenius_discrepancy"]]))
            for field in ("nominal_full_cycle", "nominal_half_cycle"):
                generated_item = generated_period[field]
                if abs(float(generated_item["nearest_frequency_hz"]) -
                       float(saved_period[field]["nearest_frequency_hz"])) > 1e-12:
                    raise AssertionError("Card B generated PSD does not use the observed common frequency bin")
                for array_field in ("per_channel_power_mean_over_paths", "per_channel_power_mc_sd_over_paths"):
                    arr = np.asarray(generated_item[array_field], dtype=np.float64)
                    if arr.shape != (83,) or not np.isfinite(arr).all():
                        raise AssertionError("Card B generated path PSD statistic is malformed")
            generated_pairs = generated_cycle["adjacent_cycle_pairs_mean_over_paths"]
            if any(pair.get("n_paths") != 16 for pair in generated_pairs):
                raise AssertionError("Card B cycle persistence mean omitted generated paths")
            model_checks[model_name] = {
                "n_paths": summary["n_paths"],
                "heldout_frames": int(observed.shape[0]),
                "observed_periodogram_max_abs_diffs": period_diffs,
                "observed_cross_moment_max_abs_diff": cross_diff["max_abs_difference"],
                "observed_relative_cross_moment_discrepancy": relative,
                "saved_cross_discrepancy_max_abs_diff": stored_disc["max_abs_difference"],
                "observed_phase_mean_max_abs_diff": phase_mean_diff["max_abs_difference"],
                "observed_phase_variance_max_abs_diff": phase_var_diff["max_abs_difference"],
                "observed_phase_summary_max_abs_diff": phase_metric_diff["max_abs_difference"],
                "observed_cycle_persistence": patterns,
                "generated_phase_bin_counts": gen_counts.tolist(),
                "generated_cycle_persistence": generated_cycle,
            }
        b_folds.append({"id": fold_result["id"], "heldout_frames": [start, stop],
                        "observed_frame_count": int(frames.size), "models": model_checks})

    c_log_exit = int((LOGS / "card_C.exit").read_text().strip()) if (LOGS / "card_C.exit").exists() else None
    result = {
        "scope": "Gate 2 A/B independent reference replay only; Card C contract review deferred for the explicitly identified missing offset-1 landmark and authorized amendment.",
        "verified_before_payload_decode": {"input_hashes": verified_inputs, "all_five_match_preflight": True},
        "source_identity": {"sample_id": "6", "animal": "6", "signal_shape_channel_first": list(signal_cf.shape),
                            "analysis_shape_time_major": list(y.shape), "dtype": str(signal_cf.dtype),
                            "unique_literal_channels": len(set(labels)), "fps": fps,
                            "full_cycle_frames_nominal": full_cycle, "buffer_length": buffer_length,
                            "cycle_boundaries": edges.astype(int).tolist(), "source_hashes": source_hashes},
        "artifact_hashes": saved_hashes,
        "execution_receipts": {
            "card_A": {"service_exit_code": a_exec["service"]["service_exit_code"],
                       "wrapper_exit_code": a_exec["service"]["wrapper_exit_code"],
                       "python_cli_exit_code": a_exec["python_cli"]["exit_code"],
                       "python_cli_exit_status": a_exec["python_cli"]["exit_code_status"],
                       "stdout_complete": a_exec["python_cli"]["stdout_summary"]["status"],
                       "stderr_empty": a_exec["python_cli"]["stderr_empty"],
                       "wrapper_error": a_exec["service"].get("wrapper_error")},
            "card_B": {"service_exit_code": b_exec["service"]["service_exit_code"],
                       "wrapper_exit_code": b_exec["service"]["wrapper_exit_code"],
                       "python_cli_exit_code": b_exec["python_cli"]["exit_code"],
                       "stdout_status": b_exec["python_cli"]["stdout_summary"]["status"],
                       "stderr_empty": b_exec["python_cli"]["stderr_empty"],
                       "models_reused_from": b_exec["identity"].get("models_reused_from")},
            "card_C": {"exit_file": c_log_exit, "stdout_status": json.loads((LOGS / "card_C.stdout.log").read_text())["status"],
                       "execution_json_present": (LOGS / "card_C.execution.json").exists()},
        },
        "card_A_independent_replay": {
            "one_step_n": int(sum(f["one_step_origin_count"] for f in fold_checks)),
            "direct_joint_n": int(sum(f["direct_common_origin_count"] for f in fold_checks)),
            "folds": fold_checks,
        },
        "card_B_independent_observed_replay": {"folds": b_folds,
            "path_method_review": "saved result has 16 complete paths; source computes each path periodogram and cycle pattern before averaging; generated phase/cross summaries pool independent path-frame draws only"},
        "limitations": [
            "No parameters were refit; one-step and direct/composed scores were recomputed from verified source Y and frozen coefficient/covariance arrays.",
            "Card A stability solver nonconvergence is not instability evidence.",
            "Finite direct-q2 versus composed-q1 differences reflect distinct fitted parameterizations/estimation capacity, not proof of real nonclosure.",
            "Card B generated path waveforms were not regenerated; the narrow replay checked saved per-path aggregation structure, output dimensions, diagnostics, and independently recomputed observed statistics.",
            "Card C actual result requires the authorized offset-1-only amendment and native-frame positive control before its contract can be reviewed.",
        ],
    }
    return result


if __name__ == "__main__":
    output = main()
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
