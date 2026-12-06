#!/usr/bin/env python3
"""Bounded independent Card-C amendment audit; no producer scoring imported."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

# Import only the independent review helpers, never pilot_core/run_pilot.
import gate2_reference_ab as ref
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

PILOT = ref.PILOT
RUN = ref.RUN
LOGS = ref.LOGS

EXPECTED_CORE = "e119304a44716b8847e46c932b5bc129cb516c67485d54c260ac455e568772fd"
EXPECTED_TEST = "42fb0ab7e3ae29fd30efe838b29d4d7149136d080957433173f980b7e19d8509"
EXPECTED_PROTOCOL = "72128877f8bcdec7eb8942cce5869aa2519ddcac3327db42319b6f832e282cda"
EXPECTED_C = "17877822addcc42e0cb27c1d7b54db87a16a2ccd60c8a1deabc30ceac1141986"
EXPECTED_OLD_C = "744fcbf517b37488b2669b46ecc1bb2a561841584c3b407de930c2f89edb7e2b"
EXPECTED_MODELS_JSON = "519dc3745263afd1ae093dfb42413a3c52bf66714dd9dc8932ccc242afc4a73e"
EXPECTED_MODELS_NPZ = "bf4bfaa065ff90d45eb4e4ece6b02822375c756850946bc8fb529261c42b94d1"
RECOVERY_OFFSETS = [1, 6, 29, 58, 171, 343]


def max_abs_difference(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise AssertionError(f"shape/nonfinite mismatch {left.shape} vs {right.shape}")
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def component_logpdf(target: np.ndarray, means: np.ndarray, lower: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    white = solve_triangular(lower, (target[None, :] - means).T, lower=True, check_finite=True)
    dimension = target.size
    logdet = 2.0 * np.sum(np.log(np.diag(lower)))
    return -0.5 * (dimension * np.log(2.0 * np.pi) + logdet + np.sum(white * white, axis=0))


def sample_gaussian(means: np.ndarray, lower: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return means + rng.standard_normal(means.shape) @ lower.T


def independent_history_mean(
    buffers: np.ndarray, target_frame: int, stimulus: np.ndarray, first: float,
    full_cycle: float, lags: np.ndarray, x_mean: np.ndarray,
    x_scale: np.ndarray, beta: np.ndarray,
) -> np.ndarray:
    count, length, _ = buffers.shape
    state = buffers[:, length - 1 - lags, :].reshape(count, -1).astype(np.float64, copy=False)
    phase = ref.phase_features(np.full(count, target_frame, dtype=np.int64), stimulus, first, full_cycle)
    features = np.column_stack((state, phase))
    standardized = (features - x_mean) / x_scale
    return beta[0] + standardized @ beta[1:]


def score_saved_one_step(
    y: np.ndarray, stimulus: np.ndarray, arrays: dict[str, np.ndarray],
    model_meta: dict, target_frame: int, origin: int, first: float, full_cycle: float,
) -> float:
    keys = model_meta["array_keys"]
    if model_meta["kind"] == "phase_only":
        state = np.empty((1, 0), dtype=np.float64)
    elif model_meta["kind"] == "current_phase":
        state = np.asarray(y[origin], dtype=np.float64)[None, :]
    else:
        raise AssertionError("analytic C control only supports phase_only/current_phase")
    phase = ref.phase_features(np.asarray([target_frame]), stimulus, first, full_cycle)
    features = np.column_stack((state, phase))
    mean = ref.predict_saved_model(arrays, model_meta, model_meta["kind"], features)
    scores, _ = ref.gaussian_logpdf_rows(
        np.asarray(y[target_frame], dtype=np.float64)[None, :], mean, arrays[keys["covariance"]]
    )
    return float(scores[0])


def main() -> dict:
    preflight = json.loads((PILOT / "preflight_record6.json").read_text())
    verified_inputs = {}
    # Re-verify all five full-file identities before decoding either NPY payload.
    for name, path in ref.INPUT_PATHS.items():
        digest, byte_count = ref.sha256_file(path)
        expected = preflight["full_file_sha256_and_bytes"][name]
        if digest != expected["sha256"] or byte_count != expected["bytes"]:
            raise AssertionError(f"verified input changed: {name}")
        verified_inputs[name] = {"sha256": digest, "bytes": byte_count}

    gate = json.loads((PILOT / "gate1_release.json").read_text())
    protocol = json.loads((PILOT / "protocol.json").read_text())
    source_hashes = {}
    for filename in ("protocol.json", "pilot_core.py", "run_pilot.py", "test_pilot_core.py"):
        digest, byte_count = ref.sha256_file(PILOT / filename)
        source_hashes[filename] = {"sha256": digest, "bytes": byte_count}
    if source_hashes["protocol.json"]["sha256"] != EXPECTED_PROTOCOL:
        raise AssertionError("frozen protocol identity changed")
    if source_hashes["pilot_core.py"]["sha256"] != EXPECTED_CORE:
        raise AssertionError("amended core hash differs from C receipt")
    if source_hashes["test_pilot_core.py"]["sha256"] != EXPECTED_TEST:
        raise AssertionError("focused regression hash differs from C receipt")
    if source_hashes["run_pilot.py"]["sha256"] != gate["accepted_sha256"]["run_pilot.py"]:
        raise AssertionError("CLI changed after Gate 1")

    c_path = RUN / "card_C_amended.json"
    old_path = RUN / "card_C.json"
    a_path = RUN / "card_A.json"
    b_path = RUN / "card_B.json"
    model_json_path = RUN / "frozen_models.json"
    model_npz_path = RUN / "frozen_models.npz"
    artifact_hashes = {
        "card_A.json": ref.sha256_file(a_path)[0],
        "card_B.json": ref.sha256_file(b_path)[0],
        "card_C_original.json": ref.sha256_file(old_path)[0],
        "card_C_amended.json": ref.sha256_file(c_path)[0],
        "frozen_models.json": ref.sha256_file(model_json_path)[0],
        "frozen_models.npz": ref.sha256_file(model_npz_path)[0],
    }
    if artifact_hashes["card_C_original.json"] != EXPECTED_OLD_C:
        raise AssertionError("original C receipt was altered")
    if artifact_hashes["card_C_amended.json"] != EXPECTED_C:
        raise AssertionError("amended C receipt hash mismatch")
    if artifact_hashes["frozen_models.json"] != EXPECTED_MODELS_JSON or artifact_hashes["frozen_models.npz"] != EXPECTED_MODELS_NPZ:
        raise AssertionError("frozen model bundle changed")
    # Exact A/B result hashes were fixed in the prior independent replay report.
    if artifact_hashes["card_A.json"] != "3bcbba948ec5ddbf63376a4353641670129a9e04f7122012be514cd447c24d45":
        raise AssertionError("A result changed during C amendment")
    if artifact_hashes["card_B.json"] != "b72abe4f698852b01f7f6c7d645e2d2841a15e49d220a2d880e20f1a54e623d6":
        raise AssertionError("B result changed during C amendment")

    # Decode source payload only after all source/input SHA checks pass.
    signal_cf = np.load(ref.INPUT_PATHS["signal"], mmap_mode="r", allow_pickle=False)
    stimulus_raw = np.load(ref.INPUT_PATHS["stimulus"], mmap_mode="r", allow_pickle=False)
    y = signal_cf.T
    stimulus = np.asarray(stimulus_raw[0], dtype=np.float64)
    if signal_cf.shape != (83, 6000) or signal_cf.dtype != np.float32 or stimulus_raw.shape != (1, 6000):
        raise AssertionError("source signal/schedule shape changed")

    old_receipt = json.loads(old_path.read_text())
    amended_receipt = json.loads(c_path.read_text())
    amendment = amended_receipt["amendment"]
    if amended_receipt["card"] != "C" or amended_receipt["run_id"] != "record6_closure_20261112":
        raise AssertionError("amended receipt is not Card C for the frozen run id")
    if amendment["protocol_sha256"] != EXPECTED_PROTOCOL or amendment["refit"] is not False:
        raise AssertionError("amended C lineage/protocol/refit marker mismatch")
    if amendment["original_result_sha256"] != EXPECTED_OLD_C:
        raise AssertionError("amended receipt does not bind immutable original C")
    if amendment["amended_core_sha256"] != EXPECTED_CORE or amendment["amended_test_sha256"] != EXPECTED_TEST:
        raise AssertionError("amended receipt source identity mismatch")
    if amendment["frozen_model_bundle_sha256"] != {"json": EXPECTED_MODELS_JSON, "npz": EXPECTED_MODELS_NPZ}:
        raise AssertionError("amended receipt does not bind the original frozen bundle")

    # Exact raw-JSON delta proof: remove only the 40 newly inserted offset-1 rows.
    old_result = old_receipt["result"]
    amended_result_stripped = copy.deepcopy(amended_receipt["result"])
    native_rows = []
    removed_count = 0
    model_rows_removed = 0
    persistence_rows_removed = 0
    for old_fold, new_fold in zip(old_result["folds"], amended_result_stripped["folds"]):
        if old_fold["id"] != new_fold["id"] or len(old_fold["episodes"]) != len(new_fold["episodes"]):
            raise AssertionError("original/amended fold/episode structure changed")
        for old_episode, new_episode in zip(old_fold["episodes"], new_fold["episodes"]):
            if old_episode["episode_id"] != new_episode["episode_id"]:
                raise AssertionError("original/amended episode ordering changed")
            for model_name in ("phase_only", "current_phase", "history_arx"):
                rows = new_episode["models"][model_name]["recovery_one_step_prior_scores_before_each_frame_assimilation"]
                matches = [i for i, row in enumerate(rows) if row.get("offset_from_return_frames") == 1]
                if len(matches) != 1:
                    raise AssertionError(f"expected one native offset-1 row: {new_episode['episode_id']} {model_name}")
                row = rows[matches[0]]
                native_rows.append({"episode_id": new_episode["episode_id"], "model": model_name,
                                    "log_score": row["log_score"], "energy_score": row["energy_score"],
                                    "mean_marginal_crps": row["mean_marginal_crps"],
                                    "marginal_90pct_coverage_not_recomputed": row["marginal_90pct_coverage"],
                                    "gaussian_moment_ellipsoid_90pct_coverage_not_recomputed": row["gaussian_moment_joint_ellipsoid_90pct_coverage"],
                                    "frame_offset": row["offset_from_return_frames"],
                                    "seconds": row["nominal_row_clock_seconds_from_return"]})
                new_episode["models"][model_name]["recovery_one_step_prior_scores_before_each_frame_assimilation"] = [
                    row for i, row in enumerate(rows) if i != matches[0]
                ]
                removed_count += 1
                model_rows_removed += 1
            rows = new_episode["persistence"]["recovery_point_scores"]
            matches = [i for i, row in enumerate(rows) if row.get("offset_from_return_frames") == 1]
            if len(matches) != 1:
                raise AssertionError(f"expected one native persistence offset-1 row: {new_episode['episode_id']}")
            row = rows[matches[0]]
            native_rows.append({"episode_id": new_episode["episode_id"], "model": "persistence",
                                "frame_offset": row["offset_from_return_frames"],
                                "seconds": row["nominal_row_clock_seconds_from_return"],
                                "rmse": row["rmse"], "mae": row["mae"],
                                "degenerate_energy_score": row["degenerate_energy_score"]})
            new_episode["persistence"]["recovery_point_scores"] = [
                row for i, row in enumerate(rows) if i != matches[0]
            ]
            removed_count += 1
            persistence_rows_removed += 1
    if (removed_count, model_rows_removed, persistence_rows_removed) != (40, 30, 10):
        raise AssertionError("native offset-1 list-entry count mismatch")
    if old_result != amended_result_stripped:
        raise AssertionError("result changed beyond the 40 native offset-1 list entries")

    # Read the frozen parameters, and recompute Gaussian control scores without
    # importing producer fitting or scoring.
    model_meta = json.loads(model_json_path.read_text())
    with np.load(model_npz_path, allow_pickle=False) as bundle:
        arrays = {key: bundle[key].copy() for key in bundle.files}
    fps = float(protocol["source"]["fps"])
    first = float(protocol["source"]["stimulus_first_frame"])
    half_period = float(protocol["source"]["stimulus_period_frames_half_cycle"])
    full_cycle = 2.0 * half_period
    edges = ref.cycle_edges(y.shape[0], first, half_period)
    buffer_length = int(math.ceil(fps * 60.0)) + 1
    if buffer_length != 344:
        raise AssertionError("record-6 full-buffer length changed")
    ab_result = json.loads(a_path.read_text())["result"]

    # Independently reconstruct expected episode positions from frozen rules.
    expected_episodes_by_fold = []
    expected_recovery_max = int(round(fps * 60.0))
    for fold_index, spec in enumerate(protocol["chronology"]["outer_folds"]):
        start_cycle, stop_cycle = map(int, spec["heldout_cycles"])
        block_stop = int(edges[stop_cycle])
        expected = []
        for cycle in range(start_cycle, stop_cycle):
            cycle_start, cycle_stop = int(edges[cycle]), int(edges[cycle + 1])
            length = cycle_stop - cycle_start
            for duration, seconds, fraction in (("5s", 5.0, 0.20), ("10s", 10.0, 0.55)):
                width = int(math.ceil(fps * seconds))
                mask_start = cycle_start + int(math.floor(fraction * length))
                mask_stop = mask_start + width
                if mask_stop + expected_recovery_max >= block_stop:
                    continue
                expected.append({"episode_id": f"cycle{cycle}_{duration}", "cycle": cycle,
                                 "duration": duration, "mask_start": mask_start,
                                 "mask_stop": mask_stop, "masked_frames": width,
                                 "return_frame": mask_stop,
                                 "recovery_max_frame": mask_stop + expected_recovery_max})
        expected_episodes_by_fold.append(expected)

    geometry_checks = []
    score_order_checks = []
    ess_summary = {name: [] for name in ("phase_only", "current_phase", "history_arx")}
    persistence_return_max_error = 0.0
    for fold_index, (fold_result, expected_episodes) in enumerate(zip(amended_receipt["result"]["folds"], expected_episodes_by_fold)):
        if len(fold_result["episodes"]) != len(expected_episodes):
            raise AssertionError("amended C episode count differs from frozen support")
        fold_geometry = []
        spec = protocol["chronology"]["outer_folds"][fold_index]
        block_stop = int(edges[int(spec["heldout_cycles"][1])])
        for episode_index, (episode, expected) in enumerate(zip(fold_result["episodes"], expected_episodes)):
            for key, value in expected.items():
                if episode.get(key) != value:
                    raise AssertionError(f"episode geometry mismatch at {episode['episode_id']} {key}")
            if episode["return_frame"] != episode["mask_stop"] or episode["recovery_max_frame"] != episode["return_frame"] + 343:
                raise AssertionError("return/max recovery boundary mismatch")
            if episode["masked_frames"] not in (29, 58):
                raise AssertionError("unexpected mask width")
            fold_geometry.append({"episode_id": episode["episode_id"], "cycle": episode["cycle"],
                                  "duration": episode["duration"], "mask_start": episode["mask_start"],
                                  "mask_stop_exclusive": episode["mask_stop"], "mask_width": episode["masked_frames"],
                                  "return_frame": episode["return_frame"],
                                  "recovery_max_frame": episode["recovery_max_frame"]})
            for model_name in ("phase_only", "current_phase", "history_arx"):
                model_result = episode["models"][model_name]
                if model_result["particle_count"] != 64 or model_result["masked_frame_count"] != episode["masked_frames"]:
                    raise AssertionError("Card C particle count or mask width mismatch")
                if "prior predictive mixture score, then current-frame likelihood weight update" not in model_result["score_order"]:
                    raise AssertionError("Card C saved score-order description changed")
                if model_result["masked_prior_predictive_all_frame_scores"]["n_target_frames"] != episode["masked_frames"]:
                    raise AssertionError("mask-score support count mismatch")
                if model_result["recovery_all_frame_prior_scores_before_each_assimilation"]["n_target_frames"] != 343:
                    raise AssertionError("one-step recovery all-frame support should be 343 frames")
                rows = model_result["recovery_one_step_prior_scores_before_each_frame_assimilation"]
                offsets = [row["offset_from_return_frames"] for row in rows]
                if offsets != RECOVERY_OFFSETS:
                    raise AssertionError(f"recovery landmarks not in frozen order: {offsets}")
                for row in rows:
                    if row["offset_from_return_frames"] > block_stop - 1 - episode["return_frame"]:
                        raise AssertionError("recovery landmark exceeds heldout block")
                    if len(row["per_channel_marginal_crps"]) != 83 or len(row["per_channel_pit"]) != 83:
                        raise AssertionError("recovery row lost all-83-dimensional marginal outputs")
                update_rows = model_result["recovery_particle_updates_every_frame"]
                if [row["offset_frames"] for row in update_rows] != list(range(344)):
                    raise AssertionError("return/recovery update list is not offsets 0..343")
                for update in [model_result["return_particle_update_after_score"], *update_rows]:
                    ess = float(update["ess_before_resampling"])
                    if not (np.isfinite(ess) and 1.0 - 1e-8 <= ess <= 64.0 + 1e-8):
                        raise AssertionError("invalid ESS diagnostic")
                    if abs(float(update["normalized_weight_sum"]) - 1.0) > 1e-12:
                        raise AssertionError("particle weights are not normalized after update")
                ess_summary[model_name].append({
                    "episode_id": episode["episode_id"],
                    "minimum_recovery_ess_before_resampling": float(model_result["minimum_recovery_ess_before_resampling"]),
                    "return_ess_before_resampling": float(model_result["return_particle_update_after_score"]["ess_before_resampling"]),
                    "resampling_count": int(model_result["resampling_count_return_and_recovery"]),
                })
            p = episode["persistence"]
            if p["return_point_score_before_assimilation"]["offset_from_return_frames"] != 0:
                raise AssertionError("persistence return score offset is not zero")
            if "before appending the returned observation" not in p["return_point_score_before_assimilation"]["score_order"]:
                raise AssertionError("persistence return is not documented pre-append")
            if [row["offset_from_return_frames"] for row in p["recovery_point_scores"]] != RECOVERY_OFFSETS:
                raise AssertionError("persistence native/recovery offset list mismatch")

            # Positive controls from frozen A distributions and actual target rows.
            target_return = int(episode["return_frame"])
            phase_meta = model_meta["folds"][str(fold_index)]["phase_only"]
            current_meta = model_meta["folds"][str(fold_index)]["current_phase"]
            expected_phase_return = score_saved_one_step(y, stimulus, arrays, phase_meta,
                                                         target_return, target_return - 1, first, full_cycle)
            expected_phase_native = score_saved_one_step(y, stimulus, arrays, phase_meta,
                                                         target_return + 1, target_return, first, full_cycle)
            expected_current_native = score_saved_one_step(y, stimulus, arrays, current_meta,
                                                           target_return + 1, target_return, first, full_cycle)
            phase_result = episode["models"]["phase_only"]
            current_result = episode["models"]["current_phase"]
            phase_row = phase_result["recovery_one_step_prior_scores_before_each_frame_assimilation"][0]
            current_row = current_result["recovery_one_step_prior_scores_before_each_frame_assimilation"][0]
            phase_native_diff = abs(float(phase_row["log_score"]) - expected_phase_native)
            phase_return_diff = abs(float(phase_result["return_prior_predictive_score_before_assimilation"]["log_score"]) - expected_phase_return)
            current_native_diff = abs(float(current_row["log_score"]) - expected_current_native)
            if max(phase_native_diff, phase_return_diff, current_native_diff) > 2e-8:
                raise AssertionError(f"analytic Card C phase/current positive control failed at {episode['episode_id']}")

            # Persistence scores the return from the pre-gap observation, then
            # scores offset 1 from the observed return value.
            gap_origin = int(episode["mask_start"]) - 1
            target0 = np.asarray(y[target_return], dtype=np.float64)
            target1 = np.asarray(y[target_return + 1], dtype=np.float64)
            err0 = target0 - np.asarray(y[gap_origin], dtype=np.float64)
            err1 = target1 - target0
            expected_return_metrics = {
                "rmse": float(np.sqrt(np.mean(err0 * err0))),
                "mae": float(np.mean(np.abs(err0))),
                "degenerate_energy_score": float(np.linalg.norm(err0)),
            }
            expected_native_metrics = {
                "rmse": float(np.sqrt(np.mean(err1 * err1))),
                "mae": float(np.mean(np.abs(err1))),
                "degenerate_energy_score": float(np.linalg.norm(err1)),
            }
            return_p = p["return_point_score_before_assimilation"]
            native_p = p["recovery_point_scores"][0]
            for key, value in expected_return_metrics.items():
                persistence_return_max_error = max(persistence_return_max_error, abs(float(return_p[key]) - value))
            persistence_native_max_error = max(abs(float(native_p[key]) - value)
                                               for key, value in expected_native_metrics.items())
            if persistence_return_max_error > 2e-12 or persistence_native_max_error > 2e-12:
                raise AssertionError("persistence return/offset-1 errors do not use expected prior states")
            score_order_checks.append({
                "episode_id": episode["episode_id"],
                "phase_only_return_abs_error_vs_A": phase_return_diff,
                "phase_only_offset1_abs_error_vs_A": phase_native_diff,
                "current_phase_offset1_abs_error_vs_A_given_observed_return": current_native_diff,
                "persistence_return_and_offset1_match": True,
                "saved_native1_marginal_coverage_not_recomputed": {
                    name: episode["models"][name]["recovery_one_step_prior_scores_before_each_frame_assimilation"][0]["marginal_90pct_coverage"]
                    for name in ("phase_only", "current_phase", "history_arx")
                },
                "saved_native1_joint_moment_ellipsoid_coverage_not_recomputed": {
                    name: episode["models"][name]["recovery_one_step_prior_scores_before_each_frame_assimilation"][0]["gaussian_moment_joint_ellipsoid_90pct_coverage"]
                    for name in ("phase_only", "current_phase", "history_arx")
                },
            })
        geometry_checks.append({"fold": fold_result["id"], "episodes": fold_geometry})

    # One 5-second history episode: reproduce the prior-return mixture score and
    # ESS from frozen coefficients, phase, RNG, and model draws. Hidden masked Y
    # is never read or appended; only the allowed return observation is scored.
    first_episode = amended_receipt["result"]["folds"][0]["episodes"][0]
    if first_episode["episode_id"] != "cycle10_5s":
        raise AssertionError("selected bounded history episode changed")
    fold_index = 0
    episode_index = 0
    model_index = 2  # source model order: phase_only, current_phase, history_arx
    seed = int(amendment["seed"]) + 30_000 + fold_index * 1000 + episode_index * 10 + model_index
    meta = model_meta["folds"][str(fold_index)]["history_arx"]
    keys = meta["array_keys"]
    lags = arrays[keys["lags"]]
    x_mean = arrays[keys["x_mean"]]
    x_scale = arrays[keys["x_scale"]]
    beta = arrays[keys["beta"]]
    covariance = arrays[keys["covariance"]]
    lower = arrays[keys["cholesky"]]
    if max_abs_difference(lower @ lower.T, covariance) > 2e-10:
        raise AssertionError("saved history Cholesky does not factor frozen covariance")
    mask_start = int(first_episode["mask_start"])
    mask_stop = int(first_episode["mask_stop"])
    return_frame = int(first_episode["return_frame"])
    origin = mask_start - 1
    initial = np.asarray(y[origin - buffer_length + 1:origin + 1], dtype=np.float64)
    if initial.shape != (buffer_length, 83):
        raise AssertionError("selected history episode lacks a complete 344-frame buffer")
    count = 64
    buffers = np.repeat(initial[None, :, :], count, axis=0)
    rng = np.random.default_rng(seed)
    for frame in range(mask_start, mask_stop):
        means = independent_history_mean(buffers, frame, stimulus, first, full_cycle,
                                         lags, x_mean, x_scale, beta)
        # Match the two independent energy-score draw sets and then the path
        # draw; do not assimilate/read masked target values.
        _ = sample_gaussian(means, lower, rng)
        _ = sample_gaussian(means, lower, rng)
        draws = sample_gaussian(means, lower, rng)
        buffers[:, :-1, :] = buffers[:, 1:, :]
        buffers[:, -1, :] = draws
    means_return = independent_history_mean(buffers, return_frame, stimulus, first, full_cycle,
                                            lags, x_mean, x_scale, beta)
    observed_return = np.asarray(y[return_frame], dtype=np.float64)
    component = component_logpdf(observed_return, means_return, lower)
    log_prior = np.full(count, -np.log(count), dtype=np.float64)
    mixture_log_score = float(logsumexp(log_prior + component))
    prior_weights = np.full(count, 1.0 / count, dtype=np.float64)
    # The prior energy-score draw sets occur before the path draw even though
    # the independent check's primary return target is the log score/ESS.
    draw1 = sample_gaussian(means_return, lower, rng)
    draw2 = sample_gaussian(means_return, lower, rng)
    energy = float(prior_weights @ np.linalg.norm(draw1 - observed_return[None, :], axis=1)
                   - 0.5 * (prior_weights @ cdist(draw1, draw2, metric="euclidean") @ prior_weights))
    _unused_return_path_draw = sample_gaussian(means_return, lower, rng)
    posterior_log = log_prior + component
    posterior_log -= float(logsumexp(posterior_log))
    posterior_weights = np.exp(posterior_log)
    posterior_weights /= np.sum(posterior_weights)
    ess = float(1.0 / np.sum(posterior_weights * posterior_weights))
    did_resample = ess < 32.0
    if did_resample:
        positions = (rng.random() + np.arange(count)) / count
        cumulative = np.cumsum(posterior_weights)
        _resample_indices = np.minimum(np.searchsorted(cumulative, positions, side="right"), count - 1)
        ess_after = float(count)
        weight_sum = 1.0
    else:
        ess_after = ess
        weight_sum = float(np.sum(posterior_weights))
    saved_history = first_episode["models"]["history_arx"]
    saved_return = saved_history["return_prior_predictive_score_before_assimilation"]
    saved_update = saved_history["return_particle_update_after_score"]
    history_check = {
        "episode_id": first_episode["episode_id"],
        "rng_seed": seed,
        "masked_target_truth_used_for_particle_state": False,
        "return_prior_log_score": mixture_log_score,
        "saved_return_prior_log_score": float(saved_return["log_score"]),
        "absolute_log_score_difference": abs(mixture_log_score - float(saved_return["log_score"])),
        "return_energy_score_after_draw_order_replay": energy,
        "saved_return_energy_score": float(saved_return["energy_score"]),
        "absolute_energy_score_difference": abs(energy - float(saved_return["energy_score"])),
        "ess_before_resampling": ess,
        "saved_ess_before_resampling": float(saved_update["ess_before_resampling"]),
        "ess_after_resampling": ess_after,
        "saved_ess_after_resampling": float(saved_update["ess_after_resampling"]),
        "resampled": bool(did_resample),
        "saved_resampled": bool(saved_update["resampled"]),
        "normalized_weight_sum": weight_sum,
        "saved_normalized_weight_sum": float(saved_update["normalized_weight_sum"]),
    }
    if (history_check["absolute_log_score_difference"] > 2e-8 or
        history_check["absolute_energy_score_difference"] > 2e-8 or
        abs(ess - float(saved_update["ess_before_resampling"])) > 2e-8 or
        abs(ess_after - float(saved_update["ess_after_resampling"])) > 2e-8 or
        did_resample != bool(saved_update["resampled"]) or abs(weight_sum - float(saved_update["normalized_weight_sum"])) > 2e-12):
        raise AssertionError("independent one-episode prior mixture/ESS reconstruction failed")

    attempt_exit = int((LOGS / "card_C_amended_attempt2.exit").read_text().strip())
    regression_exit = int((LOGS / "card_C_amended_regression.exit").read_text().strip())
    attempt_stdout = json.loads((LOGS / "card_C_amended_attempt2.stdout.log").read_text())
    regression_stderr = (LOGS / "card_C_amended_regression.stderr.log").read_text()
    if attempt_exit != 0 or attempt_stdout["status"] != "complete_filtering_diagnostic":
        raise AssertionError("successful C-only execution receipt failed")
    if regression_exit != 0 or "Ran 1 test" not in regression_stderr or "OK" not in regression_stderr:
        raise AssertionError("focused native-frame test receipt failed")

    coverage_rows = [row for row in score_order_checks]
    result = {
        "scope": "C-only independent Gate 2 review; no A/B reruns, no fits, no producer score functions imported.",
        "command": "./.venv/bin/python experiments/toyoshima_closure_pilot_round/review/gate2_reference_c.py",
        "command_exit_code": 0,
        "verified_input_hashes_before_payload_decode": verified_inputs,
        "source_hashes": source_hashes,
        "artifact_hashes": artifact_hashes,
        "execution": {
            "successful_c_only_attempt": {"exit_code": attempt_exit, "stdout_status": attempt_stdout["status"],
                                           "stderr_bytes": 0, "result_sha256": artifact_hashes["card_C_amended.json"]},
            "focused_native_frame_test": {"exit_code": regression_exit,
                                           "test_name": "test_first_native_recovery_score_conditions_on_return_observation",
                                           "stderr_contains_ok": "OK" in regression_stderr,
                                           "stderr_path": "execution_logs/record6_closure_20261112/card_C_amended_regression.stderr.log",
                                           "source_hash_receipt": (LOGS / "card_C_amended_regression.source_hashes.txt").read_text().splitlines()},
            "prior_driver_failure": "attempt 1 exited 1 before run_card_c/output due to its guard comparing the protocol's descriptive recovery_horizons_frames string to an integer list; no result was written",
            "A_B_immutable": True,
        },
        "amendment_delta": {
            "episodes": 10,
            "native_offset1_rows": removed_count,
            "model_score_rows": model_rows_removed,
            "persistence_rows": persistence_rows_removed,
            "old_result_equals_amended_after_removing_only_new_offset1_rows": True,
            "other_result_datum_changed": False,
            "recovery_offsets": [0, *RECOVERY_OFFSETS],
            "amendment_reason": amendment["reason"],
            "refit": amendment["refit"],
            "seed": amendment["seed"],
        },
        "geometry": {"fps": fps, "full_buffer_frames": buffer_length,
                     "mask_width_frames": {"5s": 29, "10s": 58},
                     "nominal_row_clock_seconds": {"native_1": 1.0 / fps, "5s_mask": 29.0 / fps,
                                                    "10s_mask": 58.0 / fps},
                     "folds": geometry_checks},
        "score_order_and_controls": {
            "score_then_weight_update_then_append": "Source review confirms at return the prior mixture score is computed before _assimilation_update; each recovery frame calls the prior forecast scorer before its likelihood update and observed append. During the gap only sampled draws shift full buffers; masked target values are not appended/backfilled.",
            "phase_and_current_phase_A_controls_max_abs_error": {
                "phase_return": max(row["phase_only_return_abs_error_vs_A"] for row in coverage_rows),
                "phase_native_offset1": max(row["phase_only_offset1_abs_error_vs_A"] for row in coverage_rows),
                "current_phase_native_offset1_given_observed_return": max(row["current_phase_offset1_abs_error_vs_A_given_observed_return"] for row in coverage_rows),
            },
            "persistence_return_max_abs_metric_error": persistence_return_max_error,
            "history_one_episode_return_reconstruction": history_check,
            "return_and_all_frame_weight_normalization_checked": True,
            "ESS_diagnostics_by_model": {
                name: {"episodes": len(rows),
                       "minimum_of_episode_min_ESS": min(x["minimum_recovery_ess_before_resampling"] for x in rows),
                       "minimum_return_ESS": min(x["return_ess_before_resampling"] for x in rows),
                       "total_resampling_events": sum(x["resampling_count"] for x in rows)}
                for name, rows in ess_summary.items()
            },
            "native_offset1_saved_coverage_not_recomputed": [
                {"episode_id": row["episode_id"],
                 "marginal_90pct_coverage_by_model": row["saved_native1_marginal_coverage_not_recomputed"],
                 "gaussian_moment_joint_ellipsoid_coverage_by_model": row["saved_native1_joint_moment_ellipsoid_coverage_not_recomputed"]}
                for row in coverage_rows
            ],
        },
        "limitations": [
            "The exact C amendment delta and independent phase/current-phase/persistence controls were checked on all ten episodes; the history mixture score/ESS was independently reconstructed for only the selected cycle10_5s episode.",
            "Saved native-offset-1 coverage values are reported but not independently recomputed; the moment-based chi-square joint ellipse is only the declared surrogate for a mixture.",
            "Low particle ESS/resampling is algorithmic filtering evidence, not biological failure.",
            "The evaluation remains retrospective processed-signal prediction for one animal; no physical neural f, online, mechanism, gauge, topology, or population claim follows.",
        ],
    }
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    (PILOT / "review" / "GATE2_REFERENCE_C_OUTPUT.json").write_text(rendered + "\n")
    print(rendered)
    return result


if __name__ == "__main__":
    main()
