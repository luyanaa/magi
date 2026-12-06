"""Result-blind primitive smoke on an already-exposed legacy calibration.

Reads only the frozen old sample-9 archive. It does not import producer or
legacy model/audit helpers, does not score a new E5 window, and writes no files.
The JSON receipt is emitted to stdout for explicit review and tool-based save.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from independent_audit import apply_standardized_correction, compare_numeric, standardized_ridge_lstsq

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE_PATH = ROOT / "experiments/toyoshima_gain_kernel_20261030/evidence_v2.tar"
RUN_MANIFEST_PATH = ROOT / "experiments/toyoshima_gain_kernel_20261030/portable_replay/run_manifest.json"
SAMPLE = "9"
NEURON = "ASER"
PARAM_ATOL = 1e-8
PARAM_RTOL = 1e-10
PRED_ATOL = 1e-8
PRED_RTOL = 1e-10
EXPECTED_ARCHIVE_SHA256 = "9b77fbc23e6a22290a3d0981ac52f09d96ba68ec4f0d265b77482e38cef7a031"
EXPECTED_NPZ_SHA256 = "284254a8fc19820d4dd741386e9492229c82cbeacadf3c17196372a90a00358d"
EXPECTED_JSON_SHA256 = "55820284b514f7cdc69b9d79e028c8307a611efe05b8e1739d9940ceccc77612"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_member(path: str) -> dict:
    manifest = json.loads(RUN_MANIFEST_PATH.read_text(encoding="utf-8"))
    return next(item for item in manifest["archive_member_index"] if item["path"] == path)


def scalar_comparison(actual: float, expected: float, atol: float, rtol: float) -> dict:
    result = compare_numeric(
        np.asarray([actual], dtype=np.float64),
        np.asarray([expected], dtype=np.float64),
        absolute_tolerance=atol,
        relative_tolerance=rtol,
    )
    return {
        "status": result.status,
        "actual": float(actual),
        "cached": float(expected),
        "absolute_difference": result.max_absolute_difference,
        "scaled_difference": result.max_scaled_difference,
        "within_tolerance": result.within_tolerance,
    }


def vector_comparison(actual, expected, atol: float, rtol: float) -> dict:
    result = compare_numeric(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        absolute_tolerance=atol,
        relative_tolerance=rtol,
    )
    return {
        "status": result.status,
        "shape_finite_pairs": result.finite_pairs,
        "matched_nan_pairs": result.matched_nan_pairs,
        "max_absolute_difference": result.max_absolute_difference,
        "max_scaled_difference": result.max_scaled_difference,
        "within_tolerance": result.within_tolerance,
    }


def load_case_members() -> tuple[bytes, bytes, dict]:
    archive_sha = hashlib.sha256()
    with ARCHIVE_PATH.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            archive_sha.update(block)
    if archive_sha.hexdigest() != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError("old evidence archive SHA-256 changed")
    npz_name = f"cases/primary20/sample_{SAMPLE}.npz"
    json_name = f"cases/primary20/sample_{SAMPLE}.json"
    expected_npz = manifest_member(npz_name)
    expected_json = manifest_member(json_name)
    if expected_npz["sha256"] != EXPECTED_NPZ_SHA256 or expected_json["sha256"] != EXPECTED_JSON_SHA256:
        raise RuntimeError("old run-manifest member digest differs from the preselected sample-9 pin")
    with tarfile.open(ARCHIVE_PATH, mode="r") as tar:
        npz_member = tar.extractfile(npz_name)
        json_member = tar.extractfile(json_name)
        if npz_member is None or json_member is None:
            raise RuntimeError("sample-9 old archive member is missing")
        npz_bytes = npz_member.read()
        json_bytes = json_member.read()
    if len(npz_bytes) != expected_npz["bytes"] or sha256(npz_bytes) != expected_npz["sha256"]:
        raise RuntimeError("sample-9 NPZ size/digest mismatch")
    if len(json_bytes) != expected_json["bytes"] or sha256(json_bytes) != expected_json["sha256"]:
        raise RuntimeError("sample-9 JSON size/digest mismatch")
    return npz_bytes, json_bytes, {
        "archive_sha256": archive_sha.hexdigest(),
        "npz_bytes": len(npz_bytes),
        "npz_sha256": sha256(npz_bytes),
        "json_bytes": len(json_bytes),
        "json_sha256": sha256(json_bytes),
    }


def fit_spec(case: dict, arrays: dict[str, np.ndarray], channel_index: int, arm: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    cal_y = np.asarray(arrays["truth_cal_early"][:, channel_index], dtype=np.float64)
    known = np.asarray(arrays["known_cal_early"], dtype=np.float64)
    valid_truth = np.asarray(arrays["valid_truth_cal_early"][:, channel_index], dtype=bool)
    source_input_beta = np.asarray(arrays["src_input_beta"][channel_index], dtype=np.float64)
    source_input_intercept = float(arrays["src_input_intercept"][channel_index])
    source_phase_beta = np.asarray(arrays["src_phase_beta"][channel_index], dtype=np.float64)
    source_phase_intercept = float(arrays["src_phase_intercept"][channel_index])

    drift = known[:, 0]
    u_features = known[:, 1:6]
    phase_features = known[:, 11:17]
    if arm in ("input_gain_primary", "five_coefficient_flexibility_reference"):
        if not np.isfinite(source_input_beta).all() or not np.isfinite(source_input_intercept):
            raise RuntimeError("sample-9 ASER fixed input source is not finite")
        input_component = u_features @ source_input_beta[1:]
        base = source_input_intercept + drift * source_input_beta[0] + input_component
        columns = input_component[:, None] if arm == "input_gain_primary" else u_features
    elif arm == "phase_template_control":
        if not np.isfinite(source_phase_beta).all() or not np.isfinite(source_phase_intercept):
            raise RuntimeError("sample-9 ASER fixed phase source is not finite")
        phase_component = phase_features @ source_phase_beta[1:]
        base = source_phase_intercept + drift * source_phase_beta[0] + phase_component
        columns = phase_component[:, None]
    else:
        raise ValueError(f"unsupported smoke arm: {arm}")

    valid = valid_truth & np.isfinite(base) & np.isfinite(columns).all(axis=1)
    residual = cal_y[valid] - base[valid]
    fit = standardized_ridge_lstsq(residual, columns[valid], alpha=0.001, minimum_rows=100)
    detail = case["primary_fits"]["early"][arm]
    if fit.get("status") != "fitted" or detail.get("status") != "fitted":
        raise RuntimeError(f"selected smoke fit is not fitted: independent={fit.get('status')}, cached={detail.get('status')}")
    return fit, base, columns, valid


def compare_fit(fit: dict, cached: dict) -> dict:
    fields = {
        "intercept_centered": scalar_comparison(fit["intercept_centered"], cached["intercept_centered"], PARAM_ATOL, PARAM_RTOL),
        "intercept_original": scalar_comparison(fit["intercept_original"], cached["intercept_original"], PARAM_ATOL, PARAM_RTOL),
        "mean_x": vector_comparison(fit["mean_x"], cached["mean_x"], PARAM_ATOL, PARAM_RTOL),
        "sd_x": vector_comparison(fit["sd_x"], cached["sd_x"], PARAM_ATOL, PARAM_RTOL),
        "theta_standardized": vector_comparison(fit["theta_standardized"], cached["theta_standardized"], PARAM_ATOL, PARAM_RTOL),
        "raw_correction": vector_comparison(fit["raw_correction"], cached["raw_correction"], PARAM_ATOL, PARAM_RTOL),
    }
    fields["n_calibration_exact"] = {
        "independent": int(fit["n_calibration"]),
        "cached": int(cached["n_calibration"]),
        "equal": int(fit["n_calibration"]) == int(cached["n_calibration"]),
    }
    fields["rank_exact"] = {
        "independent": int(fit["rank"]),
        "cached": int(cached["rank"]),
        "equal": int(fit["rank"]) == int(cached["rank"]),
    }
    fields["condition_standardized"] = scalar_comparison(
        fit["condition_standardized"], cached["condition_standardized"], PARAM_ATOL, PARAM_RTOL
    )
    if "delta_g" in cached:
        fields["delta_g"] = scalar_comparison(fit["raw_correction"][0], cached["delta_g"], PARAM_ATOL, PARAM_RTOL)
        fields["effective_gain_g"] = scalar_comparison(
            1.0 + fit["raw_correction"][0], cached["effective_gain_g"], PARAM_ATOL, PARAM_RTOL
        )
    if "delta_p" in cached:
        fields["delta_p"] = scalar_comparison(fit["raw_correction"][0], cached["delta_p"], PARAM_ATOL, PARAM_RTOL)
        fields["effective_gain_p"] = scalar_comparison(
            1.0 + fit["raw_correction"][0], cached["effective_gain_p"], PARAM_ATOL, PARAM_RTOL
        )
    if "delta_beta" in cached:
        fields["delta_beta"] = vector_comparison(fit["raw_correction"], cached["delta_beta"], PARAM_ATOL, PARAM_RTOL)
    return fields


def comparison_passed(fields: dict) -> bool:
    for value in fields.values():
        if isinstance(value, dict) and "within_tolerance" in value and not value["within_tolerance"]:
            return False
        if isinstance(value, dict) and "equal" in value and not value["equal"]:
            return False
    return True


def main() -> None:
    npz_bytes, json_bytes, pins = load_case_members()
    metadata = json.loads(json_bytes)
    channels = [item for item in metadata["channels"] if item["literal_neuron"] == NEURON]
    if len(channels) != 1:
        raise RuntimeError(f"expected one literal {NEURON} channel, found {len(channels)}")
    case = channels[0]
    channel_index = int(case["channel_index"])
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}

    required = {
        "names", "known_cal_early", "truth_cal_early", "valid_truth_cal_early", "valid_known_cal_early",
        "src_input_beta", "src_input_intercept", "src_phase_beta", "src_phase_intercept",
        "known_near", "pred_early_near", "valid_truth_near", "valid_known_near",
    }
    missing = sorted(required - arrays.keys())
    if missing:
        raise RuntimeError(f"sample-9 archive missing smoke keys: {missing}")
    names = arrays["names"].astype(str).tolist()
    if names[channel_index] != NEURON:
        raise RuntimeError("JSON and NPZ literal neuron/channel mapping disagree")
    arm_order = metadata["primary_input_arms"]

    results = {}
    all_fields_pass = True
    for arm in ("input_gain_primary", "phase_template_control", "five_coefficient_flexibility_reference"):
        fit, cal_base, cal_columns, valid = fit_spec(case, arrays, channel_index, arm)
        cached = case["primary_fits"]["early"][arm]
        parameter_differences = compare_fit(fit, cached)
        all_fields_pass = all_fields_pass and comparison_passed(parameter_differences)

        known_near = np.asarray(arrays["known_near"], dtype=np.float64)
        drift_near = known_near[:, 0]
        u_near = known_near[:, 1:6]
        phase_near = known_near[:, 11:17]
        input_beta = np.asarray(arrays["src_input_beta"][channel_index], dtype=np.float64)
        input_intercept = float(arrays["src_input_intercept"][channel_index])
        phase_beta = np.asarray(arrays["src_phase_beta"][channel_index], dtype=np.float64)
        phase_intercept = float(arrays["src_phase_intercept"][channel_index])
        input_component_near = u_near @ input_beta[1:]
        input_base_near = input_intercept + drift_near * input_beta[0] + input_component_near
        phase_component_near = phase_near @ phase_beta[1:]
        phase_base_near = phase_intercept + drift_near * phase_beta[0] + phase_component_near
        if arm == "input_gain_primary":
            target_base, target_columns = input_base_near, input_component_near[:, None]
        elif arm == "phase_template_control":
            target_base, target_columns = phase_base_near, phase_component_near[:, None]
        else:
            target_base, target_columns = input_base_near, u_near
        independent_prediction = apply_standardized_correction(target_base, target_columns, fit)
        arm_index = int(arm_order.index(arm))
        cached_prediction = np.asarray(arrays["pred_early_near"][arm_index, :, channel_index], dtype=np.float64)
        prediction_difference = compare_numeric(
            independent_prediction,
            cached_prediction,
            absolute_tolerance=PRED_ATOL,
            relative_tolerance=PRED_RTOL,
        )
        prediction_comparison = {
            "status": prediction_difference.status,
            "finite_pairs": prediction_difference.finite_pairs,
            "matching_nan_pairs": prediction_difference.matched_nan_pairs,
            "max_absolute_difference": prediction_difference.max_absolute_difference,
            "max_scaled_difference": prediction_difference.max_scaled_difference,
            "within_tolerance": prediction_difference.within_tolerance,
        }
        all_fields_pass = all_fields_pass and prediction_difference.within_tolerance

        cal_truth = np.asarray(arrays["truth_cal_early"][:, channel_index], dtype=np.float64)[valid]
        cal_residual = cal_truth - cal_base[valid]
        predictor = cal_columns[valid]
        results[arm] = {
            "cached_fit_status": cached["status"],
            "independent_fit_status": fit["status"],
            "n_calibration_valid": int(np.count_nonzero(valid)),
            "calibration_rows_nonzero_mean_evidence": {
                "truth_mean": float(np.mean(cal_truth)),
                "base_mean": float(np.mean(cal_base[valid])),
                "residual_mean": float(np.mean(cal_residual)),
                "predictor_means": np.mean(predictor, axis=0).tolist(),
                "predictor_population_sd_ddof0": np.sqrt(np.mean((predictor - np.mean(predictor, axis=0)) ** 2, axis=0)).tolist(),
            },
            "fit_parameter_differences": parameter_differences,
            "near_prediction_comparison_no_loss_scored": prediction_comparison,
            "fit_method": "independent standardized_ridge_lstsq: actual rows, calibration-only means/SD, explicit intercept, augmented weighted lstsq and alpha=0.001 ridge pseudo-rows",
        }

    output = {
        "schema": "toyoshima_e5_independent_old_calibration_smoke_v1",
        "status": "PASS" if all_fields_pass else "TECHNICAL_MISMATCH",
        "scope": "Already-exposed legacy sample_9 ASER early calibration only; no new E5 windows, fits, outcomes, or losses were opened or computed.",
        "new_e5_outcomes_accessed": False,
        "new_e5_window_fit_or_scoring": False,
        "case": {"sample_id": SAMPLE, "animal": metadata["animal"], "anesthesia": metadata["anesthesia"], "literal_neuron": NEURON, "channel_index": channel_index},
        "source_pins": pins,
        "tolerances": {"fit_parameters": {"absolute": PARAM_ATOL, "relative": PARAM_RTOL}, "near_predictions": {"absolute": PRED_ATOL, "relative": PRED_RTOL}},
        "arms": results,
        "interpretation_limit": "A smoke comparison on already-exposed archived calibration data demonstrates that the independent solver reproduces selected old fitted parameters and stored near predictions. It does not validate new E5 windows, all-20 source availability, or biological claims.",
    }
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
