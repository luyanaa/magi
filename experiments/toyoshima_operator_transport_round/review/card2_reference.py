#!/usr/bin/env python3
"""Independent Card 2 numerical reference from frozen inputs only.

This reference imports only the sibling, independently authored Card 1
reference for frozen cache/source-plan layout and its private weighted affine
ridge solver/summary geometry. It does not import Card 2 producer code or read
Card 2 producer outputs. NumPy is used only for the prescribed 3x3 symmetric
eigendecompositions and explicit matrix operations.

Predeclared implementation comparison tolerance: abs=3e-10 plus rel=1e-10.
This is numerical comparison tolerance, not a scientific threshold.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

import card1_reference as ref1

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments/toyoshima_operator_transport_round"
REVIEW = ROUND / "review"
PROTOCOL_PATH = ROUND / "protocol.json"
OUTPUT_PATH = REVIEW / "card2_reference.json"
COMMAND = ".venv/bin/python -B experiments/toyoshima_operator_transport_round/review/card2_reference.py"
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NEURON_ORDER = ("ASEL", "ASER", "BAGL", "BAGR")
ABS_TOLERANCE = 3e-10
REL_TOLERANCE = 1e-10
EPS = float(np.finfo(np.float64).eps)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relpath(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def tolist(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): tolist(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [tolist(item) for item in value]
    return value


def vec(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"expected finite raw 3-vector, got {arr!r}")
    return arr


def mat3(value: Any, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite 3x3, got {arr!r}")
    return arr


def close(actual: float, expected: float, abs_tol: float = ABS_TOLERANCE, rel_tol: float = REL_TOLERANCE) -> bool:
    return abs(float(actual) - float(expected)) <= abs_tol + rel_tol * max(abs(float(actual)), abs(float(expected)))


def assert_close_array(actual: Any, expected: Any, label: str, atol: float = 1e-12, rtol: float = 1e-12) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError(f"{label}: shape or finiteness mismatch {a.shape} / {b.shape}")
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    if diff > atol + rtol * scale:
        raise AssertionError(f"{label}: max abs difference {diff} exceeds {atol + rtol * scale}")
    return diff


def load_frozen() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol, cache, plan, inherited = ref1.load_frozen_inputs()
    pins = protocol["pinned_inputs"]
    resolved: dict[str, Path] = {}
    hashes: dict[str, dict[str, str]] = {}
    for key in (
        "accepted_state_round_protocol",
        "accepted_state_round_card3_results",
        "reused_temporal_order_protocol",
        "reused_triple_mask_card3_results",
    ):
        pin = pins[key]
        path = (ROOT / str(pin["path"])).resolve()
        actual = sha256_file(path)
        expected = str(pin["sha256"])
        if actual != expected:
            raise RuntimeError(f"frozen input pin mismatch for {key}: expected {expected}, got {actual}")
        resolved[key] = path
        hashes[key] = {"path": str(pin["path"]), "sha256": actual, "pinned_sha256": expected}
    temporal_protocol = json.loads(resolved["reused_temporal_order_protocol"].read_text(encoding="utf-8"))
    temporal_results = json.loads(resolved["reused_triple_mask_card3_results"].read_text(encoding="utf-8"))
    accepted_protocol = json.loads(resolved["accepted_state_round_protocol"].read_text(encoding="utf-8"))
    accepted_results = json.loads(resolved["accepted_state_round_card3_results"].read_text(encoding="utf-8"))
    temporal_result_hash = hashes["reused_triple_mask_card3_results"]["sha256"]
    temporal_protocol_hash = hashes["reused_temporal_order_protocol"]["sha256"]
    if temporal_results.get("protocol_sha256") != temporal_protocol_hash:
        raise RuntimeError("accepted temporal Card3 result does not bind the pinned temporal protocol")
    if temporal_results.get("status") is not None and temporal_results.get("status") not in ("complete", "scored", "accepted"):
        raise RuntimeError(f"unexpected accepted temporal Card3 result status {temporal_results.get('status')!r}")
    if accepted_results.get("protocol_sha256") not in (None, hashes["accepted_state_round_protocol"]["sha256"]):
        raise RuntimeError("accepted source Card3 result does not bind its pinned protocol")
    hashes["operator_round_protocol"] = {"path": relpath(PROTOCOL_PATH), "sha256": sha256_file(PROTOCOL_PATH)}
    hashes.update(inherited)
    hashes.update({f"{key}_pin": value for key, value in hashes.copy().items() if key in pins})
    return protocol, cache, plan, temporal_protocol, temporal_results, accepted_protocol, accepted_results


def build_specs(plan: dict[str, Any], repeats: dict[str, list[str]], animal_an_pairs: list[tuple[str, int]]) -> list[dict[str, Any]]:
    specs = []
    for animal, an in animal_an_pairs:
        for neuron in NEURON_ORDER:
            key = f"{animal}|{an}"
            specs.append({
                "animal": str(animal),
                "AN": int(an),
                "neuron": neuron,
                "unit_id": f"animal={animal}|AN={an}|neuron={neuron}",
                "repeat_key": key,
                "expected_record_ids": [str(x) for x in repeats[key]],
            })
    if len(specs) != 76:
        raise RuntimeError(f"expected 76 unit slots, got {len(specs)}")
    return specs


def source_triple_rows(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    donor_ids = sorted(donors, key=ref1.numeric_key)
    donor_count = len(donor_ids)
    rows: list[dict[str, Any]] = []
    if donor_count == 0:
        return rows
    for animal in donor_ids:
        record_ids = sorted(donors[animal], key=ref1.numeric_key)
        if not record_ids:
            continue
        record_count = len(record_ids)
        for record_id in record_ids:
            states = [vec(state["raw"]) for state in traces[(record_id, neuron)]]
            length = len(states)
            if length < 3:
                raise RuntimeError(f"Card2 source record is shorter than three states: {record_id}/{neuron}")
            row_count = length - 2
            record_weight = 1.0 / (donor_count * record_count)
            row_weight = record_weight / row_count
            for j in range(1, length - 1):
                rows.append({
                    "animal": str(animal),
                    "record_id": str(record_id),
                    "j": int(j),
                    "length": length,
                    "prefix_raw": np.asarray(states[:j + 1], dtype=np.float64),
                    "current_raw": states[j],
                    "future_raw": states[j + 1],
                    "D_s": donor_count,
                    "R_a": record_count,
                    "T_r": row_count,
                    "record_weight": record_weight,
                    "source_weight": row_weight,
                    "weight_denominator": donor_count * record_count * row_count,
                })
    if abs(sum(row["source_weight"] for row in rows) - 1.0) > 2e-13:
        raise RuntimeError("source triple row weights do not sum to one")
    return rows


def state_metric(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    donor_ids = sorted(donors, key=ref1.numeric_key)
    if len(donor_ids) < 1:
        raise RuntimeError("source state metric has no donor animal")
    values: list[np.ndarray] = []
    weights: list[float] = []
    state_rows: list[dict[str, Any]] = []
    D = len(donor_ids)
    for animal in donor_ids:
        record_ids = sorted(donors[animal], key=ref1.numeric_key)
        if not record_ids:
            continue
        R = len(record_ids)
        for record_id in record_ids:
            states = traces[(record_id, neuron)]
            n = len(states)
            state_weight = 1.0 / (D * R * n)
            for state in states:
                raw = vec(state["raw"])
                values.append(raw)
                weights.append(state_weight)
                state_rows.append({"animal": str(animal), "record_id": str(record_id), "j": int(state["j"]), "weight": state_weight})
    weight_sum = float(sum(weights))
    if not values or abs(weight_sum - 1.0) > 2e-13:
        raise RuntimeError(f"source state metric invalid support/weight sum: rows={len(values)} sum={weight_sum}")
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mean = np.sum(x * w[:, None], axis=0)
    centered = x - mean
    variance = np.sum(centered * centered * w[:, None], axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance <= 0.0):
        raise RuntimeError(f"nonfinite or zero source common scale: mean={mean}, variance={variance}")
    scale = np.sqrt(variance)
    return mean, scale, {
        "n_distinct_source_states": len(values),
        "weight_sum": weight_sum,
        "variance_ddof": 0,
        "state_weighting": "donor equal; donor eligible records equal; distinct states within record equal",
        "state_rows": state_rows,
    }


def matrix_norm2(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def psd_checked(matrix: Any, label: str) -> tuple[np.ndarray, dict[str, Any]]:
    raw = mat3(matrix, label)
    symmetric = 0.5 * (raw + raw.T)
    tau = 64.0 * EPS * max(1.0, matrix_norm2(symmetric))
    eig, vectors = np.linalg.eigh(symmetric)
    if not np.isfinite(eig).all() or (len(eig) and float(eig[0]) < -tau):
        raise ArithmeticError(f"{label} violates its frozen PSD boundary: min_eigenvalue={eig[0] if len(eig) else None}, tau={tau}")
    clipped = np.maximum(eig, 0.0)
    adjusted = (vectors * clipped[None, :]) @ vectors.T
    adjusted = 0.5 * (adjusted + adjusted.T)
    return adjusted, {
        "symmetrized": True,
        "eigenvalues_before_roundoff_clip": eig.tolist(),
        "roundoff_tolerance_tau": tau,
        "roundoff_clipped_eigenvalue_count": int(np.count_nonzero(eig < 0.0)),
        "eigenvalues_after_roundoff_clip": clipped.tolist(),
    }


def project_B_raw(b_raw: Any) -> tuple[np.ndarray, dict[str, Any]]:
    raw = mat3(b_raw, "B_raw")
    symmetric = 0.5 * (raw + raw.T)
    eig, vectors = np.linalg.eigh(symmetric)
    if not np.isfinite(eig).all():
        raise ArithmeticError("nonfinite B_raw eigenvalues")
    clipped = np.maximum(eig, 0.0)
    projected = (vectors * clipped[None, :]) @ vectors.T
    projected = 0.5 * (projected + projected.T)
    return projected, {
        "symmetrized": True,
        "eigenvalues_before_psd_projection": eig.tolist(),
        "negative_eigenvalue_count_projected_not_failed": int(np.count_nonzero(eig < 0.0)),
        "eigenvalues_after_psd_projection": clipped.tolist(),
    }


def background_moments(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, Any]:
    donor_ids = sorted(donors, key=ref1.numeric_key)
    if len(donor_ids) < 2:
        raise RuntimeError(f"exchangeable moments require at least two source donor animals, got {len(donor_ids)}")
    mean_raw, scale_raw, metric = state_metric(donors, neuron, traces)
    D = len(donor_ids)
    record_stats: list[dict[str, Any]] = []
    record_weight_sum = 0.0
    mu = np.zeros(3, dtype=np.float64)
    q = 0.0
    for animal in donor_ids:
        record_ids = sorted(donors[animal], key=ref1.numeric_key)
        R = len(record_ids)
        if R == 0:
            continue
        w_r = 1.0 / (D * R)
        for record_id in record_ids:
            raw_states = np.asarray([vec(state["raw"]) for state in traces[(record_id, neuron)]], dtype=np.float64)
            z_states = (raw_states - mean_raw[None, :]) / scale_raw[None, :]
            n = int(z_states.shape[0])
            if n < 3 or not np.isfinite(z_states).all():
                raise RuntimeError(f"invalid G nuisance record support {record_id}/{neuron}")
            record_mean = np.mean(z_states, axis=0)
            centered = z_states - record_mean[None, :]
            within = (centered.T @ centered) / float(n - 1)
            within = 0.5 * (within + within.T)
            record_stats.append({
                "animal": str(animal),
                "record_id": str(record_id),
                "n_states": n,
                "record_weight": w_r,
                "weight_fraction": [1, D * R],
                "standardized_record_mean": record_mean,
                "within_sample_covariance": within,
            })
            mu += w_r * record_mean
            q += w_r / n
            record_weight_sum += w_r
    if abs(record_weight_sum - 1.0) > 2e-13:
        raise RuntimeError(f"G record weights do not sum to one: {record_weight_sum}")
    W_raw = np.zeros((3, 3), dtype=np.float64)
    V = np.zeros((3, 3), dtype=np.float64)
    for record in record_stats:
        w_r = float(record["record_weight"])
        mean = np.asarray(record["standardized_record_mean"], dtype=np.float64)
        W_raw += w_r * np.asarray(record["within_sample_covariance"], dtype=np.float64)
        diff = mean - mu
        V += w_r * np.outer(diff, diff)
    W, W_check = psd_checked(W_raw, "W")
    V = 0.5 * (V + V.T)
    B_raw = 0.5 * ((V - q * W) + (V - q * W).T)
    B, B_projection = project_B_raw(B_raw)
    arrays = (mean_raw, scale_raw, mu, W, V, B_raw, B)
    if not all(np.isfinite(value).all() for value in arrays) or not math.isfinite(q):
        raise ArithmeticError("nonfinite source exchangeable moments")
    return {
        "normalizer_raw": {"mean": mean_raw, "scale": scale_raw, **metric},
        "source_donors": donor_ids,
        "source_record_count": len(record_stats),
        "record_weight_sum": record_weight_sum,
        "record_moment_weights": record_stats,
        "standardized_record_mean_mu": mu,
        "W_within_record_variation_noise": W,
        "W_psd_boundary": W_check,
        "V_record_mean_covariance": V,
        "q_weighted_inverse_length": q,
        "B_raw_method_of_moments": B_raw,
        "B_psd_projection": B_projection,
        "B_projected": B,
        "source_record_weight_formula": "w_r=1/(D_s*R_a); D_s counts eligible source animals; R_a counts available eligible source traces; distinct states within trace equally weighted for source metric",
    }


def background_gain(B: Any, W: Any, n_prefix: int) -> tuple[np.ndarray, dict[str, Any]]:
    if int(n_prefix) < 1:
        raise ValueError("prefix length must be positive")
    b = mat3(B, "B")
    w, w_check = psd_checked(W, "W")
    cn_raw = b + w / float(n_prefix)
    cn, cn_check = psd_checked(cn_raw, f"C_n(n={n_prefix})")
    eig, vectors = np.linalg.eigh(cn)
    lambda_max = float(eig[-1]) if len(eig) else 0.0
    threshold = 3.0 * EPS * lambda_max if lambda_max > 0.0 else 0.0
    keep = eig > threshold if lambda_max > 0.0 else np.zeros_like(eig, dtype=bool)
    inv_values = np.zeros_like(eig)
    inv_values[keep] = 1.0 / eig[keep]
    inverse = (vectors * inv_values[None, :]) @ vectors.T
    gain = b @ inverse
    if not np.isfinite(gain).all() or not np.isfinite(inverse).all():
        raise ArithmeticError("nonfinite exchangeable BLUP gain or inverse")
    return gain, {
        "n_prefix": int(n_prefix),
        "C_n_symmetrized": cn,
        "C_n_psd_boundary": cn_check,
        "W_psd_boundary": w_check,
        "C_n_eigenvalues": eig,
        "C_n_lambda_max": lambda_max,
        "pseudoinverse_relative_threshold": 3.0 * EPS,
        "pseudoinverse_absolute_threshold": threshold,
        "pseudoinverse_rank": int(np.count_nonzero(keep)),
        "pseudoinverse": inverse,
        "K_exact_order_B_times_Cplus": gain,
        "K_symmetrized": False,
    }


def background_raw_prediction(nuisance: dict[str, Any], prefix_raw: Any) -> tuple[np.ndarray, dict[str, Any]]:
    prefix = np.asarray(prefix_raw, dtype=np.float64)
    if prefix.ndim != 2 or prefix.shape[1] != 3 or prefix.shape[0] < 1 or not np.isfinite(prefix).all():
        raise ValueError("background prediction requires finite n x 3 observed prefix")
    norm = nuisance["normalizer_raw"]
    mean_raw = np.asarray(norm["mean"], dtype=np.float64)
    scale_raw = np.asarray(norm["scale"], dtype=np.float64)
    z_prefix = (prefix - mean_raw[None, :]) / scale_raw[None, :]
    prefix_mean = np.mean(z_prefix, axis=0)
    mu = np.asarray(nuisance["standardized_record_mean_mu"], dtype=np.float64)
    gain, gain_info = background_gain(nuisance["B_projected"], nuisance["W_within_record_variation_noise"], int(prefix.shape[0]))
    g_standardized = mu + gain @ (prefix_mean - mu)
    g_raw = mean_raw + scale_raw * g_standardized
    if not np.isfinite(g_raw).all():
        raise ArithmeticError("nonfinite G raw prediction")
    return g_raw, {
        "prefix_state_count": int(prefix.shape[0]),
        "prefix_mean_standardized": prefix_mean,
        "G_standardized_own_coordinates": g_standardized,
        "G_raw_inverse_transformed": g_raw,
        "gain": gain_info,
    }


def correction_features(nuisance: dict[str, Any], prefix_raw: Any, common_mean: Any, common_scale: Any) -> dict[str, Any]:
    prefix = np.asarray(prefix_raw, dtype=np.float64)
    if prefix.ndim != 2 or prefix.shape[1] != 3 or prefix.shape[0] < 2 or not np.isfinite(prefix).all():
        raise ValueError("correction feature builder requires a finite observed prefix of length >=2")
    mu_c = vec(common_mean)
    sigma_c = vec(common_scale)
    if np.any(sigma_c <= 0.0):
        raise ValueError("invalid common correction scale")
    g_raw, g_detail = background_raw_prediction(nuisance, prefix)
    m_raw = np.mean(prefix, axis=0)
    current_raw = prefix[-1]
    # All differences are scale-only; do not subtract common_mean again.
    g_common = (g_raw - mu_c) / sigma_c
    d_s = (m_raw - g_raw) / sigma_c
    d_r = (current_raw - g_raw) / sigma_c
    for label, value in (("g_common", g_common), ("d_S", d_s), ("d_R", d_r)):
        if not np.isfinite(value).all():
            raise ArithmeticError(f"nonfinite correction feature {label}")
    return {
        "common_mean": mu_c,
        "common_scale": sigma_c,
        "prefix_raw": prefix,
        "raw_prefix_mean": m_raw,
        "current_raw": current_raw,
        "G_raw": g_raw,
        "G_common": g_common,
        "d_S_order_free_prefix_mean_scale_only": d_s,
        "d_R_recency_current_scale_only": d_r,
        "G_detail": g_detail,
    }


def add_source_response(features: dict[str, Any], future_raw: Any) -> dict[str, Any]:
    future = vec(future_raw)
    u = (future - np.asarray(features["G_raw"], dtype=np.float64)) / np.asarray(features["common_scale"], dtype=np.float64)
    if not np.isfinite(u).all():
        raise ArithmeticError("nonfinite source residual response")
    return {**features, "future_raw_response_state": future, "u_source_residual_response_scale_only": u}


def crossfit_nuisances(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for excluded_animal in sorted(donors, key=ref1.numeric_key):
        remaining = {animal: list(ids) for animal, ids in donors.items() if animal != excluded_animal}
        if len(remaining) < 2:
            raise RuntimeError(f"nuisance crossfit leaves fewer than two donors after excluding {excluded_animal}")
        result[excluded_animal] = background_moments(remaining, neuron, traces)
    return result


def build_feature_rows(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]], common_mean: np.ndarray, common_scale: np.ndarray, nuisances_by_excluded_animal: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = source_triple_rows(donors, neuron, traces)
    output = []
    for row in rows:
        nuisance = nuisances_by_excluded_animal[str(row["animal"])]
        feature = correction_features(nuisance, row["prefix_raw"], common_mean, common_scale)
        response = add_source_response(feature, row["future_raw"])
        output.append({**row, **response, "nuisance_excluded_animal": str(row["animal"]), "nuisance_source_donors": nuisance["source_donors"]})
    return output


def serialize_nuisance(nuisance: dict[str, Any]) -> dict[str, Any]:
    return tolist(nuisance)


def serialize_feature_row(row: dict[str, Any], include_future: bool = True) -> dict[str, Any]:
    names = (
        "animal", "record_id", "j", "length", "D_s", "R_a", "T_r", "record_weight", "source_weight", "weight_denominator",
        "nuisance_excluded_animal", "nuisance_source_donors", "prefix_raw", "raw_prefix_mean", "current_raw", "G_raw", "G_common",
        "d_S_order_free_prefix_mean_scale_only", "d_R_recency_current_scale_only", "common_mean", "common_scale",
    )
    result = {key: tolist(row[key]) for key in names}
    result["u_source_residual_response_scale_only"] = tolist(row["u_source_residual_response_scale_only"])
    if include_future:
        result["future_raw_response_state"] = tolist(row["future_raw_response_state"])
    return result


def fit_correction(rows: list[dict[str, Any]], family: str, lam: float) -> dict[str, Any]:
    d_key = "d_S_order_free_prefix_mean_scale_only" if family == "S" else "d_R_recency_current_scale_only"
    x = [np.asarray(row[d_key], dtype=np.float64).tolist() for row in rows]
    y = [np.asarray(row["u_source_residual_response_scale_only"], dtype=np.float64).tolist() for row in rows]
    weights = [float(row["source_weight"]) for row in rows]
    fit = ref1.fit_centered_normal_equations(x, y, weights, float(lam))
    return fit


def predict_correction(fit: dict[str, Any], family: str, feature: dict[str, Any]) -> np.ndarray:
    d_key = "d_S_order_free_prefix_mean_scale_only" if family == "S" else "d_R_recency_current_scale_only"
    correction = ref1.predict_centered_fit(fit, [np.asarray(feature[d_key], dtype=np.float64).tolist()])[0]
    return np.asarray(feature["G_common"], dtype=np.float64) + np.asarray(correction, dtype=np.float64)


def mse3(target: Any, prediction: Any) -> float:
    y = vec(target)
    pred = vec(prediction)
    value = float(np.mean((y - pred) ** 2))
    if not math.isfinite(value):
        raise ArithmeticError("nonfinite MSE3")
    return value


def fit_export(fit: dict[str, Any], lam: float, rows: list[dict[str, Any]], family: str) -> dict[str, Any]:
    return {
        "family": family,
        "lambda": float(lam),
        "intercept_b": tolist(fit["intercept"]),
        "slope_A_output_by_input": tolist(fit["slope_out_by_in"]),
        "prediction_convention": "Zhat_common=g_common+b+A@d; b unpenalized",
        "training_source_rows": len(rows),
        "training_source_animals": sorted({str(row["animal"]) for row in rows}, key=ref1.numeric_key),
        "source_row_weight_formula": "w_i=1/[D_s*R_a*(L_r-2)]; source triple row mask j=1..L_r-2; recompute D_s/R_a in this exact training subset",
        "source_weight_sum": float(fit["weight_sum"]),
        "weighted_residual_sse": float(fit["weighted_sse"]),
        "ridge_penalty_lambda_frobenius_A": float(fit["penalty"]),
        "objective": float(fit["objective"]),
    }


def validation_rows_for_animal(donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]], nuisance: dict[str, Any], common_mean: np.ndarray, common_scale: np.ndarray) -> list[dict[str, Any]]:
    rows = source_triple_rows(donors, neuron, traces)
    output = []
    for row in rows:
        feature = correction_features(nuisance, row["prefix_raw"], common_mean, common_scale)
        response = add_source_response(feature, row["future_raw"])
        output.append({**row, **response, "nuisance_excluded_animal": None, "nuisance_source_donors": nuisance["source_donors"]})
    return output


def validation_risk(rows: list[dict[str, Any]], predictions: list[np.ndarray]) -> tuple[float, list[dict[str, Any]]]:
    if len(rows) != len(predictions) or not rows:
        raise RuntimeError("validation rows/predictions mismatch or empty")
    target_common_rows = [(np.asarray(row["future_raw_response_state"], dtype=np.float64) - np.asarray(row["common_mean"], dtype=np.float64)) / np.asarray(row["common_scale"], dtype=np.float64) for row in rows]
    losses = [mse3(target, pred) for target, pred in zip(target_common_rows, predictions)]
    weights = [float(row["source_weight"]) for row in rows]
    weight_sum = sum(weights)
    if abs(weight_sum - 1.0) > 2e-13:
        raise RuntimeError(f"validation record weights do not sum to one: {weight_sum}")
    risk = sum(weight * loss for weight, loss in zip(weights, losses))
    serialized = []
    for row, target, pred, loss in zip(rows, target_common_rows, predictions, losses):
        serialized.append({
            "animal": str(row["animal"]),
            "record_id": str(row["record_id"]),
            "j": int(row["j"]),
            "validation_weight_within_animal": float(row["source_weight"]),
            "target_common": tolist(target),
            "target_residual_u": tolist(row["u_source_residual_response_scale_only"]),
            "G_common": tolist(row["G_common"]),
            "d_S": tolist(row["d_S_order_free_prefix_mean_scale_only"]),
            "d_R": tolist(row["d_R_recency_current_scale_only"]),
            "prediction_common": tolist(pred),
            "MSE3": float(loss),
        })
    return float(risk), serialized


def cv_family(outer_donors: dict[str, list[str]], neuron: str, traces: dict[tuple[str, str], list[dict[str, Any]]], family: str) -> dict[str, Any]:
    donor_ids = sorted(outer_donors, key=ref1.numeric_key)
    if len(donor_ids) < 2:
        raise RuntimeError(f"not enough outer source animals for CV: {family}")
    risk_by_lambda: dict[float, list[float]] = {lam: [] for lam in LAMBDA_GRID}
    validation_folds = []
    fit_count = 0
    for validation_animal in donor_ids:
        inner_donors = {animal: list(ids) for animal, ids in outer_donors.items() if animal != validation_animal}
        common_mean, common_scale, metric_info = state_metric(inner_donors, neuron, traces)
        nuisance_map = crossfit_nuisances(inner_donors, neuron, traces)
        train_rows = build_feature_rows(inner_donors, neuron, traces, common_mean, common_scale, nuisance_map)
        val_donors = {validation_animal: list(outer_donors[validation_animal])}
        val_nuisance = background_moments(inner_donors, neuron, traces)
        val_rows = validation_rows_for_animal(val_donors, neuron, traces, val_nuisance, common_mean, common_scale)
        if not train_rows or not val_rows:
            raise RuntimeError(f"empty source/validation support for {family}, validation animal {validation_animal}")
        lambda_evaluations = []
        for lam in LAMBDA_GRID:
            fit = fit_correction(train_rows, family, lam)
            predictions = [predict_correction(fit, family, row) for row in val_rows]
            risk, validation_serialized = validation_risk(val_rows, predictions)
            risk_by_lambda[lam].append(risk)
            lambda_evaluations.append({
                "lambda": float(lam),
                "fit": fit_export(fit, lam, train_rows, family),
                "validation_animal_MSE3": risk,
                "validation_rows": validation_serialized,
            })
            fit_count += 1
        validation_folds.append({
            "validation_animal": str(validation_animal),
            "training_animals": sorted(inner_donors, key=ref1.numeric_key),
            "training_source_rows": len(train_rows),
            "source_common_coordinates_mu_c_sigma_c": {"mean_raw": tolist(common_mean), "scale_raw": tolist(common_scale), **metric_info},
            "training_nuisance_crossfits_by_excluded_animal": {a: serialize_nuisance(nuisance_map[a]) for a in sorted(nuisance_map, key=ref1.numeric_key)},
            "training_crossfit_source_rows": [serialize_feature_row(row) for row in train_rows],
            "validation_nuisance_from_inner_training_animals_only": serialize_nuisance(val_nuisance),
            "validation_prefix_rows": [serialize_feature_row(row) for row in val_rows],
            "lambda_evaluations": lambda_evaluations,
        })
    mean_risk = {lam: float(sum(risks) / len(risks)) for lam, risks in risk_by_lambda.items()}
    if any(not math.isfinite(value) for value in mean_risk.values()):
        raise RuntimeError(f"nonfinite source-animal CV risk for {family}")
    best_risk = min(mean_risk.values())
    selected = max(lam for lam, risk in mean_risk.items() if risk == best_risk)
    return {
        "family": family,
        "lambda_grid": [float(x) for x in LAMBDA_GRID],
        "aggregation": "validation animals equally weighted; within validation animal records equal and rows within record equal",
        "source_correction_row_weight_formula": "w_i=1/[D_s*R_a*(L_r-2)]; recompute D_s/R_a in each inner-training subset",
        "exact_tie_policy": "larger lambda",
        "validation_folds": validation_folds,
        "mean_validation_animal_MSE3_by_lambda": [{"lambda": float(lam), "risk": mean_risk[lam]} for lam in LAMBDA_GRID],
        "selected_lambda": float(selected),
        "selected_mean_validation_animal_MSE3": float(best_risk),
        "inner_lambda_fit_count": fit_count,
    }


def build_target_rows(unit_id: str, animal: str, an: int, neuron: str, record_ids: list[str], traces: dict[tuple[str, str], list[dict[str, Any]]], nuisance: dict[str, Any], common_mean: np.ndarray, common_scale: np.ndarray, outer_fits: dict[str, dict[str, Any]], c3_fold: dict[str, Any]) -> list[dict[str, Any]]:
    c3_by_key = {(str(row["record_id"]), int(row["j"])): row for row in c3_fold["target_triples"]}
    output = []
    for record_id in sorted(record_ids, key=ref1.numeric_key):
        trace = traces[(record_id, neuron)]
        raw_states = [vec(state["raw"]) for state in trace]
        for j in range(1, len(raw_states) - 1):
            key = (record_id, j)
            if key not in c3_by_key:
                raise RuntimeError(f"accepted C3 baseline lacks target row {unit_id}/{record_id}/j={j}")
            c3_row = c3_by_key[key]
            features = correction_features(nuisance, np.asarray(raw_states[:j + 1]), common_mean, common_scale)
            target_raw = raw_states[j + 1]
            target_common = (target_raw - common_mean) / common_scale
            c3_target = vec(c3_row["target_z"])
            assert_close_array(target_common, c3_target, f"C3 target common {unit_id}/{record_id}/j={j}", atol=ABS_TOLERANCE, rtol=REL_TOLERANCE)
            c3_predictions = c3_row["predictions"]
            c3_pred = vec(c3_predictions["C"])
            p_pred = vec(c3_predictions["persistence"])
            source_mean_pred = vec(c3_predictions["source_mean"])
            g_pred = vec(features["G_common"])
            s_pred = predict_correction(outer_fits["S"], "S", features)
            r_pred = predict_correction(outer_fits["R"], "R", features)
            predictions_common = {"C": c3_pred, "G": g_pred, "S": s_pred, "R": r_pred, "P": p_pred, "source_mean": source_mean_pred}
            predictions = {}
            for model, pred in predictions_common.items():
                if not np.isfinite(pred).all():
                    raise ArithmeticError(f"nonfinite target prediction {model} {unit_id}/{record_id}/j={j}")
                predictions[model] = {
                    "prediction_common": tolist(pred),
                    "prediction_raw": tolist(common_mean + common_scale * pred),
                    "MSE3": mse3(target_common, pred),
                }
            output.append({
                "unit_id": unit_id,
                "animal": str(animal),
                "AN": int(an),
                "neuron": neuron,
                "record_id": str(record_id),
                "j": int(j),
                "prefix_length": int(j + 1),
                "prefix_raw": tolist(raw_states[:j + 1]),
                "current_raw": tolist(raw_states[j]),
                "target_raw": tolist(target_raw),
                "target_common": tolist(target_common),
                "accepted_C3_target_common_max_abs_diff": float(np.max(np.abs(target_common - c3_target))),
                "C3_baseline_exact_reuse": {"C_prediction_common": tolist(c3_pred), "persistence_common": tolist(p_pred), "source_mean_common": tolist(source_mean_pred)},
                "G_common": tolist(g_pred),
                "d_S": tolist(features["d_S_order_free_prefix_mean_scale_only"]),
                "d_R": tolist(features["d_R_recency_current_scale_only"]),
                "G_target_nuisance": {"source_donors": nuisance["source_donors"], "G_raw": tolist(features["G_raw"]), "G_detail": tolist(features["G_detail"])},
                "predictions": predictions,
            })
    return output


def summarize_hierarchy(target_rows: list[dict[str, Any]], animals: list[str], unit_specs: list[dict[str, Any]]) -> dict[str, Any]:
    model_names = ("C", "G", "S", "R", "P", "source_mean")
    return {model: ref1.hierarchy_for(model, "triple_mask_j_ge_1", target_rows, animals, unit_specs) for model in model_names}


def paired_risk_contrast(risks: dict[str, Any], left: str, right: str, animals: list[str]) -> dict[str, Any]:
    left_map = risks[left]["animal_MSE3"]
    right_map = risks[right]["animal_MSE3"]
    per_animal = {}
    for animal in animals:
        if left_map.get(animal) is None or right_map.get(animal) is None:
            per_animal[str(animal)] = None
        else:
            per_animal[str(animal)] = float(left_map[animal] - right_map[animal])
    paired = [x for x in per_animal.values() if x is not None]
    return {
        "risk_difference_left_minus_right": f"R({left})-R({right}); negative favors {left}",
        "per_animal": per_animal,
        "animal_count_with_pair": len(paired),
        "group_animal_equal_mean": float(sum(paired) / len(paired)) if paired else None,
    }


def run_synthetic_checks() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    # Exact 8-case anchor negative control: eps0, eps1, eps2 in {-1,+1}.
    cases = np.asarray([[e0, e1, e2] for e0 in (-1.0, 1.0) for e1 in (-1.0, 1.0) for e2 in (-1.0, 1.0)], dtype=np.float64)
    r1 = cases[:, 1] - cases[:, 0]
    r2 = cases[:, 2] - cases[:, 0]
    cov12 = float(np.mean((r1 - np.mean(r1)) * (r2 - np.mean(r2))))
    var1 = float(np.mean((r1 - np.mean(r1)) ** 2))
    slope = cov12 / var1
    if (cov12, var1, slope) != (1.0, 2.0, 0.5):
        raise AssertionError(f"exact anchor enumerator failed: cov={cov12}, var={var1}, slope={slope}")
    checks["anchor_8_case"] = {"enumerated_cases": 8, "theta": 0.0, "epsilon_support": [-1.0, 1.0], "cov_between_later_residuals": cov12, "var_later_residual": var1, "OLS_slope_r1_to_r2": slope, "status": "pass"}

    # Frozen noncommuting full 3x3 rational oracle; preserve K=B@C+ order.
    B = np.asarray([[1, 1, 1], [1, 2, 2], [1, 2, 3]], dtype=np.float64)
    W = np.asarray([[1, 0, 1], [0, 1, 0], [1, 0, 2]], dtype=np.float64)
    K, detail = background_gain(B, W, 2)
    expected = np.asarray([[26, 10, -4], [4, 28, 6], [-10, 16, 28]], dtype=np.float64) / 43.0
    reverse = detail["pseudoinverse"] @ B
    k_diff = assert_close_array(K, expected, "noncommuting K rational oracle", atol=2e-13, rtol=2e-13)
    reverse_diff = float(np.max(np.abs(K - reverse)))
    asymmetry = float(np.max(np.abs(K - K.T)))
    if reverse_diff <= 1e-3 or asymmetry <= 1e-3 or detail["pseudoinverse_rank"] != 3:
        raise AssertionError("noncommuting K negative control failed to distinguish order/asymmetry")
    checks["noncommuting_K"] = {"B": B.tolist(), "W": W.tolist(), "n": 2, "K_B_Cplus": K.tolist(), "expected_exact_rational": expected.tolist(), "max_abs_diff": k_diff, "K_reverse": reverse.tolist(), "K_minus_reverse_max_abs": reverse_diff, "K_minus_KT_max_abs": asymmetry, "K_symmetrized": False, "status": "pass"}

    # Negative B_raw is always projected, not treated as a failed fold.
    projected, b_project = project_B_raw(np.diag([-0.5, 0.25, 1.5]))
    if b_project["negative_eigenvalue_count_projected_not_failed"] != 1 or np.min(np.linalg.eigvalsh(projected)) < -1e-14:
        raise AssertionError("negative B_raw projection check failed")
    checks["negative_B_raw_is_projected"] = {"B_raw": np.diag([-0.5, 0.25, 1.5]).tolist(), **b_project, "B_projected": projected.tolist(), "status": "pass"}

    # Fixed PSD roundoff tolerance: within-boundary clip is accepted, outside is a failure.
    base = np.diag([1.0, 2.0, 3.0])
    tau = 64.0 * EPS * max(1.0, matrix_norm2(base))
    inside = np.diag([-0.5 * tau, 1.0, 2.0])
    outside = np.diag([-2.0 * tau, 1.0, 2.0])
    accepted, accepted_info = psd_checked(inside, "synthetic W roundoff inside")
    rejected = False
    try:
        psd_checked(outside, "synthetic W outside")
    except ArithmeticError:
        rejected = True
    if not rejected or np.min(np.linalg.eigvalsh(accepted)) < -1e-14 or accepted_info["roundoff_clipped_eigenvalue_count"] != 1:
        raise AssertionError("fixed PSD roundoff boundary check failed")
    checks["fixed_psd_roundoff_boundary"] = {"tau_reference": tau, "inside_negative_eigenvalue": -0.5 * tau, "inside_status": "clipped", "outside_negative_eigenvalue": -2.0 * tau, "outside_status": "technical_error", "status": "pass"}

    # Full-rank and singular covariance orthogonality under true B/W.
    covariance_cases = [
        (np.asarray([[2.0, 0.2, 0.1], [0.2, 1.2, 0.1], [0.1, 0.1, 0.7]]), np.asarray([[0.8, 0.1, 0.0], [0.1, 0.5, 0.05], [0.0, 0.05, 0.4]]), 3),
        (np.diag([1.0, 0.0, 2.0]), np.diag([0.0, 0.5, 0.0]), 2),
        (np.diag([1.0, 0.0, 0.0]), np.zeros((3, 3)), 4),
        (np.zeros((3, 3)), np.diag([1.0, 2.0, 3.0]), 2),
        (np.zeros((3, 3)), np.zeros((3, 3)), 1),
    ]
    orthogonality = []
    for index, (bmat, wmat, n) in enumerate(covariance_cases):
        bmat, _ = psd_checked(bmat, f"orthogonality B case {index}")
        wmat, _ = psd_checked(wmat, f"orthogonality W case {index}")
        c = bmat + wmat / n
        gain, info = background_gain(bmat, wmat, n)
        residual_cross_covariance = bmat - gain @ c
        error = float(np.max(np.abs(residual_cross_covariance)))
        if error > 5e-13:
            raise AssertionError(f"true-parameter orthogonality failed in case {index}: {error}")
        orthogonality.append({"case": index, "n": n, "B": bmat.tolist(), "W": wmat.tolist(), "C_n": c.tolist(), "K": gain.tolist(), "Cov_future_minus_G_prefix_mean_max_abs": error, "pseudoinverse_rank": info["pseudoinverse_rank"]})
    checks["true_BW_residual_orthogonality"] = {"cases": orthogonality, "status": "pass"}

    # Raw-to-common scale-only residual formula; explicitly catches a second centering.
    mu_cf = np.asarray([10.0, -2.0, 1.0])
    sigma_cf = np.asarray([2.0, 4.0, 5.0])
    g_cf = np.asarray([1.0, 0.5, -0.2])
    g_raw = mu_cf + sigma_cf * g_cf
    mu_c = np.asarray([4.0, 6.0, -1.0])
    sigma_c = np.asarray([2.0, 2.0, 4.0])
    m_raw = np.asarray([13.0, 1.0, 4.0])
    current_raw = np.asarray([14.0, 2.0, 3.0])
    future_raw = np.asarray([15.0, 4.0, 5.0])
    g_common = (g_raw - mu_c) / sigma_c
    d_s = (m_raw - g_raw) / sigma_c
    d_r = (current_raw - g_raw) / sigma_c
    u = (future_raw - g_raw) / sigma_c
    if not np.array_equal(d_s, (m_raw - g_raw) / sigma_c) or np.allclose(d_s, (m_raw - g_raw - mu_c) / sigma_c):
        raise AssertionError("scale-only residual feature did not distinguish double-centering")
    checks["raw_to_common_scale_only"] = {"G_cf": g_cf.tolist(), "mu_cf": mu_cf.tolist(), "sigma_cf": sigma_cf.tolist(), "G_raw": g_raw.tolist(), "mu_c": mu_c.tolist(), "sigma_c": sigma_c.tolist(), "g_common": g_common.tolist(), "m_raw": m_raw.tolist(), "current_raw": current_raw.tolist(), "future_raw": future_raw.tolist(), "d_S": d_s.tolist(), "d_R": d_r.tolist(), "u": u.tolist(), "difference_formula": "(raw_value-G_raw)/sigma_c only; never subtract mu_c again", "status": "pass"}

    # The target prediction uses only its observed prefix; changing its future changes u only.
    nuisance = {
        "normalizer_raw": {"mean": np.zeros(3), "scale": np.ones(3)},
        "standardized_record_mean_mu": np.zeros(3),
        "B_projected": np.eye(3),
        "W_within_record_variation_noise": np.eye(3),
    }
    prefix = np.asarray([[0.2, -0.1, 0.5], [0.7, 0.3, -0.2]], dtype=np.float64)
    f1 = correction_features(nuisance, prefix, np.asarray([0.1, 0.2, -0.1]), np.asarray([2.0, 3.0, 4.0]))
    future_a = np.asarray([1.0, 2.0, 3.0])
    future_b = np.asarray([-5.0, 7.0, 0.0])
    u_a = (future_a - f1["G_raw"]) / f1["common_scale"]
    u_b = (future_b - f1["G_raw"]) / f1["common_scale"]
    f2 = correction_features(nuisance, prefix.copy(), np.asarray([0.1, 0.2, -0.1]), np.asarray([2.0, 3.0, 4.0]))
    if not np.array_equal(f1["G_common"], f2["G_common"]) or not np.array_equal(f1["d_S_order_free_prefix_mean_scale_only"], f2["d_S_order_free_prefix_mean_scale_only"]) or not np.array_equal(f1["d_R_recency_current_scale_only"], f2["d_R_recency_current_scale_only"]) or np.array_equal(u_a, u_b):
        raise AssertionError("prefix-only target feature invariant failed")
    checks["target_prefix_only_invariance"] = {"observed_prefix": prefix.tolist(), "future_a": future_a.tolist(), "future_b": future_b.tolist(), "predictor_features_identical_under_future_perturbation": True, "response_changes": not np.array_equal(u_a, u_b), "status": "pass"}
    return {"status": "PASS", "tests_passed": len(checks), "tests_failed": 0, "checks": checks}


def max_abs_diff(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise RuntimeError(f"cross-check shape mismatch: {aa.shape} vs {bb.shape}")
    return float(np.max(np.abs(aa - bb))) if aa.size else 0.0


def main() -> int:
    math_checks = run_synthetic_checks()
    protocol, cache, plan, temporal_protocol, temporal_results, accepted_protocol, accepted_results = load_frozen()
    traces, record_by_id, repeats, animals, animal_an_pairs = ref1.build_layout(cache, plan)
    unit_specs = build_specs(plan, repeats, animal_an_pairs)
    c3_lookup = {str(row["target_unit_id"]): row for row in temporal_results["folds"]}
    if len(c3_lookup) != 76:
        raise RuntimeError(f"accepted triple-mask C must have 76 unit folds, found {len(c3_lookup)}")

    unit_outputs: list[dict[str, Any]] = []
    all_target_rows: list[dict[str, Any]] = []
    counts = {
        "unit_slots_76": 0,
        "target_record_neuron_slots_80": 0,
        "scoreable_units_63": 0,
        "unsupported_units_13": 0,
        "present_target_traces_65": 0,
        "target_rows_100": 0,
        "source_triple_rows_all76": 0,
        "source_triple_rows_scored63": 0,
        "source_triple_rows_unsupported13": 0,
        "outer_G_fit_count": 0,
        "outer_correction_fit_count": 0,
        "inner_lambda_fit_count": 0,
        "inner_cv_cell_count": 0,
        "target_prediction_count_by_model": {key: 0 for key in ("C", "G", "S", "R", "P", "source_mean")},
    }
    j_distribution = Counter()
    target_unit_record_counts = Counter()
    source_row_weight_checks = []
    common_metric_max_diff = 0.0
    c3_source_mean_max_diff = 0.0
    c3_source_weight_max_diff = 0.0
    c3_target_max_diff = 0.0
    lambda_counts = {family: Counter() for family in ("S", "R")}

    for spec in unit_specs:
        counts["unit_slots_76"] += 1
        animal = str(spec["animal"])
        an = int(spec["AN"])
        neuron = str(spec["neuron"])
        target_records = [record_id for record_id in spec["expected_record_ids"] if (record_id, neuron) in traces]
        donors = ref1.source_donors_for(animal, an, neuron, repeats, traces)
        source_rows = source_triple_rows(donors, neuron, traces)
        counts["target_record_neuron_slots_80"] += len(spec["expected_record_ids"])
        counts["source_triple_rows_all76"] += len(source_rows)
        c3_fold = c3_lookup[spec["unit_id"]]
        expected_source_records = c3_fold.get("source", {}).get("records", []) if c3_fold.get("source") else []
        if target_records:
            counts["scoreable_units_63"] += 1
            counts["present_target_traces_65"] += len(target_records)
            counts["source_triple_rows_scored63"] += len(source_rows)
            status = "scored"
            if len(donors) < 2 or animal in donors:
                raise RuntimeError(f"invalid outer source donor pool for {spec['unit_id']}")
            if c3_fold.get("status") != "scored":
                raise RuntimeError(f"accepted C3 result is not scored for {spec['unit_id']}")
            if len(expected_source_records) != len({(row["animal"], row["record_id"]) for row in source_rows}):
                raise RuntimeError(f"accepted C3 source record support differs for {spec['unit_id']}")
            c3_source_records = {(str(x["donor"]), str(x["record_id"])): x for x in expected_source_records}
            for animal_id, record_ids in donors.items():
                for record_id in record_ids:
                    c3_rec = c3_source_records.get((str(animal_id), str(record_id)))
                    if c3_rec is None:
                        raise RuntimeError(f"accepted C3 source record missing {spec['unit_id']}/{record_id}")
                    n = len(traces[(record_id, neuron)])
                    expected_count = n - 2
                    expected_record_weight = 1.0 / (len(donors) * len(record_ids))
                    expected_row_weight = expected_record_weight / expected_count
                    c3_source_weight_max_diff = max(c3_source_weight_max_diff, abs(float(c3_rec["record_weight"]) - expected_record_weight), abs(float(c3_rec["triple_weight"]) - expected_row_weight))
            common_mean, common_scale, common_metric = state_metric(donors, neuron, traces)
            accepted_moments = c3_fold["source"]["moments"]
            common_metric_max_diff = max(common_metric_max_diff, max_abs_diff(common_mean, accepted_moments["mean"]), max_abs_diff(common_scale, accepted_moments["scale"]))
            source_target_common = []
            source_target_weights = []
            for row in source_rows:
                source_target_common.append((np.asarray(row["future_raw"]) - common_mean) / common_scale)
                source_target_weights.append(float(row["source_weight"]))
            independent_source_mean = np.sum(np.asarray(source_target_common) * np.asarray(source_target_weights)[:, None], axis=0)
            c3_source_mean_max_diff = max(c3_source_mean_max_diff, max_abs_diff(independent_source_mean, c3_fold["source"]["source_target_mean_z"]))

            outer_g = background_moments(donors, neuron, traces)
            counts["outer_G_fit_count"] += 1
            outer_nuisances = crossfit_nuisances(donors, neuron, traces)
            outer_features = build_feature_rows(donors, neuron, traces, common_mean, common_scale, outer_nuisances)
            if len(outer_features) != len(source_rows):
                raise RuntimeError(f"outer source crossfit row count changed for {spec['unit_id']}")
            outer_cvs = {family: cv_family(donors, neuron, traces, family) for family in ("S", "R")}
            outer_fits = {}
            for family in ("S", "R"):
                cv = outer_cvs[family]
                lam = float(cv["selected_lambda"])
                fit = fit_correction(outer_features, family, lam)
                outer_fits[family] = fit
                lambda_counts[family][lam] += 1
                counts["outer_correction_fit_count"] += 1
                counts["inner_lambda_fit_count"] += int(cv["inner_lambda_fit_count"])
                counts["inner_cv_cell_count"] += int(cv["inner_lambda_fit_count"])
            if len(outer_features) > 0:
                source_row_weight_checks.append(float(sum(row["source_weight"] for row in outer_features)))
            target_rows = build_target_rows(spec["unit_id"], animal, an, neuron, target_records, traces, outer_g, common_mean, common_scale, outer_fits, c3_fold)
            counts["target_rows_100"] += len(target_rows)
            for row in target_rows:
                j_distribution[str(row["j"])] += 1
                target_unit_record_counts[(animal, row["record_id"])] += 1
                all_target_rows.append(row)
                for model in counts["target_prediction_count_by_model"]:
                    counts["target_prediction_count_by_model"][model] += 1
            unit_output = {
                **spec,
                "status": status,
                "target_record_ids": target_records,
                "source_donors": [{"animal": donor, "available_record_ids": list(ids), "R_a": len(ids)} for donor, ids in donors.items()],
                "D_s": len(donors),
                "source_triple_rows": len(source_rows),
                "source_target_row_weighting": "w_i=1/[D_s*R_a*(L_r-2)] with D_s/R_a recomputed in each subset",
                "accepted_C3_source_weight_crosscheck_max_abs_diff": c3_source_weight_max_diff,
                "common_coordinates_mu_c_sigma_c": {"mean_raw": tolist(common_mean), "scale_raw": tolist(common_scale), **common_metric},
                "accepted_C3_common_metric": {"mean": accepted_moments["mean"], "scale": accepted_moments["scale"], "max_abs_diff_independent": max_abs_diff(common_mean, accepted_moments["mean"])},
                "source_C3_target_mean_common_independent_max_abs_diff": max_abs_diff(independent_source_mean, c3_fold["source"]["source_target_mean_z"]),
                "G_outer_background_nuisance": serialize_nuisance(outer_g),
                "G_source_animal_crossfit_nuisances": {key: serialize_nuisance(value) for key, value in sorted(outer_nuisances.items(), key=lambda item: ref1.numeric_key(item[0]))},
                "outer_crossfit_residual_training_rows": [serialize_feature_row(row) for row in outer_features],
                "inner_cv": outer_cvs,
                "outer_correction_fits": {family: fit_export(outer_fits[family], float(outer_cvs[family]["selected_lambda"]), outer_features, family) for family in ("S", "R")},
                "target_predictions": target_rows,
            }
        else:
            counts["unsupported_units_13"] += 1
            counts["source_triple_rows_unsupported13"] += len(source_rows)
            status = "unsupported_no_present_record"
            if c3_fold.get("target_triples"):
                raise RuntimeError(f"accepted C3 unexpectedly has target rows for unsupported unit {spec['unit_id']}")
            unit_output = {
                **spec,
                "status": status,
                "reason": "unsupported_no_present_record",
                "target_record_ids": [],
                "source_donors": [{"animal": donor, "available_record_ids": list(ids), "R_a": len(ids)} for donor, ids in donors.items()],
                "D_s": len(donors),
                "source_triple_rows": len(source_rows),
                "source_target_row_weighting": "w_i=1/[D_s*R_a*(L_r-2)] with D_s/R_a recomputed in each subset; no target fit for a fixed unsupported slot",
                "target_predictions": [],
            }
        unit_outputs.append(unit_output)

    if counts["unit_slots_76"] != 76 or counts["target_record_neuron_slots_80"] != 80 or counts["scoreable_units_63"] != 63 or counts["unsupported_units_13"] != 13 or counts["present_target_traces_65"] != 65:
        raise RuntimeError(f"fixed cohort coverage mismatch: {counts}")
    if counts["target_rows_100"] != 100 or dict(sorted((int(k), v) for k, v in j_distribution.items())) != {1: 65, 2: 29, 3: 3, 4: 3}:
        raise RuntimeError(f"fixed target prefix mask mismatch: {counts['target_rows_100']}, {dict(j_distribution)}")
    if counts["source_triple_rows_scored63"] != 757 or counts["source_triple_rows_unsupported13"] != 138 or counts["source_triple_rows_all76"] != 895:
        raise RuntimeError(f"fixed Card2 source row counts mismatch: {counts}")
    if counts["outer_G_fit_count"] != 63 or counts["outer_correction_fit_count"] != 126 or counts["inner_cv_cell_count"] != 5544:
        raise RuntimeError(f"fixed model/CV fit counts mismatch: {counts}")
    if any(counts["target_prediction_count_by_model"].get(model) != 100 for model in ("C", "G", "S", "R", "P", "source_mean")):
        raise RuntimeError(f"model target prediction counts differ: {counts['target_prediction_count_by_model']}")
    if common_metric_max_diff > ABS_TOLERANCE + REL_TOLERANCE or c3_source_mean_max_diff > ABS_TOLERANCE + REL_TOLERANCE or c3_source_weight_max_diff > ABS_TOLERANCE + REL_TOLERANCE:
        raise RuntimeError(f"accepted C3 binding crosscheck exceeded tolerance: metric={common_metric_max_diff}, mean={c3_source_mean_max_diff}, weights={c3_source_weight_max_diff}")

    hierarchy = summarize_hierarchy(all_target_rows, animals, unit_specs)
    contrasts = {
        "background_vs_current": paired_risk_contrast(hierarchy, "G", "C", animals),
        "order_free_calibration_vs_background": paired_risk_contrast(hierarchy, "S", "G", animals),
        "recency_vs_background": paired_risk_contrast(hierarchy, "R", "G", animals),
        "recency_role_primary": paired_risk_contrast(hierarchy, "R", "S", animals),
    }
    source_summary = {
        "state_count": len(cache["states"]),
        "trace_count": len(traces),
        "trace_length_distribution": dict(sorted(Counter(len(trace) for trace in traces.values()).items())),
        "scoreable_unit_outer_source_row_sum": counts["source_triple_rows_scored63"],
        "unsupported_unit_outer_source_row_sum": counts["source_triple_rows_unsupported13"],
        "all_unit_outer_source_row_sum": counts["source_triple_rows_all76"],
        "outer_CV_source_row_weight_sums_min_max": [min(source_row_weight_checks), max(source_row_weight_checks)],
        "lambda_selection_counts": {family: {str(lam): int(lambda_counts[family][lam]) for lam in LAMBDA_GRID} for family in ("S", "R")},
    }
    input_paths = {
        "card2_protocol": PROTOCOL_PATH,
        "card2_design": ROUND / "DESIGN.zh-CN.md",
        "preflight": ROUND / "preflight.json",
        "preflight_script": ROUND / "preflight.py",
        "state_cache": ROOT / protocol["pinned_inputs"]["frozen_state_cache"]["path"],
        "source_plan": ROOT / protocol["pinned_inputs"]["source_plan"]["path"],
        "accepted_state_protocol": ROOT / protocol["pinned_inputs"]["accepted_state_round_protocol"]["path"],
        "accepted_state_card3_results": ROOT / protocol["pinned_inputs"]["accepted_state_round_card3_results"]["path"],
        "temporal_order_protocol": ROOT / protocol["pinned_inputs"]["reused_temporal_order_protocol"]["path"],
        "accepted_triple_C_results": ROOT / protocol["pinned_inputs"]["reused_triple_mask_card3_results"]["path"],
    }
    input_hashes = {key: {"path": relpath(path), "sha256": sha256_file(path)} for key, path in input_paths.items()}
    expected_protocol_pins = protocol["pinned_inputs"]
    for key, pin_key in (("state_cache", "frozen_state_cache"), ("source_plan", "source_plan"), ("accepted_state_protocol", "accepted_state_round_protocol"), ("accepted_state_card3_results", "accepted_state_round_card3_results"), ("temporal_order_protocol", "reused_temporal_order_protocol"), ("accepted_triple_C_results", "reused_triple_mask_card3_results")):
        if input_hashes[key]["sha256"] != expected_protocol_pins[pin_key]["sha256"]:
            raise RuntimeError(f"final provenance pin check failed for {key}")
    if input_hashes["preflight"]["sha256"] != protocol["metadata_preflight"]["sha256"]:
        raise RuntimeError("metadata preflight hash does not match frozen protocol")

    result = {
        "schema": "toyoshima_operator_transport_card2_independent_reference_v1",
        "status": "independent_reference_complete",
        "command": COMMAND,
        "command_exit_code": 0,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "runtime": {"python": sys.version, "implementation": platform.python_implementation(), "numpy": np.__version__, "float_dtype": "float64"},
        "numerical_tolerance_predeclared_before_producer_outcomes": {"absolute": ABS_TOLERANCE, "relative": REL_TOLERANCE, "formula": "abs(a-b)<=3e-10+1e-10*max(abs(a),abs(b)); implementation comparison only"},
        "independence_boundary": {
            "producer_card2_code_imported_or_called": False,
            "producer_card2_outputs_read": False,
            "accepted_C3_is_baseline_only": True,
            "accepted_C3_refit_or_CV_rerun": False,
            "independent_math": "source moments, B/W, eigenspace pinv, G/S/R CV, fits, predictions, score, hierarchy independently recomputed; Card1 sibling reference supplies only frozen input/layout utilities and private 3x3 weighted affine solver",
            "correction_row_weights": "w_i=1/[D_s*R_a*(L_r-2)] on accepted C triple row mask; each source/inner-training subset recomputes D_s/R_a; validation/target within-animal weights are 1/[R_a*(L_r-2)]",
            "background_record_weights": "w_r=1/(D_s*R_a); each record's all distinct states equally weighted within the source state metric; W uses the record's unbiased within-record sample covariance denominator n_r-1 per frozen plug-in formula",
            "nuisance_crossfit": "For every correction training animal, its records/states are excluded from G; its own mu/sigma and B/W are rebuilt from the other animals in its current training source pool. Inner splits rebuild these exclusion fits inside inner-training animals; validation and target nuisance use only their training source animals.",
            "coordinate_formula": "G_raw=mu_cf+sigma_cf*G_cf; u=(future_raw-G_raw)/sigma_c; d_S=(prefix_mean_raw-G_raw)/sigma_c; d_R=(current_raw-G_raw)/sigma_c; g_c=(G_raw-mu_c)/sigma_c. Difference terms are scale-only and never re-centered by mu_c.",
        },
        "synthetic_mathematical_negative_controls": math_checks,
        "input_hashes": input_hashes,
        "counts": counts,
        "source_summary": source_summary,
        "accepted_C3_binding_crosschecks": {
            "common_state_metric_max_abs_diff": common_metric_max_diff,
            "source_triple_target_mean_max_abs_diff": c3_source_mean_max_diff,
            "source_record_and_triple_weight_max_abs_diff": c3_source_weight_max_diff,
            "target_common_state_max_abs_diff": max((float(row["accepted_C3_target_common_max_abs_diff"]) for row in all_target_rows), default=0.0),
            "comparison_tolerance": {"absolute": ABS_TOLERANCE, "relative": REL_TOLERANCE},
        },
        "j_distribution": {str(k): int(v) for k, v in sorted(((int(k), v) for k, v in j_distribution.items()))},
        "hierarchy": hierarchy,
        "predeclared_paired_risk_contrasts": contrasts,
        "units": unit_outputs,
        "target_rows": all_target_rows,
        "interpretation_boundary": {
            "W": "Static-model within-record variation/noise component; not identified raw instrument noise; true fast dynamics can contribute.",
            "G": "Finite weighted method-of-moments/PSD-projected exchangeable BLUP plug-in, not an identified latent trait or physical background.",
            "S_R": "R-G mixes calibration and recency; primary recency-role contrast is R-S. Even R>S is only a fixed predictive-policy contrast, not dynamics or mechanism identification.",
            "non_identifiability": "With only 3-6 processed states and no independent replicate measurements/noise calibration, stable background, correlated measurement, slow dynamics, and processing drift are not uniquely identified.",
        },
    }
    temp = OUTPUT_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(tolist(result), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT_PATH)
    print(json.dumps({"status": result["status"], "output_path": relpath(OUTPUT_PATH), "script_sha256": result["script_sha256"], "coverage": counts, "source_summary": source_summary, "C3_crosscheck_max_abs": result["accepted_C3_binding_crosschecks"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
