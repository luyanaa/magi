#!/usr/bin/env python3
"""Geometry-only sensitivity audit for the frozen past-trajectory JSON artifacts."""
import sys
sys.dont_write_bytecode = True

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "experiments/toyoshima_past_trajectory/results.json"
PROTOCOL_PATH = ROOT / "experiments/toyoshima_past_trajectory/protocol.json"
AUDIT_PATH = ROOT / "experiments/toyoshima_past_trajectory/independent/audit_receipt.json"
PREFLIGHT_PATH = ROOT / "experiments/toyoshima_past_trajectory/independent/metadata_preflight.json"
WINDOW_PATH = ROOT / "experiments/toyoshima_state_recency_design/window_plan.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_range_median(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def weighted_qr_leverage(source_x, weights, target_x):
    a = np.sqrt(weights)[:, None] * source_x
    _, r = np.linalg.qr(a, mode="reduced")
    solved = np.linalg.solve(r.T, target_x)
    return float(solved @ solved)


def leverage_gram_check(source_x, weights, target_x):
    gram = source_x.T @ (weights[:, None] * source_x)
    return float(target_x @ np.linalg.solve(gram, target_x))


def nested_increment(source_base, source_extra, weights, target_base, target_extra):
    gram = source_base.T @ (weights[:, None] * source_base)
    cross = source_base.T @ (weights * source_extra)
    gamma = np.linalg.solve(gram, cross)
    residual = source_extra - source_base @ gamma
    schur = float(np.dot(weights, residual * residual))
    target_residual = float(target_extra - target_base @ gamma)
    return float(target_residual * target_residual / schur)


def model_source_design(name, source_features):
    if name == "history_affine":
        return np.column_stack((source_features["m"], source_features["z"], np.ones(len(source_features["m"]))))
    if name == "level_affine":
        return np.column_stack((source_features["m"], np.ones(len(source_features["m"]))))
    if name == "recent_only_affine":
        return np.column_stack((source_features["r"], np.ones(len(source_features["r"]))))
    if name == "donor_target_mean":
        return np.ones((len(source_features["m"]), 1), dtype=np.float64)
    raise KeyError(name)


def model_target_design(name, target):
    if name == "history_affine":
        return np.asarray([target["m"], target["z"], 1.0], dtype=np.float64)
    if name == "level_affine":
        return np.asarray([target["m"], 1.0], dtype=np.float64)
    if name == "recent_only_affine":
        return np.asarray([target["r"], 1.0], dtype=np.float64)
    if name == "donor_target_mean":
        return np.asarray([1.0], dtype=np.float64)
    raise KeyError(name)


def standardized_source_diagnostics(source_features, weights):
    m = source_features["m"]
    z = source_features["z"]
    mu_m = float(np.dot(weights, m))
    mu_z = float(np.dot(weights, z))
    mc = m - mu_m
    zc = z - mu_z
    var_m = float(np.dot(weights, mc * mc))
    var_z = float(np.dot(weights, zc * zc))
    corr = float(np.dot(weights, mc * zc) / math.sqrt(var_m * var_z))
    standardized = np.column_stack((mc / math.sqrt(var_m), zc / math.sqrt(var_z)))
    singulars = np.linalg.svd(np.sqrt(weights)[:, None] * standardized, compute_uv=False)
    return {
        "weighted_centered_mz_correlation": corr,
        "weighted_mean_m": mu_m,
        "weighted_mean_z": mu_z,
        "weighted_sd_m": math.sqrt(var_m),
        "weighted_sd_z": math.sqrt(var_z),
        "dimensionless_standardized_condition_mz": float(singulars[0] / singulars[-1]),
        "standardized_mz_singular_values": [float(x) for x in singulars],
    }


def serialized_raw_conditions(fit):
    out = {}
    for model_name in ("history_affine", "level_affine", "recent_only_affine", "donor_target_mean"):
        model = fit["models"][model_name]
        singulars = model["singular_values"]
        out[model_name] = {
            "rank": model["rank"],
            "n_columns": model["n_columns"],
            "serialized_singular_values": singulars,
            "raw_condition_number": float(singulars[0] / singulars[-1]),
            "condition_number_basis": "ratio of serialized weighted-design singular values; depends on raw column scale/basis",
        }
    return out


def summarize_groups(rows, value_getter, group_keys=("anesthesia", "lag_cycles")):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)
    summary = []
    for key in sorted(grouped):
        group = grouped[key]
        summary.append({
            "anesthesia": int(key[0]),
            "lag_cycles": int(key[1]),
            "channel_case_count": len(group),
            "distinct_target_animals": len({r["animal"] for r in group}),
            "values": {name: finite_range_median([value_getter(r, name) for r in group]) for name in value_getter.names},
        })
    return summary


def summarize_signed_rows(rows, layer):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["anesthesia"], row["lag_cycles"])].append(row)
    contrasts = ("level_minus_history", "recent_only_minus_history", "donor_target_mean_minus_history", "persistence_minus_history")
    result = []
    for (anesthesia, lag), group in sorted(grouped.items()):
        entry = {
            "anesthesia": int(anesthesia),
            "lag_cycles": int(lag),
            "aggregation_layer": layer,
            "row_count": len(group),
            "distinct_animals": len({r["animal"] for r in group}),
            "contrasts": {},
        }
        for contrast in contrasts:
            vals = [r["contrasts"][contrast] for r in group]
            stat = finite_range_median(vals)
            stat.update({
                "positive_count": int(sum(v > 0 for v in vals)),
                "negative_count": int(sum(v < 0 for v in vals)),
                "zero_count": int(sum(v == 0 for v in vals)),
            })
            entry["contrasts"][contrast] = stat
        result.append(entry)
    return result


def read_and_analyze_sensitivity(results, input_hashes, protocol):
    features = {row["feature_row_id"]: row for row in results["feature_rows"]}
    fits = {row["fit_id"]: row for row in results["source_fit_rows"]}
    scores = [row for row in results["channel_score_rows"] if row["status"] == "scored"]
    score_by_feature = {row["feature_row_id"]: row for row in scores}
    if len(scores) != 130 or len(score_by_feature) != len(scores):
        raise RuntimeError("Expected 130 unique scored channel cases from the canonical result.")
    if len(results["source_fit_rows"]) != 152:
        raise RuntimeError("Expected 152 existing source-fit rows.")

    source_fit_outputs = []
    leverage_residuals = []
    identity_differences_level = []
    identity_differences_recent = []
    identity_schur_residual_level = []
    identity_schur_residual_recent = []
    donor_unit_residuals = []
    serialized_singular_residuals = []
    source_fit_cache = {}

    for fit in results["source_fit_rows"]:
        donor_animals = fit["eligible_source_animals"]
        if len(donor_animals) != fit["n_source_animals"]:
            raise RuntimeError(f"Source-animal count mismatch in {fit['fit_id']}.")
        records = fit["source_records"]
        if len(records) != fit["n_source_records"]:
            raise RuntimeError(f"Source-record count mismatch in {fit['fit_id']}.")
        weights = np.asarray([record["weight"] for record in records], dtype=np.float64)
        if not np.isclose(float(weights.sum()), 1.0, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"Source weights do not sum to one in {fit['fit_id']}.")
        animal_weight = defaultdict(float)
        for record in records:
            animal_weight[features[record["feature_row_id"]]["animal"]] += record["weight"]
        expected_animal_weight = 1.0 / fit["n_source_animals"]
        if any(not np.isclose(w, expected_animal_weight, rtol=0.0, atol=1e-12) for w in animal_weight.values()):
            raise RuntimeError(f"Per-animal weights do not match 1/D in {fit['fit_id']}.")

        source_features = {
            "m": np.asarray([features[r["feature_row_id"]]["m"] for r in records], dtype=np.float64),
            "z": np.asarray([features[r["feature_row_id"]]["z"] for r in records], dtype=np.float64),
            "r": np.asarray([features[r["feature_row_id"]]["r"] for r in records], dtype=np.float64),
        }
        model_condition = serialized_raw_conditions(fit)
        for model_name in ("history_affine", "level_affine", "recent_only_affine", "donor_target_mean"):
            serialized = np.asarray(fit["models"][model_name]["singular_values"], dtype=np.float64)
            recomputed = np.linalg.svd(
                np.sqrt(weights)[:, None] * model_source_design(model_name, source_features),
                compute_uv=False,
            )
            if serialized.shape != recomputed.shape:
                raise RuntimeError(f"Serialized singular-value count mismatch in {fit['fit_id']} {model_name}.")
            serialized_singular_residuals.extend(np.abs(serialized - recomputed).tolist())
        standardized = standardized_source_diagnostics(source_features, weights)
        fit_output = {
            "fit_id": fit["fit_id"],
            "animal": fit["animal"],
            "anesthesia": fit["anesthesia"],
            "channel": fit["channel"],
            "lag_cycles": fit["lag_cycles"],
            "heldout_record_ids_across_AN": fit["heldout_record_ids_across_AN"],
            "eligible_source_animals": donor_animals,
            "n_source_animals_D": fit["n_source_animals"],
            "n_source_records": fit["n_source_records"],
            "n_source_records_is_not_an_independent_animal_count": True,
            "serialized_raw_design_conditions": model_condition,
            "weighted_centered_standardized_mz_diagnostics": standardized,
        }
        source_fit_outputs.append(fit_output)
        source_fit_cache[fit["fit_id"]] = (fit, records, weights, source_features, standardized, model_condition)

    case_rows = []
    for feature_id, score in score_by_feature.items():
        target = features[feature_id]
        fit = fits[score["source_fit_id"]]
        fit_row, source_records, weights, source_features, standardized, raw_conditions = source_fit_cache[fit["fit_id"]]
        leverage = {}
        qr_vs_gram = {}
        source_designs = {}
        for model_name in ("history_affine", "level_affine", "recent_only_affine", "donor_target_mean"):
            source_x = model_source_design(model_name, source_features)
            target_x = model_target_design(model_name, target)
            h_qr = weighted_qr_leverage(source_x, weights, target_x)
            h_gram = leverage_gram_check(source_x, weights, target_x)
            leverage[model_name] = h_qr
            qr_vs_gram[model_name] = abs(h_qr - h_gram)
            source_designs[model_name] = source_x
        delta_level = leverage["history_affine"] - leverage["level_affine"]
        delta_recent = leverage["history_affine"] - leverage["recent_only_affine"]
        base_level = source_designs["level_affine"]
        extra_z = source_features["z"]
        target_level = model_target_design("level_affine", target)
        schur_level = nested_increment(base_level, extra_z, weights, target_level, target["z"])
        base_recent = source_designs["recent_only_affine"]
        extra_m = source_features["m"]
        target_recent = model_target_design("recent_only_affine", target)
        schur_recent = nested_increment(base_recent, extra_m, weights, target_recent, target["m"])
        identity_differences_level.append(delta_level)
        identity_differences_recent.append(delta_recent)
        identity_schur_residual_level.append(abs(delta_level - schur_level))
        identity_schur_residual_recent.append(abs(delta_recent - schur_recent))
        donor_unit_residuals.append(abs(leverage["donor_target_mean"] - 1.0))
        leverage_residuals.extend(qr_vs_gram.values())

        contrasts = score["contrasts"]
        case_rows.append({
            "case_id": feature_id,
            "score_id": score["score_id"],
            "source_fit_id": fit["fit_id"],
            "record_id": target["record_id"],
            "animal": target["animal"],
            "anesthesia": target["anesthesia"],
            "channel": target["channel"],
            "lag_cycles": target["lag_cycles"],
            "heldout_record_ids_across_AN": fit["heldout_record_ids_across_AN"],
            "n_source_animals_D": fit["n_source_animals"],
            "eligible_source_animals": fit_row["eligible_source_animals"],
            "n_source_records": fit_row["n_source_records"],
            "target_features_from_existing_json": {"m": target["m"], "z": target["z"], "r": target["r"]},
            "h_by_existing_fitted_design": leverage,
            "weighted_response_perturbation_operator_norm_sqrt_h": {k: math.sqrt(v) for k, v in leverage.items()},
            "paired_nested_h_increments": {
                "history_minus_level": delta_level,
                "history_minus_recent_only": delta_recent,
                "history_minus_level_schur_identity": schur_level,
                "history_minus_recent_only_schur_identity": schur_recent,
            },
            "serialized_raw_design_condition_numbers": {k: v["raw_condition_number"] for k, v in raw_conditions.items()},
            "weighted_centered_mz_correlation": standardized["weighted_centered_mz_correlation"],
            "dimensionless_standardized_condition_mz": standardized["dimensionless_standardized_condition_mz"],
            "existing_channel_level_signed_loss_contrasts": contrasts,
            "interpretation_scope": "one channel case; not an independent animal; contrasts are the already-scored stored-Y channel losses",
        })
    case_rows.sort(key=lambda r: (int(r["record_id"]), r["channel"], r["lag_cycles"]))

    def channel_value_getter(row, name):
        if name == "D_source_animals":
            return row["n_source_animals_D"]
        if name == "n_source_records":
            return row["n_source_records"]
        if name == "weighted_centered_mz_correlation":
            return row[name]
        if name == "dimensionless_standardized_condition_mz":
            return row[name]
        if name == "h_history":
            return row["h_by_existing_fitted_design"]["history_affine"]
        if name == "h_level":
            return row["h_by_existing_fitted_design"]["level_affine"]
        if name == "h_recent_only":
            return row["h_by_existing_fitted_design"]["recent_only_affine"]
        if name == "h_donor_intercept":
            return row["h_by_existing_fitted_design"]["donor_target_mean"]
        if name in ("history_minus_level", "history_minus_recent_only"):
            return row["paired_nested_h_increments"][name]
        if name.startswith("raw_kappa_"):
            model = name.removeprefix("raw_kappa_")
            return row["serialized_raw_design_condition_numbers"][model]
        raise KeyError(name)
    channel_value_getter.names = (
        "D_source_animals", "n_source_records", "h_history", "h_level", "h_recent_only", "h_donor_intercept",
        "history_minus_level", "history_minus_recent_only", "weighted_centered_mz_correlation",
        "dimensionless_standardized_condition_mz", "raw_kappa_history_affine", "raw_kappa_level_affine",
        "raw_kappa_recent_only_affine", "raw_kappa_donor_target_mean",
    )
    channel_summary = summarize_groups(case_rows, channel_value_getter)

    record_rows = []
    for row in results["record_rows"]:
        record_rows.append({
            "record_id": row["record_id"],
            "animal": row["animal"],
            "anesthesia": row["anesthesia"],
            "lag_cycles": row["lag_cycles"],
            "status": row["status"],
            "common_channels": row["common_channels"],
            "n_common_channels": row["n_common_channels"],
            "existing_record_level_signed_loss_contrasts": row["contrasts"],
        })
    animal_rows = []
    for row in results["animal_rows"]:
        animal_rows.append({
            "animal": row["animal"],
            "anesthesia": row["anesthesia"],
            "lag_cycles": row["lag_cycles"],
            "expected_record_ids": row["expected_record_ids"],
            "requested_record_ids": row["requested_record_ids"],
            "scored_record_ids": row["scored_record_ids"],
            "unsupported_record_ids": row["unsupported_record_ids"],
            "n_expected_records": row["n_expected_records"],
            "status": row["status"],
            "existing_animal_level_repeat_averaged_signed_loss_contrasts": row["contrasts"],
        })

    # Summaries at record and animal levels retain the original hierarchy and fixed strata.
    record_contrast_rows = [{**r, "contrasts": r["existing_record_level_signed_loss_contrasts"]} for r in record_rows]
    animal_contrast_rows = [{**r, "contrasts": r["existing_animal_level_repeat_averaged_signed_loss_contrasts"]} for r in animal_rows]
    record_summary = summarize_signed_rows(record_contrast_rows, "record_then_channel_average")
    animal_summary = summarize_signed_rows(animal_contrast_rows, "animal_anesthesia_repeat_average_of_record_losses")

    raw_models = ("history_affine", "level_affine", "recent_only_affine", "donor_target_mean")
    fit_raw_summary = {}
    for model_name in raw_models:
        vals = [row["serialized_raw_design_conditions"][model_name]["raw_condition_number"] for row in source_fit_outputs]
        fit_raw_summary[model_name] = finite_range_median(vals)
    return {
        "schema": "toyoshima_estimator_sensitivity_results_v1",
        "status": "COMPLETED_GEOMETRY_ONLY_FROM_EXISTING_JSON",
        "input_hashes_sha256": input_hashes,
        "methods": {
            "source_design": "Reconstructed only X geometry from existing feature_rows m, z, r and source_fit_rows source_records weights. Source feature-response values are not used; no model is fitted or refitted.",
            "h_definition": "For each existing fitted design and held-out feature, h*=x*'(X'WX)^-1 x*=||R^(-T)x*||^2 from reduced weighted QR, with R from sqrt(W)X; exact normalized record weights are reused.",
            "response_sensitivity": "sqrt(h*) is the operator norm of held-out prediction change per unit source-response perturbation in the normalized source W-weighted L2 norm; it is not a validated SE, noise variance, or biological instability measure. W is the frozen animal-balancing weight, not a known inverse-noise covariance.",
            "nested_identity": "For base X0 and added source column v, gamma=(X0'WX0)^-1X0'Wv, u=v-X0 gamma, and u*=v*-x0* gamma give h_H=h_0+(u*)^2/(u'Wu). Here level uses v=z, and recent-only uses basis r=m+z with added v=m. The donor intercept-only leverage is 1 because source weights sum to 1.",
            "standard_error_boundary": "A variance statement sigma^2 h would require an explicit source-response covariance assumption such as Cov(y)=sigma^2 W^-1; none is established or applied here.",
            "raw_condition": "Reported as max/min singular value from each serialized existing weighted design; scale and basis dependent, and no threshold is applied.",
            "standardized_diagnostic": "Weighted-center m,z, divide each by its weighted SD, and compute their weighted-design singular-value condition; report weighted correlation as descriptive geometry, not a cutoff.",
            "case_denominators": "Channel rows are 130 paired channel cases, not 130 independent animals. Records are channel-averaged first; animal×AN losses are repeat-averages from existing rows. Fixed strata remain separate.",
            "outcome_handling": "Only existing serialized score contrasts are copied for descriptive pairing; no y model, new predictions, or new losses are calculated.",
        },
        "counts": {
            "feature_rows": len(results["feature_rows"]),
            "valid_feature_rows": sum(row["status"] == "ok" for row in results["feature_rows"]),
            "scored_channel_cases": len(case_rows),
            "source_fit_rows": len(source_fit_outputs),
            "record_rows": len(record_rows),
            "animal_an_rows": len(animal_rows),
            "fixed_animal_an_denominators": protocol["scope"]["fixed_animal_an_denominators"],
        },
        "numerical_crosschecks": {
            "max_abs_serialized_vs_recomputed_weighted_singular_value": max(serialized_singular_residuals),
            "max_abs_qr_vs_gram_h_residual_over_130_cases_and_4_models": max(leverage_residuals),
            "history_minus_level_h": finite_range_median(identity_differences_level),
            "history_minus_recent_only_h": finite_range_median(identity_differences_recent),
            "negative_history_minus_level_count": int(sum(v < 0.0 for v in identity_differences_level)),
            "negative_history_minus_recent_only_count": int(sum(v < 0.0 for v in identity_differences_recent)),
            "max_abs_level_schur_identity_residual": max(identity_schur_residual_level),
            "max_abs_recent_schur_identity_residual": max(identity_schur_residual_recent),
            "max_abs_donor_intercept_h_minus_one": max(donor_unit_residuals),
            "identity_values_are_deterministic_design_geometry_not_sampling_uncertainty": True,
        },
        "source_fit_raw_condition_summary_all_152_fits": fit_raw_summary,
        "source_fit_diagnostics_all_152": source_fit_outputs,
        "paired_channel_cases_all_130": case_rows,
        "AN_by_lag_channel_case_descriptives": channel_summary,
        "existing_record_level_cases_all_40": record_rows,
        "existing_animal_an_repeat_averaged_cases_all_38": animal_rows,
        "existing_record_level_contrast_descriptives": record_summary,
        "existing_animal_an_repeat_average_contrast_descriptives": animal_summary,
        "interpretation_limits": [
            "A larger h is design sensitivity to source-response perturbations under this linear weighted model, not evidence that h caused an observed loss or that the biology is unstable.",
            "Adding z increases nested-model h by a nonnegative design term; the extra parameter may increase estimation variance under a noise model, but can also reduce bias. The observed model losses do not estimate conditional mutual information.",
            "No animal-level population inference, significance test, uncertainty interval, causal explanation, or global winner is produced.",
        ],
    }


def window_weights(n_frames, start, end):
    if not (0 <= start < end <= n_frames):
        raise RuntimeError(f"Invalid half-open frame interval [{start},{end}) for {n_frames} frames.")
    weights = np.zeros(n_frames, dtype=np.float64)
    weights[start:end] = 1.0 / (end - start)
    return weights


def projection_crosscheck(results, window_plan, input_hashes):
    n_frames = 6000
    q = np.arange(n_frames, dtype=np.float64) - (n_frames - 1.0) / 2.0
    q_ss = float(np.dot(q, q))
    feature_by_record_lag = {}
    for row in results["feature_rows"]:
        key = (row["record_id"], row["lag_cycles"])
        feature_by_record_lag.setdefault(key, []).append(row)
    geometries = []
    formula_residuals = []
    symmetry_residuals = []
    simple_interval_residuals = []
    for rec in window_plan["records"]:
        if rec["frames"] != n_frames:
            raise RuntimeError(f"Expected 6000 metadata frames for record {rec['sample_id']}.")
        for lag in (1, 5):
            cell = next(c for c in rec["cells"] if c["anchor_id"] == "late" and c["arm_id"] == f"ell{lag}")
            c_start, c_end = cell["calibration_frames"]
            t_start, t_end = cell["assessment_frames"]
            cycle_start, cycle_end = cell["calibration_cycles"]
            split = math.floor(rec["first_frame"] + (cycle_start + 1) * 2.0 * rec["half_period_frames"])
            if split <= c_start or split >= c_end:
                raise RuntimeError(f"Invalid calibration split for {rec['sample_id']} lag {lag}.")
            w_m = window_weights(n_frames, c_start, c_end)
            w_r = window_weights(n_frames, split, c_end)
            w_z = w_r - w_m
            w_y = window_weights(n_frames, t_start, t_end)
            basis = np.stack((w_m, w_z, w_y))
            q_basis = basis - np.ones((3, 1), dtype=np.float64) * (basis.sum(axis=1, keepdims=True) / n_frames)
            q_basis -= (basis @ q)[:, None] * q[None, :] / q_ss
            gram_explicit = basis @ q_basis.T
            sums = basis.sum(axis=1)
            q_moments = basis @ q
            gram_formula = basis @ basis.T - np.outer(sums, sums) / n_frames - np.outer(q_moments, q_moments) / q_ss
            formula_residuals.append(float(np.max(np.abs(gram_explicit - gram_formula))))
            symmetry_residuals.append(float(np.max(np.abs(gram_explicit - gram_explicit.T))))
            gram = (gram_explicit + gram_explicit.T) / 2.0
            sd = np.sqrt(np.diag(gram))
            corr = gram / np.outer(sd, sd)

            underlying = np.stack((w_m, w_r, w_y))
            overlap_formula = np.empty((3, 3), dtype=np.float64)
            for i, wa in enumerate(underlying):
                for j, wb in enumerate(underlying):
                    overlap = float(np.dot(wa, wb))
                    # For normalized interval means, this is overlap/(nA*nB) - 1/N - muA*muB/S.
                    overlap_formula[i, j] = overlap - 1.0 / n_frames - float(q @ wa) * float(q @ wb) / q_ss
            # The first-cycle split and window bounds are checked against the existing canonical feature geometry.
            feature_rows = feature_by_record_lag[(rec["sample_id"], lag)]
            for feature in feature_rows:
                if feature["calibration_frames"] != [c_start, c_end] or feature["target_frames"] != [t_start, t_end]:
                    raise RuntimeError(f"Window-plan/result geometry mismatch for {feature['feature_row_id']}.")
                if feature["first_cycle_frames"] != [c_start, split] or feature["last_cycle_frames"] != [split, c_end]:
                    raise RuntimeError(f"Cycle-split/result geometry mismatch for {feature['feature_row_id']}.")
            q_underlying = underlying - np.ones((3, 1), dtype=np.float64) * (underlying.sum(axis=1, keepdims=True) / n_frames)
            q_underlying -= (underlying @ q)[:, None] * q[None, :] / q_ss
            explicit_underlying = underlying @ q_underlying.T
            simple_interval_residuals.append(float(np.max(np.abs(overlap_formula - explicit_underlying))))
            geometries.append({
                "geometry_id": f"{rec['sample_id']}|lag_cycles={lag}",
                "record_id": rec["sample_id"],
                "animal": rec["animal"],
                "anesthesia": rec["anesthesia"],
                "lag_cycles": lag,
                "frame_count": n_frames,
                "calibration_cycles": cell["calibration_cycles"],
                "calibration_frames": [c_start, c_end],
                "first_cycle_frames": [c_start, split],
                "last_cycle_frames": [split, c_end],
                "assessment_cycles": cell["assessment_cycles"],
                "assessment_frames": [t_start, t_end],
                "Q_gram_for_explicit_mean_weights_m_z_y": [[float(x) for x in row] for row in gram],
                "Q_correlation_for_explicit_mean_weights_m_z_y": [[float(x) for x in row] for row in corr],
                "selected_correlations": {
                    "corr_m_z": float(corr[0, 1]),
                    "corr_m_y": float(corr[0, 2]),
                    "corr_z_y": float(corr[1, 2]),
                },
                "ordinary_detrend_formula_gram_for_mean_weights_m_r_y": [[float(x) for x in row] for row in overlap_formula],
            })
    if len(geometries) != 40:
        raise RuntimeError(f"Expected 40 metadata projection geometries, got {len(geometries)}.")
    return {
        "schema": "toyoshima_projection_idealization_crosscheck_v1",
        "status": "COMPLETED_METADATA_ONLY_IDEALIZATION",
        "input_hashes_sha256": input_hashes,
        "assumptions_and_scope": {
            "geometry_source": "Existing window_plan.json late ell1/ell5 metadata, crosschecked against every matching feature_rows frame bound in results.json; no signal array or feature-response value is used.",
            "frame_space": "N=6000 zero-based frame positions with q_i=i-(N-1)/2 and Q=I-11'/N-qq'/sum(q^2).",
            "white_noise_idealization": "If the pre-detrend process were spherical white noise, covariance of its window-weight projections would be proportional to weights'Qweights. This is a geometry counterexample only; it is not a claim that real neural signals/noise are spherical or that Q is the verified upstream preprocessing implementation.",
            "scaling": "Only under spherical white Gaussian pre-detrend noise is Qx isotropic in range(Q); if s is the whole-series residual SD proportional to ||Qx||, Qx/s has a uniform residual direction and E[(Qx)(Qx)'/s^2]=constant*Q. Hence population covariance/correlation (and corresponding R^2 geometry) of linear-form projections follows the Q Gram. This does not follow generically for arbitrary colored or non-Gaussian data.",
            "non_attribution": "These values establish possible non-dynamical dependence from the declared ordinary-OLS global-detrend idealization; they do not explain, quantify, or attribute any fraction of the observed history-model loss differences.",
            "calculation": "Explicit 6000-element vectors for m, r, z=r-m, and target-window weights; rank-2 residualization against 1 and q. No dense 6000x6000 projection matrix, neural Y simulation, or new signal feature was computed.",
        },
        "formula": "w_A'Qw_B = w_A'w_B - (sum w_A)(sum w_B)/N - (q'w_A)(q'w_B)/(q'q); for normalized interval means this is overlap/(n_A n_B)-1/N-mu_A*mu_B/S.",
        "numerical_crosschecks": {
            "geometry_count": len(geometries),
            "all_result_feature_geometry_rows_match_window_plan": True,
            "max_abs_explicit_Q_vs_scalar_formula_gram_residual": max(formula_residuals),
            "max_abs_Q_gram_symmetry_residual": max(symmetry_residuals),
            "max_abs_interval_scalar_formula_residual": max(simple_interval_residuals),
        },
        "geometries_all_40": geometries,
        "contrast_mathematical_review": {
            "validity": "For three disjoint cycle-mean vectors w_i with exact frame centers c_i, v=(c2-c3)w1+(c3-c1)w2+(c1-c2)w3 has v'1=v'q=0. Thus v'Y is invariant to subtracting any additive affine trend a+bq, however its coefficients were chosen; as a consequence v'Q=v' for the ordinary-OLS intercept-plus-linear-trend projector.",
            "sign_invariance": "A single positive whole-trace SD divisor preserves sign(v'Y); a zero/undefined divisor is outside this statement.",
            "limits": "This cancels only an additive affine component on the current exact frame index; upstream QC, filtering, nonlinear processing, and other trend stages remain unresolved, and biological affine components are also removed.",
            "rounding_warning": "Ordinary equally spaced second-difference coefficients need not annihilate frame-time slope when rounded cycle boundaries give unequal exact frame centers.",
            "not_computed": "No neural contrast values, curvature/sign features, or forecast models were computed.",
        },
    }


def main():
    results = load_json(RESULTS_PATH)
    protocol = load_json(PROTOCOL_PATH)
    audit = load_json(AUDIT_PATH)
    preflight = load_json(PREFLIGHT_PATH)
    window_plan = load_json(WINDOW_PATH)
    if results["status"] != "FULL_COMPLETED" or audit["status"] != "SMOKE_AND_FULL_INDEPENDENT_AUDITS_PASSED":
        raise RuntimeError("Canonical full results or existing independent audit receipt is not in the expected completed state.")
    if preflight["status"] != "METADATA_ONLY_COMPLETE_WAITING_FOR_PARENT_GO":
        raise RuntimeError("Unexpected metadata preflight status.")
    if protocol["schema"] != "toyoshima_past_trajectory_protocol_v1":
        raise RuntimeError("Unexpected protocol schema.")
    input_hashes = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in (RESULTS_PATH, PROTOCOL_PATH, AUDIT_PATH, PREFLIGHT_PATH, WINDOW_PATH)
    }
    sensitivity = read_and_analyze_sensitivity(results, input_hashes, protocol)
    projection = projection_crosscheck(results, window_plan, input_hashes)
    (OUT / "sensitivity_results.json").write_text(json.dumps(sensitivity, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "projection_crosscheck.json").write_text(json.dumps(projection, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "outputs": ["sensitivity_results.json", "projection_crosscheck.json"],
        "sensitivity_counts": sensitivity["counts"],
        "numerical_crosschecks": sensitivity["numerical_crosschecks"],
        "projection_crosschecks": projection["numerical_crosschecks"],
        "strata": sensitivity["AN_by_lag_channel_case_descriptives"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
