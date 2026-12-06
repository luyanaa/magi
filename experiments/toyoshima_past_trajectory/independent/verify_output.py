#!/usr/bin/env python3
"""Independent audit for the frozen Toyoshima past-trajectory output contract."""
import os
import sys

sys.dont_write_bytecode = True
_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1" or any(os.environ.get(k) != "1" for k in _THREAD_ENV):
    raise SystemExit("Set PYTHONDONTWRITEBYTECODE=1 and all BLAS/OpenMP/VECLIB thread variables to 1 before launch.")

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

ATOL = 1e-10
RTOL = 1e-10
CHANNELS = ("ASEL", "ASER", "BAGL", "BAGR")
MODELS = ("history_affine", "level_affine", "recent_only_affine", "donor_target_mean", "persistence")
CONTRASTS = ("level_minus_history", "recent_only_minus_history", "donor_target_mean_minus_history", "persistence_minus_history")
PRIOR_MODEL = {"level_affine": "affine_window_mean", "donor_target_mean": "donor_weighted_mean", "persistence": "persistence"}
MODEL_COLUMNS = {
    "history_affine": ("intercept", "m", "z"),
    "level_affine": ("intercept", "m"),
    "recent_only_affine": ("intercept", "r"),
    "donor_target_mean": ("intercept",),
}


def fail(message):
    raise RuntimeError(message)


def need(condition, message):
    if not condition:
        fail(message)


def load_json(path):
    def reject_constant(value):
        fail(f"non-standard JSON numeric constant {value} in {path}")
    with open(path, encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_constant)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected):
    return (actual is not None and expected is not None and math.isfinite(float(actual))
            and math.isfinite(float(expected)) and math.isclose(float(actual), float(expected), rel_tol=RTOL, abs_tol=ATOL))


def same_nullable(actual, expected, where):
    if expected is None:
        need(actual is None, f"{where}: expected null, got {actual!r}")
    else:
        need(close(actual, expected), f"{where}: {actual!r} != {expected!r} within abs/rel 1e-10")


_SCHEMA_KEYWORDS = {"$schema", "$id", "$defs", "$ref", "title", "description", "type", "required", "additionalProperties", "properties", "items", "enum", "const", "pattern", "minItems", "maxItems", "minimum", "maximum", "uniqueItems", "propertyNames", "oneOf"}


def validate_schema_subset(value, schema, root, where="$", validating_schema=False):
    """Apply only the validation keywords used by this published result schema."""
    unknown = set(schema) - _SCHEMA_KEYWORDS
    need(not unknown, f"unsupported published schema keyword(s) at {where}: {sorted(unknown)}")
    if "$ref" in schema:
        ref = schema["$ref"]
        need(ref.startswith("#/"), f"unsupported schema reference {ref}")
        target = root
        for part in ref[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        validate_schema_subset(value, target, root, where, validating_schema)
    if "oneOf" in schema:
        matches = 0
        for option in schema["oneOf"]:
            try:
                validate_schema_subset(value, option, root, where, validating_schema)
                matches += 1
            except RuntimeError:
                pass
        need(matches == 1, f"{where}: expected exactly one oneOf branch, found {matches}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        def type_matches(kind):
            if kind == "null": return value is None
            if kind == "object": return isinstance(value, dict)
            if kind == "array": return isinstance(value, list)
            if kind == "string": return isinstance(value, str)
            if kind == "boolean": return isinstance(value, bool)
            if kind == "integer": return isinstance(value, int) and not isinstance(value, bool)
            if kind == "number": return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
            fail(f"unsupported schema type {kind!r}")
        need(any(type_matches(kind) for kind in types), f"{where}: expected type {types}, got {type(value).__name__}")
    if "const" in schema:
        need(value == schema["const"], f"{where}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema:
        need(value in schema["enum"], f"{where}: {value!r} not in enum {schema['enum']!r}")
    if "pattern" in schema:
        need(isinstance(value, str) and re.fullmatch(schema["pattern"], value) is not None, f"{where}: pattern mismatch")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema: need(value >= schema["minimum"], f"{where}: below minimum")
        if "maximum" in schema: need(value <= schema["maximum"], f"{where}: above maximum")
    if isinstance(value, list):
        if "minItems" in schema: need(len(value) >= schema["minItems"], f"{where}: too few items")
        if "maxItems" in schema: need(len(value) <= schema["maxItems"], f"{where}: too many items")
        if schema.get("uniqueItems"):
            enc = [json.dumps(item, sort_keys=True, separators=(",", ":")) for item in value]
            need(len(enc) == len(set(enc)), f"{where}: duplicate items")
        if "items" in schema:
            for index, item in enumerate(value):
                validate_schema_subset(item, schema["items"], root, f"{where}[{index}]", validating_schema)
    if isinstance(value, dict):
        for key in schema.get("required", []):
            need(key in value, f"{where}: missing required key {key!r}")
        properties = schema.get("properties", {})
        if "propertyNames" in schema:
            for key in value:
                validate_schema_subset(key, schema["propertyNames"], root, f"{where}.<key>", validating_schema)
        for key, item in value.items():
            if key in properties:
                validate_schema_subset(item, properties[key], root, f"{where}.{key}", validating_schema)
            elif schema.get("additionalProperties") is False:
                fail(f"{where}: unexpected key {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                validate_schema_subset(item, schema["additionalProperties"], root, f"{where}.{key}", validating_schema)


def validate_published_schema(result, schema):
    need(schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema", "unexpected result schema dialect")
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        validate_schema_subset(result, schema, schema)
        return "narrow_direct_schema_declarations"
    Draft202012Validator.check_schema(schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(result), key=lambda error: list(error.absolute_path))
    need(not errors, "published JSON Schema validation failed: " + "; ".join(f"{list(e.absolute_path)}: {e.message}" for e in errors[:8]))
    return "jsonschema.Draft202012Validator"


def row_key(row):
    return (row["record_id"], row["channel"], row["lag_cycles"])


def interval(cell, name):
    value = cell[name]
    return tuple(int(x) for x in value)


def make_geometry(protocol, window_plan, manifest_rows):
    record_ids = protocol["scope"]["record_ids"]
    lags = protocol["scope"]["lag_cycles"]
    need(set(record_ids) == set(window_plan["cohort"] and [r["sample_id"] for r in window_plan["records"] if r["sample_id"] in set(record_ids)]), "window plan primary record membership mismatch")
    geometry = {}
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    plan_by_id = {row["sample_id"]: row for row in window_plan["records"]}
    for sid in record_ids:
        plan = plan_by_id[sid]
        meta = manifest_by_id[sid]
        need(meta["animal"] == plan["animal"] and int(meta["anesthesia"]) == plan["anesthesia"], f"manifest animal/AN mismatch for {sid}")
        need(int(meta["frames"]) == int(plan["frames"]), f"manifest frame count mismatch for {sid}")
        cells = {(cell["anchor_id"], cell["arm_id"]): cell for cell in plan["cells"]}
        for lag in lags:
            cell = cells[("late", f"ell{lag}")]
            k, kend = interval(cell, "calibration_cycles")
            j, jend = interval(cell, "assessment_cycles")
            cal = interval(cell, "calibration_frames")
            target = interval(cell, "assessment_frames")
            first = float(plan["first_frame"])
            half = float(plan["half_period_frames"])
            split = math.floor(first + (k + 1) * 2 * half)
            b0 = math.floor(first + k * 2 * half)
            b2 = math.floor(first + (k + 2) * 2 * half)
            need(kend == k + 2 and cal == (b0, b2) and split > cal[0] and split < cal[1], f"calibration boundary mismatch for {sid}/{lag}")
            need((j, jend) == (int(plan["N"]) - 2, int(plan["N"])) and jend == j + 2, f"target cycle mismatch for {sid}/{lag}")
            need(target == (math.floor(first + j * 2 * half), math.floor(first + (j + 2) * 2 * half),), f"target frame mismatch for {sid}/{lag}")
            need((j - (k + 2)) == lag, f"nominal gap cycle mismatch for {sid}/{lag}")
            geometry[(sid, lag)] = {
                "animal": plan["animal"], "anesthesia": plan["anesthesia"], "first_frame": first,
                "half_period_frames": half, "calibration_cycles": (k, kend), "calibration_frames": cal,
                "first_cycle_frames": (cal[0], split), "last_cycle_frames": (split, cal[1]),
                "target_cycles": (j, jend), "target_frames": target,
            }
    return geometry


def finite_mean(array, start, end):
    values = array[start:end]
    finite = np.isfinite(values)
    count = int(np.count_nonzero(finite))
    mean = math.fsum(float(value) for value in values[finite]) / count if count else None
    return count, mean


def extract_features(root, protocol, source_manifest, geometry):
    record_ids = protocol["scope"]["record_ids"]
    lags = protocol["scope"]["lag_cycles"]
    features = {}
    for sid in record_ids:
        file_path = root / "calcium" / f"{sid}.npy"
        labels_path = root / "calcium_ids" / f"{sid}.txt"
        labels = labels_path.read_text(encoding="utf-8").splitlines()
        y = np.load(file_path, mmap_mode="r", allow_pickle=False)
        meta = next(record for record in source_manifest["records"] if record["sample_id"] == sid)
        need(y.dtype == np.dtype("float32") and y.ndim == 2 and y.shape[1] == 6000, f"signal shape/dtype mismatch for {sid}")
        need(y.shape[0] == len(labels) == int(meta["channels"]), f"label/array row count mismatch for {sid}")
        label_rows = {label: [idx for idx, value in enumerate(labels) if value == label] for label in CHANNELS}
        need(all(len(indices) <= 1 for indices in label_rows.values()), f"duplicate literal target label in {sid}")
        for lag in lags:
            geo = geometry[(sid, lag)]
            cal = geo["calibration_frames"]
            first = geo["first_cycle_frames"]
            last = geo["last_cycle_frames"]
            target = geo["target_frames"]
            for channel in CHANNELS:
                key = (sid, channel, lag)
                if not label_rows[channel]:
                    counts = (0, 0, 0, 0)
                    means = (None, None, None, None)
                    status = "missing_channel_label"
                else:
                    trace = y[label_rows[channel][0], :]
                    n_first, first_mean = finite_mean(trace, *first)
                    n_last, last_mean = finite_mean(trace, *last)
                    n_target, target_mean = finite_mean(trace, *target)
                    n_cal, cal_mean = finite_mean(trace, *cal)
                    counts = (n_first, n_last, n_cal, n_target)
                    if n_first < 100: status = "insufficient_first_cycle_finite_frames"
                    elif n_last < 100: status = "insufficient_last_cycle_finite_frames"
                    elif n_target < 100: status = "insufficient_target_finite_frames"
                    else:
                        z = last_mean - cal_mean
                        means = (cal_mean, last_mean, z, target_mean)
                        status = "ok" if all(value is not None and math.isfinite(value) for value in means) else "nonfinite_feature"
                        if status != "ok": means = (None, None, None, None)
                    if status != "ok": means = (None, None, None, None)
                features[key] = {
                    "record_id": sid, "animal": geo["animal"], "anesthesia": geo["anesthesia"], "channel": channel,
                    "lag_cycles": lag, "calibration_frames": cal, "first_cycle_frames": first,
                    "last_cycle_frames": last, "target_frames": target,
                    "first_cycle_n_valid": counts[0], "last_cycle_n_valid": counts[1],
                    "calibration_n_valid": counts[2], "target_n_valid": counts[3],
                    "m": means[0], "r": means[1], "z": means[2], "y": means[3], "status": status,
                }
        del y
    return features


def compare_features(rows, expected):
    need(len(rows) == len(expected), f"feature row count {len(rows)} != {len(expected)}")
    by_id = {}
    actual_keys = set()
    for row in rows:
        key = row_key(row)
        need(key in expected and key not in actual_keys, f"unexpected/duplicate feature row {key}")
        actual_keys.add(key)
        exp = expected[key]
        by_id[row["feature_row_id"]] = key
        for field in ("record_id", "animal", "anesthesia", "channel", "lag_cycles", "status", "first_cycle_n_valid", "last_cycle_n_valid", "calibration_n_valid", "target_n_valid"):
            need(row[field] == exp[field], f"feature {key} {field} mismatch")
        for field in ("calibration_frames", "first_cycle_frames", "last_cycle_frames", "target_frames"):
            need(tuple(row[field]) == exp[field], f"feature {key} {field} mismatch")
        for field in ("m", "r", "z", "y"):
            same_nullable(row[field], exp[field], f"feature {key} {field}")
    need(len(by_id) == len(rows), "duplicate feature_row_id")
    return by_id


def audit_schema_and_provenance(result, schema, root, protocol_path, schema_path, protocol, source_manifest, contract_path, window_path, profile_path, manifest_path, prior_path):
    validator = validate_published_schema(result, schema)
    p = result["provenance"]
    fixed = {
        "protocol_path": ("experiments/toyoshima_past_trajectory/protocol.json", protocol_path),
        "result_schema_path": ("experiments/toyoshima_past_trajectory/result_schema.json", schema_path),
        "source_manifest_path": ("experiments/toyoshima_observable_state/source_manifest.json", root / "experiments/toyoshima_observable_state/source_manifest.json"),
        "data_contract_path": ("experiments/toyoshima_observable_state/data_contract/contract.json", contract_path),
        "window_plan_path": ("experiments/toyoshima_state_recency_design/window_plan.json", window_path),
        "profile_path": ("configs/data/c_elegans_salt.json", profile_path),
        "record_manifest_path": ("../data_ladder/c_elegans_salt/manifest.csv", manifest_path),
        "prior_results_path": ("experiments/toyoshima_observable_state/results.json", prior_path),
    }
    for path_key, (literal, path) in fixed.items():
        need(p[path_key] == literal, f"provenance {path_key} mismatch")
        hash_key = path_key.replace("_path", "_sha256")
        need(p[hash_key] == sha256_file(path), f"provenance {hash_key} mismatch")
    receipt_rel = "experiments/toyoshima_past_trajectory/pre_score_source_hash_receipt.json"
    need(p["pre_score_source_hash_receipt_path"] == receipt_rel, "pre-score receipt path mismatch")
    receipt = root / receipt_rel
    need(receipt.is_file() and p["pre_score_source_hash_receipt_sha256"] == sha256_file(receipt), "pre-score source-hash receipt absent or digest mismatch")
    need(p["source_manifest_sha256"] == sha256_file(fixed["source_manifest_path"][1]), "source-manifest digest mismatch")
    need(p["result_schema_sha256"] == sha256_file(schema_path), "result-schema digest mismatch")
    need(p["protocol_sha256"] == sha256_file(protocol_path), "protocol digest mismatch")
    need(p["data_contract_sha256"] == sha256_file(contract_path), "data-contract digest mismatch")
    need(p["window_plan_sha256"] == sha256_file(window_path), "window-plan digest mismatch")
    need(p["profile_sha256"] == sha256_file(profile_path), "profile digest mismatch")
    need(p["record_manifest_sha256"] == sha256_file(manifest_path), "record-manifest digest mismatch")
    need(p["prior_results_sha256"] == sha256_file(prior_path), "prior-results digest mismatch")
    record_hashes = p["source_record_hashes"]
    ids = protocol["scope"]["record_ids"]
    expected_records = {row["sample_id"]: row for row in source_manifest["records"]}
    need({row["sample_id"] for row in record_hashes} == set(ids) and len(record_hashes) == len(ids), "source_record_hashes must bind all 20 primary IDs exactly once")
    signal_template = source_manifest["processed_signal_contract"]["signal_path_template"]
    label_template = source_manifest["processed_signal_contract"]["labels_path_template"]
    source_hash_by_id = {row["sample_id"]: row for row in record_hashes}
    signal_root = (profile_path.parent / load_json(profile_path)["root"]).resolve()
    for sid in ids:
        r = source_hash_by_id[sid]
        manifest_row = expected_records[sid]
        need(r["signal_path"] == signal_template.format(sample_id=sid) and r["labels_path"] == label_template.format(sample_id=sid), f"source hash paths mismatch for {sid}")
        need(r["signal_sha256"] == manifest_row["signal_sha256"] and r["labels_sha256"] == manifest_row["labels_sha256"], f"source manifest hash mismatch for {sid}")
        need(r["signal_sha256"] == sha256_file(signal_root / "calcium" / f"{sid}.npy"), f"current signal hash mismatch for {sid}")
        need(r["labels_sha256"] == sha256_file(signal_root / "calcium_ids" / f"{sid}.txt"), f"current label hash mismatch for {sid}")
    return validator


def weighted_fit(source_records, features, channel, lag, model):
    p = len(MODEL_COLUMNS[model])
    n = len(source_records)
    weights = np.asarray([float(record["weight"]) for record in source_records], dtype=np.float64)
    xs, ys = [], []
    for record in source_records:
        feature = features[(record["record_id"], channel, lag)]
        x = {"intercept": 1.0, "m": feature["m"], "z": feature["z"], "r": feature["r"]}
        xs.append([x[name] for name in MODEL_COLUMNS[model]])
        ys.append(feature["y"])
    X = np.asarray(xs, dtype=np.float64).reshape((n, p))
    y = np.asarray(ys, dtype=np.float64)
    need(np.all(np.isfinite(X)) and np.all(np.isfinite(y)) and np.all(np.isfinite(weights)), f"nonfinite weighted fit input {model}")
    need(close(float(np.sum(weights)), 1.0), f"source weights do not sum to one for {model}")
    A = X * np.sqrt(weights)[:, None]
    b = y * np.sqrt(weights)
    singular = np.linalg.svd(A, compute_uv=False)
    rcond = np.finfo(np.float64).eps * max(n, p)
    rank = int(np.count_nonzero(singular > (rcond * singular[0]))) if singular.size and singular[0] else 0
    trace = float(np.sum(singular * singular))
    beta = None
    if rank == p:
        Q, R = np.linalg.qr(A, mode="reduced")
        beta = np.linalg.solve(R, Q.T @ b)
    return p, rank, rcond, singular, trace, beta


def fit_row_key(row):
    return (row["animal"], row["anesthesia"], row["channel"], row["lag_cycles"])


def audit_fits(result, features, feature_ids, protocol, requested_ids, record_meta):
    all_records = protocol["scope"]["record_ids"]
    lags = protocol["scope"]["lag_cycles"]
    requested_groups = {(record_meta[sid]["animal"], record_meta[sid]["anesthesia"]) for sid in requested_ids}
    expected_fit_keys = {(animal, an, channel, lag) for animal, an in requested_groups for channel in CHANNELS for lag in lags}
    rows = result["source_fit_rows"]
    fits = {fit_row_key(row): row for row in rows}
    need(len(fits) == len(rows) and set(fits) == expected_fit_keys, "source_fit_rows identities/cardinality mismatch")
    records_by_animal_an = {}
    for sid in all_records:
        meta = record_meta[sid]
        records_by_animal_an.setdefault((meta["animal"], meta["anesthesia"]), []).append(sid)
    fit_by_id = {}
    for key, fit in fits.items():
        animal, anesthesia, channel, lag = key
        fit_by_id[fit["fit_id"]] = key
        heldout_ids = [sid for sid in all_records if record_meta[sid]["animal"] == animal]
        need(set(fit["heldout_record_ids_across_AN"]) == set(heldout_ids), f"held-out cross-AN IDs mismatch for {key}")
        candidates = [(a, ids) for (a, an), ids in records_by_animal_an.items() if an == anesthesia and a != animal]
        expected_sources, expected_excluded = [], []
        for donor, donor_ids in candidates:
            failures = []
            for sid in donor_ids:
                status = features[(sid, channel, lag)]["status"]
                if status != "ok": failures.append({"record_id": sid, "reasons": [status]})
            if failures:
                expected_excluded.append((donor, donor_ids, failures))
            else:
                expected_sources.extend((sid, donor, len(donor_ids)) for sid in donor_ids)
        need(set(fit["eligible_source_animals"]) == {donor for _, donor, _ in expected_sources}, f"eligible donor animal set mismatch for {key}")
        actual_excluded = {row["animal"]: row for row in fit["excluded_source_animals"]}
        need(set(actual_excluded) == {donor for donor, _, _ in expected_excluded}, f"excluded donor animal set mismatch for {key}")
        for donor, donor_ids, failures in expected_excluded:
            row = actual_excluded[donor]
            need(set(row["record_ids"]) == set(donor_ids), f"excluded record IDs mismatch for {key}/{donor}")
            got = {(f["record_id"], tuple(f["reasons"])) for f in row["failures"]}
            want = {(f["record_id"], tuple(f["reasons"])) for f in failures}
            need(got == want, f"excluded source failure reasons mismatch for {key}/{donor}")
        expected_source_ids = {sid for sid, _, _ in expected_sources}
        actual_source = {row["record_id"]: row for row in fit["source_records"]}
        need(set(actual_source) == expected_source_ids and len(actual_source) == len(fit["source_records"]), f"source record membership mismatch for {key}")
        D = len({donor for _, donor, _ in expected_sources})
        need(fit["n_source_animals"] == D and fit["n_source_records"] == len(expected_sources), f"source counts mismatch for {key}")
        for sid, donor, repeats in expected_sources:
            source = actual_source[sid]
            need(source["feature_row_id"] in feature_ids and feature_ids[source["feature_row_id"]] == (sid, channel, lag), f"source feature reference mismatch for {key}/{sid}")
            need(close(source["weight"], 1.0 / (D * repeats)), f"unnormalized/incorrect source weight for {key}/{sid}")
        need(close(math.fsum(float(row["weight"]) for row in actual_source.values()), 1.0), f"normalized source weight sum mismatch for {key}")
        animal_weights = {}
        for sid, donor, _ in expected_sources:
            animal_weights[donor] = animal_weights.get(donor, 0.0) + float(actual_source[sid]["weight"])
        need(all(close(weight, 1.0 / D) for weight in animal_weights.values()) if D else not animal_weights, f"equal-animal source weight mismatch for {key}")
        for model in MODELS:
            fitmodel = fit["models"][model]
            if model == "persistence":
                need(fitmodel["status"] == "fixed_rule", f"persistence is not marked fixed_rule for {key}")
                continue
            if not expected_sources:
                need(fitmodel["status"] == "no_eligible_source_animals", f"empty source pool status mismatch for {key}/{model}")
                continue
            p, rank, rcond, singular, trace, beta = weighted_fit(list(actual_source.values()), features, channel, lag, model)
            need(fitmodel["n_columns"] == p and fitmodel["rank"] == rank, f"SVD rank/column diagnostics mismatch for {key}/{model}")
            need(close(fitmodel["rcond"], rcond), f"rcond mismatch for {key}/{model}")
            need(len(fitmodel["singular_values"]) == len(singular), f"singular value count mismatch for {key}/{model}")
            for index, value in enumerate(singular): need(close(fitmodel["singular_values"][index], float(value)), f"singular value mismatch for {key}/{model}/{index}")
            need(close(fitmodel["weighted_design_trace"], trace), f"normalized weighted-design trace mismatch for {key}/{model}")
            expected_status = "fitted" if rank == p else "rank_deficient"
            need(fitmodel["status"] == expected_status, f"fit status mismatch for {key}/{model}: expected {expected_status}")
            if beta is not None:
                coeffs = fitmodel["coefficients"]
                need(set(coeffs) == set(MODEL_COLUMNS[model]), f"coefficient names mismatch for {key}/{model}")
                for name, value in zip(MODEL_COLUMNS[model], beta): same_nullable(coeffs[name], float(value), f"weighted QR coefficient {key}/{model}/{name}")
    return fits, fit_by_id


def audit_scores_and_aggregates(result, features, feature_ids, fits, fit_by_id, protocol, requested_ids, record_meta):
    lags = protocol["scope"]["lag_cycles"]
    channel_rows = result["channel_score_rows"]
    expected_score_keys = {(sid, channel, lag) for sid in requested_ids for channel in CHANNELS for lag in lags}
    scores = {row_key(row): row for row in channel_rows}
    need(len(scores) == len(channel_rows) and set(scores) == expected_score_keys, "channel_score_rows identities/cardinality mismatch")
    fit_id_by_key = {key: row["fit_id"] for key, row in fits.items()}
    for key, row in scores.items():
        sid, channel, lag = key
        feat = features[key]
        fit_key = (feat["animal"], feat["anesthesia"], channel, lag)
        fit = fits[fit_key]
        need(row["animal"] == feat["animal"] and row["anesthesia"] == feat["anesthesia"], f"score metadata mismatch {key}")
        need(row["feature_row_id"] == next(fid for fid, fkey in feature_ids.items() if fkey == key), f"score feature reference mismatch {key}")
        need(row["source_fit_id"] == fit_id_by_key[fit_key], f"score fit reference mismatch {key}")
        predicted = {}
        for model in MODELS:
            model_fit = fit["models"][model]
            if model == "persistence":
                predicted[model] = feat["m"] if feat["status"] == "ok" else None
            elif model_fit["status"] == "fitted" and feat["status"] == "ok":
                coeff = model_fit["coefficients"]
                x = {"intercept": 1.0, "m": feat["m"], "z": feat["z"], "r": feat["r"]}
                predicted[model] = math.fsum(float(coeff[name]) * float(x[name]) for name in MODEL_COLUMNS[model])
            else:
                predicted[model] = None
        support = feat["status"] == "ok" and all(value is not None and math.isfinite(value) for value in predicted.values())
        need(row["common_support"] is support, f"common model support mismatch {key}")
        if support:
            need(row["status"] == "scored", f"scored support status mismatch {key}")
            errors = {model: (predicted[model] - feat["y"]) ** 2 for model in MODELS}
            contrasts = {name: errors[model] - errors["history_affine"] for name, model in zip(CONTRASTS, MODELS[1:])}
            for model in MODELS:
                same_nullable(row["predictions"][model], predicted[model], f"prediction {key}/{model}")
                same_nullable(row["squared_errors"][model], errors[model], f"squared error {key}/{model}")
            for name in CONTRASTS: same_nullable(row["contrasts"][name], contrasts[name], f"contrast {key}/{name}")
        else:
            expected_status = "no_feature_support" if feat["status"] != "ok" else "source_fit_failure"
            need(row["status"] == expected_status, f"unsupported score status mismatch {key}")
            need(not any(value is not None for group in (row["predictions"], row["squared_errors"], row["contrasts"]) for value in group.values()), f"unsupported score carries values {key}")
    record_rows = result["record_rows"]
    expected_record_keys = {(sid, lag) for sid in requested_ids for lag in lags}
    records = {(row["record_id"], row["lag_cycles"]): row for row in record_rows}
    need(len(records) == len(record_rows) and set(records) == expected_record_keys, "record_rows identities/cardinality mismatch")
    for (sid, lag), row in records.items():
        expected_channels = [channel for channel in CHANNELS if (sid, channel, lag) in scores]
        need(row["expected_channel_labels"] == list(CHANNELS), f"record expected channel labels mismatch {(sid, lag)}")
        linked = [scores[(sid, channel, lag)] for channel in expected_channels]
        need(set(row["channel_score_ids"]) == {score["score_id"] for score in linked}, f"record score references mismatch {(sid, lag)}")
        common = [channel for channel in expected_channels if scores[(sid, channel, lag)]["common_support"]]
        need(set(row["common_channels"]) == set(common) and row["n_common_channels"] == len(common), f"record common support mismatch {(sid, lag)}")
        if common:
            need(row["status"] == "scored", f"record scored status mismatch {(sid, lag)}")
            losses = {model: math.fsum(scores[(sid, ch, lag)]["squared_errors"][model] for ch in common) / len(common) for model in MODELS}
            contrasts = {name: losses[model] - losses["history_affine"] for name, model in zip(CONTRASTS, MODELS[1:])}
            for model in MODELS: same_nullable(row["losses"][model], losses[model], f"record loss {(sid, lag)}/{model}")
            for name in CONTRASTS: same_nullable(row["contrasts"][name], contrasts[name], f"record contrast {(sid, lag)}/{name}")
        else:
            need(row["status"] == "no_common_channel_support", f"record unsupported status mismatch {(sid, lag)}")
            need(all(value is None for value in row["losses"].values()) and all(value is None for value in row["contrasts"].values()), f"unsupported record has aggregate values {(sid, lag)}")
    expected_units = {(meta["animal"], meta["anesthesia"]) for meta in record_meta.values()}
    animal_rows = result["animal_rows"]
    expected_animal_keys = {(animal, an, lag) for animal, an in expected_units for lag in lags}
    animals = {(row["animal"], row["anesthesia"], row["lag_cycles"]): row for row in animal_rows}
    need(len(animals) == len(animal_rows) and set(animals) == expected_animal_keys, "animal_rows fixed-denominator identities/cardinality mismatch")
    requested_set = set(requested_ids)
    for (animal, an, lag), row in animals.items():
        expected_ids = [sid for sid in protocol["scope"]["record_ids"] if record_meta[sid]["animal"] == animal and record_meta[sid]["anesthesia"] == an]
        requested = [sid for sid in expected_ids if sid in requested_set]
        scored = [sid for sid in requested if records[(sid, lag)]["status"] == "scored"]
        unsupported = [sid for sid in requested if records[(sid, lag)]["status"] != "scored"]
        need(set(row["expected_record_ids"]) == set(expected_ids) and row["n_expected_records"] == len(expected_ids), f"animal expected repeats mismatch {(animal, an, lag)}")
        need(set(row["requested_record_ids"]) == set(requested) and set(row["scored_record_ids"]) == set(scored) and set(row["unsupported_record_ids"]) == set(unsupported), f"animal record membership mismatch {(animal, an, lag)}")
        if not requested:
            need(row["status"] == "not_requested_smoke", f"unrequested animal status mismatch {(animal, an, lag)}")
            expected_values = None
        elif len(requested) != len(expected_ids) or unsupported:
            need(row["status"] == "unsupported_expected_repeat", f"incomplete repeat status mismatch {(animal, an, lag)}")
            expected_values = None
        else:
            need(row["status"] == "scored", f"animal scored status mismatch {(animal, an, lag)}")
            expected_values = {model: math.fsum(records[(sid, lag)]["losses"][model] for sid in expected_ids) / len(expected_ids) for model in MODELS}
        for model in MODELS: same_nullable(row["losses"][model], None if expected_values is None else expected_values[model], f"animal loss {(animal, an, lag)}/{model}")
        for name, model in zip(CONTRASTS, MODELS[1:]):
            same_nullable(row["contrasts"][name], None if expected_values is None else expected_values[model] - expected_values["history_affine"], f"animal contrast {(animal, an, lag)}/{name}")
    summaries = {(row["anesthesia"], row["lag_cycles"]): row for row in result["stratum_summaries"]}
    need(len(summaries) == 4 and set(summaries) == {(an, lag) for an in (0, 1) for lag in lags}, "stratum summary identities/cardinality mismatch")
    denominator = {0: 11, 1: 8}
    for (an, lag), summary in summaries.items():
        unit_rows = [row for (animal, anesthesia, cycle), row in animals.items() if anesthesia == an and cycle == lag]
        defined = [row for row in unit_rows if row["status"] == "scored"]
        undefined = [row for row in unit_rows if row["status"] != "scored"]
        need(summary["fixed_animal_denominator"] == denominator[an] and summary["defined_animal_count"] == len(defined), f"summary fixed denominator/count mismatch {(an, lag)}")
        need(set(summary["undefined_animal_ids"]) == {row["animal"] for row in undefined}, f"summary undefined IDs mismatch {(an, lag)}")
        expected_status_counts = {}
        for row in undefined: expected_status_counts[row["status"]] = expected_status_counts.get(row["status"], 0) + 1
        need(summary["undefined_status_counts"] == expected_status_counts, f"summary undefined status counts mismatch {(an, lag)}")
        for contrast in CONTRASTS:
            values = [(row["animal"], row["contrasts"][contrast]) for row in defined]
            values.sort(key=lambda item: int(item[0]))
            stats = summary["contrast_summaries"][contrast]
            need([(item["animal"], item["value"]) for item in stats["animal_values"]] == values, f"summary animal values mismatch {(an, lag)}/{contrast}")
            nums = [value for _, value in values]
            need(stats["defined_n"] == len(nums), f"summary defined_n mismatch {(an, lag)}/{contrast}")
            same_nullable(stats["median"], statistics.median(nums) if nums else None, f"summary median {(an, lag)}/{contrast}")
            expected_range = [min(nums), max(nums)] if nums else None
            need(stats["range"] == expected_range, f"summary range mismatch {(an, lag)}/{contrast}")
            need(stats["positive_count"] == sum(x > 0 for x in nums) and stats["negative_count"] == sum(x < 0 for x in nums) and stats["zero_count"] == sum(x == 0 for x in nums), f"summary sign counts mismatch {(an, lag)}/{contrast}")
    return {"feature_rows": len(result["feature_rows"]), "source_fit_rows": len(result["source_fit_rows"]), "channel_score_rows": len(channel_rows), "record_rows": len(record_rows), "animal_rows": len(animal_rows), "stratum_summaries": len(summaries)}


def audit_baselines(result, prior, features, feature_ids, fits, fit_by_id, scores):
    prior_rows = {row_key(row): row for row in prior["channel_rows"]}
    need(len(prior_rows) == len(prior["channel_rows"]), "duplicate prior channel row")
    prior_fits = {row["key"]: row for row in prior["source_fit_rows"]}
    need(len(prior_fits) == len(prior["source_fit_rows"]), "duplicate prior source fit key")
    comparison = result["baseline_comparison"]
    need(comparison["absolute_tolerance"] == ATOL and comparison["relative_tolerance"] == RTOL, "baseline tolerances changed")
    checks = comparison["checks"]
    requested = result["execution"]["requested_target_record_ids"]
    expected_keys = {(sid, ch, lag, model) for sid in requested for ch in CHANNELS for lag in result["execution"] and (1, 5) for model in PRIOR_MODEL}
    actual_keys = {(row["record_id"], row["channel"], row["lag_cycles"], row["model"]) for row in checks}
    need(len(checks) == len(actual_keys) and actual_keys == expected_keys, "baseline comparison candidate identities mismatch")
    counts = {"matched": 0, "not_comparable": 0, "mismatch": 0, "comparable": 0}
    for check in checks:
        key = (check["record_id"], check["channel"], check["lag_cycles"])
        model = check["model"]
        old_model = PRIOR_MODEL[model]
        new = scores[key]
        old = prior_rows[key]
        feat = features[key]
        fit_key = (feat["animal"], feat["anesthesia"], check["channel"], check["lag_cycles"])
        new_fit = fits[fit_key]
        old_fit = prior_fits.get(old["source_fit_key"])
        need(check["prior_model"] == old_model and check["feature_row_id"] == next(fid for fid, fkey in feature_ids.items() if fkey == key), f"baseline refs mismatch {key}/{model}")
        need(check["source_fit_id"] == new_fit["fit_id"] and check["prior_source_fit_key"] == old["source_fit_key"], f"baseline fit refs mismatch {key}/{model}")
        equal_frames = tuple(old["calibration_frames"]) == feat["calibration_frames"] and tuple(old["late_frames"]) == feat["target_frames"]
        equal_features = close(old["calibration_mean"], feat["m"]) and close(old["late_mean"], feat["y"])
        equal_pool = False
        if old_fit is not None:
            old_source = {row["record_id"]: row for row in old_fit["source_records"] if row["included"]}
            new_source = {row["record_id"]: row for row in new_fit["source_records"]}
            equal_pool = set(old_source) == set(new_source) and all(close(old_source[sid]["weight"], new_source[sid]["weight"]) for sid in old_source)
        need(check["equal_source_pool"] is equal_pool and check["equal_target_frames"] is equal_frames and check["equal_target_features"] is equal_features, f"baseline comparability flags mismatch {key}/{model}")
        prior_prediction = old["predictions"][old_model]
        new_prediction = new["predictions"][model]
        same_nullable(check["prior_prediction"], prior_prediction, f"baseline prior prediction {key}/{model}")
        same_nullable(check["new_prediction"], new_prediction, f"baseline new prediction {key}/{model}")
        comparable = equal_pool and equal_frames and equal_features and prior_prediction is not None and new_prediction is not None
        counts["comparable"] += int(comparable)
        if prior_prediction is not None and new_prediction is not None:
            error = abs(float(new_prediction) - float(prior_prediction))
            same_nullable(check["absolute_error"], error, f"baseline absolute error {key}/{model}")
        if comparable and close(new_prediction, prior_prediction):
            need(check["status"] == "matched", f"comparable baseline prediction not matched {key}/{model}")
            counts["matched"] += 1
        elif comparable:
            need(check["status"] == "mismatch", f"baseline mismatch hidden by status {key}/{model}")
            counts["mismatch"] += 1
        else:
            need(check["status"] == "not_comparable" and check["reason"], f"incomparable baseline lacks explicit reason {key}/{model}")
            counts["not_comparable"] += 1
    need(comparison["candidate_count"] == len(checks) and comparison["comparable_count"] == counts["comparable"], "baseline comparison count mismatch")
    need(comparison["matched_count"] == counts["matched"] and comparison["mismatch_count"] == counts["mismatch"] and comparison["not_comparable_count"] == counts["not_comparable"], "baseline comparison status counts mismatch")
    need(counts["mismatch"] == 0, "baseline prediction mismatch; preserve and investigate, do not relax tolerance")
    expected_status = "no_equal_support" if counts["comparable"] == 0 else ("all_comparable_matched" if counts["not_comparable"] == 0 else "partial_comparable_matched")
    need(comparison["status"] == expected_status, f"baseline comparison aggregate status mismatch (expected {expected_status})")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--go", action="store_true", help="required explicit parent GO guard before reading current Y values")
    args = parser.parse_args()
    need(args.go, "stop: explicit parent GO is required before any current Y extraction")
    root = Path(__file__).resolve().parents[3]
    result_path = args.result.resolve()
    need(result_path.is_file(), f"result output does not exist: {result_path}")
    protocol_path = root / "experiments/toyoshima_past_trajectory/protocol.json"
    schema_path = root / "experiments/toyoshima_past_trajectory/result_schema.json"
    source_path = root / "experiments/toyoshima_observable_state/source_manifest.json"
    contract_path = root / "experiments/toyoshima_observable_state/data_contract/contract.json"
    window_path = root / "experiments/toyoshima_state_recency_design/window_plan.json"
    profile_path = root / "configs/data/c_elegans_salt.json"
    manifest_path = (root / "../data_ladder/c_elegans_salt/manifest.csv").resolve()
    prior_path = root / "experiments/toyoshima_observable_state/results.json"
    result = load_json(result_path)
    protocol, schema = load_json(protocol_path), load_json(schema_path)
    source_manifest, window_plan = load_json(source_path), load_json(window_path)
    prior = load_json(prior_path)
    validator = audit_schema_and_provenance(result, schema, root, protocol_path, schema_path, protocol, source_manifest, contract_path, window_path, profile_path, manifest_path, prior_path)
    phase = result["phase"]
    need(phase in ("smoke", "full") and result["execution"]["phase"] == phase, "output phase mismatch")
    primary = protocol["scope"]["record_ids"]
    requested = protocol["scope"]["smoke_target_record_ids"] if phase == "smoke" else primary
    need(result["status"] == ("SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED") and result["explicit_go"] is True, "output phase/status/GO mismatch")
    execution = result["execution"]
    need(execution["primary20_records_streamed"] == 20 and set(execution["input_record_ids_streamed"]) == set(primary), "input stream is not all primary20")
    need(set(execution["requested_target_record_ids"]) == set(requested), "requested target IDs mismatch frozen phase")
    need(execution["requested_target_animal_count"] == len({r["animal"] for r in window_plan["records"] if r["sample_id"] in set(requested)}), "requested target animal count mismatch")
    need(execution["source_pool_complete"] is True, "primary20 source pool not complete")
    with open(manifest_path, newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    need(len(manifest_by_id) == len(manifest_rows), "duplicate record manifest sample_id")
    geometry = make_geometry(protocol, window_plan, manifest_rows)
    profile = load_json(profile_path)
    signal_root = (profile_path.parent / profile["root"]).resolve()
    expected_features = extract_features(signal_root, protocol, source_manifest, geometry)
    feature_ids = compare_features(result["feature_rows"], expected_features)
    fit_rows = len(result["source_fit_rows"])
    for field, count in (("feature_row_count", len(result["feature_rows"])), ("source_fit_row_count", fit_rows), ("channel_score_row_count", len(result["channel_score_rows"])), ("record_row_count", len(result["record_rows"])), ("animal_row_count", len(result["animal_rows"])), ("stratum_summary_count", len(result["stratum_summaries"]))):
        need(execution[field] == count, f"execution.{field} mismatch")
    record_meta = {sid: {"animal": next(row["animal"] for row in window_plan["records"] if row["sample_id"] == sid), "anesthesia": next(row["anesthesia"] for row in window_plan["records"] if row["sample_id"] == sid)} for sid in primary}
    fits, fit_by_id = audit_fits(result, expected_features, feature_ids, protocol, requested, record_meta)
    score_summary = audit_scores_and_aggregates(result, expected_features, feature_ids, fits, fit_by_id, protocol, requested, record_meta)
    scores = {row_key(row): row for row in result["channel_score_rows"]}
    baseline_counts = audit_baselines(result, prior, expected_features, feature_ids, fits, fit_by_id, scores)
    need(score_summary["feature_rows"] == 160 and score_summary["stratum_summaries"] == 4, "fixed semantic cardinality mismatch")
    print(json.dumps({"status": "INDEPENDENT_AUDIT_PASSED", "phase": phase, "schema_validation": validator, "counts": score_summary, "baseline_comparison": baseline_counts}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"INDEPENDENT_AUDIT_FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)
