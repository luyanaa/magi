#!/usr/bin/env python3
"""Audit smoke/full output by re-reading local Y and independent weighted OLS."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LABELS = ("ASEL", "ASER", "BAGL", "BAGR")
LAGS = (1, 5)
MODELS = ("affine_window_mean", "persistence", "donor_weighted_mean")
ABS_TOL = 1e-10
REL_TOL = 1e-10


class Audit:
    def __init__(self):
        self.errors = []
        self.checks = 0

    def ok(self, condition, where):
        self.checks += 1
        if not condition:
            self.errors.append(where)

    def num(self, got, want, where):
        if want is None:
            self.ok(got is None, where + ": expected null")
        elif type(got) not in (int, float) or not math.isfinite(float(got)):
            self.ok(False, where + ": missing/non-numeric")
        else:
            self.ok(math.isclose(float(got), float(want), rel_tol=REL_TOL,
                                 abs_tol=ABS_TOL),
                    where + f": expected {want:.17g}, got {got:.17g}")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def keyed(rows, key, audit, name):
    result = {}
    for row in rows:
        k = key(row)
        audit.ok(k not in result, f"{name}: duplicate {k}")
        result[k] = row
    return result


def mean_window(series, frames):
    start, stop = frames
    if start < 0 or stop <= start or stop > len(series):
        return "invalid_window", 0, None
    values = [float(v) for v in series[start:stop] if math.isfinite(float(v))]
    if len(values) < 100:
        return "insufficient_finite_frames", len(values), None
    mean = math.fsum(values) / len(values)
    return ("ok", len(values), mean) if math.isfinite(mean) else ("numerical_failure", len(values), None)




def fit_cov_var(pairs):
    """Weighted affine fit with equal total donor-animal weights, using Cov/Var."""
    pairs = sorted(pairs, key=lambda p: (int(p["animal"]), int(p["sample_id"])))
    counts = Counter(p["animal"] for p in pairs)
    d = len(counts)
    if not pairs:
        return {"status": "unsupported_source", "n_source_animals": 0,
                "n_source_records": 0, "rank": 0, "rcond": None,
                "singular_values": [], "weighted_x_variance": None,
                "slope": None, "intercept": None, "donor_weighted_mean": None}
    weights = [1.0 / (d * counts[p["animal"]]) for p in pairs]
    x = [p["x"] for p in pairs]
    y = [p["y"] for p in pairs]
    xbar = math.fsum(w * v for w, v in zip(weights, x))
    ybar = math.fsum(w * v for w, v in zip(weights, y))
    var_x = math.fsum(w * (v - xbar) ** 2 for w, v in zip(weights, x))
    cov_xy = math.fsum(w * (a - xbar) * (b - ybar)
                       for w, a, b in zip(weights, x, y))
    rcond = sys.float_info.epsilon * max(len(pairs), 2)
    # SVD diagnostics use the same normalized animal-balanced weights as OLS.
    svd_weights = np.asarray(weights, dtype=np.float64)
    root_weights = np.sqrt(svd_weights)
    design = np.column_stack((np.asarray(x, dtype=np.float64) * root_weights, root_weights))
    singular = np.linalg.svd(design, compute_uv=False).tolist()
    rank = sum(value > rcond * singular[0] for value in singular) if singular else 0
    fit = {"status": "fitted" if rank == 2 and var_x > 0 else "source_rank_or_x_variance_failure",
           "n_source_animals": d, "n_source_records": len(pairs), "rank": rank,
           "rcond": rcond, "singular_values": singular, "weighted_x_variance": var_x,
           "donor_weighted_mean": ybar}
    if fit["status"] == "fitted":
        fit["slope"] = cov_xy / var_x
        fit["intercept"] = ybar - fit["slope"] * xbar
        if not math.isfinite(fit["slope"]) or not math.isfinite(fit["intercept"]):
            fit.update(status="numerical_failure", slope=None, intercept=None,
                       donor_weighted_mean=None)
    else:
        fit.update(slope=None, intercept=None)
    return fit


def compare_numbers(audit, got, want, where):
    audit.num(got, want, where)


def compare_source_pair(audit, got, want, where):
    for field in ("record_id", "animal", "included", "status", "calibration_frames",
                  "late_frames", "calibration_n_valid", "late_n_valid"):
        audit.ok(got[field] == want[field], f"{where}.{field}")
    for field in ("x", "y", "weight"):
        audit.num(got.get(field), want[field], f"{where}.{field}")

def validate_output_shape(result, audit):
    """Direct required-key/type/status checks for this result contract."""
    def exact(obj, expected, label):
        ok = type(obj) is dict and set(obj) == expected
        audit.ok(ok, f"{label}: keys")
        return ok

    def number(value):
        return type(value) in (int, float) and math.isfinite(float(value))

    def ids(value):
        return type(value) is list and all(type(item) is str for item in value)

    def frames(value):
        return type(value) is list and len(value) == 2 and all(type(item) is int for item in value)

    def typed(row, label, strings=(), ints=(), bools=()):
        audit.ok(all(type(row[key]) is str for key in strings)
                 and all(type(row[key]) is int for key in ints)
                 and all(type(row[key]) is bool for key in bools), f"{label} types")

    def model_map(value, names, label):
        audit.ok(exact(value, names, label)
                 and all(item is None or number(item) for item in value.values()),
                 f"{label} value types")

    models, contrasts = set(MODELS), {"D_persistence", "D_donor_mean"}
    top = {"schema", "status", "phase", "explicit_go", "provenance", "execution",
           "source_fit_rows", "channel_rows", "record_rows", "animal_rows", "stratum_summaries"}
    if not exact(result, top, "result"):
        return
    typed(result, "result", strings=("schema", "status", "phase"), bools=("explicit_go",))
    audit.ok(result["status"] in {"SMOKE_COMPLETED", "FULL_COMPLETED"}
             and result["phase"] in {"smoke", "full"}, "result status/phase enums")
    arrays = ("source_fit_rows", "channel_rows", "record_rows", "animal_rows", "stratum_summaries")
    audit.ok(all(type(result[name]) is list for name in arrays), "result array types")

    p = result["provenance"]
    pkeys = {"protocol_path", "protocol_sha256", "source_manifest_path", "source_manifest_sha256",
        "result_schema_path", "result_schema_sha256", "data_contract_path", "data_contract_sha256",
        "window_plan_path", "window_plan_sha256", "profile_path", "profile_sha256",
        "record_manifest_path", "record_manifest_sha256", "freeze_receipt_path", "freeze_receipt_sha256",
        "post_audit_bugfix_receipt_path", "post_audit_bugfix_receipt_sha256",
        "source_record_hashes", "source_input_record_ids", "requested_target_record_ids",
        "stored_Y_units", "lookahead_warning"}
    if exact(p, pkeys, "provenance"):
        typed(p, "provenance", strings=pkeys - {"source_record_hashes", "source_input_record_ids",
                                                  "requested_target_record_ids"})
        audit.ok(ids(p["source_input_record_ids"]) and ids(p["requested_target_record_ids"])
                 and type(p["source_record_hashes"]) is list, "provenance list types")
        hkeys = {"sample_id", "signal_path", "signal_sha256", "labels_path", "labels_sha256"}
        for i, item in enumerate(p["source_record_hashes"]):
            if exact(item, hkeys, f"source hashes[{i}]"):
                typed(item, f"source hashes[{i}]", strings=hkeys)

    e = result["execution"]
    ekeys = {"phase", "primary20_records_streamed", "input_record_ids_streamed",
        "requested_target_record_ids", "requested_target_animal_count", "source_pool_complete",
        "source_pool_semantics", "source_fit_row_count", "channel_row_count", "record_row_count",
        "animal_row_count", "stratum_summary_count"}
    if exact(e, ekeys, "execution"):
        typed(e, "execution", strings=("phase", "source_pool_semantics"),
              ints=ekeys - {"phase", "input_record_ids_streamed", "requested_target_record_ids",
                            "source_pool_complete", "source_pool_semantics"},
              bools=("source_pool_complete",))
        audit.ok(ids(e["input_record_ids_streamed"]) and ids(e["requested_target_record_ids"]),
                 "execution record-id list types")

    fit_status = {"fitted", "unsupported_source", "nonfinite_source_pair",
        "source_rank_or_x_variance_failure", "numerical_failure"}
    measure_status = {"ok", "missing_channel_label", "invalid_window",
        "insufficient_finite_frames", "numerical_failure"}
    channel_status = {"scored", "missing_channel_label", "invalid_window",
        "insufficient_finite_frames", "no_common_model_support", "numerical_failure"}
    row_specs = (
        ("source_fit_rows", {"key", "target_animal", "target_anesthesia", "channel", "lag_cycles",
         "heldout_record_ids_across_AN", "status", "source_animals", "source_records",
         "n_source_animals", "n_source_records", "rank", "rcond", "singular_values",
         "weighted_x_variance", "slope", "intercept", "donor_weighted_mean"}, fit_status),
        ("channel_rows", {"record_id", "animal", "anesthesia", "channel", "lag_cycles",
         "source_fit_key", "calibration_frames", "late_frames", "calibration_n_valid", "late_n_valid",
         "calibration_mean", "late_mean", "fit_status", "status", "common_support",
         "predictions", "losses", "contrasts"}, channel_status),
        ("record_rows", {"record_id", "animal", "anesthesia", "lag_cycles", "calibration_frames",
         "late_frames", "common_channels", "n_common_channels", "status", "losses", "contrasts"},
         {"scored", "undefined_no_common_channel", "numerical_failure"}),
        ("animal_rows", {"animal", "anesthesia", "lag_cycles", "expected_record_ids",
         "requested_record_ids", "scored_record_ids", "missing_record_ids", "unsupported_record_ids",
         "status", "losses", "contrasts"},
         {"scored", "undefined_incomplete_repeats", "not_requested_smoke", "partial_target_unit",
          "numerical_failure"}),
    )
    for name, keys, statuses in row_specs:
        for i, row in enumerate(result[name]):
            if exact(row, keys, f"{name}[{i}]"):
                audit.ok(row["status"] in statuses, f"{name}[{i}].status enum")

    fit_keys, donor_keys = row_specs[0][1], {"animal", "record_ids", "status", "total_fit_weight", "failures"}
    fail_keys = {"record_id", "reason"}
    pair_keys = {"record_id", "animal", "included", "status", "calibration_frames",
        "late_frames", "calibration_n_valid", "late_n_valid", "x", "y", "weight"}
    for i, row in enumerate(result["source_fit_rows"]):
        label = f"source_fit_rows[{i}]"
        if not exact(row, fit_keys, label):
            continue
        typed(row, label, strings=("key", "target_animal", "channel"),
              ints=("target_anesthesia", "lag_cycles", "n_source_animals", "n_source_records", "rank"))
        audit.ok(ids(row["heldout_record_ids_across_AN"])
                 and type(row["source_animals"]) is list and type(row["source_records"]) is list
                 and type(row["singular_values"]) is list and all(number(value) for value in row["singular_values"]),
                 f"{label} list types")
        for donor in row["source_animals"]:
            if exact(donor, donor_keys, f"{label}.source_animal"):
                typed(donor, f"{label}.source_animal", strings=("animal",))
                audit.ok(ids(donor["record_ids"])
                         and donor["status"] in {"included", "excluded_incomplete_repeats"}
                         and (donor["total_fit_weight"] is None or number(donor["total_fit_weight"]))
                         and type(donor["failures"]) is list, f"{label}.source_animal types/status")
                for failure in donor["failures"]:
                    if exact(failure, fail_keys, f"{label}.failure"):
                        typed(failure, f"{label}.failure", strings=("record_id", "reason"))
                        audit.ok(failure["reason"] in measure_status - {"ok"}, f"{label}.failure status")
        for pair in row["source_records"]:
            if exact(pair, pair_keys, f"{label}.source_record"):
                typed(pair, f"{label}.source_record", strings=("record_id", "animal"),
                      ints=("calibration_n_valid", "late_n_valid"), bools=("included",))
                audit.ok(pair["status"] in measure_status and frames(pair["calibration_frames"])
                         and frames(pair["late_frames"]), f"{label}.source_record status/frames")

    for i, row in enumerate(result["channel_rows"]):
        label = f"channel_rows[{i}]"
        if not exact(row, row_specs[1][1], label):
            continue
        typed(row, label, strings=("record_id", "animal", "channel", "source_fit_key"),
              ints=("anesthesia", "lag_cycles", "calibration_n_valid", "late_n_valid"),
              bools=("common_support",))
        audit.ok(row["fit_status"] in fit_status and frames(row["calibration_frames"])
                 and frames(row["late_frames"]), f"{label} fit/frames")
        for key, names in (("predictions", models), ("losses", models), ("contrasts", contrasts)):
            model_map(row[key], names, f"{label}.{key}")

    for i, row in enumerate(result["record_rows"]):
        label = f"record_rows[{i}]"
        if not exact(row, row_specs[2][1], label):
            continue
        typed(row, label, strings=("record_id", "animal"),
              ints=("anesthesia", "lag_cycles", "n_common_channels"))
        audit.ok(type(row["common_channels"]) is list and all(x in LABELS for x in row["common_channels"])
                 and frames(row["calibration_frames"]) and frames(row["late_frames"]), f"{label} lists/frames")
        model_map(row["losses"], models, f"{label}.losses")
        model_map(row["contrasts"], contrasts, f"{label}.contrasts")

    animal_status = row_specs[3][2]
    for i, row in enumerate(result["animal_rows"]):
        label = f"animal_rows[{i}]"
        if not exact(row, row_specs[3][1], label):
            continue
        typed(row, label, strings=("animal",), ints=("anesthesia", "lag_cycles"))
        audit.ok(all(ids(row[key]) for key in ("expected_record_ids", "requested_record_ids",
                     "scored_record_ids", "missing_record_ids", "unsupported_record_ids"))
                 and row["status"] in animal_status, f"{label} lists/status")
        model_map(row["losses"], models, f"{label}.losses")
        model_map(row["contrasts"], contrasts, f"{label}.contrasts")

    summary_keys = {"anesthesia", "lag", "eligible_animal_ids", "eligible_n", "defined_n",
        "undefined_status_counts", "contrasts", "animal_losses"}
    summary_value_keys = {"animal_values", "defined_n", "median", "range", "positive", "negative", "zero"}
    for i, row in enumerate(result["stratum_summaries"]):
        label = f"stratum_summaries[{i}]"
        if not exact(row, summary_keys, label):
            continue
        typed(row, label, ints=("anesthesia", "lag", "eligible_n", "defined_n"))
        audit.ok(ids(row["eligible_animal_ids"]) and isinstance(row["undefined_status_counts"], dict)
                 and all(type(value) is int and value >= 0 for value in row["undefined_status_counts"].values())
                 and exact(row["contrasts"], contrasts, f"{label}.contrasts")
                 and isinstance(row["animal_losses"], dict), f"{label} summary types")
        for name, value in row["contrasts"].items():
            vlabel = f"{label}.contrasts.{name}"
            if exact(value, summary_value_keys, vlabel):
                audit.ok(isinstance(value["animal_values"], dict)
                         and all(type(animal) is str and number(amount)
                                 for animal, amount in value["animal_values"].items())
                         and all(type(value[key]) is int for key in ("defined_n", "positive", "negative", "zero"))
                         and (value["median"] is None or number(value["median"]))
                         and (value["range"] is None or
                              (type(value["range"]) is list and len(value["range"]) == 2
                              and all(number(item) for item in value["range"]))),
                         f"{vlabel} value types")
        for animal, losses in row["animal_losses"].items():
            model_map(losses, models, f"{label}.animal_losses.{animal}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    result_path = parser.parse_args().results.resolve()
    result = json.loads(result_path.read_text())
    if result.get("explicit_go") is not True:
        raise SystemExit("refusing to read Y without explicit_go=true")
    phase = result.get("phase")
    if phase not in ("smoke", "full"):
        raise SystemExit(f"unsupported phase: {phase!r}")

    repo = Path(__file__).resolve().parents[3]
    contract_path = repo / "experiments/toyoshima_observable_state/data_contract/contract.json"
    protocol_path = repo / "experiments/toyoshima_observable_state/protocol.json"
    source_manifest_path = repo / "experiments/toyoshima_observable_state/source_manifest.json"
    plan_path = repo / "experiments/toyoshima_state_recency_design/window_plan.json"
    profile_path = repo / "configs/data/c_elegans_salt.json"
    schema_path = repo / "experiments/toyoshima_observable_state/result_schema.json"
    contract = json.loads(contract_path.read_text())
    plan = json.loads(plan_path.read_text())
    provenance = result["provenance"]
    execution = result["execution"]
    audit = Audit()
    validate_output_shape(result, audit)
    fixed_paths = (
        ("protocol_path", "protocol_sha256", "experiments/toyoshima_observable_state/protocol.json"),
        ("source_manifest_path", "source_manifest_sha256", "experiments/toyoshima_observable_state/source_manifest.json"),
        ("result_schema_path", "result_schema_sha256", "experiments/toyoshima_observable_state/result_schema.json"),
        ("data_contract_path", "data_contract_sha256", "experiments/toyoshima_observable_state/data_contract/contract.json"),
        ("window_plan_path", "window_plan_sha256", "experiments/toyoshima_state_recency_design/window_plan.json"),
        ("profile_path", "profile_sha256", "configs/data/c_elegans_salt.json"),
        ("record_manifest_path", "record_manifest_sha256", "../data_ladder/c_elegans_salt/manifest.csv"),
        ("post_audit_bugfix_receipt_path", "post_audit_bugfix_receipt_sha256",
         "experiments/toyoshima_observable_state/post_audit_bugfix_receipt.json"),
    )
    for path_field, hash_field, expected_path in fixed_paths:
        observed_path = provenance.get(path_field)
        audit.ok(observed_path == expected_path, f"provenance.{path_field}")
        if observed_path is not None:
            source_path = repo / observed_path
            audit.ok(source_path.is_file() and provenance.get(hash_field) == sha(source_path),
                     f"provenance.{hash_field}")
        else:
            audit.ok(False, f"provenance.{hash_field}: missing path")
    receipt_relative = provenance.get("freeze_receipt_path")
    audit.ok(isinstance(receipt_relative, str), "provenance.freeze_receipt_path")
    if isinstance(receipt_relative, str):
        receipt_path = repo / receipt_relative
        audit.ok(receipt_path.is_file()
                 and provenance.get("freeze_receipt_sha256") == sha(receipt_path),
                 "provenance.freeze_receipt_sha256")
    else:
        audit.ok(False, "provenance.freeze_receipt_sha256: missing path")

    primary = [str(x) for x in contract["cohort"]["sample_ids"]]
    requested = [str(x) for x in execution["requested_target_record_ids"]]
    expected_requested = ["9", "1", "23", "24"] if phase == "smoke" else primary
    audit.ok(requested == expected_requested, "requested target record membership/order")
    audit.ok([str(x) for x in provenance["source_input_record_ids"]] == primary,
             "full primary20 source input membership")
    audit.ok([str(x) for x in execution["input_record_ids_streamed"]] == primary,
             "full primary20 streamed membership")
    audit.ok(execution["source_pool_complete"] is True, "complete source pool")
    audit.ok(execution["phase"] == phase, "execution phase")
    audit.ok(result["status"] == ("SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED"),
             "result phase status")

    profile = json.loads(profile_path.read_text())
    root = Path(profile["root"])
    if not root.is_absolute():
        root = profile_path.parent / root
    root = root.resolve()
    hash_rows = keyed(provenance["source_record_hashes"],
                      lambda row: str(row["sample_id"]), audit, "source_record_hashes")
    audit.ok(set(hash_rows) == set(primary), "source fingerprint record membership")
    for sid in primary:
        entry = hash_rows.get(sid)
        if entry is None:
            continue
        signal_path = repo / entry["signal_path"]
        labels_path = repo / entry["labels_path"]
        audit.ok(signal_path.resolve() == (root / "calcium" / f"{sid}.npy").resolve(),
                 f"{sid}: signal source identity")
        audit.ok(labels_path.resolve() == (root / "calcium_ids" / f"{sid}.txt").resolve(),
                 f"{sid}: label source identity")
        audit.ok(entry["signal_sha256"] == sha(signal_path), f"{sid}: signal source hash")
        audit.ok(entry["labels_sha256"] == sha(labels_path), f"{sid}: label source hash")

    with (root / "manifest.csv").open(newline="") as stream:
        manifest = {r["sample_id"]: r for r in csv.DictReader(stream)}
    plan_rows = {r["sample_id"]: r for r in plan["records"] if r["sample_id"] in primary}
    meta = {sid: (str(manifest[sid]["animal"]), int(manifest[sid]["anesthesia"])) for sid in primary}
    records_an, records_animal = defaultdict(list), defaultdict(list)
    for sid in primary:
        records_an[meta[sid][1]].append(sid)
        records_animal[meta[sid][0]].append(sid)
    for values in (*records_an.values(), *records_animal.values()):
        values.sort(key=int)

    fit_units = sorted(set(meta.values()) if phase == "full"
                       else {meta[sid] for sid in requested},
                       key=lambda unit: (int(unit[0]), unit[1]))
    expected_execution_counts = {
        "primary20_records_streamed": len(primary),
        "requested_target_animal_count": len({meta[sid][0] for sid in requested}),
        "source_fit_row_count": len(fit_units) * len(LABELS) * len(LAGS),
        "channel_row_count": len(requested) * len(LABELS) * len(LAGS),
        "record_row_count": len(requested) * len(LAGS),
        "animal_row_count": len({(animal, an) for animal, an in meta.values()}) * len(LAGS),
        "stratum_summary_count": 2 * len(LAGS),
    }
    for field, expected in expected_execution_counts.items():
        audit.ok(execution.get(field) == expected, f"execution.{field}")

    # Re-extract each fixed half-open window from current, hashed processed Y.
    measured = {}
    for sid in primary:
        labels = (root / "calcium_ids" / f"{sid}.txt").read_text().splitlines()
        y = np.load(root / "calcium" / f"{sid}.npy", mmap_mode="r", allow_pickle=False)
        if (y.dtype != np.dtype("float32") or y.ndim != 2 or y.nbytes > 1_000_000_000
                or y.shape != (len(labels), 6000)):
            raise SystemExit(f"invalid existing array {sid}: {y.dtype} {y.shape} / {len(labels)} labels")
        audit.ok(len(labels) == len(set(labels)), f"{sid}: unique literal labels")
        counts = Counter(labels)
        row_of = {name: i for i, name in enumerate(labels) if counts[name] == 1}
        late = {cell["arm_id"]: cell for cell in plan_rows[sid]["cells"]
                if cell["anchor_id"] == "late" and cell["arm_id"] in ("ell1", "ell5")}
        target = late["ell1"]["assessment_frames"]
        for neuron in LABELS:
            for lag in LAGS:
                cal = late[f"ell{lag}"]["calibration_frames"]
                key = (sid, neuron, lag)
                if counts[neuron] == 0:
                    measured[key] = {"status": "missing_channel_label", "calibration_frames": cal,
                        "target_frames": target, "n_calibration": 0, "n_target": 0, "x": None, "y": None}
                elif counts[neuron] > 1:
                    measured[key] = {"status": "duplicate_channel_label", "calibration_frames": cal,
                        "target_frames": target, "n_calibration": 0, "n_target": 0, "x": None, "y": None}
                else:
                    c_status, n_c, x = mean_window(y[row_of[neuron], :], cal)
                    t_status, n_t, value = mean_window(y[row_of[neuron], :], target)
                    status = c_status if c_status != "ok" else t_status
                    measured[key] = {"status": status, "calibration_frames": cal,
                        "target_frames": target, "n_calibration": n_c, "n_target": n_t,
                        "x": x, "y": value}
        del y

    expected_fits, expected_source_animals, expected_source_records = {}, {}, {}
    for target_animal, an in fit_units:
        source_groups = defaultdict(list)
        for sid in records_an[an]:
            if meta[sid][0] != target_animal:
                source_groups[meta[sid][0]].append(sid)
        for neuron in LABELS:
            for lag in LAGS:
                animals, pairs, records = [], [], []
                for animal in sorted(source_groups, key=int):
                    repeats = sorted(source_groups[animal], key=int)
                    entries = [measured[(sid, neuron, lag)] for sid in repeats]
                    failures = [{"record_id": sid, "reason": entry["status"]}
                                for sid, entry in zip(repeats, entries) if entry["status"] != "ok"]
                    included = not failures
                    animals.append({"animal": animal, "record_ids": repeats,
                        "status": "included" if included else "excluded_incomplete_repeats",
                        "total_fit_weight": None, "failures": failures})
                    if included:
                        for sid, entry in zip(repeats, entries):
                            pairs.append({"sample_id": sid, "animal": animal,
                                          "x": entry["x"], "y": entry["y"]})
                fit = fit_cov_var(pairs)
                donor_count = fit["n_source_animals"]
                pair_counts = Counter(pair["animal"] for pair in pairs)
                pair_weights = {(pair["sample_id"], pair["animal"]):
                                1.0 / (donor_count * pair_counts[pair["animal"]])
                                for pair in pairs} if donor_count else {}
                for group in animals:
                    group["total_fit_weight"] = (1.0 / donor_count
                                                 if group["status"] == "included" and donor_count else None)
                    for sid in group["record_ids"]:
                        entry = measured[(sid, neuron, lag)]
                        records.append({
                            "record_id": sid, "animal": group["animal"],
                            "included": group["status"] == "included", "status": entry["status"],
                            "calibration_frames": entry["calibration_frames"],
                            "late_frames": entry["target_frames"],
                            "calibration_n_valid": entry["n_calibration"],
                            "late_n_valid": entry["n_target"],
                            "x": entry["x"], "y": entry["y"],
                            "weight": pair_weights.get((sid, group["animal"])),
                        })
                key = (target_animal, an, neuron, lag)
                expected_fits[key] = fit
                expected_source_animals[key] = animals
                expected_source_records[key] = records

    fits = keyed(result["source_fit_rows"],
        lambda row: (row["target_animal"], int(row["target_anesthesia"]),
                     row["channel"], int(row["lag_cycles"])), audit, "source_fit_rows")
    audit.ok(len(fits) == len(expected_fits), "source_fit_rows count")
    for key, want in expected_fits.items():
        got = fits.get(key)
        if got is None:
            audit.ok(False, f"missing source-fit row {key}")
            continue
        target_animal, an, neuron, lag = key
        audit.ok(got["key"] == f"animal{target_animal}|AN{an}|{neuron}|lag{lag}",
                 f"{key}: source-fit key")
        audit.ok(got["heldout_record_ids_across_AN"] == records_animal[target_animal],
                 f"{key}: held-out records across AN")
        for field in ("status", "rank", "n_source_animals", "n_source_records"):
            audit.ok(got[field] == want[field], f"{key}.{field}")
        for field in ("rcond", "weighted_x_variance", "slope", "intercept", "donor_weighted_mean"):
            audit.num(got[field], want[field], f"{key}.{field}")
        audit.ok(len(got["singular_values"]) == len(want["singular_values"]),
                 f"{key}.singular_values length")
        for index, value in enumerate(want["singular_values"]):
            audit.num(got["singular_values"][index], value, f"{key}.singular_values[{index}]")
        actual_animals, wanted_animals = got["source_animals"], expected_source_animals[key]
        audit.ok(len(actual_animals) == len(wanted_animals), f"{key}.source_animals membership count")
        for actual, expected in zip(actual_animals, wanted_animals):
            audit.ok(actual["animal"] == expected["animal"]
                     and actual["record_ids"] == expected["record_ids"]
                     and actual["status"] == expected["status"]
                     and actual["failures"] == expected["failures"],
                     f"{key}.source animal support/failures")
            audit.num(actual["total_fit_weight"], expected["total_fit_weight"],
                      f"{key}.source animal weight")
        actual_records, wanted_records = got["source_records"], expected_source_records[key]
        audit.ok(len(actual_records) == len(wanted_records), f"{key}.source_records membership count")
        for actual, expected in zip(actual_records, wanted_records):
            compare_source_pair(audit, actual, expected, f"{key}.source {expected['record_id']}")
        normalized_by_animal = defaultdict(list)
        for row in actual_records:
            if row["weight"] is not None:
                normalized_by_animal[row["animal"]].append(float(row["weight"]))
        normalized_total = math.fsum(value for values in normalized_by_animal.values() for value in values)
        donor_count = want["n_source_animals"]
        audit.num(normalized_total, 1.0 if donor_count else 0.0, f"{key}.normalized source-weight sum")
        for group in wanted_animals:
            animal_weight = math.fsum(normalized_by_animal[group["animal"]])
            expected_weight = (1.0 / donor_count if group["status"] == "included" and donor_count else 0.0)
            audit.num(animal_weight, expected_weight, f"{key}.effective animal weight {group['animal']}")

    channel_want, record_want = {}, {}
    for sid in requested:
        animal, an = meta[sid]
        for lag in LAGS:
            supported = []
            for neuron in LABELS:
                measured_row = measured[(sid, neuron, lag)]
                fit = expected_fits[(animal, an, neuron, lag)]
                if measured_row["status"] == "ok":
                    predictions = {
                        "persistence": measured_row["x"],
                        "affine_window_mean": fit["slope"] * measured_row["x"] + fit["intercept"]
                            if fit["status"] == "fitted" else None,
                        "donor_weighted_mean": fit["donor_weighted_mean"],
                    }
                else:
                    predictions = {name: None for name in MODELS}
                common = measured_row["status"] == "ok" and all(
                    value is not None and math.isfinite(value) for value in predictions.values())
                losses = ({name: (measured_row["y"] - predictions[name]) ** 2 for name in MODELS}
                          if common else {name: None for name in MODELS})
                contrasts = ({"D_persistence": losses["persistence"] - losses["affine_window_mean"],
                              "D_donor_mean": losses["donor_weighted_mean"] - losses["affine_window_mean"]}
                             if common else {"D_persistence": None, "D_donor_mean": None})
                if measured_row["status"] != "ok":
                    status = measured_row["status"]
                elif common:
                    status = "scored"
                elif fit["status"] != "fitted" or fit["donor_weighted_mean"] is None:
                    status = "no_common_model_support"
                else:
                    status = "numerical_failure"
                key = (sid, neuron, lag)
                channel_want[key] = {**measured_row, "predictions": predictions, "losses": losses,
                    "contrasts": contrasts, "common_support": common,
                    "fit_status": fit["status"], "status": status}
                if common:
                    supported.append((neuron, losses))
            if supported:
                losses = {name: math.fsum(value[name] for _, value in supported) / len(supported)
                          for name in MODELS}
                status, channels = "scored", sorted(neuron for neuron, _ in supported)
            else:
                losses = {name: None for name in MODELS}
                status, channels = "undefined_no_common_channel", []
            contrasts = ({"D_persistence": losses["persistence"] - losses["affine_window_mean"],
                          "D_donor_mean": losses["donor_weighted_mean"] - losses["affine_window_mean"]}
                         if supported else {"D_persistence": None, "D_donor_mean": None})
            late_frames = next(cell["assessment_frames"] for cell in plan_rows[sid]["cells"]
                               if cell["anchor_id"] == "late" and cell["arm_id"] == "ell1")
            calibration_frames = next(cell["calibration_frames"] for cell in plan_rows[sid]["cells"]
                                      if cell["anchor_id"] == "late" and cell["arm_id"] == f"ell{lag}")
            record_want[(sid, lag)] = {"status": status, "channels": channels,
                "n_channels": len(channels), "losses": losses, "contrasts": contrasts,
                "calibration_frames": calibration_frames, "late_frames": late_frames}

    channels = keyed(result["channel_rows"],
        lambda row: (row["record_id"], row["channel"], int(row["lag_cycles"])), audit, "channel_rows")
    audit.ok(len(channels) == len(requested) * len(LABELS) * len(LAGS), "channel_rows count")
    for key, want in channel_want.items():
        got = channels.get(key)
        if got is None:
            audit.ok(False, f"missing channel row {key}")
            continue
        animal, an = meta[key[0]]
        expected_fields = {
            "animal": animal, "anesthesia": an, "lag_cycles": key[2],
            "calibration_frames": want["calibration_frames"], "late_frames": want["target_frames"],
            "calibration_n_valid": want["n_calibration"], "late_n_valid": want["n_target"],
            "fit_status": want["fit_status"], "common_support": want["common_support"],
            "status": want["status"],
            "source_fit_key": f"animal{animal}|AN{an}|{key[1]}|lag{key[2]}",
        }
        for field, expected in expected_fields.items():
            audit.ok(got[field] == expected, f"channel {key}.{field}")
        audit.num(got["calibration_mean"], want["x"], f"channel {key}.calibration_mean")
        audit.num(got["late_mean"], want["y"], f"channel {key}.late_mean")
        for field in ("predictions", "losses", "contrasts"):
            for name, value in want[field].items():
                audit.num(got[field][name], value, f"channel {key}.{field}.{name}")

    records = keyed(result["record_rows"],
        lambda row: (row["record_id"], int(row["lag_cycles"])), audit, "record_rows")
    audit.ok(len(records) == len(requested) * len(LAGS), "record_rows count")
    for key, want in record_want.items():
        got = records.get(key)
        if got is None:
            audit.ok(False, f"missing record row {key}")
            continue
        animal, an = meta[key[0]]
        expected_fields = {
            "animal": animal, "anesthesia": an, "lag_cycles": key[1],
            "calibration_frames": want["calibration_frames"], "late_frames": want["late_frames"],
            "common_channels": want["channels"], "n_common_channels": want["n_channels"],
            "status": want["status"],
        }
        for field, expected in expected_fields.items():
            audit.ok(got[field] == expected, f"record {key}.{field}")
        for field in ("losses", "contrasts"):
            for name, value in want[field].items():
                audit.num(got[field][name], value, f"record {key}.{field}.{name}")

    expected_units = defaultdict(list)
    for sid in primary:
        expected_units[meta[sid]].append(sid)
    animal_want = {}
    for (animal, an), repeats in expected_units.items():
        repeats.sort(key=int)
        requested_repeats = [sid for sid in repeats if sid in requested]
        for lag in LAGS:
            per_record = [record_want[(sid, lag)] for sid in requested_repeats]
            if not requested_repeats:
                status, unsupported = "not_requested_smoke", []
            elif requested_repeats != repeats:
                status = "partial_target_unit"
                unsupported = [sid for sid in repeats if sid not in requested_repeats]
            elif any(row["status"] != "scored" for row in per_record):
                status = "undefined_incomplete_repeats"
                unsupported = [sid for sid, row in zip(requested_repeats, per_record)
                               if row["status"] != "scored"]
            else:
                status, unsupported = "scored", []
            if status == "scored":
                losses = {name: math.fsum(row["losses"][name] for row in per_record) / len(per_record)
                          for name in MODELS}
                contrasts = {"D_persistence": losses["persistence"] - losses["affine_window_mean"],
                             "D_donor_mean": losses["donor_weighted_mean"] - losses["affine_window_mean"]}
            else:
                losses = {name: None for name in MODELS}
                contrasts = {"D_persistence": None, "D_donor_mean": None}
            animal_want[(animal, an, lag)] = {
                "status": status, "expected_record_ids": repeats,
                "requested_record_ids": requested_repeats,
                "scored_record_ids": [sid for sid in requested_repeats
                                      if record_want[(sid, lag)]["status"] == "scored"],
                "missing_record_ids": [], "unsupported_record_ids": unsupported,
                "losses": losses, "contrasts": contrasts,
            }
    animals = keyed(result["animal_rows"],
        lambda row: (row["animal"], int(row["anesthesia"]), int(row["lag_cycles"])),
        audit, "animal_rows")
    audit.ok(len(animals) == 38, "animal_rows count")
    for key, want in animal_want.items():
        got = animals.get(key)
        if got is None:
            audit.ok(False, f"missing animal row {key}")
            continue
        for field in ("lag_cycles", "expected_record_ids", "requested_record_ids",
                      "scored_record_ids", "missing_record_ids", "unsupported_record_ids", "status"):
            expected = key[2] if field == "lag_cycles" else want[field]
            audit.ok(got[field] == expected, f"animal {key}.{field}")
        for field in ("losses", "contrasts"):
            for name, value in want[field].items():
                audit.num(got[field][name], value, f"animal {key}.{field}.{name}")

    summaries = keyed(result["stratum_summaries"],
        lambda row: (int(row["anesthesia"]), int(row["lag"])), audit, "stratum_summaries")
    audit.ok(len(summaries) == 4, "stratum_summaries count")
    for an in (0, 1):
        eligible = sorted({animal for animal, stratum in expected_units if stratum == an}, key=int)
        for lag in LAGS:
            key = (an, lag)
            got = summaries.get(key)
            if got is None:
                audit.ok(False, f"missing summary {key}")
                continue
            values = [animal_want[(animal, an, lag)] for animal in eligible]
            defined = [row for row in values if row["status"] == "scored"]
            undefined_counts = dict(Counter(row["status"] for row in values if row["status"] != "scored"))
            audit.ok(got["eligible_animal_ids"] == eligible and got["eligible_n"] == len(eligible)
                     and got["defined_n"] == len(defined)
                     and got["undefined_status_counts"] == dict(sorted(undefined_counts.items())),
                     f"summary {key}: denominator/statuses")
            expected_animal_losses = {animal: animal_want[(animal, an, lag)]["losses"]
                                      for animal in eligible
                                      if animal_want[(animal, an, lag)]["status"] == "scored"}
            actual_animal_losses = got["animal_losses"]
            audit.ok(actual_animal_losses.keys() == expected_animal_losses.keys(),
                     f"summary {key}: animal-loss membership")
            for animal, losses in expected_animal_losses.items():
                for model, value in losses.items():
                    audit.num(actual_animal_losses.get(animal, {}).get(model), value,
                              f"summary {key}.animal_losses.{animal}.{model}")
            for contrast in ("D_persistence", "D_donor_mean"):
                vals = {animal: animal_want[(animal, an, lag)]["contrasts"][contrast]
                        for animal in eligible if animal_want[(animal, an, lag)]["status"] == "scored"}
                numeric = list(vals.values())
                want = {"animal_values": vals, "defined_n": len(numeric),
                    "median": statistics.median(numeric) if numeric else None,
                    "range": [min(numeric), max(numeric)] if numeric else None,
                    "positive": sum(value > 0 for value in numeric),
                    "negative": sum(value < 0 for value in numeric),
                    "zero": sum(value == 0 for value in numeric)}
                actual = got["contrasts"][contrast]
                audit.ok(actual["animal_values"].keys() == want["animal_values"].keys(),
                         f"summary {key}.{contrast}: animals")
                for animal, value in vals.items():
                    audit.num(actual["animal_values"].get(animal), value,
                              f"summary {key}.{contrast}.{animal}")
                audit.ok(actual["defined_n"] == want["defined_n"]
                         and actual["positive"] == want["positive"]
                         and actual["negative"] == want["negative"]
                         and actual["zero"] == want["zero"],
                         f"summary {key}.{contrast}: counts")
                audit.num(actual["median"], want["median"], f"summary {key}.{contrast}.median")
                if want["range"] is None:
                    audit.ok(actual["range"] is None, f"summary {key}.{contrast}.range")
                else:
                    audit.num(actual["range"][0], want["range"][0], f"summary {key}.{contrast}.range[0]")
                    audit.num(actual["range"][1], want["range"][1], f"summary {key}.{contrast}.range[1]")

    report = {"status": "PASS" if not audit.errors else "FAIL", "phase": phase,
        "result_path": str(result_path.relative_to(repo)), "result_sha256": sha(result_path),
        "checks": audit.checks, "errors": audit.errors,
        "source_fit_rows": len(fits), "channel_rows": len(channels), "record_rows": len(records),
        "animal_rows": len(animals), "stratum_summaries": len(summaries),
        "source_fit_status_counts": dict(Counter(row["status"] for row in result["source_fit_rows"])),
        "channel_status_counts": dict(Counter(row["status"] for row in result["channel_rows"])),
        "record_status_counts": dict(Counter(row["status"] for row in result["record_rows"])),
        "animal_status_counts": dict(Counter(row["status"] for row in result["animal_rows"])),
        "reextracted_records": len(primary), "source_hash_records_verified": len(hash_rows),
        "provenance": {key: provenance.get(key) for key in (
            "freeze_receipt_path", "freeze_receipt_sha256", "protocol_sha256",
            "source_manifest_sha256", "result_schema_sha256", "data_contract_sha256",
            "window_plan_sha256", "profile_sha256", "record_manifest_sha256")},
        "tolerance": {"abs": ABS_TOL, "rel": REL_TOL},
        "fit_arithmetic": "math.fsum centered weighted covariance/variance; no producer helpers"}
    print(json.dumps(report, separators=(",", ":")))
    if audit.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
