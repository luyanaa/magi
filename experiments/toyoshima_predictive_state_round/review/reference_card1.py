#!/usr/bin/env python3
"""Independent Card 1 numerical reference. Does not import producer modules."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("experiments/toyoshima_predictive_state_round")
GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
MODELS = ("B1", "BH", "BQ")
CONT = {"B1": ("psi_C",), "BH": ("psi_C", "psi_H"), "BQ": ("psi_C", "psi_C_sq")}
SMOKE_UNITS = {
    "animal=1|AN=0|neuron=ASEL",
    "animal=1|AN=0|neuron=ASER",
    "animal=15|AN=0|neuron=BAGL",
    "animal=23|AN=0|neuron=ASER",
}
TOL = 1e-10


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def digest(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def frac(value):
    return Fraction(str(value))


def same(a, b, label, diffs):
    if a is None or b is None:
        if a is not b:
            raise AssertionError(f"numeric mismatch {label}: {a!r} != {b!r}")
        return
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise AssertionError(f"shape mismatch {label}: {aa.shape} != {bb.shape}")
    delta = np.abs(aa - bb)
    scale = np.maximum(np.maximum(np.abs(aa), np.abs(bb)), 1e-15)
    row = diffs.setdefault(label, {"n": 0, "max_abs": 0.0, "max_rel": 0.0})
    row["n"] += int(delta.size)
    if delta.size:
        row["max_abs"] = max(row["max_abs"], float(np.max(delta)))
        row["max_rel"] = max(row["max_rel"], float(np.max(delta / scale)))
        if float(np.max(delta)) > TOL:
            raise AssertionError(f"numeric mismatch {label}: max abs {float(np.max(delta))}")


def exact(actual, expected, label, counts):
    if actual != expected:
        raise AssertionError(f"exact mismatch {label}: {actual!r} != {expected!r}")
    counts[label] += 1


def source_weights(rows, donors, anesthesia, plan, anchors):
    donors = tuple(sorted(set(str(x) for x in donors), key=int))
    if not donors:
        return tuple()
    expected = plan["cohort"]["expected_record_repeats_by_animal_an"]
    counts = Counter((str(r["animal"]), str(r["record_id"])) for r in rows)
    actual_by_donor = defaultdict(set)
    for r in rows:
        actual_by_donor[str(r["animal"])].add(str(r["record_id"]))
    out = []
    for row in rows:
        animal, record = str(row["animal"]), str(row["record_id"])
        expected_records = tuple(str(v) for v in expected[f"{animal}|{anesthesia}"])
        if actual_by_donor[animal] != set(expected_records):
            raise AssertionError(f"incomplete source records for animal {animal}, AN {anesthesia}")
        if counts[(animal, record)] != anchors[record]:
            raise AssertionError(f"incomplete source anchors for {animal}/{record}")
        out.append(Fraction(1, len(donors) * len(expected_records) * anchors[record]))
    return tuple(out)


def category_residual(values, signs, weights, categories):
    arr = np.asarray(values, dtype=np.float64).copy()
    one_dim = arr.ndim == 1
    if one_dim:
        arr = arr[:, None]
    result = arr.copy()
    signs = np.asarray(signs, dtype=np.int64)
    for category in categories:
        mask = signs == category
        mass = float(np.sum(weights[mask], dtype=np.float64))
        if mass <= 0.0:
            raise AssertionError(f"empty declared source category {category}")
        means = np.sum(weights[mask, None] * arr[mask], axis=0, dtype=np.float64) / mass
        result[mask] -= means
    return result[:, 0] if one_dim else result


def fit_partialled(model, rows, categories, exact_weights, lam):
    """Weighted category partialling, then QR/SVD ridge only on scaled continuous columns."""
    cats = tuple(sorted(int(v) for v in categories))
    signs = np.asarray([int(r["sign_C"]) for r in rows], dtype=np.int64)
    y = np.asarray([float(r["psi_F"]) for r in rows], dtype=np.float64)
    xcols = []
    names = []
    for name in CONT[model]:
        names.append(name)
        xcols.append(np.asarray([
            float(r["psi_C"]) ** 2 if name == "psi_C_sq" else float(r[name])
            for r in rows
        ], dtype=np.float64))
    x = np.column_stack(xcols) if xcols else np.empty((len(rows), 0), dtype=np.float64)
    w = np.asarray([float(v) for v in exact_weights], dtype=np.float64)
    norms = np.sqrt(np.sum(w[:, None] * x * x, axis=0, dtype=np.float64))
    scales = np.where(norms == 0.0, 1.0, norms)
    z = x / scales
    yr = category_residual(y, signs, w, cats)
    zr = category_residual(z, signs, w, cats)
    if z.shape[1]:
        design = np.vstack((np.sqrt(w)[:, None] * zr, math.sqrt(lam) * np.eye(z.shape[1])))
        response = np.r_[np.sqrt(w) * yr, np.zeros(z.shape[1], dtype=np.float64)]
        theta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    else:
        theta, rank = np.empty(0, dtype=np.float64), 0
    residual_y = y - z @ theta
    gamma = np.asarray([
        np.sum(w[signs == category] * residual_y[signs == category], dtype=np.float64)
        / np.sum(w[signs == category], dtype=np.float64)
        for category in cats
    ], dtype=np.float64)
    beta_scaled = np.r_[gamma, theta]
    beta_raw = np.r_[gamma, theta / scales]
    category_norms = np.asarray([
        math.sqrt(float(np.sum(w[signs == category], dtype=np.float64)))
        for category in cats
    ])
    all_names = tuple(f"onehot_s_C={v:+d}" for v in cats) + tuple(names)
    all_norms = np.r_[category_norms, norms]
    all_scales = np.r_[np.ones(len(cats)), scales]
    rank_total = len(cats) + int(rank)
    if rank_total != len(all_names) or not np.isfinite(beta_scaled).all():
        raise AssertionError(f"independent ridge fit not full rank: {model}, rank={rank_total}")
    return {
        "model": model, "lambda": float(lam), "categories": cats,
        "column_names": all_names, "column_norms": all_norms,
        "scale": all_scales, "beta_scaled": beta_scaled,
        "beta_raw": beta_raw,
        "zero_norm_columns": tuple(names[i] for i, n in enumerate(norms) if n == 0.0),
        "rank": rank_total,
    }


def predict(fit, episode):
    sign = int(episode["sign_C"])
    if sign not in fit["categories"]:
        return None, None, "unseen_source_category"
    cat = np.asarray([1.0 if sign == c else 0.0 for c in fit["categories"]])
    cont = []
    for name in CONT[fit["model"]]:
        cont.append(float(episode["psi_C"]) ** 2 if name == "psi_C_sq" else float(episode[name]))
    raw = np.r_[cat, np.asarray(cont, dtype=np.float64)]
    contributions = raw / fit["scale"] * fit["beta_scaled"]
    return float(np.sum(contributions, dtype=np.float64)), contributions, "supported"


def summary(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "negative": 0, "zero": 0, "positive": 0}
    return {
        "n": len(vals), "mean": sum(vals) / len(vals),
        "median": statistics.median(vals),
        "negative": sum(v < 0 for v in vals),
        "zero": sum(v == 0 for v in vals),
        "positive": sum(v > 0 for v in vals),
    }


def aggregate_diffs(diffs):
    prefixes = (
        ("cv animal loss", "inner_validation_loss"),
        ("cv mean", "inner_mean_loss"),
        ("selected lambda", "selected_lambda"),
        ("selected CV loss", "selected_cv_loss"),
        ("beta_scaled", "scaled_coefficients"),
        ("beta_raw", "raw_coefficients"),
        ("norms", "source_column_norms"),
        ("scales", "source_column_scales"),
        ("prediction", "target_predictions"),
        ("episode loss", "target_episode_losses"),
        ("target feature", "target_features"),
        ("target sign", "target_categories"),
        ("unit loss", "target_unit_losses"),
        ("unit delta", "target_unit_deltas"),
        ("BH episode contribution", "episode_contributions"),
        ("unit BH contribution", "unit_contributions"),
        ("animal aggregate", "animal_aggregates"),
        ("summary", "animal_summary"),
        ("old comparator loss", "old_comparator_losses"),
        ("B0 source limit", "B0_source_limit"),
    )
    compact = {}
    for label, value in diffs.items():
        group = next((name for prefix, name in prefixes if label.startswith(prefix)), "other")
        target = compact.setdefault(group, {"n": 0, "max_abs": 0.0, "max_rel": 0.0})
        target["n"] += value["n"]
        target["max_abs"] = max(target["max_abs"], value["max_abs"])
        target["max_rel"] = max(target["max_rel"], value["max_rel"])
    return compact


def synthetic_edge_checks():
    rows = [
        {"sign_C": -1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 1.0},
        {"sign_C": -1, "psi_C": 2.0, "psi_H": 0.0, "psi_F": 3.0},
        {"sign_C": +1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 4.0},
        {"sign_C": +1, "psi_C": 2.0, "psi_H": 0.0, "psi_F": 8.0},
    ]
    weights = [Fraction(1, 4)] * 4
    fit = fit_partialled("B1", rows, (-1, +1), weights, 0.5)
    expected_beta_scaled = 1.5 / math.sqrt(2.0)
    if not math.isclose(fit["beta_scaled"][2], expected_beta_scaled, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"source-scaled penalty coefficient mismatch: {fit['beta_scaled'][2]}")
    if not math.isclose(fit["beta_raw"][2], 0.75, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"raw coefficient mismatch under source-scaled penalty: {fit['beta_raw'][2]}")
    if fit["zero_norm_columns"]:
        raise AssertionError(f"unexpected zero-norm column in scaled-penalty example: {fit['zero_norm_columns']}")
    pred_minus, _, status_minus = predict(
        fit, {"sign_C": -1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 0.0}
    )
    pred_plus, _, status_plus = predict(
        fit, {"sign_C": +1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 0.0}
    )
    pred_unknown, _, status_unknown = predict(
        fit, {"sign_C": 0, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 0.0}
    )
    expected_predictions = (1.25, 5.25)
    if (status_minus, status_plus) != ("supported", "supported"):
        raise AssertionError("observed training categories were not supported")
    if not np.allclose((pred_minus, pred_plus), expected_predictions, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"unpenalized category fit mismatch: {(pred_minus, pred_plus)}")
    if (pred_unknown, status_unknown) != (None, "unseen_source_category"):
        raise AssertionError(f"unknown category did not produce unsupported status: {(pred_unknown, status_unknown)}")
    zero_rows = [
        {"sign_C": -1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 1.0},
        {"sign_C": -1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 3.0},
        {"sign_C": +1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 4.0},
        {"sign_C": +1, "psi_C": 0.0, "psi_H": 0.0, "psi_F": 8.0},
    ]
    zero_fit = fit_partialled("BH", zero_rows, (-1, +1), weights, 0.5)
    if zero_fit["zero_norm_columns"] != ("psi_C", "psi_H"):
        raise AssertionError(f"all-zero feature columns mishandled: {zero_fit['zero_norm_columns']}")
    if tuple(zero_fit["scale"][-2:]) != (1.0, 1.0) or not np.all(zero_fit["beta_scaled"][-2:] == 0.0):
        raise AssertionError("exact-zero feature columns must have unit scale and zero coefficient")
    return {
        "source_scaled_ridge_lambda": 0.5,
        "source_scaled_theta": float(fit["beta_scaled"][2]),
        "raw_beta": float(fit["beta_raw"][2]),
        "source_norm": float(fit["column_norms"][2]),
        "unpenalized_category_predictions": [pred_minus, pred_plus],
        "unknown_category": status_unknown,
        "zero_norm_columns": list(zero_fit["zero_norm_columns"]),
        "zero_norm_scales": list(zero_fit["scale"][-2:]),
        "zero_norm_coefficients": list(zero_fit["beta_scaled"][-2:]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    rel = lambda name: f"experiments/toyoshima_predictive_state_round/{name}"
    protocol = load(rel("protocol.json"))
    receipt = load(rel("card1_receipt.json"))
    output = load(rel("card1_results.json"))
    state = load("experiments/toyoshima_state_sufficiency/results.json")
    history = load("experiments/toyoshima_history_ablation/results.json")
    quadratic = load("experiments/toyoshima_current_quadratic/results.json")
    plan = load("experiments/toyoshima_state_sufficiency/source_plan.json")
    diffs, exact_counts = {}, Counter()
    hashes = {name: digest(entry["path"]) for name, entry in protocol["pinned_inputs"].items()}
    for name, entry in protocol["pinned_inputs"].items():
        exact(hashes[name], entry["sha256"], f"pin:{name}", exact_counts)
    protocol_hash = digest(rel("protocol.json"))
    exact(protocol_hash, receipt["protocol_sha256"], "receipt protocol hash", exact_counts)
    exact(protocol_hash, output["protocol_sha256"], "result protocol hash", exact_counts)
    output_hash = digest(rel("card1_results.json"))
    exact(output_hash, receipt["output_sha256"], "receipt output hash", exact_counts)
    exact(receipt["phase"], "full", "full receipt phase", exact_counts)
    exact(receipt["status"], "success", "full receipt status", exact_counts)

    blocks = {str(r["block_id"]): r for r in state["block_rows"]}
    episodes = {}
    for row in state["episode_rows"]:
        vals = {}
        valid = True
        for name in ("C", "H", "F"):
            block = blocks.get(str(row["block_refs"][name]))
            if block is None or block.get("status") != "supported" or block.get("psi") is None:
                valid = False
                break
            vals[name] = block
        if valid:
            episodes[str(row["episode_id"])] = {
                "episode_id": str(row["episode_id"]), "animal": str(row["animal"]),
                "AN": int(row["AN"]), "neuron": str(row["neuron"]),
                "record_id": str(row["record_id"]), "anchor_index": int(row["anchor_index"]),
                "sign_C": int(vals["C"]["sign"]), "psi_C": float(vals["C"]["psi"]),
                "psi_H": float(vals["H"]["psi"]), "psi_F": float(vals["F"]["psi"]),
            }
    anchor_counts = {str(r["sample_id"]): int(r["anchor_count"]) for r in plan["records"]}
    expected_records = plan["cohort"]["expected_record_repeats_by_animal_an"]
    unit_state = {str(r["target_unit_id"]): r for r in state["unit_rows"]}
    unit_history = {str(r["target_unit_id"]): r for r in history["unit_rows"]}
    unit_q = {str(r["target_unit_id"]): r for r in quadratic["unit_rows"]}
    out_units = {str(r["target_unit_id"]): r for r in output["unit_rows"]}
    out_folds = {str(r["target_unit_id"]): r for r in output["folds"]}
    old_folds = {str(r["target_unit_id"]): r for r in state["source_fold_rows"]}
    folds = list(output["folds"])
    if args.phase == "smoke":
        missing_smoke = SMOKE_UNITS - set(out_folds)
        if missing_smoke:
            raise AssertionError(f"review smoke units missing: {sorted(missing_smoke)}")
        folds = [out_folds[key] for key in sorted(SMOKE_UNITS)]

    counts = Counter()
    cv_lambda_counts = Counter()
    unsupported_cv_predictions = 0
    fold_unit_values = {}
    animal_unit_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    target_losses_by_unit = {}
    contribution_by_unit = {}
    scored_units = unsupported_units = 0
    for fold in folds:
        uid = str(fold["target_unit_id"])
        old_fold = old_folds[uid]
        old_unit = unit_state[uid]
        new_unit = out_units[uid]
        donors = tuple(sorted((str(v) for v in old_fold["eligible_donor_animals"]), key=int))
        rows_out = fold["source_rows"]
        old_rows = old_fold["source_episode_weights"]
        exact(len(rows_out), len(old_rows), f"source row count {uid}", exact_counts)
        for a, b in zip(rows_out, old_rows):
            for key in ("episode_id", "animal", "record_id", "anchor_index", "weight_exact"):
                exact(a[key], b[key], f"source row {uid} {key}", exact_counts)
        exact(tuple(str(v) for v in fold["donors"]), donors, f"donor set {uid}", exact_counts)
        exact(fold["old_status"], old_unit["status"], f"old status {uid}", exact_counts)
        exact(new_unit["old_status"], fold["old_status"], f"copied old support status {uid}", exact_counts)
        source_rows = [dict(episodes[str(r["episode_id"])], animal=str(r["animal"]), record_id=str(r["record_id"])) for r in rows_out]
        weights = source_weights(rows_out, donors, int(fold["AN"]), plan, anchor_counts)
        for got, row in zip(weights, rows_out):
            exact(str(got), str(frac(row["weight_exact"])), f"source Fraction {uid}", exact_counts)
        exact(sum(weights, Fraction(0)), Fraction(1), f"source weight sum {uid}", exact_counts)
        categories = tuple(sorted({int(r["sign_C"]) for r in source_rows}))
        exact(tuple(int(v) for v in fold["categories"]), categories, f"outer category set {uid}", exact_counts)
        counts["source_rows"] += len(source_rows)
        counts["source_weight_checks"] += len(weights)
        counts["outer_folds"] += 1

        # Independent B1-only leave-one-source-animal-out tuning.
        per_animal = {v: {} for v in donors}
        for validation in donors:
            training_donors = tuple(v for v in donors if v != validation)
            train_rows = [r for r in source_rows if r["animal"] in training_donors]
            train_meta = [r for r in rows_out if str(r["animal"]) in training_donors]
            val_rows = [r for r in source_rows if r["animal"] == validation]
            val_meta = [r for r in rows_out if str(r["animal"]) == validation]
            train_w = source_weights(train_meta, training_donors, int(fold["AN"]), plan, anchor_counts)
            val_expected = tuple(str(v) for v in expected_records[f"{validation}|{int(fold['AN'])}"])
            if {r["record_id"] for r in val_rows} != set(val_expected):
                raise AssertionError(f"validation donor missing expected records: {uid}/{validation}")
            val_w = tuple(Fraction(1, len(val_expected) * anchor_counts[r["record_id"]]) for r in val_meta)
            exact(sum(val_w, Fraction(0)), Fraction(1), f"inner validation weight sum {uid}/{validation}", exact_counts)
            inner_categories = tuple(sorted({int(r["sign_C"]) for r in train_rows}))
            counts["inner_animal_splits"] += 1
            for lam in GRID:
                fit = fit_partialled("B1", train_rows, inner_categories, train_w, lam)
                total = 0.0
                failed = False
                for row, weight in zip(val_rows, val_w):
                    pred, _, status = predict(fit, row)
                    counts["inner_validation_predictions"] += 1
                    if status != "supported":
                        unsupported_cv_predictions += 1
                        failed = True
                        break
                    total += float(weight) * (row["psi_F"] - pred) ** 2
                per_animal[validation][repr(lam)] = None if failed else float(total)
                counts["cv_candidate_splits"] += 1
        mean_losses = {}
        for lam in GRID:
            key = repr(lam)
            vals = [per_animal[a][key] for a in donors]
            mean_losses[key] = None if any(v is None for v in vals) else sum(vals) / len(vals)
        cv_saved = fold["cv"]
        for animal in donors:
            for key in map(repr, GRID):
                same(per_animal[animal][key], cv_saved["animal_losses"][animal][key], f"cv animal loss {uid}/{animal}/{key}", diffs)
        for key in map(repr, GRID):
            same(mean_losses[key], cv_saved["mean_loss"][key], f"cv mean {uid}/{key}", diffs)
        if any(v is None for v in mean_losses.values()):
            selected = None
        else:
            best = min(mean_losses.values())
            selected = max(lam for lam in GRID if mean_losses[repr(lam)] == best)
        if selected is None:
            exact(cv_saved["selected_lambda"], None, f"selected lambda {uid}", exact_counts)
            exact(cv_saved["status"], "tuning_unsupported", f"CV status {uid}", exact_counts)
            continue
        same(selected, cv_saved["selected_lambda"], f"selected lambda {uid}", diffs)
        exact(cv_saved["status"], "selected", f"CV status {uid}", exact_counts)
        cv_lambda_counts[repr(selected)] += 1
        same(min(mean_losses.values()), cv_saved["selected_cv_loss"], f"selected CV loss {uid}", diffs)

        # Refit three outer models at the one B1-selected lambda.
        fits = {}
        for model in MODELS:
            fit = fit_partialled(model, source_rows, categories, weights, selected)
            fits[model] = fit
            saved = fold["outer_fit"][model]
            exact(fit["column_names"], tuple(saved["column_names"]), f"fit columns {uid}/{model}", exact_counts)
            exact(fit["rank"], int(saved["rank"]), f"fit rank {uid}/{model}", exact_counts)
            same(fit["beta_scaled"], saved["beta_scaled"], f"beta_scaled {uid}/{model}", diffs)
            same(fit["beta_raw"], saved["beta_raw"], f"beta_raw {uid}/{model}", diffs)
            same(fit["column_norms"], saved["column_norms"], f"norms {uid}/{model}", diffs)
            same(fit["scale"], saved["scale"], f"scales {uid}/{model}", diffs)
            exact(fit["zero_norm_columns"], tuple(saved["zero_norm_columns"]), f"zero norm {uid}/{model}", exact_counts)
            exact(saved["lambda"], selected, f"shared lambda {uid}/{model}", exact_counts)
            exact(saved["status"], "ok", f"fit status {uid}/{model}", exact_counts)
            counts["outer_fits"] += 1

        # Reconstruct the unpenalized categorical B0 limit from the same source rows.
        y = np.asarray([r["psi_F"] for r in source_rows], dtype=np.float64)
        signs = np.asarray([r["sign_C"] for r in source_rows], dtype=np.int64)
        wf = np.asarray([float(v) for v in weights], dtype=np.float64)
        b0 = [float(np.sum(wf[signs == c] * y[signs == c]) / np.sum(wf[signs == c])) for c in categories]
        same(b0, old_fold["fits"]["B0"]["beta"], f"B0 source limit {uid}", diffs)
        counts["B0_limit_folds"] += 1

        target_rows = fold["target_predictions"]
        records_for_unit = tuple(str(v) for v in old_unit["expected_record_ids"])
        exact(records_for_unit, tuple(str(v) for v in plan["cohort"]["expected_record_repeats_by_animal_an"][f"{fold['animal']}|{int(fold['AN'])}"]), f"target record set {uid}", exact_counts)
        expected_keys = [(record, j) for record in records_for_unit for j in range(anchor_counts[record])]
        exact(len(target_rows), len(expected_keys), f"target slot count {uid}", exact_counts)
        row_by_key = {(str(r["record_id"]), int(r["anchor_index"])): r for r in target_rows}
        if set(row_by_key) != set(expected_keys):
            raise AssertionError(f"target membership mismatch {uid}")
        target_weights = { (record, j): Fraction(1, len(records_for_unit) * anchor_counts[record]) for record, j in expected_keys }
        exact(sum(target_weights.values(), Fraction(0)), Fraction(1), f"target weight sum {uid}", exact_counts)
        counts["target_weight_checks"] += len(target_weights)
        if old_unit["status"] != "scored":
            unsupported_units += 1
            exact(new_unit["status"], "unsupported_target_unit", f"unsupported status {uid}", exact_counts)
            for t in target_rows:
                for model in MODELS:
                    exact(t["predictions"][model], None, f"unsupported prediction {uid}/{model}", exact_counts)
                    exact(t["losses"][model], None, f"unsupported loss {uid}/{model}", exact_counts)
            continue
        scored_units += 1
        losses = {model: {} for model in MODELS}
        contrib = {"category": 0.0, "psi_C": 0.0, "psi_H": 0.0}
        for record, anchor in expected_keys:
            key = (record, anchor)
            t = row_by_key[key]
            eid = str(t["episode_id"])
            ep = episodes[eid]
            exact(t["feature_status"], "supported", f"target feature status {eid}", exact_counts)
            exact(frac(t["weight_exact"]), target_weights[key], f"target Fraction {eid}", exact_counts)
            for name in ("psi_C", "psi_H", "psi_F"):
                same(float(t[name]), ep[name], f"target feature {eid}/{name}", diffs)
            exact(int(t["sign_C"]), ep["sign_C"], f"target sign {eid}", exact_counts)
            for model in MODELS:
                prediction, parts, status = predict(fits[model], ep)
                exact(status, "supported", f"target prediction status {eid}/{model}", exact_counts)
                loss = (ep["psi_F"] - prediction) ** 2
                same(prediction, t["predictions"][model], f"prediction {eid}/{model}", diffs)
                same(loss, t["losses"][model], f"episode loss {eid}/{model}", diffs)
                losses[model][eid] = loss
                counts["target_episode_predictions"] += 1
            bh_fit = fits["BH"]
            _, bh_parts, _ = predict(bh_fit, ep)
            for category_index, category in enumerate(bh_fit["categories"]):
                name = f"onehot_s_C={category:+d}"
                same(float(bh_parts[category_index]), t["contributions_BH"][name], f"BH episode contribution {eid}/{name}", diffs)
                if category == ep["sign_C"]:
                    contrib["category"] += float(target_weights[key]) * float(bh_parts[category_index])
            for j, name in enumerate(("psi_C", "psi_H"), start=len(bh_fit["categories"])):
                contrib[name] += float(target_weights[key]) * float(bh_parts[j])
                same(float(bh_parts[j]), t["contributions_BH"][name], f"BH episode contribution {eid}/{name}", diffs)
        unit_loss = {}
        for model in MODELS:
            unit_loss[model] = sum(float(target_weights[(record, anchor)]) * losses[model][f"record={record}|anchor={anchor}|neuron={fold['neuron']}"] for record, anchor in expected_keys)
            same(unit_loss[model], new_unit["new_losses"][model], f"unit loss {uid}/{model}", diffs)
        old_unit_losses = {
            "B0": float(old_unit["losses"]["B0"]),
            "B1": float(old_unit["losses"]["B1"]),
            "BH": float(unit_history[uid]["losses"]["BH"]),
            "BQ": float(unit_q[uid]["losses"]["BQ"]),
        }
        for name, value in old_unit_losses.items():
            same(value, new_unit["old_losses"][name], f"old comparator loss {uid}/{name}", diffs)
        delta = {
            "new_delta_H": unit_loss["BH"] - unit_loss["B1"],
            "new_delta_Q": unit_loss["BH"] - unit_loss["BQ"],
            "new_delta_B0": unit_loss["BH"] - old_unit_losses["B0"],
            "old_delta_H": old_unit_losses["BH"] - old_unit_losses["B1"],
            "old_delta_Q": old_unit_losses["BH"] - old_unit_losses["BQ"],
            "old_delta_B0": old_unit_losses["BH"] - old_unit_losses["B0"],
        }
        for key, value in delta.items():
            same(value, new_unit[key], f"unit delta {uid}/{key}", diffs)
            animal_unit_values[str(fold["animal"])][int(fold["AN"])][key].append(float(value))
        for name, value in contrib.items():
            same(value, new_unit["unit_contributions_BH"][name], f"unit BH contribution {uid}/{name}", diffs)
            animal_unit_values[str(fold["animal"])][int(fold["AN"])][f"contrib_{name}"].append(float(value))
        target_losses_by_unit[uid] = unit_loss
        contribution_by_unit[uid] = contrib
        exact(new_unit["status"], "scored", f"scored status {uid}", exact_counts)
        fold_unit_values[uid] = {"losses": unit_loss, "deltas": delta}

    # In full mode, verify the complete animal hierarchy and summaries independently.
    animal_values = defaultdict(dict)
    if args.phase == "full":
        if scored_units != 62 or unsupported_units != 14:
            raise AssertionError(f"unexpected coverage: scored={scored_units}, unsupported={unsupported_units}")
        out_animals = {str(r["animal"]): r for r in output["animal_rows"]}
        expected_metric_sources = {
            "new_delta_H": "new_delta_H", "new_delta_Q": "new_delta_Q", "new_delta_B0": "new_delta_B0",
            "old_delta_H": "old_delta_H", "old_delta_Q": "old_delta_Q", "old_delta_B0": "old_delta_B0",
        }
        for animal in sorted(animal_unit_values, key=int):
            for key in expected_metric_sources:
                an_values = []
                for anesthesia, fields in animal_unit_values[animal].items():
                    values = fields.get(key, [])
                    if values:
                        an_values.append(sum(values) / len(values))
                val = sum(an_values) / len(an_values) if an_values else None
                animal_values[key][animal] = val
                same(val, out_animals[animal][key], f"animal aggregate {animal}/{key}", diffs)
        saved_metrics = output["summary"]["metrics"]
        for metric in expected_metric_sources:
            independent = summary(v for v in animal_values[metric].values() if v is not None)
            if metric not in saved_metrics:
                continue
            saved = saved_metrics[metric]
            for key in ("mean", "median"):
                same(independent[key], saved[key], f"summary {metric}/{key}", diffs)
            for key in ("negative", "zero", "positive", "n"):
                expected_key = "animals" if key == "n" else key
                exact(independent[key], saved[expected_key], f"summary {metric}/{key}", exact_counts)
        for paired_metric, source_metric in (
            ("paired_new_delta_H", "new_delta_H"),
            ("paired_old_delta_H", "old_delta_H"),
        ):
            independent = summary(v for v in animal_values[source_metric].values() if v is not None)
            paired = saved_metrics[paired_metric]
            for key in ("mean", "median"):
                same(independent[key], paired[key], f"paired summary {paired_metric}/{key}", diffs)
            for key in ("negative", "zero", "positive", "n"):
                expected_key = "animals" if key == "n" else key
                exact(independent[key], paired[expected_key], f"paired summary {paired_metric}/{key}", exact_counts)
        selected_counts = Counter(repr(float(f["cv"]["selected_lambda"])) for f in output["folds"] if f["cv"]["selected_lambda"] is not None)
        exact(dict(selected_counts), output["summary"]["lambda_counts"], "lambda histogram", exact_counts)
        boundary_count = selected_counts[repr(GRID[0])] + selected_counts[repr(GRID[-1])]
        exact(boundary_count, output["summary"]["diagnostics"]["selection_stability"]["boundary_folds"], "boundary folds", exact_counts)
        exact(len(output["folds"]), 76, "outer fold count", exact_counts)
        exact(len(output["unit_rows"]), 76, "unit slot count", exact_counts)
        exact(len(output["animal_rows"]), 17, "animal slot count", exact_counts)
        exact(len(output["stratum_rows"]), 8, "stratum count", exact_counts)

    result = {
        "status": "passed",
        "phase": args.phase,
        "independence": "partialled-out category regression plus small QR/SVD ridge solve; no producer module/helper/replay imported",
        "protocol_binding": {
            "revision": protocol.get("revision"), "status_field": protocol["status"],
            "authorization": protocol["authorization"], "sha256": protocol_hash,
            "receipt_sha256_matches": receipt["protocol_sha256"] == protocol_hash,
        },
        "input_hashes": hashes,
        "counts": {
            "outer_folds_checked": counts["outer_folds"],
            "outer_fits_recomputed": counts["outer_fits"],
            "inner_source_animal_splits": counts["inner_animal_splits"],
            "lambda_candidate_splits": counts["cv_candidate_splits"],
            "inner_validation_predictions": counts["inner_validation_predictions"],
            "unknown_inner_category_predictions": unsupported_cv_predictions,
            "source_rows_checked": counts["source_rows"],
            "exact_source_weight_checks": counts["source_weight_checks"],
            "target_weight_checks": counts["target_weight_checks"],
            "scored_target_episode_model_predictions": counts["target_episode_predictions"],
            "scored_units": scored_units, "unsupported_units": unsupported_units,
            "numeric_comparisons": sum(v["n"] for v in diffs.values()),
            "exact_assertions": sum(exact_counts.values()),
        },
        "synthetic_edge_checks": synthetic_edge_checks(),
        "maxdiff": aggregate_diffs(diffs),
        "lambda_counts_reference": dict(cv_lambda_counts),
        "full_metrics_reference": {
            key: summary(v for v in animal_values[key].values() if v is not None)
            for key in animal_values
        } if args.phase == "full" else {},
        "interpretation_limits": [
            "This is a numerical/implementation review of the frozen processed-observation predictor, not an independent biological replication or causal/input-law test.",
            "All metrics are descriptive point estimates; no p-values, CIs or equivalence claims.",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
