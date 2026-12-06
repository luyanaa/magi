#!/usr/bin/env python3
"""Independent Card 2 QR feature, rich-ridge, and hierarchy reference."""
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

import reference_card1 as ref1

ROOT = ref1.ROOT
BASE = "experiments/toyoshima_predictive_state_round"
FEATURE_MODELS = {
    "C_plus": ("psi_C", "z_cos", "z_sin"),
    "C_plus_H": ("psi_C", "z_cos", "z_sin", "psi_H"),
}
ref1.CONT.update(FEATURE_MODELS)
MODELS = ("C_plus", "C_plus_H")
METRICS = ("scalar_H", "rich_noH_minus_B1", "rich_H", "interaction")
TOL = 1e-10


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def sha256(rel):
    path = ROOT / rel
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def exact(actual, expected, label, counts):
    if actual != expected:
        raise AssertionError(f"exact mismatch {label}: {actual!r} != {expected!r}")
    counts[label] += 1


def compare(actual, expected, group, diffs):
    aa = np.asarray(actual, dtype=np.float64)
    bb = np.asarray(expected, dtype=np.float64)
    if aa.shape != bb.shape:
        raise AssertionError(f"shape mismatch {group}: {aa.shape} != {bb.shape}")
    delta = np.abs(aa - bb)
    scale = np.maximum(np.maximum(np.abs(aa), np.abs(bb)), 1e-15)
    row = diffs.setdefault(group, {"n": 0, "max_abs": 0.0, "max_rel": 0.0})
    row["n"] += int(delta.size)
    if delta.size:
        row["max_abs"] = max(row["max_abs"], float(np.max(delta)))
        row["max_rel"] = max(row["max_rel"], float(np.max(delta / scale)))
        if float(np.max(delta)) > TOL:
            raise AssertionError(f"numeric mismatch {group}: {float(np.max(delta))}")


def qr_shape(signal, bounds, s2_exact):
    spans = tuple((int(pair[0]), int(pair[1])) for pair in bounds)
    if len(spans) != 3 or any(u <= l for l, u in spans):
        raise AssertionError(f"invalid three-cycle geometry: {spans}")
    if any(spans[i][1] != spans[i + 1][0] for i in range(2)):
        raise AssertionError(f"non-contiguous cycle bounds: {spans}")
    first, last = spans[0][0], spans[-1][1]
    if first < 0 or last > len(signal):
        raise AssertionError(f"C bounds outside trace: {first}:{last}, length={len(signal)}")
    y = np.asarray(signal[first:last], dtype=np.float64)
    if y.size != last - first or not np.isfinite(y).all():
        raise AssertionError("C trace is not a finite complete half-open segment")
    frame = np.arange(first, last, dtype=np.float64)
    centered = frame - float(frame.mean())
    design = np.column_stack((np.ones(y.size, dtype=np.float64), centered))
    q_basis, _ = np.linalg.qr(design, mode="reduced")
    if q_basis.shape != (y.size, 2):
        raise AssertionError(f"affine basis rank failure: {q_basis.shape}")

    phase = np.empty(y.size, dtype=np.float64)
    for lower, upper in spans:
        phase[lower - first : upper - first] = (
            np.arange(lower, upper, dtype=np.float64) - lower + 0.5
        ) / (upper - lower)
    q_features = {}
    for name, basis in (("cos", np.cos(2.0 * math.pi * phase)), ("sin", np.sin(2.0 * math.pi * phase))):
        residual = basis - q_basis @ (q_basis.T @ basis)
        rms = math.sqrt(float(np.mean(residual * residual)))
        if not math.isfinite(rms) or rms <= 0:
            raise AssertionError(f"degenerate q basis: {name}, {spans}")
        q_features[name] = residual / rms

    signal_residual = y - q_basis @ (q_basis.T @ y)
    rms2 = float(np.mean(signal_residual * signal_residual))
    s2 = float(Fraction(str(s2_exact)))
    if not math.isfinite(s2) or s2 <= 0:
        raise AssertionError(f"invalid cached exact s2: {s2_exact}")
    z = {
        name: float(np.mean(q * signal_residual) / math.sqrt(s2))
        for name, q in q_features.items()
    }
    transformed = 0.73 + 0.0017 * frame + 2.5 * y
    transformed_residual = transformed - q_basis @ (q_basis.T @ transformed)
    transformed_s2 = float(np.mean(transformed_residual * transformed_residual))
    z_transformed = {
        name: float(np.mean(q * transformed_residual) / math.sqrt(transformed_s2))
        for name, q in q_features.items()
    }
    return {
        "z_cos": z["cos"], "z_sin": z["sin"], "rms2": rms2, "s2": s2,
        "rms_abs_diff": abs(rms2 - s2),
        "q_rms": {name: math.sqrt(float(np.mean(q * q))) for name, q in q_features.items()},
        "q_orth": {name: float(np.max(np.abs(q_basis.T @ q))) for name, q in q_features.items()},
        "r_orth": float(np.max(np.abs(q_basis.T @ signal_residual))),
        "z_transformed": z_transformed,
        "bounds": spans,
    }


def make_episode_features(state, blocks, z_by_episode):
    episodes = {}
    for row in state["episode_rows"]:
        blocks_for_episode = {
            name: blocks.get(str(row["block_refs"][name]))
            for name in ("C", "H", "F")
        }
        if any(block is None or block.get("status") != "supported" or block.get("psi") is None
               for block in blocks_for_episode.values()):
            continue
        c, h, f = (blocks_for_episode[name] for name in ("C", "H", "F"))
        eid = str(row["episode_id"])
        z = z_by_episode.get(eid)
        episodes[eid] = {
            "episode_id": eid, "animal": str(row["animal"]), "AN": int(row["AN"]),
            "neuron": str(row["neuron"]), "record_id": str(row["record_id"]),
            "anchor_index": int(row["anchor_index"]), "sign_C": int(c["sign"]),
            "psi_C": float(c["psi"]), "psi_H": float(h["psi"]), "psi_F": float(f["psi"]),
            "z_cos": None if z is None else z["z_cos"],
            "z_sin": None if z is None else z["z_sin"],
        }
    return episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    rel = lambda name: f"{BASE}/{name}"
    protocol = load(rel("protocol.json"))
    receipt = load(rel("card2_receipt.json"))
    output = load(rel("card2_results.json"))
    cache = load(rel("card2_feature_cache.json"))
    card1 = load(rel("card1_results.json"))
    state = load("experiments/toyoshima_state_sufficiency/results.json")
    plan = load("experiments/toyoshima_state_sufficiency/source_plan.json")

    diffs, exact_counts, counts = {}, Counter(), Counter()
    protocol_hash = sha256(rel("protocol.json"))
    card2_hash = sha256(rel("card2_results.json"))
    cache_hash = sha256(rel("card2_feature_cache.json"))
    card1_hash = sha256(rel("card1_results.json"))
    source_plan_hash = sha256("experiments/toyoshima_state_sufficiency/source_plan.json")
    exact(protocol_hash, receipt["protocol_sha256"], "receipt protocol hash", exact_counts)
    exact(protocol_hash, output["protocol_sha256"], "result protocol hash", exact_counts)
    exact(card2_hash, receipt["output_sha256"], "receipt output hash", exact_counts)
    exact(cache_hash, output["feature_cache"]["sha256"], "feature cache hash", exact_counts)
    exact(card1_hash, output["card1_binding"]["card1_results_sha256"], "Card 1 binding hash", exact_counts)
    exact(card1_hash, cache["card1_results_sha256"], "feature cache Card 1 hash", exact_counts)
    exact(source_plan_hash, output["pinned_inputs"]["source_plan"], "source plan pin", exact_counts)
    exact(receipt["status"], "success", "receipt status", exact_counts)
    exact(receipt["phase"], "full", "receipt phase", exact_counts)

    records = {str(r["sample_id"]): r for r in plan["records"]}
    pins = {(str(p["record_id"]), str(p["kind"])): p for p in cache["pins"]}
    labels_by_record = {}
    label_channel = {}
    for record_id, record in records.items():
        label_path = str(record["labels"]["path"])
        label_lines = (ROOT / label_path).read_text(encoding="utf-8").splitlines()
        exact(len(label_lines), int(record["labels"]["line_count"]), f"label count {record_id}", exact_counts)
        if any(line == "" for line in label_lines) or len(label_lines) != len(set(label_lines)):
            raise AssertionError(f"invalid label rows in record {record_id}")
        labels_by_record[record_id] = label_lines
        for neuron in plan["cohort"]["literal_primary_order"]:
            positions = [i + 1 for i, label in enumerate(label_lines) if label == neuron]
            expected = record["labels"]["literal_primary_rows"][neuron]
            if len(positions) > 1:
                raise AssertionError(f"duplicate literal label {neuron} in record {record_id}")
            if expected["status"] == "present":
                exact(positions, [int(expected["line_1based"])], f"label row {record_id}/{neuron}", exact_counts)
                label_channel[(record_id, neuron)] = int(expected["line_1based"]) - 1
            else:
                exact(positions, [], f"missing label {record_id}/{neuron}", exact_counts)
        for kind in ("signal", "labels"):
            pin = pins[(record_id, kind)]
            expected = record[kind]
            exact(pin["path"], expected["path"], f"pin path {record_id}/{kind}", exact_counts)
            exact(pin["sha256"], expected["sha256"], f"pin plan hash {record_id}/{kind}", exact_counts)
            exact(sha256(str(expected["path"])), expected["sha256"], f"actual pin hash {record_id}/{kind}", exact_counts)
            exact(pin["matched"], True, f"pin matched {record_id}/{kind}", exact_counts)
            counts["pins"] += 1
    exact(len(pins), 40, "40 signal/label pins", exact_counts)

    blocks = {str(r["block_id"]): r for r in state["block_rows"]}
    c_blocks = [r for r in state["block_rows"] if r["block"] == "C" and r["status"] == "supported"]
    cache_by_id = {str(r["episode_id"]): r for r in cache["rows"]}
    independent_features = {}
    signal_header_checks = 0
    for block in c_blocks:
        record_id, neuron = str(block["record_id"]), str(block["neuron"])
        record = records[record_id]
        channel = label_channel.get((record_id, neuron))
        if channel is None:
            raise AssertionError(f"supported C block has no literal source label: {block['block_id']}")
        signal = np.load(ROOT / record["signal"]["path"], mmap_mode="r", allow_pickle=False)
        if str(signal.dtype) != str(record["signal"]["dtype"]) or list(signal.shape) != list(record["signal"]["shape"]):
            raise AssertionError(f"signal header mismatch for record {record_id}")
        signal_header_checks += 1
        anchor = int(block["anchor_index"])
        bounds = block["cycle_frame_bounds"]
        exact(bounds, record["anchors"][anchor]["C"]["cycle_frame_bounds"], f"exact C bounds {block['block_id']}", exact_counts)
        eid = f"record={record_id}|anchor={anchor}|neuron={neuron}"
        saved = cache_by_id.get(eid)
        if saved is None:
            raise AssertionError(f"C block absent from feature cache: {eid}")
        exact(saved["block_id"], str(block["block_id"]), f"cache block id {eid}", exact_counts)
        exact(saved["cycle_frame_bounds"], bounds, f"cache C bounds {eid}", exact_counts)
        exact(saved["s2_exact"], str(block["s2_exact"]), f"cache exact s2 {eid}", exact_counts)
        exact(saved["status"], "supported", f"cache status {eid}", exact_counts)
        first, last = int(bounds[0][0]), int(bounds[-1][1])
        if first < 0 or last > signal.shape[1]:
            raise AssertionError(f"C bounds outside source array for {eid}")
        state_qr = qr_shape(signal[channel], bounds, block["s2_exact"])
        independent_features[eid] = {
            **state_qr,
            "episode_id": eid,
            "record_id": record_id,
            "animal": str(block["animal"]),
            "AN": int(block["AN"]),
            "neuron": neuron,
            "anchor_index": anchor,
        }
        for name in ("z_cos", "z_sin", "rms2", "s2", "rms_abs_diff"):
            saved_key = {"rms2": "rms2_float", "s2": "s2_float"}.get(name, name)
            compare(state_qr[name], float(saved[saved_key]), f"feature_{name}", diffs)
        for name in ("cos", "sin"):
            compare(state_qr["q_rms"][name], 1.0, "q_rms", diffs)
            compare(state_qr["q_orth"][name], 0.0, "q_affine_orthogonality", diffs)
            compare(state_qr["z_transformed"][name], state_qr[f"z_{name}"], "positive_affine_scale_invariance", diffs)
        compare(state_qr["r_orth"], 0.0, "signal_affine_orthogonality", diffs)
        counts["feature_rows"] += 1
        del signal

    exact(len(c_blocks), 209, "supported cached C blocks", exact_counts)
    exact(len(cache_by_id), 209, "feature cache rows", exact_counts)
    exact(set(cache_by_id), set(independent_features), "feature cache identities", exact_counts)
    exact(signal_header_checks, 209, "signal header checks", exact_counts)
    exact(cache["counts"]["pins_matched"], 40, "cache pin count", exact_counts)
    exact(cache["counts"]["status_counts"], {"supported": 209}, "cache support statuses", exact_counts)

    episodes = make_episode_features(state, blocks, independent_features)
    card1_folds = {str(r["target_unit_id"]): r for r in card1["folds"]}
    card2_folds = {str(r["target_unit_id"]): r for r in output["folds"]}
    card1_units = {str(r["target_unit_id"]): r for r in card1["unit_rows"]}
    card2_units = {str(r["target_unit_id"]): r for r in output["unit_rows"]}
    state_units = {str(r["target_unit_id"]): r for r in state["unit_rows"]}
    folds = list(output["folds"])
    if args.phase == "smoke":
        missing = ref1.SMOKE_UNITS - set(card2_folds)
        if missing:
            raise AssertionError(f"smoke target slots absent: {sorted(missing)}")
        folds = [card2_folds[key] for key in sorted(ref1.SMOKE_UNITS)]

    animal_unit_deltas = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    independent_unit_deltas = {}
    scored_units = unsupported_units = 0
    for fold in folds:
        uid = str(fold["target_unit_id"])
        c1 = card1_folds[uid]
        c1_unit = card1_units[uid]
        c2_unit = card2_units[uid]
        state_unit = state_units[uid]
        exact(fold["old_status"], c1["old_status"], f"old status {uid}", exact_counts)
        exact(fold["old_status"], state_unit["status"], f"cached old status {uid}", exact_counts)
        exact(c2_unit["old_status"], fold["old_status"], f"unit old status {uid}", exact_counts)
        exact(fold["categories"], c1["categories"], f"category support {uid}", exact_counts)
        exact(float(fold["selected_lambda"]), float(c1["cv"]["selected_lambda"]), f"reused lambda {uid}", exact_counts)
        exact(fold["source_rows"], c1["source_rows"], f"source rows/order/weights {uid}", exact_counts)
        source_meta = fold["source_rows"]
        donors = tuple(str(v) for v in c1["donors"])
        weights = ref1.source_weights(source_meta, donors, int(fold["AN"]), plan,
                                      {str(r["sample_id"]): int(r["anchor_count"]) for r in plan["records"]})
        source_rows = []
        for meta, weight in zip(source_meta, weights):
            eid = str(meta["episode_id"])
            episode = episodes.get(eid)
            if episode is None:
                raise AssertionError(f"source episode not complete in cached state: {uid}/{eid}")
            z = independent_features.get(eid)
            if z is None:
                raise AssertionError(f"missing independent source z feature: {uid}/{eid}")
            exact(str(weight), str(Fraction(str(meta["weight_exact"]))), f"source exact weight {uid}/{eid}", exact_counts)
            source_rows.append({**episode, "z_cos": z["z_cos"], "z_sin": z["z_sin"]})
            counts["source_feature_occurrences"] += 1
        if source_rows:
            exact(sum(weights, Fraction(0)), Fraction(1), f"source weight sum {uid}", exact_counts)
        selected = float(fold["selected_lambda"])
        categories = tuple(int(v) for v in fold["categories"])
        fits = {}
        for model in MODELS:
            fit = ref1.fit_partialled(model, source_rows, categories, weights, selected)
            fits[model] = fit
            saved = fold["fits"][model]
            exact(fit["column_names"], tuple(saved["column_names"]), f"fit columns {uid}/{model}", exact_counts)
            exact(fit["rank"], int(saved["rank"]), f"fit rank {uid}/{model}", exact_counts)
            exact(fit["zero_norm_columns"], tuple(saved["zero_norm_columns"]), f"zero norm {uid}/{model}", exact_counts)
            exact(saved["status"], "ok", f"rich fit status {uid}/{model}", exact_counts)
            exact(float(saved["lambda"]), selected, f"fit lambda {uid}/{model}", exact_counts)
            compare(fit["beta_scaled"], saved["beta_scaled"], "rich_beta_scaled", diffs)
            compare(fit["beta_raw"], saved["beta_raw"], "rich_beta_raw", diffs)
            compare(fit["column_norms"], saved["column_norms"], "rich_column_norms", diffs)
            compare(fit["scale"], saved["scale"], "rich_column_scales", diffs)
            counts["rich_fits"] += 1
            c1_names = list(c1["outer_fit"]["B1"]["column_names"])
            idx_new = list(fit["column_names"]).index("psi_C")
            idx_b1 = c1_names.index("psi_C")
            compare(fit["scale"][idx_new], c1["outer_fit"]["B1"]["scale"][idx_b1], "reused_psi_C_scale", diffs)
            if model == "C_plus_H":
                names_bh = list(c1["outer_fit"]["BH"]["column_names"])
                idx_h_new = list(fit["column_names"]).index("psi_H")
                idx_h_bh = names_bh.index("psi_H")
                compare(fit["scale"][idx_h_new], c1["outer_fit"]["BH"]["scale"][idx_h_bh], "reused_psi_H_scale", diffs)
        counts["source_rows"] += len(source_rows)

        target_rows = fold["target_predictions"]
        c1_target_rows = {str(r["episode_id"]): r for r in c1["target_predictions"]}
        if len(c1_target_rows) != len(target_rows):
            raise AssertionError(f"target slot count differs for {uid}")
        target_losses = {cell: {} for cell in ("B1", "BH", *MODELS)}
        target_weights = {}
        for row in target_rows:
            eid = str(row["episode_id"])
            c1_target = c1_target_rows.get(eid)
            if c1_target is None:
                raise AssertionError(f"target episode missing from Card 1 rows: {uid}/{eid}")
            exact(row["record_id"], c1_target["record_id"], f"target record {uid}/{eid}", exact_counts)
            exact(int(row["anchor_index"]), int(c1_target["anchor_index"]), f"target anchor {uid}/{eid}", exact_counts)
            exact(row["weight_exact"], c1_target["weight_exact"], f"target weight copied {uid}/{eid}", exact_counts)
            target_weights[eid] = Fraction(str(row["weight_exact"]))
            z = independent_features.get(eid)
            for name in ("z_cos", "z_sin"):
                actual = row[name]
                expected = None if z is None else z[name]
                if actual is None or expected is None:
                    exact(actual, expected, f"target z support {uid}/{eid}/{name}", exact_counts)
                else:
                    compare(actual, expected, "target_z", diffs)
            counts["target_feature_slots"] += 1
            if fold["old_status"] != "scored":
                for cell in ("B1", "BH", *MODELS):
                    exact(row["predictions"][cell], None, f"unsupported prediction {uid}/{eid}/{cell}", exact_counts)
                    exact(row["losses"][cell], None, f"unsupported loss {uid}/{eid}/{cell}", exact_counts)
                continue
            if z is None or eid not in episodes:
                raise AssertionError(f"scored target feature missing: {uid}/{eid}")
            episode = episodes[eid]
            for name in ("psi_C", "psi_H", "psi_F"):
                compare(row[name], episode[name], "target_cached_state_features", diffs)
            exact(int(row["sign_C"]), episode["sign_C"], f"target category {uid}/{eid}", exact_counts)
            for cell in ("B1", "BH"):
                compare(row["predictions"][cell], c1_target["predictions"][cell], "reused_card1_predictions", diffs)
                compare(row["losses"][cell], c1_target["losses"][cell], "reused_card1_losses", diffs)
                target_losses[cell][eid] = float(c1_target["losses"][cell])
                counts["reused_scalar_predictions"] += 1
            enriched = {**episode, "z_cos": z["z_cos"], "z_sin": z["z_sin"]}
            for cell in MODELS:
                predicted, _, status = ref1.predict(fits[cell], enriched)
                exact(status, "supported", f"rich target status {uid}/{eid}/{cell}", exact_counts)
                loss = (float(episode["psi_F"]) - predicted) ** 2
                compare(predicted, row["predictions"][cell], "rich_target_predictions", diffs)
                compare(loss, row["losses"][cell], "rich_target_losses", diffs)
                target_losses[cell][eid] = loss
                counts["rich_target_predictions"] += 1
            counts["scored_target_episodes"] += 1

        if fold["old_status"] != "scored":
            unsupported_units += 1
            exact(fold["status"], "unsupported_target_unit", f"unsupported fold status {uid}", exact_counts)
            exact(c2_unit["status"], "unsupported_target_unit", f"unsupported unit status {uid}", exact_counts)
            exact(fold["unit_losses"], {cell: None for cell in ("B1", "BH", *MODELS)}, f"unsupported unit losses {uid}", exact_counts)
            exact(fold["deltas"], None, f"unsupported deltas {uid}", exact_counts)
            continue
        scored_units += 1
        if sum(target_weights.values(), Fraction(0)) != Fraction(1):
            raise AssertionError(f"target weights do not sum to one for {uid}")
        losses = {
            "B1": float(c1["unit_losses"]["B1"]),
            "BH": float(c1["unit_losses"]["BH"]),
        }
        for cell in MODELS:
            losses[cell] = sum(float(target_weights[eid]) * target_losses[cell][eid] for eid in target_losses[cell])
        deltas = {
            "scalar_H": losses["BH"] - losses["B1"],
            "rich_noH_minus_B1": losses["C_plus"] - losses["B1"],
            "rich_H": losses["C_plus_H"] - losses["C_plus"],
        }
        deltas["interaction"] = deltas["rich_H"] - deltas["scalar_H"]
        for cell, value in losses.items():
            compare(value, fold["unit_losses"][cell], "unit_losses", diffs)
            compare(value, c2_unit["losses"][cell], "unit_losses", diffs)
        for metric, value in deltas.items():
            compare(value, fold["deltas"][metric], "unit_deltas", diffs)
            compare(value, c2_unit[metric], "unit_deltas", diffs)
        compare(deltas["scalar_H"], c1_unit["new_delta_H"], "reused_scalar_H_delta", diffs)
        independent_unit_deltas[uid] = deltas
        animal_unit_deltas[str(fold["animal"])][int(fold["AN"])]["unit_deltas"].append(deltas)
        counts["scored_target_weight_checks"] += len(target_weights)

    if args.phase == "full":
        exact(len(output["folds"]), 76, "all Card 2 slots", exact_counts)
        exact(len(output["unit_rows"]), 76, "unit slots", exact_counts)
        exact(len(output["animal_rows"]), 17, "animal slots", exact_counts)
        exact(scored_units, 62, "scored unit coverage", exact_counts)
        exact(unsupported_units, 14, "unsupported unit coverage", exact_counts)
        exact(counts["rich_fits"], 152, "new rich fits", exact_counts)
        exact(counts["reused_scalar_predictions"], 414, "reused B1/BH predictions", exact_counts)
        exact(counts["scored_target_episodes"], 207, "scored target episodes", exact_counts)
        exact(counts["target_feature_slots"], 260, "all target slots", exact_counts)
        exact(output["feature_coverage"]["score_episode_slots"], 207, "score episode slots", exact_counts)
        exact(output["feature_coverage"]["missing_scored_target_features"], [], "no missing scored target features", exact_counts)
        exact(output["summary"]["reuse"]["new_fits"], 152, "receipt new fit count", exact_counts)
        exact(output["summary"]["reuse"]["card1_predictions_reused"], 414, "receipt reused prediction count", exact_counts)
        exact(output["summary"]["reuse"]["lambda_or_category_mismatches"], 0, "reuse mismatches", exact_counts)
        exact(output["summary"]["reuse"]["scale_mismatches"], 0, "scale mismatches", exact_counts)
        animal_output = {str(r["animal"]): r for r in output["animal_rows"]}
        animal_values = defaultdict(dict)
        for animal in sorted(animal_unit_deltas, key=int):
            for metric in METRICS:
                by_an = []
                for anesthesia, values in animal_unit_deltas[animal].items():
                    unit_values = [float(row[metric]) for row in values["unit_deltas"]]
                    if unit_values:
                        by_an.append(sum(unit_values) / len(unit_values))
                value = sum(by_an) / len(by_an) if by_an else None
                animal_values[metric][animal] = value
                compare(value, animal_output[animal][metric], "animal_aggregates", diffs)
        for metric in METRICS:
            ref_summary = ref1.summary(v for v in animal_values[metric].values() if v is not None)
            saved = output["summary"]["metrics"][metric]
            for key in ("mean", "median"):
                compare(ref_summary[key], saved[key], "animal_summary", diffs)
            for key in ("negative", "zero", "positive", "n"):
                expected_key = "animals" if key == "n" else key
                exact(ref_summary[key], saved[expected_key], f"summary {metric}/{key}", exact_counts)

    result = {
        "status": "passed",
        "phase": args.phase,
        "independence": "independent thin-QR projection from pinned source Y, and partialled-category augmented-LS fits; no producer numerical helper or replay imported",
        "binding": {
            "protocol_sha256": protocol_hash,
            "receipt_matches_protocol": receipt["protocol_sha256"] == protocol_hash,
            "results_sha256": card2_hash,
            "receipt_matches_results": receipt["output_sha256"] == card2_hash,
            "feature_cache_sha256": cache_hash,
            "card1_results_sha256": card1_hash,
            "card1_binding_matches": output["card1_binding"]["card1_results_sha256"] == card1_hash,
        },
        "counts": {
            "source_signal_label_pins_checked": counts["pins"],
            "literal_label_rows_checked": sum(v for k, v in exact_counts.items() if k.startswith("label row ") or k.startswith("missing label ")),
            "supported_C_blocks_reconstructed": counts["feature_rows"],
            "source_rows_checked": counts["source_rows"],
            "source_feature_occurrences": counts["source_feature_occurrences"],
            "rich_fits_recomputed": counts["rich_fits"],
            "target_feature_slots_checked": counts["target_feature_slots"],
            "reused_card1_scalar_predictions": counts["reused_scalar_predictions"],
            "rich_target_predictions_recomputed": counts["rich_target_predictions"],
            "scored_target_episodes": counts["scored_target_episodes"],
            "scored_units": scored_units,
            "unsupported_units": unsupported_units,
            "numeric_comparisons": sum(v["n"] for v in diffs.values()),
            "exact_assertions": sum(exact_counts.values()),
        },
        "maxdiff": diffs,
        "feature_diagnostics": {
            "max_abs_rms2_minus_exact_s2": max((row["rms_abs_diff"] for row in independent_features.values()), default=0.0),
            "max_q_rms_abs_error": max((abs(independent_features[eid]["q_rms"][key] - 1.0) for eid in independent_features for key in ("cos", "sin")), default=0.0),
            "max_q_affine_orthogonality": max((independent_features[eid]["q_orth"][key] for eid in independent_features for key in ("cos", "sin")), default=0.0),
            "max_signal_affine_orthogonality": max((independent_features[eid]["r_orth"] for eid in independent_features), default=0.0),
            "cache_feature_rows": len(cache_by_id),
            "scored_episode_rows": output["feature_coverage"]["score_episode_slots"],
            "feature_rows_outside_scored_domain": len(set(cache_by_id) - {str(eid) for fold in card1["folds"] if fold["old_status"] == "scored" for eid in [r["episode_id"] for r in fold["target_predictions"]]}),
        },
        "full_metrics_reference": {
            metric: ref1.summary(v for v in animal_values[metric].values() if v is not None)
            for metric in METRICS
        } if args.phase == "full" else {},
        "interpretation_limits": [
            "This review tests the frozen processed-observation feature and prediction comparison, not actual causal-input identification, biological replication, or terminal-regression sufficiency.",
            "The two additional feature-cache rows do not enlarge the pre-existing 207-episode/62-unit scored domain; record 24 has one absent ASER label, making animal 23 AN0 ASER unsupported and excluding its two existing record-23 episodes from complete-unit scoring.",
            "Metrics are descriptive animal-equal point estimates without inferential p-values, confidence intervals, or equivalence claims.",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
