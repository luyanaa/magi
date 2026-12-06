"""Read-only independent BQ reconciliation; no producer or old scorer imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.toyoshima_current_quadratic.audit import bq_reference as num

ROOT = Path(__file__).resolve().parents[3]
ABS_TOL = REL_TOL = 1e-10
INHERITED = ("B0", "B1", "BH")
MODELS = INHERITED + ("BQ",)
PRIMARY = ("Q_noH", "H_vs_Q")
SECONDARY = ("Q_minus_B0", "BH_minus_B0", "H_noP")
BLOCKS = ("P", "H", "C", "F")
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")


class ReconciliationError(RuntimeError):
    pass


def _unit(animal: str, an: int, neuron: str) -> str:
    return f"animal={animal}|AN={an}|neuron={neuron}"


def _episode(record: str, anchor: int, neuron: str) -> str:
    return f"record={record}|anchor={anchor}|neuron={neuron}"


def _index(rows: Sequence[Mapping[str, Any]], key: str, section: str) -> dict[str, Mapping[str, Any]]:
    result = {str(row[key]): row for row in rows}
    if len(result) != len(rows):
        raise ReconciliationError(f"duplicate {key} in {section}")
    return result


def _states(row: Mapping[str, Any], blocks: Mapping[str, Mapping[str, Any]]) -> dict[str, num.RestoredState]:
    refs = row.get("block_refs")
    if not isinstance(refs, Mapping):
        return {kind: num.RestoredState("missing_block_ref", None, None, None, None) for kind in BLOCKS}
    states = {}
    for kind in BLOCKS:
        block = blocks.get(str(refs.get(kind))) if refs.get(kind) else None
        states[kind] = num.restore_state(block) if block is not None else num.RestoredState("missing_block", None, None, None, None)
    return states


def _ranges(rows: Sequence[Mapping[str, num.RestoredState]]) -> dict[str, Any] | None:
    if not rows:
        return None
    c_values = [float(row["C"].psi) for row in rows]
    f_values = [float(row["F"].psi) for row in rows]
    return {
        "psi_C": {"min": min(c_values), "max": max(c_values)},
        "psi_C_squared": {"min": min(c * c for c in c_values), "max": max(c * c for c in c_values)},
        "psi_F": {"min": min(f_values), "max": max(f_values)},
    }


def _target_ids(unit: Mapping[str, Any], plan_records: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    neuron = str(unit["neuron"])
    return tuple(
        _episode(record, anchor, neuron)
        for record in (str(value) for value in unit["expected_record_ids"])
        for anchor in range(int(plan_records[record]["anchor_count"]))
    )


def _target_weights(unit: Mapping[str, Any], ids: Sequence[str], episodes: Mapping[str, Mapping[str, Any]], plan_records: Mapping[str, Mapping[str, Any]]) -> dict[str, Fraction]:
    records = tuple(str(value) for value in unit["expected_record_ids"])
    weights = {}
    for episode_id in ids:
        row = episodes.get(episode_id)
        if row is None:
            continue
        record = str(row["record_id"])
        expected = Fraction(1, len(records) * int(plan_records[record]["anchor_count"]))
        if num.as_fraction(row.get("target_weight_exact")) != expected:
            raise ReconciliationError(f"target weight differs from source plan: {episode_id}")
        weights[episode_id] = expected
    return weights


def _old_models(episode: Mapping[str, Any]) -> dict[str, Any] | None:
    models = episode.get("models")
    return {model: models[model] for model in INHERITED} if isinstance(models, Mapping) and all(model in models for model in INHERITED) else None


def _old_losses(unit: Mapping[str, Any]) -> dict[str, float] | None:
    losses = unit.get("losses")
    if not isinstance(losses, Mapping) or any(model not in losses or not isinstance(losses[model], (int, float)) for model in INHERITED):
        return None
    return {model: float(losses[model]) for model in INHERITED}


def _build_reference(snapshot: Mapping[str, Any], plan: Mapping[str, Any], requested: Mapping[str, bool]) -> dict[str, Any]:
    blocks = _index(snapshot["block_rows"], "block_id", "block_rows")
    episodes = _index(snapshot["episode_rows"], "episode_id", "episode_rows")
    units = _index(snapshot["unit_rows"], "target_unit_id", "unit_rows")
    old_folds = _index(snapshot["source_fold_rows"], "target_unit_id", "source_fold_rows")
    records = _index(plan["records"], "sample_id", "source_plan.records")
    grouped = plan.get("cohort", {}).get("expected_record_repeats_by_animal_an")
    if not isinstance(grouped, Mapping):
        raise ReconciliationError("source plan lacks animal-by-AN expected records")
    folds: dict[str, dict[str, Any]] = {}
    unit_results: dict[str, dict[str, Any]] = {}

    for identifier, unit in units.items():
        animal, an, neuron = str(unit["animal"]), int(unit["AN"]), str(unit["neuron"])
        if identifier != _unit(animal, an, neuron) or identifier not in old_folds:
            raise ReconciliationError(f"noncanonical or missing unit/fold identity: {identifier}")
        expected_record_ids = tuple(str(value) for value in unit["expected_record_ids"])
        if list(expected_record_ids) != list(grouped.get(f"{animal}|{an}", ())):
            raise ReconciliationError(f"unit expected records differ from source plan: {identifier}")
        heldout = sorted((str(row["sample_id"]) for row in plan["records"] if str(row["animal"]) == animal), key=int)
        donors = sorted({str(row["animal"]) for row in plan["records"] if int(row["anesthesia"]) == an and str(row["animal"]) != animal}, key=int)
        eligible_records: dict[str, tuple[tuple[str, int], ...]] = {}
        eligible_states: dict[str, dict[str, num.RestoredState]] = {}
        exclusions = []
        for donor in donors:
            donor_records = tuple(str(value) for value in grouped.get(f"{donor}|{an}", ()))
            if not donor_records:
                raise ReconciliationError(f"source plan lacks expected donor records: {donor}|{an}")
            invalid, reasons = [], []
            donor_states: dict[str, dict[str, num.RestoredState]] = {}
            for record in donor_records:
                meta = records.get(record)
                if meta is None or str(meta["animal"]) != donor or int(meta["anesthesia"]) != an:
                    raise ReconciliationError(f"source-plan donor grouping mismatch: {donor}/{record}")
                for anchor in range(int(meta["anchor_count"])):
                    episode_id = _episode(record, anchor, neuron)
                    episode = episodes.get(episode_id)
                    if episode is None:
                        invalid.append(episode_id)
                        reasons.append("missing_expected_episode")
                        continue
                    if (str(episode["animal"]) != donor or int(episode["AN"]) != an or str(episode["neuron"]) != neuron
                            or str(episode["record_id"]) != record or int(episode["anchor_index"]) != anchor
                            or str(episode["target_unit_id"]) != _unit(donor, an, neuron)):
                        raise ReconciliationError(f"source episode identity mismatch: {episode_id}")
                    states = _states(episode, blocks)
                    bad = [kind for kind, state in states.items() if state.status != "supported"]
                    if bad:
                        invalid.append(episode_id)
                        reasons.extend(states[kind].status for kind in bad)
                    else:
                        donor_states[episode_id] = states
            if invalid:
                exclusions.append({"animal": donor, "expected_record_ids": list(donor_records), "unsupported_episode_ids": invalid, "reason": sorted(set(reasons))})
            else:
                eligible_records[donor] = tuple((record, int(records[record]["anchor_count"])) for record in donor_records)
                eligible_states.update(donor_states)

        slots = []
        for donor, record, anchor, weight in num.nested_source_weights(eligible_records):
            episode_id = _episode(record, anchor, neuron)
            if donor == animal or record in heldout:
                raise ReconciliationError(f"held-out physical animal leaked into source: {episode_id}")
            slots.append({"episode_id": episode_id, "record_id": record, "animal": donor, "anchor_index": anchor,
                          "weight_exact": str(weight), "weight": weight, "states": eligible_states[episode_id]})
        categories = tuple(sorted({int(slot["states"]["C"].sign) for slot in slots}))
        support = []
        for sign in categories:
            matching = [slot for slot in slots if int(slot["states"]["C"].sign) == sign]
            support.append({"s_C": sign, "episode_rows": len(matching),
                            "exact_weight_mass": str(sum((slot["weight"] for slot in matching), Fraction(0))),
                            "contributing_donor_animals": sorted({str(slot["animal"]) for slot in matching}, key=int),
                            "distinct_donor_animal_count": len({str(slot["animal"]) for slot in matching})})
        is_requested = bool(requested.get(identifier, False))
        fit = None
        if is_requested and categories:
            x = [num.bq_design_row(int(slot["states"]["C"].sign), float(slot["states"]["C"].psi), categories) for slot in slots]
            y = [float(slot["states"]["F"].psi) for slot in slots]
            fit = num.fit_weighted_qr(x, y, [slot["weight"] for slot in slots], num.bq_column_names(categories))

        target_ids = _target_ids(unit, records)
        target_states = {}
        target_complete = bool(target_ids)
        for episode_id in target_ids:
            episode = episodes.get(episode_id)
            if episode is None:
                target_complete = False
                continue
            if str(episode["animal"]) != animal or int(episode["AN"]) != an or str(episode["neuron"]) != neuron:
                raise ReconciliationError(f"target episode metadata mismatch: {episode_id}")
            states = _states(episode, blocks)
            target_states[episode_id] = states
            target_complete &= all(state.status == "supported" for state in states.values())
        target_ranges = _ranges(list(target_states.values())) if target_complete and len(target_states) == len(target_ids) else None
        weights = _target_weights(unit, target_ids, episodes, records)
        fold = {"target_unit_id": identifier, "target_animal": animal, "AN": an, "neuron": neuron,
                "heldout_record_ids_all_AN": heldout, "eligible_donors": tuple(eligible_records),
                "excluded_donors": exclusions, "slots": slots,
                "source_episode_weights": [{key: slot[key] for key in ("episode_id", "record_id", "animal", "anchor_index", "weight_exact")} for slot in slots],
                "categories": categories, "category_support": support, "fit": fit,
                "source_ranges": _ranges([slot["states"] for slot in slots]),
                "target_ids": target_ids, "target_states": target_states, "target_complete": target_complete,
                "target_ranges": target_ranges, "target_weights": weights}
        folds[identifier] = fold

        old_fold = old_folds[identifier]
        status = "not_requested_smoke" if not is_requested else str(unit.get("status"))
        predictions, episode_losses, record_losses = {}, {}, None
        losses = contrasts = None
        if is_requested:
            if unit.get("status") != "scored" or not target_complete:
                status = "unsupported_target_unit"
            elif any(int(target_states[eid]["C"].sign) not in categories for eid in target_ids):
                status = "undefined_source_sign_category"
            elif any(old_fold.get("fits", {}).get(model, {}).get("status") != "full_rank" for model in INHERITED) or fit is None or fit.status != "full_rank":
                status = "undefined_source_fit"
            elif any(_old_models(episodes[eid]) is None for eid in target_ids):
                status = "unsupported_target_unit"
            else:
                for episode_id in target_ids:
                    states = target_states[episode_id]
                    row = num.bq_design_row(int(states["C"].sign), float(states["C"].psi), categories)
                    prediction = num.predict_and_diagnose(fit, row)
                    predictions[episode_id] = prediction
                    if prediction.prediction is None:
                        status = "undefined_prediction"
                        break
                    error = float(states["F"].psi) - prediction.prediction
                    loss = float(error ** 2)
                    if not math.isfinite(loss):
                        status = "undefined_prediction"
                        break
                    episode_losses[episode_id] = loss
                if len(episode_losses) == len(target_ids):
                    inherited_losses = _old_losses(unit)
                    if inherited_losses is None:
                        status = "undefined_source_fit"
                    else:
                        record_losses = {}
                        for record in expected_record_ids:
                            ids = [eid for eid in target_ids if str(episodes[eid]["record_id"]) == record]
                            record_losses[record] = math.fsum(episode_losses[eid] for eid in ids) / len(ids)
                        bq_loss = math.fsum(record_losses.values()) / len(record_losses)
                        losses = {**inherited_losses, "BQ": bq_loss}
                        contrasts = {"Q_noH": losses["BQ"] - losses["B1"], "H_vs_Q": losses["BH"] - losses["BQ"],
                                     "Q_minus_B0": losses["BQ"] - losses["B0"], "BH_minus_B0": losses["BH"] - losses["B0"],
                                     "H_noP": losses["BH"] - losses["B1"]}
                        status = "scored"
        unit_results[identifier] = {"status": status, "requested": is_requested, "target_ids": target_ids,
                                    "predictions": predictions, "episode_losses": episode_losses,
                                    "record_losses": record_losses, "losses": losses, "contrasts": contrasts}
    return {"folds": folds, "units": unit_results, "snapshot": snapshot, "plan": plan}


class _Checks:
    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)
        self.mismatches: list[dict[str, Any]] = []
        self.total = 0

    def add(self, section: str, identifier: str, field: str, expected: Any, actual: Any, numeric: bool = False) -> None:
        self.counts[section] += 1
        if numeric and (isinstance(expected, bool) or isinstance(actual, bool)):
            same = expected is actual
        elif numeric and (expected is None or actual is None):
            same = expected is actual
        elif numeric and isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            same = num_close(expected, actual)
        else:
            same = expected == actual
        if not same:
            self.total += 1
            if len(self.mismatches) < 200:
                self.mismatches.append({"section": section, "id": identifier, "field": field,
                                        "expected": brief(expected), "observed": brief(actual)})

    def tree(self, section: str, identifier: str, field: str, expected: Any, actual: Any, numeric: bool = False) -> None:
        if isinstance(expected, Mapping):
            if not isinstance(actual, Mapping):
                self.add(section, identifier, field, "object", actual)
                return
            self.add(section, identifier, field + "::keys", sorted(expected), sorted(actual))
            for key, value in expected.items():
                if key in actual:
                    self.tree(section, identifier, field + "." + str(key), value, actual[key], numeric)
        elif isinstance(expected, (list, tuple)):
            if not isinstance(actual, (list, tuple)) or len(expected) != len(actual):
                self.add(section, identifier, field, expected, actual)
            else:
                for index, (left, right) in enumerate(zip(expected, actual)):
                    self.tree(section, identifier, f"{field}[{index}]", left, right, numeric)
        else:
            self.add(section, identifier, field, expected, actual, numeric)


def brief(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    text = repr(value)
    return text if len(text) <= 180 else text[:180] + "..."


def num_close(expected: Any, actual: Any) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if not isinstance(expected, (int, float)) or not isinstance(actual, (int, float)):
        return False
    left, right = float(expected), float(actual)
    if not (math.isfinite(left) and math.isfinite(right)):
        return math.isnan(left) and math.isnan(right)
    return abs(left - right) <= max(ABS_TOL, REL_TOL * max(abs(left), abs(right)))


def _fold_status(requested: bool, inherited_statuses: Sequence[Any], bq_status: Any) -> str:
    if not requested:
        return "not_requested_smoke"
    if len(inherited_statuses) == len(INHERITED) and all(status == "full_rank" for status in inherited_statuses) and bq_status == "full_rank":
        return "fits_estimable"
    return "source_fit_undefined"


def _fit_expected(fold: Mapping[str, Any], requested: bool) -> dict[str, Any]:
    categories = fold["categories"]
    if not requested:
        return {"K": len(categories), "column_names": list(num.bq_column_names(categories)) if categories else [], "status": "not_requested_smoke"}
    fit = fold["fit"]
    if fit is None:
        return {"K": 0, "status": "no_source_rows_or_columns"}
    return {"K": len(categories), "column_names": list(fit.column_names), "n_rows": fit.n_rows, "p_columns": fit.p_columns,
            "rank": fit.rank, "nominal_df": fit.nominal_df, "tau": fit.tau, "sigma_max": fit.sigma_max,
            "source_column_norms": list(fit.column_norms), "singular_values": list(fit.singular_values),
            "beta": list(fit.beta) if fit.beta is not None else None,
            "beta_basis": "original_unscaled_declared_columns", "status": fit.status}


def _summary(stratum: Mapping[str, Any], ref: Mapping[str, Any], out_units: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    units = ref["snapshot"]["unit_rows"]
    an, neuron = int(stratum["AN"]), str(stratum["neuron"])
    rows = [row for row in units if int(row["AN"]) == an and str(row["neuron"]) == neuron]
    selected = [row for row in rows if ref["units"][str(row["target_unit_id"])]["status"] == "scored"]
    requested = sum(bool(out_units[str(row["target_unit_id"])].get("requested")) for row in rows)
    n, expected = len(selected), int(stratum["expected_units"])
    result = {"stratum_id": str(stratum["stratum_id"]), "AN": an, "neuron": neuron, "expected_units": expected,
              "requested_units": requested, "unrequested_units": expected - requested, "complete_estimable_units": n,
              "undefined_units": requested - n, "coverage": {"n": n, "expected": expected},
              "status": "complete_domain" if n else "empty_common_domain"}
    stat_keys = ("primary_mean_contrast", "secondary_median_contrast", "secondary_range_contrast", "contrast_sign_counts",
                 "mean_loss", "secondary_mean_contrast", "psi_C_range", "psi_C_squared_range", "psi_F_range",
                 "psi_F_target_weighted_population_variance", "exact_constant_psi_F")
    if not n:
        result.update({key: None for key in stat_keys})
        return result
    vals = {key: [ref["units"][str(row["target_unit_id"])]["contrasts"][key] for row in selected] for key in PRIMARY + SECONDARY}
    mean = lambda xs: math.fsum(float(value) for value in xs) / len(xs)
    result["primary_mean_contrast"] = {key: mean(vals[key]) for key in PRIMARY}
    result["secondary_mean_contrast"] = {key: mean(vals[key]) for key in SECONDARY}
    result["secondary_median_contrast"] = {}
    result["secondary_range_contrast"] = {}
    result["contrast_sign_counts"] = {}
    for key in PRIMARY:
        ordered = sorted(float(value) for value in vals[key])
        middle = len(ordered) // 2
        result["secondary_median_contrast"][key] = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
        result["secondary_range_contrast"][key] = {"min": ordered[0], "max": ordered[-1]}
        raw = [out_units[str(row["target_unit_id"])]["contrasts"][key] for row in selected]
        result["contrast_sign_counts"][key] = {"negative": sum(value < 0.0 for value in raw),
                                                "zero": sum(value == 0.0 for value in raw),
                                                "positive": sum(value > 0.0 for value in raw)}
    result["mean_loss"] = {model: mean([ref["units"][str(row["target_unit_id"])]["losses"][model] for row in selected]) for model in MODELS}
    features, weights, ys, pairs = [], [], [], []
    for unit_row in selected:
        fold = ref["folds"][str(unit_row["target_unit_id"])]
        for episode_id in ref["units"][str(unit_row["target_unit_id"])]["target_ids"]:
            states = fold["target_states"][episode_id]
            features.append(states)
            weights.append(float(fold["target_weights"][episode_id]) / n)
            ys.append(float(states["F"].psi))
            state = states["F"]
            pairs.append((state.sign, state.u_tilde * state.u_tilde / state.s2) if state.u_tilde is not None and state.s2 is not None and state.s2 > 0 else None)
    cs = [float(row["C"].psi) for row in features]
    c2 = [value * value for value in cs]
    total = math.fsum(weights)
    center = math.fsum(w * value for w, value in zip(weights, ys)) / total
    result["psi_C_range"] = {"min": min(cs), "max": max(cs)}
    result["psi_C_squared_range"] = {"min": min(c2), "max": max(c2)}
    result["psi_F_range"] = {"min": min(ys), "max": max(ys)}
    result["psi_F_target_weighted_population_variance"] = math.fsum(w * (value - center) ** 2 for w, value in zip(weights, ys)) / total
    result["exact_constant_psi_F"] = (all(pair == pairs[0] for pair in pairs[1:]) if pairs and all(pair is not None for pair in pairs) else None)
    return result


def reconcile(manifest: Mapping[str, Any], snapshot: Mapping[str, Any], plan: Mapping[str, Any], observed: Mapping[str, Any]) -> dict[str, Any]:
    checks = _Checks()
    required = {"schema", "phase", "provenance", "snapshot_binding", "block_rows", "episode_rows", "source_fold_rows", "record_rows", "unit_rows", "stratum_rows", "numeric_discrepancies"}
    checks.add("document", "top_level", "missing_required", [], sorted(required - set(observed)))
    checks.add("document", "provenance_type", "type", True, isinstance(observed.get("provenance"), Mapping))
    checks.add("document", "numeric_discrepancies_type", "type", True, isinstance(observed.get("numeric_discrepancies"), list))
    entries = {str(row["role"]): row for row in manifest["frozen_inputs"]}
    binding = {"results": entries["authoritative_frozen_result_snapshot"]["path"],
               "results_sha256": entries["authoritative_frozen_result_snapshot"]["sha256"],
               "source_plan": entries["canonical_metadata_source_plan"]["path"],
               "source_plan_sha256": entries["canonical_metadata_source_plan"]["sha256"],
               "inherited_models": list(INHERITED), "new_model": "BQ"}
    checks.tree("document", "snapshot_binding", "snapshot_binding", binding, observed.get("snapshot_binding"))
    checks.add("document", "schema", "schema", "toyoshima_current_quadratic_results_v1", observed.get("schema"))
    phase = str(observed.get("phase"))
    checks.add("document", "phase", "phase", phase in ("smoke", "full"), True)
    old_units = _index(snapshot["unit_rows"], "target_unit_id", "snapshot.unit_rows")
    old_folds = _index(snapshot["source_fold_rows"], "target_unit_id", "snapshot.source_fold_rows")
    old_episodes = _index(snapshot["episode_rows"], "episode_id", "snapshot.episode_rows")
    old_records = _index(snapshot["record_rows"], "record_neuron_id", "snapshot.record_rows")
    old_strata = _index(snapshot["stratum_rows"], "stratum_id", "snapshot.stratum_rows")
    out_units = _index(observed.get("unit_rows", ()), "target_unit_id", "results.unit_rows")
    out_folds = _index(observed.get("source_fold_rows", ()), "target_unit_id", "results.source_fold_rows")
    out_episodes = _index(observed.get("episode_rows", ()), "episode_id", "results.episode_rows")
    out_records = _index(observed.get("record_rows", ()), "record_neuron_id", "results.record_rows")
    out_strata = _index(observed.get("stratum_rows", ()), "stratum_id", "results.stratum_rows")
    for section, expected, actual in (("unit", set(old_units), set(out_units)), ("fold", set(old_folds), set(out_folds)),
                                      ("episode", set(old_episodes), set(out_episodes)), ("record", set(old_records), set(out_records)),
                                      ("stratum", set(old_strata), set(out_strata))):
        checks.add("identity", section + "_ids", "set", sorted(expected), sorted(actual))
    checks.tree("snapshot", "block_rows", "block_rows", snapshot["block_rows"], observed.get("block_rows"))
    requested = {identifier: phase == "full" or str(row["animal"]) in ("1", "15", "17", "23") for identifier, row in old_units.items()}
    ref = _build_reference(snapshot, plan, requested)
    discrepancies = observed.get("numeric_discrepancies")
    if isinstance(discrepancies, list):
        for index, item in enumerate(discrepancies):
            identifier = str(item.get("episode_id")) if isinstance(item, Mapping) else f"#{index}"
            if not isinstance(item, Mapping):
                checks.add("diagnostic", identifier, "entry", "object", item)
                continue
            episode = out_episodes.get(identifier, {})
            canonical = episode.get("models", {}).get("BQ", {}).get("prediction") if isinstance(episode.get("models"), Mapping) else None
            helper = item.get("helper_prediction")
            checks.add("diagnostic", identifier, "target_unit_id", episode.get("target_unit_id"), item.get("target_unit_id"))
            checks.add("diagnostic", identifier, "canonical_prediction", canonical, item.get("canonical_prediction"), numeric=True)
            finite_helper = isinstance(helper, (int, float)) and not isinstance(helper, bool) and math.isfinite(float(helper))
            checks.add("diagnostic", identifier, "helper_finite", True, finite_helper)
            if finite_helper and isinstance(canonical, (int, float)) and not isinstance(canonical, bool) and math.isfinite(float(canonical)):
                threshold = ABS_TOL * max(1.0, abs(float(canonical)))
                checks.add("diagnostic", identifier, "discrepancy_exceeds_threshold", True, abs(float(helper) - float(canonical)) > threshold)
    for identifier, unit in old_units.items():
        checks.add("unit", identifier, "requested", requested[identifier], out_units.get(identifier, {}).get("requested"))
        fold, out_fold = ref["folds"][identifier], out_folds.get(identifier, {})
        for key, value in (("target_unit_id", identifier), ("target_animal", fold["target_animal"]), ("AN", fold["AN"]),
                           ("neuron", fold["neuron"]), ("heldout_record_ids_all_AN", fold["heldout_record_ids_all_AN"]),
                           ("eligible_donor_animals", list(fold["eligible_donors"])), ("eligible_donor_count", len(fold["eligible_donors"])),
                           ("eligible_source_episode_count", len(fold["slots"])), ("excluded_donors", fold["excluded_donors"])):
            checks.tree("fold", identifier, key, value, out_fold.get(key))
        checks.tree("fold", identifier, "source_episode_weights", fold["source_episode_weights"], out_fold.get("source_episode_weights"))
        checks.tree("fold", identifier, "category_support", fold["category_support"], out_fold.get("category_support"))
        checks.add("fold", identifier, "requested", requested[identifier], out_fold.get("requested"))
        checks.tree("fold", identifier, "source_ranges", fold["source_ranges"], out_fold.get("source_ranges"), numeric=True)
        checks.tree("fold", identifier, "target_ranges", fold["target_ranges"], out_fold.get("target_ranges"), numeric=True)
        for model in INHERITED:
            checks.tree("fit", identifier, f"fits.{model}", old_folds[identifier].get("fits", {}).get(model), out_fold.get("fits", {}).get(model))
        expected_fit = _fit_expected(fold, requested[identifier])
        actual_fit = out_fold.get("fits", {}).get("BQ", {})
        checks.tree("fit", identifier, "fits.BQ", expected_fit, {key: actual_fit.get(key) for key in expected_fit}, numeric=True)
        inherited_statuses = tuple(old_folds[identifier].get("fits", {}).get(model, {}).get("status") for model in INHERITED)
        expected_fold_status = _fold_status(requested[identifier], inherited_statuses, expected_fit.get("status"))
        checks.add("fold", identifier, "status", expected_fold_status, out_fold.get("status"))

        unit_ref = ref["units"][identifier]
        out_unit = out_units.get(identifier, {})
        checks.add("unit", identifier, "status", unit_ref["status"], out_unit.get("status"))
        checks.tree("unit", identifier, "expected_record_ids", list(unit["expected_record_ids"]), out_unit.get("expected_record_ids"))
        old_losses = _old_losses(unit)
        checks.tree("unit", identifier, "snapshot_losses", old_losses, out_unit.get("snapshot_losses"))
        checks.add("unit", identifier, "scored_episode_count", len(unit_ref["target_ids"]) if unit_ref["status"] == "scored" else 0, out_unit.get("scored_episode_count"))
        if unit_ref["losses"] is None:
            checks.add("unit", identifier, "losses", None, out_unit.get("losses"))
            checks.add("unit", identifier, "contrasts", None, out_unit.get("contrasts"))
        else:
            actual_losses = out_unit.get("losses", {})
            for model in INHERITED:
                checks.add("unit", identifier, f"losses.{model}", unit_ref["losses"][model], actual_losses.get(model))
            checks.add("unit", identifier, "losses.BQ", unit_ref["losses"]["BQ"], actual_losses.get("BQ"), numeric=True)
            checks.tree("unit", identifier, "contrasts", unit_ref["contrasts"], out_unit.get("contrasts"), numeric=True)
            identity = unit_ref["contrasts"]["Q_noH"] + unit_ref["contrasts"]["H_vs_Q"]
            checks.add("identity", identifier, "H_noP=Q_noH+H_vs_Q", unit_ref["contrasts"]["H_noP"], identity, numeric=True)

    for episode_id, old in old_episodes.items():
        out = out_episodes.get(episode_id, {})
        unit_id = str(old["target_unit_id"])
        unit_ref = ref["units"][unit_id]
        for key in ("episode_id", "target_unit_id", "animal", "AN", "neuron", "record_id", "anchor_index", "block_refs", "target_weight_exact"):
            checks.add("episode", episode_id, key, old.get(key), out.get(key))
        episode_status = unit_ref["status"] if unit_ref["status"] in ("scored", "not_requested_smoke") else "unsupported_target_unit"
        checks.add("episode", episode_id, "target_status", episode_status, out.get("target_status"))
        checks.tree("episode", episode_id, "snapshot_models", _old_models(old), out.get("snapshot_models"))
        models = out.get("models", {})
        if unit_ref["status"] == "scored":
            for model in INHERITED:
                source = old["models"][model]
                actual = models.get(model, {})
                for key in ("status", "prediction", "loss", "weighted_leverage"):
                    checks.add("episode", episode_id, f"models.{model}.{key}", source.get(key), actual.get(key))
            expected_pred = unit_ref["predictions"][episode_id]
            bq = models.get("BQ", {})
            checks.add("episode", episode_id, "models.BQ.status", "scored", bq.get("status"))
            checks.add("episode", episode_id, "models.BQ.prediction", expected_pred.prediction, bq.get("prediction"), numeric=True)
            checks.add("episode", episode_id, "models.BQ.loss", unit_ref["episode_losses"][episode_id], bq.get("loss"), numeric=True)
            checks.add("episode", episode_id, "models.BQ.weighted_leverage", expected_pred.leverage, bq.get("weighted_leverage"), numeric=True)
            if bq.get("weighted_leverage") is None:
                checks.add("episode", episode_id, "models.BQ.leverage_status_nonempty", True, bool(bq.get("leverage_status")))
        else:
            for model in MODELS:
                actual = models.get(model, {})
                for key in ("status", "prediction", "loss", "weighted_leverage", "leverage_status"):
                    expected = episode_status if key in ("status", "leverage_status") else None
                    checks.add("episode", episode_id, f"models.{model}.{key}", expected, actual.get(key))

    for record_key, old in old_records.items():
        out = out_records.get(record_key, {})
        unit_id = str(old["target_unit_id"])
        unit_ref = ref["units"][unit_id]
        for key in ("record_neuron_id", "target_unit_id", "record_id", "animal", "AN", "neuron", "expected_anchor_ids"):
            checks.add("record", record_key, key, old.get(key), out.get(key))
        old_loss = old.get("losses")
        snapshot_loss = {model: old_loss[model] for model in INHERITED} if isinstance(old_loss, Mapping) and all(model in old_loss for model in INHERITED) else None
        checks.tree("record", record_key, "snapshot_losses", snapshot_loss, out.get("snapshot_losses"))
        checks.add("record", record_key, "status", unit_ref["status"], out.get("status"))
        if unit_ref["status"] == "scored":
            actual = out.get("losses", {})
            for model in INHERITED:
                checks.add("record", record_key, f"losses.{model}", float(old_loss[model]), actual.get(model))
            checks.add("record", record_key, "losses.BQ", unit_ref["record_losses"][str(old["record_id"])], actual.get("BQ"), numeric=True)
        else:
            checks.add("record", record_key, "losses", None, out.get("losses"))

    for stratum_id, old in old_strata.items():
        expected = _summary(old, ref, out_units)
        checks.tree("stratum", stratum_id, "summary", expected, out_strata.get(stratum_id), numeric=True)

    old_domain = sorted((key for key, row in old_units.items() if row.get("status") == "scored"), key=lambda key: (int(old_units[key]["animal"]), int(old_units[key]["AN"]), NEURONS.index(str(old_units[key]["neuron"]))))
    new_domain = sorted((key for key, row in ref["units"].items() if row["status"] == "scored"), key=lambda key: (int(old_units[key]["animal"]), int(old_units[key]["AN"]), NEURONS.index(str(old_units[key]["neuron"]))))
    excluded = []
    for key in old_domain:
        if key not in new_domain:
            fit = ref["folds"][key]["fit"]
            excluded.append({"target_unit_id": key, "unit_status": ref["units"][key]["status"],
                             "fit_status": fit.status if fit else "no_source_rows_or_columns",
                             "rank": fit.rank if fit else None, "tau": fit.tau if fit else None,
                             "singular_values": list(fit.singular_values) if fit else None})
    fold_diagnostics = []
    for key, fold in ref["folds"].items():
        source_ranges, target_ranges = fold["source_ranges"], fold["target_ranges"]
        outside = {}
        for column in ("psi_C", "psi_C_squared", "psi_F"):
            if source_ranges is None or target_ranges is None:
                outside[column] = None
            else:
                source_range, target_range = source_ranges[column], target_ranges[column]
                outside[column] = (target_range["min"] < source_range["min"] or target_range["max"] > source_range["max"])
        fit = fold["fit"]
        fold_diagnostics.append({
            "target_unit_id": key,
            "source_ranges": source_ranges,
            "target_ranges": target_ranges,
            "outside_source_range": outside,
            "BQ_fit": {
                "status": fit.status if fit else ("not_requested_smoke" if not requested[key] else "no_source_rows_or_columns"),
                "rank": fit.rank if fit else None,
                "tau": fit.tau if fit else None,
                "singular_values": list(fit.singular_values) if fit else None,
            },
        })
    return {"schema": "toyoshima_current_quadratic_reconciliation_v1",
            "status": "PASS" if not checks.total else "MISMATCH", "phase": phase,
            "checked": dict(checks.counts), "mismatch_total": checks.total, "mismatches": checks.mismatches,
            "domain": {"old_scored_ids": old_domain, "new_common_ids": new_domain,
                       "old_count": len(old_domain), "new_count": len(new_domain), "excluded_old_scored": excluded},
            "fold_diagnostics": fold_diagnostics}


def _load(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {str(row["role"]): row for row in manifest.get("frozen_inputs", ())}
    def read(role: str) -> dict[str, Any]:
        entry = entries.get(role)
        if entry is None:
            raise ReconciliationError(f"manifest missing input role {role}")
        item = Path(str(entry["path"]))
        path = item if item.is_absolute() else ROOT / item
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != str(entry["sha256"]):
            raise ReconciliationError(f"frozen input SHA mismatch: {path}")
        return json.loads(raw)
    return manifest, read("authoritative_frozen_result_snapshot"), read("canonical_metadata_source_plan")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toyoshima-current-quadratic-reconcile")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args(argv)
    try:
        manifest, snapshot, plan = _load(Path(args.manifest))
        observed = json.loads(Path(args.results).read_text(encoding="utf-8"))
        report = reconcile(manifest, snapshot, plan, observed)
    except (OSError, ValueError, KeyError, TypeError, ReconciliationError, num.ReferenceError) as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
