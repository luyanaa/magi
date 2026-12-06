"""Pinned read-only inputs and support metadata for the source-sensitivity audit."""

import hashlib
import json
from pathlib import Path

CLASSES = (-1, 0, 1)


ROOT = Path(__file__).resolve().parents[3]
PIN_PATH = ROOT / "experiments/toyoshima_source_sensitivity/audit/frozen_baseline_hashes.json"
STATIC_METADATA_PATH = ROOT / "experiments/toyoshima_source_sensitivity/audit/frozen_support_metadata.json"
SOURCE_RESULTS_PATH = ROOT / "experiments/toyoshima_direction_consistency/results.json"
BASELINE_RESULTS_PATH = ROOT / "experiments/toyoshima_conditional_history/revision_2/results.json"


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pinned_hashes(pin_manifest=None):
    manifest = _read_json(pin_manifest or PIN_PATH)
    checked = {}
    for section in ("frozen_revision_2", "pinned_cached_source_artifacts"):
        for name, artifact in manifest[section].items():
            path = ROOT / artifact["path"]
            actual = sha256_file(path)
            if actual != artifact["sha256"]:
                raise ValueError(f"pinned artifact hash mismatch: {artifact['path']}")
            checked[artifact["path"]] = actual
    return {"algorithm": "sha256", "checked": checked}


def _complete_states(row):
    states = row.get("states", {})
    return all(states.get(key) in CLASSES for key in ("S0", "S1", "S2"))


def _numeric_ids(values):
    return sorted({str(value) for value in values}, key=lambda value: int(value))


def _m0_by_stratum(baseline):
    output = {}
    for summary in baseline["stratum_summaries"]:
        key = (int(summary["anesthesia"]), summary["neuron"])
        if key in output:
            raise ValueError(f"duplicate baseline stratum: {key}")
        output[key] = [str(unit_id) for unit_id in summary["primary_paired"]["unit_ids"]]
    return output


def load_frozen_metadata():
    """Verify old pins, cohort shapes, donor membership, and frozen M0 only.

    This adapter does not derive any source deletion, M*, prediction, or risk.
    """
    hash_check = verify_pinned_hashes()
    source = _read_json(SOURCE_RESULTS_PATH)
    baseline = _read_json(BASELINE_RESULTS_PATH)
    static = _read_json(STATIC_METADATA_PATH)

    if source.get("phase") != "full" or source.get("status") != "FULL_COMPLETED":
        raise ValueError("pinned source cache must be the full completed run")
    triples = source["triple_rows"]
    triple_map = {}
    for row in triples:
        key = (str(row["record_id"]), row["neuron"])
        if key in triple_map:
            raise ValueError(f"duplicate cached triple: {key}")
        triple_map[key] = row

    fold_map = {}
    fold_donors = {}
    for fold in source["source_folds"]:
        fold_id = fold["fold_id"]
        if fold_id in fold_map:
            raise ValueError(f"duplicate cached source fold: {fold_id}")
        fold_map[fold_id] = fold
        anesthesia = int(fold["anesthesia"])
        neuron = fold["neuron"]
        eligible = {str(animal) for animal in fold["eligible_source_animals"]}
        donor_records = {}
        for animal in eligible:
            records = [
                row for row in triples
                if str(row["animal"]) == animal
                and int(row["anesthesia"]) == anesthesia
                and row["neuron"] == neuron
                and _complete_states(row)
            ]
            if not records:
                raise ValueError(f"eligible donor has no complete matching records: {fold_id}/{animal}")
            donor_records[animal] = sorted(records, key=lambda row: int(row["record_id"]))

        cached_contributions = fold.get("source_contributions", [])
        cached_record_ids = sorted(str(row["record_id"]) for row in cached_contributions)
        rebuilt_record_ids = sorted(
            str(row["record_id"])
            for records in donor_records.values()
            for row in records
        )
        if cached_record_ids != rebuilt_record_ids:
            raise ValueError(f"cached donor record membership differs from triples: {fold_id}")
        cached_donor_ids = sorted({str(row["animal"]) for row in cached_contributions}, key=int)
        if cached_donor_ids != _numeric_ids(eligible):
            raise ValueError(f"cached donor animal membership differs from eligibility: {fold_id}")
        fold_donors[fold_id] = donor_records

    m0 = _m0_by_stratum(baseline)
    if len(m0) != 8:
        raise ValueError("baseline must retain all eight fixed strata")
    m0_total = sum(map(len, m0.values()))
    eligible_union = _numeric_ids(
        animal for fold in source["source_folds"]
        for animal in fold["eligible_source_animals"]
    )

    actual_shapes = {
        "records": len({str(row["record_id"]) for row in triples}),
        "animals": len({str(row["animal"]) for row in triples}),
        "animal_an_units": len({(str(row["animal"]), int(row["anesthesia"])) for row in triples}),
        "record_neuron_slots": len(triples),
        "animal_an_neuron_slots": len(source["unit_rows"]),
        "strata": len(source["stratum_summaries"]),
    }
    for key, value in actual_shapes.items():
        if value != static["fixed_cohort"][key]:
            raise ValueError(f"frozen cohort metadata mismatch: {key}")
    if eligible_union != static["global_eligible_source_animal_ids_numeric_order"]:
        raise ValueError("global eligible source animal union differs from its pinned metadata")
    static_m0 = {
        (int(item["anesthesia"]), item["neuron"]): item["unit_ids"]
        for item in static["m0_by_stratum"]
    }
    if m0 != static_m0 or m0_total != static["m0_unit_total"]:
        raise ValueError("frozen primary paired M0 differs from baseline results")

    return {
        "hash_check": hash_check,
        "source": source,
        "baseline": baseline,
        "triple_map": triple_map,
        "source_fold_map": fold_map,
        "fold_donors": fold_donors,
        "eligible_animal_ids": eligible_union,
        "m0_by_stratum": m0,
        "m0_total": m0_total,
        "fixed_cohort": actual_shapes,
    }
