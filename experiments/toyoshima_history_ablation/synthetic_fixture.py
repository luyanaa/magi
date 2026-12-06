"""Serialized synthetic fixture for the history-ablation production pipeline.

The fixture uses the same JSON row formats as the frozen snapshot so the real
loader, canonical-metadata resolver, BH fit, scoring and aggregation run
unchanged. It is not a mock object and does not read real snapshot values.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any

F = Fraction
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")


def _text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _block(record: dict[str, Any], neuron: str, anchor: int | None, name: str, psi: Fraction | None, status: str = "supported") -> dict[str, Any]:
    anchor_text = "" if anchor is None else f"anchor={anchor}|"
    block_id = f"record={record['sample_id']}|{anchor_text}neuron={neuron}|block={name}"
    if status != "supported" or psi is None:
        return {
            "block_id": block_id, "record_id": str(record["sample_id"]), "animal": str(record["animal"]),
            "AN": int(record["anesthesia"]), "neuron": neuron, "anchor_index": anchor, "block": name,
            "frame_bounds": [0, 1], "cycle_interval": [0, 3],
            "cycle_frame_bounds": [[0, 1], [1, 2], [2, 3]], "cycle_centers_exact": ["1/2", "3/2", "5/2"],
            "cycle_means_exact": None, "contrast_coefficients_exact": ["1/1", "-2/1", "1/1"],
            "U_tilde_exact": None, "s2_exact": None, "sign": None, "psi": None,
            "finite_counts_by_cycle": None, "exact_constant_pair": None, "status": status,
        }
    return {
        "block_id": block_id, "record_id": str(record["sample_id"]), "animal": str(record["animal"]),
        "AN": int(record["anesthesia"]), "neuron": neuron, "anchor_index": anchor, "block": name,
        "frame_bounds": [0, 1], "cycle_interval": [0, 3],
        "cycle_frame_bounds": [[0, 1], [1, 2], [2, 3]], "cycle_centers_exact": ["1/2", "3/2", "5/2"],
        "cycle_means_exact": ["1/2", "3/2", "5/2"], "contrast_coefficients_exact": ["1/1", "-2/1", "1/1"],
        "U_tilde_exact": _text(psi), "s2_exact": "1/1", "sign": 1 if psi > 0 else (-1 if psi < 0 else 0),
        "psi": float(psi), "finite_counts_by_cycle": [1, 1, 1],
        "exact_constant_pair": [1 if psi > 0 else (-1 if psi < 0 else 0), _text(psi * psi)], "status": "supported",
    }


def _episode(record: dict[str, Any], neuron: str, anchor: int, psi_f: Fraction | None, target_unit_id: str, weight: Fraction | None, models: dict[str, Any] | None) -> dict[str, Any]:
    anchor_text = f"anchor={anchor}"
    return {
        "episode_id": f"record={record['sample_id']}|{anchor_text}|neuron={neuron}",
        "target_unit_id": target_unit_id, "animal": str(record["animal"]), "AN": int(record["anesthesia"]),
        "neuron": neuron, "record_id": str(record["sample_id"]), "anchor_index": anchor,
        "block_refs": {
            "P": f"record={record['sample_id']}|neuron={neuron}|block=P",
            "H": f"record={record['sample_id']}|anchor={anchor}|neuron={neuron}|block=H",
            "C": f"record={record['sample_id']}|anchor={anchor}|neuron={neuron}|block=C",
            "F": f"record={record['sample_id']}|anchor={anchor}|neuron={neuron}|block=F",
        },
        "target_weight_exact": _text(weight),
        "psi_F_exact_constant_pair": None if psi_f is None else [1 if psi_f > 0 else (-1 if psi_f < 0 else 0), _text(psi_f * psi_f)],
        "models": models or {model: {"status": "unsupported_target_unit", "prediction": None, "loss": None, "weighted_leverage": None} for model in ("B0", "B1", "B2", "B3")},
    }


def _plan_record(record_id: str, animal: str, anesthesia: int, anchor_count: int) -> dict[str, Any]:
    return {
        "sample_id": record_id, "animal": animal, "anesthesia": anesthesia,
        "animal_an_unit_id": f"animal={animal}|AN={anesthesia}",
        "expected_repeats_record_ids": [], "frames": 6000, "N": anchor_count + 12,
        "first_frame": 0.0, "half_period_frames": 1.0, "anchor_count": anchor_count,
    }


def build_fixture(directory: str | Path) -> dict[str, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = [
        _plan_record("1", "1", 0, 2), _plan_record("2", "1", 0, 1), _plan_record("6", "1", 1, 1),
        _plan_record("3", "2", 0, 2), _plan_record("4", "2", 0, 1), _plan_record("5", "3", 0, 2),
        _plan_record("7", "5", 0, 1), _plan_record("8", "5", 0, 1), _plan_record("9", "4", 0, 1),
        _plan_record("10", "6", 0, 1), _plan_record("12", "8", 0, 1),
    ]
    by_id = {record["sample_id"]: record for record in records}
    repeats = {
        "1|0": ["1", "2"], "1|1": ["6"], "2|0": ["3", "4"], "3|0": ["5"],
        "4|0": ["9"], "5|0": ["7", "8"], "6|0": ["10"], "8|0": ["12"],
    }
    plan = {
        "schema": "toyoshima_state_sufficiency_metadata_source_plan_v1",
        "status": "SYNTHETIC_FIXTURE",
        "records": records,
        "cohort": {
            "record_ids": [record["sample_id"] for record in records], "record_count": len(records),
            "distinct_animals": 7, "animal_an_units": 8, "record_anchor_count": 14,
            "expected_record_repeats_by_animal_an": repeats,
            "literal_primary_order": list(NEURONS), "record_neuron_slots": 5,
            "episode_neuron_slots": 34, "animal_an_neuron_units": 4, "anesthesia_neuron_strata": 4,
        },
    }
    # Source values: one donor set shared by all four neuron folds.
    source_records = [by_id["3"], by_id["3"], by_id["4"], by_id["5"], by_id["5"]]
    source_anchors = [0, 1, 0, 0, 1]
    source_c = {
        "ASEL": [F(1, 4), F(1, 2), F(3, 4), F(1, 8), F(1)],
        "ASER": [F(1, 4), F(1, 2), F(3, 4), F(1, 8), F(1)],
        "BAGL": [F(1, 4), F(1, 2), F(3, 4), F(1, 8), F(1)],
        "BAGR": [F(1, 4), F(1, 2), F(3, 4), F(1, 8), F(1)],
    }
    source_h = {
        "ASEL": [F(1, 2), F(1), F(-1, 2), F(1, 4), F(-1)],
        "ASER": [F(1, 2), F(1), F(-1, 2), F(1, 4), F(-1)],
        "BAGL": [F(9, 4), F(5, 2), F(11, 4), F(17, 8), F(3)],
        "BAGR": [F(1, 2), F(1), F(-1, 2), F(1, 4), F(-1)],
    }
    source_f = {
        "ASEL": [F(1, 4), F(0), F(11, 4), F(3, 8), F(4)],
        "ASER": [F(1, 4), F(0), F(11, 4), F(3, 8), F(4)],
        "BAGL": [F(1, 4), F(0), F(11, 4), F(3, 8), F(4)],
        "BAGR": [F(1, 4), F(0), F(11, 4), F(3, 8), F(4)],
    }
    blocks: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    weight_entries = [
        ("record=3|anchor=0|neuron={n}", "3", "2", 0, F(1, 8)),
        ("record=3|anchor=1|neuron={n}", "3", "2", 1, F(1, 8)),
        ("record=4|anchor=0|neuron={n}", "4", "2", 0, F(1, 4)),
        ("record=5|anchor=0|neuron={n}", "5", "3", 0, F(1, 4)),
        ("record=5|anchor=1|neuron={n}", "5", "3", 1, F(1, 4)),
    ]
    # Every source neuron needs P/H/C/F for its donor records; record 8 P is missing.
    for neuron in NEURONS:
        ci, hi, fi = source_c[neuron], source_h[neuron], source_f[neuron]
        seen_p: set[str] = set()
        for index, (record, anchor) in enumerate(zip(source_records, source_anchors)):
            unit_id = f"animal={record['animal']}|AN=0|neuron={neuron}"
            if record["sample_id"] not in seen_p:
                blocks.append(_block(record, neuron, None, "P", F(1, 2)))
                seen_p.add(record["sample_id"])
            for name, value in (("H", hi[index]), ("C", ci[index]), ("F", fi[index])):
                blocks.append(_block(record, neuron, anchor, name, value))
            episodes.append(_episode(record, neuron, anchor, fi[index], unit_id, None, None))
        record8 = by_id["8"]
        blocks.append(_block(record8, neuron, None, "P", None, "missing_label"))
        for name, value in (("H", F(1, 2)), ("C", F(1, 4)), ("F", F(1, 4))):
            blocks.append(_block(record8, neuron, 0, name, value))
        episodes.append(_episode(record8, neuron, 0, F(1, 4), f"animal=5|AN=0|neuron={neuron}", None, None))
    target_specs = [
        ("1", "ASEL", 0, F(1, 2), F(1, 4), F(1), F(1, 4)),
        ("1", "ASEL", 1, F(1, 4), F(1, 2), F(-1, 2), F(1, 4)),
        ("2", "ASEL", 0, F(3, 4), F(-1, 4), F(2), F(1, 2)),
        ("9", "ASER", 0, F(0), F(1, 2), F(1, 4), F(1)),
        ("10", "BAGL", 0, F(1, 2), F(1, 4), F(1, 2), F(1)),
        ("12", "BAGR", 0, F(1, 2), F(1, 2), None, F(1)),
    ]
    target_p_seen: set[tuple[str, str]] = set()
    for record_id, neuron, anchor, c_value, h_value, f_value, weight in target_specs:
        record = by_id[record_id]
        unit_id = f"animal={record['animal']}|AN=0|neuron={neuron}"
        key = (record_id, neuron)
        if key not in target_p_seen:
            blocks.append(_block(record, neuron, None, "P", F(1, 2)))
            target_p_seen.add(key)
        blocks.append(_block(record, neuron, anchor, "H", h_value))
        blocks.append(_block(record, neuron, anchor, "C", c_value))
        if f_value is None:
            blocks.append(_block(record, neuron, anchor, "F", None, "missing_label"))
        else:
            blocks.append(_block(record, neuron, anchor, "F", f_value))
        models = None
        if record_id in ("1", "2"):
            loss_map = {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}
            models = {
                model: {"status": "scored", "prediction": float(f_value) + math.sqrt(loss), "loss": loss, "weighted_leverage": 0.5}
                for model, loss in loss_map.items()
            }
        episodes.append(_episode(record, neuron, anchor, f_value, unit_id, weight, models))
    # Add the target unit metadata rows for the four units.
    units = [
        ("animal=1|AN=0|neuron=ASEL", "1", 0, "ASEL", ["1", "2"], {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}, "scored"),
        ("animal=4|AN=0|neuron=ASER", "4", 0, "ASER", ["9"], None, "unsupported_target_unit"),
        ("animal=6|AN=0|neuron=BAGL", "6", 0, "BAGL", ["10"], None, "unsupported_target_unit"),
        ("animal=8|AN=0|neuron=BAGR", "8", 0, "BAGR", ["12"], None, "unsupported_target_unit"),
    ]
    unit_rows = [
        {"target_unit_id": unit_id, "animal": animal, "AN": an, "neuron": neuron,
         "expected_record_ids": expected, "requested": True, "complete_estimable": losses is not None,
         "losses": losses, "status": status}
        for unit_id, animal, an, neuron, expected, losses, status in units
    ]
    record_rows = []
    for record_id, neuron, anchors, losses in (
        ("1", "ASEL", ["0", "1"], {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}),
        ("2", "ASEL", ["0"], {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}),
        ("9", "ASER", ["0"], None), ("10", "BAGL", ["0"], None), ("12", "BAGR", ["0"], None),
    ):
        record_rows.append({
            "record_neuron_id": f"record={record_id}|neuron={neuron}",
            "target_unit_id": f"animal={by_id[record_id]['animal']}|AN=0|neuron={neuron}",
            "record_id": record_id, "animal": by_id[record_id]["animal"], "AN": 0, "neuron": neuron,
            "expected_anchor_ids": anchors, "losses": losses,
            "status": "scored" if losses is not None else "unsupported_target_unit",
        })
    fits_full = {
        model: {"K": 1, "n_rows": 5, "p_columns": 1 + ("psi_C", "psi_P", "psi_H")[:i].__len__(),
                "rank": 1 + ("psi_C", "psi_P", "psi_H")[:i].__len__(),
                "nominal_df": 5 - (1 + ("psi_C", "psi_P", "psi_H")[:i].__len__()),
                "tau": 1e-15, "sigma_max": 1.0, "source_column_norms": [], "singular_values": [],
                "beta": [], "beta_basis": "original_unscaled_declared_columns", "status": "full_rank"}
        for i, model in enumerate(("B0", "B1", "B2", "B3"))
    }
    fits_bagl = dict(fits_full)
    fits_bagl["B3"] = {**fits_full["B3"], "rank": 3, "nominal_df": 1, "status": "rank_deficient", "beta": None}
    heldout = {"chrom": [], "1": ["1", "2", "6"], "4": ["9"], "6": ["10"], "8": ["12"]}
    folds = []
    for unit_id, animal, an, neuron, expected, losses, status in units:
        fits = fits_bagl if neuron == "BAGL" else fits_full
        folds.append({
            "target_unit_id": unit_id, "target_animal": animal, "AN": an, "neuron": neuron,
            "requested": True, "heldout_record_ids_all_AN": heldout[animal],
            "source_pool_record_ids": [record["sample_id"] for record in records],
            "eligible_donor_animals": ["2", "3"], "eligible_donor_count": 2,
            "eligible_source_episode_count": 5,
            "excluded_donors": [{"animal": "5", "expected_record_ids": ["7", "8"], "reason": ["missing_label"], "unsupported_episode_ids": [f"record=8|anchor=0|neuron={neuron}"]}],
            "source_episode_weights": [
                {"episode_id": pattern.format(n=neuron), "record_id": record_id, "anchor_index": anchor, "animal": donor, "weight_exact": _text(weight)}
                for pattern, record_id, donor, anchor, weight in weight_entries
            ],
            "category_support": [{"s_C": 1, "episode_rows": 5, "exact_weight_mass": "1/1", "contributing_donor_animals": ["2", "3"], "distinct_donor_animal_count": 2}],
            "fits": fits,
            "source_ranges": {"psi_C": {"min": -0.5, "max": 1.0}, "psi_H": {"min": -1.0, "max": 3.0}, "psi_P": {"min": 0.0, "max": 0.0}, "psi_F": {"min": -2.0, "max": 4.0}},
            "target_ranges": None,
            "status": "source_fit_undefined" if neuron == "BAGL" else "fits_estimable",
        })
    strata = [
        {"stratum_id": f"AN=0|neuron={neuron}", "AN": 0, "neuron": neuron, "expected_units": 1}
        for neuron in NEURONS
    ]
    snapshot = {
        "schema": "toyoshima_state_sufficiency_results_v1", "phase": "synthetic",
        "provenance": {"study": "synthetic fixture", "no_causal_or_no_memory_inference": True},
        "block_rows": blocks, "episode_rows": episodes, "source_fold_rows": folds,
        "record_rows": record_rows, "unit_rows": unit_rows, "stratum_rows": strata,
    }
    results_path = directory / "results.json"
    plan_path = directory / "source_plan.json"
    results_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema": "toyoshima_history_ablation_input_plan_v1", "status": "SYNTHETIC_FIXTURE",
        "frozen_inputs": [
            {"role": "authoritative_frozen_result_snapshot", "path": str(results_path), "sha256": _sha(results_path)},
            {"role": "canonical_metadata_source_plan", "path": str(plan_path), "sha256": _sha(plan_path)},
        ],
        "snapshot_semantics": {"counts": {
            "block_rows": len(blocks), "episode_rows": len(episodes), "record_neuron_rows": len(record_rows),
            "source_fold_rows": len(folds), "unit_rows": len(unit_rows), "stratum_rows": len(strata),
        }},
    }
    manifest_path = directory / "input_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest_path, "results": results_path, "source_plan": plan_path}
