"""Synthetic cohort fixtures for the shared baseline layer.

Used only by the permanent tests and the CLI smoke command.  Real runs never
import this module: the fixture exists so the real consumer code (the frozen
undersized pool fitter, validation scorer, selection rule and conditional
mixture) is exercised on data whose expected cross-fit partitions are known.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from experiments.toyoshima_mode_transition_round import data as old_data


def dataset(per_an: int = 5, *, windows: int = 10, seed: int = 3,
            strata: tuple[str, ...] = ("0", "1")) -> dict:
    """Build a synthetic dataset with real design rows.

    ``windows`` includes the six-window warmup, so each record contributes
    ``windows - 6`` prediction rows.
    """
    rng = np.random.default_rng(seed)
    transitions = windows - 6
    if transitions < 1:
        raise ValueError("synthetic windows must exceed the six warmup windows")
    animals: dict[str, str] = {}
    anesthesia: dict[str, str] = {}
    unit_of: dict[str, str] = {}
    geometry: dict[str, dict] = {}
    states: dict[str, dict] = {}
    supported: list[str] = []
    for stratum in strata:
        for index in range(per_an):
            animal = f"a{stratum}_{index}"
            record = f"r{animal}"
            supported.append(record)
            animals[record] = animal
            anesthesia[record] = stratum
            unit_of[record] = f"{animal}|{stratum}"
            geometry[record] = {"predictions": [
                {"current": 5 + step, "prefix_count": 6 + step, "target": 6 + step}
                for step in range(transitions)
            ]}
            Z = rng.normal(size=(windows, 2)) + 0.1 * int(stratum)
            states[record] = {
                "record_id": record,
                "animal": animal,
                "unit": unit_of[record],
                "status": old_data.STATUS_OBSERVED,
                "Z": Z,
                "window_status": [old_data.STATUS_OBSERVED] * windows,
                "boundaries": list(range(windows + 1)),
            }
    tables = {
        "cohort": list(supported),
        "supported": list(supported),
        "animals": animals,
        "anesthesia": anesthesia,
        "unit_of": unit_of,
        "geometry": geometry,
        "transition_counts": {record: transitions for record in supported},
        "records": {record: {"sample_id": record} for record in supported},
    }
    rows = old_data.build_design_rows(tables, states)
    by_record: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_record.setdefault(str(row["record_id"]), []).append(index)
    return {
        "protocol": {},
        "design": {"protocol_sha256": "synthetic", "design_sha256": "synthetic"},
        "receipt": {},
        "tables": tables,
        "states": states,
        "rows": rows,
        "rows_by_record": by_record,
        "target_row_weight": {
            record: 1.0 / (len(supported) * transitions) for record in supported
        },
        "input_identity": "synthetic",
    }


def animals(dataset: dict, anesthesia: str = "0") -> list[str]:
    tables = dataset["tables"]
    seen: list[str] = []
    for record in tables["supported"]:
        if str(tables["anesthesia"][record]) != str(anesthesia):
            continue
        animal = str(tables["animals"][record])
        if animal not in seen:
            seen.append(animal)
    return seen


def mark_missing_target(dataset: dict, animal: str, anesthesia: str = "0") -> int:
    """Mark the first design row of ``animal`` as a missing future label."""
    tables = dataset["tables"]
    records = [
        record for record in tables["supported"]
        if str(tables["animals"][record]) == str(animal)
        and str(tables["anesthesia"][record]) == str(anesthesia)
    ]
    if not records:
        raise AssertionError(f"no synthetic record for animal {animal}")
    index = dataset["rows_by_record"][records[0]][0]
    row = dataset["rows"][index]
    row["target_status"] = old_data.STATUS_NONFINITE_WINDOW
    row["status"] = old_data.STATUS_NONFINITE_WINDOW
    return index


def corrupt_window(
    dataset: dict,
    animal: str,
    window: int,
    anesthesia: str = "0",
) -> None:
    """Make one stored window non-finite and rebuild design rows honestly.

    The extraction status list is updated as well, so every origin whose own
    prefix consumes that window becomes invalid while earlier origins and every
    future label stay exactly as before.
    """
    tables = dataset["tables"]
    records = [
        record for record in tables["supported"]
        if str(tables["animals"][record]) == str(animal)
        and str(tables["anesthesia"][record]) == str(anesthesia)
    ]
    if len(records) != 1:
        raise AssertionError(f"expected one synthetic record for {animal}")
    state = dataset["states"][records[0]]
    if not 0 <= window < state["Z"].shape[0]:
        raise AssertionError("window index outside the stored record")
    state["Z"][window] = np.nan
    state["window_status"][window] = old_data.STATUS_NONFINITE_WINDOW
    dataset["rows"] = old_data.build_design_rows(tables, dataset["states"])
    dataset["rows_by_record"] = {}
    for index, row in enumerate(dataset["rows"]):
        dataset["rows_by_record"].setdefault(str(row["record_id"]), []).append(index)


def set_animal_targets(dataset: dict, animal: str, value: float, anesthesia: str = "0") -> int:
    """Rewrite one animal's future labels only, leaving every feature untouched."""
    tables = dataset["tables"]
    records = [
        record for record in tables["supported"]
        if str(tables["animals"][record]) == str(animal)
        and str(tables["anesthesia"][record]) == str(anesthesia)
    ]
    changed = 0
    for record in records:
        for index in dataset["rows_by_record"].get(record, []):
            dataset["rows"][index]["Y"] = np.full(2, float(value))
            changed += 1
    if not changed:
        raise AssertionError(f"no synthetic rows for animal {animal}")
    return changed


def mean_outer_baseline(dataset: dict, anesthesia: str, target_animal: str,
                        prior: dict | None = None) -> dict:
    """Synthetic stand-in for the prior selected full-P outer baseline.

    The real card loads the prior round's selected model; here the same
    ``Ppolicy(S)`` construction is fitted on the synthetic source set so the
    downstream mean, stack and ridge code runs unchanged.
    """
    from experiments.toyoshima_residual_cards import baseline

    tables = dataset["tables"]
    universe = baseline.an_universe(tables, str(anesthesia))
    source = [animal for animal in universe if animal != target_animal]
    policy = baseline.select(dataset, str(anesthesia), source)
    if policy["status"] != "ok":
        raise baseline.BaselineError(
            "synthetic outer baseline policy failed",
            status=str(policy["status"]),
            context={"errors": policy["errors"]},
        )
    records = baseline.old_data.pool_records(
        tables, str(anesthesia), policy["pool_animals"])
    return {
        "unit": f"{target_animal}|{anesthesia}",
        "anesthesia": str(anesthesia),
        "target_animal": str(target_animal),
        "source_animals": list(policy["pool_animals"]),
        "source_records": records,
        "rho": float(policy["selected"][0]),
        "eta": float(policy["selected"][1]),
        "job_key": (policy["refit_job"] or {}).get("key"),
        "cache_file": None,
        "model": policy["model"],
        "model_params": policy["model"].to_json_dict(),
        "nuisance": policy["nuisance"],
        "source_weight_sum": None,
        "identity": policy["policy_identity"],
    }
