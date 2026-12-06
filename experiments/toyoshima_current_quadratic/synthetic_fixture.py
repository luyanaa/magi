"""Controlled four-animal synthetic fixture for the BQ production pipeline.

All four animals are complete at AN0/ASEL, so every target's donors are the
other three animals (whole-animal LOAO). Animal 1's source fold is full-rank and
recovers the known BQ beta; animal 3's source fold is the exact rank-3 case
C^2 = (1/4)d- - (1/8)d+ + (3/4)C while BH stays rank 4.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from experiments.toyoshima_state_sufficiency.state_core import fit_weighted_ols, predict_and_leverage

NEURON = "ASEL"
RECORDS: dict[str, list[tuple[str, int]]] = {
    "1": [("1", 2), ("2", 1)],
    "2": [("3", 2), ("4", 2)],
    "3": [("5", 1)],
    "4": [("6", 2), ("7", 2)],
}
ANIMAL_OF = {record: animal for animal, rows in RECORDS.items() for record, _ in rows}
C_VALUES = {
    "1": [Fraction(-1, 4), Fraction(1, 4)],
    "2": [Fraction(1, 2), Fraction(1, 2)],
    "3": [Fraction(-1, 4), Fraction(1, 4)],
    "4": [Fraction(1, 4), Fraction(1, 2)],
    "5": [Fraction(-1, 2)],
    "6": [Fraction(-1, 4), Fraction(1, 4)],
    "7": [Fraction(1, 4), Fraction(1, 2)],
}
H_VALUES = {("3", 0): Fraction(1, 4), ("6", 0): Fraction(1, 4)}
TARGET_F = {("1", 0): Fraction(7, 64), ("1", 1): Fraction(39, 64), ("2", 0): Fraction(5, 16)}


def _sign(value: Fraction) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def _f(c_value: Fraction) -> Fraction:
    return Fraction(1, 8) * (_sign(c_value) < 0) + Fraction(1, 4) * (_sign(c_value) > 0) + Fraction(1, 2) * c_value - Fraction(1, 4) * c_value * c_value


def _unit_id(animal: str) -> str:
    return f"animal={animal}|AN=0|neuron={NEURON}"


def _block(block_id: str, record: str, anchor: int, name: str, value: Fraction) -> dict[str, Any]:
    return {
        "block_id": block_id,
        "record_id": record,
        "animal": ANIMAL_OF[record],
        "AN": 0,
        "neuron": NEURON,
        "anchor_index": anchor,
        "block": name,
        "psi": float(value),
        "sign": _sign(value),
        "s2_exact": "1/1",
        "U_tilde_exact": f"{value.numerator}/{value.denominator}",
        "status": "supported",
    }


def _make_episodes() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episodes: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for record, anchors in ((r, a) for rows in RECORDS.values() for r, a in rows):
        for anchor in range(anchors):
            episode_id = f"record={record}|anchor={anchor}|neuron={NEURON}"
            refs = {name: f"{episode_id}|block={name}" for name in ("P", "H", "C", "F")}
            c_value = C_VALUES[record][anchor]
            h_value = H_VALUES.get((record, anchor), Fraction(0))
            f_value = TARGET_F.get((record, anchor), _f(c_value))
            values = {"P": Fraction(0), "H": h_value, "C": c_value, "F": f_value}
            blocks += [_block(refs[name], record, anchor, name, values[name]) for name in ("P", "H", "C", "F")]
            models = {m: {"status": "unset", "prediction": None, "loss": None, "weighted_leverage": None} for m in ("B0", "B1", "BH")}
            episodes.append(
                {
                    "episode_id": episode_id,
                    "target_unit_id": _unit_id(ANIMAL_OF[record]),
                    "animal": ANIMAL_OF[record],
                    "AN": 0,
                    "neuron": NEURON,
                    "record_id": record,
                    "anchor_index": anchor,
                    "block_refs": refs,
                    "target_weight_exact": None,
                    "_psi_C": float(c_value),
                    "_psi_H": float(h_value),
                    "_psi_F": float(f_value),
                    "models": models,
                }
            )
    return episodes, blocks


def _fits(k: int) -> dict[str, Any]:
    return {m: {"status": "full_rank", "K": k} for m in ("B0", "B1", "BH")}


def build_fixture(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    episodes, blocks = _make_episodes()
    for episode in episodes:
        animal = episode["animal"]
        record_anchors = dict(RECORDS[animal])
        weight = Fraction(1, len(record_anchors) * record_anchors[episode["record_id"]])
        episode["target_weight_exact"] = f"{weight.numerator}/{weight.denominator}"
    by_id = {e["episode_id"]: e for e in episodes}
    c_by_episode = {
        f"record={record}|anchor={anchor}|neuron={NEURON}": C_VALUES[record][anchor]
        for rows in RECORDS.values()
        for record, anchors in rows
        for anchor in range(anchors)
    }
    folds: list[dict[str, Any]] = []
    for animal in RECORDS:
        donors = [other for other in RECORDS if other != animal]
        entries: list[dict[str, Any]] = []
        support: dict[int, dict[str, Any]] = {}
        for donor in donors:
            donor_records = RECORDS[donor]
            for record, anchors in donor_records:
                weight = Fraction(1, len(donors) * len(donor_records) * anchors)
                for anchor in range(anchors):
                    episode_id = f"record={record}|anchor={anchor}|neuron={NEURON}"
                    entries.append({"episode_id": episode_id, "record_id": record, "animal": donor, "anchor_index": anchor, "weight_exact": f"{weight.numerator}/{weight.denominator}"})
                    sign = _sign(c_by_episode[episode_id])
                    item = support.setdefault(sign, {"s_C": sign, "episode_rows": 0, "exact_weight_mass": Fraction(0), "contributing_donor_animals": set()})
                    item["episode_rows"] += 1
                    item["exact_weight_mass"] += weight
                    item["contributing_donor_animals"].add(donor)
        category_support = []
        for sign in sorted(support):
            item = support[sign]
            category_support.append(
                {
                    "s_C": sign,
                    "episode_rows": item["episode_rows"],
                    "exact_weight_mass": f"{item['exact_weight_mass'].numerator}/{item['exact_weight_mass'].denominator}",
                    "contributing_donor_animals": sorted(item["contributing_donor_animals"]),
                    "distinct_donor_animal_count": len(item["contributing_donor_animals"]),
                }
            )
        folds.append(
            {
                "target_unit_id": _unit_id(animal),
                "target_animal": animal,
                "AN": 0,
                "neuron": NEURON,
                "requested": True,
                "heldout_record_ids_all_AN": [r for r, _ in RECORDS[animal]],
                "source_pool_record_ids": [f"record={r}" for d in donors for r, _ in RECORDS[d]],
                "eligible_donor_animals": donors,
                "eligible_donor_count": len(donors),
                "eligible_source_episode_count": len(entries),
                "excluded_donors": [],
                "source_episode_weights": entries,
                "category_support": category_support,
                "fits": _fits(len(category_support)),
                "source_ranges": None,
                "target_ranges": None,
                "status": "fits_estimable",
            }
        )
    records = [
        {
            "record_neuron_id": f"record={record}|neuron={NEURON}",
            "target_unit_id": _unit_id(ANIMAL_OF[record]),
            "record_id": record,
            "animal": ANIMAL_OF[record],
            "AN": 0,
            "neuron": NEURON,
            "expected_anchor_ids": [str(i) for i in range(anchors)],
            "losses": {},
            "status": "scored",
        }
        for record, anchors in ((r, a) for rows in RECORDS.values() for r, a in rows)
    ]
    units = [
        {
            "target_unit_id": _unit_id(animal),
            "animal": animal,
            "AN": 0,
            "neuron": NEURON,
            "expected_record_ids": [r for r, _ in rows],
            "requested": True,
            "losses": {},
            "status": "scored",
        }
        for animal, rows in RECORDS.items()
    ]
    unit_by_id = {u["target_unit_id"]: u for u in units}
    record_by_id = {r["record_neuron_id"]: r for r in records}
    for fold in folds:
        animal = fold["target_animal"]
        categories = [int(item["s_C"]) for item in fold["category_support"]]
        weights = [Fraction(str(e["weight_exact"])) for e in fold["source_episode_weights"]]
        source_episodes = [by_id[e["episode_id"]] for e in fold["source_episode_weights"]]
        target_ids = [f"record={record}|anchor={i}|neuron={NEURON}" for record, anchors in RECORDS[animal] for i in range(anchors)]
        fits: dict[str, Any] = {}
        predictions: dict[str, dict[str, tuple[float, float, float | None]]] = {}
        for model, scalars in (("B0", ()), ("B1", ("C",)), ("BH", ("C", "H"))):
            columns = [f"onehot_s_C={c:+d}" for c in categories] + [f"psi_{s}" for s in scalars]

            def row_of(episode: dict[str, Any]) -> list[float]:
                sign = 1 if episode["_psi_C"] > 0 else (-1 if episode["_psi_C"] < 0 else 0)
                values = [1.0 if sign == c else 0.0 for c in categories]
                if "C" in scalars:
                    values.append(episode["_psi_C"])
                if "H" in scalars:
                    values.append(episode["_psi_H"])
                return values

            fit = fit_weighted_ols([row_of(ep) for ep in source_episodes], [ep["_psi_F"] for ep in source_episodes], weights, columns)
            if fit.status != "full_rank":
                raise RuntimeError(f"fixture inherited {model} not full_rank for {animal}")
            fits[model] = {
                "K": len(categories),
                "column_names": list(fit.column_names),
                "n_rows": fit.n_rows,
                "p_columns": fit.n_columns,
                "rank": fit.rank,
                "nominal_df": fit.nominal_df,
                "tau": fit.tau,
                "sigma_max": fit.sigma_max,
                "source_column_norms": list(fit.column_norms),
                "singular_values": list(fit.singular_values),
                "beta": list(fit.beta),
                "beta_basis": "original_unscaled_declared_columns",
                "status": fit.status,
            }
            predictions[model] = {}
            for episode_id in target_ids:
                episode = by_id[episode_id]
                row = row_of(episode)
                prediction = float(sum(value * weight for value, weight in zip(row, fit.beta)))
                _, leverage, _ = predict_and_leverage(fit, row)
                predictions[model][episode_id] = (prediction, (episode["_psi_F"] - prediction) ** 2, leverage)
        fold["fits"] = fits
        for model in ("B0", "B1", "BH"):
            for episode_id, (prediction, loss, leverage) in predictions[model].items():
                by_id[episode_id]["models"][model] = {
                    "status": "scored",
                    "prediction": prediction,
                    "loss": loss,
                    "weighted_leverage": leverage,
                }
        unit = unit_by_id[fold["target_unit_id"]]
        target_weights = {eid: Fraction(str(by_id[eid]["target_weight_exact"])) for eid in target_ids}
        for model in ("B0", "B1", "BH"):
            unit["losses"][model] = float(sum(float(target_weights[eid]) * predictions[model][eid][1] for eid in target_ids))
            for record, anchors in RECORDS[animal]:
                record_id = f"record={record}|neuron={NEURON}"
                anchor_ids = [f"record={record}|anchor={i}|neuron={NEURON}" for i in range(anchors)]
                record_by_id[record_id]["losses"][model] = float(sum(predictions[model][eid][1] for eid in anchor_ids) / len(anchor_ids))

    snapshot = {
        "block_rows": blocks,
        "episode_rows": episodes,
        "source_fold_rows": folds,
        "record_rows": records,
        "unit_rows": units,
        "stratum_rows": [{"stratum_id": f"AN=0|neuron={NEURON}", "AN": 0, "neuron": NEURON, "expected_units": 4}],
    }
    plan = {
        "records": [
            {"sample_id": record, "animal": animal, "anesthesia": 0, "anchor_count": anchors, "expected_repeats_record_ids": [record]}
            for animal, rows in RECORDS.items()
            for record, anchors in rows
        ],
        "cohort": {"expected_record_repeats_by_animal_an": {**{f"{a}|0": [r for r, _ in rows] for a, rows in RECORDS.items()}}},
    }
    snapshot_path = root / "snapshot.json"
    plan_path = root / "source_plan.json"
    snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "schema": "toyoshima_current_quadratic_synthetic_manifest_v1",
        "frozen_inputs": [
            {"role": "authoritative_frozen_result_snapshot", "path": str(snapshot_path.resolve()), "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest()},
            {"role": "canonical_metadata_source_plan", "path": str(plan_path.resolve()), "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest()},
        ],
    }
    manifest_path = root / "input_plan.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"snapshot": snapshot_path, "plan": plan_path, "manifest": manifest_path}
