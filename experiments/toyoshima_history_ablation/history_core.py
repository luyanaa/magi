"""Frozen-snapshot loader and BH scoring pipeline for the history-ablation study.

Only the generic numeric primitives in the pinned old state_core are imported.
B0-B3 values are inherited from the frozen snapshot; BH is fitted independently.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_state_sufficiency.state_core import (
    WLSFit,
    fit_weighted_ols,
    predict_and_leverage,
)

ROOT = Path(__file__).resolve().parents[2]
INPUT_PLAN_REL = "experiments/toyoshima_history_ablation/input_plan.json"
CODE_PINS_REL = "experiments/toyoshima_history_ablation/code_pins.json"
RESULT_SCHEMA_REL = "experiments/toyoshima_history_ablation/result_schema.json"

MODELS = ("B0", "B1", "B2", "BH", "B3")
INHERITED_MODELS = ("B0", "B1", "B2", "B3")
FACTORIAL_MODELS = ("B1", "B2", "BH", "B3")
CONTRASTS = ("H_noP", "H_withP", "P_noH", "P_withH", "DiD_H", "BH_minus_B0")
SMOKE_ANIMALS = ("1", "15", "17", "23")
THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class PipelineError(RuntimeError):
    pass


class PinError(PipelineError):
    pass


class MetadataError(PipelineError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(value: str | Path, root: str | Path = ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def verify_frozen_inputs(manifest: Mapping[str, Any], root: str | Path = ROOT) -> list[dict[str, str]]:
    entries = manifest.get("frozen_inputs")
    if not isinstance(entries, list) or not entries:
        raise PinError("manifest has no frozen_inputs")
    checked: list[dict[str, str]] = []
    for entry in entries:
        path = resolve_path(str(entry["path"]), root)
        if not path.is_file():
            raise PinError(f"missing frozen input: {entry['path']}")
        actual = sha256_file(path)
        expected = str(entry["sha256"])
        if actual != expected:
            raise PinError(f"frozen input SHA mismatch for {entry['path']}: {actual} != {expected}")
        checked.append({"role": str(entry["role"]), "path": str(entry["path"]), "sha256": actual})
    return checked


def verify_code_pins(root: str | Path = ROOT, pins_path: str | Path | None = None) -> dict[str, str]:
    path = Path(pins_path) if pins_path is not None else Path(root) / CODE_PINS_REL
    pins = read_json(path)
    files = pins.get("files")
    if not isinstance(files, dict) or not files:
        raise PinError("code_pins.json has no files")
    checked: dict[str, str] = {}
    for relative, expected in files.items():
        target = resolve_path(relative, root)
        if not target.is_file():
            raise PinError(f"missing pinned code file: {relative}")
        actual = sha256_file(target)
        if actual != str(expected):
            raise PinError(f"code SHA mismatch for {relative}: {actual} != {expected}")
        checked[str(relative)] = actual
    checked["sha256:" + CODE_PINS_REL] = sha256_file(path)
    return checked


def code_hashes(root: str | Path = ROOT) -> dict[str, str]:
    paths = (
        "experiments/toyoshima_history_ablation/history_core.py",
        "experiments/toyoshima_history_ablation/runner.py",
        "experiments/toyoshima_history_ablation/result_schema.json",
        "experiments/toyoshima_history_ablation/synthetic_fixture.py",
        "experiments/toyoshima_history_ablation/test_history_ablation_snapshot_e2e.py",
    )
    return {relative: sha256_file(resolve_path(relative, root)) for relative in paths}


def runtime_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "thread_environment": {name: os.environ.get(name) for name in ("PYTHONDONTWRITEBYTECODE",) + THREAD_ENV_KEYS},
    }


def _fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    return Fraction(str(value))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _require_metadata(episode: Mapping[str, Any]) -> dict[str, Any]:
    required = ("episode_id", "target_unit_id", "animal", "AN", "neuron", "record_id", "anchor_index")
    missing = [name for name in required if name not in episode]
    if missing:
        raise MetadataError(f"episode metadata missing {missing}: {episode.get('episode_id')}")
    return {
        "episode_id": str(episode["episode_id"]),
        "target_unit_id": str(episode["target_unit_id"]),
        "animal": str(episode["animal"]),
        "AN": int(episode["AN"]),
        "neuron": str(episode["neuron"]),
        "record_id": str(episode["record_id"]),
        "anchor_index": int(episode["anchor_index"]),
    }


def build_block_index(block_rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for row in block_rows:
        block_id = str(row["block_id"])
        if block_id in index:
            raise PipelineError(f"duplicate block_id: {block_id}")
        index[block_id] = row
    return index


def resolve_episode(episode: Mapping[str, Any], blocks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    meta = _require_metadata(episode)
    refs = episode.get("block_refs")
    if not isinstance(refs, Mapping):
        raise MetadataError(f"episode has no block_refs: {meta['episode_id']}")
    resolved: dict[str, Any] = {**meta, "block_refs": dict(refs)}
    for name in ("P", "H", "C", "F"):
        block_id = refs.get(name)
        if not isinstance(block_id, str):
            return {**resolved, "status": f"missing_block_ref_{name}"}
        block = blocks.get(block_id)
        if block is None:
            return {**resolved, "status": f"missing_block_{name}"}
        if block.get("status") != "supported":
            return {**resolved, "status": str(block.get("status")), "failed_block": block_id}
        psi = block.get("psi")
        sign = block.get("sign")
        if not _finite(psi) or sign not in (-1, 0, 1):
            return {**resolved, "status": "nonfinite_block_state", "failed_block": block_id}
        s2 = block.get("s2_exact")
        try:
            if s2 is None or _fraction(s2) <= 0:
                return {**resolved, "status": "nonpositive_block_scale", "failed_block": block_id}
        except (ValueError, ZeroDivisionError):
            return {**resolved, "status": "invalid_block_scale", "failed_block": block_id}
        resolved[f"psi_{name}"] = float(psi)
        if name == "C":
            resolved["sign_C"] = int(sign)
        if name == "F":
            try:
                u_exact = _fraction(block["U_tilde_exact"])
                s2_exact = _fraction(block["s2_exact"])
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                resolved["psi_F_exact_constant_pair"] = None
            else:
                resolved["psi_F_exact_constant_pair"] = (int(sign), u_exact * u_exact / s2_exact)
    resolved["status"] = "supported"
    resolved["target_weight_exact"] = episode.get("target_weight_exact")
    resolved["snapshot_models"] = episode.get("models")
    return resolved


def build_episode_features(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    blocks = build_block_index(snapshot["block_rows"])
    return {str(ep["episode_id"]): resolve_episode(ep, blocks) for ep in snapshot["episode_rows"]}


def _anchor_count(plan: Mapping[str, Any], record_id: str) -> int:
    for record in plan["records"]:
        if str(record["sample_id"]) == str(record_id):
            return int(record["anchor_count"])
    raise PipelineError(f"unknown record in source plan: {record_id}")


def expected_target_episode_ids(unit: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    neuron = str(unit["neuron"])
    ids: list[str] = []
    for record_id in unit["expected_record_ids"]:
        for anchor in range(_anchor_count(plan, str(record_id))):
            ids.append(f"record={record_id}|anchor={anchor}|neuron={neuron}")
    return ids


def verify_target_weights(unit: Mapping[str, Any], features: Mapping[str, Mapping[str, Any]], plan: Mapping[str, Any]) -> dict[str, Fraction]:
    records = [str(value) for value in unit["expected_record_ids"]]
    if not records:
        raise PipelineError(f"unit has no expected records: {unit.get('target_unit_id')}")
    weights: dict[str, Fraction] = {}
    for episode_id in expected_target_episode_ids(unit, plan):
        feature = features.get(episode_id)
        if feature is None:
            raise PipelineError(f"missing target episode row: {episode_id}")
        record_id = str(feature["record_id"])
        expected = Fraction(1, len(records) * _anchor_count(plan, record_id))
        actual = _fraction(feature.get("target_weight_exact"))
        if actual != expected:
            raise PinError(f"target weight mismatch for {episode_id}: {actual} != {expected}")
        weights[episode_id] = actual
    if sum(weights.values(), Fraction(0)) != 1:
        raise PinError(f"target weights do not sum to one for {unit.get('target_unit_id')}")
    return weights


def verify_fold_membership(fold: Mapping[str, Any], plan: Mapping[str, Any], features: Mapping[str, Mapping[str, Any]]) -> tuple[int, ...]:
    animal = str(fold["target_animal"])
    anesthesia = int(fold["AN"])
    heldout_expected = sorted(
        str(record["sample_id"]) for record in plan["records"] if str(record["animal"]) == animal
    )
    heldout_actual = sorted(str(value) for value in fold.get("heldout_record_ids_all_AN", ()))
    if heldout_actual != heldout_expected:
        raise PinError(f"heldout record set mismatch for {fold['target_unit_id']}: {heldout_actual} != {heldout_expected}")
    donors = [str(value) for value in fold.get("eligible_donor_animals", ())]
    if not donors:
        raise PipelineError(f"fold has no eligible donors: {fold['target_unit_id']}")
    cohort = plan["cohort"]["expected_record_repeats_by_animal_an"]
    entries = fold.get("source_episode_weights", ())
    if not entries:
        raise PipelineError(f"fold has no source episodes: {fold['target_unit_id']}")
    expected_count = 0
    signs: dict[int, Fraction] = {}
    for donor in donors:
        records = [str(value) for value in cohort[f"{donor}|{anesthesia}"]]
        expected_count += sum(_anchor_count(plan, record) for record in records)
    if int(fold.get("eligible_source_episode_count", -1)) != expected_count or len(entries) != expected_count:
        raise PinError(f"source episode count mismatch for {fold['target_unit_id']}")
    for entry in entries:
        episode_id = str(entry["episode_id"])
        feature = features.get(episode_id)
        if feature is None or feature.get("status") != "supported":
            raise PinError(f"source episode is not supported: {episode_id}")
        if str(entry["record_id"]) != str(feature["record_id"]) or str(entry["animal"]) != str(feature["animal"]):
            raise PinError(f"source episode metadata mismatch: {episode_id}")
        if int(entry["anchor_index"]) != int(feature["anchor_index"]):
            raise PinError(f"source anchor mismatch: {episode_id}")
        donor = str(feature["animal"])
        records = [str(value) for value in cohort[f"{donor}|{anesthesia}"]]
        expected = Fraction(1, len(donors) * len(records) * _anchor_count(plan, str(feature["record_id"])))
        actual = _fraction(entry["weight_exact"])
        if actual != expected:
            raise PinError(f"source weight mismatch for {episode_id}: {actual} != {expected}")
        signs[int(feature["sign_C"])] = signs.get(int(feature["sign_C"]), Fraction(0)) + actual
    support = fold.get("category_support", ())
    reported = {}
    for item in support:
        reported[int(item["s_C"])] = _fraction(item["exact_weight_mass"])
    if reported != signs:
        raise PinError(f"category support mismatch for {fold['target_unit_id']}: {reported} != {signs}")
    return tuple(sorted(signs))


def bh_columns(categories: Sequence[int]) -> tuple[str, ...]:
    return tuple(f"onehot_s_C={int(category):+d}" for category in categories) + ("psi_C", "psi_H")


def bh_row(feature: Mapping[str, Any], categories: Sequence[int]) -> tuple[tuple[float, ...] | None, str]:
    if feature.get("status") != "supported":
        return None, str(feature.get("status"))
    sign = int(feature["sign_C"])
    if sign not in categories:
        return None, "undefined_source_sign_category"
    values = tuple(1.0 if sign == int(category) else 0.0 for category in categories)
    values += (float(feature["psi_C"]), float(feature["psi_H"]))
    if not all(math.isfinite(value) for value in values):
        return None, "nonfinite_predictor"
    return values, "supported"


def fit_bh_fold(fold: Mapping[str, Any], features: Mapping[str, Mapping[str, Any]], categories: Sequence[int]) -> WLSFit:
    rows: list[tuple[float, ...]] = []
    labels: list[float] = []
    weights: list[Fraction] = []
    for entry in fold["source_episode_weights"]:
        feature = features[str(entry["episode_id"])]
        if feature.get("status") != "supported":
            raise PipelineError(f"source feature unsupported: {entry['episode_id']}")
        row, status = bh_row(feature, categories)
        if status != "supported" or row is None:
            raise PipelineError(f"source BH row failed: {entry['episode_id']} {status}")
        rows.append(row)
        labels.append(float(feature["psi_F"]))
        weights.append(_fraction(entry["weight_exact"]))
    return fit_weighted_ols(rows, labels, weights, bh_columns(categories))


def fit_diagnostic(fit: WLSFit, k_categories: int) -> dict[str, Any]:
    return {
        "K": int(k_categories),
        "column_names": list(fit.column_names),
        "n_rows": int(fit.n_rows),
        "p_columns": int(fit.n_columns),
        "rank": fit.rank,
        "nominal_df": fit.nominal_df,
        "tau": fit.tau,
        "sigma_max": fit.sigma_max,
        "source_column_norms": list(fit.column_norms),
        "singular_values": list(fit.singular_values),
        "beta": list(fit.beta) if fit.beta is not None else None,
        "beta_basis": "original_unscaled_declared_columns",
        "status": fit.status,
    }


def _inherited_models_scored(episode: Mapping[str, Any]) -> bool:
    models = episode.get("snapshot_models", episode.get("models"))
    if not isinstance(models, Mapping):
        return False
    for model in INHERITED_MODELS:
        item = models.get(model)
        if not isinstance(item, Mapping) or item.get("status") != "scored":
            return False
        if not _finite(item.get("loss")) or not _finite(item.get("prediction")):
            return False
    return True


def score_unit(
    unit: Mapping[str, Any],
    fold: Mapping[str, Any],
    features: Mapping[str, Mapping[str, Any]],
    plan: Mapping[str, Any],
    categories: Sequence[int],
    bh_fit: WLSFit,
) -> dict[str, Any]:
    target_ids = expected_target_episode_ids(unit, plan)
    target_features = [features[episode_id] for episode_id in target_ids]
    if any(feature.get("status") != "supported" for feature in target_features):
        return {"status": "unsupported_target_unit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    unseen = sorted({int(feature["sign_C"]) for feature in target_features} - set(categories))
    if unseen:
        return {"status": "undefined_source_sign_category", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    fits = fold.get("fits", {})
    if any(fits.get(model, {}).get("status") != "full_rank" for model in ("B1", "B2", "B3")):
        return {"status": "undefined_source_fit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    if bh_fit.status != "full_rank":
        return {"status": "undefined_source_fit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    if not all(_inherited_models_scored(feature) for feature in target_features):
        return {"status": "unsupported_target_unit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    weights = verify_target_weights(unit, features, plan)
    episode_models: dict[str, dict[str, Any]] = {}
    bh_losses: dict[str, float] = {}
    for episode_id, feature in zip(target_ids, target_features):
        row, status = bh_row(feature, categories)
        if status != "supported" or row is None:
            return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        prediction, leverage, pred_status = predict_and_leverage(bh_fit, row)
        if pred_status != "supported" or prediction is None or leverage is None:
            return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        error = float(feature["psi_F"] - prediction)
        loss = float(error * error)
        if not math.isfinite(loss):
            return {"status": "undefined_prediction", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
        bh_losses[episode_id] = loss
        models = {}
        for model in INHERITED_MODELS:
            source = feature["snapshot_models"][model]
            models[model] = {"status": "scored", "prediction": float(source["prediction"]), "loss": float(source["loss"]), "weighted_leverage": source.get("weighted_leverage")}
        models["BH"] = {"status": "scored", "prediction": prediction, "loss": loss, "weighted_leverage": leverage}
        episode_models[episode_id] = models
    inherited_losses = unit.get("losses")
    if not isinstance(inherited_losses, Mapping) or any(not _finite(inherited_losses.get(model)) for model in INHERITED_MODELS):
        return {"status": "undefined_source_fit", "losses": None, "contrasts": None, "record_losses": None, "episode_models": {}, "target_ids": target_ids}
    losses = {model: float(inherited_losses[model]) for model in INHERITED_MODELS}
    losses["BH"] = float(sum(float(weights[episode_id]) * bh_losses[episode_id] for episode_id in target_ids))
    record_losses: dict[str, dict[str, float]] = {}
    for record_id in [str(value) for value in unit["expected_record_ids"]]:
        anchors = [episode_id for episode_id in target_ids if features[episode_id]["record_id"] == record_id]
        record_losses[record_id] = {
            "BH": float(sum(bh_losses[episode_id] for episode_id in anchors) / len(anchors))
        }
    contrasts = {
        "H_noP": losses["BH"] - losses["B1"],
        "H_withP": losses["B3"] - losses["B2"],
        "P_noH": losses["B2"] - losses["B1"],
        "P_withH": losses["B3"] - losses["BH"],
        "DiD_H": (losses["B3"] - losses["B2"]) - (losses["BH"] - losses["B1"]),
        "BH_minus_B0": losses["BH"] - losses["B0"],
    }
    return {"status": "scored", "losses": losses, "contrasts": contrasts, "record_losses": record_losses, "episode_models": episode_models, "target_ids": target_ids}


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def summarize_stratum(
    stratum: Mapping[str, Any],
    unit_rows: Sequence[Mapping[str, Any]],
    features: Mapping[str, Mapping[str, Any]],
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    expected = int(stratum["expected_units"])
    complete = [row for row in unit_rows if row.get("status") == "scored"]
    requested_units = sum(1 for row in unit_rows if row.get("requested", True))
    unrequested_units = expected - requested_units
    undefined_units = requested_units - len(complete)
    summary = {
        "stratum_id": str(stratum["stratum_id"]),
        "AN": int(stratum["AN"]),
        "neuron": str(stratum["neuron"]),
        "expected_units": expected,
        "requested_units": requested_units,
        "unrequested_units": unrequested_units,
        "complete_estimable_units": len(complete),
        "undefined_units": undefined_units,
        "coverage": {"n": len(complete), "expected": expected},
    }
    if not complete:
        summary.update({
            "status": "empty_common_domain",
            "primary_mean_contrast": None,
            "secondary_median_contrast": None,
            "secondary_range_contrast": None,
            "contrast_sign_counts": None,
            "mean_loss": None,
            "mean_DiD_H": None,
            "mean_BH_minus_B0": None,
            "psi_F_range": None,
            "psi_F_target_weighted_population_variance": None,
            "exact_constant_psi_F": None,
        })
        return summary
    keys = ("H_noP", "H_withP", "P_noH", "P_withH")
    values = {key: [float(row["contrasts"][key]) for row in complete] for key in keys}
    summary.update({
        "status": "complete_domain",
        "primary_mean_contrast": {key: sum(values[key]) / len(values[key]) for key in keys},
        "secondary_median_contrast": {key: _median(values[key]) for key in keys},
        "secondary_range_contrast": {key: {"min": min(values[key]), "max": max(values[key])} for key in keys},
        "contrast_sign_counts": {
            key: {
                "negative": sum(value < 0 for value in values[key]),
                "zero": sum(value == 0 for value in values[key]),
                "positive": sum(value > 0 for value in values[key]),
            }
            for key in keys
        },
        "mean_loss": {model: sum(float(row["losses"][model]) for row in complete) / len(complete) for model in MODELS},
        "mean_DiD_H": sum(float(row["contrasts"]["DiD_H"]) for row in complete) / len(complete),
        "mean_BH_minus_B0": sum(float(row["contrasts"]["BH_minus_B0"]) for row in complete) / len(complete),
    })
    unit_entries: list[list[tuple[float, Fraction, tuple[int, Fraction] | None]]] = []
    valid = True
    for row in complete:
        entries: list[tuple[float, Fraction, tuple[int, Fraction] | None]] = []
        for episode_id in expected_target_episode_ids(row, plan):
            feature = features[episode_id]
            pair = feature.get("psi_F_exact_constant_pair")
            exact_pair = None
            if isinstance(pair, Sequence) and len(pair) == 2:
                exact_pair = (int(pair[0]), _fraction(pair[1]))
            entries.append((float(feature["psi_F"]), _fraction(feature["target_weight_exact"]), exact_pair))
        if not entries or sum(weight for _, weight, _ in entries) != 1:
            valid = False
            break
        unit_entries.append(entries)
    if not valid or not unit_entries:
        summary["psi_F_range"] = None
        summary["psi_F_target_weighted_population_variance"] = None
        summary["exact_constant_psi_F"] = None
        return summary
    unit_means = [
        sum(float(psi) * float(weight) for psi, weight, _ in entries)
        for entries in unit_entries
    ]
    mean = sum(unit_means) / len(unit_means)
    variance = sum(
        sum(float(weight) * (float(psi) - mean) ** 2 for psi, weight, _ in entries) / len(unit_entries)
        for entries in unit_entries
    )
    all_entries = [entry for entries in unit_entries for entry in entries]
    summary["psi_F_range"] = {"min": min(psi for psi, _, _ in all_entries), "max": max(psi for psi, _, _ in all_entries)}
    summary["psi_F_target_weighted_population_variance"] = float(variance)
    pairs = [pair for _, _, pair in all_entries]
    summary["exact_constant_psi_F"] = None if any(pair is None for pair in pairs) else all(pair == pairs[0] for pair in pairs)
    return summary


def _empty_model_entry(status: str) -> dict[str, Any]:
    return {"status": status, "prediction": None, "loss": None, "weighted_leverage": None}


def run_pipeline(
    manifest_path: str | Path,
    output_path: str | Path,
    receipt_path: str | Path,
    phase: str,
    *,
    root: str | Path = ROOT,
) -> dict[str, Any]:
    if phase not in ("synthetic", "smoke", "full"):
        raise PipelineError(f"unknown phase: {phase}")
    manifest = read_json(manifest_path)
    verified_inputs = verify_frozen_inputs(manifest, root)
    code_checked = verify_code_pins(root)
    by_role = {str(entry["role"]): resolve_path(str(entry["path"]), root) for entry in manifest["frozen_inputs"]}
    snapshot = read_json(by_role["authoritative_frozen_result_snapshot"])
    plan = read_json(by_role["canonical_metadata_source_plan"])
    counts = manifest.get("snapshot_semantics", {}).get("counts", {})
    expected_counts = {
        "block_rows": len(snapshot["block_rows"]),
        "episode_rows": len(snapshot["episode_rows"]),
        "record_rows": len(snapshot["record_rows"]),
        "source_fold_rows": len(snapshot["source_fold_rows"]),
        "unit_rows": len(snapshot["unit_rows"]),
        "stratum_rows": len(snapshot["stratum_rows"]),
    }
    manifest_count_keys = {"record_rows": "record_neuron_rows"}
    if counts:
        for key, value in expected_counts.items():
            reported = counts.get(manifest_count_keys.get(key, key), -1)
            if int(reported) != value:
                raise PinError(f"snapshot row counts do not match manifest: {expected_counts} vs {counts}")
    features = build_episode_features(snapshot)
    fold_rows_out: list[dict[str, Any]] = []
    unit_by_id = {str(row["target_unit_id"]): row for row in snapshot["unit_rows"]}
    record_by_id = {str(row["record_neuron_id"]): row for row in snapshot["record_rows"]}
    episode_out: dict[str, dict[str, Any]] = {}
    for episode in snapshot["episode_rows"]:
        episode_out[str(episode["episode_id"])] = {
            "episode_id": str(episode["episode_id"]),
            "target_unit_id": str(episode["target_unit_id"]),
            "animal": str(episode["animal"]),
            "AN": int(episode["AN"]),
            "neuron": str(episode["neuron"]),
            "record_id": str(episode["record_id"]),
            "anchor_index": int(episode["anchor_index"]),
            "block_refs": dict(episode["block_refs"]),
            "target_weight_exact": episode.get("target_weight_exact"),
            "target_status": "source_only_not_scored",
            "models": {model: _empty_model_entry("source_only_not_scored") for model in MODELS},
            "snapshot_models": episode.get("models"),
        }
    unit_out: dict[str, dict[str, Any]] = {}
    for unit in snapshot["unit_rows"]:
        unit_out[str(unit["target_unit_id"])] = {
            "target_unit_id": str(unit["target_unit_id"]),
            "animal": str(unit["animal"]),
            "AN": int(unit["AN"]),
            "neuron": str(unit["neuron"]),
            "expected_record_ids": list(unit["expected_record_ids"]),
            "requested": bool(unit.get("requested", True)),
            "snapshot_losses": unit.get("losses"),
            "losses": None,
            "contrasts": None,
            "scored_episode_count": 0,
            "status": "unsupported_target_unit",
        }
    record_out: dict[str, dict[str, Any]] = {}
    for record in snapshot["record_rows"]:
        record_out[str(record["record_neuron_id"])] = {
            "record_neuron_id": str(record["record_neuron_id"]),
            "target_unit_id": str(record["target_unit_id"]),
            "record_id": str(record["record_id"]),
            "animal": str(record["animal"]),
            "AN": int(record["AN"]),
            "neuron": str(record["neuron"]),
            "expected_anchor_ids": list(record.get("expected_anchor_ids", [])),
            "snapshot_losses": record.get("losses"),
            "losses": None,
            "status": "unsupported_target_unit",
        }
    for fold in snapshot["source_fold_rows"]:
        fold_row = dict(fold)
        fold_row["fits"] = dict(fold.get("fits", {}))
        unit = unit_by_id[str(fold["target_unit_id"])]
        requested = phase != "smoke" or str(unit["animal"]) in SMOKE_ANIMALS
        fold_row["requested"] = requested
        if not requested:
            fold_row["status"] = "not_requested_smoke"
            fold_row["fits"]["BH"] = {"status": "not_requested_smoke"}
            unit_out[str(unit["target_unit_id"])]["requested"] = False
            unit_out[str(unit["target_unit_id"])]["status"] = "not_requested_smoke"
            for episode_id in expected_target_episode_ids(unit, plan):
                episode_out[episode_id]["target_status"] = "not_requested_smoke"
                episode_out[episode_id]["models"] = {model: _empty_model_entry("not_requested_smoke") for model in MODELS}
            for record_id in unit["expected_record_ids"]:
                record_out[f"record={record_id}|neuron={unit['neuron']}"]["status"] = "not_requested_smoke"
            fold_rows_out.append(fold_row)
            continue
        if not fold.get("eligible_donor_animals"):
            fold_row["status"] = "unsupported_no_eligible_donor"
            fold_row["fits"]["BH"] = {"status": "unsupported_no_eligible_donor"}
            unit_row = unit_out[str(unit["target_unit_id"])]
            unit_row["status"] = "undefined_source_fit"
            for episode_id in expected_target_episode_ids(unit, plan):
                episode_out[episode_id]["target_status"] = "undefined_source_fit"
                episode_out[episode_id]["models"] = {model: _empty_model_entry("undefined_source_fit") for model in MODELS}
            for record_id in unit["expected_record_ids"]:
                record_out[f"record={record_id}|neuron={unit['neuron']}"]["status"] = "undefined_source_fit"
            fold_rows_out.append(fold_row)
            continue
        categories = verify_fold_membership(fold, plan, features)
        bh_fit = fit_bh_fold(fold, features, categories)
        fold_row["fits"]["BH"] = fit_diagnostic(bh_fit, len(categories))
        inherited_ok = all(fold_row["fits"].get(model, {}).get("status") == "full_rank" for model in ("B1", "B2", "B3"))
        fold_row["status"] = "fits_estimable" if inherited_ok and bh_fit.status == "full_rank" else "source_fit_undefined"
        scored = score_unit(unit, fold_row, features, plan, categories, bh_fit)
        fold_rows_out.append(fold_row)
        unit_row = unit_out[str(unit["target_unit_id"])]
        unit_row["status"] = scored["status"]
        if scored["status"] == "scored":
            unit_row["losses"] = scored["losses"]
            unit_row["contrasts"] = scored["contrasts"]
            unit_row["scored_episode_count"] = len(scored["target_ids"])
            for record_id, losses in scored["record_losses"].items():
                record_key = f"record={record_id}|neuron={unit['neuron']}"
                record_row = record_out[record_key]
                inherited = record_row["snapshot_losses"] or {}
                record_row["losses"] = {**{model: float(inherited[model]) for model in INHERITED_MODELS}, "BH": losses["BH"]}
                record_row["status"] = "scored"
            for episode_id, models in scored["episode_models"].items():
                episode_out[episode_id]["target_status"] = "scored"
                episode_out[episode_id]["models"] = models
        else:
            for episode_id in scored["target_ids"]:
                episode_out[episode_id]["target_status"] = scored["status"]
                episode_out[episode_id]["models"] = {model: _empty_model_entry(scored["status"]) for model in MODELS}
            for record_id in unit["expected_record_ids"]:
                record_out[f"record={record_id}|neuron={unit['neuron']}"]["status"] = scored["status"]
    stratum_rows_out = []
    for stratum in snapshot["stratum_rows"]:
        members = [row for row in unit_out.values() if f"AN={row['AN']}|neuron={row['neuron']}" == str(stratum["stratum_id"])]
        stratum_rows_out.append(summarize_stratum(stratum, members, features, plan))
    result = {
        "schema": "toyoshima_history_ablation_results_v1",
        "phase": phase,
        "provenance": {
            "manifest": str(manifest_path),
            "verified_inputs": verified_inputs,
            "code_hashes": {relative: sha256_file(resolve_path(relative, root)) for relative in (
                "experiments/toyoshima_history_ablation/history_core.py",
                "experiments/toyoshima_history_ablation/runner.py",
                "experiments/toyoshima_history_ablation/result_schema.json",
                "experiments/toyoshima_history_ablation/synthetic_fixture.py",
                "experiments/toyoshima_history_ablation/test_history_ablation_snapshot_e2e.py",
            )},
            "code_pin_checks": code_checked,
            "runtime": runtime_info(),
            "no_signal_values_read": True,
        },
        "snapshot_binding": {
            "results": str(by_role["authoritative_frozen_result_snapshot"]),
            "results_sha256": sha256_file(by_role["authoritative_frozen_result_snapshot"]),
            "source_plan": str(by_role["canonical_metadata_source_plan"]),
            "source_plan_sha256": sha256_file(by_role["canonical_metadata_source_plan"]),
            "inherited_models": list(INHERITED_MODELS),
            "new_model": "BH",
        },
        "block_rows": snapshot["block_rows"],
        "episode_rows": list(episode_out.values()),
        "source_fold_rows": fold_rows_out,
        "record_rows": list(record_out.values()),
        "unit_rows": list(unit_out.values()),
        "stratum_rows": stratum_rows_out,
    }
    output_counts = {
        "block_rows": len(result["block_rows"]),
        "episode_rows": len(result["episode_rows"]),
        "source_fold_rows": len(result["source_fold_rows"]),
        "record_rows": len(result["record_rows"]),
        "unit_rows": len(result["unit_rows"]),
        "stratum_rows": len(result["stratum_rows"]),
    }
    receipt = {
        "schema": "toyoshima_history_ablation_run_receipt_v1",
        "phase": phase,
        "status": "CREATE_ONLY_WRITTEN",
        "input_hashes": verified_inputs,
        "code_hashes": result["provenance"]["code_hashes"],
        "code_pin_checks": code_checked,
        "runtime": result["provenance"]["runtime"],
        "row_counts": output_counts,
        "create_only": True,
        "signal_values_read": False,
        "old_study_files_modified": False,
        "output_sha256": None,
    }
    write_json_create_only(output_path, result)
    receipt["output_sha256"] = sha256_file(output_path)
    write_json_create_only(receipt_path, receipt)
    return {"result": result, "receipt": receipt}


def write_json_create_only(path: str | Path, value: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists():
        raise PipelineError(f"refusing to overwrite existing output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
