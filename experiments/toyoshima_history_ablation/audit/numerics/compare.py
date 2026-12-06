"""Reconcile one producer document against the independent reference.

Adapter to the frozen public producer schema (`result_schema.json`), including
phase-scoped smoke placeholders.  It never asks the producer for fields the
public schema does not export.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from experiments.toyoshima_history_ablation.audit.numerics import reference as ref

FLOAT_ABS = 1e-10
FLOAT_REL = 1e-10
MAX_RECORDED = 500

MODEL_FIELDS = ("status", "prediction", "loss", "weighted_leverage")
FIT_FIELDS = ("status", "K", "n_rows", "p_columns", "rank", "nominal_df", "tau", "sigma_max", "column_names", "source_column_norms", "singular_values", "beta_basis", "beta")
BLOCK_FIELDS = ("block_id", "record_id", "animal", "AN", "neuron", "block", "anchor_index", "cycle_interval", "cycle_frame_bounds", "frame_bounds", "cycle_centers_exact", "contrast_coefficients_exact", "cycle_means_exact", "U_tilde_exact", "s2_exact", "psi", "sign", "finite_counts_by_cycle", "exact_constant_pair", "status")
EPISODE_FIELDS = ("episode_id", "target_unit_id", "record_id", "animal", "AN", "neuron", "anchor_index", "block_refs", "target_weight_exact", "target_status")
UNIT_STATUSES = ("scored", "unsupported_target_unit", "undefined_source_sign_category", "undefined_source_fit", "undefined_prediction", "not_requested_smoke")
FOLD_STATUSES = ("fits_estimable", "source_fit_undefined", "unsupported_no_eligible_donor", "not_requested_smoke")
STRATUM_STATUSES = ("complete_domain", "empty_common_domain")
PATTERN_KEYS = ("pattern", "patterns", "pattern_flags", "winner", "global_winner", "H_noP_improves", "P_loss_compensation_compatible", "stratified_heterogeneity", "both_H_contrasts_nonnegative", "indeterminate")


class Comparison:
    def __init__(self) -> None:
        self.checked: dict[str, int] = {}
        self.mismatches: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self.mismatch_total = 0
        self.warning_total = 0

    def bump(self, section: str, count: int = 1) -> None:
        self.checked[section] = self.checked.get(section, 0) + count

    def mismatch(self, section: str, identifier: str, field: str, expected: Any, observed: Any) -> None:
        self.mismatch_total += 1
        if len(self.mismatches) < MAX_RECORDED:
            self.mismatches.append({"section": section, "id": identifier, "field": field, "expected": _brief(expected), "observed": _brief(observed)})

    def warn(self, section: str, identifier: str, field: str, expected: Any, observed: Any) -> None:
        self.warning_total += 1
        if len(self.warnings) < MAX_RECORDED:
            self.warnings.append({"section": section, "id": identifier, "field": field, "expected": _brief(expected), "observed": _brief(observed)})


def _brief(value: Any, limit: int = 220) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def close(expected: Any, observed: Any) -> bool:
    if expected is None or observed is None:
        return expected is None and observed is None
    if isinstance(expected, bool) or isinstance(observed, bool):
        return expected is observed
    if not isinstance(expected, (int, float)) or not isinstance(observed, (int, float)):
        return False
    left, right = float(expected), float(observed)
    if not (math.isfinite(left) and math.isfinite(right)):
        return math.isnan(left) and math.isnan(right)
    return abs(left - right) <= max(FLOAT_ABS, FLOAT_REL * max(abs(left), abs(right)))


def _diff(cmp: Comparison, section: str, identifier: str, path: str, expected: Any, observed: Any, numeric: bool = False) -> None:
    if isinstance(expected, dict):
        if not isinstance(observed, Mapping):
            cmp.mismatch(section, identifier, path, expected, observed)
            return
        if set(expected) != set(observed):
            cmp.mismatch(section, identifier, f"{path}::keys", sorted(expected), sorted(observed))
        for key in expected:
            if key in observed:
                _diff(cmp, section, identifier, f"{path}.{key}", expected[key], observed[key], numeric)
        return
    if isinstance(expected, (list, tuple)):
        if not isinstance(observed, (list, tuple)) or len(expected) != len(observed):
            cmp.mismatch(section, identifier, path, expected, observed)
            return
        for index, (left, right) in enumerate(zip(expected, observed)):
            _diff(cmp, section, identifier, f"{path}[{index}]", left, right, numeric)
        return
    if numeric and isinstance(expected, (int, float)) and isinstance(observed, (int, float)) and not isinstance(expected, bool):
        if not close(expected, observed):
            cmp.mismatch(section, identifier, path, expected, observed)
        return
    if expected != observed:
        cmp.mismatch(section, identifier, path, expected, observed)


def _required(result: Mapping[str, Any], key: str, cmp: Comparison) -> list[Any]:
    value = result.get(key)
    if not isinstance(value, list):
        cmp.mismatch("document", key, "section", "array", type(value).__name__)
        return []
    return value


def _index(rows: Sequence[Mapping[str, Any]], key: str, cmp: Comparison, section: str) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        identifier = row.get(key)
        if identifier is None:
            cmp.mismatch(section, "?", key, "present", None)
        elif identifier in index:
            cmp.mismatch(section, str(identifier), key, "unique", "duplicate")
        else:
            index[str(identifier)] = row
    return index


def _hashable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((key, _hashable(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(item) for item in value)
    return value


def _set(values: Iterable[Any]) -> set[Any]:
    return {_hashable(value) for value in values}


def _weight_key(entry: Mapping[str, Any]) -> Any:
    return (entry.get("episode_id"), entry.get("record_id"), entry.get("animal"), entry.get("anchor_index"), entry.get("weight_exact"))


def _category_key(entry: Mapping[str, Any]) -> Any:
    return (entry.get("s_C"), entry.get("episode_rows"), entry.get("exact_weight_mass"), tuple(sorted(entry.get("contributing_donor_animals") or [])), entry.get("distinct_donor_animal_count"))


def _donor_key(entry: Mapping[str, Any]) -> Any:
    return (entry.get("animal"), tuple(sorted(entry.get("expected_record_ids") or [])), tuple(sorted(entry.get("reason") or [])), tuple(sorted(entry.get("unsupported_episode_ids") or [])))


def _scan_patterns(document: Any, cmp: Comparison, path: str = "") -> None:
    if isinstance(document, Mapping):
        for key, value in document.items():
            if key in PATTERN_KEYS:
                cmp.mismatch("guards", path or "document", key, "absent", "present")
            _scan_patterns(value, cmp, f"{path}.{key}")
    elif isinstance(document, list):
        for index, value in enumerate(document):
            _scan_patterns(value, cmp, f"{path}[{index}]")


def compare(result: Mapping[str, Any], reference: Mapping[str, Any], snapshot: ref.Snapshot, phase: str) -> dict[str, Any]:
    cmp = Comparison()
    if not isinstance(result, Mapping):
        raise TypeError("producer result must be a mapping")
    cmp.bump("document")
    _diff(cmp, "document", "result", "phase", phase, result.get("phase"))
    if not isinstance(result.get("schema"), str) or not result.get("schema"):
        cmp.mismatch("document", "result", "schema", "non-empty string", result.get("schema"))
    if not isinstance(result.get("provenance"), Mapping):
        cmp.mismatch("document", "result", "provenance", "object", result.get("provenance"))
    _scan_patterns(result, cmp)

    blocks = _index(_required(result, "block_rows", cmp), "block_id", cmp, "block_rows")
    if set(blocks) != set(snapshot.blocks):
        cmp.mismatch("block_rows", "block_id", "row_set", len(snapshot.blocks), len(blocks))
    for identifier, row in snapshot.blocks.items():
        observed = blocks.get(identifier)
        if observed is None:
            continue
        cmp.bump("block_rows")
        for field in BLOCK_FIELDS:
            _diff(cmp, "block_rows", identifier, field, row.get(field), observed.get(field))

    episodes = _index(_required(result, "episode_rows", cmp), "episode_id", cmp, "episode_rows")
    if set(episodes) != set(snapshot.episodes):
        cmp.mismatch("episode_rows", "episode_id", "row_set", len(snapshot.episodes), len(episodes))
    for identifier, expected in reference["episodes"].items():
        observed = episodes.get(identifier)
        if observed is None:
            continue
        cmp.bump("episode_rows")
        for field in EPISODE_FIELDS:
            _diff(cmp, "episode_rows", identifier, field, expected.get(field), observed.get(field))
        snapshot_models = observed.get("snapshot_models")
        if not isinstance(snapshot_models, Mapping):
            cmp.mismatch("episode_rows", identifier, "snapshot_models", "object", type(snapshot_models).__name__)
        else:
            original = snapshot.episodes[identifier]["models"]
            for model in ref.INHERITED_MODEL_IDS:
                for field in MODEL_FIELDS:
                    _diff(cmp, "episode_snapshot", identifier, f"snapshot_models.{model}.{field}", original[model].get(field), snapshot_models.get(model, {}).get(field))
        models = observed.get("models")
        if not isinstance(models, Mapping):
            cmp.mismatch("episode_rows", identifier, "models", "object", type(models).__name__)
            continue
        if set(models) != set(ref.MODEL_IDS):
            cmp.mismatch("episode_rows", identifier, "models::keys", list(ref.MODEL_IDS), sorted(models))
        for model in ref.INHERITED_MODEL_IDS:
            if model not in models:
                continue
            for field in MODEL_FIELDS:
                _diff(cmp, "episode_models", identifier, f"models.{model}.{field}", expected["models"][model].get(field), models[model].get(field))
        if "BH" in models:
            for field in MODEL_FIELDS:
                _diff(cmp, "episode_bh", identifier, f"models.BH.{field}", expected["models"]["BH"].get(field), models["BH"].get(field), numeric=(field != "status"))

    folds = _index(_required(result, "source_fold_rows", cmp), "target_unit_id", cmp, "source_fold_rows")
    if set(folds) != set(reference["folds"]):
        cmp.mismatch("source_fold_rows", "target_unit_id", "row_set", len(reference["folds"]), len(folds))
    for identifier, expected in reference["folds"].items():
        observed = folds.get(identifier)
        if observed is None:
            continue
        cmp.bump("source_fold_rows")
        for field in ("unit_id", "target_unit_id", "target_animal", "AN", "neuron", "requested", "status"):
            key = "target_unit_id" if field in ("unit_id", "target_unit_id") else field
            if field == "unit_id":
                expected_value = expected.get("unit_id")
            elif field == "target_animal":
                expected_value = expected.get("animal")
            else:
                expected_value = expected.get(field)
            _diff(cmp, "source_fold_rows", identifier, field, expected_value, observed.get(key))
        _diff(cmp, "source_fold_rows", identifier, "source_pool_record_ids", set(snapshot.folds[identifier].get("source_pool_record_ids", [])), set(observed.get("source_pool_record_ids", [])))
        _diff(cmp, "source_fold_rows", identifier, "heldout_record_ids_all_AN", set(snapshot.folds[identifier].get("heldout_record_ids_all_AN", [])), set(observed.get("heldout_record_ids_all_AN", [])))
        _diff(cmp, "source_fold_rows", identifier, "eligible_donor_animals", set(expected.get("donors", [])), set(observed.get("eligible_donor_animals", [])))
        _diff(cmp, "source_fold_rows", identifier, "excluded_donors", _set(_donor_key(v) for v in expected.get("excluded_donors", [])), _set(_donor_key(v) for v in observed.get("excluded_donors", [])))
        _diff(cmp, "source_fold_rows", identifier, "eligible_source_episode_count", len(expected.get("source_episode_weights", [])), observed.get("eligible_source_episode_count"))
        _diff(cmp, "source_fold_rows", identifier, "eligible_donor_count", len(expected.get("donors", [])), observed.get("eligible_donor_count"))
        _diff(cmp, "source_fold_rows", identifier, "source_episode_weights", _set(_weight_key(v) for v in expected.get("source_episode_weights", [])), _set(_weight_key(v) for v in observed.get("source_episode_weights", [])))
        _diff(cmp, "source_fold_rows", identifier, "category_support", _set(_category_key(v) for v in expected.get("category_support", [])), _set(_category_key(v) for v in observed.get("category_support", [])))
        _diff(cmp, "source_fold_rows", identifier, "source_ranges", expected.get("source_ranges"), observed.get("source_ranges"), numeric=True)
        _diff(cmp, "source_fold_rows", identifier, "target_ranges", expected.get("target_ranges"), observed.get("target_ranges"), numeric=True)
        fits = observed.get("fits")
        if not isinstance(fits, Mapping):
            cmp.mismatch("source_fold_rows", identifier, "fits", "object", type(fits).__name__)
            continue
        original_fits = snapshot.folds[identifier].get("fits", {})
        for model in ref.INHERITED_MODEL_IDS:
            for field in FIT_FIELDS:
                _diff(cmp, "fold_inherited_fits", identifier, f"fits.{model}.{field}", original_fits.get(model, {}).get(field), fits.get(model, {}).get(field))
        diagnostics = expected.get("diagnostics")
        bh = fits.get("BH")
        if not isinstance(bh, Mapping):
            cmp.mismatch("source_fold_rows", identifier, "fits.BH", "object", type(bh).__name__)
            continue
        if diagnostics is None:
            expected_status = ref.NOT_REQUESTED if not expected.get("requested") else expected.get("status")
            _diff(cmp, "fold_bh_fit", identifier, "fits.BH.status", expected_status, bh.get("status"))
            if not expected.get("requested"):
                _diff(cmp, "fold_bh_fit", identifier, "fits.BH.beta", None, bh.get("beta"))
        else:
            for field in FIT_FIELDS:
                _diff(cmp, "fold_bh_fit", identifier, f"fits.BH.{field}", diagnostics.get(field), bh.get(field), numeric=(field not in ("status", "column_names", "beta_basis")))

    records = _index(_required(result, "record_rows", cmp), "record_neuron_id", cmp, "record_rows")
    if set(records) != set(reference["records"]):
        cmp.mismatch("record_rows", "record_neuron_id", "row_set", len(reference["records"]), len(records))
    for identifier, expected in reference["records"].items():
        observed = records.get(identifier)
        if observed is None:
            continue
        cmp.bump("record_rows")
        for field in ("record_neuron_id", "target_unit_id", "record_id", "animal", "AN", "neuron", "status", "expected_anchor_ids"):
            _diff(cmp, "record_rows", identifier, field, expected.get(field), observed.get(field))
        _diff(cmp, "record_rows", identifier, "snapshot_losses", snapshot.records[identifier].get("losses"), observed.get("snapshot_losses"))
        losses = observed.get("losses")
        if expected.get("losses") is None:
            _diff(cmp, "record_rows", identifier, "losses", None, losses)
            continue
        if not isinstance(losses, Mapping):
            cmp.mismatch("record_rows", identifier, "losses", "object", type(losses).__name__)
            continue
        for model in ref.INHERITED_MODEL_IDS:
            _diff(cmp, "record_inherited", identifier, f"losses.{model}", snapshot.records[identifier].get("losses", {}).get(model), losses.get(model))
        _diff(cmp, "record_bh", identifier, "losses.BH", expected["losses"]["BH"], losses.get("BH"), numeric=True)

    units = _index(_required(result, "unit_rows", cmp), "target_unit_id", cmp, "unit_rows")
    if set(units) != set(reference["units"]):
        cmp.mismatch("unit_rows", "target_unit_id", "row_set", len(reference["units"]), len(units))
    for identifier, expected in reference["units"].items():
        observed = units.get(identifier)
        if observed is None:
            continue
        cmp.bump("unit_rows")
        for field in ("unit_id", "animal", "AN", "neuron", "requested", "status", "expected_record_ids", "scored_episode_count"):
            key = "target_unit_id" if field == "unit_id" else field
            expected_value = expected.get("unit_id") if field == "unit_id" else expected.get(field)
            _diff(cmp, "unit_rows", identifier, field, expected_value, observed.get(key))
        _diff(cmp, "unit_rows", identifier, "snapshot_losses", snapshot.units[identifier].get("losses"), observed.get("snapshot_losses"))
        if expected.get("losses") is None:
            _diff(cmp, "unit_rows", identifier, "losses", None, observed.get("losses"))
            _diff(cmp, "unit_rows", identifier, "contrasts", None, observed.get("contrasts"))
            continue
        losses = observed.get("losses")
        if not isinstance(losses, Mapping):
            cmp.mismatch("unit_rows", identifier, "losses", "object", type(losses).__name__)
            continue
        for model in ref.INHERITED_MODEL_IDS:
            _diff(cmp, "unit_inherited", identifier, f"losses.{model}", snapshot.units[identifier].get("losses", {}).get(model), losses.get(model))
        _diff(cmp, "unit_bh", identifier, "losses.BH", expected["losses"]["BH"], losses.get("BH"), numeric=True)
        contrasts = observed.get("contrasts")
        if not isinstance(contrasts, Mapping):
            cmp.mismatch("unit_rows", identifier, "contrasts", "object", type(contrasts).__name__)
            continue
        for key in ref.SECONDARY_CONTRASTS:
            _diff(cmp, "unit_contrasts", identifier, f"contrasts.{key}", expected["contrasts"][key], contrasts.get(key), numeric=key not in ("H_withP", "P_noH"))

    strata = _index(_required(result, "stratum_rows", cmp), "stratum_id", cmp, "stratum_rows")
    if set(strata) != set(reference["strata"]):
        cmp.mismatch("stratum_rows", "stratum_id", "row_set", len(reference["strata"]), len(strata))
    for identifier, expected in reference["strata"].items():
        observed = strata.get(identifier)
        if observed is None:
            continue
        cmp.bump("stratum_rows")
        for field in ("stratum_id", "AN", "neuron", "status", "expected_units", "requested_units", "unrequested_units", "complete_estimable_units", "undefined_units"):
            _diff(cmp, "stratum_rows", identifier, field, expected.get(field), observed.get(field))
        _diff(cmp, "stratum_rows", identifier, "coverage", expected.get("coverage"), observed.get("coverage"))
        _diff(cmp, "stratum_primary", identifier, "primary_mean_contrast", expected.get("primary_mean_contrast"), observed.get("primary_mean_contrast"), numeric=True)
        for field in ("secondary_median_contrast", "secondary_range_contrast", "contrast_sign_counts", "mean_loss", "mean_DiD_H", "mean_BH_minus_B0", "psi_F_range", "psi_F_target_weighted_population_variance", "exact_constant_psi_F"):
            _diff(cmp, "stratum_secondary", identifier, field, expected.get(field), observed.get(field), numeric=(field not in ("contrast_sign_counts", "exact_constant_psi_F")))

    for section, allowed in (("unit_rows", UNIT_STATUSES), ("source_fold_rows", FOLD_STATUSES), ("stratum_rows", STRATUM_STATUSES)):
        for row in result.get(section, []) or []:
            if row.get("status") not in allowed:
                cmp.mismatch("guards", str(row.get("target_unit_id") or row.get("stratum_id")), "status", list(allowed), row.get("status"))
    return {
        "status": "INDEPENDENT_REFERENCE_MATCH" if cmp.mismatch_total == 0 else "INDEPENDENT_REFERENCE_MISMATCH",
        "mismatch_count": cmp.mismatch_total,
        "warning_count": cmp.warning_total,
        "mismatch_recorded": len(cmp.mismatches),
        "warning_recorded": len(cmp.warnings),
        "checked": dict(sorted(cmp.checked.items())),
        "mismatches": cmp.mismatches,
        "warnings": cmp.warnings,
    }
