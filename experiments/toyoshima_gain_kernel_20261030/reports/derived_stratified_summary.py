"""DERIVED-ONLY repair: rebuild animal_level_summary keyed BY ANESTHESIA STRATUM.

Reads the already-sealed reports/results.json (record_results only). No refit,
no case mutation, no archive rewrite. Mirrors the aggregation semantics of
_comparison_summary() in gain_experiment.py, with the one difference being the key
now carries the stratum.

Reason: gain_experiment.py line 1526 built keys as
    f"{analysis_key}/{calibration}/{assessment}/{group}"
inside a `for anesthesia in strata:` loop, so the last stratum overwrote the
earlier one. In primary20 that silently dropped anesthesia 0 (11 animals) and kept
only anesthesia 1 (8 animals).
"""
import json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("all_named", "prespecified_sensory", "ASEL_only", "ASER_only")

def load():
    return json.loads((ROOT / "reports/results.json").read_text())

def mean(xs):
    return float(sum(xs) / len(xs)) if xs else None

def build(data):
    record_metas = data['record_results']
    recency_src = data['animal_level_summary']
    out = {}
    for scenario in ("primary20", "row_clock_all24_far_only"):
        selected = [m for m in record_metas if m["scenario"] == scenario]
        strata = sorted({int(m["anesthesia"]) for m in selected})
        for anesthesia in strata:
            rows = [m for m in selected if int(m["anesthesia"]) == anesthesia]
            eligible = sorted({m["animal"] for m in rows}, key=int)
            for analysis_key in ("primary", "secondary"):
                arms = ("shared_input_only", "offset_only", "input_gain_primary",
                        "drift_nuisance_control", "phase_template_control",
                        "five_coefficient_flexibility_reference") if analysis_key == "primary" else \
                       ("shared_AR_level", "offset_only", "input_block_gain")
                parts = sorted({(e["calibration"], e["assessment"])
                                for m in rows for e in m["metrics"].get(analysis_key, [])})
                for cal, assess in parts:
                    for group in GROUPS:
                        losses, coverage = {}, []
                        for m in rows:
                            entry = next((c for c in m["metrics"].get(analysis_key, [])
                                          if c["calibration"] == cal and c["assessment"] == assess), None)
                            if entry is None or group not in entry.get("groups", {}):
                                coverage.append({"sample_id": m["sample_id"], "animal": m["animal"],
                                                 "status": "missing_metric_partition", "matched_channels": 0})
                                continue
                            g = entry["groups"][group]
                            coverage.append({"sample_id": m["sample_id"], "animal": m["animal"],
                                             "status": "reported", "matched_channels": g["matched_channels"],
                                             "expected_channels": g["expected_channels"],
                                             "coverage_fraction": g["coverage_fraction_of_expected"]})
                            for arm in arms:
                                for metric in ("mse", "mae"):
                                    v = g["arms"][arm].get(metric)
                                    if v is not None:
                                        losses.setdefault(m["animal"], {}).setdefault(arm, {}).setdefault(metric, []).append(float(v))
                        animal_means = {a: {arm: {mt: mean(losses.get(a, {}).get(arm, {}).get(mt, [])) for mt in ("mse", "mae")}
                                            for arm in arms} for a in eligible}
                        pairings = [("input_gain_primary", "offset_only"),
                                    ("input_gain_primary", "drift_nuisance_control"),
                                    ("input_gain_primary", "phase_template_control"),
                                    ("input_gain_primary", "five_coefficient_flexibility_reference")] \
                                   if analysis_key == "primary" else [("input_block_gain", "offset_only")]
                        contrasts = {}
                        for treat, ctrl in pairings:
                            rel, undef = [], []
                            for a in eligible:
                                den = animal_means.get(a, {}).get(ctrl, {}).get("mse")
                                num = animal_means.get(a, {}).get(treat, {}).get("mse")
                                if den is None or num is None or den == 0:
                                    undef.append(a)
                                else:
                                    rel.append((a, (den - num) / den))
                            vals = [v for _, v in rel]
                            contrasts[f"{treat}_vs_{ctrl}"] = {
                                "eligible_animal_denominator": len(eligible),
                                "defined_animal_count": len(vals),
                                "undefined_animal_ids": undef,
                                "positive_fraction_all_eligible": (sum(v > 0 for v in vals) / len(eligible)) if eligible else None,
                                "median_relative_mse_reduction_defined": float(statistics.median(vals)) if vals else None,
                                "range_defined": [float(min(vals)), float(max(vals))] if vals else None,
                                "animal_relative_values": [{"animal": a, "value": v} for a, v in rel],
                                "convention": "descriptive reused-cohort effect size only; undefined stay in denominator; no population p/CI",
                            }
                        key = f"{scenario}/an{anesthesia}/{analysis_key}/{cal}/{assess}/{group}"
                        out[key] = {"scenario": scenario, "anesthesia": anesthesia,
                                    "analysis": analysis_key, "calibration": cal, "assessment": assess,
                                    "group": group, "animal_loss_means": animal_means,
                                    "eligible_animal_ids": eligible, "record_coverage": coverage,
                                    "contrasts": contrasts}
            # recency paired far: archived cells are ALREADY stratum-keyed and their
            # .arms block (median signed/abs MSE difference, within +/-5% fraction,
            # MAE means/differences/undefined lists) is correct. Copy VERBATIM so no
            # derived statistic is dropped or recomputed; only the key is re-spaced.
            if scenario == "primary20":
                src = recency_src.get(scenario, {})
                for group in GROUPS:
                    k = f"recency_paired_far/{anesthesia}/{group}"
                    if k in src:
                        out[f"{scenario}/an{anesthesia}/recency_paired_far/{group}"] = json.loads(
                            json.dumps(src[k]))
    return out

if __name__ == "__main__":
    data = load()
    built = build(data)
    payload = {
        "schema": "toyoshima_gain_kernel_animal_level_summary_by_anesthesia_v1",
        "status": "DERIVED_ONLY_CORRECTION_OF_AGGREGATION_KEY_BUG",
        "derived_from": {"file": "reports/results.json",
                         "note": "record_results only; per-case metrics were not recomputed"},
        "bug": "gain_experiment.py line 1526 used a key without the anesthesia component inside a per-stratum loop, so the last stratum overwrote earlier strata",
        "sealed_artifact_untouched": True,
        "refit": False,
        "case_count": data["case_count"],
        "cell_count": len(built),
        "cells": built,
    }
    (ROOT / "reports/animal_level_summary_by_anesthesia.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(built), "case_count": data["case_count"]}))
