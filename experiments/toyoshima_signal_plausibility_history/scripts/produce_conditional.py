"""Independent conditional-benefit producer (standard library only).

Reads exactly one file - experiments/toyoshima_support_stability/results.json,
whose sha256 must equal the frozen pin - and computes the pre-specified
hierarchy:

    per AN: equal-weight mean of available scored literal-neuron unit contrasts
    per animal: equal-weight mean of ANs that have at least one scored unit
    global: equal-weight mean/median over available animals

No pooling of all 62 units, no QC mask, no animal removal, no new fit/predict,
no epoch re-aggregation. Unsupported units stay null and are never imputed.

Usage:
    python -B -m experiments.toyoshima_signal_plausibility_history.scripts.produce_conditional --selfcheck
    python -B -m experiments.toyoshima_signal_plausibility_history.scripts.produce_conditional
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
DEFAULT_SOURCE = REPO_ROOT / "experiments" / "toyoshima_support_stability" / "results.json"
SOURCE_SHA_PIN = "4f9ce9932ff74f619c33334ff8cefa3ab3242d85d3ba713ae40cc7847bbac736"
CARD = EXP_DIR / "CARD.zh-CN.md"
OUT_JSON = EXP_DIR / "conditional_results.json"
SELFCHECK_JSON = EXP_DIR / "receipts" / "conditional_selfcheck.json"

CONTRASTS = (
    ("H_noP", "BH - B1", "primary"),
    ("H_vs_Q", "BH - BQ", "secondary non-nested substitute"),
    ("BH_minus_B0", "BH - B0", "B0 is the current sign-onehot setting, not a global constant"),
)
NEURON_ORDER = ("ASEL", "ASER", "BAGL", "BAGR")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mean(values):
    if not values:
        return None
    return math.fsum(values) / len(values)


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return math.fsum((ordered[mid - 1], ordered[mid])) / 2.0


def animal_sort_key(value):
    text = str(value)
    return (0, int(text)) if text.isdigit() else (1, text)


def contrast_value(row: dict, name: str):
    """Return the frozen contrast value for one unit row, or None when unavailable."""
    if row.get("status") != "scored":
        return None
    if name in ("H_noP", "H_vs_Q"):
        return row["contrasts"][name]
    if name == "BH_minus_B0":
        return row["losses"]["BH"] - row["losses"]["B0"]
    raise KeyError(name)


def build_coverage(rows: list) -> list:
    """Per animal: expected vs valid AN and neuron counts, plus per-AN breakdown."""
    animals = sorted({r["animal"] for r in rows}, key=animal_sort_key)
    out = []
    for animal in animals:
        a_rows = [r for r in rows if r["animal"] == animal]
        ans = sorted({r["AN"] for r in a_rows})
        per_an = []
        for an in ans:
            an_rows = [r for r in a_rows if r["AN"] == an]
            scored = [r for r in an_rows if r.get("status") == "scored"]
            per_an.append(
                {
                    "AN": an,
                    "unit_ids": [r["target_unit_id"] for r in an_rows],
                    "expected_units": len(an_rows),
                    "valid_units": len(scored),
                    "excluded_units": [
                        {"target_unit_id": r["target_unit_id"], "status": r.get("status")}
                        for r in an_rows
                        if r.get("status") != "scored"
                    ],
                    "neurons_present": sorted({r["neuron"] for r in an_rows}),
                }
            )
        out.append(
            {
                "animal": animal,
                "expected_an": len(ans),
                "valid_an": sum(1 for a in per_an if a["valid_units"] > 0),
                "expected_units": len(a_rows),
                "valid_units": sum(1 for r in a_rows if r.get("status") == "scored"),
                "per_an": per_an,
            }
        )
    return out


def compute(rows: list) -> dict:
    animals = sorted({r["animal"] for r in rows}, key=animal_sort_key)
    result = {"animal_count": len(animals), "contrasts": {}}
    for name, definition, role in CONTRASTS:
        per_animal = []
        for animal in animals:
            a_rows = [r for r in rows if r["animal"] == animal]
            ans = sorted({r["AN"] for r in a_rows})
            an_means = []
            an_detail = []
            for an in ans:
                an_rows = [r for r in a_rows if r["AN"] == an]
                vals = [contrast_value(r, name) for r in an_rows]
                scored = [(r["neuron"], v) for r, v in zip(an_rows, vals) if v is not None]
                neuron_values = sorted(scored)
                d = mean([v for _, v in neuron_values])
                an_detail.append(
                    {
                        "AN": an,
                        "d": d,
                        "n_units": len(neuron_values),
                        "neurons": [n for n, _ in neuron_values],
                        "unit_values": [{"neuron": n, "value": v} for n, v in neuron_values],
                        "expected_units": len(an_rows),
                    }
                )
                if d is not None:
                    an_means.append(d)
            per_animal.append(
                {
                    "animal": animal,
                    "D": mean(an_means),
                    "available_an": len(an_means),
                    "expected_an": len(ans),
                    "per_an": an_detail,
                }
            )
        available = [a["D"] for a in per_animal if a["D"] is not None]
        negative = sum(1 for v in available if v < 0)
        positive = sum(1 for v in available if v > 0)
        zero = sum(1 for v in available if v == 0)
        result["contrasts"][name] = {
            "definition": definition,
            "role": role,
            "per_animal": per_animal,
            "global": {
                "mean": mean(available),
                "median": median(available),
                "negative_animals": negative,
                "zero_animals": zero,
                "positive_animals": positive,
                "improvement_fraction": (negative / len(available)) if available else None,
                "effective_animals": len(available),
                "excluded_animals": [a["animal"] for a in per_animal if a["D"] is None],
            },
        }
    return result


def pooled_for_control(rows: list, name: str):
    vals = [contrast_value(r, name) for r in rows]
    vals = [v for v in vals if v is not None]
    return mean(vals)


def selfcheck() -> dict:
    """A/B/C hand control; also proves the hierarchy differs from naive pooling."""
    def unit(animal, an, neuron, value, status="scored"):
        row = {
            "animal": animal,
            "AN": an,
            "neuron": neuron,
            "status": status,
            "target_unit_id": f"animal={animal}|AN={an}|neuron={neuron}",
        }
        if status == "scored":
            row["contrasts"] = {"H_noP": value, "H_vs_Q": value}
            row["losses"] = {"BH": value, "B1": 0.0, "BQ": 0.0, "B0": 0.0}
        return row

    rows = [
        unit("A", 0, "ASEL", -3.0),
        unit("A", 0, "ASER", +1.0),
        unit("A", 1, "ASEL", +2.0),
        unit("B", 0, "ASEL", -2.0),
        unit("C", 0, "ASEL", None, status="unsupported_target_unit"),
    ]
    got = compute(rows)["contrasts"]["H_noP"]
    by_animal = {a["animal"]: a for a in got["per_animal"]}
    naive = pooled_for_control(rows, "H_noP")
    checks = {
        "D_A_equals_plus_0_5": by_animal["A"]["D"] == 0.5,
        "D_B_equals_minus_2": by_animal["B"]["D"] == -2.0,
        "D_C_is_null": by_animal["C"]["D"] is None,
        "global_mean_equals_minus_0_75": got["global"]["mean"] == -0.75,
        "global_median_equals_minus_0_75": got["global"]["median"] == -0.75,
        "counts_neg1_zero0_pos1": (
            got["global"]["negative_animals"],
            got["global"]["zero_animals"],
            got["global"]["positive_animals"],
        )
        == (1, 0, 1),
        "improvement_fraction_equals_0_5": got["global"]["improvement_fraction"] == 0.5,
        "effective_animals_equals_2": got["global"]["effective_animals"] == 2,
        "excluded_animal_is_C": got["global"]["excluded_animals"] == ["C"],
        "naive_pool_equals_minus_0_5": naive == -0.5,
        "naive_differs_from_hierarchical": naive != got["global"]["mean"],
    }
    return {
        "rows_used": len(rows),
        "computed": {
            "D_A": by_animal["A"]["D"],
            "D_B": by_animal["B"]["D"],
            "D_C": by_animal["C"]["D"],
            "global_mean": got["global"]["mean"],
            "global_median": got["global"]["median"],
            "improvement_fraction": got["global"]["improvement_fraction"],
            "effective_animals": got["global"]["effective_animals"],
            "naive_pooled_unit_mean": naive,
        },
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def coverage_vs_result(coverage: list, result: dict) -> dict:
    """Every expected unit must appear either as a scored value or as an explicit exclusion."""
    mismatches = []
    for animal in coverage:
        for an in animal["per_an"]:
            ids = set(an["unit_ids"])
            excluded = {e["target_unit_id"] for e in an["excluded_units"]}
            for name in ("H_noP", "H_vs_Q", "BH_minus_B0"):
                found = set()
                for a in result["contrasts"][name]["per_animal"]:
                    if a["animal"] != animal["animal"]:
                        continue
                    for d in a["per_an"]:
                        if d["AN"] != an["AN"]:
                            continue
                        for u in d["unit_values"]:
                            found.add(f"animal={animal['animal']}|AN={an['AN']}|neuron={u['neuron']}")
                if found | excluded != ids:
                    mismatches.append(
                        {
                            "contrast": name,
                            "animal": animal["animal"],
                            "AN": an["AN"],
                            "missing": sorted(ids - (found | excluded)),
                            "unexpected": sorted((found | excluded) - ids),
                        }
                    )
    return {"ok": not mismatches, "mismatches": mismatches}


def build_doc(source: Path, rows: list, result: dict, coverage: list, check: dict) -> dict:
    model_means = {}
    for model in ("B0", "B1", "BH", "BQ"):
        vals = [r["losses"][model] for r in rows if r.get("status") == "scored"]
        model_means[model] = {"mean_over_scored_units": mean(vals), "n_units": len(vals)}
    return {
        "schema": "toyoshima_signal_plausibility_history_conditional_results_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "visual_status": "NOT_VERIFIED_SIGNAL_CONTENT_UNAVAILABLE",
        "visual_status_note": "No real trace PNG exists. These numbers are conditional on the existing processed signals and say nothing about their visual plausibility.",
        "source": {
            "path": str(source.relative_to(REPO_ROOT)),
            "sha256": sha256_file(source),
            "sha256_pin": SOURCE_SHA_PIN,
            "matches_pin": sha256_file(source) == SOURCE_SHA_PIN,
        },
        "card": {"path": str(CARD.relative_to(REPO_ROOT)), "sha256": sha256_file(CARD)},
        "code": {
            "path": "scripts/produce_conditional.py",
            "sha256": sha256_file(Path(__file__)),
            "arithmetic": "math.fsum per level; median as average of the two middle order statistics",
            "imports": ["argparse", "hashlib", "json", "math", "platform", "sys", "datetime", "pathlib", "os"],
            "third_party_dependency": "none (standard library only)",
        },
        "cohort": {
            "animals": result["animal_count"],
            "animal_an_units": len({(r["animal"], r["AN"]) for r in rows}),
            "unit_rows": len(rows),
            "scored_units": sum(1 for r in rows if r.get("status") == "scored"),
            "unsupported_units": sum(1 for r in rows if r.get("status") != "scored"),
            "record_rows_in_source": None,
        },
        "definitions": {
            "available_unit": "unit_risks row with status == 'scored'",
            "excluded_unit": "status == 'unsupported_target_unit'; kept as null, never imputed",
            "hierarchy": "AN-level equal-weight neuron mean -> animal-level equal-weight AN mean -> equal-weight animal mean",
            "qc_mask": "none; no animal or unit removed for loss size, leverage, risk, or instability",
        },
        "coverage": coverage,
        "coverage_check": check,
        "contrasts": result["contrasts"],
        "background_model_means": {
            "note": "descriptive only; all four reported together, none selected as a headline",
            "per_model": model_means,
        },
        "controls": {
            "selfcheck": selfcheck(),
            "hierarchy_not_pooled": "the 62 scored units are never averaged as one pool in any reported statistic",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.selfcheck:
        doc = {
            "schema": "toyoshima_signal_plausibility_history_conditional_selfcheck_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": "A/B/C hand control run before the real conditional computation",
            "code_sha256": sha256_file(Path(__file__)),
            "result": selfcheck(),
        }
        if SELFCHECK_JSON.exists() and not args.force:
            print(f"refusing to overwrite {SELFCHECK_JSON}", file=sys.stderr)
            return 2
        SELFCHECK_JSON.parent.mkdir(parents=True, exist_ok=True)
        SELFCHECK_JSON.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(doc["result"]["checks"], indent=1))
        return 0 if doc["result"]["all_passed"] else 1

    source = Path(args.source)
    if sha256_file(source) != SOURCE_SHA_PIN:
        print("source sha256 does not match the frozen pin; stopping", file=sys.stderr)
        return 2
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = payload["unit_risks"]
    result = compute(rows)
    coverage = build_coverage(rows)
    check = coverage_vs_result(coverage, result)
    control = selfcheck()
    if not control["all_passed"]:
        print("hand control failed; refusing to emit results", file=sys.stderr)
        return 3
    if not check["ok"]:
        print("coverage check failed; refusing to emit results", file=sys.stderr)
        return 4
    doc = build_doc(source, rows, result, coverage, check)
    doc["cohort"]["record_rows_in_source"] = payload["row_counts"]["record_rows"]
    doc["run"] = {
        "command": " ".join(sys.argv),
        "cwd": str(Path.cwd()),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "env": {k: os.environ.get(k) for k in ("PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "exit": 0,
    }
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "written": str(out),
                "sha256": sha256_file(out),
                "source_sha256": doc["source"]["sha256"],
                "contrasts": {
                    k: {
                        "mean": v["global"]["mean"],
                        "median": v["global"]["median"],
                        "neg": v["global"]["negative_animals"],
                        "zero": v["global"]["zero_animals"],
                        "pos": v["global"]["positive_animals"],
                        "fraction": v["global"]["improvement_fraction"],
                        "effective_animals": v["global"]["effective_animals"],
                    }
                    for k, v in doc["contrasts"].items()
                },
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
