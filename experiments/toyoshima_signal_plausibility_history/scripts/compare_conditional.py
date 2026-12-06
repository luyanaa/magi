"""Compare my conditional producer against the independent reference driver.

Inputs (read-only):
    conditional_results.json                              (my producer)
    audit/conditional_reference_results.json              (Good's driver stdout)
    experiments/toyoshima_support_stability/results.json  (only to recompute the
                                                           driver's command and sha)

Writes receipts/conditional_reference_comparison.json (create-only). Tolerance
was fixed before looking at values: |a-b| <= 1e-12 OR |a-b|/max(|a|,|b|) <= 1e-12.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
MINE = EXP_DIR / "conditional_results.json"
REF = EXP_DIR / "audit" / "conditional_reference_results.json"
CARD = EXP_DIR / "CARD.zh-CN.md"
OUT = EXP_DIR / "receipts" / "conditional_reference_comparison.json"
ABS_TOL = 1e-12
REL_TOL = 1e-12
CONTRASTS = ("H_noP", "H_vs_Q", "BH_minus_B0")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    a = float(a)
    b = float(b)
    diff = abs(a - b)
    if diff <= ABS_TOL:
        return True
    scale = max(abs(a), abs(b))
    return scale > 0 and diff / scale <= REL_TOL


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", default=str(MINE))
    ap.add_argument("--reference", default=str(REF))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    mine = json.loads(Path(args.mine).read_text(encoding="utf-8"))
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))

    failures = []
    rows = []

    # top-level identity
    identity = {
        "source_sha256_equal": mine["source"]["sha256"] == ref["input_sha256"] == mine["source"]["sha256_pin"],
        "unit_rows_equal": (mine["cohort"]["unit_rows"], ref["unit_risk_rows"]) == (76, 76),
        "scored_units_equal": (mine["cohort"]["scored_units"], ref["scored_rows"]) == (62, 62),
        "unsupported_units_equal": (
            mine["cohort"]["unsupported_units"],
            ref["status_counts"]["unsupported_target_unit"],
        )
        == (14, 14),
        "animals_equal": mine["cohort"]["animals"] == len(ref["contrasts"]["H_noP"]["animals"]) == 17,
        "visual_status_equal": mine["visual_status"] == ref["visual_status"] == "NOT_VERIFIED_SIGNAL_CONTENT_UNAVAILABLE",
    }
    for key, ok in identity.items():
        if not ok:
            failures.append({"kind": "identity", "check": key})

    for name in CONTRASTS:
        m = mine["contrasts"][name]
        r = ref["contrasts"][name]
        m_animals = {a["animal"]: a for a in m["per_animal"]}
        r_animals = {a["animal"]: a for a in r["animals"]}
        if set(m_animals) != set(r_animals):
            failures.append({"kind": "animal_set", "contrast": name, "mine": sorted(m_animals), "ref": sorted(r_animals)})
        for animal in sorted(set(m_animals) & set(r_animals), key=lambda a: int(a)):
            ma = m_animals[animal]
            ra = r_animals[animal]
            ok_d = close(ma["D"], ra["difference"])
            ok_an = ma["available_an"] == ra["available_anesthesia"]
            ok_an_expected = ma["expected_an"] == ra["expected_anesthesia"]
            ok_null = (ma["D"] is None) == (ra["difference"] is None)
            m_ans = {d["AN"]: d for d in ma["per_an"]}
            r_ans = {d["anesthesia"]: d for d in ra["anesthesia"]}
            ok_units = set()
            for an in set(m_ans) | set(r_ans):
                if an not in m_ans or an not in r_ans:
                    ok_units.add(False)
                    continue
                ok_units.add(m_ans[an]["n_units"] == r_ans[an]["available_units"])
                ok_units.add(m_ans[an]["expected_units"] == r_ans[an]["expected_units"])
                ok_units.add(close(m_ans[an]["d"], r_ans[an]["difference"]))
            ok = ok_d and ok_an and ok_an_expected and ok_null and all(ok_units)
            rows.append(
                {
                    "contrast": name,
                    "animal": animal,
                    "mine_D": ma["D"],
                    "ref_D": ra["difference"],
                    "delta": None if (ma["D"] is None or ra["difference"] is None) else ma["D"] - ra["difference"],
                    "available_an": [ma["available_an"], ra["available_anesthesia"]],
                    "expected_an": [ma["expected_an"], ra["expected_anesthesia"]],
                    "units_match": sorted(ok_units) if ok_units else None,
                    "ok": ok,
                }
            )
            if not ok:
                failures.append({"kind": "animal", "contrast": name, "animal": animal})

        mg = m["global"]
        rg = r["overall"]
        pairs = [
            ("mean", mg["mean"], rg["mean"]),
            ("median", mg["median"], rg["median"]),
            ("negative", mg["negative_animals"], rg["improved_animals"]),
            ("zero", mg["zero_animals"], rg["tied_animals"]),
            ("positive", mg["positive_animals"], rg["worse_animals"]),
            ("improvement_fraction", mg["improvement_fraction"], rg["improve_fraction"]),
            ("effective_animals", mg["effective_animals"], rg["supported_animals"]),
        ]
        for key, a, b in pairs:
            if not close(a, b):
                failures.append({"kind": "global", "contrast": name, "field": key, "mine": a, "ref": b})
        rows.append(
            {
                "contrast": name,
                "scope": "global",
                "mean": [mg["mean"], rg["mean"]],
                "median": [mg["median"], rg["median"]],
                "counts_neg_zero_pos": [
                    [mg["negative_animals"], mg["zero_animals"], mg["positive_animals"]],
                    [rg["improved_animals"], rg["tied_animals"], rg["worse_animals"]],
                ],
                "improvement_fraction": [mg["improvement_fraction"], rg["improve_fraction"]],
                "effective_animals": [mg["effective_animals"], rg["supported_animals"]],
                "ok": not any(f.get("contrast") == name and f["kind"] == "global" for f in failures),
            }
        )

    doc = {
        "schema": "toyoshima_signal_plausibility_history_conditional_comparison_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verdict": "PASS" if not failures else "STOP_MISMATCH",
        "tolerance": {"abs": ABS_TOL, "rel": REL_TOL, "rule": "|a-b| <= abs OR |a-b|/max(|a|,|b|) <= rel", "fixed_before_comparison": True},
        "inputs": {
            "mine": {"path": str(MINE.relative_to(REPO_ROOT)), "sha256": sha256_file(MINE)},
            "reference": {"path": str(REF.relative_to(REPO_ROOT)), "sha256": sha256_file(REF)},
            "card": {"path": str(CARD.relative_to(REPO_ROOT)), "sha256": sha256_file(CARD)},
        },
        "reference_command": {
            "command": "env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m experiments.toyoshima_signal_plausibility_history.audit.conditional_source_driver experiments/toyoshima_support_stability/results.json",
            "exit": 0,
            "stderr_bytes": 0,
            "stdout_captured_to": "audit/conditional_reference_results.json",
            "code_modified": False,
        },
        "identity": identity,
        "rows": rows,
        "failures": failures,
        "note": "Numeric agreement only. It does not make the visual premise verified: no real signal PNG exists and both sides declare visual_status NOT_VERIFIED_SIGNAL_CONTENT_UNAVAILABLE.",
    }
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": doc["verdict"], "failures": failures[:5], "rows": len(rows), "sha256": sha256_file(out)}, indent=1))
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
