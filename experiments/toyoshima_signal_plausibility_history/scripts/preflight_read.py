"""Read-only preflight for the Toyoshima signal-plausibility figures.

Verifies, for each of the 20 cohort records in the frozen source plan:
  * signal .npy sha256 / dtype / shape / nbytes match the plan;
  * label .txt sha256 and line count match the plan;
  * each literal primary neuron row (ASEL/ASER/BAGL/BAGR) maps one-to-one:
    for status "present" the exact 1-based line must equal the neuron name,
    for status "missing_label" the neuron name must not appear as a line.

Reads nothing but the 40 declared files plus the plan itself. Writes a manifest
to the --out path (default receipts/input_manifest.json) and refuses to
overwrite an existing file. No values are modified, smoothed, or imputed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
PLAN_PATH = REPO_ROOT / "experiments" / "toyoshima_state_sufficiency" / "source_plan.json"
CONTRACT_PATH = REPO_ROOT / "experiments" / "toyoshima_observable_state" / "data_contract" / "contract.json"
PLAN_SHA = "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe"
CONTRACT_SHA = "c84315955a73fd9d38e5034e203429a69d22c16b1a3f01d902b019d19cefa82e"
DATA_ROOT = REPO_ROOT.parent / "data_ladder" / "c_elegans_salt"
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
MANIFEST_PATH = EXP_DIR / "receipts" / "input_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(MANIFEST_PATH), help="manifest output path; refuses to overwrite an existing file")
    args = ap.parse_args()
    manifest_path = Path(args.out)
    if manifest_path.exists():
        print(f"refusing to overwrite existing manifest: {manifest_path}", file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest: dict = {
        "schema": "toyoshima_signal_plausibility_history_input_manifest_v1",
        "created_utc": started,
        "plan": {"path": str(PLAN_PATH.relative_to(REPO_ROOT)), "expected_sha256": PLAN_SHA},
        "contract": {"path": str(CONTRACT_PATH.relative_to(REPO_ROOT)), "expected_sha256": CONTRACT_SHA},
        "data_root_resolved": str(DATA_ROOT),
        "records": [],
        "failures": [],
    }

    for label, path, expected in (("plan", PLAN_PATH, PLAN_SHA), ("contract", CONTRACT_PATH, CONTRACT_SHA)):
        try:
            got = sha256_file(path)
        except OSError as exc:
            manifest["failures"].append({"step": f"{label}_read", "path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        manifest[label]["sha256"] = got
        manifest[label]["sha256_matches"] = got == expected
        if got != expected:
            manifest["failures"].append({"step": f"{label}_sha256", "path": str(path), "expected": expected, "got": got})

    if not manifest["failures"]:
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        manifest["cohort"] = {
            "record_count": plan["cohort"]["record_count"],
            "distinct_animals": plan["cohort"]["distinct_animals"],
            "animal_an_units": plan["cohort"]["animal_an_units"],
            "record_neuron_slots": plan["cohort"]["record_neuron_slots"],
            "record_anchor_count": plan["cohort"]["record_anchor_count"],
            "record_label_counts": plan["cohort"]["record_label_counts"],
            "record_order": [r["sample_id"] for r in plan["records"]],
        }

        import numpy as np

        for index, rec in enumerate(plan["records"], start=1):
            sid = rec["sample_id"]
            entry = {
                "figure_index": index,
                "sample_id": sid,
                "animal": rec["animal"],
                "anesthesia": rec["anesthesia"],
                "animal_an_unit_id": rec["animal_an_unit_id"],
                "signal": {
                    "declared_path": rec["signal"]["path"],
                    "declared_sha256": rec["signal"]["sha256"],
                },
                "labels": {
                    "declared_path": rec["labels"]["path"],
                    "declared_sha256": rec["labels"]["sha256"],
                    "line_count": rec["labels"]["line_count"],
                },
                "neurons": {},
            }
            sig_path = DATA_ROOT / "calcium" / f"{sid}.npy"
            lab_path = DATA_ROOT / "calcium_ids" / f"{sid}.txt"
            try:
                entry["signal"]["resolved_path"] = str(sig_path)
                entry["signal"]["size_bytes"] = sig_path.stat().st_size
                entry["signal"]["sha256"] = sha256_file(sig_path)
                entry["signal"]["sha256_matches"] = entry["signal"]["sha256"] == rec["signal"]["sha256"]
                entry["signal"]["size_matches_plan_nbytes"] = (
                    entry["signal"]["size_bytes"] == rec["signal"]["array_nbytes"] + 128
                )
                arr = np.load(sig_path, mmap_mode="r", allow_pickle=False)
                entry["signal"]["dtype"] = str(arr.dtype)
                entry["signal"]["shape"] = list(arr.shape)
                entry["signal"]["nbytes"] = int(arr.nbytes)
                entry["signal"]["dtype_matches"] = str(arr.dtype) == rec["signal"]["dtype"]
                entry["signal"]["shape_matches"] = list(arr.shape) == list(rec["signal"]["shape"])
                entry["signal"]["read_ok"] = True
            except OSError as exc:
                entry["signal"]["read_ok"] = False
                entry["signal"]["read_error"] = f"{type(exc).__name__}: {exc}"
                manifest["failures"].append(
                    {
                        "step": "signal_read",
                        "sample_id": sid,
                        "path": str(sig_path),
                        "error": entry["signal"]["read_error"],
                    }
                )

            try:
                entry["labels"]["resolved_path"] = str(lab_path)
                entry["labels"]["read_ok"] = True
                entry["labels"]["sha256"] = sha256_file(lab_path)
                entry["labels"]["sha256_matches"] = entry["labels"]["sha256"] == rec["labels"]["sha256"]
                lines = lab_path.read_text(encoding="utf-8").splitlines()
                entry["labels"]["observed_line_count"] = len(lines)
                entry["labels"]["line_count_matches"] = len(lines) == rec["labels"]["line_count"]
                stripped = [ln.strip() for ln in lines]
                for neuron in NEURONS:
                    spec = rec["labels"]["literal_primary_rows"][neuron]
                    if spec["status"] == "present":
                        lineno = int(spec["line_1based"])
                        raw = stripped[lineno - 1] if 0 < lineno <= len(stripped) else None
                        entry["neurons"][neuron] = {
                            "status": "present",
                            "line_1based": lineno,
                            "raw_line": raw,
                            "line_equals_neuron": raw == neuron,
                            "row_index0": lineno - 1,
                            "row_in_range": (
                                0 <= lineno - 1 < entry["signal"]["shape"][0]
                                if "shape" in entry["signal"]
                                else None
                            ),
                        }
                        if raw != neuron:
                            manifest["failures"].append(
                                {"step": "label_mismatch", "sample_id": sid, "neuron": neuron, "expected": neuron, "got": raw}
                            )
                        if entry["neurons"][neuron]["row_in_range"] is False:
                            manifest["failures"].append(
                                {"step": "label_row_out_of_range", "sample_id": sid, "neuron": neuron, "line_1based": lineno}
                            )
                    else:
                        hits = [i + 1 for i, ln in enumerate(stripped) if ln == neuron]
                        entry["neurons"][neuron] = {
                            "status": "missing_label",
                            "line_1based": None,
                            "exact_name_line_hits": hits,
                        }
                        if hits:
                            manifest["failures"].append(
                                {"step": "missing_label_present", "sample_id": sid, "neuron": neuron, "hits": hits}
                            )
            except OSError as exc:
                entry["labels"]["read_ok"] = False
                entry["labels"]["read_error"] = f"{type(exc).__name__}: {exc}"
                manifest["failures"].append(
                    {
                        "step": "label_read",
                        "sample_id": sid,
                        "path": str(lab_path),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            manifest["records"].append(entry)

    present = sum(
        1
        for rec in manifest["records"]
        for n in rec.get("neurons", {}).values()
        if n.get("status") == "present"
    )
    manifest["counts"] = {
        "records": len(manifest["records"]),
        "present_label_slots": present,
        "missing_label_slots": len(manifest["records"]) * len(NEURONS) - present,
        "failures": len(manifest["failures"]),
    }
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with manifest_path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    except FileExistsError:
        print(f"refusing to overwrite existing manifest: {manifest_path}", file=sys.stderr)
        return 2
    print(json.dumps(manifest["counts"], indent=1))
    if manifest["failures"]:
        print(json.dumps(manifest["failures"][:5], indent=1, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
