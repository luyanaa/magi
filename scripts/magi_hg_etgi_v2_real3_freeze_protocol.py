"""Freeze canonical protocol JSON for ETGI v2 Real-Mouse Phase 3 (etgi_v2_real3)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_real3_common as RC

CODE_FILES = [
    "scripts/magi_hg_etgi_v2_real3_freeze_protocol.py",
    "experiments/magi_hg_round/etgi_v2_real3_common.py",
    "experiments/magi_hg_round/etgi_v2_real3_engine.py",
    "experiments/magi_hg_round/etgi_v2_real3_eval.py",
    "experiments/magi_hg_round/etgi_v2_real3_runner.py",
    "experiments/magi_hg_round/etgi_v2_real3_validation.py",
    "experiments/magi_hg_round/etgi_v2_real3_score.py",
]


def main() -> None:
    prereq = RC.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")

    design_path = RC.ROOT / RC.DESIGN_DOC
    plan_path = RC.ROOT / RC.PLAN_DOC
    if not design_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("Missing REAL3 DESIGN or EXPERIMENT_PLAN doc")

    code_shas = {rel: RC.sha_file(RC.ROOT / rel) for rel in CODE_FILES}
    proto = {
        "schema": RC.SCHEMA_PROTOCOL,
        "status_text": RC.STATUS_TEXT,
        "cohort_caveat": RC.COHORT_CAVEAT,
        "clock_and_covariate_note": RC.CLOCK_AND_COVARIATE_NOTE,
        "baseline_commit": RC.BASELINE_COMMIT,
        "design_doc": RC.DESIGN_DOC,
        "plan_doc": RC.PLAN_DOC,
        "design_sha256": RC.sha_file(design_path),
        "plan_sha256": RC.sha_file(plan_path),
        "real3_code_sha256": code_shas,
        "outputs": dict(RC.OUTPUT_PATHS),
        "gate_order": list(RC.GATE_ORDER),
        "constants": dict(RC.REAL3_CONSTANTS),
        "v1_pinned_sha256": dict(prereq["v1_pinned_sha256"]),
        "p0_frozen_file_sha256": dict(prereq["p0_frozen_file_sha256"]),
        "d1_frozen_file_sha256": dict(prereq["d1_frozen_file_sha256"]),
        "d1r1_frozen_file_sha256": dict(prereq["d1r1_frozen_file_sha256"]),
        "d1r2_frozen_file_sha256": dict(prereq["d1r2_frozen_file_sha256"]),
        "d1r3_frozen_file_sha256": dict(prereq["d1r3_frozen_file_sha256"]),
        "real1_frozen_file_sha256": dict(prereq["real1_frozen_file_sha256"]),
        "real2_frozen_file_sha256": dict(prereq["real2_frozen_file_sha256"]),
        "m8_manifest_sha256": RC.M8_MANIFEST_SHA256,
        "m8_35_sha256": dict(prereq["m8_35_sha256"]),
        "all_finite": True,
    }
    proto.update(RC.governance_flags())
    body_sha = RC.protocol_body_sha256(proto)
    proto["protocol_sha256"] = body_sha
    RC.write_json_strict_atomic(RC.PROTOCOL_PATH, proto)
    file_sha = RC.sha_file(RC.PROTOCOL_PATH)
    chk = RC.check_protocol()
    if not chk["ok"]:
        raise RuntimeError(f"Post-write check failed: {chk['errors']}")
    print(f"FROZEN protocol_body_sha256={body_sha}")
    print(f"FROZEN protocol_file_sha256={file_sha}")
    print(f"FROZEN design_sha256={proto['design_sha256']}")
    print(f"FROZEN plan_sha256={proto['plan_sha256']}")
    print(f"FROZEN m8_files={len(prereq['m8_35_sha256'])} code_files={len(code_shas)}")


if __name__ == "__main__":
    main()
