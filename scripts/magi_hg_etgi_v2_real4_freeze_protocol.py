"""Freeze canonical protocol JSON for ETGI v2 Real-Mouse Phase 4 (etgi_v2_real4)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_real4_common as C4

CODE_FILES = [
    "scripts/magi_hg_etgi_v2_real4_freeze_protocol.py",
    "experiments/magi_hg_round/etgi_v2_real4_common.py",
    "experiments/magi_hg_round/etgi_v2_real4_engine.py",
    "experiments/magi_hg_round/etgi_v2_real4_eval.py",
    "experiments/magi_hg_round/etgi_v2_real4_runner.py",
    "experiments/magi_hg_round/etgi_v2_real4_validation.py",
    "experiments/magi_hg_round/etgi_v2_real4_score.py",
]


def main() -> None:
    prereq = C4.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")

    design_path = C4.ROOT / C4.DESIGN_DOC
    plan_path = C4.ROOT / C4.PLAN_DOC
    if not design_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("Missing REAL4 DESIGN or EXPERIMENT_PLAN doc")

    code_shas = {rel: C4.sha_file(C4.ROOT / rel) for rel in CODE_FILES}
    proto = {
        "schema": C4.SCHEMA_PROTOCOL,
        "status_text": C4.STATUS_TEXT,
        "cohort_caveat": C4.COHORT_CAVEAT,
        "clock_and_covariate_note": C4.CLOCK_AND_COVARIATE_NOTE,
        "baseline_commit": C4.BASELINE_COMMIT,
        "design_doc": C4.DESIGN_DOC,
        "plan_doc": C4.PLAN_DOC,
        "design_sha256": C4.sha_file(design_path),
        "plan_sha256": C4.sha_file(plan_path),
        "real4_code_sha256": code_shas,
        "outputs": dict(C4.OUTPUT_PATHS),
        "gate_order": list(C4.GATE_ORDER),
        "constants": dict(C4.REAL4_CONSTANTS),
        "v1_pinned_sha256": dict(prereq["v1_pinned_sha256"]),
        "p0_frozen_file_sha256": dict(prereq["p0_frozen_file_sha256"]),
        "d1_frozen_file_sha256": dict(prereq["d1_frozen_file_sha256"]),
        "d1r1_frozen_file_sha256": dict(prereq["d1r1_frozen_file_sha256"]),
        "d1r2_frozen_file_sha256": dict(prereq["d1r2_frozen_file_sha256"]),
        "d1r3_frozen_file_sha256": dict(prereq["d1r3_frozen_file_sha256"]),
        "real1_frozen_file_sha256": dict(prereq["real1_frozen_file_sha256"]),
        "real2_frozen_file_sha256": dict(prereq["real2_frozen_file_sha256"]),
        "real3_frozen_file_sha256": dict(prereq["real3_frozen_file_sha256"]),
        "m8_manifest_sha256": C4.M8_MANIFEST_SHA256,
        "m8_35_sha256": dict(prereq["m8_35_sha256"]),
        "all_finite": True,
    }
    proto.update(C4.governance_flags())
    body_sha = C4.protocol_body_sha256(proto)
    proto["protocol_sha256"] = body_sha
    C4.write_json_strict_atomic(C4.PROTOCOL_PATH, proto)
    file_sha = C4.sha_file(C4.PROTOCOL_PATH)
    chk = C4.check_protocol()
    if not chk["ok"]:
        raise RuntimeError(f"Post-write check failed: {chk['errors']}")
    print(f"FROZEN protocol_body_sha256={body_sha}")
    print(f"FROZEN protocol_file_sha256={file_sha}")
    print(f"FROZEN design_sha256={proto['design_sha256']}")
    print(f"FROZEN plan_sha256={proto['plan_sha256']}")
    print(f"FROZEN m8_files={len(prereq['m8_35_sha256'])} code_files={len(code_shas)}")


if __name__ == "__main__":
    main()
