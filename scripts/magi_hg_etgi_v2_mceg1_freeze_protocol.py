"""Freeze canonical protocol JSON for ETGI v2 MCEG1 (etgi_v2_mceg1)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_mceg1_common as CM

CODE_FILES = [
    "scripts/magi_hg_etgi_v2_mceg1_freeze_protocol.py",
    "experiments/magi_hg_round/etgi_v2_mceg1_common.py",
    "experiments/magi_hg_round/etgi_v2_mceg1_engine.py",
    "experiments/magi_hg_round/etgi_v2_mceg1_eval.py",
    "experiments/magi_hg_round/etgi_v2_mceg1_runner.py",
    "experiments/magi_hg_round/etgi_v2_mceg1_validation.py",
    "experiments/magi_hg_round/etgi_v2_mceg1_score.py",
]


def main() -> None:
    prereq = CM.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")

    design_path = CM.ROOT / CM.DESIGN_DOC
    plan_path = CM.ROOT / CM.PLAN_DOC
    if not design_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("Missing MCEG1 DESIGN or EXPERIMENT_PLAN doc")

    code_shas = {rel: CM.sha_file(CM.ROOT / rel) for rel in CODE_FILES}
    proto = {
        "schema": CM.SCHEMA_PROTOCOL,
        "status_text": CM.STATUS_TEXT,
        "scope_caveat": CM.SCOPE_CAVEAT,
        "baseline_commit": CM.BASELINE_COMMIT,
        "design_doc": CM.DESIGN_DOC,
        "plan_doc": CM.PLAN_DOC,
        "design_sha256": CM.sha_file(design_path),
        "plan_sha256": CM.sha_file(plan_path),
        "mceg1_code_sha256": code_shas,
        "outputs": dict(CM.OUTPUT_PATHS),
        "gate_order": list(CM.GATE_ORDER),
        "constants": dict(CM.MCEG1_CONSTANTS),
        "v1_pinned_sha256": dict(prereq["v1_pinned_sha256"]),
        "p0_frozen_file_sha256": dict(prereq["p0_frozen_file_sha256"]),
        "d1_frozen_file_sha256": dict(prereq["d1_frozen_file_sha256"]),
        "d1r1_frozen_file_sha256": dict(prereq["d1r1_frozen_file_sha256"]),
        "d1r2_frozen_file_sha256": dict(prereq["d1r2_frozen_file_sha256"]),
        "d1r3_frozen_file_sha256": dict(prereq["d1r3_frozen_file_sha256"]),
        "real1_frozen_file_sha256": dict(prereq["real1_frozen_file_sha256"]),
        "real2_frozen_file_sha256": dict(prereq["real2_frozen_file_sha256"]),
        "real3_frozen_file_sha256": dict(prereq["real3_frozen_file_sha256"]),
        "real4_frozen_file_sha256": dict(prereq["real4_frozen_file_sha256"]),
        "p1_ext_pinned_sha256": dict(prereq["p1_ext_pinned_sha256"]),
        "ext1_manifest_sha256": CM.EXT1_MANIFEST_SHA256,
        "ext1_18_sha256": dict(prereq["ext1_18_sha256"]),
        "ext1_frozen_file_sha256": dict(prereq["ext1_frozen_file_sha256"]),
        "m8_manifest_sha256": CM.M8_MANIFEST_SHA256,
        "all_finite": True,
    }
    proto.update(CM.governance_flags())
    body_sha = CM.protocol_body_sha256(proto)
    proto["protocol_sha256"] = body_sha
    CM.write_json_strict_atomic(CM.PROTOCOL_PATH, proto)
    file_sha = CM.sha_file(CM.PROTOCOL_PATH)
    chk = CM.check_protocol()
    if not chk["ok"]:
        raise RuntimeError(f"Post-write check failed: {chk['errors']}")
    print(f"FROZEN protocol_body_sha256={body_sha}")
    print(f"FROZEN protocol_file_sha256={file_sha}")
    print(f"FROZEN design_sha256={proto['design_sha256']}")
    print(f"FROZEN plan_sha256={proto['plan_sha256']}")
    print(f"FROZEN code_files={len(code_shas)} ext1_npy={len(prereq['ext1_18_sha256'])}")


if __name__ == "__main__":
    main()
