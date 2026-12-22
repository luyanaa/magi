"""Freeze canonical protocol JSON for ETGI v2 External Mouse Confirmation (etgi_v2_ext1)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_ext1_common as CE

CODE_FILES = [
    "scripts/magi_hg_etgi_v2_ext1_prepare_data.py",
    "scripts/magi_hg_etgi_v2_ext1_freeze_protocol.py",
    "experiments/magi_hg_round/etgi_v2_ext1_common.py",
    "experiments/magi_hg_round/etgi_v2_ext1_runner.py",
    "experiments/magi_hg_round/etgi_v2_ext1_validation.py",
    "experiments/magi_hg_round/etgi_v2_ext1_score.py",
]


def main() -> None:
    prereq = CE.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")

    design_path = CE.ROOT / CE.DESIGN_DOC
    plan_path = CE.ROOT / CE.PLAN_DOC
    if not design_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("Missing EXT1 DESIGN or EXPERIMENT_PLAN doc")

    code_shas = {rel: CE.sha_file(CE.ROOT / rel) for rel in CODE_FILES}
    proto = {
        "schema": CE.SCHEMA_PROTOCOL,
        "status_text": CE.STATUS_TEXT,
        "scope_caveat": CE.SCOPE_CAVEAT,
        "baseline_commit": CE.BASELINE_COMMIT,
        "design_doc": CE.DESIGN_DOC,
        "plan_doc": CE.PLAN_DOC,
        "design_sha256": CE.sha_file(design_path),
        "plan_sha256": CE.sha_file(plan_path),
        "ext1_code_sha256": code_shas,
        "outputs": dict(CE.OUTPUT_PATHS),
        "gate_order": list(CE.GATE_ORDER),
        "constants": dict(CE.EXT1_CONSTANTS),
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
        "ext1_manifest_sha256": CE.EXT1_MANIFEST_SHA256,
        "ext1_18_sha256": dict(prereq["ext1_18_sha256"]),
        "all_finite": True,
    }
    proto.update(CE.governance_flags())
    body_sha = CE.protocol_body_sha256(proto)
    proto["protocol_sha256"] = body_sha
    CE.write_json_strict_atomic(CE.PROTOCOL_PATH, proto)
    file_sha = CE.sha_file(CE.PROTOCOL_PATH)
    chk = CE.check_protocol()
    if not chk["ok"]:
        raise RuntimeError(f"Post-write check failed: {chk['errors']}")
    print(f"FROZEN protocol_body_sha256={body_sha}")
    print(f"FROZEN protocol_file_sha256={file_sha}")
    print(f"FROZEN design_sha256={proto['design_sha256']}")
    print(f"FROZEN plan_sha256={proto['plan_sha256']}")
    print(f"FROZEN ext1_npy_files={len(prereq['ext1_18_sha256'])} code_files={len(code_shas)}")


if __name__ == "__main__":
    main()
