"""Freeze canonical ETGI v2 MCEG2 Stage 1A protocol JSON."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_mceg2_common as CM2

CODE_FILES = (
    "experiments/magi_hg_round/etgi_v2_mceg2_common.py",
    "experiments/magi_hg_round/etgi_v2_mceg2_engine.py",
    "experiments/magi_hg_round/etgi_v2_mceg2_eval.py",
    "experiments/magi_hg_round/etgi_v2_mceg2_runner.py",
    "experiments/magi_hg_round/etgi_v2_mceg2_validation.py",
    "experiments/magi_hg_round/etgi_v2_mceg2_score.py",
    "scripts/magi_hg_etgi_v2_mceg2_freeze_protocol.py",
)


def main() -> int:
    prereq = CM2.check_prerequisites()
    if not prereq["ok"]:
        raise RuntimeError(f"Prerequisites failed: {prereq['errors']}")
    code_shas = {rel: CM2.sha_file(CM2.ROOT / rel) for rel in CODE_FILES}
    proto = {
        "schema": CM2.SCHEMA_PROTOCOL,
        "baseline_commit": CM2.BASELINE_COMMIT,
        "status_text": CM2.STATUS_TEXT,
        "scope_caveat": CM2.SCOPE_CAVEAT,
        "design_doc": CM2.DESIGN_DOC,
        "design_sha256": CM2.sha_file(CM2.ROOT / CM2.DESIGN_DOC),
        "plan_doc": CM2.PLAN_DOC,
        "plan_sha256": CM2.sha_file(CM2.ROOT / CM2.PLAN_DOC),
        "outputs": dict(CM2.OUTPUT_PATHS),
        "gate_order": list(CM2.GATE_ORDER),
        "constants": CM2.MCEG2_CONSTANTS,
        "mceg1_frozen_file_sha256": dict(CM2.MCEG1_FROZEN_FILE_SHA),
        "ext1_manifest_sha256": CM2.EXT1_MANIFEST_SHA256,
        "m8_manifest_sha256": CM2.M8_MANIFEST_SHA256,
        "mceg2_code_sha256": code_shas,
        **CM2.governance_flags(),
        "all_finite": True,
    }
    proto["protocol_sha256"] = CM2.protocol_body_sha256(proto)
    CM2.write_json_strict_atomic(CM2.PROTOCOL_PATH, proto)
    chk = CM2.check_protocol()
    if not chk["ok"]:
        raise RuntimeError(f"Protocol self-check failed: {chk['errors']}")
    print(f"wrote: {CM2.PROTOCOL_PATH}")
    print(f"file_sha256: {chk['protocol_file_sha256']}")
    print(f"protocol_sha256: {chk['protocol_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
