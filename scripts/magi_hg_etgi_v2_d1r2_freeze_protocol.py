#!/usr/bin/env python3
"""Freeze ETGI v2 D1-R Phase 2 protocol; writes only the D1-R2 protocol JSON."""
from __future__ import annotations

import json

from experiments.magi_hg_round import etgi_v2_d1r2_common as R2


def main() -> dict:
    pre_before = R2.check_prerequisites()
    if not pre_before["ok"]:
        raise RuntimeError(f"D1-R2 prerequisite check failed: {pre_before['errors']}")
    design_sha = R2.sha_file(R2.ROOT / R2.DESIGN_DOC)
    plan_sha = R2.sha_file(R2.ROOT / R2.PLAN_DOC)
    protocol = {
        "schema": R2.SCHEMA_PROTOCOL,
        "protocol_path": R2.OUTPUT_PATHS["protocol_path"],
        "design_doc": R2.DESIGN_DOC,
        "design_sha256": design_sha,
        "plan_doc": R2.PLAN_DOC,
        "plan_sha256": plan_sha,
        "status_text": R2.STATUS_TEXT,
        "baseline_commit": R2.BASELINE_COMMIT,
        "same_mice_caveat": R2.SAME_MICE_CAVEAT,
        "g_dev_caveat": R2.G_DEV_CAVEAT,
        "gate_order": list(R2.GATE_ORDER),
        "v1_pinned_sha256": dict(R2.V1_PINNED_SHA),
        "p0_frozen_file_sha256": dict(R2.P0_FROZEN_FILE_SHA),
        "d1_frozen_file_sha256": dict(R2.D1_FROZEN_FILE_SHA),
        "d1r1_frozen_file_sha256": dict(R2.D1R_PHASE1_FROZEN_FILE_SHA),
        "constants": dict(R2.D1R2_CONSTANTS),
        "outputs": dict(R2.OUTPUT_PATHS),
        "all_finite": True,
    }
    protocol.update(R2.governance_flags())
    if not R2.all_finite_obj(protocol):
        raise RuntimeError("D1-R2 protocol contains non-finite values")
    protocol["protocol_sha256"] = R2.protocol_body_sha256(protocol)
    protocol["all_finite"] = bool(R2.all_finite_obj(protocol))
    R2.write_json(R2.PROTOCOL_PATH, protocol)

    pre_after = R2.check_prerequisites()
    if not pre_after["ok"]:
        raise RuntimeError(f"Prerequisites changed after write: {pre_after['errors']}")
    ctx = R2.check_protocol()
    if not ctx["ok"]:
        raise RuntimeError(f"D1-R2 protocol verification failed: {ctx['errors']}")
    print(json.dumps({
        "protocol": R2.OUTPUT_PATHS["protocol_path"],
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_file_sha256": ctx["protocol_file_sha256"],
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
        "v1_p0_d1_d1r1_preserved": True,
        "expected_total_fits": R2.EXPECTED_TOTAL_FITS,
        "all_finite": True,
    }, indent=1))
    return protocol


if __name__ == "__main__":
    main()
