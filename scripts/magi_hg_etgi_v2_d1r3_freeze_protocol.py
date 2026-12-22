#!/usr/bin/env python3
"""Freeze ETGI v2 D1-R Phase 3 protocol; writes only the D1-R3 protocol JSON."""
from __future__ import annotations

import json

from experiments.magi_hg_round import etgi_v2_d1r3_common as R3


def main() -> dict:
    pre_before = R3.check_prerequisites()
    if not pre_before["ok"]:
        raise RuntimeError(f"D1-R3 prerequisite check failed: {pre_before['errors']}")
    design_sha = R3.sha_file(R3.ROOT / R3.DESIGN_DOC)
    plan_sha = R3.sha_file(R3.ROOT / R3.PLAN_DOC)
    protocol = {
        "schema": R3.SCHEMA_PROTOCOL,
        "protocol_path": R3.OUTPUT_PATHS["protocol_path"],
        "design_doc": R3.DESIGN_DOC,
        "design_sha256": design_sha,
        "plan_doc": R3.PLAN_DOC,
        "plan_sha256": plan_sha,
        "status_text": R3.STATUS_TEXT,
        "baseline_commit": R3.BASELINE_COMMIT,
        "same_mice_caveat": R3.SAME_MICE_CAVEAT,
        "g_dev_caveat": R3.G_DEV_CAVEAT,
        "gate_order": list(R3.GATE_ORDER),
        "v1_pinned_sha256": dict(R3.V1_PINNED_SHA),
        "p0_frozen_file_sha256": dict(R3.P0_FROZEN_FILE_SHA),
        "d1_frozen_file_sha256": dict(R3.D1_FROZEN_FILE_SHA),
        "d1r1_frozen_file_sha256": dict(R3.D1R_PHASE1_FROZEN_FILE_SHA),
        "d1r2_frozen_file_sha256": dict(R3.D1R_PHASE2_FROZEN_FILE_SHA),
        "constants": dict(R3.D1R3_CONSTANTS),
        "outputs": dict(R3.OUTPUT_PATHS),
        "all_finite": True,
    }
    protocol.update(R3.governance_flags())
    if not R3.all_finite_obj(protocol):
        raise RuntimeError("D1-R3 protocol contains non-finite values")
    protocol["protocol_sha256"] = R3.protocol_body_sha256(protocol)
    protocol["all_finite"] = bool(R3.all_finite_obj(protocol))
    R3.write_json(R3.PROTOCOL_PATH, protocol)

    pre_after = R3.check_prerequisites()
    if not pre_after["ok"]:
        raise RuntimeError(f"Prerequisites changed after write: {pre_after['errors']}")
    ctx = R3.check_protocol()
    if not ctx["ok"]:
        raise RuntimeError(f"D1-R3 protocol verification failed: {ctx['errors']}")
    print(json.dumps({
        "protocol": R3.OUTPUT_PATHS["protocol_path"],
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_file_sha256": ctx["protocol_file_sha256"],
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
        "five_prior_layers_preserved": True,
        "expected_total_fits": R3.EXPECTED_TOTAL_FITS,
        "all_finite": True,
    }, indent=1))
    return protocol


if __name__ == "__main__":
    main()
