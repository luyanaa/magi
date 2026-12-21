#!/usr/bin/env python3
"""Freeze ETGI v2 D1-R Phase 1 protocol; writes only the D1-R protocol JSON.

Verifies v1, P0, and D1 artifacts are byte-identical before and after writing.
"""
from __future__ import annotations

import json

from experiments.magi_hg_round import etgi_v2_d1r_common as R


def main() -> dict:
    pre_before = R.check_prerequisites()
    if not pre_before["ok"]:
        raise RuntimeError(f"D1-R prerequisite check failed: {pre_before['errors']}")
    design_path = R.ROOT / R.DESIGN_DOC
    plan_path = R.ROOT / R.PLAN_DOC
    if not design_path.is_file():
        raise RuntimeError(f"missing D1-R design doc: {R.DESIGN_DOC}")
    if not plan_path.is_file():
        raise RuntimeError(f"missing D1-R plan doc: {R.PLAN_DOC}")
    design_sha = R.sha_file(design_path)
    plan_sha = R.sha_file(plan_path)

    protocol = {
        "schema": R.SCHEMA_PROTOCOL,
        "protocol_path": R.OUTPUT_PATHS["protocol_path"],
        "design_doc": R.DESIGN_DOC,
        "design_sha256": design_sha,
        "plan_doc": R.PLAN_DOC,
        "plan_sha256": plan_sha,
        "status_text": R.STATUS_TEXT,
        "baseline_commit": R.BASELINE_COMMIT,
        "same_mice_caveat": R.SAME_MICE_CAVEAT,
        "g_dev_caveat": R.G_DEV_CAVEAT,
        "gate_order": list(R.GATE_ORDER),
        "v1_pinned_sha256": dict(R.V1_PINNED_SHA),
        "p0_frozen_file_sha256": dict(R.P0_FROZEN_FILE_SHA),
        "d1_frozen_file_sha256": dict(R.D1_FROZEN_FILE_SHA),
        "constants": dict(R.D1R_CONSTANTS),
        "anchors_unit": {
            k: {
                ak: (list(av) if isinstance(av, tuple) else av)
                for ak, av in v.items()
            }
            for k, v in R.ANCHOR_SPECS_UNIT.items()
        },
        "outputs": dict(R.OUTPUT_PATHS),
        "gates": {
            "v1_preserve_ok": "All pinned v1 SHA-256 hashes unchanged",
            "p0_preserve_ok": "All frozen P0 SHA-256 hashes unchanged",
            "d1_preserve_ok": "All frozen D1 SHA-256 hashes unchanged and historical FAIL preserved",
            "protocol_ok": "D1-R protocol schema, body SHA, design/plan SHAs and constants match",
            "complete_all_records": "R0 complete and all 310 unique fit records across R1/R2/R3/R4/S1 exist",
            "r0_oracle_ok": "mpmath 50-digit mode cert, PyTorch autograd, Laplace FD, grid convergence, Grid Fisher FD, MC moments all pass",
            "numeric_all_ok": "All 310 fits produce strictly finite results with valid engine certificates and no hidden failures",
        },
        "compliance": {
            "new_d1r_files_only": True,
            "v1_unchanged": True,
            "p0_unchanged": True,
            "d1_unchanged": True,
            "phase1_d1_exp_poisson_only": True,
            "no_phase2_execution": True,
            "no_p1_p2": True,
            "no_real_panel_joint_fit": True,
            "no_promotion_this_round": True,
        },
        "all_finite": True,
    }
    protocol.update(R.governance_flags())
    if not R.all_finite_obj(protocol):
        raise RuntimeError("D1-R protocol contains non-finite values")
    protocol["protocol_sha256"] = R.protocol_body_sha256(protocol)
    protocol["all_finite"] = bool(R.all_finite_obj(protocol))
    R.write_json(R.PROTOCOL_PATH, protocol)

    pre_after = R.check_prerequisites()
    if not pre_after["ok"]:
        raise RuntimeError(f"Prerequisites changed during freeze: {pre_after['errors']}")
    if (pre_after["v1_pinned_sha256"] != pre_before["v1_pinned_sha256"]
            or pre_after["p0_frozen_file_sha256"] != pre_before["p0_frozen_file_sha256"]
            or pre_after["d1_frozen_file_sha256"] != pre_before["d1_frozen_file_sha256"]):
        raise RuntimeError("Frozen SHA changed during D1-R protocol write")

    ctx = R.check_protocol()
    if not ctx["ok"]:
        raise RuntimeError(f"D1-R protocol self-check failed: {ctx['errors']}")

    summary = {
        "protocol": R.OUTPUT_PATHS["protocol_path"],
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_file_sha256": ctx["protocol_file_sha256"],
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
        "v1_preserved": True,
        "p0_preserved": True,
        "d1_preserved": True,
        "all_finite": True,
        "expected_total_fits": R.EXPECTED_TOTAL_FITS,
    }
    print(json.dumps(summary, indent=1))
    return protocol


if __name__ == "__main__":
    main()
