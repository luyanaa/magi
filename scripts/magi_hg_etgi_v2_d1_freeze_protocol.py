#!/usr/bin/env python3
"""Freeze the ETGI v2 D1 protocol; writes only the D1 protocol file.

P0 and v1 artifacts are verified byte-identical before and after the write.
The canonical protocol body SHA (excluding protocol_sha256) is stored
separately from the raw file SHA.
"""
from __future__ import annotations

import json
import sys

from experiments.magi_hg_round import etgi_v2_d1_common as D1
from experiments.magi_hg_round import etgi_v2_common as V


def main() -> dict:
    p0_before = D1.check_p0_prerequisite()
    if not p0_before["ok"]:
        raise RuntimeError(f"P0 prerequisite failed: {p0_before['errors']}")
    if not (D1.ROOT / D1.DESIGN_DOC).is_file():
        raise RuntimeError(f"missing D1 design doc: {D1.DESIGN_DOC}")
    if not (D1.ROOT / D1.PLAN_DOC).is_file():
        raise RuntimeError(f"missing D1 plan doc: {D1.PLAN_DOC}")
    design_sha = D1.sha_file(D1.ROOT / D1.DESIGN_DOC)
    plan_sha = D1.sha_file(D1.ROOT / D1.PLAN_DOC)

    protocol = {
        "schema": D1.SCHEMA_PROTOCOL,
        "protocol_path": D1.OUTPUT_PATHS["protocol_path"],
        "design_doc": D1.DESIGN_DOC,
        "design_sha256": design_sha,
        "plan_doc": D1.PLAN_DOC,
        "plan_sha256": plan_sha,
        "status_text": D1.STATUS_TEXT,
        "baseline_commit": D1.C.ETGI_BASELINE_COMMIT,
        "same_mice_caveat": D1.SAME_MICE_CAVEAT,
        "g_dev_caveat": D1.G_DEV_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "v1_preserved_failed": True,
        "gate_order": list(D1.GATE_ORDER),
        "prerequisite": {
            "p0_gate_pass": bool(p0_before["p0_score_summary"]["gate_pass"]),
            "p0_all_p0_gates_pass": bool(
                p0_before["p0_score_summary"]["all_p0_gates_pass"]),
            "p0_all_gates_true": bool(
                p0_before["p0_score_summary"]["all_gates_true"]),
            "p0_failed_gates": list(
                p0_before["p0_score_summary"]["failed_gates"] or []),
            "p0_score_errors": list(
                p0_before["p0_score_summary"]["errors"] or []),
            "p0_all_finite": bool(p0_before["p0_score_summary"]["all_finite"]),
            "p0_validation_all_checks_pass": bool(
                p0_before["p0_validation_summary"]["all_checks_pass"]),
            "p0_validation_errors": list(
                p0_before["p0_validation_summary"]["errors"] or []),
            "p0_validation_all_finite": bool(
                p0_before["p0_validation_summary"]["all_finite"]),
            "p0_protocol_sha256": p0_before["p0_protocol_sha256"],
            "p0_protocol_file_sha256": p0_before["p0_protocol_file_sha256"],
            "p0_design_sha256": p0_before["p0_design_sha256"],
            "p0_plan_sha256": p0_before["p0_plan_sha256"],
            "p0_score_sha256": p0_before["p0_score_sha256"],
            "p0_validation_sha256": p0_before["p0_validation_sha256"],
            "p0_file_sha_ok": bool(p0_before["checks"]["p0_file_sha_ok"]),
            "v1_pinned_sha_ok": bool(p0_before["checks"]["v1_pinned_sha_ok"]),
        },
        "p0_frozen_file_sha256": dict(D1.P0_FROZEN_FILE_SHA),
        "v1_pinned_sha256": dict(D1.V1_PINNED_SHA),
        "constants": D1.D1_CONSTANTS,
        "gates": {
            "p0_prerequisite_ok": "P0 score/validation pass and all P0/v1 frozen SHAs unchanged",
            "protocol_ok": "D1 protocol schema, canonical body SHA, design/plan SHAs and constants match",
            "complete_all_records": "exactly 90 unique (truth, d, seed) records exist",
            "all_fit_numeric_ok": "all records pass FD, final tight mode, KKT and finiteness numeric gates",
            "fd_all_ok": "all records pass tight-mode finite-difference gate (3 dirs x 3 eps, tol 1e-4)",
            "mode_all_ok": "all records have reported and tight-final converged mode with max grad <= 1e-7",
            "kkt_all_ok": "all records have reported gtol and tight-final projected grad <= 1e-3",
            "finite_all_ok": "all records have all-finite FD, fit, recovery and test NLL",
            "all_groups_complete": "all 18 (truth, d) groups contain 5 seeds",
            "recovery_fraction_all_ok": "each group has recovery pass fraction >= 0.8 (at least 4/5)",
            "all_ok": "all D1 gates are true; failures remain explicit",
        },
        "outputs": dict(D1.OUTPUT_PATHS),
        "protocol_semantics": {
            "protocol_sha256": "canonical body SHA excluding protocol_sha256 field",
            "protocol_file_sha256": "raw file bytes SHA stored separately",
            "derived_artifacts": "D1 artifacts bind protocol_sha256 and protocol_file_sha256",
        },
        "compliance": {
            "new_d1_files_only": True,
            "p0_unchanged": True,
            "v1_unchanged": True,
            "single_smooth_exp_linear_law": True,
            "smooth_width": float(D1.EXP_LINEAR_SMOOTH_WIDTH),
            "no_silent_clip_reinterpretation": True,
            "no_failure_deletion_or_replacement": True,
            "no_threshold_change_after_final_results": True,
            "no_p1_p2": True,
            "no_real_panel_joint_fit": True,
            "no_promotion_this_round": True,
        },
        "all_finite": True,
    }
    if not V.all_finite_obj(protocol):
        raise RuntimeError("D1 protocol contains non-finite values")
    protocol["protocol_sha256"] = V.protocol_body_sha256(protocol)
    protocol["all_finite"] = bool(V.all_finite_obj(protocol))
    D1.write_json(D1.PROTOCOL_PATH, protocol)

    p0_after = D1.check_p0_prerequisite()
    if not p0_after["ok"]:
        raise RuntimeError(f"P0 prerequisite changed after write: {p0_after['errors']}")
    if p0_after["p0_file_sha256"] != p0_before["p0_file_sha256"]:
        raise RuntimeError("P0 file SHAs changed during protocol freeze")
    if p0_after["v1_pinned_sha256"] != p0_before["v1_pinned_sha256"]:
        raise RuntimeError("v1 pinned SHAs changed during protocol freeze")

    ctx = D1.check_protocol()
    if not ctx["ok"]:
        raise RuntimeError(f"D1 protocol verification failed: {ctx['errors']}")
    file_sha = ctx["protocol_file_sha256"]
    print(json.dumps({
        "protocol": str(D1.PROTOCOL_PATH.relative_to(D1.ROOT)),
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_file_sha256": file_sha,
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
        "p0_prerequisite_ok": True,
        "v1_pinned_count": len(D1.V1_PINNED_SHA),
        "p0_frozen_count": len(D1.P0_FROZEN_FILE_SHA),
        "all_finite": protocol["all_finite"],
        "p1_authorized": protocol["p1_authorized"],
        "p2_authorized": protocol["p2_authorized"],
        "p1_p2_executed": protocol["p1_p2_executed"],
        "scored": protocol["scored"],
        "promotion": protocol["promotion"],
    }, indent=1))
    return protocol


if __name__ == "__main__":
    main()
