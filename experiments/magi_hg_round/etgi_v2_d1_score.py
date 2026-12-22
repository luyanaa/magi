#!/usr/bin/env python3
"""ETGI v2 D1 score artifact.

Requires a structurally valid, strictly finite D1 validation artifact.  The
score never rewrites the D1 result or validation files and never promotes or
authorizes downstream work.  A scientific gate failure is preserved as
``gate_pass=false`` rather than converted or hidden.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v2_d1_common as D1
from experiments.magi_hg_round import etgi_v2_common as V

ROOT = D1.ROOT
REL_PROTOCOL = D1.OUTPUT_PATHS["protocol_path"]
REL_RESULT = D1.OUTPUT_PATHS["result_path"]
REL_VALIDATION = D1.OUTPUT_PATHS["validation_path"]
REL_SCORE = D1.OUTPUT_PATHS["score_path"]

SCORE_GATE_ORDER = [
    "V1-PRESERVE",
    "P0-PRESERVE",
    "D1-PROTOCOL",
    "D1-COMPLETE",
    "D1-NUMERIC",
    "D1-RECOVERY-FRACTION",
    "D1-VALIDATION",
]

_D1_INPUT_MODULES = [
    "experiments/magi_hg_round/etgi_v2_d1_common.py",
    "experiments/magi_hg_round/etgi_v2_d1_synthetic.py",
    "experiments/magi_hg_round/etgi_v2_d1_validation.py",
    "scripts/magi_hg_etgi_v2_d1_freeze_protocol.py",
]


def _is_num(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def _safe(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_safe(v) for v in x]
    return x


def _strict_constant(token):
    raise ValueError(f"nonfinite JSON constant: {token}")


_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_NONFINITE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:-?Infinity|NaN)(?![A-Za-z0-9_])")


def _sha(rel):
    p = ROOT / rel
    return D1.sha_file(p) if p.is_file() else None


def _scan_json(rel):
    p = ROOT / rel
    out = {
        "path": rel,
        "exists": p.is_file(),
        "sha256": None,
        "bytes": None,
        "parse_ok": False,
        "raw_nonfinite_count": None,
        "recursive_finite": False,
        "strict_finite": False,
        "error": None,
        "doc": None,
    }
    if not p.is_file():
        out["error"] = "missing"
        return out
    try:
        raw = p.read_bytes()
        out["bytes"] = len(raw)
        out["sha256"] = D1.sha_file(p)
        text = raw.decode("utf-8")
        stripped = _STRING_RE.sub('""', text)
        out["raw_nonfinite_count"] = len(_NONFINITE_RE.findall(stripped))
        doc = json.loads(text, parse_constant=_strict_constant)
        out["parse_ok"] = True
        out["doc"] = doc
        out["recursive_finite"] = bool(V.all_finite_obj(doc))
        out["strict_finite"] = bool(
            out["raw_nonfinite_count"] == 0 and out["recursive_finite"])
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return out


def _self_finite(obj):
    try:
        if not V.all_finite_obj(obj):
            return False
        text = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                          allow_nan=False)
        return _NONFINITE_RE.search(text) is None
    except Exception:
        return False


def _input_paths():
    paths = [D1.DESIGN_DOC, D1.PLAN_DOC, REL_PROTOCOL, REL_RESULT,
             REL_VALIDATION]
    paths.extend(_D1_INPUT_MODULES)
    paths.extend(D1.P0_FROZEN_FILE_SHA.keys())
    paths.extend(D1.V1_PINNED_SHA.keys())
    return sorted(set(paths))


def _snapshot():
    return {rel: _sha(rel) for rel in _input_paths()}


def _compliance_flags_ok(doc):
    return bool(
        doc.get("real_panel_joint_fit_authorized") is False
        and doc.get("real_panel_joint_fit_executed") is False
        and doc.get("scored") is False
        and doc.get("promotion") == "none"
        and doc.get("p1_authorized") is False
        and doc.get("p2_authorized") is False
        and doc.get("p1_p2_executed") is False
        and doc.get("v1_preserved_failed") is True
    )


def _gate_record(pass_bool, checks, details, errors):
    errs = list(errors)
    if not pass_bool and not errs:
        failed = [k for k, v in checks.items() if v is not True]
        errs.extend(f"failed:{k}" for k in failed)
    return {
        "pass": bool(pass_bool),
        "checks": {str(k): bool(v) for k, v in checks.items()},
        "details": _safe(details),
        "errors": list(dict.fromkeys(str(e) for e in errs)),
    }


def assess():
    snap_before = _snapshot()
    proto_ctx = D1.check_protocol()
    p0_ctx = D1.check_p0_prerequisite()

    proto_scan = _scan_json(REL_PROTOCOL)
    result_scan = _scan_json(REL_RESULT)
    validation_scan = _scan_json(REL_VALIDATION)
    v1_score_scan = _scan_json("results/magi_hg/etgi_v1_score.json")

    proto = proto_scan["doc"] if isinstance(proto_scan["doc"], dict) else {}
    result = (result_scan["doc"] if isinstance(result_scan["doc"], dict)
              else {})
    validation = (validation_scan["doc"]
                  if isinstance(validation_scan["doc"], dict) else {})
    v1_score = (v1_score_scan["doc"]
                if isinstance(v1_score_scan["doc"], dict) else {})

    p0_actual = {rel: _sha(rel) for rel in D1.P0_FROZEN_FILE_SHA}
    v1_actual = {rel: _sha(rel) for rel in D1.V1_PINNED_SHA}
    p0_files_ok = bool(p0_actual == D1.P0_FROZEN_FILE_SHA)
    v1_files_ok = bool(v1_actual == D1.V1_PINNED_SHA)

    # V1-PRESERVE: pinned v1 files and v1's historical FAIL state.
    v1_checks = {
        "v1_files_sha_unchanged": v1_files_ok,
        "v1_pin_count": len(D1.V1_PINNED_SHA) == 11,
        "v1_score_strict_finite": bool(v1_score_scan["strict_finite"]),
        "v1_score_schema": v1_score.get("schema") == "magi_hg.etgi_v1.score.v1",
        "v1_score_gate_pass_false": v1_score.get("gate_pass") is False,
        "v1_score_all_gates_true_false": v1_score.get("all_gates_true") is False,
        "v1_score_gates_preserved": v1_score.get("gates") == {
            "A": True, "B": True, "C": False, "D": False, "E": False,
            "F": False, "G": False},
        "flag_v1_preserved_failed_result": result.get(
            "v1_preserved_failed") is True,
        "flag_v1_preserved_failed_validation": validation.get(
            "v1_preserved_failed") is True,
    }
    v1_pass = all(v1_checks.values())
    v1_errors = [f"V1-PRESERVE:{k}" for k, v in v1_checks.items() if not v]
    v1_gate = _gate_record(v1_pass, v1_checks, {
        "v1_pinned_sha256": v1_actual,
        "v1_score_sha256": v1_score_scan.get("sha256"),
        "v1_score_gates": v1_score.get("gates"),
        "v1_score_gate_pass": v1_score.get("gate_pass"),
    }, v1_errors)

    # P0-PRESERVE: frozen P0 files, prerequisite status, and score/validation.
    p0_checks = {
        "p0_files_sha_unchanged": p0_files_ok,
        "p0_frozen_count": len(D1.P0_FROZEN_FILE_SHA) == 15,
        "p0_prerequisite_ok": p0_ctx.get("ok") is True,
        "p0_prerequisite_errors_empty": p0_ctx.get("errors") == [],
        "result_p0_prerequisite_ok": result.get("p0_prerequisite_ok") is True,
        "validation_p0_prerequisite_ok": validation.get(
            "p0_prerequisite_ok") is True,
        "result_p0_score_sha_match": result.get("p0_score_sha256")
        == p0_ctx.get("p0_score_sha256"),
        "result_p0_validation_sha_match": result.get("p0_validation_sha256")
        == p0_ctx.get("p0_validation_sha256"),
        "result_p0_protocol_sha_match": result.get("p0_protocol_sha256")
        == p0_ctx.get("p0_protocol_sha256"),
        "result_p0_design_plan_sha_match": bool(
            result.get("p0_design_sha256") == p0_ctx.get("p0_design_sha256")
            and result.get("p0_plan_sha256") == p0_ctx.get("p0_plan_sha256")),
        "p0_score_summary_ok": bool(
            isinstance(p0_ctx.get("p0_score_summary"), dict)
            and p0_ctx["p0_score_summary"].get("gate_pass") is True
            and p0_ctx["p0_score_summary"].get("all_gates_true") is True
            and p0_ctx["p0_score_summary"].get("failed_gates") == []
            and p0_ctx["p0_score_summary"].get("errors") == []
            and p0_ctx["p0_score_summary"].get("all_finite") is True),
        "p0_validation_summary_ok": bool(
            isinstance(p0_ctx.get("p0_validation_summary"), dict)
            and p0_ctx["p0_validation_summary"].get(
                "all_checks_pass") is True
            and p0_ctx["p0_validation_summary"].get("errors") == []
            and p0_ctx["p0_validation_summary"].get("all_finite") is True),
    }
    p0_pass = all(p0_checks.values())
    p0_errors = [f"P0-PRESERVE:{k}" for k, v in p0_checks.items() if not v]
    p0_errors.extend(p0_ctx.get("errors") or [])
    p0_gate = _gate_record(p0_pass, p0_checks, {
        "p0_frozen_file_sha256": p0_actual,
        "p0_prerequisite_ok": p0_ctx.get("ok"),
        "p0_prerequisite_errors": p0_ctx.get("errors"),
        "p0_score_summary": p0_ctx.get("p0_score_summary"),
        "p0_validation_summary": p0_ctx.get("p0_validation_summary"),
    }, p0_errors)

    # D1-PROTOCOL: frozen protocol and all bound SHAs.
    proto_checks = {
        "protocol_scan_strict_finite": bool(proto_scan["strict_finite"]),
        "protocol_context_ok": proto_ctx.get("ok") is True,
        "protocol_context_errors_empty": proto_ctx.get("errors") == [],
        "protocol_schema": proto.get("schema") == D1.SCHEMA_PROTOCOL,
        "protocol_body_sha_ok": bool(
            proto.get("protocol_sha256") == proto_ctx.get("protocol_sha256")),
        "protocol_file_sha_ok": bool(
            proto_ctx.get("protocol_file_sha256")
            == _sha(REL_PROTOCOL)),
        "protocol_design_sha_ok": bool(
            proto_ctx.get("design_sha256") == _sha(D1.DESIGN_DOC)),
        "protocol_plan_sha_ok": bool(
            proto_ctx.get("plan_sha256") == _sha(D1.PLAN_DOC)),
        "result_schema": result.get("schema") == D1.SCHEMA_RESULT,
        "result_protocol_body_sha_match": result.get("protocol_sha256")
        == proto_ctx.get("protocol_sha256"),
        "result_protocol_file_sha_match": result.get(
            "protocol_file_sha256") == proto_ctx.get("protocol_file_sha256"),
        "result_design_plan_sha_match": bool(
            result.get("design_sha256") == proto_ctx.get("design_sha256")
            and result.get("plan_sha256") == proto_ctx.get("plan_sha256")),
        "validation_protocol_body_sha_match": validation.get(
            "protocol_sha256") == proto_ctx.get("protocol_sha256"),
        "validation_protocol_file_sha_match": validation.get(
            "protocol_file_sha256") == proto_ctx.get(
                "protocol_file_sha256"),
        "validation_design_plan_sha_match": bool(
            validation.get("design_sha256") == proto_ctx.get("design_sha256")
            and validation.get("plan_sha256")
            == proto_ctx.get("plan_sha256")),
    }
    proto_pass = all(proto_checks.values())
    proto_errors = [f"D1-PROTOCOL:{k}" for k, v in proto_checks.items()
                    if not v]
    proto_errors.extend(proto_ctx.get("errors") or [])
    proto_gate = _gate_record(proto_pass, proto_checks, {
        "protocol_path": REL_PROTOCOL,
        "protocol_sha256": proto_ctx.get("protocol_sha256"),
        "protocol_file_sha256": proto_ctx.get("protocol_file_sha256"),
        "design_sha256": proto_ctx.get("design_sha256"),
        "plan_sha256": proto_ctx.get("plan_sha256"),
        "protocol_context_errors": proto_ctx.get("errors"),
    }, proto_errors)

    result_gates_saved = (result.get("gates")
                          if isinstance(result.get("gates"), dict) else {})
    validation_recomputed = (validation.get("recomputed_gates")
                             if isinstance(validation.get(
                                 "recomputed_gates"), dict) else {})
    validation_saved = (validation.get("saved_gates")
                        if isinstance(validation.get("saved_gates"), dict)
                        else {})
    rg = validation_recomputed if validation_recomputed else result_gates_saved
    gate_keys_exact = set({
        "p0_prerequisite_ok", "protocol_ok", "complete_all_records",
        "all_fit_numeric_ok", "fd_all_ok", "mode_all_ok", "kkt_all_ok",
        "finite_all_ok", "all_groups_complete", "recovery_fraction_all_ok",
        "all_ok"}) == set(D1.GATE_ORDER)
    result_gates_consistent = bool(
        isinstance(result.get("gates"), dict)
        and isinstance(validation.get("recomputed_gates"), dict)
        and isinstance(validation.get("saved_gates"), dict)
        and result_gates_saved == validation_recomputed
        and validation_saved == validation_recomputed
        and set(result_gates_saved.keys()) == set(D1.GATE_ORDER)
        and all(isinstance(v, bool) for v in result_gates_saved.values())
        and result_gates_saved.get("all_ok")
        == all(result_gates_saved.get(g) is True
               for g in D1.GATE_ORDER if g != "all_ok"))
    complete_checks = {
        "result_gates_consistent": result_gates_consistent,
        "gate_keys_exact": gate_keys_exact,
        "complete_all_records": rg.get("complete_all_records") is True,
        "all_groups_complete": rg.get("all_groups_complete") is True,
        "result_n_records_90": result.get("n_records") == 90,
        "result_expected_n_records_90": result.get("expected_n_records") == 90,
        "result_n_unique_records_90": result.get("n_unique_records") == 90,
        "result_n_groups_18": result.get("n_groups") == 18,
        "result_n_groups_complete_18": result.get("n_groups_complete") == 18,
        "validation_n_records_90": validation.get("n_records") == 90,
        "validation_n_unique_records_90": validation.get(
            "n_unique_records") == 90,
        "validation_n_groups_complete_18": validation.get(
            "n_groups_complete") == 18,
    }
    complete_pass = all(complete_checks.values())
    complete_errors = [f"D1-COMPLETE:{k}" for k, v in complete_checks.items()
                       if not v]
    complete_gate = _gate_record(complete_pass, complete_checks, {
        "result_gates": result_gates_saved,
        "validation_recomputed_gates": validation_recomputed,
        "n_records": result.get("n_records"),
        "n_unique_records": result.get("n_unique_records"),
        "n_groups": result.get("n_groups"),
        "n_groups_complete": result.get("n_groups_complete"),
    }, complete_errors)

    numeric_checks = {
        "result_gates_consistent": result_gates_consistent,
        "all_fit_numeric_ok": rg.get("all_fit_numeric_ok") is True,
        "fd_all_ok": rg.get("fd_all_ok") is True,
        "mode_all_ok": rg.get("mode_all_ok") is True,
        "kkt_all_ok": rg.get("kkt_all_ok") is True,
        "finite_all_ok": rg.get("finite_all_ok") is True,
        "result_all_finite_true": result.get("all_finite") is True,
        "validation_all_finite_true": validation.get("all_finite") is True,
    }
    numeric_pass = all(numeric_checks.values())
    numeric_errors = [f"D1-NUMERIC:{k}" for k, v in numeric_checks.items()
                      if not v]
    numeric_gate = _gate_record(numeric_pass, numeric_checks, {
        "result_gates": result_gates_saved,
        "validation_recomputed_gates": validation_recomputed,
    }, numeric_errors)

    recovery_checks = {
        "result_gates_consistent": result_gates_consistent,
        "recovery_fraction_all_ok": rg.get(
            "recovery_fraction_all_ok") is True,
        "result_all_ok": result_gates_saved.get("all_ok") is True,
        "scientific_all_ok_validation": validation.get(
            "scientific_all_ok") is True,
    }
    recovery_pass = all(recovery_checks.values())
    recovery_errors = [f"D1-RECOVERY-FRACTION:{k}"
                       for k, v in recovery_checks.items() if not v]
    recovery_gate = _gate_record(recovery_pass, recovery_checks, {
        "result_gates": result_gates_saved,
        "validation_recomputed_gates": validation_recomputed,
        "validation_scientific_all_ok": validation.get("scientific_all_ok"),
        "validation_scientific_failed_gates": validation.get(
            "scientific_failed_gates"),
    }, recovery_errors)

    validation_checks = {
        "validation_scan_strict_finite": bool(
            validation_scan["strict_finite"]),
        "validation_schema": validation.get("schema")
        == D1.SCHEMA_VALIDATION,
        "validation_module": validation.get("module")
        == "etgi_v2_d1_validation",
        "validation_command": validation.get("command") == "formal",
        "validation_all_checks_pass": validation.get(
            "all_checks_pass") is True,
        "validation_errors_empty": validation.get("errors") == [],
        "validation_all_finite": validation.get("all_finite") is True,
        "validation_inputs_unchanged": validation.get(
            "inputs_unchanged_before_write") is True,
        "validation_result_sha_match": bool(
            validation.get("result_file_sha256")
            == result_scan.get("sha256")),
        "validation_result_path_match": validation.get(
            "result_path") == REL_RESULT,
        "validation_result_schema_match": validation.get(
            "result_schema") == result.get("schema"),
        "validation_n_checks_positive": bool(
            isinstance(validation.get("n_checks"), int)
            and validation.get("n_checks") > 0
            and validation.get("n_checks_passed")
            == validation.get("n_checks")),
        "validation_scientific_consistency": bool(
            validation.get("scientific_all_ok")
            is result_gates_saved.get("all_ok")
            and validation.get("scientific_failed_gates")
            == [g for g in D1.GATE_ORDER
                if g != "all_ok" and result_gates_saved.get(g) is not True]),
        "validation_flags_ok": _compliance_flags_ok(validation),
        "result_flags_ok": _compliance_flags_ok(result),
        "result_scan_strict_finite": bool(result_scan["strict_finite"]),
        "validation_input_snapshot_matches_files": bool(
            isinstance(validation.get("input_files_sha256"), dict)
            and validation["input_files_sha256"].get(REL_RESULT)
            == result_scan.get("sha256")
            and validation["input_files_sha256"].get(REL_PROTOCOL)
            == proto_scan.get("sha256")),
    }
    validation_pass = all(validation_checks.values())
    validation_errors = [f"D1-VALIDATION:{k}"
                         for k, v in validation_checks.items() if not v]
    validation_gate = _gate_record(validation_pass, validation_checks, {
        "validation_path": REL_VALIDATION,
        "validation_sha256": validation_scan.get("sha256"),
        "result_sha256": result_scan.get("sha256"),
        "validation_errors": validation.get("errors"),
        "validation_scientific_all_ok": validation.get("scientific_all_ok"),
        "validation_scientific_failed_gates": validation.get(
            "scientific_failed_gates"),
    }, validation_errors)

    gates = {
        "V1-PRESERVE": bool(v1_pass),
        "P0-PRESERVE": bool(p0_pass),
        "D1-PROTOCOL": bool(proto_pass),
        "D1-COMPLETE": bool(complete_pass),
        "D1-NUMERIC": bool(numeric_pass),
        "D1-RECOVERY-FRACTION": bool(recovery_pass),
        "D1-VALIDATION": bool(validation_pass),
    }
    gate_details = {
        "V1-PRESERVE": v1_gate,
        "P0-PRESERVE": p0_gate,
        "D1-PROTOCOL": proto_gate,
        "D1-COMPLETE": complete_gate,
        "D1-NUMERIC": numeric_gate,
        "D1-RECOVERY-FRACTION": recovery_gate,
        "D1-VALIDATION": validation_gate,
    }
    errors = []
    for g in SCORE_GATE_ORDER:
        if not gates[g]:
            errors.extend(gate_details[g]["errors"])
    if not proto_scan["strict_finite"]:
        errors.append(f"strict_finite_failed:{REL_PROTOCOL}")
    if not result_scan["strict_finite"]:
        errors.append(f"strict_finite_failed:{REL_RESULT}")
    if not validation_scan["strict_finite"]:
        errors.append(f"strict_finite_failed:{REL_VALIDATION}")
    if not v1_score_scan["strict_finite"]:
        errors.append("strict_finite_failed:results/magi_hg/etgi_v1_score.json")
    errors = list(dict.fromkeys(str(e) for e in errors))

    snap_after = _snapshot()
    unchanged = bool(snap_before == snap_after)
    if not unchanged:
        errors.append("inputs_changed_during_assessment")
    all_inputs_strict_finite = bool(
        proto_scan["strict_finite"] and result_scan["strict_finite"]
        and validation_scan["strict_finite"] and v1_score_scan["strict_finite"])
    all_finite = bool(all_inputs_strict_finite and all(
        V.all_finite_obj(x) for x in (result, validation, proto, p0_ctx,
                                      proto_ctx, gates, gate_details)))
    gate_pass = bool(
        all(gates[g] is True for g in SCORE_GATE_ORDER)
        and not errors
        and all_finite is True)
    failed_gates = [g for g in SCORE_GATE_ORDER if gates[g] is not True]
    if not gate_pass and not errors:
        errors.append("gate_pass_false")

    out = D1.d1_header(D1.SCHEMA_SCORE, proto_ctx, p0_ctx)
    out.update({
        "module": "etgi_v2_d1_score",
        "mode": "formal",
        "command": "formal",
        "gate_order": list(SCORE_GATE_ORDER),
        "gates": gates,
        "gate_details": gate_details,
        "gate_pass": bool(gate_pass),
        "all_gates_true": bool(gate_pass),
        "failed_gates": failed_gates,
        "errors": errors,
        "all_finite": bool(all_finite),
        "protocol_checks": {
            "ok": proto_ctx.get("ok"),
            "errors": proto_ctx.get("errors"),
            "checks": proto_ctx.get("checks"),
        },
        "p0_prerequisite": {
            "ok": p0_ctx.get("ok"),
            "errors": p0_ctx.get("errors"),
            "checks": p0_ctx.get("checks"),
            "p0_score_summary": p0_ctx.get("p0_score_summary"),
            "p0_validation_summary": p0_ctx.get(
                "p0_validation_summary"),
        },
        "p0_frozen_file_sha256": p0_actual,
        "v1_pinned_sha256": v1_actual,
        "result_gate_order": list(D1.GATE_ORDER),
        "result_gates": result_gates_saved,
        "validation_recomputed_gates": validation_recomputed,
        "validation_saved_gates": validation_saved,
        "result_all_ok": result_gates_saved.get("all_ok"),
        "result_all_finite": result.get("all_finite"),
        "validation_all_checks_pass": validation.get("all_checks_pass"),
        "validation_all_finite": validation.get("all_finite"),
        "scientific_all_ok": result_gates_saved.get("all_ok"),
        "scientific_failed_gates": [g for g in D1.GATE_ORDER
                                    if g != "all_ok"
                                    and result_gates_saved.get(g) is not True],
        "protocol_path": REL_PROTOCOL,
        "result_path": REL_RESULT,
        "validation_path": REL_VALIDATION,
        "score_path": REL_SCORE,
        "result_file_sha256": result_scan.get("sha256"),
        "validation_file_sha256": validation_scan.get("sha256"),
        "protocol_file_sha256_current": _sha(REL_PROTOCOL),
        "design_sha256_current": _sha(D1.DESIGN_DOC),
        "plan_sha256_current": _sha(D1.PLAN_DOC),
        "inputs_unchanged_during_assessment": bool(unchanged),
        "input_files_sha256": snap_before,
        "input_files_sha256_after": snap_after,
        "scan_summary": {
            REL_PROTOCOL: {
                "exists": proto_scan["exists"],
                "sha256": proto_scan["sha256"],
                "bytes": proto_scan["bytes"],
                "parse_ok": proto_scan["parse_ok"],
                "raw_nonfinite_count": proto_scan["raw_nonfinite_count"],
                "recursive_finite": proto_scan["recursive_finite"],
                "strict_finite": proto_scan["strict_finite"],
            },
            REL_RESULT: {
                "exists": result_scan["exists"],
                "sha256": result_scan["sha256"],
                "bytes": result_scan["bytes"],
                "parse_ok": result_scan["parse_ok"],
                "raw_nonfinite_count": result_scan["raw_nonfinite_count"],
                "recursive_finite": result_scan["recursive_finite"],
                "strict_finite": result_scan["strict_finite"],
            },
            REL_VALIDATION: {
                "exists": validation_scan["exists"],
                "sha256": validation_scan["sha256"],
                "bytes": validation_scan["bytes"],
                "parse_ok": validation_scan["parse_ok"],
                "raw_nonfinite_count": validation_scan[
                    "raw_nonfinite_count"],
                "recursive_finite": validation_scan["recursive_finite"],
                "strict_finite": validation_scan["strict_finite"],
            },
        },
        "status_text": D1.STATUS_TEXT,
    })
    # d1_header already supplies compliance flags; assert them explicitly.
    out.update({
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "v1_preserved_failed": True,
    })
    out["all_finite"] = bool(out.get("all_finite") is True
                             and V.all_finite_obj(out))
    out["score_checks"] = {
        "schema_ok": out.get("schema") == D1.SCHEMA_SCORE,
        "gate_order_ok": out.get("gate_order") == SCORE_GATE_ORDER,
        "gates_keys_exact": set(out.get("gates", {}).keys())
        == set(SCORE_GATE_ORDER),
        "gate_details_keys_exact": set(out.get("gate_details", {}).keys())
        == set(SCORE_GATE_ORDER),
        "failed_gates_consistent": out.get("failed_gates")
        == [g for g in SCORE_GATE_ORDER
            if out.get("gates", {}).get(g) is not True],
        "gate_pass_consistent": out.get("gate_pass")
        == bool(all(out.get("gates", {}).get(g) is True
                    for g in SCORE_GATE_ORDER)
                and out.get("errors") == []
                and out.get("all_finite") is True),
        "all_gates_true_consistent": out.get("all_gates_true")
        == out.get("gate_pass"),
        "flags_ok": _compliance_flags_ok(out),
        "result_validation_unchanged": bool(
            snap_before.get(REL_RESULT) == result_scan.get("sha256")
            and snap_before.get(REL_VALIDATION)
            == validation_scan.get("sha256")),
        "input_sha_snapshot_unchanged": bool(
            out.get("inputs_unchanged_during_assessment") is True
            and snap_before == snap_after),
        "all_finite_true": out.get("all_finite") is True,
    }
    return out, snap_before


def cmd_formal():
    t0 = time.time()
    out, snap_before = assess()
    if out.get("validation_all_checks_pass") is not True:
        raise RuntimeError(
            "D1 validation has not passed; refusing to write D1 score")
    if not out.get("score_checks", {}).get(
            "result_validation_unchanged", False):
        raise RuntimeError("result/validation SHA mismatch during score")
    runtime = float(time.time() - t0)
    out["runtime_seconds"] = runtime if math.isfinite(runtime) else 0.0
    # Final consistency after setting runtime.
    out["score_checks"]["gate_pass_consistent"] = (
        out.get("gate_pass") == bool(
            all(out.get("gates", {}).get(g) is True
                for g in SCORE_GATE_ORDER)
            and out.get("errors") == []
            and out.get("all_finite") is True))
    if not out["score_checks"]["gate_pass_consistent"]:
        out["gate_pass"] = False
        out["all_gates_true"] = False
        out["failed_gates"] = [g for g in SCORE_GATE_ORDER
                               if out.get("gates", {}).get(g) is not True]
        out["errors"] = list(out.get("errors") or [])
        out["errors"].append("score_self_check_gate_pass_inconsistent")
    if not _self_finite(out):
        raise RuntimeError("refusing to write non-finite D1 score artifact")
    D1.write_json(D1.SCORE_PATH, out)
    after = _snapshot()
    if after != snap_before:
        if D1.SCORE_PATH.exists():
            D1.SCORE_PATH.unlink()
        raise RuntimeError("D1 inputs changed while writing score artifact")
    print(f"WROTE {D1.SCORE_PATH} gate_pass={out['gate_pass']} "
          f"failed_gates={out['failed_gates']} errors={len(out['errors'])} "
          f"all_finite={out['all_finite']} runtime={out['runtime_seconds']:.2f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["formal"])
    args = ap.parse_args()
    if args.mode == "formal":
        out = cmd_formal()
        sys.exit(0 if out.get("gate_pass") is True else 1)


if __name__ == "__main__":
    main()
