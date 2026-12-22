"""MAGI-HG AMEI v1 score aggregation and independent validation.

Reads frozen AMEI protocol and the three P0 artifacts, preserves historical
STCA v1 wrong-PIT evidence and old statuses/FAILs read-only, evaluates the
P1 admission table, and writes only results/magi_hg/amei_v1_score.json and
results/magi_hg/amei_v1_validation.json. Never modifies old artifacts.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

from experiments.magi_hg_round import amei_v1_common as A

MODULE = "experiments.magi_hg_round.amei_v1_score"
SCORE_PATH = "results/magi_hg/amei_v1_score.json"
VALIDATION_PATH = "results/magi_hg/amei_v1_validation.json"
STCA_SCORE_PATH = "results/magi_hg/stca_v1_score.json"
P1_PATH = "results/magi_hg/amei_v1_p1.json"
SAME_MICE = A.SAME_MICE_CAVEAT

HISTORICAL_FAILS = {
    "results/magi_hg/nrc_bridge_b2_score.json": ["B2-GH"],
    "results/magi_hg/nrc_bridge_b4_score.json": ["B4-MARGINAL"],
    "results/magi_hg/p0d_quadrature_tail_audit_score.json": [
        "G-ARCHIVE", "G-QUAD", "G-QUAD-XCHECK", "G-TAIL"],
    "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json": [
        "D2-ARCHIVE", "D2-GH", "D2-QUAD", "D2-TAIL"],
    "results/magi_hg/p0h_stationary_calibration_score.json": [
        "H-CAL", "H-VAR-ABS"],
    "results/magi_hg/p0i_laplace_direct_score.json": [
        "I-DATA", "I-GRAD-FD"],
    "results/magi_hg/p0k_nb_joint_r_score.json": ["K-JOINT-GAIN"],
    "results/magi_hg/p0l_variance_decomposition_score.json": ["L-GH"],
    "results/magi_hg/p0m_stationary_generation_audit_score.json": [
        "M-GH", "M-MC", "M-SLOW"],
    "results/magi_hg/p0n_gauge_whitening_score.json": [
        "N-EQUIV", "N-WHITEN-GAIN"],
    "results/magi_hg/p0o_gradient_mode_audit_score.json": ["O-PROFILE"],
}

P1_GATE_NAMES = ("P1-MARGINAL", "P1-MOMENTS", "P1-FREEGEN", "P1-IDENT")


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _count_none(obj) -> int:
    if obj is None:
        return 1
    if isinstance(obj, dict):
        return sum(_count_none(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_none(v) for v in obj)
    return 0


def _scan_raw_nonfinite(rel: str) -> list:
    raw = (A.ROOT / rel).read_text(encoding="utf-8")
    bad = []

    def reject(tok):
        bad.append(tok)
        return None

    json.loads(raw, parse_constant=reject)
    return bad


def _nn(v):
    """None -> descriptive sentinel string; numeric/bool/str unchanged."""
    return "not_present" if v is None else v


def _failed_gates(d: dict) -> list:
    out = []
    gates = d.get("gates")
    if isinstance(gates, dict):
        for k, v in gates.items():
            if v is False:
                out.append(k)
            elif isinstance(v, dict) and v.get("pass") is False:
                out.append(k)
    return sorted(out)


def _old_snapshot(proto: dict) -> tuple[dict, dict, dict]:
    checked = A.verify_sha_map(proto["preserved_sha256"], "preserved_sha256")
    entries = {}
    score_paths = [p for p in sorted(proto["preserved_sha256"])
                   if p.endswith("_score.json")]
    val_paths = [p for p in sorted(proto["preserved_sha256"])
                 if p.endswith("_validation.json")]
    for p in score_paths:
        d = A.load_json(p)
        entries[p] = {
            "sha256": A.sha_file(p),
            "sha_matches_protocol": bool(
                A.sha_file(p) == proto["preserved_sha256"][p]),
            "schema": _nn(d.get("schema")),
            "verdict": _nn(d.get("verdict")),
            "all_gates_pass": _nn(d.get("all_gates_pass")),
            "all_gates_true": _nn(d.get("all_gates_true")),
            "all_checks_pass": _nn(d.get("all_checks_pass")),
            "gate_pass": _nn(d.get("gate_pass")),
            "scored": _nn(d.get("scored")),
            "promotion": _nn(d.get("promotion")),
            "failed_gates": _failed_gates(d),
        }
    for p in val_paths:
        entries[p] = {
            "sha256": A.sha_file(p),
            "sha_matches_protocol": bool(
                A.sha_file(p) == proto["preserved_sha256"][p]),
            "schema": _nn(A.load_json(p).get("schema")),
        }
    old_status = {
        "all_checks_pass": bool(checked["all_ok"] and all(
            e["sha_matches_protocol"] for e in entries.values())),
        "all_hashes_unchanged": bool(checked["all_ok"]),
        "preserved_count": int(checked["count"]),
        "entries": entries,
        "checks": {
            "preserved_sha_map_all_ok": bool(checked["all_ok"]),
            "all_score_validation_sha_match": bool(all(
                e["sha_matches_protocol"] for e in entries.values())),
            "stca_score_preserved_present": bool(STCA_SCORE_PATH in proto["preserved_sha256"]),
            "stca_validation_preserved_present": bool(
                "results/magi_hg/stca_v1_validation.json" in proto["preserved_sha256"]),
        },
        "note": "Read-only snapshot of preserved old score/validation files and hashes; no old file modified.",
    }
    checks = {}
    observed = {}
    for p, expected in sorted(HISTORICAL_FAILS.items()):
        got = entries.get(p, {}).get("failed_gates", [])
        observed[p] = got
        checks[p + "__failed_gates_preserved"] = bool(
            all(g in got for g in expected))
        checks[p + "__hashes_unchanged"] = bool(
            p in proto["preserved_sha256"] and
            A.sha_file(p) == proto["preserved_sha256"][p])
    old_fail = {
        "all_ok": bool(all(checks.values())),
        "checks": checks,
        "failed_gates_observed": observed,
        "expected_failed_gates": HISTORICAL_FAILS,
        "note": "Historical FAIL gates remain false in frozen preserved score files; none reinterpreted or modified.",
    }
    return old_status, old_fail, checked


def _historical_wrong_pit(nb: dict, proto: dict, checked: dict) -> dict:
    stca = A.load_json(STCA_SCORE_PATH)
    panels = nb.get("stca_recompute", {}).get("panels", {})
    rows = {}
    matches = []
    for panel in sorted(panels):
        arms = panels[panel].get("arms", {})
        rows[panel] = {}
        for arm in sorted(arms):
            rec = arms[arm]
            hist = rec.get("historical_wrong_pit", {})
            arch = hist.get("archived", {})
            stca_pit = stca["sections"]["P1-NB"]["panels"][panel]["arms"][arm]["metrics"]["eval"]["pit"]
            fields = ["pit_raw_min", "pit_raw_max", "pit_clipped_count",
                      "pit_mean", "pit_var", "pit_ks", "pit_min", "pit_max"]
            field_ok = {}
            for f in fields:
                if f in arch:
                    field_ok[f] = bool(arch[f] == stca_pit.get(f))
            matches.extend(field_ok.values())
            rows[panel][arm] = {
                "historical_wrong_archived": arch,
                "historical_wrong_reproduction": hist.get("reproduction"),
                "corrected": rec.get("corrected_pit"),
                "archived_definition": hist.get("archived_definition"),
                "defect": hist.get("defect"),
                "evidence": hist.get("evidence"),
                "max_abs_diff_reproduction_vs_archive": hist.get(
                    "max_abs_diff_reproduction_vs_archive"),
                "archive_field_exact_match": field_ok,
                "fit_identity": rec.get("fit_identity"),
            }
    stca_sha_ok = bool(
        A.sha_file(STCA_SCORE_PATH) == proto["preserved_sha256"][STCA_SCORE_PATH]
        and nb.get("stca_score_sha256_before") == A.sha_file(STCA_SCORE_PATH)
        and nb.get("stca_score_sha256_after") == A.sha_file(STCA_SCORE_PATH))
    return {
        "historical_wrong_pit_preserved": bool(all(matches) and stca_sha_ok),
        "archive_fields_checked": len(matches),
        "archive_fields_exact_match": int(sum(1 for x in matches if x)),
        "stca_score_sha256": A.sha_file(STCA_SCORE_PATH),
        "stca_score_sha_unchanged": stca_sha_ok,
        "panels": rows,
        "note": ("Side-by-side historical wrong formula + archived clipped PIT and corrected "
                 "CDF formula + unclipped legal PIT. Old STCA score is read-only."),
    }


def _load_artifact(path: str, proto: dict, expect_gates: tuple[str, ...]) -> dict:
    d = A.load_json(path)
    A.strict_finite(d)
    errs = []
    if d.get("all_finite") is not True:
        errs.append("all_finite_not_true")
    for k, v in A.REQUIRED_TOP.items():
        if d.get(k) != v:
            errs.append(f"top_{k}_mismatch")
    if d.get("protocol_sha256") != A.sha_file(A.PROTOCOL_PATH):
        errs.append("protocol_sha256_mismatch")
    if d.get("design_sha256") != proto["design_sha256"]:
        errs.append("design_sha256_mismatch")
    if not isinstance(d.get("frozen_checks"), dict):
        errs.append("frozen_checks_missing")
    gates = d.get("gates", {})
    if not isinstance(gates, dict):
        errs.append("gates_missing")
        gates = {}
    for g in expect_gates:
        if g not in gates:
            errs.append(f"gate_missing:{g}")
    return {
        "path": path,
        "sha256": A.sha_file(path),
        "schema": d.get("schema"),
        "gates": {g: bool(gates.get(g, False)) for g in expect_gates},
        "all_finite": bool(d.get("all_finite") is True),
        "errors": errs,
        "object": d,
    }


def _p1_table(gates: dict, proto: dict) -> tuple[dict, str, bool]:
    required = list(proto["gates"]["p1_entry_requires"])
    rows = {
        g: {
            "required": True,
            "pass": bool(gates.get(g, False)),
            "status": "PASS" if gates.get(g, False) else "FAIL",
        }
        for g in required
    }
    entry_all = all(r["pass"] for r in rows.values())
    p1_checks = {name: False for name in P1_GATE_NAMES}
    p1_meta = {"present": False, "path": P1_PATH}
    if (A.ROOT / P1_PATH).is_file():
        p1 = A.load_json(P1_PATH)
        A.strict_finite(p1)
        pg = p1.get("gates", {})
        top_ok = bool(all(p1.get(k) == v for k, v in A.REQUIRED_TOP.items()))
        frozen_ok = bool(
            isinstance(p1.get("frozen_checks"), dict)
            and p1.get("frozen_checks", {}).get("all_ok") is True)
        schema_ok = bool(p1.get("schema") == "magi_hg.amei_v1.p1.v1")
        hashes_ok = bool(
            p1.get("protocol_sha256") == A.sha_file(A.PROTOCOL_PATH)
            and p1.get("design_sha256") == proto["design_sha256"])
        gates_exact = bool(
            isinstance(pg, dict) and sorted(pg) == sorted(P1_GATE_NAMES))
        status_expected = ("ADMITTED"
                           if all(isinstance(pg, dict) and pg.get(k) is True
                                  for k in P1_GATE_NAMES)
                           else "HOLD")
        status_ok = bool(p1.get("status") == status_expected)
        for name in P1_GATE_NAMES:
            p1_checks[name] = bool(
                schema_ok and top_ok and frozen_ok and hashes_ok
                and gates_exact and status_ok
                and p1.get("all_finite") is True
                and isinstance(pg, dict) and pg.get(name) is True)
        p1_meta = {
            "present": True,
            "path": P1_PATH,
            "sha256": A.sha_file(P1_PATH),
            "schema": p1.get("schema"),
            "all_finite": p1.get("all_finite"),
            "gates": p1.get("gates"),
            "status": p1.get("status"),
            "protocol_sha256": p1.get("protocol_sha256"),
            "top_flags_ok": top_ok,
            "frozen_checks_ok": frozen_ok,
            "hashes_ok": hashes_ok,
            "status_consistent": status_ok,
        }
    if not entry_all:
        p1_status = "HOLD"
        p1_gate = False
        reason = "p1_entry_gates_failed: " + ",".join(
            g for g, r in rows.items() if not r["pass"])
    else:
        p1_gate = bool(all(p1_checks.values()))
        p1_status = "ADMITTED" if p1_gate else "HOLD"
        reason = ("all four fixed-parameter Softplus-NB admission checks pass"
                  if p1_gate else
                  "entry gates pass but fixed-parameter P1 admission checks not all pass")
    table = {
        "required_gates": rows,
        "all_p1_entry_required_pass": bool(entry_all),
        "p1_checks": p1_checks,
        "p1_artifact": p1_meta,
        "p1_gate": bool(p1_gate),
        "p1_status": p1_status,
        "reason": reason,
        "note": ("P1-GATE is true only if all 13 p1_entry_requires gates and all four "
                 "fixed-parameter Softplus-NB admission checks pass. Failures record HOLD "
                 "without fitting P1."),
    }
    return table, p1_status, p1_gate


def _build_sections(nb_a: dict, mom_a: dict, fac_a: dict,
                    hist: dict, p1_table: dict) -> dict:
    nb, mom, fac = nb_a["object"], mom_a["object"], fac_a["object"]
    sections = {
        "P0-3_NB_AUDIT": {
            "schema": nb.get("schema"),
            "all_finite": nb.get("all_finite"),
            "gates": nb.get("gates"),
            "unit_audit": nb.get("unit_audit"),
            "stca_recompute": nb.get("stca_recompute"),
            "path": nb_a["path"],
            "sha256": nb_a["sha256"],
        },
        "P0-1_MOMENTS": {
            "schema": mom.get("schema"),
            "all_finite": mom.get("all_finite"),
            "gates": mom.get("gates"),
            "j1_overview": {
                "archived_check_pass": mom.get("j1", {}).get("archived_check_pass"),
                "all_finite": mom.get("j1", {}).get("all_finite"),
                "no_mc2048_truth": mom.get("no_mc2048_truth"),
                "note": mom.get("j1", {}).get("note"),
                "arms": {
                    a: {
                        arm: {
                            k: v for k, v in rec.items()
                            if k in ("S_cond_rel_frob_vs_archived_mc2048",
                                     "S_pooled_rel_frob_vs_archived_mc2048",
                                     "archived_mc_trace_rel_se",
                                     "archived_mc_trace_z_approx",
                                     "archived_mc_admissible",
                                     "archived_mc_within_frob_tol",
                                     "archived_mc_check_status",
                                     "archived_mc_check_pass",
                                     "identity_pass")
                        }
                        for arm, rec in arms.items()
                    }
                    for a, ar in mom.get("j1", {}).get("animals", {}).items()
                    for arms in [ar.get("arms", {})]
                },
            },
            "j2_overview": {
                "all_finite": mom.get("j2", {}).get("all_finite"),
                "animals": list(mom.get("j2", {}).get("animals", {}).keys()),
            },
            "j3_overview": {
                "pass": mom.get("j3", {}).get("pass"),
                "all_finite": mom.get("j3", {}).get("all_finite"),
            },
            "synthetic": mom.get("synthetic"),
            "path": mom_a["path"],
            "sha256": mom_a["sha256"],
        },
        "P0-2_FACTORIAL": {
            "schema": fac.get("schema"),
            "all_finite": fac.get("all_finite"),
            "gates": fac.get("gates"),
            "selected_rmin": fac.get("selected_rmin"),
            "conditional_all_finite": fac.get("conditional", {}).get("all_finite"),
            "free_all_finite": fac.get("free_generation", {}).get("all_finite"),
            "path": fac_a["path"],
            "sha256": fac_a["sha256"],
        },
        "P0_HISTORICAL_WRONG_PIT": hist,
        "P1_ADMISSIBILITY": p1_table,
    }
    return sections


def run_score(quick: bool = False) -> dict:
    t0 = time.time()
    proto = A.load_json(A.PROTOCOL_PATH)
    checked_before = A.verify_protocol()
    proto_sha_before = A.sha_file(A.PROTOCOL_PATH)
    design_sha_before = A.sha_file(A.DESIGN_PATH)
    outputs = proto["outputs"]
    nb_a = _load_artifact(outputs["nb_audit_path"], proto,
                          ("NB-UNIT", "NB-PIT", "NB-PRESERVE"))
    mom_a = _load_artifact(outputs["moments_path"], proto,
                           ("J1-PLN", "J2-QUAD", "J3-IS", "J-MOMENT"))
    fac_a = _load_artifact(outputs["factorial_path"], proto,
                           ("FACT-COMPLETE", "FACT-FINITE", "FACT-MATCH",
                            "FACT-IDENT", "FACT-SELECT", "FACT-LAYER"))
    p1_errors = []
    if (A.ROOT / P1_PATH).is_file():
        p1_a_score = _load_artifact(P1_PATH, proto, P1_GATE_NAMES)
        p1_errors = list(p1_a_score["errors"])
        p1_obj = p1_a_score["object"]
        if p1_obj.get("schema") != "magi_hg.amei_v1.p1.v1":
            p1_errors.append("p1_schema_mismatch")
        pg = p1_obj.get("gates", {})
        if not isinstance(pg, dict) or sorted(pg) != sorted(P1_GATE_NAMES):
            p1_errors.append("p1_gate_names_mismatch")
        expected_status = ("ADMITTED"
                           if all(isinstance(pg, dict) and pg.get(k) is True
                                  for k in P1_GATE_NAMES)
                           else "HOLD")
        if p1_obj.get("status") != expected_status:
            p1_errors.append("p1_status_inconsistent_with_gates")
        if not (isinstance(p1_obj.get("frozen_checks"), dict)
                and p1_obj.get("frozen_checks", {}).get("all_ok") is True):
            p1_errors.append("p1_frozen_checks_not_ok")
    module_errors = {
        "nb_audit": nb_a["errors"],
        "moments": mom_a["errors"],
        "factorial": fac_a["errors"],
        "p1_admission": p1_errors,
    }
    raw_gates = {}
    raw_gates.update(nb_a["gates"])
    raw_gates.update(mom_a["gates"])
    raw_gates.update(fac_a["gates"])
    expected = list(proto["gates"]["expected"])
    gates = {g: bool(raw_gates.get(g, False)) for g in expected if g != "P1-GATE"}
    old_status, old_fail, checked = _old_snapshot(proto)
    hist = _historical_wrong_pit(nb_a["object"], proto, checked)
    p1_table, p1_status, p1_gate = _p1_table(gates, proto)
    gates["P1-GATE"] = bool(p1_gate)
    gates = {g: bool(gates.get(g, False)) for g in expected}
    sections = _build_sections(nb_a, mom_a, fac_a, hist, p1_table)
    strict_finite_ok = bool(A.strict_finite(sections))
    checked_after = A.verify_protocol()
    proto_sha_after = A.sha_file(A.PROTOCOL_PATH)
    design_sha_after = A.sha_file(A.DESIGN_PATH)
    all_ok = bool(
        all(gates.values())
        and all(not e for e in module_errors.values())
        and old_status["all_checks_pass"] and old_fail["all_ok"]
        and hist["historical_wrong_pit_preserved"]
        and checked_before["all_ok"] and checked_after["all_ok"]
        and proto_sha_before == proto_sha_after
        and design_sha_before == design_sha_after
        and strict_finite_ok)
    score = {
        "schema": A.SCORE_SCHEMA,
        "module": MODULE,
        "created_utc": _utc(),
        "seconds": float(time.time() - t0),
        "quick": bool(quick),
        "protocol_path": A.PROTOCOL_PATH,
        "protocol_sha256": proto_sha_before,
        "protocol_sha256_after": proto_sha_after,
        "design_path": A.DESIGN_PATH,
        "design_sha256": design_sha_before,
        "design_sha256_after": design_sha_after,
        "frozen_checks": checked_before,
        "frozen_checks_after": checked_after,
        "frozen_ok": bool(checked_after["all_ok"]),
        "all_finite": bool(strict_finite_ok),
        "section_all_finite": {
            "nb_audit": nb_a["all_finite"],
            "moments": mom_a["all_finite"],
            "factorial": fac_a["all_finite"],
            "sections": strict_finite_ok,
        },
        "gates": gates,
        "all_gates_true": bool(all(gates.values())),
        "gate_pass": bool(all_ok),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_status": "HOLD",
        "real_panel_joint_fit_hold": True,
        "p1_status": p1_status,
        "p1_admission": p1_table,
        "scored": False,
        "promotion": "none",
        "same_mice_caveat": SAME_MICE,
        "sections": sections,
        "module_errors": module_errors,
        "explicit_none_sentinel_count": int(_count_none(sections)),
        "nonfinite_raw_count": 0,
        "nonfinite_post_scan": [],
        "nonfinite_conversion_records": [],
        "old_status_preservation": old_status,
        "old_fail_preservation": old_fail,
        "historical_wrong_pit_preservation": hist,
        "compliance": dict(proto.get("compliance", {})),
        "protocol_compliance": dict(proto.get("compliance", {})),
        "output_path": SCORE_PATH,
        "formal_score_path": SCORE_PATH,
        "notes": {
            "p1": ("P1 is admitted only when all 13 P0 entry gates and all four fixed-parameter "
                   "Softplus-NB admission checks pass; otherwise p1_status=HOLD without P1 fit."),
            "historical_wrong_pit": ("Original STCA P1-NB wrong-CDF randomized PIT values and "
                                     "clip counts are preserved read-only beside corrected "
                                     "unclipped legal PIT."),
            "old_status": "All preserved old score/validation SHA256 and FAIL statuses are snapshotted read-only.",
            "mc2048": "Archived MC2048 is historical comparison only, never treated as exact truth.",
        },
    }
    A.write_json(SCORE_PATH, score)
    return score


def _recompute_gates(proto: dict) -> tuple[dict, dict, dict]:
    outputs = proto["outputs"]
    nb_a = _load_artifact(outputs["nb_audit_path"], proto,
                          ("NB-UNIT", "NB-PIT", "NB-PRESERVE"))
    mom_a = _load_artifact(outputs["moments_path"], proto,
                           ("J1-PLN", "J2-QUAD", "J3-IS", "J-MOMENT"))
    fac_a = _load_artifact(outputs["factorial_path"], proto,
                           ("FACT-COMPLETE", "FACT-FINITE", "FACT-MATCH",
                            "FACT-IDENT", "FACT-SELECT", "FACT-LAYER"))
    p1_errors = []
    p1_a = None
    if (A.ROOT / P1_PATH).is_file():
        p1_a = _load_artifact(P1_PATH, proto, P1_GATE_NAMES)
        p1_errors = list(p1_a["errors"])
        p1_obj = p1_a["object"]
        if p1_obj.get("schema") != "magi_hg.amei_v1.p1.v1":
            p1_errors.append("p1_schema_mismatch")
        pg = p1_obj.get("gates", {})
        if not isinstance(pg, dict) or sorted(pg) != sorted(P1_GATE_NAMES):
            p1_errors.append("p1_gate_names_mismatch")
        expected_status = ("ADMITTED"
                           if all(isinstance(pg, dict) and pg.get(k) is True
                                  for k in P1_GATE_NAMES)
                           else "HOLD")
        if p1_obj.get("status") != expected_status:
            p1_errors.append("p1_status_inconsistent_with_gates")
        if not (isinstance(p1_obj.get("frozen_checks"), dict)
                and p1_obj.get("frozen_checks", {}).get("all_ok") is True):
            p1_errors.append("p1_frozen_checks_not_ok")
    raw = {}
    raw.update(nb_a["gates"])
    raw.update(mom_a["gates"])
    raw.update(fac_a["gates"])
    errs = {
        "nb_audit": nb_a["errors"],
        "moments": mom_a["errors"],
        "factorial": fac_a["errors"],
        "p1_admission": p1_errors,
    }
    gates = {g: bool(raw.get(g, False)) for g in proto["gates"]["expected"]
             if g != "P1-GATE"}
    p1_table, p1_status, p1_gate = _p1_table(gates, proto)
    gates["P1-GATE"] = bool(p1_gate)
    gates = {g: bool(gates.get(g, False)) for g in proto["gates"]["expected"]}
    return gates, errs, {"p1_status": p1_status, "p1_table": p1_table,
                         "nb_a": nb_a, "mom_a": mom_a, "fac_a": fac_a,
                         "p1_a": p1_a}


def run_validate(quick: bool = False) -> dict:
    t0 = time.time()
    errors = []
    proto = A.load_json(A.PROTOCOL_PATH)
    checked = A.verify_protocol()
    proto_sha = A.sha_file(A.PROTOCOL_PATH)
    design_sha = A.sha_file(A.DESIGN_PATH)
    score = A.load_json(SCORE_PATH)
    A.strict_finite(score)
    score_sha = A.sha_file(SCORE_PATH)
    gates, module_errors, aux = _recompute_gates(proto)
    old_status, old_fail, _ = _old_snapshot(proto)
    hist = _historical_wrong_pit(aux["nb_a"]["object"], proto, checked)
    checks = {
        "protocol_frozen_ok": bool(checked.get("all_ok")),
        "score_schema_ok": bool(score.get("schema") == A.SCORE_SCHEMA),
        "score_protocol_sha_match": bool(
            score.get("protocol_sha256") == proto_sha and
            score.get("protocol_sha256_after") == proto_sha),
        "score_design_sha_match": bool(
            score.get("design_sha256") == design_sha and
            score.get("design_sha256_after") == design_sha),
        "score_top_flags_ok": bool(all(
            score.get(k) == v for k, v in A.REQUIRED_TOP.items()) and
            score.get("real_panel_joint_fit_hold") is True),
        "score_all_finite_ok": bool(score.get("all_finite") is True),
        "score_gates_match_recomputed": bool(score.get("gates") == gates),
        "score_gate_names_exact": bool(sorted(score.get("gates", {})) ==
                                       sorted(proto["gates"]["expected"])),
        "score_gate_aggregation_consistent": bool(
            score.get("all_gates_true") == all(gates.values())),
        "score_module_errors_all_empty": bool(all(
            not x for x in module_errors.values()) and
            score.get("module_errors") == module_errors),
        "score_old_status_preserved": bool(
            old_status["all_checks_pass"] and
            score.get("old_status_preservation", {}).get("all_checks_pass") is True),
        "score_old_fail_preserved": bool(
            old_fail["all_ok"] and
            score.get("old_fail_preservation", {}).get("all_ok") is True),
        "score_historical_wrong_pit_preserved": bool(
            hist["historical_wrong_pit_preserved"] and
            score.get("historical_wrong_pit_preservation", {}).get(
                "historical_wrong_pit_preserved") is True),
        "score_p1_status_match": bool(
            score.get("p1_status") == aux["p1_status"] and
            score.get("p1_admission", {}).get("p1_status") == aux["p1_status"]),
        "score_p1_gate_match": bool(
            score.get("gates", {}).get("P1-GATE") == aux["p1_table"]["p1_gate"]),
        "p1_artifact_present": bool((A.ROOT / P1_PATH).is_file()),
        "p1_artifact_checks_clean": bool(not module_errors.get("p1_admission", [])),
        "score_p1_artifact_sha_match": bool(
            aux["p1_a"] is not None and
            score.get("p1_admission", {}).get("p1_artifact", {}).get("sha256") ==
            A.sha_file(P1_PATH)),
        "p1_top_flags_ok": bool(
            aux["p1_a"] is not None and all(
                aux["p1_a"]["object"].get(k) == v
                for k, v in A.REQUIRED_TOP.items())),
        "p1_status_gate_consistent": bool(
            aux["p1_a"] is not None and
            aux["p1_a"]["object"].get("status") == (
                "ADMITTED" if aux["p1_table"]["p1_gate"] else "HOLD")),
        "score_sections_artifact_hashes_match": bool(
            score.get("sections", {}).get("P0-3_NB_AUDIT", {}).get("sha256") ==
            A.sha_file(proto["outputs"]["nb_audit_path"]) and
            score.get("sections", {}).get("P0-1_MOMENTS", {}).get("sha256") ==
            A.sha_file(proto["outputs"]["moments_path"]) and
            score.get("sections", {}).get("P0-2_FACTORIAL", {}).get("sha256") ==
            A.sha_file(proto["outputs"]["factorial_path"])),
        "score_section_all_finite_true": bool(
            score.get("section_all_finite", {}).get("sections") is True and
            all(bool(v) for k, v in score.get("section_all_finite", {}).items()
                if k != "sections")),
        "score_explicit_none_count_matches": bool(
            score.get("explicit_none_sentinel_count") ==
            _count_none(score.get("sections"))),
        "score_raw_nonfinite_zero": bool(
            _scan_raw_nonfinite(SCORE_PATH) == [] and
            score.get("nonfinite_raw_count") == 0),
        "score_compliance_match_protocol": bool(
            score.get("compliance") == proto.get("compliance") and
            score.get("protocol_compliance") == proto.get("compliance")),
        "score_frozen_checks_after_ok": bool(
            score.get("frozen_checks_after", {}).get("all_ok") is True and
            score.get("frozen_ok") is True),
    }
    for k, v in checks.items():
        if not v:
            errors.append(k)
    details = {
        "gates": gates,
        "recomputed_module_errors": module_errors,
        "old_status_all_checks_pass": old_status["all_checks_pass"],
        "old_fail_all_ok": old_fail["all_ok"],
        "historical_wrong_pit_preserved": hist["historical_wrong_pit_preserved"],
        "p1_status": aux["p1_status"],
        "p1_gate": aux["p1_table"]["p1_gate"],
        "score_gates": score.get("gates"),
        "protocol_sha256": proto_sha,
        "design_sha256": design_sha,
        "score_sha256": score_sha,
        "frozen_checks": checked,
    }
    all_pass = bool(all(checks.values()) and not errors)
    out = {
        "schema": A.VALIDATION_SCHEMA,
        "module": MODULE,
        "created_utc": _utc(),
        "seconds": float(time.time() - t0),
        "quick": bool(quick),
        "protocol_path": A.PROTOCOL_PATH,
        "protocol_sha256": proto_sha,
        "design_path": A.DESIGN_PATH,
        "design_sha256": design_sha,
        "score_path": SCORE_PATH,
        "score_sha256": score_sha,
        "validation_path": VALIDATION_PATH,
        "frozen_checks": checked,
        "frozen_ok": bool(checked.get("all_ok")),
        "all_finite": bool(A.strict_finite(details)),
        "raw_nonfinite_count": 0,
        "checks": checks,
        "details": details,
        "errors": errors,
        "all_checks_pass": bool(all_pass),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_status": "HOLD",
        "real_panel_joint_fit_hold": True,
        "scored": False,
        "promotion": "none",
        "same_mice_caveat": SAME_MICE,
        "compliance": dict(proto.get("compliance", {})),
    }
    A.write_json(VALIDATION_PATH, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["score", "validate"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.command == "score":
        out = run_score(quick=args.quick)
        print("WROTE", SCORE_PATH)
        print("GATES", out["gates"])
        print("P1", out["p1_status"], "GATE_PASS", out["gate_pass"])
    else:
        out = run_validate(quick=args.quick)
        print("WROTE", VALIDATION_PATH)
        print("ALL_CHECKS_PASS", out["all_checks_pass"], "ERRORS", out["errors"])
        if not out["all_checks_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
