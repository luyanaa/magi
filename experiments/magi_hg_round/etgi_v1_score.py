"""MAGI-HG ETGI v1 read-only scoring and validation.

This module verifies the frozen ETGI protocol, the unchanged historical SHA
snapshots (including the 11 historical FAIL records), every A-G artifact top
level, recursive finiteness and raw JSON non-finite scan, gate/blocked/all_finite
semantics, and writes only ``results/magi_hg/etgi_v1_score.json`` and
``results/magi_hg/etgi_v1_validation.json``.  It never edits historical or
stage artifacts and never promotes or scores the model.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from experiments.magi_hg_round import etgi_v1_common as C

MODULE = "experiments.magi_hg_round.etgi_v1_score"
SCORE_SCHEMA = "magi_hg.etgi_v1.score.v1"
VALIDATION_SCHEMA = "magi_hg.etgi_v1.validation.v1"

PROTOCOL_REL = "results/magi_hg/etgi_v1_protocol.json"
DESIGN_REL = "docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md"
C2_CELLS_REL = "results/magi_hg/etgi_v1_c2_cells"
RESULTS_REL = "docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md"

STAGE_ORDER = ("A", "B", "C", "D", "E", "F", "G")

# Final 11 ETGI core files frozen into fd["etgi_core_code_sha256"].
CORE_FILES = (
    "experiments/magi_hg_round/etgi_v1_common.py",
    "experiments/magi_hg_round/etgi_v1_laplace.py",
    "experiments/magi_hg_round/etgi_v1_a_transfer.py",
    "experiments/magi_hg_round/etgi_v1_b_clamp.py",
    "experiments/magi_hg_round/etgi_v1_c_emission.py",
    "experiments/magi_hg_round/etgi_v1_d_synthetic.py",
    "experiments/magi_hg_round/etgi_v1_e_fit.py",
    "experiments/magi_hg_round/etgi_v1_f_fit.py",
    "experiments/magi_hg_round/etgi_v1_g_eval.py",
    "experiments/magi_hg_round/etgi_v1_score.py",
    "scripts/magi_hg_etgi_v1_freeze_protocol.py",
)

# 8 AMEI/STCA frozen files + 11 historical FAIL files (rationale 38).
HISTORICAL_FROZEN = {
    "docs/MAGI_HG_ANALYTIC_MOMENT_EMISSION_IDENTIFICATION_DESIGN.zh-CN.md":
        "c2f01434196bba73395b5ef9bc498c75d9940514bc4b0d0065feaa76989e2afc",
    "results/magi_hg/amei_v1_protocol.json":
        "3884293c8258f133272f311eed3c5e57b3bab6e8843c66b7ca0fbf9b745f722c",
    "results/magi_hg/amei_v1_score.json":
        "61b72539845e0123d5b378a61477652ee292fe0c8d7faa54c62a1cb2864c09a1",
    "results/magi_hg/amei_v1_validation.json":
        "2fe4500d25225b9ccafbc4d7e4d6adae1cd3e04d44af2e6fb1e1fcf269a2ef70",
    "docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md":
        "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822",
    "results/magi_hg/stca_v1_protocol.json":
        "ff9906290b8d143463fefc868919d0eb2689cf0456beb5e56bac83cbbabbac3c",
    "results/magi_hg/stca_v1_score.json":
        "97d7b91a40d3e1b08fa04144e9d559a85260898a06e7f537cd7db355faa6c1e1",
    "results/magi_hg/stca_v1_validation.json":
        "a0ef1fb6913a63fe1df69a056aaf37b6c779af48afc67c2f769e2589c45cf200",
    "results/magi_hg/nrc_bridge_b2_score.json":
        "d0f74d8664cb3b6f39403f3e28f5337b4bb2dce6991dca9fe2e2073af6211ae7",
    "results/magi_hg/nrc_bridge_b4_score.json":
        "3fb35e52fc53f202d87b0de6505b877e721d65b5d48a9cfa641a4a99bedb5576",
    "results/magi_hg/p0d_quadrature_tail_audit_score.json":
        "4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36",
    "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json":
        "986dab7c4a7470aa2f13d784c898fe8024aa39ab38bd94ab902909a3aaf44b67",
    "results/magi_hg/p0h_stationary_calibration_score.json":
        "799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628",
    "results/magi_hg/p0i_laplace_direct_score.json":
        "805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3",
    "results/magi_hg/p0k_nb_joint_r_score.json":
        "83f73aa2c9180d5e04b47e99cae5dd894b529837a96e288a70578939f9cfbf1b",
    "results/magi_hg/p0l_variance_decomposition_score.json":
        "d216fe9206d8534c032cc328ca181605e54bca7a3c2e0767c6623c54c2187c9f",
    "results/magi_hg/p0m_stationary_generation_audit_score.json":
        "52226ff07b10eefb2c240a6685abd9aa18a66e19a55a0f488c46077ab63d5633",
    "results/magi_hg/p0n_gauge_whitening_score.json":
        "c15aa507272f24298dfd6f8f1d9d1066d6fc67d100b71d78dbff0f3f712166e1",
    "results/magi_hg/p0o_gradient_mode_audit_score.json":
        "10854c10fde12bff3a57219a9b353ddd6b99f60a3e78b0e8df066afb59b874f0",
}

HISTORICAL_FAILS = {
    "results/magi_hg/nrc_bridge_b2_score.json": ["B2-GH"],
    "results/magi_hg/nrc_bridge_b4_score.json": ["B4-MARGINAL"],
    "results/magi_hg/p0d_quadrature_tail_audit_score.json": [
        "G-ARCHIVE", "G-QUAD", "G-QUAD-XCHECK", "G-TAIL"],
    "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json": [
        "D2-ARCHIVE", "D2-GH", "D2-QUAD", "D2-TAIL"],
    "results/magi_hg/p0h_stationary_calibration_score.json": ["H-CAL", "H-VAR-ABS"],
    "results/magi_hg/p0i_laplace_direct_score.json": ["I-DATA", "I-GRAD-FD"],
    "results/magi_hg/p0k_nb_joint_r_score.json": ["K-JOINT-GAIN"],
    "results/magi_hg/p0l_variance_decomposition_score.json": ["L-GH"],
    "results/magi_hg/p0m_stationary_generation_audit_score.json": [
        "M-GH", "M-MC", "M-SLOW"],
    "results/magi_hg/p0n_gauge_whitening_score.json": ["N-EQUIV", "N-WHITEN-GAIN"],
    "results/magi_hg/p0o_gradient_mode_audit_score.json": ["O-PROFILE"],
}

A_GATES = (
    "complete_72", "all_numeric_finite", "gh_cross_ok", "match_ok",
    "identity_ok", "alpha_unit_ok", "softplus_bound_ok_poisson",
    "softplus_bound_ok_nb_r1", "bootstrap_complete",
    "correlations_complete_finite", "all_ok",
)
B_GATES = (
    "protocol_frozen", "archive_sha_ok", "reproduction_fields_complete_tol",
    "reproduction_counts_exact", "reproduction_all_finite",
    "sensitivity_order_repro_finite", "scan_complete", "scan_all_finite",
    "pit_illegal_zero", "fresh_covariance_lag_finite",
    "clamp_attribution_reported", "all_finite", "all_ok",
)
C_GATES = (
    "c1_profile_complete", "c1_consistency_all_ok",
    "c1_conditional_mean_finite", "j3_complete",
    "c2_all_fits_converged_kkt", "c2_all_finite", "all_ok",
)
D_GATES = (
    "complete_all_records", "all_fit_numeric_ok", "fd_all_ok", "mode_all_ok",
    "kkt_all_ok", "finite_all_ok", "all_groups_complete",
    "recovery_fraction_all_ok", "all_ok",
)
E_GATES = (
    "complete_12", "restart_selection_all_ok",
    "all_full_fits_converged_kkt", "all_finite", "all_ok",
)
F_GATES = (
    "complete_12", "all_fits_converged_kkt", "all_finite",
    "canonical_rank_full", "all_ok",
)
G_GATES = (
    "f_gate_passed", "selected_pit_all_ok", "selected_tail_all_ok",
    "selected_cov_all_ok", "selected_lag1_all_ok",
    "selected_pit_illegal_zero", "nll_improvement_ok", "all_finite",
    "all_ok",
)

ARTIFACTS = {
    "A": {
        "path": "results/magi_hg/etgi_v1_a_transfer.json",
        "schema": "magi_hg.etgi_v1.a_transfer.v1",
        "gates": A_GATES,
        "block_flags": (),
        "gate_key": None,
    },
    "B": {
        "path": "results/magi_hg/etgi_v1_b_clamp.json",
        "schema": "magi_hg.etgi_v1.b_clamp.v1",
        "gates": B_GATES,
        "block_flags": ("blocked_by_a_gate",),
        "gate_key": "b_gate",
    },
    "C": {
        "path": "results/magi_hg/etgi_v1_c_emission.json",
        "schema": "magi_hg.etgi_v1.c_emission.v1",
        "gates": C_GATES,
        "block_flags": ("blocked_by_a_gate", "blocked_by_b_gate"),
        "gate_key": "c_gate",
    },
    "D": {
        "path": "results/magi_hg/etgi_v1_d_synthetic.json",
        "schema": "magi_hg.etgi_v1.d_synthetic.v1",
        "gates": D_GATES,
        "block_flags": (
            "blocked_by_a_gate", "blocked_by_b_gate", "blocked_by_c_gate"),
        "gate_key": "d_gate",
    },
    "E": {
        "path": "results/magi_hg/etgi_v1_e_fit.json",
        "schema": "magi_hg.etgi_v1.e_fit.v1",
        "gates": E_GATES,
        "block_flags": ("blocked_by_d_gate", "blocked_by_c_gate"),
        "gate_key": "e_gate",
    },
    "F": {
        "path": "results/magi_hg/etgi_v1_f_fit.json",
        "schema": "magi_hg.etgi_v1.f_fit.v1",
        "gates": F_GATES,
        "block_flags": (
            "blocked_by_d_gate", "blocked_by_e_gate", "blocked_by_c_gate"),
        "gate_key": "f_gate",
    },
    "G": {
        "path": "results/magi_hg/etgi_v1_g_eval.json",
        "schema": "magi_hg.etgi_v1.g_eval.v1",
        "gates": G_GATES,
        "block_flags": ("blocked_by_f_gate",),
        "gate_key": "g_gate",
    },
}

BLOCK_ORDER = {
    "B": ("A",),
    "C": ("A", "B"),
    "D": ("A", "B", "C"),
    "F": ("D", "E", "C"),
    "G": ("F",),
}
FLAG_FOR_STAGE = {
    "A": "blocked_by_a_gate",
    "B": "blocked_by_b_gate",
    "C": "blocked_by_c_gate",
    "D": "blocked_by_d_gate",
    "E": "blocked_by_e_gate",
    "F": "blocked_by_f_gate",
}


def _count_none(obj) -> int:
    if obj is None:
        return 1
    if isinstance(obj, dict):
        return sum(_count_none(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_none(v) for v in obj)
    return 0


def _raw_scan(rel: str) -> dict:
    path = Path(rel)
    if not path.is_absolute():
        path = C.ROOT / path
    out = {"exists": path.is_file(), "tokens": [], "parse_error": None}
    if not out["exists"]:
        return out

    def reject(token):
        out["tokens"].append(str(token))
        return None

    try:
        text = path.read_text(encoding="utf-8")
        json.loads(text, parse_constant=reject)
    except Exception as exc:  # malformed JSON is reported explicitly
        out["parse_error"] = f"{type(exc).__name__}:{exc}"
    return out


def _finite_ok(obj) -> bool:
    try:
        return bool(C.all_finite_obj(obj))
    except Exception:
        return False


def _json_safe(obj):
    """Make loaded JSON storable after an explicit non-finite diagnostic."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _file_state(rel: str) -> dict:
    path = Path(rel)
    if not path.is_absolute():
        path = C.ROOT / path
    if not path.is_file():
        return {"path": str(rel), "exists": False, "sha256": None, "size": None}
    return {
        "path": str(rel),
        "exists": True,
        "sha256": C.sha_file(path),
        "size": int(path.stat().st_size),
    }


def _check_top(doc, pctx: dict, schema: str, errors: list) -> None:
    if not isinstance(doc, dict):
        errors.append("not_dict")
        return
    if doc.get("schema") != schema:
        errors.append(f"schema_mismatch:{doc.get('schema')}")
    for key in C.REQUIRED_TOP:
        if key not in doc:
            errors.append(f"missing_top:{key}")
    if doc.get("real_panel_joint_fit_authorized") is not False:
        errors.append("real_panel_joint_fit_authorized_not_false")
    if doc.get("real_panel_joint_fit_executed") is not False:
        errors.append("real_panel_joint_fit_executed_not_false")
    if doc.get("scored") is not False:
        errors.append("scored_not_false")
    if doc.get("promotion") != "none":
        errors.append("promotion_not_none")
    if not isinstance(doc.get("all_finite"), bool):
        errors.append("all_finite_not_bool")
    if doc.get("protocol_sha256") != pctx["body_sha256"]:
        errors.append("protocol_sha256_mismatch")
    if doc.get("protocol_body_sha256") != pctx["body_sha256"]:
        errors.append("protocol_body_sha256_mismatch")
    if doc.get("protocol_file_sha256") != pctx["file_sha256"]:
        errors.append("protocol_file_sha256_mismatch")
    if doc.get("design_sha256") != pctx["design_sha256"]:
        errors.append("design_sha256_mismatch")
    frozen = doc.get("frozen_checks")
    if not isinstance(frozen, dict):
        errors.append("frozen_checks_not_dict")
    else:
        if frozen.get("all_ok") is not True:
            errors.append("frozen_checks_not_all_ok")
        if frozen.get("design_sha_ok") is not True:
            errors.append("frozen_checks_design_sha_not_ok")
        if frozen.get("protocol_canonical_body_sha_ok") is not True:
            errors.append("frozen_checks_body_sha_not_ok")
    if doc.get("same_mice_caveat") != C.SAME_MICE_CAVEAT:
        errors.append("same_mice_caveat_mismatch")
    if doc.get("status_text") != C.ETGI_STATUS_TEXT:
        errors.append("status_text_mismatch")
    if doc.get("baseline_commit") != C.ETGI_BASELINE_COMMIT:
        errors.append("baseline_commit_mismatch")
    if doc.get("amei_p1_status") != "HOLD":
        errors.append("amei_p1_status_not_hold")
    if doc.get("amei_p1_freegen") is not False:
        errors.append("amei_p1_freegen_not_false")


def _expected_blocked_by(stage: str, flags: dict) -> list:
    if stage == "E":
        return [s for s, f in (("D", "blocked_by_d_gate"), ("C", "blocked_by_c_gate"))
                if flags.get(f) is True]
    return [s for s in BLOCK_ORDER.get(stage, ())
            if flags.get(FLAG_FOR_STAGE[s]) is True]


def _shape_errors(stage: str, doc: dict, blocked: bool, errors: list) -> None:
    if not isinstance(doc, dict):
        return
    if blocked:
        rt = doc.get("runtime_seconds")
        if not isinstance(rt, (int, float)) or isinstance(rt, bool) or float(rt) != 0.0:
            errors.append("blocked_runtime_nonzero")
        if stage == "B":
            repro = doc.get("reproduction")
            scan = doc.get("scan")
            if doc.get("status") != "blocked":
                errors.append("B_blocked_status_mismatch")
            if not isinstance(repro, dict) or repro.get("animals") != {}:
                errors.append("B_blocked_reproduction_not_empty")
            if not isinstance(scan, dict) or scan.get("animals") != []:
                errors.append("B_blocked_scan_not_empty")
            if doc.get("archive_sha256") is not None:
                errors.append("B_blocked_archive_sha_not_null")
        elif stage == "C":
            for key in ("c1", "j3", "c2"):
                if doc.get(key) != {}:
                    errors.append(f"C_blocked_{key}_not_empty")
        elif stage == "D":
            if doc.get("results") != []:
                errors.append("D_blocked_results_not_empty")
            if doc.get("group_summaries") != {}:
                errors.append("D_blocked_group_summaries_not_empty")
            if doc.get("group_gates") != {}:
                errors.append("D_blocked_group_gates_not_empty")
        elif stage == "E":
            if "fits" in doc:
                errors.append("E_blocked_must_omit_fits")
            if doc.get("animals") != {}:
                errors.append("E_blocked_animals_not_empty")
        elif stage == "F":
            if doc.get("fits") != []:
                errors.append("F_blocked_fits_not_empty")
        elif stage == "G":
            if doc.get("fits") != []:
                errors.append("G_blocked_fits_not_empty")
            if doc.get("animals") != {}:
                errors.append("G_blocked_animals_not_empty")
            if doc.get("bootstrap") != {}:
                errors.append("G_blocked_bootstrap_not_empty")
            if doc.get("freegen") != {}:
                errors.append("G_blocked_freegen_not_empty")
            gcf = doc.get("gate_c_fixed")
            if not isinstance(gcf, dict) or gcf.get("passed") is not False:
                errors.append("G_blocked_gate_c_fixed_not_false")
            pg = doc.get("promotion_gate")
            if not (isinstance(pg, dict) and pg.get("passed") is False
                    and pg.get("scored") is False
                    and pg.get("promotion") == "none"):
                errors.append("G_blocked_promotion_gate_mismatch")
        return

    if stage == "A":
        return
    if stage == "B":
        if doc.get("status") not in ("completed", "failed"):
            errors.append("B_status_mismatch")
        if not isinstance(doc.get("reproduction"), dict):
            errors.append("B_reproduction_not_dict")
        if not isinstance(doc.get("scan"), dict):
            errors.append("B_scan_not_dict")
    elif stage == "C":
        for key in ("c1", "j3", "c2"):
            if not isinstance(doc.get(key), dict):
                errors.append(f"C_{key}_not_dict")
    elif stage == "D":
        if not isinstance(doc.get("results"), list):
            errors.append("D_results_not_list")
        if not isinstance(doc.get("group_summaries"), dict):
            errors.append("D_group_summaries_not_dict")
        if not isinstance(doc.get("group_gates"), dict):
            errors.append("D_group_gates_not_dict")
    elif stage == "E":
        if "fits" not in doc or not isinstance(doc.get("fits"), list):
            errors.append("E_fits_missing_or_not_list")
        if not isinstance(doc.get("animals"), dict):
            errors.append("E_animals_not_dict")
    elif stage == "F":
        if not isinstance(doc.get("fits"), list):
            errors.append("F_fits_not_list")
    elif stage == "G":
        if not isinstance(doc.get("fits"), list):
            errors.append("G_fits_not_list")
        if not isinstance(doc.get("animals"), dict):
            errors.append("G_animals_not_dict")
        if not isinstance(doc.get("bootstrap"), dict):
            errors.append("G_bootstrap_not_dict")
        if not isinstance(doc.get("freegen"), dict):
            errors.append("G_freegen_not_dict")
        if doc.get("blocked_by_f_gate") is not False:
            errors.append("G_blocked_flag_not_false")
        pg = doc.get("promotion_gate")
        if not (isinstance(pg, dict) and pg.get("passed") is False
                and pg.get("scored") is False
                and pg.get("promotion") == "none"):
            errors.append("G_promotion_gate_mismatch")


def _load_artifact_basic(stage: str, pctx: dict) -> dict:
    spec = ARTIFACTS[stage]
    rel = spec["path"]
    path = C.ROOT / rel
    info = {
        "stage": stage,
        "path": rel,
        "exists": path.is_file(),
        "sha256": None,
        "object": None,
        "schema": None,
        "blocked": False,
        "blocked_by": [],
        "blocked_flags": {f: None for f in spec["block_flags"]},
        "gate_ok": False,
        "gates": {},
        "all_finite": None,
        "finite_ok": False,
        "raw_nonfinite_tokens": [],
        "raw_parse_error": None,
        "errors": [],
    }
    errors = info["errors"]
    if not info["exists"]:
        errors.append("missing_artifact")
        return info
    info["sha256"] = C.sha_file(path)
    raw = _raw_scan(rel)
    info["raw_nonfinite_tokens"] = list(raw["tokens"])
    info["raw_parse_error"] = raw["parse_error"]
    if raw["parse_error"] is not None:
        errors.append(f"raw_parse_error:{raw['parse_error']}")
    if raw["tokens"]:
        errors.append(f"raw_nonfinite:{len(raw['tokens'])}")
    try:
        doc = C.load_json(path)
    except Exception as exc:
        errors.append(f"load_error:{type(exc).__name__}:{exc}")
        return info
    info["object"] = doc
    if isinstance(doc, dict):
        info["schema"] = doc.get("schema")
    raw_af = doc.get("all_finite") if isinstance(doc, dict) else None
    info["all_finite"] = raw_af if isinstance(raw_af, bool) else _json_safe(raw_af)
    fin = _finite_ok(doc)
    info["finite_ok"] = fin
    if not fin:
        errors.append("nonfinite_object")
    _check_top(doc, pctx, spec["schema"], errors)
    if not isinstance(doc, dict):
        return info

    raw_gates = doc.get("gates")
    gates = raw_gates if isinstance(raw_gates, dict) else {}
    info["gates"] = _json_safe(gates)
    if not isinstance(raw_gates, dict):
        errors.append("gates_not_dict")

    flags = {}
    for flag in spec["block_flags"]:
        val = doc.get(flag)
        if not isinstance(val, bool):
            errors.append(f"block_flag_not_bool:{flag}")
            flags[flag] = None
        else:
            flags[flag] = val
    info["blocked_flags"] = flags
    blocked = any(v is True for v in flags.values())
    info["blocked"] = blocked
    for flag, val in flags.items():
        if isinstance(val, bool):
            if val is True and gates.get(flag) is not True:
                errors.append(f"gate_flag_mismatch:{flag}")
            if val is False and flag in gates and gates.get(flag) is not False:
                errors.append(f"gate_flag_mismatch:{flag}")

    if stage == "A":
        if doc.get("blocked_by", []) != []:
            errors.append("A_blocked_by_not_empty")
    else:
        bb = doc.get("blocked_by")
        if not isinstance(bb, list):
            errors.append("blocked_by_not_list")
            bb = []
        info["blocked_by"] = list(bb)
        exp_bb = _expected_blocked_by(stage, flags)
        if bb != exp_bb:
            errors.append(f"blocked_by_mismatch:expected_{exp_bb}_actual_{bb}")
        if not isinstance(doc.get("blocked_reasons"), list):
            errors.append("blocked_reasons_not_list")
        if stage == "E" and flags.get("blocked_by_d_gate") is True and \
                flags.get("blocked_by_c_gate") is True:
            errors.append("E_multiple_block_flags")

    gate_names = set(gates.keys())
    if blocked:
        active = {f for f, v in flags.items() if v is True}
        expected_names = {"all_ok"} | active
        if gate_names != expected_names:
            errors.append(
                f"blocked_gate_names_mismatch:expected_{sorted(expected_names)}"
                f"_actual_{sorted(gate_names)}")
        if gates.get("all_ok") is not False:
            errors.append("blocked_all_ok_not_false")
        for flag in active:
            if gates.get(flag) is not True:
                errors.append(f"blocked_gate_flag_not_true:{flag}")
    else:
        expected_names = set(spec["gates"])
        if gate_names != expected_names:
            errors.append(
                f"gate_names_mismatch:expected_{sorted(expected_names)}"
                f"_actual_{sorted(gate_names)}")
        if gates.get("all_ok") is not False and gates.get("all_ok") is not True:
            pass  # handled by gate_values_not_bool below
    nonbool_gates = [k for k, v in gates.items() if not isinstance(v, bool)]
    if nonbool_gates:
        errors.append(f"gate_values_not_bool:{sorted(nonbool_gates)}")
    if not blocked and not nonbool_gates and gate_names == set(spec["gates"]):
        others = [gates[k] for k in spec["gates"] if k != "all_ok"]
        if gates.get("all_ok") is not bool(all(others)):
            errors.append("all_ok_not_conjunction")

    gate_key = spec["gate_key"]
    if gate_key is not None:
        gobj = doc.get(gate_key)
        if not isinstance(gobj, dict):
            errors.append(f"{gate_key}_not_dict")
        else:
            if gobj.get("pass") is not gates.get("all_ok"):
                errors.append(f"{gate_key}_pass_mismatch")
            if gobj.get("gates") != gates:
                errors.append(f"{gate_key}_gates_mismatch")
            exp_info_bb = _expected_blocked_by(stage, flags)
            if stage == "E":
                exp = (("D" if flags.get("blocked_by_d_gate") is True else "C")
                       if blocked else [])
            elif stage == "G":
                exp = ["F"] if blocked else []
            else:
                exp = exp_info_bb
            if gobj.get("blocked_by") != exp:
                errors.append(f"{gate_key}_blocked_by_mismatch")
            if stage == "G":
                if gobj.get("blocked_by_f_gate") is not flags.get("blocked_by_f_gate"):
                    errors.append("g_gate_blocked_by_f_gate_mismatch")

    _shape_errors(stage, doc, blocked, errors)

    af = doc.get("all_finite")
    if blocked:
        if af is not True:
            errors.append("blocked_all_finite_not_true")
    elif stage in ("A", "B"):
        if af is not True:
            errors.append("all_finite_not_true")
    else:
        exp_af = bool(gates.get("all_ok") is True and fin)
        if af is not exp_af:
            errors.append("all_finite_gate_mismatch")

    info["gate_ok"] = bool(
        not errors and not blocked and gates.get("all_ok") is True)
    return info


def _assess_historical(protocol: dict) -> dict:
    errors = []
    proto_map = protocol.get("historical_frozen") if isinstance(protocol, dict) else None
    map_ok = isinstance(proto_map, dict) and proto_map == HISTORICAL_FROZEN
    if not map_ok:
        errors.append("protocol_historical_frozen_map_mismatch")
    entries = {}
    raw_tokens = {}
    all_ok = bool(map_ok)
    for rel, exp_sha in HISTORICAL_FROZEN.items():
        path = C.ROOT / rel
        is_json = rel.endswith(".json")
        fail_gates = list(HISTORICAL_FAILS.get(rel, []))
        ent = {
            "expected_sha256": exp_sha,
            "exists": path.is_file(),
            "sha256": None,
            "sha_ok": False,
            "is_json": is_json,
            "finite_ok": not is_json,
            "raw_nonfinite_tokens": [],
            "raw_parse_error": None,
            "fail_gates": fail_gates,
            "fail_gate_values": {},
            "fail_gates_ok": not fail_gates,
        }
        ent_ok = True
        if not ent["exists"]:
            errors.append(f"missing_historical:{rel}")
            ent_ok = False
        else:
            got = C.sha_file(path)
            ent["sha256"] = got
            ent["sha_ok"] = bool(got == exp_sha)
            if not ent["sha_ok"]:
                errors.append(f"historical_sha_mismatch:{rel}")
                ent_ok = False
            if is_json:
                raw = _raw_scan(rel)
                ent["raw_nonfinite_tokens"] = list(raw["tokens"])
                ent["raw_parse_error"] = raw["parse_error"]
                if raw["tokens"]:
                    raw_tokens[rel] = list(raw["tokens"])
                    errors.append(
                        f"historical_raw_nonfinite:{rel}:{len(raw['tokens'])}")
                    ent_ok = False
                if raw["parse_error"] is not None:
                    errors.append(
                        f"historical_raw_parse_error:{rel}:{raw['parse_error']}")
                    ent_ok = False
                try:
                    doc = C.load_json(path)
                except Exception as exc:
                    errors.append(
                        f"historical_load_error:{rel}:{type(exc).__name__}:{exc}")
                    doc = None
                    ent_ok = False
                if doc is not None:
                    ent["finite_ok"] = _finite_ok(doc)
                    if not ent["finite_ok"]:
                        errors.append(f"historical_nonfinite_object:{rel}")
                        ent_ok = False
                    if fail_gates:
                        gates = doc.get("gates") if isinstance(doc, dict) else None
                        if not isinstance(gates, dict):
                            errors.append(f"historical_gates_not_dict:{rel}")
                            ent["fail_gates_ok"] = False
                            ent_ok = False
                        else:
                            vals = {}
                            fail_ok = True
                            for g in fail_gates:
                                if g not in gates:
                                    vals[g] = None
                                    fail_ok = False
                                    errors.append(
                                        f"historical_fail_gate_missing:{rel}:{g}")
                                else:
                                    val = gates[g]
                                    vals[g] = val if isinstance(val, (bool, int, str)) \
                                        else _json_safe(val)
                                    if val is not False:
                                        fail_ok = False
                                        errors.append(
                                            f"historical_fail_gate_not_false:{rel}:{g}")
                            ent["fail_gate_values"] = vals
                            ent["fail_gates_ok"] = bool(fail_ok)
                            if not fail_ok:
                                ent_ok = False
        entries[rel] = ent
        all_ok = bool(all_ok and ent_ok)
    return {
        "all_ok": bool(all_ok),
        "map_ok": bool(map_ok),
        "errors": errors,
        "entries": entries,
        "raw_nonfinite_tokens": raw_tokens,
        "raw_nonfinite_count": int(sum(len(v) for v in raw_tokens.values())),
    }

def _assess_core_files(protocol: dict) -> dict:
    errors = []
    frozen = protocol.get("frozen_checks") if isinstance(protocol, dict) else None
    core = frozen.get("etgi_core_code_sha256") if isinstance(frozen, dict) else None
    entries = {}
    if not isinstance(core, dict):
        errors.append("protocol_core_sha_map_missing")
        core = {}
    elif set(core.keys()) != set(CORE_FILES):
        errors.append(
            f"core_file_set_mismatch:expected_{sorted(CORE_FILES)}"
            f"_actual_{sorted(core.keys())}")
    for rel in CORE_FILES:
        path = C.ROOT / rel
        exp = core.get(rel)
        exists = path.is_file()
        actual = C.sha_file(path) if exists else None
        sha_ok = bool(exists and exp is not None and actual == exp)
        if not exists:
            errors.append(f"missing_core_file:{rel}")
        elif exp is None:
            errors.append(f"core_file_not_frozen:{rel}")
        elif not sha_ok:
            errors.append(f"core_sha_mismatch:{rel}")
        entries[rel] = {
            "expected_sha256": exp,
            "exists": exists,
            "actual_sha256": actual,
            "sha_ok": sha_ok,
        }
    return {"all_ok": bool(not errors), "errors": errors, "entries": entries}


def _assess_protocol(pctx: dict) -> dict:
    errors = []
    proto = pctx.get("protocol", {})
    raw = _raw_scan(PROTOCOL_REL)
    if raw["parse_error"] is not None:
        errors.append(f"protocol_raw_parse_error:{raw['parse_error']}")
    if raw["tokens"]:
        errors.append(f"protocol_raw_nonfinite:{len(raw['tokens'])}")
    out = {
        "all_ok": False,
        "errors": errors,
        "raw_nonfinite_tokens": list(raw["tokens"]),
        "raw_parse_error": raw["parse_error"],
    }
    if not isinstance(proto, dict):
        errors.append("protocol_not_dict")
        return out
    pchecks = pctx.get("checks", {})
    if pchecks.get("all_ok") is not True:
        errors.append("protocol_context_not_ok")
    if proto.get("schema") != "magi_hg.etgi_v1.protocol.v1":
        errors.append("protocol_schema_mismatch")
    if not C.DESIGN_DOC_PATH.is_file():
        errors.append("design_doc_missing")
    elif proto.get("design_sha256") != C.sha_file(C.DESIGN_DOC_PATH):
        errors.append("protocol_design_sha_mismatch")
    if proto.get("real_panel_joint_fit_authorized") is not False:
        errors.append("protocol_real_authorized_not_false")
    if proto.get("real_panel_joint_fit_executed") is not False:
        errors.append("protocol_real_executed_not_false")
    if proto.get("scored") is not False:
        errors.append("protocol_scored_not_false")
    if proto.get("promotion") != "none":
        errors.append("protocol_promotion_not_none")
    if proto.get("all_finite") is not True:
        errors.append("protocol_all_finite_not_true")
    if not _finite_ok(proto):
        errors.append("protocol_nonfinite_object")
    if proto.get("same_mice_caveat") != C.SAME_MICE_CAVEAT:
        errors.append("protocol_same_mice_caveat_mismatch")
    if proto.get("status_text") != C.ETGI_STATUS_TEXT:
        errors.append("protocol_status_text_mismatch")
    if proto.get("baseline_commit") != C.ETGI_BASELINE_COMMIT:
        errors.append("protocol_baseline_commit_mismatch")
    if proto.get("amei_p1_status") != "HOLD":
        errors.append("protocol_amei_p1_status_not_hold")
    if proto.get("amei_p1_freegen") is not False:
        errors.append("protocol_amei_p1_freegen_not_false")

    frozen = proto.get("frozen_checks")
    if not isinstance(frozen, dict):
        errors.append("protocol_frozen_checks_not_dict")
    else:
        if frozen.get("all_ok") is not True:
            errors.append("protocol_frozen_all_ok_not_true")
        if frozen.get("design_sha_ok") is not True:
            errors.append("protocol_frozen_design_sha_ok_not_true")
        if frozen.get("historical_count") != len(HISTORICAL_FROZEN):
            errors.append("protocol_historical_count_mismatch")
        if frozen.get("historical_all_ok") is not True:
            errors.append("protocol_historical_all_ok_not_true")
        if not isinstance(frozen.get("etgi_core_code_sha256"), dict):
            errors.append("protocol_core_sha_map_not_dict")

    outputs = proto.get("outputs")
    if not isinstance(outputs, dict):
        errors.append("protocol_outputs_not_dict")
    else:
        for stage in STAGE_ORDER:
            key = f"{stage.lower()}_path"
            if outputs.get(key) != ARTIFACTS[stage]["path"]:
                errors.append(f"protocol_output_path_mismatch:{stage}")
        if outputs.get("protocol_path") != PROTOCOL_REL:
            errors.append("protocol_output_path_mismatch:protocol")
        if outputs.get("c2_cells_dir") != C2_CELLS_REL:
            errors.append("protocol_output_c2_cells_dir_mismatch")
        if outputs.get("score_path") != str(C.SCORE_PATH.relative_to(C.ROOT)):
            errors.append("protocol_output_score_path_mismatch")
        if outputs.get("validation_path") != str(C.VALIDATION_PATH.relative_to(C.ROOT)):
            errors.append("protocol_output_validation_path_mismatch")
        if outputs.get("results_report_path") != RESULTS_REL:
            errors.append("protocol_output_results_report_path_mismatch")
    out["all_ok"] = bool(not errors)
    return out


def _assess_c2_cells(c_info: dict, pctx: dict) -> dict:
    out = {
        "c2_cells_ok": False,
        "note": None,
        "cells": {},
        "errors": [],
        "raw_nonfinite_tokens": {},
        "raw_nonfinite_count": 0,
    }
    if c_info.get("object") is None:
        out["errors"].append("C_artifact_missing_or_unloadable")
        return out
    if c_info.get("blocked"):
        out["note"] = "C artifact blocked by upstream gate; no C2 cells required"
    c_ok = bool(c_info.get("gate_ok"))
    for animal in C.ANIMALS:
        rel = f"{C2_CELLS_REL}/etgi_v1_c2_{animal}.json"
        path = C.ROOT / rel
        ent = {
            "animal": animal,
            "path": rel,
            "exists": path.is_file(),
            "sha256": None,
            "schema": None,
            "all_finite": None,
            "finite_ok": False,
            "models_ok": None,
            "models_bad": [],
            "raw_nonfinite_tokens": [],
            "raw_parse_error": None,
            "errors": [],
        }
        if not ent["exists"]:
            if c_ok:
                ent["errors"].append("missing_c2_cell")
                out["errors"].append(f"missing_c2_cell:{animal}")
            out["cells"][animal] = ent
            continue
        ent["sha256"] = C.sha_file(path)
        raw = _raw_scan(rel)
        ent["raw_nonfinite_tokens"] = list(raw["tokens"])
        ent["raw_parse_error"] = raw["parse_error"]
        if raw["tokens"]:
            out["raw_nonfinite_tokens"][rel] = list(raw["tokens"])
            ent["errors"].append(f"raw_nonfinite:{len(raw['tokens'])}")
        if raw["parse_error"] is not None:
            ent["errors"].append(f"raw_parse_error:{raw['parse_error']}")
        try:
            doc = C.load_json(path)
        except Exception as exc:
            ent["errors"].append(f"load_error:{type(exc).__name__}:{exc}")
            doc = None
        if doc is not None:
            if isinstance(doc, dict):
                ent["schema"] = doc.get("schema")
            raw_af = doc.get("all_finite") if isinstance(doc, dict) else None
            ent["all_finite"] = raw_af if isinstance(raw_af, bool) else _json_safe(raw_af)
            ent["finite_ok"] = _finite_ok(doc)
            if not ent["finite_ok"]:
                ent["errors"].append("nonfinite_object")
            _check_top(doc, pctx, "magi_hg.etgi_v1.c2_cell.v1", ent["errors"])
            if isinstance(doc, dict):
                models = doc.get("models")
                if not isinstance(models, dict):
                    ent["errors"].append("models_not_dict")
                else:
                    bad = []
                    for label, m in models.items():
                        ok = bool(
                            isinstance(m, dict)
                            and m.get("fit_ok") is True
                            and m.get("all_finite_result") is True
                            and m.get("params_finite") is True)
                        if not ok:
                            bad.append(str(label))
                    ent["models_bad"] = bad
                    ent["models_ok"] = bool(not bad and len(models) > 0)
                    if c_ok and not ent["models_ok"]:
                        ent["errors"].append("c2_cell_models_not_ok")
                if c_ok:
                    if ent["all_finite"] is not True:
                        ent["errors"].append("c2_cell_all_finite_not_true")
        if ent["errors"]:
            out["errors"].extend(f"{animal}:{e}" for e in ent["errors"])
        out["cells"][animal] = ent
    out["raw_nonfinite_count"] = int(
        sum(len(v) for v in out["raw_nonfinite_tokens"].values()))
    out["c2_cells_ok"] = bool(not out["errors"])
    return out


def _chain_check(infos: dict) -> tuple[dict, dict]:
    """Compare actual blocked flags against upstream gate status.

    Chain expectation mirrors each stage's builder: B reads A; C reads A/B;
    D reads A/B/C; E reads D then C; F reads D/E/C; G reads F.
    """
    passed = {}
    expected_map = {}
    for stage in STAGE_ORDER:
        info = infos[stage]
        gates = info.get("gates", {})
        passed[stage] = bool(
            isinstance(gates, dict) and gates.get("all_ok") is True
            and all(v is not False for v in gates.values()))
        flags = info.get("blocked_flags", {})
        if stage == "A":
            expected = {}
        elif stage == "B":
            expected = {"blocked_by_a_gate": not passed["A"]}
        elif stage == "C":
            expected = {
                "blocked_by_a_gate": not passed["A"],
                "blocked_by_b_gate": not passed["B"],
            }
        elif stage == "D":
            expected = {
                "blocked_by_a_gate": not passed["A"],
                "blocked_by_b_gate": not passed["B"],
                "blocked_by_c_gate": not passed["C"],
            }
        elif stage == "E":
            if not passed["D"]:
                expected = {"blocked_by_d_gate": True,
                            "blocked_by_c_gate": False}
            elif not passed["C"]:
                expected = {"blocked_by_d_gate": False,
                            "blocked_by_c_gate": True}
            else:
                expected = {"blocked_by_d_gate": False,
                            "blocked_by_c_gate": False}
        elif stage == "F":
            expected = {
                "blocked_by_d_gate": not passed["D"],
                "blocked_by_e_gate": not passed["E"],
                "blocked_by_c_gate": not passed["C"],
            }
        else:  # G
            expected = {"blocked_by_f_gate": not passed["F"]}
        expected_map[stage] = expected
        for flag, exp in expected.items():
            if flags.get(flag) is not exp:
                info["errors"].append(
                    f"blocked_chain_mismatch:{flag}:expected_{exp}"
                    f"_actual_{flags.get(flag)}")
    return expected_map, passed


def _public_info(info: dict) -> dict:
    return {
        "stage": info["stage"],
        "path": info["path"],
        "exists": bool(info["exists"]),
        "sha256": info["sha256"],
        "schema": info["schema"],
        "blocked": bool(info["blocked"]),
        "blocked_by": list(info["blocked_by"]),
        "blocked_flags": dict(info["blocked_flags"]),
        "gate_ok": bool(info["gate_ok"]),
        "gates": info["gates"],
        "all_finite": info["all_finite"],
        "finite_ok": bool(info["finite_ok"]),
        "raw_nonfinite_tokens": list(info["raw_nonfinite_tokens"]),
        "raw_parse_error": info["raw_parse_error"],
        "errors": list(info["errors"]),
    }


def _assess(pctx: dict | None = None) -> dict:
    if pctx is None:
        pctx = C.protocol_context()
    protocol = _assess_protocol(pctx)
    core = _assess_core_files(pctx.get("protocol", {}))
    historical = _assess_historical(pctx.get("protocol", {}))
    infos = {stage: _load_artifact_basic(stage, pctx) for stage in STAGE_ORDER}
    expected_blocked, passed = _chain_check(infos)
    for stage in STAGE_ORDER:
        info = infos[stage]
        info["gate_ok"] = bool(
            not info["errors"] and not info["blocked"]
            and isinstance(info["gates"], dict)
            and info["gates"].get("all_ok") is True)
    c2_cells = _assess_c2_cells(infos["C"], pctx)
    public = {stage: _public_info(infos[stage]) for stage in STAGE_ORDER}
    stage_gates = {stage: bool(infos[stage]["gate_ok"]) for stage in STAGE_ORDER}
    artifact_errors = {stage: list(infos[stage]["errors"]) for stage in STAGE_ORDER}
    blocked_chain_ok = bool(
        all(infos[stage]["blocked_flags"].get(flag) is exp
            for stage, expmap in expected_blocked.items()
            for flag, exp in expmap.items()))
    raw_nonfinite_paths = []
    raw_nonfinite_count = 0
    raw_sources = []
    raw_sources.append((PROTOCOL_REL, protocol.get("raw_nonfinite_tokens", [])))
    for rel, ent in historical["entries"].items():
        raw_sources.append((rel, ent.get("raw_nonfinite_tokens", [])))
    for stage in STAGE_ORDER:
        raw_sources.append((ARTIFACTS[stage]["path"],
                            infos[stage]["raw_nonfinite_tokens"]))
    for rel, toks in c2_cells.get("raw_nonfinite_tokens", {}).items():
        raw_sources.append((rel, toks))
    for rel, toks in raw_sources:
        if toks:
            raw_nonfinite_paths.append(rel)
            raw_nonfinite_count += len(toks)
    all_finite_scan = bool(
        _finite_ok(pctx.get("protocol", {}))
        and all(infos[s]["finite_ok"] for s in STAGE_ORDER)
        and all(ent.get("finite_ok") is True
                for ent in historical["entries"].values() if ent.get("exists"))
        and all(cell.get("finite_ok") is True
                for cell in c2_cells.get("cells", {}).values()
                if cell.get("exists"))
        and raw_nonfinite_count == 0
    )
    all_gates_true = bool(all(stage_gates.values()))
    all_errors_empty = bool(
        not protocol["errors"] and not core["errors"]
        and not historical["errors"]
        and all(not e for e in artifact_errors.values())
        and not c2_cells["errors"]
    )
    gate_pass = bool(
        all_gates_true and all_errors_empty and blocked_chain_ok
        and protocol["all_ok"] and core["all_ok"] and historical["all_ok"]
        and c2_cells["c2_cells_ok"]
        and all_finite_scan and pctx.get("checks", {}).get("all_ok") is True)
    return {
        "protocol": protocol,
        "protocol_ok": bool(protocol["all_ok"]),
        "protocol_errors": list(protocol["errors"]),
        "core_files": core,
        "core_files_ok": bool(core["all_ok"]),
        "historical_preservation": historical,
        "historical_ok": bool(historical["all_ok"]),
        "artifacts": public,
        "artifact_errors": artifact_errors,
        "expected_blocked_flags": expected_blocked,
        "upstream_gate_pass_for_chain": passed,
        "blocked_chain_ok": blocked_chain_ok,
        "c2_cells": c2_cells,
        "c2_cells_ok": bool(c2_cells["c2_cells_ok"]),
        "stage_gates": stage_gates,
        "gates": dict(stage_gates),
        "all_gates_true": all_gates_true,
        "gate_pass": gate_pass,
        "raw_nonfinite_paths": raw_nonfinite_paths,
        "raw_nonfinite_count": int(raw_nonfinite_count),
        "all_finite_scan": all_finite_scan,
    }


def _recompute_summary(assess: dict) -> dict:
    """Deterministic projection of an assessment, used by validation."""
    return {
        "protocol_ok": assess["protocol_ok"],
        "protocol_errors": list(assess["protocol"]["errors"]),
        "core_files_ok": assess["core_files_ok"],
        "core_files": assess["core_files"],
        "historical_ok": assess["historical_ok"],
        "historical_preservation": assess["historical_preservation"],
        "artifacts": assess["artifacts"],
        "artifact_errors": assess["artifact_errors"],
        "expected_blocked_flags": assess["expected_blocked_flags"],
        "upstream_gate_pass_for_chain": assess["upstream_gate_pass_for_chain"],
        "blocked_chain_ok": assess["blocked_chain_ok"],
        "c2_cells": assess["c2_cells"],
        "stage_gates": assess["stage_gates"],
        "gates": assess["gates"],
        "all_gates_true": assess["all_gates_true"],
        "gate_pass": assess["gate_pass"],
        "raw_nonfinite_paths": list(assess["raw_nonfinite_paths"]),
        "raw_nonfinite_count": int(assess["raw_nonfinite_count"]),
    }


def run_score(quick: bool = False) -> dict:
    t0 = time.time()
    pctx_before = C.protocol_context()
    proto_sha_before = pctx_before["body_sha256"]
    proto_file_sha_before = pctx_before["file_sha256"]
    design_sha_before = pctx_before["design_sha256"]
    assess = _assess(pctx_before)
    pctx_after = C.protocol_context()
    score = C.base_doc(SCORE_SCHEMA, protocol_ctx=pctx_before)
    compliance = pctx_before["protocol"].get("compliance", {})
    score.update({
        "module": MODULE,
        "quick": bool(quick),
        "seconds": float(time.time() - t0),
        "protocol_path": PROTOCOL_REL,
        "protocol_file_sha256": proto_file_sha_before,
        "protocol_file_sha256_after": pctx_after["file_sha256"],
        "protocol_sha256_after": pctx_after["body_sha256"],
        "design_path": DESIGN_REL,
        "design_sha256": design_sha_before,
        "design_sha256_after": pctx_after["design_sha256"],
        "frozen_checks_after": dict(pctx_after["checks"]),
        "frozen_ok": bool(pctx_after["checks"].get("all_ok")),
        "protocol_ok": assess["protocol_ok"],
        "protocol_errors": assess["protocol_errors"],
        "core_files_ok": assess["core_files_ok"],
        "core_files": assess["core_files"],
        "historical_ok": assess["historical_ok"],
        "historical_preservation": assess["historical_preservation"],
        "artifacts": assess["artifacts"],
        "artifact_errors": assess["artifact_errors"],
        "expected_blocked_flags": assess["expected_blocked_flags"],
        "upstream_gate_pass_for_chain": assess["upstream_gate_pass_for_chain"],
        "blocked_chain_ok": assess["blocked_chain_ok"],
        "c2_cells": assess["c2_cells"],
        "stage_gates": assess["stage_gates"],
        "gates": assess["gates"],
        "all_gates_true": assess["all_gates_true"],
        "gate_pass": assess["gate_pass"],
        "raw_nonfinite_paths": assess["raw_nonfinite_paths"],
        "raw_nonfinite_count": assess["raw_nonfinite_count"],
        "nonfinite_raw_count": int(assess["raw_nonfinite_count"]),
        "explicit_none_sentinel_count": int(_count_none(assess["artifacts"])),
        "protocol_compliance": dict(compliance) if isinstance(compliance, dict) else {},
    })
    score["all_finite"] = bool(
        assess["all_finite_scan"]
        and _finite_ok(score)
        and pctx_after["checks"].get("all_ok") is True)
    score["protocol_sha256"] = proto_sha_before
    C.write_json(C.SCORE_PATH, score)
    return score


def run_validate(quick: bool = False) -> dict:
    t0 = time.time()
    errors = []
    pctx_before = C.protocol_context()
    protocol_state_before = _file_state(PROTOCOL_REL)
    design_state_before = _file_state(DESIGN_REL)
    score_state_before = _file_state(str(C.SCORE_PATH))
    if not score_state_before["exists"]:
        errors.append("score_missing")
    score_raw = _raw_scan(str(C.SCORE_PATH))
    score = {}
    if score_state_before["exists"]:
        try:
            score = C.load_json(C.SCORE_PATH)
        except Exception as exc:
            errors.append(f"score_load_error:{type(exc).__name__}:{exc}")
            score = {}
    if not isinstance(score, dict):
        errors.append("score_not_dict")
        score = {}
    assess = _assess(pctx_before)
    summary = _recompute_summary(assess)
    pctx_after = C.protocol_context()
    protocol_state_after = _file_state(PROTOCOL_REL)
    design_state_after = _file_state(DESIGN_REL)
    score_state_after = _file_state(str(C.SCORE_PATH))

    checks = {}
    checks["protocol_frozen_ok"] = bool(pctx_before["checks"].get("all_ok") is True)
    checks["protocol_file_unchanged"] = bool(
        protocol_state_before == protocol_state_after
        and pctx_before["file_sha256"] == pctx_after["file_sha256"])
    checks["design_file_unchanged"] = bool(
        design_state_before == design_state_after)
    checks["score_file_unchanged"] = bool(score_state_before == score_state_after)
    checks["protocol_ok"] = bool(assess["protocol_ok"])
    checks["core_files_ok"] = bool(assess["core_files_ok"])
    checks["historical_ok"] = bool(assess["historical_ok"])
    checks["artifacts_structural_ok"] = bool(
        all(summary["artifacts"][s]["exists"] for s in STAGE_ORDER)
        and all(not summary["artifact_errors"][s] for s in STAGE_ORDER))
    checks["c2_cells_ok"] = bool(
        assess["c2_cells_ok"] and not assess["c2_cells"]["errors"])
    checks["blocked_chain_ok"] = bool(assess["blocked_chain_ok"])
    checks["raw_nonfinite_zero"] = bool(
        assess["raw_nonfinite_count"] == 0)
    checks["score_schema_ok"] = bool(score.get("schema") == SCORE_SCHEMA)
    score_top_ok = bool(
        all(k in score for k in C.REQUIRED_TOP)
        and score.get("real_panel_joint_fit_authorized") is False
        and score.get("real_panel_joint_fit_executed") is False
        and score.get("scored") is False
        and score.get("promotion") == "none"
        and score.get("all_finite") is True
        and score.get("protocol_sha256") == pctx_before["body_sha256"]
        and score.get("design_sha256") == pctx_before["design_sha256"]
        and isinstance(score.get("frozen_checks"), dict)
        and score.get("frozen_checks", {}).get("all_ok") is True)
    checks["score_top_flags_ok"] = score_top_ok
    checks["score_protocol_sha_match"] = bool(
        score.get("protocol_sha256") == pctx_before["body_sha256"]
        and score.get("protocol_sha256_after") == pctx_after["body_sha256"]
        and score.get("protocol_file_sha256") == pctx_before["file_sha256"]
        and score.get("protocol_file_sha256_after") == pctx_after["file_sha256"])
    checks["score_design_sha_match"] = bool(
        score.get("design_sha256") == pctx_before["design_sha256"]
        and score.get("design_sha256_after") == pctx_after["design_sha256"])
    checks["score_frozen_checks_after_ok"] = bool(
        isinstance(score.get("frozen_checks_after"), dict)
        and score.get("frozen_checks_after", {}).get("all_ok") is True
        and score.get("frozen_ok") is True)
    checks["score_raw_nonfinite_zero"] = bool(
        not score_raw["tokens"] and score_raw["parse_error"] is None
        and score.get("raw_nonfinite_count") == 0
        and score.get("nonfinite_raw_count") == 0)
    checks["score_protocol_ok_match"] = bool(
        score.get("protocol_ok") == summary["protocol_ok"]
        and score.get("protocol_errors") == summary["protocol_errors"])
    checks["score_core_files_match"] = bool(
        score.get("core_files_ok") == summary["core_files_ok"]
        and score.get("core_files") == summary["core_files"])
    checks["score_historical_match"] = bool(
        score.get("historical_ok") == summary["historical_ok"]
        and score.get("historical_preservation") == summary["historical_preservation"])
    checks["score_artifacts_match"] = bool(
        score.get("artifacts") == summary["artifacts"]
        and score.get("artifact_errors") == summary["artifact_errors"])
    checks["score_expected_blocked_match"] = bool(
        score.get("expected_blocked_flags") == summary["expected_blocked_flags"]
        and score.get("upstream_gate_pass_for_chain") ==
        summary["upstream_gate_pass_for_chain"])
    checks["score_c2_cells_match"] = bool(
        score.get("c2_cells") == summary["c2_cells"])
    checks["score_stage_gates_match"] = bool(
        score.get("stage_gates") == summary["stage_gates"]
        and score.get("gates") == summary["gates"]
        and score.get("all_gates_true") == summary["all_gates_true"])
    checks["score_gate_pass_match"] = bool(
        score.get("gate_pass") == summary["gate_pass"]
        and score.get("blocked_chain_ok") == summary["blocked_chain_ok"])
    checks["score_raw_scan_match"] = bool(
        score.get("raw_nonfinite_paths") == summary["raw_nonfinite_paths"]
        and score.get("raw_nonfinite_count") == summary["raw_nonfinite_count"])
    checks["score_all_finite_ok"] = bool(
        score.get("all_finite") is True
        and assess["all_finite_scan"] is True
        and _finite_ok(score))
    checks["score_explicit_none_count_ok"] = bool(
        score.get("explicit_none_sentinel_count") ==
        _count_none(score.get("artifacts")))
    checks["score_compliance_match_protocol"] = bool(
        score.get("protocol_compliance") ==
        (dict(pctx_before["protocol"].get("compliance", {}))
         if isinstance(pctx_before["protocol"], dict) else {}))
    for k, v in checks.items():
        if not v:
            errors.append(f"check_failed:{k}")
    all_checks_pass = bool(all(checks.values()) and not errors)
    results_doc_present = bool((C.ROOT / RESULTS_REL).is_file())
    validation = C.base_doc(VALIDATION_SCHEMA, protocol_ctx=pctx_before)
    validation.update({
        "module": MODULE,
        "quick": bool(quick),
        "seconds": float(time.time() - t0),
        "protocol_path": PROTOCOL_REL,
        "protocol_file_sha256": pctx_before["file_sha256"],
        "design_path": DESIGN_REL,
        "design_sha256": pctx_before["design_sha256"],
        "score_path": str(C.SCORE_PATH),
        "score_sha256": score_state_before["sha256"],
        "frozen_checks_after": dict(pctx_after["checks"]),
        "frozen_ok": bool(pctx_after["checks"].get("all_ok")),
        "raw_nonfinite_count": int(assess["raw_nonfinite_count"]
                                   + len(score_raw["tokens"])),
        "checks": checks,
        "details": {
            "recomputed_summary": summary,
            "score": score,
            "protocol_state_before": protocol_state_before,
            "protocol_state_after": protocol_state_after,
            "design_state_before": design_state_before,
            "design_state_after": design_state_after,
            "score_state_before": score_state_before,
            "score_state_after": score_state_after,
            "score_raw_nonfinite_tokens": list(score_raw["tokens"]),
            "score_raw_parse_error": score_raw["parse_error"],
            "results_doc_present": results_doc_present,
        },
        "errors": errors,
        "all_checks_pass": all_checks_pass,
    })
    validation["all_finite"] = bool(
        assess["all_finite_scan"]
        and _finite_ok(score)
        and not score_raw["tokens"]
        and score_raw["parse_error"] is None
        and _finite_ok(validation)
        and pctx_after["checks"].get("all_ok") is True)
    C.write_json(C.VALIDATION_PATH, validation)
    return validation


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "validate"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "score":
        out = run_score(quick=args.quick)
        print("WROTE", C.SCORE_PATH)
        print("GATES", out["gates"])
        print("GATE_PASS", out["gate_pass"], "ALL_FINITE", out["all_finite"])
        return 0
    out = run_validate(quick=args.quick)
    print("WROTE", C.VALIDATION_PATH)
    print("ALL_CHECKS_PASS", out["all_checks_pass"], "ERRORS", out["errors"])
    return 0 if out["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
