"""ETGI v2 P0-SCORE and read-only validation.

The score artifact is an audit summary only.  It never authorizes or performs a
real-panel joint fit, never promotes ETGI v2, and never edits v1 artifacts.
Validation recomputes the same assessment, compares it to the saved score, and
writes only ``results/magi_hg/etgi_v2_validation.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as A
from experiments.magi_hg_round import etgi_v2_common as V


GATE_ORDER = [
    "V1-PRESERVE",
    "P0-LINK",
    "P0-GRAD-SYNTH",
    "P0-GRAD-ZFM",
    "P0-COV",
    "P0-SCORE",
]
BASELINE_COMMIT = "7f3d0b4c4c2f218d54f75bbbae8759eb5794a372"
REL_PROTOCOL = "results/magi_hg/etgi_v2_protocol.json"
REL_LINK = "results/magi_hg/etgi_v2_p0_link.json"
REL_GRAD = "results/magi_hg/etgi_v2_p0_grad.json"
REL_G = "results/magi_hg/etgi_v2_g_eval.json"
REL_SCORE = "results/magi_hg/etgi_v2_p0_score.json"
REL_VALIDATION = "results/magi_hg/etgi_v2_validation.json"
REL_V1_SCORE = "results/magi_hg/etgi_v1_score.json"
REL_V1_VALIDATION = "results/magi_hg/etgi_v1_validation.json"
REL_V1_G = "results/magi_hg/etgi_v1_g_eval.json"
REL_V1_ZFM_CELL = "results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_ZFM-02373.json"
REL_ZFM_OLD_CELL = "results/magi_hg/p0b_distribution_ablation_cells/ZFM-02373_p0b_distribution_ablation_cell.json"
V1_ZFM_CELL_SHA = "ff1a9511398a9b1a194763ca5e614c3889ac0c12523bde6fab515e3b4fd5af63"
V1_G_SHA = "99df45b1324c16ab0f1d152f578003dd2cbe80379f81f4f4eafa8dc989937f0e"
V1_SCORE_GATES = {"A": True, "B": True, "C": False, "D": False, "E": False, "F": False, "G": False}
V1_STATUS_TEXT = "待实现及冻结；非正式 score"
V1_ZFM_EXPECTED = {
    "fit_ok": False,
    "optimizer_status": 2,
    "optimizer_reason": "line_search_failed",
    "optimizer_message": "line_search_failed",
    "optimizer_nit": 162,
    "optimizer_nfev": 351,
    "objective": 5358.184918921465,
    "projected_grad_inf": 883376.4452610813,
    "tau_param": 0.6489244090527637,
    "tau_top": 2.0,
}

_NONFINITE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:-?Infinity|NaN)(?![A-Za-z0-9_])")


class _Checks:
    def __init__(self, name: str):
        self.name = name
        self.checks: dict[str, bool] = {}
        self.details: dict[str, object] = {}
        self.errors: list[str] = []

    def add(self, key: str, ok: bool, detail=None, error: str | None = None):
        ok = bool(ok)
        self.checks[key] = ok
        if detail is not None:
            self.details[key] = detail
        if not ok:
            msg = f"{self.name}:{key}"
            if error:
                msg += f": {error}"
            elif isinstance(detail, dict) and detail.get("error"):
                msg += f": {detail['error']}"
            self.errors.append(msg)
        return ok

    def fail(self, key: str, error: str, detail=None):
        return self.add(key, False, detail if detail is not None else {"error": error}, error=error)

    def result(self) -> dict:
        ok = bool(self.checks) and all(self.checks.values()) and not self.errors
        return {
            "name": self.name,
            "pass": ok,
            "checks": dict(self.checks),
            "details": self.details,
            "errors": list(self.errors),
        }


def _safe(x):
    if isinstance(x, (float, np.floating)):
        xf = float(x)
        return xf if math.isfinite(xf) else str(xf)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _close(a, b, atol=1e-12, rtol=1e-12) -> bool:
    try:
        af, bf = float(a), float(b)
    except Exception:
        return False
    return math.isfinite(af) and math.isfinite(bf) and abs(af - bf) <= atol + rtol * max(abs(af), abs(bf))


def _num_finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _strict_constant(token: str):
    raise ValueError(f"nonfinite JSON constant: {token}")


def _scan_file(rel: str):
    rel = Path(rel).as_posix()
    p = Path(rel) if Path(rel).is_absolute() else V.ROOT / rel
    entry = {
        "path": rel,
        "exists": p.is_file(),
        "sha256": None,
        "bytes": None,
        "raw_nonfinite_count": None,
        "raw_nonfinite_matches": [],
        "parse_constant_rejected": False,
        "parse_ok": False,
        "parse_error": None,
        "all_finite_recursive": False,
        "strict_finite": False,
    }
    if not p.is_file():
        entry["parse_error"] = "missing"
        return entry, None
    try:
        raw_bytes = p.read_bytes()
        entry["bytes"] = len(raw_bytes)
        entry["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8")
    except Exception as exc:
        entry["parse_error"] = f"read/decode error: {type(exc).__name__}: {exc}"
        return entry, None
    matches = _NONFINITE_TOKEN_RE.findall(text)
    entry["raw_nonfinite_count"] = len(matches)
    entry["raw_nonfinite_matches"] = matches[:20]
    try:
        data = json.loads(text, parse_constant=_strict_constant)
        entry["parse_ok"] = True
    except Exception as exc:
        entry["parse_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
        entry["parse_constant_rejected"] = "nonfinite JSON constant" in str(exc)
        data = None
    if entry["parse_ok"]:
        entry["all_finite_recursive"] = bool(V.all_finite_obj(data))
    entry["strict_finite"] = bool(
        entry["exists"]
        and entry["parse_ok"]
        and entry["raw_nonfinite_count"] == 0
        and entry["all_finite_recursive"]
    )
    return entry, data


def _self_finite(obj) -> bool:
    try:
        if not V.all_finite_obj(obj):
            return False
        text = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return _NONFINITE_TOKEN_RE.search(text) is None
    except Exception:
        return False


def _snapshot(paths) -> dict:
    out = {}
    for rel in sorted(set(str(p) for p in paths)):
        p = V.ROOT / rel
        out[rel] = V.sha_file(p) if p.is_file() else None
    return out


def _base_paths(proto: dict) -> list[str]:
    rels = {
        REL_PROTOCOL,
        V.DESIGN_DOC,
        V.PLAN_DOC,
        REL_LINK,
        REL_GRAD,
        REL_G,
        REL_V1_SCORE,
        REL_V1_VALIDATION,
        REL_V1_G,
        REL_V1_ZFM_CELL,
    }
    if isinstance(proto, dict):
        for key in ("v1_frozen", "historical_frozen", "historical_fails"):
            m = proto.get(key)
            if isinstance(m, dict):
                rels.update(str(k) for k in m.keys())
    return sorted(rels)


def _snapshot_diff(before: dict, after: dict) -> dict:
    changed = []
    for rel in sorted(set(before) | set(after)):
        if before.get(rel) != after.get(rel):
            changed.append({"path": rel, "before": _safe(before.get(rel)), "after": _safe(after.get(rel))})
    return {"changed_count": len(changed), "changed": changed[:50]}


def _artifact_scan_summary(scan: dict, data) -> dict:
    doc = data if isinstance(data, dict) else {}
    return {
        "path": scan.get("path"),
        "exists": scan.get("exists"),
        "sha256": scan.get("sha256"),
        "bytes": scan.get("bytes"),
        "parse_ok": scan.get("parse_ok"),
        "parse_constant_rejected": scan.get("parse_constant_rejected"),
        "parse_error": scan.get("parse_error"),
        "raw_nonfinite_count": scan.get("raw_nonfinite_count"),
        "raw_nonfinite_matches": scan.get("raw_nonfinite_matches"),
        "all_finite_recursive": scan.get("all_finite_recursive"),
        "strict_finite": scan.get("strict_finite"),
        "schema": doc.get("schema"),
        "all_finite": doc.get("all_finite"),
        "gate_pass": doc.get("gate_pass"),
        "link_gate_pass": doc.get("link_gate_pass"),
        "grad_gate_pass": doc.get("grad_gate_pass"),
        "synth_gate_pass": doc.get("synth_gate_pass"),
        "zfm_gate_pass": doc.get("zfm_gate_pass"),
        "cov_gate_pass": doc.get("cov_gate_pass"),
        "nb_gate_pass": doc.get("nb_gate_pass"),
        "poisson_gate_pass": doc.get("poisson_gate_pass"),
        "promotion": doc.get("promotion"),
        "scored": doc.get("scored"),
        "real_panel_joint_fit_authorized": doc.get("real_panel_joint_fit_authorized"),
        "real_panel_joint_fit_executed": doc.get("real_panel_joint_fit_executed"),
        "v1_preserved_failed": doc.get("v1_preserved_failed"),
    }


def _header_checks(
    cs: _Checks,
    tag: str,
    data,
    scan: dict,
    expected_schema: str,
    proto: dict,
    pctx: dict,
) -> bool:
    cs.add(
        f"{tag}_scan_strict_finite",
        scan.get("strict_finite") is True,
        {
            "path": scan.get("path"),
            "exists": scan.get("exists"),
            "parse_ok": scan.get("parse_ok"),
            "parse_error": scan.get("parse_error"),
            "raw_nonfinite_count": scan.get("raw_nonfinite_count"),
            "all_finite_recursive": scan.get("all_finite_recursive"),
        },
    )
    if not isinstance(data, dict):
        cs.fail(f"{tag}_artifact_parse_ok", "artifact missing or not a JSON object", {"path": scan.get("path")})
        return False
    cs.add(f"{tag}_schema_ok", data.get("schema") == expected_schema, {"got": data.get("schema"), "expected": expected_schema})
    expected_design = V.sha_file(V.ROOT / V.DESIGN_DOC)
    actual_body = pctx.get("checks", {}).get("protocol_body_sha256")
    actual_proto_file = pctx.get("protocol_file_sha256")
    cs.add(
        f"{tag}_protocol_and_design_sha_ok",
        bool(
            actual_body == proto.get("protocol_sha256")
            and data.get("protocol_sha256") == actual_body
            and data.get("design_sha256") == expected_design
            and expected_design == V.EXPECTED_DESIGN_SHA
            and data.get("protocol_file_sha256") == actual_proto_file
        ),
        {
            "actual_protocol_body_sha256": actual_body,
            "actual_protocol_file_sha256": actual_proto_file,
            "actual_design_sha256": expected_design,
            "artifact_protocol_sha256": data.get("protocol_sha256"),
            "artifact_protocol_file_sha256": data.get("protocol_file_sha256"),
            "artifact_design_sha256": data.get("design_sha256"),
            "error": "protocol/design SHA mismatch",
        },
    )
    cs.add(
        f"{tag}_all_finite_field_and_recursive",
        bool(data.get("all_finite") is True and V.all_finite_obj(data)),
        {"all_finite": data.get("all_finite"), "recursive": bool(V.all_finite_obj(data))},
    )
    fc = data.get("frozen_checks")
    cs.add(
        f"{tag}_frozen_checks_ok",
        bool(
            isinstance(fc, dict)
            and fc.get("all_ok") is True
            and fc.get("v1_preserved") is True
            and fc.get("protocol_sha256") == actual_body
            and fc.get("protocol_file_sha256") == actual_proto_file
            and fc.get("design_sha256") == expected_design
        ),
        {
            "frozen_checks": fc if isinstance(fc, dict) else None,
            "error": "artifact frozen_checks mismatch",
        },
    )
    flags = {
        "real_panel_joint_fit_authorized": data.get("real_panel_joint_fit_authorized"),
        "real_panel_joint_fit_executed": data.get("real_panel_joint_fit_executed"),
        "scored": data.get("scored"),
        "promotion": data.get("promotion"),
        "v1_preserved_failed": data.get("v1_preserved_failed"),
        "same_mice_caveat": data.get("same_mice_caveat"),
        "g_dev_caveat": data.get("g_dev_caveat"),
    }
    flags_ok = bool(
        flags["real_panel_joint_fit_authorized"] is False
        and flags["real_panel_joint_fit_executed"] is False
        and flags["scored"] is False
        and flags["promotion"] == "none"
        and flags["v1_preserved_failed"] is True
        and flags["same_mice_caveat"] == V.SAME_MICE_CAVEAT
        and flags["g_dev_caveat"] == V.G_DEV_CAVEAT
    )
    cs.add(f"{tag}_header_flags_ok", flags_ok, flags if not flags_ok else None, error="artifact header flags mismatch")
    return True


def _walk_named_values(obj, target_keys: set[str], path: str = "") -> list[dict]:
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}/{k}" if path else str(k)
            if k in target_keys and isinstance(v, (bool, int, float, str)):
                hits.append({"path": p, "value": _safe(v)})
            hits.extend(_walk_named_values(v, target_keys, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_walk_named_values(v, target_keys, f"{path}[{i}]"))
    return hits


def _assess_constants(proto: dict) -> dict:
    cs = _Checks("CONSTANTS")
    constants = proto.get("constants") if isinstance(proto, dict) else None
    if not isinstance(constants, dict):
        cs.fail("constants_present", "protocol constants missing")
        return cs.result()
    expected = {
        "animals": list(A.ANIMALS),
        "probes": list(A.PROBES),
        "n_obs": int(A.N_OBS),
        "k_dim": int(A.K_DIM),
        "dt": float(A.DT),
        "t_fit": int(A.T_FIT),
        "total_bins": int(A.TOTAL_BINS),
        "exp_linear_smooth_width": V.EXP_LINEAR_SMOOTH_WIDTH,
        "v2_link_smooth_width_module": V.EXP_LINEAR_SMOOTH_WIDTH,
        "mode_tight_grad_tol": V.MODE_TIGHT_GRAD_TOL,
        "mode_tight_step_tol": V.MODE_TIGHT_STEP_TOL,
        "mode_tight_max_iter": V.MODE_TIGHT_MAX_ITER,
        "mode_accept_max_grad": V.MODE_ACCEPT_MAX_GRAD,
        "fd_eps_schedule": list(V.FD_EPS_SCHEDULE),
        "fd_obj_diff_floor": V.FD_OBJ_DIFF_FLOOR,
        "fd_atol": V.FD_ATOL,
        "fd_rtol": V.FD_RTOL,
        "fd_sens_coords": list(V.FD_SENS_COORDS),
        "fd_sens_eps": list(V.FD_SENS_EPS),
        "torch_atol": V.TORCH_ATOL,
        "torch_rtol": V.TORCH_RTOL,
        "torch_mode_grad_max": V.TORCH_MODE_GRAD_MAX,
        "torch_h_abs_tol": V.TORCH_H_ABS_TOL,
        "torch_logdet_rel_tol": V.TORCH_LOGDET_REL_TOL,
        "torch_synth_seed": V.TORCH_SYNTH_SEED,
        "torch_synth_t": V.TORCH_SYNTH_T,
        "torch_synth_m": V.TORCH_SYNTH_M,
        "torch_synth_d": V.TORCH_SYNTH_D,
        "link_consistency_abs_tol": V.LINK_CONSISTENCY_ABS_TOL,
        "link_consistency_rel_tol": V.LINK_CONSISTENCY_REL_TOL,
        "link_origins": list(V.LINK_ORIGINS),
        "link_horizons": list(V.LINK_HORIZONS),
        "link_c1_fit_order": V.LINK_C1_FIT_ORDER,
        "link_c1_eval_order": V.LINK_C1_EVAL_ORDER,
        "cov_gh_order": V.COV_GH_ORDER,
        "cov_gh_ref_order": V.COV_GH_REF_ORDER,
        "cov_mc_n": V.COV_MC_N,
        "cov_mc_seed": V.COV_MC_SEED,
        "cov_h": V.COV_H,
        "cov_sym_tol": V.COV_SYM_TOL,
        "cov_psd_tol": V.COV_PSD_TOL,
        "cov_noise_mask_tol": V.COV_NOISE_MASK_TOL,
        "cov_diag_var_rtol": V.COV_DIAG_VAR_RTOL,
        "cov_gh_rel_frob_tol": V.COV_GH_REL_FROB_TOL,
        "cov_gh_mean_tol": V.COV_GH_MEAN_TOL,
        "cov_mc_full_rel_frob_tol": V.COV_MC_FULL_REL_FROB_TOL,
        "cov_mc_cum_rel_frob_tol": V.COV_MC_CUM_REL_FROB_TOL,
        "cov_mc_mean_norm_tol": V.COV_MC_MEAN_NORM_TOL,
    }
    cs.add("constant_keys_exact", set(constants.keys()) == set(expected.keys()), {
        "missing": sorted(set(expected) - set(constants)),
        "extra": sorted(set(constants) - set(expected)),
        "error": "protocol constants key set changed",
    })
    mismatches = []
    for k in sorted(expected):
        if constants.get(k) != expected[k]:
            mismatches.append({"key": k, "expected": _safe(expected[k]), "actual": _safe(constants.get(k))})
    cs.add("constant_values_exact", len(mismatches) == 0, {"n_mismatches": len(mismatches), "mismatches": mismatches}, error="protocol constants values changed")
    cs.add("constants_all_finite_bool", bool(V.all_finite_obj(constants) and isinstance(proto.get("constants"), dict)), None)
    return cs.result()


def _assess_protocol(proto: dict, pctx: dict, scan: dict) -> dict:
    cs = _Checks("PROTOCOL")
    if not isinstance(proto, dict):
        cs.fail("protocol_present", "protocol missing or not a dict")
        return cs.result()
    cs.add("protocol_scan_strict_finite", scan.get("strict_finite") is True, {"scan": scan})
    pctx_checks = pctx.get("checks", {}) if isinstance(pctx, dict) else {}
    cs.add("protocol_context_all_ok", pctx_checks.get("all_ok") is True, {"checks": pctx_checks}, error="protocol context failed")
    cs.add("protocol_body_sha_ok", proto.get("protocol_sha256") == pctx_checks.get("protocol_body_sha256"), {
        "protocol_sha256": proto.get("protocol_sha256"),
        "actual": pctx_checks.get("protocol_body_sha256"),
    }, error="protocol canonical body SHA mismatch")
    design_actual = V.sha_file(V.ROOT / V.DESIGN_DOC)
    plan_actual = V.sha_file(V.ROOT / V.PLAN_DOC)
    cs.add("protocol_schema_ok", proto.get("schema") == V.SCHEMA_PROTOCOL, {"got": proto.get("schema")})
    cs.add("protocol_design_sha_ok", bool(design_actual == V.EXPECTED_DESIGN_SHA and proto.get("design_sha256") == design_actual), {
        "design_actual": design_actual,
        "design_in_protocol": proto.get("design_sha256"),
        "expected": V.EXPECTED_DESIGN_SHA,
    }, error="design SHA mismatch")
    cs.add("protocol_plan_sha_ok", bool(plan_actual == V.EXPECTED_PLAN_SHA and proto.get("plan_sha256") == plan_actual), {
        "plan_actual": plan_actual,
        "plan_in_protocol": proto.get("plan_sha256"),
        "expected": V.EXPECTED_PLAN_SHA,
    }, error="plan SHA mismatch")
    expected_outputs = {
        "protocol_path": REL_PROTOCOL,
        "link_path": REL_LINK,
        "grad_path": REL_GRAD,
        "g_path": REL_G,
        "score_path": REL_SCORE,
        "validation_path": REL_VALIDATION,
    }
    cs.add("protocol_outputs_ok", proto.get("outputs") == expected_outputs, {"got": proto.get("outputs"), "expected": expected_outputs})
    cs.add("protocol_gate_order_ok", proto.get("gate_order") == GATE_ORDER, {"got": proto.get("gate_order"), "expected": GATE_ORDER})
    cs.add(
        "protocol_no_p1_p2_flags_ok",
        bool(proto.get("p1_authorized") is False and proto.get("p2_authorized") is False and proto.get("p1_p2_executed") is False),
        {"p1_authorized": proto.get("p1_authorized"), "p2_authorized": proto.get("p2_authorized"), "p1_p2_executed": proto.get("p1_p2_executed")},
    )
    cs.add(
        "protocol_no_real_panel_joint_fit_flags_ok",
        bool(proto.get("real_panel_joint_fit_authorized") is False and proto.get("real_panel_joint_fit_executed") is False),
        {"real_panel_joint_fit_authorized": proto.get("real_panel_joint_fit_authorized"), "real_panel_joint_fit_executed": proto.get("real_panel_joint_fit_executed")},
    )
    cs.add(
        "protocol_no_promotion_flags_ok",
        bool(proto.get("scored") is False and proto.get("promotion") == "none"),
        {"scored": proto.get("scored"), "promotion": proto.get("promotion")},
    )
    cs.add("protocol_all_finite_ok", bool(proto.get("all_finite") is True and V.all_finite_obj(proto)), {"all_finite": proto.get("all_finite")})
    cs.add("protocol_baseline_commit_ok", proto.get("baseline_commit") == BASELINE_COMMIT, {"got": proto.get("baseline_commit")})
    cs.add("protocol_status_text_ok", proto.get("status_text") == V.STATUS_TEXT, {"got": proto.get("status_text")})
    cs.add("protocol_caveats_ok", bool(proto.get("same_mice_caveat") == V.SAME_MICE_CAVEAT and proto.get("g_dev_caveat") == V.G_DEV_CAVEAT), None)
    fc = proto.get("frozen_checks") if isinstance(proto.get("frozen_checks"), dict) else {}
    core_sha = V.sha_file(V.ROOT / "experiments/magi_hg_round/etgi_v2_common.py")
    v1_frozen = proto.get("v1_frozen") if isinstance(proto.get("v1_frozen"), dict) else {}
    core_map = fc.get("etgi_v1_core_code_sha256") if isinstance(fc.get("etgi_v1_core_code_sha256"), dict) else {}
    core_ok = bool(core_map) and all(v1_frozen.get(k) == v for k, v in core_map.items())
    frozen_ok = bool(
        fc.get("all_ok") is True
        and fc.get("design_sha_ok") is True
        and fc.get("plan_sha_ok") is True
        and fc.get("design_sha256") == V.EXPECTED_DESIGN_SHA
        and fc.get("plan_sha256") == V.EXPECTED_PLAN_SHA
        and fc.get("historical_all_ok") is True
        and fc.get("historical_count") == 19
        and fc.get("historical_fails_ok") is True
        and fc.get("historical_fails_checked") == 11
        and fc.get("v1_frozen_all_ok") is True
        and fc.get("v1_frozen_count") == 30
        and fc.get("v1_score_fail_preserved") is True
        and fc.get("bridge_frozen_all_ok") is True
        and fc.get("bridge_protocol_all_ok") is True
        and fc.get("bridge_readonly_all_ok") is True
        and fc.get("etgi_v2_common_sha256") == core_sha
        and core_ok
    )
    cs.add("protocol_frozen_checks_ok", frozen_ok, {"frozen_checks": fc, "v2_common_sha256_actual": core_sha, "v1_core_map_ok": core_ok}, error="protocol frozen_checks mismatch")
    comp = proto.get("compliance") if isinstance(proto.get("compliance"), dict) else {}
    req_comp = (
        "historical_unchanged",
        "new_v2_files_only",
        "no_p1_p2",
        "no_promotion_this_round",
        "no_real_panel_joint_fit",
        "no_silent_clip_reinterpretation",
        "no_silent_hessian_jitter",
        "no_threshold_change_after_final_results",
        "v1_unchanged",
    )
    cs.add("protocol_compliance_ok", all(comp.get(k) is True for k in req_comp), {"compliance": comp, "required": list(req_comp)})
    v1sc = proto.get("v1_score_checks") if isinstance(proto.get("v1_score_checks"), dict) else {}
    cs.add(
        "protocol_v1_score_checks_ok",
        bool(
            v1sc.get("all_ok") is True
            and v1sc.get("all_gates_true_false") is True
            and v1sc.get("gate_pass_false") is True
            and v1sc.get("gates_match_frozen") is True
            and v1sc.get("v1_gates") == V1_SCORE_GATES
            and v1sc.get("v1_status_text") == V1_STATUS_TEXT
        ),
        {"v1_score_checks": v1sc},
    )
    cs.add(
        "protocol_bridge_checks_ok",
        bool(
            isinstance(proto.get("bridge_protocol_checks"), dict)
            and proto["bridge_protocol_checks"].get("all_ok") is True
            and proto["bridge_protocol_checks"].get("protocol_sha_ok") is True
            and proto["bridge_protocol_checks"].get("readonly_all_ok") is True
            and proto["bridge_protocol_checks"].get("frozen_all_ok") is True
        ),
        {"bridge_protocol_checks": proto.get("bridge_protocol_checks")},
    )
    return cs.result()


def _load_json_safe(rel: str):
    try:
        return V.load_json(V.ROOT / rel), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _assess_v1(proto: dict, snap_before: dict) -> dict:
    cs = _Checks("V1-PRESERVE")
    v1_frozen = proto.get("v1_frozen") if isinstance(proto.get("v1_frozen"), dict) else {}
    hist_frozen = proto.get("historical_frozen") if isinstance(proto.get("historical_frozen"), dict) else {}
    hist_fails = proto.get("historical_fails") if isinstance(proto.get("historical_fails"), dict) else {}

    def check_map(label: str, expected: dict, expected_count: int):
        mismatches = []
        missing = []
        actual = {}
        for rel in sorted(expected):
            got = snap_before.get(rel)
            actual[rel] = got
            if got is None:
                missing.append(rel)
            if got != expected[rel]:
                mismatches.append({"path": rel, "expected": expected[rel], "actual": got})
        ok = len(expected) == expected_count and not mismatches and not missing
        cs.add(
            f"{label}_shas_unchanged",
            ok,
            {"count": len(expected), "expected_count": expected_count, "n_missing": len(missing), "n_mismatches": len(mismatches), "mismatches": mismatches[:20]},
            error=f"{label} SHA mismatch or missing file",
        )
        return actual

    v1_actual = check_map("v1_frozen", v1_frozen, 30)
    hist_actual = check_map("historical_frozen", hist_frozen, 19)

    fail_values = {}
    fail_bad = []
    for rel in sorted(hist_fails):
        gates = hist_fails.get(rel)
        doc, err = _load_json_safe(rel)
        if err is not None or not isinstance(doc, dict):
            fail_bad.append({"path": rel, "error": err or "not dict"})
            fail_values[rel] = None
            continue
        top = doc.get("gates")
        vals = {}
        for gate in gates if isinstance(gates, list) else []:
            val = top.get(gate) if isinstance(top, dict) else None
            vals[gate] = _safe(val)
            if val is not False:
                fail_bad.append({"path": rel, "gate": gate, "value": _safe(val)})
        fail_values[rel] = vals
    fail_ok = bool(hist_fails) and len(hist_fails) == 11 and not fail_bad
    cs.add("historical_fails_preserved", fail_ok, {
        "count": len(hist_fails),
        "expected_count": 11,
        "values": fail_values,
        "failures": fail_bad[:20],
    }, error="historical FAIL gate not preserved or missing")
    stored_fail = proto.get("historical_fails_verified")
    cs.add("historical_fails_verified_consistent", isinstance(stored_fail, dict) and stored_fail == fail_values, {
        "stored_equals_actual": isinstance(stored_fail, dict) and stored_fail == fail_values,
    })

    # v1 score
    v1_score, v1_score_err = _load_json_safe(REL_V1_SCORE)
    if isinstance(v1_score, dict):
        cs.add("v1_score_schema_ok", v1_score.get("schema") == "magi_hg.etgi_v1.score.v1", {"schema": v1_score.get("schema")})
        cs.add("v1_score_gates_exact", v1_score.get("gates") == V1_SCORE_GATES, {"gates": v1_score.get("gates")})
        cs.add("v1_score_stage_gates_exact", v1_score.get("stage_gates") == V1_SCORE_GATES, {"stage_gates": v1_score.get("stage_gates")})
        cs.add(
            "v1_score_fail_flags_ok",
            bool(v1_score.get("gate_pass") is False and v1_score.get("all_gates_true") is False),
            {"gate_pass": v1_score.get("gate_pass"), "all_gates_true": v1_score.get("all_gates_true")},
        )
        cs.add("v1_score_status_text_ok", v1_score.get("status_text") == V1_STATUS_TEXT, {"status_text": v1_score.get("status_text")})
        cs.add("v1_score_baseline_commit_ok", v1_score.get("baseline_commit") == BASELINE_COMMIT, {"baseline_commit": v1_score.get("baseline_commit")})
        cs.add(
            "v1_score_no_promotion_flags_ok",
            bool(
                v1_score.get("promotion") == "none"
                and v1_score.get("scored") is False
                and v1_score.get("real_panel_joint_fit_authorized") is False
                and v1_score.get("real_panel_joint_fit_executed") is False
            ),
            {
                "promotion": v1_score.get("promotion"),
                "scored": v1_score.get("scored"),
                "real_panel_joint_fit_authorized": v1_score.get("real_panel_joint_fit_authorized"),
                "real_panel_joint_fit_executed": v1_score.get("real_panel_joint_fit_executed"),
            },
        )
        cs.add("v1_score_all_finite_ok", bool(v1_score.get("all_finite") is True and V.all_finite_obj(v1_score)), {"all_finite": v1_score.get("all_finite")})
    else:
        cs.fail("v1_score_parse_ok", f"v1 score parse error: {v1_score_err}")

    # v1 validation
    v1_val, v1_val_err = _load_json_safe(REL_V1_VALIDATION)
    if isinstance(v1_val, dict):
        cs.add("v1_validation_schema_ok", v1_val.get("schema") == "magi_hg.etgi_v1.validation.v1", {"schema": v1_val.get("schema")})
        cs.add(
            "v1_validation_content_ok",
            bool(v1_val.get("all_checks_pass") is True and v1_val.get("errors") == []),
            {"all_checks_pass": v1_val.get("all_checks_pass"), "errors": v1_val.get("errors")},
        )
        cs.add("v1_validation_all_finite_ok", bool(v1_val.get("all_finite") is True and V.all_finite_obj(v1_val)), {"all_finite": v1_val.get("all_finite")})
        cs.add(
            "v1_validation_no_promotion_flags_ok",
            bool(v1_val.get("promotion") == "none" and v1_val.get("scored") is False and v1_val.get("real_panel_joint_fit_authorized") is False and v1_val.get("real_panel_joint_fit_executed") is False),
            {"promotion": v1_val.get("promotion"), "scored": v1_val.get("scored")},
        )
    else:
        cs.fail("v1_validation_parse_ok", f"v1 validation parse error: {v1_val_err}")

    # v1 G
    v1_g, v1_g_err = _load_json_safe(REL_V1_G)
    if isinstance(v1_g, dict):
        blocked_expected = {"all_ok": False, "blocked_by_f_gate": True}
        cs.add("v1_g_schema_ok", v1_g.get("schema") == "magi_hg.etgi_v1.g_eval.v1", {"schema": v1_g.get("schema")})
        cs.add(
            "v1_g_still_blocked_ok",
            bool(
                v1_g.get("blocked_by_f_gate") is True
                and v1_g.get("blocked_by") == ["F"]
                and v1_g.get("blocked_reasons") == ["f_gate_not_passed"]
                and v1_g.get("gates") == blocked_expected
                and isinstance(v1_g.get("g_gate"), dict)
                and v1_g["g_gate"].get("pass") is False
                and v1_g["g_gate"].get("blocked_by_f_gate") is True
                and v1_g["g_gate"].get("gates") == blocked_expected
                and v1_g["g_gate"].get("blocked_by") == ["F"]
            ),
            {
                "blocked_by_f_gate": v1_g.get("blocked_by_f_gate"),
                "blocked_by": v1_g.get("blocked_by"),
                "blocked_reasons": v1_g.get("blocked_reasons"),
                "gates": v1_g.get("gates"),
                "g_gate": v1_g.get("g_gate"),
            },
        )
        cs.add(
            "v1_g_promotion_flags_ok",
            bool(
                v1_g.get("promotion") == "none"
                and v1_g.get("scored") is False
                and v1_g.get("promotion_gate") == {"passed": False, "promotion": "none", "scored": False}
                and v1_g.get("real_panel_joint_fit_authorized") is False
                and v1_g.get("real_panel_joint_fit_executed") is False
            ),
            {
                "promotion": v1_g.get("promotion"),
                "scored": v1_g.get("scored"),
                "promotion_gate": v1_g.get("promotion_gate"),
            },
        )
        cs.add("v1_g_all_finite_ok", bool(v1_g.get("all_finite") is True and V.all_finite_obj(v1_g)), {"all_finite": v1_g.get("all_finite")})
    else:
        cs.fail("v1_g_parse_ok", f"v1 G parse error: {v1_g_err}")

    # v1 ZFM saved failure
    zfm_cell, zfm_err = _load_json_safe(REL_V1_ZFM_CELL)
    zfm_details = {}
    if isinstance(zfm_cell, dict):
        selected = ((zfm_cell.get("models") or {}).get("selected") if isinstance(zfm_cell.get("models"), dict) else None) or {}
        params = selected.get("params") if isinstance(selected.get("params"), dict) else {}
        actual = {
            "fit_ok": selected.get("fit_ok"),
            "optimizer_status": selected.get("optimizer_status"),
            "optimizer_reason": selected.get("optimizer_reason"),
            "optimizer_message": selected.get("optimizer_message"),
            "optimizer_nit": selected.get("optimizer_nit"),
            "optimizer_nfev": selected.get("optimizer_nfev"),
            "objective": selected.get("objective"),
            "projected_grad_inf": selected.get("projected_grad_inf"),
            "tau_param": params.get("tau"),
            "tau_top": selected.get("tau"),
        }
        zfm_details = actual
        exact = all(actual[k] == V1_ZFM_EXPECTED[k] for k in V1_ZFM_EXPECTED)
        cs.add("v1_zfm_sha_ok", snap_before.get(REL_V1_ZFM_CELL) == V1_ZFM_CELL_SHA, {
            "actual": snap_before.get(REL_V1_ZFM_CELL),
            "expected": V1_ZFM_CELL_SHA,
        }, error="v1 ZFM cell SHA mismatch")
        cs.add("v1_zfm_saved_failure_preserved", exact, {"actual": actual, "expected": V1_ZFM_EXPECTED}, error="v1 ZFM saved failure changed")
        cs.add("v1_zfm_all_finite_ok", bool(V.all_finite_obj(zfm_cell)), None)
    else:
        cs.fail("v1_zfm_parse_ok", f"v1 ZFM cell parse error: {zfm_err}")

    # v1 C2 cell directory exactly the frozen cell files
    cell_dir = V.ROOT / "results/magi_hg/etgi_v1_c2_cells"
    expected_cells = sorted(p for p in v1_frozen if p.startswith("results/magi_hg/etgi_v1_c2_cells/"))
    actual_cells = sorted(
        p.relative_to(V.ROOT).as_posix() for p in cell_dir.iterdir() if p.is_file()
    ) if cell_dir.is_dir() else []
    cs.add(
        "v1_c2_dir_exact",
        actual_cells == expected_cells,
        {"expected": expected_cells, "actual": actual_cells, "missing": sorted(set(expected_cells) - set(actual_cells)), "extra": sorted(set(actual_cells) - set(expected_cells))},
        error="v1 C2 cell directory file set changed",
    )

    # v1 thresholds in protocol
    th = proto.get("v1_frozen_thresholds") if isinstance(proto.get("v1_frozen_thresholds"), dict) else {}
    th_mismatches = []
    for k, val in sorted(th.items()):
        if k.startswith("v1_") or not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        if not hasattr(A, k):
            th_mismatches.append({"key": k, "error": "missing v1 constant attribute"})
        elif getattr(A, k) != val:
            th_mismatches.append({"key": k, "expected": _safe(getattr(A, k)), "actual": _safe(val)})
    required_th = (
        "C2_FIT_MAXITER", "C2_KKT_TOL", "C2_FIT_GTOL", "C_FIT_MAXITER",
        "D_KKT_TOL", "E_KKT_TOL", "F_KKT_TOL", "D_FD_TOL", "D_LBFGS_MAXITER",
    )
    missing_th = [k for k in required_th if k not in th]
    th_meta_ok = bool(
        th.get("v1_gates") == V1_SCORE_GATES
        and th.get("v1_gate_pass") is False
        and th.get("v1_all_gates_true") is False
        and th.get("v1_status_text") == V1_STATUS_TEXT
        and th.get("v1_same_mice_caveat") == A.SAME_MICE_CAVEAT
        and th.get("v1_g_dev_caveat") == A.G_DEV_CAVEAT
        and th.get("v1_baseline_commit") == BASELINE_COMMIT
    )
    cs.add(
        "v1_thresholds_frozen_ok",
        bool(not th_mismatches and not missing_th and th_meta_ok),
        {"n_thresholds": len(th), "mismatches": th_mismatches, "missing_required": missing_th, "meta_ok": th_meta_ok},
        error="v1 frozen thresholds or metadata changed",
    )

    cs.add("v1_caveats_preserved_ok", bool(proto.get("same_mice_caveat") == A.SAME_MICE_CAVEAT and proto.get("g_dev_caveat") == A.G_DEV_CAVEAT and V.SAME_MICE_CAVEAT == A.SAME_MICE_CAVEAT and V.G_DEV_CAVEAT == A.G_DEV_CAVEAT), None)

    summary = {
        "v1_frozen": {"count": len(v1_frozen), "actual_sha256": v1_actual},
        "historical_frozen": {"count": len(hist_frozen), "actual_sha256": hist_actual},
        "historical_fails": {"count": len(hist_fails), "values": fail_values},
        "v1_score": {
            "path": REL_V1_SCORE,
            "sha256": snap_before.get(REL_V1_SCORE),
            "schema": v1_score.get("schema") if isinstance(v1_score, dict) else None,
            "gates": v1_score.get("gates") if isinstance(v1_score, dict) else None,
            "stage_gates": v1_score.get("stage_gates") if isinstance(v1_score, dict) else None,
            "gate_pass": v1_score.get("gate_pass") if isinstance(v1_score, dict) else None,
            "all_gates_true": v1_score.get("all_gates_true") if isinstance(v1_score, dict) else None,
            "status_text": v1_score.get("status_text") if isinstance(v1_score, dict) else None,
            "all_finite": v1_score.get("all_finite") if isinstance(v1_score, dict) else None,
        },
        "v1_validation": {
            "path": REL_V1_VALIDATION,
            "sha256": snap_before.get(REL_V1_VALIDATION),
            "schema": v1_val.get("schema") if isinstance(v1_val, dict) else None,
            "all_checks_pass": v1_val.get("all_checks_pass") if isinstance(v1_val, dict) else None,
            "errors": v1_val.get("errors") if isinstance(v1_val, dict) else None,
            "all_finite": v1_val.get("all_finite") if isinstance(v1_val, dict) else None,
        },
        "v1_g": {
            "path": REL_V1_G,
            "sha256": snap_before.get(REL_V1_G),
            "schema": v1_g.get("schema") if isinstance(v1_g, dict) else None,
            "blocked_by_f_gate": v1_g.get("blocked_by_f_gate") if isinstance(v1_g, dict) else None,
            "blocked_by": v1_g.get("blocked_by") if isinstance(v1_g, dict) else None,
            "blocked_reasons": v1_g.get("blocked_reasons") if isinstance(v1_g, dict) else None,
            "gates": v1_g.get("gates") if isinstance(v1_g, dict) else None,
            "g_gate": v1_g.get("g_gate") if isinstance(v1_g, dict) else None,
            "promotion": v1_g.get("promotion") if isinstance(v1_g, dict) else None,
            "scored": v1_g.get("scored") if isinstance(v1_g, dict) else None,
            "still_blocked": bool(isinstance(v1_g, dict) and v1_g.get("blocked_by_f_gate") is True and not ((v1_g.get("g_gate") or {}).get("pass") is True)),
            "all_finite": v1_g.get("all_finite") if isinstance(v1_g, dict) else None,
        },
        "v1_zfm_cell": {"path": REL_V1_ZFM_CELL, "sha256": snap_before.get(REL_V1_ZFM_CELL), "selected": zfm_details},
        "v1_thresholds": {"count": len(th), "mismatches": th_mismatches, "meta_ok": th_meta_ok},
        "v1_c2_dir": {"expected": expected_cells, "actual": actual_cells},
    }
    res = cs.result()
    res["summary"] = summary
    return res


def _check_torch(cs: _Checks, prefix: str, torch_obj, gate, n_raw: int, label: str) -> None:
    if not isinstance(torch_obj, dict) or not isinstance(gate, dict):
        cs.fail(f"{prefix}_present", "torch record or torch gate missing")
        return
    expected_checks = {
        "available", "f_diff_finite", "g_z_max_ok", "gradient_arrays_finite",
        "gradient_shapes_ok", "hessian_abs_diff_ok", "logdet_rel_diff_ok",
        "per_coordinate_all_finite", "per_coordinate_all_ok", "per_coordinate_complete",
        "status_ok", "summary_finite",
    }
    gchecks = gate.get("checks") if isinstance(gate.get("checks"), dict) else {}
    cs.add(
        f"{prefix}_gate_checks_ok",
        bool(set(gchecks) == expected_checks and all(v is True for v in gchecks.values())),
        {"checks": gchecks, "missing": sorted(expected_checks - set(gchecks)), "extra": sorted(set(gchecks) - expected_checks)},
        error="torch gate checks mismatch",
    )
    cs.add(
        f"{prefix}_gate_status_ok",
        bool(
            gate.get("status") == "ok"
            and gate.get("pass") is True
            and gate.get("available") is True
            and gate.get("error") is None
            and gate.get("label") == label
            and gate.get("n_per_coordinate") == n_raw
            and gate.get("n_raw") == n_raw
            and gate.get("f_finite") is True
        ),
        {
            "status": gate.get("status"), "pass": gate.get("pass"), "available": gate.get("available"),
            "error": gate.get("error"), "label": gate.get("label"),
            "n_per_coordinate": gate.get("n_per_coordinate"), "n_raw": gate.get("n_raw"),
        },
    )
    expected_thresholds = {
        "atol": V.TORCH_ATOL,
        "rtol": V.TORCH_RTOL,
        "g_z_max": V.TORCH_MODE_GRAD_MAX,
        "hessian_abs": V.TORCH_H_ABS_TOL,
        "logdet_rel": V.TORCH_LOGDET_REL_TOL,
    }
    cs.add(f"{prefix}_thresholds_ok", gate.get("thresholds") == expected_thresholds, {"thresholds": gate.get("thresholds"), "expected": expected_thresholds})
    cs.add(
        f"{prefix}_raw_status_ok",
        bool(
            torch_obj.get("status") == "ok"
            and torch_obj.get("available") is True
            and torch_obj.get("error") is None
            and torch_obj.get("dtype") == "float64"
            and V.all_finite_obj(torch_obj)
        ),
        {"status": torch_obj.get("status"), "available": torch_obj.get("available"), "error": torch_obj.get("error"), "dtype": torch_obj.get("dtype")},
    )
    metrics = ("f_abs_diff", "g_z_max", "Hdiag_max_abs_diff", "off_max_abs_diff", "logdet_rel_diff", "grad_abs_diff_max")
    metric_fields_ok = all(k in torch_obj and k in gate and _close(torch_obj.get(k), gate.get(k), atol=1e-14, rtol=1e-12) for k in metrics)
    cs.add(f"{prefix}_gate_metrics_match_raw", metric_fields_ok, {
        "raw": {k: _safe(torch_obj.get(k)) for k in metrics},
        "gate": {k: _safe(gate.get(k)) for k in metrics},
    }, error="torch gate metrics differ from raw torch metrics")
    f_ok = False
    hess_max_ok = False
    try:
        f_v1 = float(torch_obj.get("f_v1"))
        f_torch = float(torch_obj.get("f_torch"))
        f_abs = float(torch_obj.get("f_abs_diff"))
        f_ok = bool(
            _close(f_abs, abs(f_torch - f_v1), atol=1e-12, rtol=1e-10)
            and f_abs <= V.TORCH_ATOL + V.TORCH_RTOL * max(abs(f_v1), abs(f_torch))
        )
        hdiag = float(torch_obj.get("Hdiag_max_abs_diff"))
        off = float(torch_obj.get("off_max_abs_diff"))
        hess_abs = float(gate.get("hessian_max_abs_diff"))
        hess_max_ok = bool(abs(hess_abs - max(hdiag, off)) <= 1e-12 + 1e-10 * max(hess_abs, hdiag, off))
    except Exception:
        f_ok = False
        hess_max_ok = False
    cs.add(f"{prefix}_summary_metric_bounds_ok", bool(f_ok and hess_max_ok), {
        "f_abs_diff": _safe(torch_obj.get("f_abs_diff")),
        "f_bound": _safe(V.TORCH_ATOL + V.TORCH_RTOL * max(abs(float(torch_obj.get("f_v1", 0.0))), abs(float(torch_obj.get("f_torch", 0.0))))),
        "hessian_max_abs_diff": _safe(gate.get("hessian_max_abs_diff")),
        "hdiag": _safe(torch_obj.get("Hdiag_max_abs_diff")),
        "off": _safe(torch_obj.get("off_max_abs_diff")),
        "f_ok": f_ok,
        "hessian_max_ok": hess_max_ok,
    }, error="torch summary metric bound failed")
    cs.add(
        f"{prefix}_summary_metric_thresholds_ok",
        bool(
            float(torch_obj.get("g_z_max")) <= V.TORCH_MODE_GRAD_MAX
            and float(torch_obj.get("Hdiag_max_abs_diff")) <= V.TORCH_H_ABS_TOL
            and float(torch_obj.get("off_max_abs_diff")) <= V.TORCH_H_ABS_TOL
            and float(torch_obj.get("logdet_rel_diff")) <= V.TORCH_LOGDET_REL_TOL
            and gate.get("g_z_max_ok") is True
            and gate.get("hessian_abs_diff_ok") is True
            and gate.get("logdet_rel_diff_ok") is True
        ),
        {
            "g_z_max": _safe(torch_obj.get("g_z_max")),
            "Hdiag_max_abs_diff": _safe(torch_obj.get("Hdiag_max_abs_diff")),
            "off_max_abs_diff": _safe(torch_obj.get("off_max_abs_diff")),
            "logdet_rel_diff": _safe(torch_obj.get("logdet_rel_diff")),
        },
    )
    pcs = torch_obj.get("per_coordinate")
    pbad = []
    max_abs = -1.0
    seen = []
    if isinstance(pcs, list) and len(pcs) == n_raw:
        for i, rec in enumerate(pcs):
            if not isinstance(rec, dict):
                pbad.append({"index": i, "error": "not dict"})
                continue
            seen.append(rec.get("index"))
            try:
                g_v1 = float(rec.get("g_v1"))
                g_t = float(rec.get("g_torch"))
                ad = float(rec.get("abs_diff"))
                tol = float(rec.get("tol"))
                rd = float(rec.get("rel_diff"))
                tol_expected = V.TORCH_ATOL + V.TORCH_RTOL * abs(g_v1)
                ok = bool(
                    rec.get("ok") is True
                    and rec.get("index") == i
                    and V.all_finite_obj(rec)
                    and _close(ad, abs(g_t - g_v1), atol=1e-12, rtol=1e-9)
                    and _close(tol, tol_expected, atol=1e-12, rtol=1e-12)
                    and ad <= tol * (1.0 + 1e-12) + 1e-15
                    and rd >= 0.0
                )
                max_abs = max(max_abs, ad)
            except Exception as exc:
                ok = False
                pbad.append({"index": i, "error": f"{type(exc).__name__}: {exc}"})
                continue
            if not ok:
                pbad.append({"index": i, "ok": rec.get("ok"), "abs_diff": _safe(rec.get("abs_diff")), "tol": _safe(rec.get("tol"))})
        if sorted(x for x in seen if isinstance(x, int)) != list(range(n_raw)):
            pbad.append({"error": "per_coordinate indices not complete", "n_seen": len(seen)})
    else:
        pbad.append({"error": "per_coordinate not a list of expected length", "n": len(pcs) if isinstance(pcs, list) else None})
    cs.add(f"{prefix}_per_coordinate_all_ok", len(pbad) == 0, {
        "n": len(pcs) if isinstance(pcs, list) else None,
        "n_expected": n_raw,
        "n_bad": len(pbad),
        "bad": pbad[:20],
        "max_abs_diff_recomputed": _safe(max_abs),
    }, error="torch per-coordinate validation failed")
    cs.add(
        f"{prefix}_per_coordinate_max_matches",
        bool(max_abs >= 0.0 and _close(max_abs, torch_obj.get("grad_abs_diff_max"), atol=1e-14, rtol=1e-10)),
        {"max_abs": _safe(max_abs), "grad_abs_diff_max": _safe(torch_obj.get("grad_abs_diff_max"))},
    )


def _check_hessian(cs: _Checks, prefix: str, h: dict) -> None:
    if not isinstance(h, dict):
        cs.fail(f"{prefix}_present", "hessian object missing")
        return
    cs.add(f"{prefix}_flags_ok", bool(h.get("finite") is True and h.get("positive_definite") is True and V.all_finite_obj(h)), {
        "finite": h.get("finite"), "positive_definite": h.get("positive_definite"),
    })
    dense = h.get("dense") if isinstance(h.get("dense"), dict) else {}
    cs.add(
        f"{prefix}_dense_status_ok",
        bool(
            dense.get("finite") is True
            and dense.get("positive_definite") is True
            and dense.get("status") == "ok"
            and dense.get("error") is None
            and isinstance(dense.get("dense_size"), int)
            and dense.get("dense_size") > 0
        ),
        {"status": dense.get("status"), "error": dense.get("error"), "dense_size": dense.get("dense_size")},
    )
    dense_ok = False
    try:
        size = int(dense.get("dense_size"))
        eigs = np.asarray(dense.get("eigenvalues"), dtype=float)
        sym = float(dense.get("symmetry_max_abs_diff"))
        min_eig = float(dense.get("min_eig"))
        max_eig = float(dense.get("max_eig"))
        cond = float(dense.get("condition_number"))
        dense_ok = bool(
            eigs.shape == (size,)
            and np.isfinite(eigs).all()
            and _close(min_eig, float(eigs.min()), atol=1e-10, rtol=1e-10)
            and _close(max_eig, float(eigs.max()), atol=1e-10, rtol=1e-10)
            and min_eig > 0.0
            and max_eig > 0.0
            and math.isfinite(sym)
            and sym <= V.COV_SYM_TOL
            and math.isfinite(cond)
            and cond > 0.0
            and _close(cond, max_eig / min_eig, atol=1e-8, rtol=1e-8)
        )
    except Exception as exc:
        dense_ok = False
        cs.details[f"{prefix}_dense_status_ok"]["eigen_error"] = f"{type(exc).__name__}: {exc}"
    cs.add(
        f"{prefix}_dense_spectrum_ok",
        dense_ok,
        {
            "min_eig": _safe(dense.get("min_eig")),
            "max_eig": _safe(dense.get("max_eig")),
            "condition_number": _safe(dense.get("condition_number")),
            "symmetry_max_abs_diff": _safe(dense.get("symmetry_max_abs_diff")),
            "dense_size": dense.get("dense_size"),
        },
        error="dense Hessian spectrum/symmetry check failed",
    )
    bc = h.get("block_cholesky") if isinstance(h.get("block_cholesky"), dict) else {}
    bc_ok = False
    try:
        size = int(dense.get("dense_size"))
        bc_ok = bool(
            bc.get("ok") is True
            and bc.get("error") is None
            and isinstance(bc.get("n_blocks"), int)
            and bc.get("n_blocks") > 0
            and bc.get("n_positive_diags") == size
            and float(bc.get("min_diag")) > 0.0
            and float(bc.get("max_diag")) > 0.0
            and float(bc.get("min_diag")) <= float(bc.get("max_diag"))
            and V.all_finite_obj(bc)
        )
    except Exception:
        bc_ok = False
    cs.add(
        f"{prefix}_block_cholesky_ok",
        bc_ok,
        {
            "ok": bc.get("ok"), "error": bc.get("error"), "n_blocks": bc.get("n_blocks"),
            "n_positive_diags": bc.get("n_positive_diags"), "dense_size": dense.get("dense_size"),
            "min_diag": _safe(bc.get("min_diag")), "max_diag": _safe(bc.get("max_diag")),
        },
        error="Hessian block Cholesky check failed",
    )


def _assess_link(scan: dict, data, proto: dict, pctx: dict) -> dict:
    cs = _Checks("P0-LINK")
    if not _header_checks(cs, "link", data, scan, V.SCHEMA_LINK, proto, pctx):
        return cs.result()
    cs.add("link_gate_flag_true", data.get("link_gate_pass") is True, {"link_gate_pass": data.get("link_gate_pass")})
    cs.add("link_top_all_finite_true", data.get("all_finite") is True, {"all_finite": data.get("all_finite")})

    policy = data.get("link_policy") if isinstance(data.get("link_policy"), dict) else {}
    static = data.get("smooth_static_check") if isinstance(data.get("smooth_static_check"), dict) else {}
    cs.add(
        "link_policy_ok",
        bool(
            policy.get("v2_single_smooth_law") is True
            and policy.get("exact_is_historical_audit_only") is True
            and policy.get("smooth_width") == V.EXP_LINEAR_SMOOTH_WIDTH
            and static.get("exact_usage_audit_only") is True
            and static.get("v2_laplace_uses_smooth_only") is True
            and static.get("smooth_width") == V.EXP_LINEAR_SMOOTH_WIDTH
            and isinstance(static.get("smooth_eval_module"), str)
            and "etgi_v2_laplace.py" in static.get("smooth_eval_module")
        ),
        {"link_policy": policy, "smooth_static_check": static},
        error="v2 smooth-link policy/static check mismatch",
    )

    selected_c1 = data.get("selected_c1") if isinstance(data.get("selected_c1"), dict) else {}
    cs.add(
        "link_selected_c1_ok",
        bool(
            selected_c1.get("config_index") == 8
            and selected_c1.get("family") == "nb"
            and selected_c1.get("gain") is None
            and selected_c1.get("link") == "exp_linear"
            and selected_c1.get("n_units") == 72
            and selected_c1.get("tau") == 2.0
        ),
        {"selected_c1": selected_c1},
    )

    # link audit (exact audit-only, all rows and kink records retained)
    audit = data.get("link_audit")
    audit_bad = []
    audit_roles = []
    audit_animals = []
    audit_count = 0
    if isinstance(audit, list):
        audit_count = len(audit)
        for i, rec in enumerate(audit):
            if not isinstance(rec, dict):
                audit_bad.append({"index": i, "error": "not dict"})
                continue
            roles = rec.get("role")
            audit_roles.append(roles)
            audit_animals.append(rec.get("animal"))
            kink = rec.get("kink_records")
            ok = bool(
                rec.get("all_finite") is True
                and isinstance(rec.get("finite"), dict)
                and set(rec["finite"].keys()) == {"g", "logg", "l1", "l2", "l3"}
                and all(v is True for v in rec["finite"].values())
                and V.all_finite_obj(rec)
                and isinstance(kink, list)
                and len(kink) == 15
                and all(isinstance(kr, dict) and V.all_finite_obj(kr) for kr in kink)
                and isinstance(rec.get("n_grid"), int)
                and rec.get("n_grid") > 0
                and isinstance(rec.get("tau"), (int, float))
                and math.isfinite(float(rec.get("tau")))
                and isinstance(rec.get("exact_branch_rule"), str)
                and bool(rec.get("exact_branch_rule"))
            )
            if not ok:
                audit_bad.append({"index": i, "role": roles, "animal": rec.get("animal")})
    else:
        audit_bad.append({"error": "link_audit not list"})
    animals = list(proto.get("constants", {}).get("animals", [])) if isinstance(proto.get("constants"), dict) else []
    configured = [r for r, a in zip(audit_roles, audit_animals) if r == "configured_tau" and a is None]
    fitted = sorted(a for r, a in zip(audit_roles, audit_animals) if r == "fitted_tau" and isinstance(a, str))
    cs.add(
        "link_audit_complete_ok",
        bool(
            audit_count == 7
            and len(configured) == 1
            and len(fitted) == 6
            and fitted == sorted(animals)
            and len(audit_bad) == 0
        ),
        {
            "n_audit": audit_count,
            "configured_count": len(configured),
            "fitted_animals": fitted,
            "n_bad": len(audit_bad),
            "bad": audit_bad[:20],
        },
        error="link audit incomplete or nonfinite",
    )

    # C1 recompute 72 units
    c1 = data.get("c1_recompute") if isinstance(data.get("c1_recompute"), dict) else {}
    units = c1.get("units") if isinstance(c1.get("units"), list) else []
    unit_bad = []
    pairs = []
    for i, u in enumerate(units):
        if not isinstance(u, dict):
            unit_bad.append({"index": i, "error": "not dict"})
            continue
        pairs.append((u.get("animal"), u.get("probe_index")))
        flags = u.get("failure_flags") if isinstance(u.get("failure_flags"), dict) else {}
        sp = u.get("smooth_profile") if isinstance(u.get("smooth_profile"), dict) else {}
        sp_bracket = sp.get("bracket")
        sp_ok = bool(
            isinstance(u.get("smooth_profile"), dict)
            and set(sp.keys()) == {"delta", "nll_fit", "iterations", "bracket", "ok", "probe_nonfinite", "n_probes", "gh_order"}
            and sp.get("ok") is True
            and isinstance(sp.get("probe_nonfinite"), int)
            and not isinstance(sp.get("probe_nonfinite"), bool)
            and sp.get("probe_nonfinite") == 0
            and isinstance(sp.get("n_probes"), int)
            and not isinstance(sp.get("n_probes"), bool)
            and sp.get("n_probes") > 0
            and isinstance(sp.get("iterations"), int)
            and not isinstance(sp.get("iterations"), bool)
            and sp.get("iterations") >= 0
            and sp.get("gh_order") == V.LINK_C1_FIT_ORDER
            and _num_finite(sp.get("delta"))
            and _num_finite(sp.get("nll_fit"))
            and isinstance(sp_bracket, list)
            and len(sp_bracket) == 2
            and all(_num_finite(x) for x in sp_bracket)
            and float(sp_bracket[0]) <= float(sp.get("delta")) <= float(sp_bracket[1])
        )
        ok = bool(
            u.get("recompute_ok") is True
            and u.get("recompute_status") == "ok"
            and u.get("all_finite") is True
            and u.get("error") is None
            and V.all_finite_obj(u)
            and isinstance(flags, dict)
            and all(v is False for v in flags.values())
            and u.get("recompute_eval_ok") is True
            and u.get("recompute_fit_ok") is True
            and u.get("smooth_profile_eval_ok") is True
            and sp_ok
        )
        if not ok:
            unit_bad.append({"index": i, "animal": u.get("animal"), "probe_index": u.get("probe_index")})
    cs.add(
        "link_c1_recompute_ok",
        bool(
            c1.get("n_units") == 72
            and len(units) == 72
            and c1.get("n_recompute_failed") == 0
            and c1.get("n_smooth_profile_failed") == 0
            and c1.get("recompute_all_ok") is True
            and c1.get("all_records_finite") is True
            and len(set(pairs)) == 72
            and len(unit_bad) == 0
        ),
        {
            "n_units_meta": c1.get("n_units"), "n_units_list": len(units),
            "n_recompute_failed": c1.get("n_recompute_failed"),
            "n_smooth_profile_failed": c1.get("n_smooth_profile_failed"),
            "recompute_all_ok": c1.get("recompute_all_ok"),
            "all_records_finite": c1.get("all_records_finite"),
            "n_bad_units": len(unit_bad), "bad_units": unit_bad[:20],
        },
        error="C1 recompute failures or nonfinite records",
    )

    # consistency grid 288 cells
    grid = data.get("consistency_grid") if isinstance(data.get("consistency_grid"), dict) else {}
    cells = grid.get("cells") if isinstance(grid.get("cells"), list) else []
    cell_bad = []
    cell_keys = []
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            cell_bad.append({"index": i, "error": "not dict"})
            continue
        cell_keys.append((cell.get("animal"), cell.get("probe_index"), cell.get("origin_index"), cell.get("horizon_index")))
        vals = [cell.get("abs_mean_diff"), cell.get("abs_second_diff"), cell.get("abs_var_diff"),
                cell.get("rel_mean_diff"), cell.get("rel_second_diff"), cell.get("rel_var_diff")]
        ok = bool(cell.get("finite") is True and V.all_finite_obj(cell) and all(isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) >= 0.0 for x in vals))
        if not ok:
            cell_bad.append({"index": i, "animal": cell.get("animal"), "probe_index": cell.get("probe_index")})
    cs.add(
        "link_consistency_grid_ok",
        bool(
            grid.get("n_cells") == 288
            and grid.get("n_expected_cells") == 288
            and len(cells) == 288
            and grid.get("n_failures") == 0
            and grid.get("failures") == []
            and grid.get("all_finite") is True
            and len(set(cell_keys)) == 288
            and len(cell_bad) == 0
        ),
        {
            "n_cells_meta": grid.get("n_cells"), "n_cells_list": len(cells),
            "n_failures": grid.get("n_failures"), "failures": grid.get("failures"),
            "all_finite": grid.get("all_finite"), "n_bad_cells": len(cell_bad),
            "bad_cells": cell_bad[:20], "unique_cells": len(set(cell_keys)),
        },
        error="consistency grid failures or nonfinite cells",
    )

    # C2 models (12 = 6 selected + 6 baseline; saved failures explicit)
    models = data.get("c2_models") if isinstance(data.get("c2_models"), list) else []
    c2_summary = data.get("c2_summary") if isinstance(data.get("c2_summary"), dict) else {}
    model_bad = []
    selected_models = []
    baseline_models = []
    exact_chol_failures = []
    for i, m in enumerate(models):
        if not isinstance(m, dict):
            model_bad.append({"index": i, "error": "not dict"})
            continue
        label = m.get("label")
        if label == "selected":
            selected_models.append(m)
        elif label == "baseline_exp_poisson":
            baseline_models.append(m)
        else:
            model_bad.append({"index": i, "error": "unexpected label", "label": label})
        if m.get("status") != "ok" or m.get("error") is not None or not V.all_finite_obj(m):
            model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "error": "status/error/nonfinite"})
        try:
            diff = float(m.get("reconstruct_max_param_diff"))
            if diff != 0.0:
                model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "reconstruct_diff": _safe(diff)})
        except Exception:
            model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "error": "reconstruct diff missing"})
        if label == "selected":
            if m.get("link_split_applicable") is not True or m.get("link") != "exp_linear" or m.get("family") != "nb":
                model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "error": "selected link metadata mismatch"})
            ea = m.get("exact_audit")
            sv = m.get("smooth_vs_exact")
            ok_ea = bool(
                isinstance(ea, dict)
                and ea.get("status") == "ok"
                and ea.get("error") is None
                and ea.get("cholesky_ok") is True
                and ea.get("cholesky_error") is None
                and ea.get("hessian_finite") is True
                and V.all_finite_obj(ea)
                and ea.get("exact_eta_equals_tau_count") == 0
                and isinstance(ea.get("exact_eta_within_width_count"), int)
                and not isinstance(ea.get("exact_eta_within_width_count"), bool)
                and ea.get("exact_eta_within_width_count") >= 0
            )
            if not ok_ea:
                model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "error": "selected exact audit failed"})
                exact_chol_failures.append({"animal": m.get("animal"), "cholesky_ok": ea.get("cholesky_ok") if isinstance(ea, dict) else None, "status": ea.get("status") if isinstance(ea, dict) else None})
            ok_sv = bool(
                isinstance(sv, dict)
                and sv.get("exact_cholesky_ok") is True
                and sv.get("exact_status") == "ok"
                and sv.get("exact_error") is None
                and V.all_finite_obj(sv)
            )
            if not ok_sv:
                model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "error": "selected smooth-vs-exact failed"})
        else:
            if m.get("link_split_applicable") is not False or m.get("link") != "exp" or m.get("family") != "poisson" or m.get("exact_audit") is not None or m.get("smooth_vs_exact") is not None or m.get("cholesky_status") is not None:
                model_bad.append({"index": i, "animal": m.get("animal"), "label": label, "error": "baseline metadata mismatch"})
    sel_animals = sorted(m.get("animal") for m in selected_models)
    base_animals = sorted(m.get("animal") for m in baseline_models)
    cs.add(
        "link_c2_models_ok",
        bool(
            len(models) == 12
            and len(selected_models) == 6
            and len(baseline_models) == 6
            and sel_animals == sorted(animals)
            and base_animals == sorted(animals)
            and len(model_bad) == 0
            and len(exact_chol_failures) == 0
        ),
        {
            "n_models": len(models), "n_selected": len(selected_models), "n_baseline": len(baseline_models),
            "selected_animals": sel_animals, "baseline_animals": base_animals,
            "n_bad_models": len(model_bad), "bad_models": model_bad[:20],
            "exact_cholesky_failures": exact_chol_failures,
        },
        error="C2 model reconstruction/audit failure",
    )
    cs.add(
        "link_c2_summary_ok",
        bool(
            c2_summary.get("n_models") == 12
            and c2_summary.get("n_selected") == 6
            and c2_summary.get("n_baseline") == 6
            and c2_summary.get("selected_all_status_ok") is True
            and c2_summary.get("baseline_all_status_ok") is True
            and c2_summary.get("exact_cholesky_failures") == []
            and isinstance(c2_summary.get("baseline_link_split_applicable"), dict)
            and c2_summary["baseline_link_split_applicable"]
            and all(v is False for v in c2_summary["baseline_link_split_applicable"].values())
            and sorted(c2_summary["baseline_link_split_applicable"].keys()) == sorted(animals)
            and isinstance(c2_summary.get("selected_cholesky_statuses"), dict)
            and sorted(c2_summary["selected_cholesky_statuses"].keys()) == sorted(animals)
            and all(v == "ok" for v in c2_summary["selected_cholesky_statuses"].values())
        ),
        {"c2_summary": c2_summary},
        error="C2 summary mismatch or exact Cholesky failure",
    )
    cs.add(
        "link_selected_saved_failures_preserved",
        all(isinstance(m, dict) and m.get("saved_fit_ok") is not None for m in selected_models) and all(isinstance(m, dict) and m.get("saved_fit_ok") is not None for m in baseline_models),
        {
            "selected_saved_fit_ok": {m.get("animal"): m.get("saved_fit_ok") for m in selected_models if isinstance(m, dict)},
            "baseline_saved_fit_ok": {m.get("animal"): m.get("saved_fit_ok") for m in baseline_models if isinstance(m, dict)},
        },
        error="saved fit status missing from C2 model audit",
    )

    # cross-animal eta (12 records: fitted+configured for each animal)
    eta_records = data.get("cross_animal_eta") if isinstance(data.get("cross_animal_eta"), list) else []
    eta_bad = []
    eta_by_role = {"fitted_tau": {}, "configured_tau": {}}
    sel_tau_map = {m.get("animal"): m.get("fitted_tau") for m in selected_models if isinstance(m, dict)}
    for i, rec in enumerate(eta_records):
        if not isinstance(rec, dict):
            eta_bad.append({"index": i, "error": "not dict"})
            continue
        role = rec.get("tau_role")
        animal = rec.get("animal")
        expected_tau = None
        if role == "fitted_tau":
            expected_tau = sel_tau_map.get(animal)
        elif role == "configured_tau":
            expected_tau = 2.0
        rec_fitted_tau = rec.get("fitted_tau")
        n_eta = rec.get("n_eta")
        counts = (rec.get("n_eta_equals_tau"), rec.get("n_within_0p01"), rec.get("n_within_0p05"))
        counts_ok = (
            all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in counts)
            and isinstance(n_eta, int) and not isinstance(n_eta, bool)
            and n_eta == 5280
            and counts[0] == 0
            and counts[1] <= n_eta
            and counts[2] <= n_eta
            and counts[1] <= counts[2]
        )
        fitted_tau_record_ok = bool(
            animal in sel_tau_map
            and _close(rec_fitted_tau, sel_tau_map.get(animal), atol=1e-12, rtol=1e-12)
        )
        ok = bool(
            rec.get("finite") is True
            and V.all_finite_obj(rec)
            and role in eta_by_role
            and isinstance(animal, str)
            and counts_ok
            and fitted_tau_record_ok
            and _num_finite(rec.get("tau"))
            and expected_tau is not None
            and _close(rec.get("tau"), expected_tau, atol=1e-12, rtol=1e-12)
        )
        if role in eta_by_role and isinstance(animal, str):
            eta_by_role[role][animal] = rec.get("tau")
        if not ok:
            eta_bad.append({"index": i, "animal": animal, "role": role})
    fitted_tau_ok = all(
        animal in sel_tau_map and _close(eta_by_role["fitted_tau"].get(animal), sel_tau_map.get(animal), atol=1e-12, rtol=1e-12)
        for animal in animals
    )
    cs.add(
        "link_cross_animal_eta_ok",
        bool(
            len(eta_records) == 12
            and sorted(eta_by_role["fitted_tau"].keys()) == sorted(animals)
            and sorted(eta_by_role["configured_tau"].keys()) == sorted(animals)
            and all(_close(v, 2.0, atol=1e-15, rtol=0.0) for v in eta_by_role["configured_tau"].values())
            and fitted_tau_ok
            and len(eta_bad) == 0
        ),
        {
            "n_records": len(eta_records),
            "fitted_tau_animals": sorted(eta_by_role["fitted_tau"].keys()),
            "configured_tau_animals": sorted(eta_by_role["configured_tau"].keys()),
            "fitted_tau_matches_models": fitted_tau_ok,
            "n_bad": len(eta_bad), "bad": eta_bad[:20],
        },
        error="cross-animal eta audit incomplete/inconsistent",
    )

    comp = data.get("compliance") if isinstance(data.get("compliance"), dict) else {}
    cs.add(
        "link_compliance_ok",
        all(comp.get(k) is True for k in ("no_p1_p2", "no_promotion", "no_real_panel_joint_fit", "no_silent_cholesky_replace", "no_v1_rewrite", "v1_unchanged")),
        {"compliance": comp},
        error="link compliance flags not all true",
    )
    return cs.result()


def _assess_synth(scan: dict, grad, proto: dict, pctx: dict) -> dict:
    cs = _Checks("P0-GRAD-SYNTH")
    if not isinstance(grad, dict):
        cs.fail("grad_artifact_parse_ok", "grad artifact missing or not dict", {"path": scan.get("path")})
        return cs.result()
    # shared grad header only checked on synth gate; zfm checks its own section and shared flags via header? avoid duplicate errors by checking header here.
    if not _header_checks(cs, "grad", grad, scan, V.SCHEMA_GRAD, proto, pctx):
        return cs.result()
    cs.add("grad_gate_flag_true", grad.get("grad_gate_pass") is True, {"grad_gate_pass": grad.get("grad_gate_pass")})
    cs.add("grad_synth_gate_flag_true", grad.get("synth_gate_pass") is True, {"synth_gate_pass": grad.get("synth_gate_pass")})
    cs.add(
        "grad_gates_map_ok",
        isinstance(grad.get("gates"), dict)
        and grad["gates"].get("P0-GRAD-SYNTH") is True
        and grad["gates"].get("P0-GRAD-ZFM") is True,
        {"gates": grad.get("gates")},
    )
    v1fp = grad.get("v1_fail_preserved") if isinstance(grad.get("v1_fail_preserved"), dict) else {}
    cs.add(
        "grad_v1_failure_preserved_ok",
        bool(
            v1fp.get("failure_preserved") is True
            and v1fp.get("fit_ok") is False
            and v1fp.get("v1_refit_executed") is False
            and v1fp.get("v1_thresholds_relaxed") is False
            and v1fp.get("v1_files_modified") is False
            and v1fp.get("cell_sha256") == V1_ZFM_CELL_SHA
            and v1fp.get("animal") == "ZFM-02373"
            and v1fp.get("cell_path") == REL_V1_ZFM_CELL
        ),
        {"v1_fail_preserved": v1fp},
        error="grad v1_fail_preserved record mismatch",
    )
    s = grad.get("synthetic") if isinstance(grad.get("synthetic"), dict) else {}
    cs.add("synth_section_present", bool(s), {"synthetic_present": bool(s)})
    cs.add("synth_status_ok", s.get("status") == "ok" and s.get("error") is None, {"status": s.get("status"), "error": s.get("error")})
    expected_slices = {
        "A": [0, 4], "Q": [4, 7], "V0": [7, 10], "mu0": [10, 12],
        "C": [12, 18], "b": [18, 21], "r": [21, 24], "tau": [24, 25],
    }
    cs.add(
        "synth_structure_ok",
        bool(
            s.get("generation_ok") is True
            and s.get("hessian_ok") is True
            and s.get("raw_size") == 25
            and s.get("slices") == expected_slices
            and V.all_finite_obj(s.get("generation"))
        ),
        {"generation_ok": s.get("generation_ok"), "hessian_ok": s.get("hessian_ok"), "raw_size": s.get("raw_size"), "slices": s.get("slices")},
    )
    cs.add(
        "synth_synth_gate_flag_true",
        s.get("synth_gate_pass") is True and s.get("mode_max_grad_ok") is True,
        {"synth_gate_pass": s.get("synth_gate_pass"), "mode_max_grad_ok": s.get("mode_max_grad_ok")},
    )
    descent = s.get("descent") if isinstance(s.get("descent"), dict) else {}
    cs.add(
        "synth_descent_ok",
        bool(
            descent.get("ok") is True
            and descent.get("decreased") is True
            and descent.get("status") == "ok"
            and descent.get("error") is None
            and descent.get("eval_ok") is True
            and descent.get("eval_error") is None
            and descent.get("mode_converged") is True
            and descent.get("mode_reason") == "grad_tol"
            and descent.get("raw_after_finite") is True
            and descent.get("z_init") == "tight_mode"
            and float(descent.get("objective_after")) < float(descent.get("objective_before"))
            and float(descent.get("max_grad_mode")) <= V.MODE_ACCEPT_MAX_GRAD
            and V.all_finite_obj(descent)
        ),
        descent,
        error="synthetic descent audit failed",
    )
    tight = s.get("tight") if isinstance(s.get("tight"), dict) else {}
    cs.add(
        "synth_tight_tolerances_ok",
        bool(
            tight.get("ok") is True
            and tight.get("error") is None
            and tight.get("mode_converged") is True
            and tight.get("mode_accept") is True
            and tight.get("accepted_reason") == "converged"
            and tight.get("mode_reason") == "grad_tol"
            and V.all_finite_obj(tight)
            and float(tight.get("max_grad")) <= V.MODE_ACCEPT_MAX_GRAD
            and float(tight.get("mode_max_grad_reported")) <= V.MODE_ACCEPT_MAX_GRAD
            and _close(tight.get("max_grad"), tight.get("mode_max_grad_reported"), atol=1e-15, rtol=1e-10)
        ),
        {
            "status": tight.get("status"), "mode_converged": tight.get("mode_converged"),
            "mode_accept": tight.get("mode_accept"), "accepted_reason": tight.get("accepted_reason"),
            "mode_reason": tight.get("mode_reason"), "max_grad": _safe(tight.get("max_grad")),
            "mode_max_grad_reported": _safe(tight.get("mode_max_grad_reported")),
            "objective": _safe(tight.get("objective")), "f_joint": _safe(tight.get("f_joint")),
            "logdet_H": _safe(tight.get("logdet_H")), "newton_decrement": _safe(tight.get("newton_decrement")),
        },
        error="synthetic tight mode not accepted within frozen tolerance",
    )
    _check_hessian(cs, "synth_hessian", s.get("hessian"))
    tg = s.get("torch_gate") if isinstance(s.get("torch_gate"), dict) else {}
    cs.add("synth_torch_gate_present", bool(tg), {})
    _check_torch(cs, "synth_torch", s.get("torch"), tg, 25, "P0-GRAD-SYNTH")
    return cs.result()


def _assess_zfm(scan: dict, grad, proto: dict, pctx: dict) -> dict:
    cs = _Checks("P0-GRAD-ZFM")
    if not isinstance(grad, dict):
        cs.fail("grad_artifact_parse_ok", "grad artifact missing or not dict", {"path": scan.get("path")})
        return cs.result()
    cs.add("grad_zfm_gate_flag_true", grad.get("zfm_gate_pass") is True, {"zfm_gate_pass": grad.get("zfm_gate_pass")})
    z = grad.get("zfm") if isinstance(grad.get("zfm"), dict) else {}
    cs.add("zfm_section_present", bool(z), {"zfm_present": bool(z)})
    cs.add("zfm_status_ok", z.get("status") == "ok" and z.get("error") is None, {"status": z.get("status"), "error": z.get("error")})
    flags = (
        "reconstruct_ok", "tight_ok", "default_replay_ok", "hessian_ok", "torch_ok",
        "fd_all_ok", "fd_sensitive_complete", "v1_fail_preserved_ok", "saved_failure_preserved",
    )
    cs.add("zfm_gate_flags_ok", all(z.get(k) is True for k in flags), {k: z.get(k) for k in flags}, error="one or more ZFM flags false")
    cs.add(
        "zfm_saved_fit_fail_is_false",
        z.get("saved_fit_ok") is False,
        {"saved_fit_ok": z.get("saved_fit_ok")},
        error="ZFM saved failure flag must remain false",
    )
    cs.add(
        "zfm_v1_cell_reference_ok",
        bool(
            z.get("animal") == "ZFM-02373"
            and z.get("v1_cell_path") == REL_V1_ZFM_CELL
            and z.get("v1_cell_sha256") == V1_ZFM_CELL_SHA
            and z.get("old_cell_path") == REL_ZFM_OLD_CELL
            and V.all_finite_obj(z.get("components"))
        ),
        {
            "animal": z.get("animal"), "v1_cell_path": z.get("v1_cell_path"),
            "v1_cell_sha256": z.get("v1_cell_sha256"), "old_cell_path": z.get("old_cell_path"),
        },
    )
    rec = z.get("reconstruct") if isinstance(z.get("reconstruct"), dict) else {}
    expected_slices = {"C": [0, 48], "b": [48, 60], "r": [60, 72], "tau": [72, 73]}
    expected_param_diff_keys = {"A", "C", "Q", "V0", "b", "gain", "mu0", "r", "tau"}
    param_diffs = rec.get("reconstruct_param_diffs")
    param_diffs_ok = bool(
        isinstance(param_diffs, dict)
        and set(param_diffs.keys()) == expected_param_diff_keys
        and all(_close(x, 0.0, atol=0.0, rtol=0.0) for x in param_diffs.values())
    )
    cs.add(
        "zfm_reconstruct_ok",
        bool(
            rec.get("raw_size") == 73
            and rec.get("expected_raw_size") == 73
            and rec.get("raw_finite") is True
            and rec.get("init_raw_exact_ok") is True
            and rec.get("reconstruct_max_param_diff") == 0.0
            and param_diffs_ok
            and rec.get("slices") == expected_slices
            and rec.get("expected_slices") == expected_slices
            and _close(rec.get("saved_tau"), V1_ZFM_EXPECTED["tau_param"], atol=1e-15, rtol=0.0)
            and _close(rec.get("decoded_tau"), V1_ZFM_EXPECTED["tau_param"], atol=1e-15, rtol=0.0)
            and _close(rec.get("Y_sum"), 5475.0, atol=1e-9, rtol=0.0)
            and rec.get("gauge_mode") == "free"
            and len(rec.get("raw") or []) == 73
            and V.all_finite_obj(rec)
        ),
        {
            "raw_size": rec.get("raw_size"), "expected_raw_size": rec.get("expected_raw_size"),
            "saved_tau": _safe(rec.get("saved_tau")), "decoded_tau": _safe(rec.get("decoded_tau")),
            "Y_sum": _safe(rec.get("Y_sum")), "reconstruct_max_param_diff": _safe(rec.get("reconstruct_max_param_diff")),
            "slices": rec.get("slices"),
        },
        error="ZFM reconstruction audit failed",
    )
    tight = z.get("tight") if isinstance(z.get("tight"), dict) else {}
    cs.add(
        "zfm_tight_ok",
        bool(
            tight.get("ok") is True
            and tight.get("error") is None
            and tight.get("mode_converged") is True
            and tight.get("mode_accept") is True
            and tight.get("accepted_reason") == "converged"
            and tight.get("mode_reason") == "grad_tol"
            and isinstance(tight.get("mode_iterations"), int)
            and 0 < tight.get("mode_iterations") <= V.MODE_TIGHT_MAX_ITER
            and V.all_finite_obj(tight)
            and float(tight.get("max_grad")) <= V.MODE_ACCEPT_MAX_GRAD
            and float(tight.get("mode_max_grad_reported")) <= V.MODE_ACCEPT_MAX_GRAD
            and _close(tight.get("max_grad"), tight.get("mode_max_grad_reported"), atol=1e-15, rtol=1e-10)
        ),
        {
            "mode_converged": tight.get("mode_converged"), "mode_accept": tight.get("mode_accept"),
            "accepted_reason": tight.get("accepted_reason"), "max_grad": _safe(tight.get("max_grad")),
            "mode_max_grad_reported": _safe(tight.get("mode_max_grad_reported")),
            "mode_iterations": tight.get("mode_iterations"), "objective": _safe(tight.get("objective")),
            "f_joint": _safe(tight.get("f_joint")), "logdet_H": _safe(tight.get("logdet_H")),
            "newton_decrement": _safe(tight.get("newton_decrement")),
        },
        error="ZFM tight mode not accepted within frozen tolerance",
    )
    _check_hessian(cs, "zfm_hessian", z.get("hessian"))

    replay = z.get("default_replay") if isinstance(z.get("default_replay"), dict) else {}
    replay_checks_ok = True
    for ck in ("saved_grad_inf_check", "saved_objective_check", "saved_projected_grad_inf_check"):
        c = replay.get(ck)
        if not isinstance(c, dict) or c.get("ok") is not True:
            replay_checks_ok = False
    cs.add(
        "zfm_default_replay_ok",
        bool(
            replay.get("matches_saved") is True
            and replay.get("mode_converged") is True
            and replay_checks_ok
            and V.all_finite_obj(replay)
            and float(replay.get("grad_max_abs")) <= max(float(replay.get("projected_grad_inf")), 1.0)
            and V.all_finite_obj(replay.get("hessian"))
        ),
        {
            "matches_saved": replay.get("matches_saved"),
            "mode_converged": replay.get("mode_converged"),
            "objective": _safe(replay.get("objective")),
            "projected_grad_inf": _safe(replay.get("projected_grad_inf")),
            "grad_max_abs": _safe(replay.get("grad_max_abs")),
            "mode_max_grad": _safe(replay.get("mode_max_grad")),
            "replay_checks_ok": replay_checks_ok,
        },
        error="ZFM default replay no longer matches saved v1 failure",
    )
    saved = z.get("saved_v1_fail") if isinstance(z.get("saved_v1_fail"), dict) else {}
    design_expected = z.get("design_expected") if isinstance(z.get("design_expected"), dict) else {}
    design_vs = z.get("design_expected_vs_saved") if isinstance(z.get("design_expected_vs_saved"), dict) else {}
    saved_expected = {
        "fit_ok": False,
        "optimizer_status": 2,
        "optimizer_reason": "line_search_failed",
        "optimizer_message": "line_search_failed",
        "optimizer_nit": 162,
        "optimizer_nfev": 351,
        "objective": 5358.184918921465,
        "projected_grad_inf": 883376.4452610813,
        "tau": 0.6489244090527637,
        "grad_inf": 883376.4452610813,
        "mode_converged": True,
        "mode_reason": "grad_tol",
    }
    saved_ok = all(saved.get(k) == v for k, v in saved_expected.items()) and float(saved.get("mode_max_grad")) <= 1e-8 and V.all_finite_obj(saved)
    design_ok = bool(
        design_expected.get("objective") == saved_expected["objective"]
        and design_expected.get("projected_grad_inf") == saved_expected["projected_grad_inf"]
        and design_expected.get("tau") == saved_expected["tau"]
        and all(isinstance(design_vs.get(k), dict) and design_vs[k].get("ok") is True for k in ("objective", "projected_grad_inf", "tau"))
    )
    cs.add(
        "zfm_saved_v1_failure_preserved_ok",
        bool(saved_ok and design_ok),
        {"saved": saved, "design_expected": design_expected, "design_expected_vs_saved": design_vs},
        error="ZFM saved v1 failure record changed",
    )
    dvt = z.get("default_vs_tight") if isinstance(z.get("default_vs_tight"), dict) else {}
    cs.add(
        "zfm_default_vs_tight_diagnostic_ok",
        bool(isinstance(dvt, dict) and dvt and V.all_finite_obj(dvt) and float(dvt.get("z_diff_max_abs")) >= 0.0),
        {
            "z_diff_max_abs": _safe(dvt.get("z_diff_max_abs")),
            "z_diff_l2": _safe(dvt.get("z_diff_l2")),
            "default_mode_max_grad": _safe(dvt.get("default_mode_max_grad")),
            "tight_mode_max_grad": _safe(dvt.get("tight_mode_max_grad")),
        },
        error="default-vs-tight diagnostic missing/nonfinite",
    )

    # main finite-difference audit
    fd = z.get("fd") if isinstance(z.get("fd"), dict) else {}
    coords = fd.get("coordinates") if isinstance(fd.get("coordinates"), list) else []
    expected_sched = [float(e) for e in V.FD_EPS_SCHEDULE]
    fd_fields_ok = bool(
        fd.get("all_pass") is True
        and fd.get("all_finite") is True
        and fd.get("n_coordinates") == 73
        and len(coords) == 73
        and fd.get("n_pass") == 73
        and fd.get("n_fail") == 0
        and fd.get("failure_indices") == []
        and fd.get("schedule") == expected_sched
        and fd.get("warm_start") == "tight_mode_z"
        and fd.get("atol") == V.FD_ATOL
        and fd.get("rtol") == V.FD_RTOL
        and fd.get("obj_diff_floor") == V.FD_OBJ_DIFF_FLOOR
        and fd.get("accept_max_grad") == V.MODE_ACCEPT_MAX_GRAD
        and fd.get("mode_tolerances") == {
            "grad_tol": V.MODE_TIGHT_GRAD_TOL,
            "step_tol": V.MODE_TIGHT_STEP_TOL,
            "max_iter": V.MODE_TIGHT_MAX_ITER,
        }
    )
    cs.add("zfm_fd_metadata_ok", fd_fields_ok, {
        "n_coordinates": fd.get("n_coordinates"), "n_coords_list": len(coords),
        "n_pass": fd.get("n_pass"), "n_fail": fd.get("n_fail"),
        "failure_indices": fd.get("failure_indices"), "schedule": fd.get("schedule"),
        "atol": fd.get("atol"), "rtol": fd.get("rtol"), "obj_diff_floor": fd.get("obj_diff_floor"),
        "mode_tolerances": fd.get("mode_tolerances"),
    }, error="ZFM main FD metadata mismatch")
    fd_failures = []
    fd_rejects = []
    fd_seen = []
    fd_max_abs = 0.0
    fd_max_rel = 0.0
    fd_max_ratio = 0.0
    fd_chosen_eps = {}
    if len(coords) == 73:
        for idx, c in enumerate(coords):
            if not isinstance(c, dict):
                fd_failures.append({"index": idx, "error": "coordinate not dict"})
                continue
            fd_seen.append(c.get("index"))
            try:
                g_t = float(c.get("g_tight"))
                fd_v = float(c.get("fd"))
                ad = float(c.get("abs_diff"))
                tol = float(c.get("tol"))
                rd = float(c.get("rel_diff"))
                chosen = float(c.get("chosen_epsilon"))
                fd_chosen_eps[idx] = chosen
                atts = c.get("attempts") if isinstance(c.get("attempts"), list) else []
                selected = [a for a in atts if isinstance(a, dict) and a.get("selected") is True]
                ok = bool(
                    c.get("index") == idx
                    and c.get("status") == "pass"
                    and c.get("pass_tol") is True
                    and c.get("failure_reasons") == []
                    and c.get("g_tight_finite") is True
                    and V.all_finite_obj(c)
                    and len(selected) == 1
                    and len(atts) >= 1
                    and all(isinstance(a, dict) and float(a.get("epsilon")) in expected_sched for a in atts)
                    and [float(a.get("epsilon")) for a in atts] == sorted(float(a.get("epsilon")) for a in atts)
                    and _close(chosen, selected[0].get("epsilon"), atol=0.0, rtol=1e-15)
                    and selected[0].get("both_accepted") is True
                    and selected[0].get("objdiff_ok") is True
                    and selected[0].get("rejection_reasons") == []
                    and _close(selected[0].get("fd"), fd_v, atol=1e-14, rtol=1e-12)
                    and _close(ad, abs(fd_v - g_t), atol=1e-12, rtol=1e-9)
                    and _close(tol, V.FD_ATOL + V.FD_RTOL * abs(g_t), atol=1e-12, rtol=1e-12)
                    and ad <= tol * (1.0 + 1e-12) + 1e-15
                    and rd >= 0.0
                )
                for a in atts:
                    if isinstance(a, dict):
                        if a.get("selected") is not True:
                            fd_rejects.append({"index": idx, "epsilon": _safe(a.get("epsilon")), "reasons": a.get("rejection_reasons"), "objdiff": _safe(a.get("objdiff")), "objdiff_ok": a.get("objdiff_ok"), "fd": _safe(a.get("fd"))})
                        plus = a.get("plus") if isinstance(a.get("plus"), dict) else {}
                        minus = a.get("minus") if isinstance(a.get("minus"), dict) else {}
                        if a.get("selected") is True and not (plus.get("accepted") is True and minus.get("accepted") is True and plus.get("cholesky_failed") is False and minus.get("cholesky_failed") is False):
                            ok = False
                fd_max_abs = max(fd_max_abs, ad)
                fd_max_rel = max(fd_max_rel, rd)
                fd_max_ratio = max(fd_max_ratio, ad / tol if tol > 0 else float("inf"))
                if not ok:
                    fd_failures.append({"index": idx, "chosen_epsilon": _safe(chosen)})
            except Exception as exc:
                fd_failures.append({"index": idx, "error": f"{type(exc).__name__}: {exc}"})
    else:
        fd_failures.append({"error": "coordinate list length not 73"})
    if sorted(x for x in fd_seen if isinstance(x, int)) != list(range(73)):
        fd_failures.append({"error": "FD coordinate indices incomplete", "n_seen": len(fd_seen)})
    cs.add("zfm_fd_73_all_pass_ok", len(fd_failures) == 0, {
        "n_failures": len(fd_failures), "failures": fd_failures[:20],
    }, error="ZFM 73-coordinate FD audit failed")
    rej_counts = {}
    for r in fd_rejects:
        for reason in r.get("reasons") or ["<missing_reason>"]:
            rej_counts[reason] = rej_counts.get(reason, 0) + 1
    expected_rej_coords = sorted(idx for idx, eps in fd_chosen_eps.items() if eps == 1e-7 and any(r["index"] == idx and r["epsilon"] == 1e-8 for r in fd_rejects if "epsilon" in r))
    cs.add(
        "zfm_fd_rejections_preserved_ok",
        bool(
            len(fd_rejects) == 2
            and sum(1 for r in fd_rejects if r.get("epsilon") == 1e-8 and "objdiff_below_floor" in (r.get("reasons") or []) and r.get("objdiff_ok") is False and r.get("fd") is None) == 2
            and sorted(r["index"] for r in fd_rejects) == [63, 68]
            and fd.get("rejection_counts") == {"objdiff_below_floor": 2}
            and rej_counts == {"objdiff_below_floor": 2}
            and fd_chosen_eps.get(63) == 1e-7
            and fd_chosen_eps.get(68) == 1e-7
        ),
        {
            "n_rejected_attempts": len(fd_rejects),
            "rejects": fd_rejects,
            "rejection_counts_stored": fd.get("rejection_counts"),
            "rejection_counts_recomputed": rej_counts,
            "chosen_eps_63_68": [_safe(fd_chosen_eps.get(63)), _safe(fd_chosen_eps.get(68))],
        },
        error="explicit FD rejection records not preserved",
    )
    cs.add(
        "zfm_fd_max_metrics_consistent_ok",
        bool(
            _close(fd.get("max_abs_diff"), fd_max_abs, atol=1e-12, rtol=1e-10)
            and _close(fd.get("max_rel_diff"), fd_max_rel, atol=1e-12, rtol=1e-10)
            and _close(fd.get("max_tol_ratio"), fd_max_ratio, atol=1e-12, rtol=1e-10)
            and fd_max_ratio <= 1.0 + 1e-12
        ),
        {
            "stored": {
                "max_abs_diff": _safe(fd.get("max_abs_diff")),
                "max_rel_diff": _safe(fd.get("max_rel_diff")),
                "max_tol_ratio": _safe(fd.get("max_tol_ratio")),
            },
            "recomputed": {
                "max_abs_diff": _safe(fd_max_abs),
                "max_rel_diff": _safe(fd_max_rel),
                "max_tol_ratio": _safe(fd_max_ratio),
            },
        },
        error="FD max metrics inconsistent or tolerance exceeded",
    )

    # sensitive finite-difference grid: retain failed and computed-but-not-pass records
    sens = z.get("fd_sensitive") if isinstance(z.get("fd_sensitive"), dict) else {}
    expected_coords = [int(x) for x in V.FD_SENS_COORDS]
    expected_eps = [float(x) for x in V.FD_SENS_EPS]
    groups = sens.get("records") if isinstance(sens.get("records"), list) else []
    sens_records = []
    group_ok = True
    for g in groups:
        if not isinstance(g, dict):
            group_ok = False
            continue
        if g.get("complete") is not True or not isinstance(g.get("records"), list) or len(g.get("records")) != 4:
            group_ok = False
        rec_coord = g.get("coordinate")
        for r in g.get("records") if isinstance(g.get("records"), list) else []:
            sens_records.append((rec_coord, r))
    grid_pairs = []
    sens_bad = []
    failed_records = []
    computed_fail = []
    computed_pass = []
    objdiff_rejects = []
    for coord, r in sens_records:
        if not isinstance(r, dict):
            sens_bad.append({"coordinate": coord, "error": "record not dict"})
            continue
        eps = r.get("epsilon")
        grid_pairs.append((coord, eps))
        status = r.get("status")
        if not V.all_finite_obj(r):
            sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "nonfinite record"})
        if r.get("cholesky_errors") != []:
            sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "cholesky_errors nonempty", "cholesky_errors": r.get("cholesky_errors")})
        if r.get("coordinate") != coord:
            sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "coordinate mismatch"})
        if status == "failed":
            failed_records.append(r)
            if not (r.get("both_accepted") is False and r.get("fd") is None and r.get("pass_tol") is False and isinstance(r.get("failure_reasons"), list) and r.get("failure_reasons")):
                sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "failed record malformed"})
        elif status == "computed":
            if r.get("both_accepted") is not True or not isinstance(r.get("fd"), (int, float)) or not math.isfinite(float(r.get("fd"))):
                sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "computed record malformed"})
            if r.get("pass_tol") is True:
                computed_pass.append(r)
                try:
                    if float(r.get("abs_diff")) > float(r.get("tol")) * (1.0 + 1e-12) + 1e-15:
                        sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "pass_tol true but abs_diff > tol"})
                except Exception:
                    sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "pass_tol true missing diff"})
            else:
                computed_fail.append(r)
        else:
            sens_bad.append({"coordinate": coord, "epsilon": eps, "error": "unexpected status"})
        if r.get("objdiff_ok") is False:
            objdiff_rejects.append(r)
    expected_pairs = [(c, e) for c in expected_coords for e in expected_eps]
    cs.add(
        "zfm_fd_sensitive_metadata_ok",
        bool(
            sens.get("complete") is True
            and sens.get("no_early_stop") is True
            and sens.get("coordinates") == expected_coords
            and sens.get("epsilons") == expected_eps
            and sens.get("n_attempts") == 20
            and sens.get("n_computed") == 16
            and sens.get("n_failed") == 4
            and len(sens_records) == 20
            and len(failed_records) == sens.get("n_failed")
            and len(computed_pass) + len(computed_fail) == sens.get("n_computed")
        ),
        {
            "complete": sens.get("complete"), "no_early_stop": sens.get("no_early_stop"),
            "coordinates": sens.get("coordinates"), "epsilons": sens.get("epsilons"),
            "n_attempts": sens.get("n_attempts"), "n_computed": sens.get("n_computed"),
            "n_failed": sens.get("n_failed"), "n_records": len(sens_records),
            "n_failed_actual": len(failed_records), "n_computed_actual": len(computed_pass) + len(computed_fail),
        },
        error="sensitive FD metadata mismatch",
    )
    cs.add(
        "zfm_fd_sensitive_grid_complete",
        bool(
            group_ok
            and len(groups) == 5
            and [g.get("coordinate") for g in groups if isinstance(g, dict)] == expected_coords
            and sorted((int(c), float(e)) for c, e in grid_pairs if isinstance(c, int)) == sorted(expected_pairs)
            and len(grid_pairs) == 20
            and len(set(grid_pairs)) == 20
        ),
        {
            "n_groups": len(groups),
            "group_coordinates": [g.get("coordinate") for g in groups if isinstance(g, dict)],
            "n_pairs": len(grid_pairs), "unique_pairs": len(set(grid_pairs)),
        },
        error="sensitive FD grid incomplete or duplicated",
    )
    cs.add(
        "zfm_fd_sensitive_failed_records_preserved",
        bool(
            len(failed_records) == 4
            and sorted(r.get("coordinate") for r in failed_records) == [16, 52, 64, 72]
            and sorted(float(r.get("epsilon")) for r in failed_records) == [1e-6, 1e-6, 1e-6, 1e-6]
            and all(
                r.get("both_accepted") is False
                and r.get("fd") is None
                and r.get("pass_tol") is False
                and any("mode_not_accepted:max_iter" in str(x) for x in (r.get("failure_reasons") or []))
                and any("not_both_accepted" in str(x) for x in (r.get("failure_reasons") or []))
                and r.get("cholesky_errors") == []
                for r in failed_records
            )
        ),
        {
            "n_failed": len(failed_records),
            "failed": [
                {"coordinate": r.get("coordinate"), "epsilon": r.get("epsilon"), "failure_reasons": r.get("failure_reasons"), "cholesky_errors": r.get("cholesky_errors")}
                for r in failed_records
            ],
        },
        error="sensitive FD failed records lost or altered",
    )
    cs.add(
        "zfm_fd_sensitive_computed_fail_records_preserved",
        bool(
            len(computed_fail) == 4
            and sorted(r.get("coordinate") for r in computed_fail) == [16, 52, 64, 72]
            and all(float(r.get("epsilon")) == 1e-7 for r in computed_fail)
            and all(r.get("both_accepted") is True and r.get("pass_tol") is False and r.get("cholesky_errors") == [] for r in computed_fail)
        ),
        {
            "n_computed_pass_tol_false": len(computed_fail),
            "records": [
                {"coordinate": r.get("coordinate"), "epsilon": r.get("epsilon"), "rel_diff": _safe(r.get("rel_diff")), "abs_diff": _safe(r.get("abs_diff")), "tol": _safe(r.get("tol")), "failure_reasons": r.get("failure_reasons")}
                for r in computed_fail
            ],
        },
        error="sensitive FD computed-but-not-pass records lost or altered",
    )
    cs.add(
        "zfm_fd_sensitive_computed_pass_records_ok",
        len(computed_pass) == 12 and len(sens_bad) == 0,
        {"n_computed_pass_true": len(computed_pass), "n_bad_records": len(sens_bad), "bad": sens_bad[:20]},
        error="sensitive FD computed records invalid",
    )
    computed_objdiff_rejects = [r for r in objdiff_rejects if r.get("status") == "computed"]
    failed_objdiff_rejects = [r for r in objdiff_rejects if r.get("status") == "failed"]
    cs.add(
        "zfm_fd_sensitive_objdiff_rejections_preserved",
        bool(
            len(objdiff_rejects) == 6
            and len(computed_objdiff_rejects) == 2
            and len(failed_objdiff_rejects) == 4
            and len(computed_objdiff_rejects) + len(failed_objdiff_rejects) == len(objdiff_rejects)
            and all(_close(r.get("objdiff_floor"), V.FD_OBJ_DIFF_FLOOR, atol=0.0, rtol=0.0) for r in objdiff_rejects)
            and sorted(
                (r.get("coordinate"), float(r.get("epsilon")))
                for r in computed_objdiff_rejects
            ) == [(63, 1e-9), (63, 1e-8)]
            and all(
                r.get("status") == "computed"
                and r.get("both_accepted") is True
                and r.get("pass_tol") is True
                and r.get("objdiff_ok") is False
                and _num_finite(r.get("objdiff"))
                and float(r.get("objdiff")) < float(V.FD_OBJ_DIFF_FLOOR)
                and "objdiff_below_floor" in (r.get("failure_reasons") or [])
                and r.get("cholesky_errors") == []
                for r in computed_objdiff_rejects
            )
            and sorted(r.get("coordinate") for r in failed_objdiff_rejects) == [16, 52, 64, 72]
            and all(
                float(r.get("epsilon")) == 1e-6
                and r.get("status") == "failed"
                and r.get("both_accepted") is False
                and r.get("objdiff") is None
                and r.get("objdiff_ok") is False
                and r.get("fd") is None
                and r.get("pass_tol") is False
                and "not_both_accepted" in (r.get("failure_reasons") or [])
                and r.get("cholesky_errors") == []
                for r in failed_objdiff_rejects
            )
        ),
        {
            "n_objdiff_rejections": len(objdiff_rejects),
            "n_computed_objdiff_rejects": len(computed_objdiff_rejects),
            "n_failed_objdiff_rejects": len(failed_objdiff_rejects),
            "records": [
                {"coordinate": r.get("coordinate"), "epsilon": r.get("epsilon"), "status": r.get("status"), "objdiff": _safe(r.get("objdiff")), "objdiff_ok": r.get("objdiff_ok"), "failure_reasons": r.get("failure_reasons")}
                for r in objdiff_rejects
            ],
        },
        error="sensitive FD objdiff rejection records not preserved",
    )

    tg = z.get("torch_gate") if isinstance(z.get("torch_gate"), dict) else {}
    cs.add("zfm_torch_gate_present", bool(tg), {})
    _check_torch(cs, "zfm_torch", z.get("torch"), tg, 73, "P0-GRAD-ZFM")
    return cs.result()


def _assess_cov(scan: dict, data, proto: dict, pctx: dict) -> dict:
    cs = _Checks("P0-COV")
    if not _header_checks(cs, "cov", data, scan, V.SCHEMA_G, proto, pctx):
        return cs.result()
    cs.add(
        "cov_top_gate_flags_ok",
        bool(
            data.get("cov_gate_pass") is True
            and data.get("nb_gate_pass") is True
            and data.get("poisson_gate_pass") is True
            and data.get("all_finite") is True
            and isinstance(data.get("gates"), dict)
            and data["gates"] == {"P0-COV": True, "P0-COV-NB": True, "P0-COV-POISSON": True, "V1-G-PRESERVE": True}
        ),
        {"gates": data.get("gates"), "cov_gate_pass": data.get("cov_gate_pass"), "nb_gate_pass": data.get("nb_gate_pass"), "poisson_gate_pass": data.get("poisson_gate_pass")},
        error="P0-COV top gate flags mismatch",
    )
    syn = data.get("synthetic_params") if isinstance(data.get("synthetic_params"), dict) else {}
    syn_keys = ("A", "Q", "C", "b", "r", "tau", "m_end", "P_end")
    syn_ok = bool(
        all(k in syn for k in syn_keys)
        and V.all_finite_obj(syn)
        and isinstance(syn.get("tau"), (int, float))
        and float(syn.get("tau")) > 0.0
        and isinstance(syn.get("r"), list)
        and len(syn.get("r")) == 3
    )
    cs.add("cov_synthetic_params_ok", syn_ok, {"keys": sorted(syn.keys()), "tau": _safe(syn.get("tau")), "r": syn.get("r")})
    forecast = data.get("forecast") if isinstance(data.get("forecast"), dict) else {}
    cs.add("cov_forecast_ok", bool(forecast.get("H") == V.COV_H and V.all_finite_obj(forecast)), {"H": forecast.get("H")})
    families = data.get("families") if isinstance(data.get("families"), dict) else {}
    cs.add("cov_families_present_ok", set(families.keys()) == {"nb", "poisson"}, {"family_keys": sorted(families.keys())})

    for fam_name in ("nb", "poisson"):
        fam = families.get(fam_name) if isinstance(families.get(fam_name), dict) else {}
        prefix = f"cov_{fam_name}"
        cs.add(f"{prefix}_top_ok", bool(fam.get("family") == fam_name and fam.get("status") == "ok" and fam.get("gate_pass") is True and fam.get("all_finite") is True and V.all_finite_obj(fam)), {
            "family": fam.get("family"), "status": fam.get("status"), "gate_pass": fam.get("gate_pass"), "all_finite": fam.get("all_finite"),
        })
        cs.add(
            f"{prefix}_link_metadata_ok",
            bool(
                fam.get("link") == "exp_linear"
                and fam.get("smooth_width") == V.EXP_LINEAR_SMOOTH_WIDTH
                and _close(fam.get("true_link_tau"), syn.get("tau"), atol=1e-12, rtol=1e-12)
                and (fam.get("r_used") == list(syn.get("r")) if fam_name == "nb" else fam.get("r_used") is None)
            ),
            {"link": fam.get("link"), "smooth_width": fam.get("smooth_width"), "true_link_tau": _safe(fam.get("true_link_tau")), "r_used": fam.get("r_used")},
        )
        checks = fam.get("checks") if isinstance(fam.get("checks"), dict) else {}
        expected_cov_checks = {
            "finite", "cov_full_symmetry", "cov_full_psd", "cov_cum_symmetry", "cov_cum_psd",
            "noise_mask", "diagonal_mixture_variance", "gh_convergence", "mc",
        }
        cs.add(
            f"{prefix}_check_keys_ok",
            set(checks.keys()) == expected_cov_checks and all(isinstance(checks.get(k), dict) and checks[k].get("ok") is True for k in checks if isinstance(checks.get(k), dict)),
            {"check_keys": sorted(checks.keys()), "checks_ok": {k: (checks.get(k) or {}).get("ok") if isinstance(checks.get(k), dict) else checks.get(k) for k in sorted(checks)}},
            error="P0-COV family check key/flag mismatch",
        )
        o32 = fam.get("order32") if isinstance(fam.get("order32"), dict) else {}
        o96 = fam.get("order96_reference") if isinstance(fam.get("order96_reference"), dict) else {}
        T, k = V.COV_H, 3
        full_dim = T * k
        arrs = {}
        arr_errors = []
        specs = {
            "cov_full": (full_dim, full_dim),
            "cov_lambda": (full_dim, full_dim),
            "cov_cum": (k, k),
            "cov_lambda_cum": (k, k),
            "cov_eta": (T, k, k),
            "eta_variance": (T, k),
            "conditional_noise_diagonal": (full_dim,),
            "mean": (T, k),
        }
        for field, shape in specs.items():
            try:
                a = np.asarray(o32.get(field), dtype=float)
                if a.shape != shape:
                    arr_errors.append({"field": field, "shape": list(a.shape), "expected": list(shape)})
                if not np.isfinite(a).all():
                    arr_errors.append({"field": field, "error": "nonfinite"})
                arrs[field] = a.reshape(-1) if field == "mean" and a.shape == (T, k) else a
            except Exception as exc:
                arr_errors.append({"field": field, "error": f"{type(exc).__name__}: {exc}"})
        cs.add(
            f"{prefix}_order32_shapes_finite_ok",
            bool(o32.get("order") == V.COV_GH_ORDER and len(arr_errors) == 0 and V.all_finite_obj(o32)),
            {"order": o32.get("order"), "errors": arr_errors},
            error="P0-COV order32 shapes/finiteness mismatch",
        )
        o96_errors = []
        specs96 = {
            "cov_full": (full_dim, full_dim),
            "cov_lambda": (full_dim, full_dim),
            "cov_cum": (k, k),
            "cov_lambda_cum": (k, k),
            "mean": (T, k),
        }
        for field, shape in specs96.items():
            try:
                a = np.asarray(o96.get(field), dtype=float)
                if a.shape != shape or not np.isfinite(a).all():
                    o96_errors.append({"field": field, "shape": list(a.shape), "finite": bool(np.isfinite(a).all())})
            except Exception as exc:
                o96_errors.append({"field": field, "error": f"{type(exc).__name__}: {exc}"})
        cs.add(
            f"{prefix}_order96_reference_ok",
            bool(o96.get("order") == V.COV_GH_REF_ORDER and len(o96_errors) == 0 and V.all_finite_obj(o96)),
            {"order": o96.get("order"), "errors": o96_errors},
            error="P0-COV order96 reference missing/nonfinite",
        )
        if len(arr_errors) == 0 and len(o96_errors) == 0:
            cov_full = arrs["cov_full"]
            cov_lam = arrs["cov_lambda"]
            noise_diag = arrs["conditional_noise_diagonal"]
            cov_cum = arrs["cov_cum"]
            lam_cum = arrs["cov_lambda_cum"]
            noise = cov_full - cov_lam
            off_noise = noise.copy()
            np.fill_diagonal(off_noise, 0.0)
            off_max = float(np.max(np.abs(off_noise)))
            diag_diff = float(np.max(np.abs(np.diag(noise) - noise_diag)))
            full_recon_diff = float(np.max(np.abs(cov_full - (cov_lam + np.diag(noise_diag)))))
            lam_blocks = cov_lam.reshape(T, k, T, k)
            lam_cum_calc = lam_blocks.sum(axis=(0, 2))
            noise_cum = noise_diag.reshape(T, k).sum(axis=0)
            cum_calc = lam_cum_calc + np.diag(noise_cum)
            cum_diff = float(np.max(np.abs(cov_cum - cum_calc)))
            lam_cum_diff = float(np.max(np.abs(lam_cum - lam_cum_calc)))
            cum_scale = max(1.0, float(np.max(np.abs(cov_cum))))
            # symmetry/PSD independent recompute
            for mat_name, mat, chk_name in (("full", cov_full, "cov_full"), ("cum", cov_cum, "cov_cum")):
                sym_max = float(np.max(np.abs(mat - mat.T)))
                sym_scale = max(1.0, float(np.max(np.abs(mat))))
                sym_tol = V.COV_SYM_TOL * sym_scale
                eigs = np.linalg.eigvalsh(0.5 * (mat + mat.T))
                min_eig, max_eig = float(eigs[0]), float(eigs[-1])
                psd_tol = V.COV_PSD_TOL * max(1.0, max_eig)
                stored_sym = checks.get(f"{chk_name}_symmetry") if isinstance(checks.get(f"{chk_name}_symmetry"), dict) else {}
                stored_psd = checks.get(f"{chk_name}_psd") if isinstance(checks.get(f"{chk_name}_psd"), dict) else {}
                sym_ok = bool(
                    sym_max <= sym_tol
                    and _close(sym_max, stored_sym.get("max_abs_diff"), atol=1e-12, rtol=1e-10)
                    and stored_sym.get("ok") is True
                    and float(stored_sym.get("tol")) == V.COV_SYM_TOL
                )
                psd_ok = bool(
                    min_eig >= -psd_tol
                    and _close(min_eig, stored_psd.get("min_eig"), atol=1e-10, rtol=1e-10)
                    and _close(max_eig, stored_psd.get("max_eig"), atol=1e-10, rtol=1e-10)
                    and stored_psd.get("ok") is True
                    and float(stored_psd.get("tol")) == V.COV_PSD_TOL
                )
                cs.add(f"{prefix}_{chk_name}_symmetry_ok", sym_ok, {
                    "recomputed_max_abs_diff": _safe(sym_max), "threshold": _safe(sym_tol),
                    "stored_max_abs_diff": _safe(stored_sym.get("max_abs_diff")), "stored_tol": _safe(stored_sym.get("tol")),
                    "stored_ok": stored_sym.get("ok"),
                }, error=f"{fam_name} {chk_name} covariance symmetry check failed")
                cs.add(f"{prefix}_{chk_name}_psd_ok", psd_ok, {
                    "recomputed_min_eig": _safe(min_eig), "recomputed_max_eig": _safe(max_eig),
                    "threshold_min": _safe(-psd_tol), "stored_min_eig": _safe(stored_psd.get("min_eig")),
                    "stored_max_eig": _safe(stored_psd.get("max_eig")), "stored_ok": stored_psd.get("ok"),
                }, error=f"{fam_name} {chk_name} covariance PSD check failed")

            noise_mask = checks.get("noise_mask") if isinstance(checks.get("noise_mask"), dict) else {}
            diag_chk = noise_mask.get("diagonal_matches_noise") if isinstance(noise_mask.get("diagonal_matches_noise"), dict) else {}
            off_chk = noise_mask.get("offdiag") if isinstance(noise_mask.get("offdiag"), dict) else {}
            noise_ok = bool(
                V.COV_NOISE_MASK_TOL == 1e-12
                and np.all(noise_diag >= 0.0)
                and float(np.min(noise_diag)) > 0.0
                and off_max == 0.0
                and diag_diff <= V.COV_NOISE_MASK_TOL * max(1.0, float(np.max(np.abs(noise_diag))))
                and full_recon_diff <= 1e-10 * max(1.0, float(np.max(np.abs(cov_full))))
                and noise_mask.get("ok") is True
                and noise_mask.get("noise_diagonal_finite") is True
                and diag_chk.get("ok") is True
                and off_chk.get("ok") is True
                and off_chk.get("all_zero_exact") is True
                and off_chk.get("n_nonmatching_entries") == full_dim * (full_dim - 1)
                and float(off_chk.get("max_abs_diff")) == 0.0
                and _close(off_chk.get("max_abs_diff"), off_max, atol=0.0, rtol=0.0)
                and float(diag_chk.get("tol")) == V.COV_NOISE_MASK_TOL
            )
            cs.add(f"{prefix}_noise_mask_and_decomposition_ok", noise_ok, {
                "recomputed_offdiag_max_abs": _safe(off_max),
                "recomputed_diag_max_abs_diff": _safe(diag_diff),
                "recomputed_full_reconstruction_max_abs_diff": _safe(full_recon_diff),
                "noise_diag_min": _safe(float(np.min(noise_diag))),
                "stored_offdiag_n": off_chk.get("n_nonmatching_entries"),
                "stored_noise_ok": noise_mask.get("ok"),
            }, error=f"{fam_name} noise mask/decomposition mismatch")
            cum_ok = bool(
                cum_diff <= 1e-10 * cum_scale
                and lam_cum_diff <= 1e-10 * cum_scale
                and cov_full.shape == cov_lam.shape
            )
            cs.add(f"{prefix}_cumulative_decomposition_ok", cum_ok, {
                "cum_reconstruction_max_abs_diff": _safe(cum_diff),
                "lambda_cum_max_abs_diff": _safe(lam_cum_diff),
                "threshold": _safe(1e-10 * cum_scale),
            }, error=f"{fam_name} cumulative covariance decomposition mismatch")

            # diagonal mixture variance
            diag_mix = checks.get("diagonal_mixture_variance") if isinstance(checks.get("diagonal_mixture_variance"), dict) else {}
            diag_mix_ok = False
            mix_rel = float("inf")
            try:
                mix = np.asarray(diag_mix.get("mixture_variance"), dtype=float)
                ana = np.asarray(diag_mix.get("analytic_diagonal"), dtype=float)
                if mix.shape == (T, k) and ana.shape == (T, k) and np.isfinite(mix).all() and np.isfinite(ana).all():
                    denom = np.maximum(np.abs(ana), 1e-300)
                    mix_rel = float(np.max(np.abs(mix - ana) / denom))
                    diag_cov = np.diag(cov_full).reshape(T, k)
                    diag_mix_ok = bool(
                        mix_rel <= V.COV_DIAG_VAR_RTOL
                        and _close(mix_rel, diag_mix.get("max_rel_diff"), atol=1e-12, rtol=1e-10)
                        and float(diag_mix.get("max_abs_diff")) <= V.COV_SYM_TOL
                        and float(diag_mix.get("mixture_mean_max_abs_diff_vs_analytic_mean")) <= V.COV_SYM_TOL
                        and np.max(np.abs(diag_cov - ana)) <= 1e-10 * max(1.0, float(np.max(np.abs(ana))))
                        and diag_mix.get("ok") is True
                    )
            except Exception as exc:
                diag_mix_ok = False
                cs.details[f"{prefix}_diagonal_mixture_variance_ok"] = {"error": f"{type(exc).__name__}: {exc}"}
            cs.add(f"{prefix}_diagonal_mixture_variance_ok", diag_mix_ok, {
                "recomputed_max_rel_diff": _safe(mix_rel),
                "stored_max_rel_diff": _safe(diag_mix.get("max_rel_diff")),
                "stored_max_abs_diff": _safe(diag_mix.get("max_abs_diff")),
                "stored_ok": diag_mix.get("ok"),
            }, error=f"{fam_name} diagonal mixture variance check failed")

            # GH convergence
            gh = checks.get("gh_convergence") if isinstance(checks.get("gh_convergence"), dict) else {}
            gh_ok = bool(
                gh.get("ok") is True
                and gh.get("order") == V.COV_GH_ORDER
                and gh.get("reference_order") == V.COV_GH_REF_ORDER
                and gh.get("full_ok") is True
                and gh.get("cum_ok") is True
                and gh.get("mean_ok") is True
                and float(gh.get("full_threshold")) == V.COV_GH_REL_FROB_TOL
                and float(gh.get("cum_threshold")) == V.COV_GH_REL_FROB_TOL
                and float(gh.get("mean_threshold")) == V.COV_GH_MEAN_TOL
                and float(gh.get("full_rel_frob")) <= V.COV_GH_REL_FROB_TOL
                and float(gh.get("cum_rel_frob")) <= V.COV_GH_REL_FROB_TOL
                and float(gh.get("mean_max_abs_diff")) <= V.COV_GH_MEAN_TOL
                and V.all_finite_obj(gh)
            )
            cs.add(f"{prefix}_gh_convergence_ok", gh_ok, {
                "full_rel_frob": _safe(gh.get("full_rel_frob")), "cum_rel_frob": _safe(gh.get("cum_rel_frob")),
                "mean_max_abs_diff": _safe(gh.get("mean_max_abs_diff")), "order": gh.get("order"),
                "reference_order": gh.get("reference_order"),
                "thresholds": {"full": _safe(gh.get("full_threshold")), "cum": _safe(gh.get("cum_threshold")), "mean": _safe(gh.get("mean_threshold"))},
            }, error=f"{fam_name} GH convergence check failed")

            # Monte Carlo check (no dropped/nonfinite samples; fixed seed/N)
            mc = checks.get("mc") if isinstance(checks.get("mc"), dict) else {}
            mc_ok = False
            mc_aux = {}
            try:
                sample_cov = np.asarray(mc.get("sample_cov"), dtype=float)
                sample_cum = np.asarray(mc.get("sample_cum_cov"), dtype=float)
                ana_cov = np.asarray(mc.get("analytic_cov"), dtype=float)
                ana_cum = np.asarray(mc.get("analytic_cum_cov"), dtype=float)
                sample_mean = np.asarray(mc.get("sample_mean"), dtype=float)
                ana_mean = np.asarray(mc.get("analytic_mean"), dtype=float)
                norm_calc = float(np.max(np.abs(sample_mean - ana_mean) / np.maximum(1.0, np.abs(ana_mean))))
                abs_calc = float(np.max(np.abs(sample_mean - ana_mean)))
                sample_sym = float(np.max(np.abs(sample_cov - sample_cov.T)))
                sample_cum_sym = float(np.max(np.abs(sample_cum - sample_cum.T)))
                cov_diff = float(np.max(np.abs(ana_cov - cov_full)))
                cum_diff_mc = float(np.max(np.abs(ana_cum - cov_cum)))
                mean_diff = float(np.max(np.abs(ana_mean - arrs["mean"])))
                mc_aux = {
                    "normalized_mean_recomputed": _safe(norm_calc),
                    "mean_abs_diff_recomputed": _safe(abs_calc),
                    "sample_cov_symmetry": _safe(sample_sym),
                    "sample_cum_symmetry": _safe(sample_cum_sym),
                    "analytic_cov_vs_order32": _safe(cov_diff),
                    "analytic_cum_vs_order32": _safe(cum_diff_mc),
                    "analytic_mean_vs_order32": _safe(mean_diff),
                }
                mc_ok = bool(
                    mc.get("ok") is True
                    and mc.get("all_finite") is True
                    and mc.get("N") == V.COV_MC_N
                    and mc.get("n_samples") == V.COV_MC_N
                    and mc.get("seed") == V.COV_MC_SEED
                    and mc.get("ddof") == 0
                    and mc.get("dropped_samples") == 0
                    and mc.get("nonfinite_samples") == 0
                    and mc.get("full_ok") is True and mc.get("cum_ok") is True and mc.get("mean_ok") is True
                    and float(mc.get("full_threshold")) == V.COV_MC_FULL_REL_FROB_TOL
                    and float(mc.get("cum_threshold")) == V.COV_MC_CUM_REL_FROB_TOL
                    and float(mc.get("mean_threshold")) == V.COV_MC_MEAN_NORM_TOL
                    and float(mc.get("full_rel_frob")) <= V.COV_MC_FULL_REL_FROB_TOL
                    and float(mc.get("cum_rel_frob")) <= V.COV_MC_CUM_REL_FROB_TOL
                    and float(mc.get("mean_normalized_max")) <= V.COV_MC_MEAN_NORM_TOL
                    and _close(mc.get("mean_normalized_max"), norm_calc, atol=1e-12, rtol=1e-10)
                    and _close(mc.get("mean_max_abs_diff"), abs_calc, atol=1e-12, rtol=1e-10)
                    and sample_cov.shape == (full_dim, full_dim)
                    and sample_cum.shape == (k, k)
                    and ana_cov.shape == (full_dim, full_dim)
                    and ana_cum.shape == (k, k)
                    and sample_mean.shape == (full_dim,)
                    and ana_mean.shape == (full_dim,)
                    and np.isfinite(sample_cov).all() and np.isfinite(sample_cum).all()
                    and np.isfinite(sample_mean).all()
                    and sample_sym <= V.COV_SYM_TOL * max(1.0, float(np.max(np.abs(sample_cov))))
                    and sample_cum_sym <= V.COV_SYM_TOL * max(1.0, float(np.max(np.abs(sample_cum))))
                    and cov_diff <= 1e-10 * max(1.0, float(np.max(np.abs(cov_full))))
                    and cum_diff_mc <= 1e-10 * max(1.0, float(np.max(np.abs(cov_cum))))
                    and mean_diff <= 1e-10 * max(1.0, float(np.max(np.abs(arrs["mean"]))))
                    and V.all_finite_obj(mc)
                )
            except Exception as exc:
                mc_ok = False
                mc_aux["error"] = f"{type(exc).__name__}: {exc}"
            cs.add(f"{prefix}_mc_ok", mc_ok, {
                "N": mc.get("N"), "seed": mc.get("seed"), "ddof": mc.get("ddof"),
                "dropped_samples": mc.get("dropped_samples"), "nonfinite_samples": mc.get("nonfinite_samples"),
                "full_rel_frob": _safe(mc.get("full_rel_frob")), "cum_rel_frob": _safe(mc.get("cum_rel_frob")),
                "mean_normalized_max": _safe(mc.get("mean_normalized_max")),
                "thresholds": {"full": _safe(mc.get("full_threshold")), "cum": _safe(mc.get("cum_threshold")), "mean": _safe(mc.get("mean_threshold"))},
                "aux": mc_aux,
            }, error=f"{fam_name} Monte Carlo covariance check failed")

            # explicit integration mapping counts (must be preserved, not silently clipped)
            diag32 = o32.get("diagnostics") if isinstance(o32.get("diagnostics"), dict) else {}
            diag96 = o96.get("diagnostics") if isinstance(o96.get("diagnostics"), dict) else {}
            rho_ok = True
            rho_details = {}
            for tag, diag in (("order32", diag32), ("order96", diag96)):
                vals = {
                    "rho_abs_gt1_count": diag.get("rho_abs_gt1_count"),
                    "rho_clip_count_gt_1e_12": diag.get("rho_clip_count_gt_1e_12"),
                    "rho_max_abs_raw": _safe(diag.get("rho_max_abs_raw")),
                    "rho_max_abs_excess": _safe(diag.get("rho_max_abs_excess")),
                    "rho_clip_policy": diag.get("rho_clip_policy"),
                    "negative_eta_variance_count": diag.get("negative_eta_variance_count"),
                }
                rho_details[tag] = vals
                if not (
                    diag.get("rho_abs_gt1_count") == 6
                    and diag.get("rho_clip_count_gt_1e_12") == 0
                    and _close(diag.get("rho_max_abs_raw"), 1.0000000000000002, atol=1e-15, rtol=0.0)
                    and _close(diag.get("rho_max_abs_excess"), 2.220446049250313e-16, atol=1e-18, rtol=0.0)
                    and isinstance(diag.get("rho_clip_policy"), str) and bool(diag.get("rho_clip_policy"))
                    and diag.get("negative_eta_variance_count") == 0
                    and V.all_finite_obj(diag)
                ):
                    rho_ok = False
            cs.add(f"{prefix}_rho_integration_mapping_preserved_ok", rho_ok and len(arr_errors) == 0 and len(o96_errors) == 0, rho_details, error=f"{fam_name} explicit rho integration counts/policy changed")

    # v1 G preservation record in cov artifact
    v1gp = data.get("v1_g_preserved") if isinstance(data.get("v1_g_preserved"), dict) else {}
    cs.add(
        "cov_v1_g_preserved_ok",
        bool(
            v1gp.get("ok") is True
            and v1gp.get("all_finite") is True
            and v1gp.get("path") == REL_V1_G
            and v1gp.get("schema") == "magi_hg.etgi_v1.g_eval.v1"
            and v1gp.get("expected_frozen_sha256") == V1_G_SHA
            and v1gp.get("sha256_before") == V1_G_SHA
            and v1gp.get("sha256_after") == V1_G_SHA
            and v1gp.get("sha_matches_frozen") is True
            and v1gp.get("blocked_by_f_gate") is True
            and v1gp.get("gates") == {"all_ok": False, "blocked_by_f_gate": True}
            and v1gp.get("g_gate_pass") is False
            and v1gp.get("still_blocked") is True
            and v1gp.get("promotion") == "none"
            and v1gp.get("scored") is False
            and v1gp.get("real_panel_joint_fit_authorized") is False
            and v1gp.get("real_panel_joint_fit_executed") is False
        ),
        {"v1_g_preserved": v1gp},
        error="v1 G preservation record mismatch",
    )
    comp = data.get("compliance") if isinstance(data.get("compliance"), dict) else {}
    req_comp = (
        "no_mc_sample_drop", "no_p1_p2", "no_promotion", "no_real_panel_joint_fit",
        "no_silent_sample_or_cov_clip", "no_v1_rewrite", "rho_clip_explicit_integration_mapping",
        "v1_g_still_blocked", "v1_unchanged",
    )
    cs.add(
        "cov_compliance_ok",
        all(comp.get(k) is True for k in req_comp) and comp.get("scored") is False,
        {"compliance": comp, "required": list(req_comp)},
        error="P0-COV compliance flags mismatch",
    )
    cs.add(
        "cov_v1_g_still_blocked_ok",
        bool(
            data.get("v1_preserved_failed") is True
            and v1gp.get("still_blocked") is True
            and v1gp.get("g_gate_pass") is False
        ),
        {"v1_preserved_failed": data.get("v1_preserved_failed")},
    )
    return cs.result()


def _assess_surface() -> dict:
    cs = _Checks("V2-SURFACE")
    allowed_docs = {"MAGI_HG_ETGI_V2_DESIGN.zh-CN.md", "MAGI_HG_ETGI_V2_EXPERIMENT_PLAN.zh-CN.md"}
    docs_dir = V.ROOT / "docs"
    actual_docs = sorted(p.name for p in docs_dir.glob("MAGI_HG_ETGI_V2*") if p.is_file()) if docs_dir.is_dir() else []
    cs.add("v2_docs_exact", actual_docs == sorted(allowed_docs), {"actual": actual_docs, "expected": sorted(allowed_docs)})
    allowed_modules = {
        "etgi_v2_common.py", "etgi_v2_laplace.py", "etgi_v2_p0_link.py", "etgi_v2_p0_grad.py",
        "etgi_v2_g_eval.py", "etgi_v2_score.py",
    }
    mod_dir = V.ROOT / "experiments/magi_hg_round"
    actual_modules = sorted(p.name for p in mod_dir.glob("etgi_v2*") if p.is_file()) if mod_dir.is_dir() else []
    cs.add("v2_modules_exact", actual_modules == sorted(allowed_modules), {"actual": actual_modules, "expected": sorted(allowed_modules)})
    scripts_dir = V.ROOT / "scripts"
    allowed_scripts = {"magi_hg_etgi_v2_freeze_protocol.py"}
    actual_scripts = sorted(p.name for p in scripts_dir.glob("magi_hg_etgi_v2*") if p.is_file()) if scripts_dir.is_dir() else []
    cs.add("v2_scripts_exact", actual_scripts == sorted(allowed_scripts), {"actual": actual_scripts, "expected": sorted(allowed_scripts)})
    results_dir = V.ROOT / "results/magi_hg"
    allowed_results = {
        "etgi_v2_protocol.json", "etgi_v2_p0_link.json", "etgi_v2_p0_grad.json",
        "etgi_v2_g_eval.json", "etgi_v2_p0_score.json", "etgi_v2_validation.json",
    }
    required_results = {"etgi_v2_protocol.json", "etgi_v2_p0_link.json", "etgi_v2_p0_grad.json", "etgi_v2_g_eval.json"}
    actual_results = sorted(p.name for p in results_dir.glob("etgi_v2*") if p.is_file()) if results_dir.is_dir() else []
    unexpected = sorted(set(actual_results) - allowed_results)
    missing = sorted(required_results - set(actual_results))
    bad_suffix = [n for n in actual_results if Path(n).suffix in {".npz", ".tmp", ".pyc"}]
    cs.add(
        "v2_results_only_allowed_and_required_present",
        bool(not unexpected and not missing and not bad_suffix),
        {"actual": actual_results, "unexpected": unexpected, "missing_required": missing, "bad_suffix": bad_suffix},
        error="unexpected or missing v2 result artifacts",
    )
    cs.add("no_temp_artifacts", not bad_suffix, {"bad_suffix": bad_suffix})
    return cs.result()


def _assess_no_p1_p2(proto: dict, docs: dict, surface: dict) -> dict:
    cs = _Checks("NO-P1-P2")
    cs.add(
        "protocol_p1_p2_flags_false",
        bool(proto.get("p1_authorized") is False and proto.get("p2_authorized") is False and proto.get("p1_p2_executed") is False),
        {"p1_authorized": proto.get("p1_authorized"), "p2_authorized": proto.get("p2_authorized"), "p1_p2_executed": proto.get("p1_p2_executed")},
    )
    pcomp = proto.get("compliance") if isinstance(proto.get("compliance"), dict) else {}
    cs.add("protocol_compliance_no_p1_p2", pcomp.get("no_p1_p2") is True, {"compliance": pcomp})
    bad_flags = []
    bad_comp = []
    for name, doc in docs.items():
        if not isinstance(doc, dict):
            continue
        for hit in _walk_named_values(doc, {"p1_authorized", "p2_authorized", "p1_p2_executed"}):
            if hit["value"] is not False:
                bad_flags.append({"artifact": name, **hit})
        comp = doc.get("compliance")
        if isinstance(comp, dict) and comp.get("no_p1_p2") is not True:
            bad_comp.append({"artifact": name, "no_p1_p2": comp.get("no_p1_p2")})
    cs.add("artifacts_no_p1_p2_flags_ok", not bad_flags and not bad_comp, {"bad_flags": bad_flags[:20], "bad_compliance": bad_comp})
    cs.add(
        "v2_surface_no_p1_p2_artifacts",
        bool(surface.get("checks", {}).get("v2_results_only_allowed_and_required_present") is True and surface.get("checks", {}).get("v2_modules_exact") is True and surface.get("checks", {}).get("no_temp_artifacts") is True),
        {"surface_checks": surface.get("checks"), "unexpected": surface.get("details", {}).get("v2_results_only_allowed_and_required_present", {}).get("unexpected")},
        error="unexpected v2 artifact/module would violate no-P1/P2 surface",
    )
    return cs.result()


def _assess_no_real_panel(proto: dict, docs: dict, surface: dict) -> dict:
    cs = _Checks("NO-REAL-PANEL-JOINT-FIT")
    cs.add(
        "protocol_real_panel_flags_false",
        bool(proto.get("real_panel_joint_fit_authorized") is False and proto.get("real_panel_joint_fit_executed") is False),
        {"authorized": proto.get("real_panel_joint_fit_authorized"), "executed": proto.get("real_panel_joint_fit_executed")},
    )
    pcomp = proto.get("compliance") if isinstance(proto.get("compliance"), dict) else {}
    cs.add("protocol_compliance_no_real_panel", pcomp.get("no_real_panel_joint_fit") is True, {"compliance": pcomp})
    bad_flags = []
    bad_comp = []
    for name, doc in docs.items():
        if not isinstance(doc, dict):
            continue
        for hit in _walk_named_values(doc, {"real_panel_joint_fit_authorized", "real_panel_joint_fit_executed"}):
            if hit["value"] is not False:
                bad_flags.append({"artifact": name, **hit})
        comp = doc.get("compliance")
        if isinstance(comp, dict) and comp.get("no_real_panel_joint_fit") is not True:
            bad_comp.append({"artifact": name, "no_real_panel_joint_fit": comp.get("no_real_panel_joint_fit")})
    cs.add("artifacts_no_real_panel_flags_ok", not bad_flags and not bad_comp, {"bad_flags": bad_flags[:20], "bad_compliance": bad_comp})
    cs.add("v2_surface_no_unexpected_real_panel_artifacts", surface.get("checks", {}).get("v2_results_only_allowed_and_required_present") is True, {"surface_checks": surface.get("checks")})
    return cs.result()


def _assess_no_promotion(proto: dict, docs: dict, surface: dict) -> dict:
    cs = _Checks("NO-PROMOTION")
    cs.add(
        "protocol_no_promotion_flags_ok",
        bool(proto.get("scored") is False and proto.get("promotion") == "none"),
        {"scored": proto.get("scored"), "promotion": proto.get("promotion")},
    )
    pcomp = proto.get("compliance") if isinstance(proto.get("compliance"), dict) else {}
    cs.add("protocol_compliance_no_promotion", pcomp.get("no_promotion_this_round") is True, {"compliance": pcomp})
    bad_scored = []
    bad_promo = []
    bad_comp = []
    for name, doc in docs.items():
        if not isinstance(doc, dict):
            continue
        for hit in _walk_named_values(doc, {"scored"}):
            if hit["value"] is not False:
                bad_scored.append({"artifact": name, **hit})
        for hit in _walk_named_values(doc, {"promotion"}):
            if isinstance(hit["value"], str) and hit["value"] != "none":
                bad_promo.append({"artifact": name, **hit})
        comp = doc.get("compliance")
        if isinstance(comp, dict):
            no_promo = comp.get("no_promotion", comp.get("no_promotion_this_round"))
            if no_promo is False:
                bad_comp.append({"artifact": name, "no_promotion": no_promo})
    cs.add("artifacts_no_promotion_flags_ok", not bad_scored and not bad_promo and not bad_comp, {
        "bad_scored": bad_scored[:20], "bad_promotion": bad_promo[:20], "bad_compliance": bad_comp,
    })
    cs.add(
        "score_protocol_gate_context_no_promotion",
        bool(proto.get("scored") is False and proto.get("promotion") == "none" and proto.get("real_panel_joint_fit_executed") is False),
        None,
    )
    return cs.result()


def assess() -> dict:
    proto_ctx, pctx = V.protocol_context()
    proto = proto_ctx if isinstance(proto_ctx, dict) else {}
    base_paths = _base_paths(proto)
    snap_before = _snapshot(base_paths)
    pscan, pdata = _scan_file(REL_PROTOCOL)
    # Use the scanned document for provenance checks when parseable; context loader
    # already verified the protocol body hash and design SHA.
    proto_doc = pdata if isinstance(pdata, dict) else proto
    const_res = _assess_constants(proto_doc)
    proto_res = _assess_protocol(proto_doc, pctx, pscan)
    v1_res = _assess_v1(proto_doc, snap_before)

    link_scan, link_doc = _scan_file(REL_LINK)
    grad_scan, grad_doc = _scan_file(REL_GRAD)
    g_scan, g_doc = _scan_file(REL_G)

    link_res = _assess_link(link_scan, link_doc, proto_doc, pctx)
    synth_res = _assess_synth(grad_scan, grad_doc, proto_doc, pctx)
    zfm_res = _assess_zfm(grad_scan, grad_doc, proto_doc, pctx)
    cov_res = _assess_cov(g_scan, g_doc, proto_doc, pctx)
    surface = _assess_surface()
    scan_docs = {
        "protocol": proto_doc,
        "link": link_doc,
        "grad": grad_doc,
        "g_eval": g_doc,
    }
    no_p1 = _assess_no_p1_p2(proto_doc, scan_docs, surface)
    no_real = _assess_no_real_panel(proto_doc, scan_docs, surface)
    no_prom = _assess_no_promotion(proto_doc, scan_docs, surface)

    snap_after = _snapshot(base_paths)
    unchanged = snap_before == snap_after
    snap_diff = _snapshot_diff(snap_before, snap_after)

    raw_entries = [pscan, link_scan, grad_scan, g_scan]
    raw_nonfinite_count = sum(int(e.get("raw_nonfinite_count") or 0) for e in raw_entries)
    raw_paths = [e["path"] for e in raw_entries if (e.get("raw_nonfinite_count") or 0) > 0]
    parse_error_paths = [e["path"] for e in raw_entries if e.get("parse_ok") is not True]
    raw_scan_all_strict = bool(
        all(e.get("strict_finite") is True for e in raw_entries)
        and raw_nonfinite_count == 0
        and not parse_error_paths
    )
    all_artifact_finite_ok = bool(
        raw_scan_all_strict
        and all(isinstance(d, dict) and d.get("all_finite") is True for d in (proto_doc, link_doc, grad_doc, g_doc))
        and all(scan.get("all_finite_recursive") is True for scan in raw_entries)
    )
    scan_summary = [
        {
            "path": e.get("path"),
            "exists": e.get("exists"),
            "sha256": e.get("sha256"),
            "bytes": e.get("bytes"),
            "parse_ok": e.get("parse_ok"),
            "parse_error": e.get("parse_error"),
            "parse_constant_rejected": e.get("parse_constant_rejected"),
            "raw_nonfinite_count": e.get("raw_nonfinite_count"),
            "raw_nonfinite_matches": e.get("raw_nonfinite_matches"),
            "all_finite_recursive": e.get("all_finite_recursive"),
            "strict_finite": e.get("strict_finite"),
        }
        for e in raw_entries
    ]

    gate_results = {
        "V1-PRESERVE": v1_res,
        "P0-LINK": link_res,
        "P0-GRAD-SYNTH": synth_res,
        "P0-GRAD-ZFM": zfm_res,
        "P0-COV": cov_res,
    }
    gates_prior = {name: bool(gate_results[name]["pass"]) for name in GATE_ORDER[:-1]}
    global_checks = {
        "protocol_checks_all_ok": bool(proto_res["pass"]),
        "constants_checks_all_ok": bool(const_res["pass"]),
        "v2_surface_ok": bool(surface["pass"]),
        "raw_scans_strict_finite_ok": raw_scan_all_strict,
        "inputs_unchanged_during_assessment": unchanged,
        "no_p1_p2_ok": bool(no_p1["pass"]),
        "no_real_panel_joint_fit_ok": bool(no_real["pass"]),
        "no_promotion_ok": bool(no_prom["pass"]),
    }
    base_errors = []
    for res in (proto_res, const_res, v1_res, link_res, synth_res, zfm_res, cov_res, surface, no_p1, no_real, no_prom):
        base_errors.extend(res.get("errors", []))
    if not unchanged:
        base_errors.append(f"V2-PROVENANCE: input files changed during assessment: {snap_diff}")
    if raw_nonfinite_count > 0:
        base_errors.append(f"RAW-NONFINITE: raw token count={raw_nonfinite_count}, paths={raw_paths}")
    if parse_error_paths:
        base_errors.append(f"RAW-PARSE: parse errors in {parse_error_paths}")
    base_errors = list(dict.fromkeys(base_errors))

    p0_checks = {
        "prereq_gates_all_true": all(gates_prior.values()),
        "structural_and_global_checks_ok": all(global_checks.values()),
        "errors_empty": len(base_errors) == 0,
    }
    p0_ok = all(p0_checks.values())
    all_gates = dict(gates_prior)
    all_gates["P0-SCORE"] = bool(p0_ok)
    failed_gates = [g for g in GATE_ORDER if not all_gates[g]]
    gate_pass = len(failed_gates) == 0
    p0_gates_out = {}
    for name in GATE_ORDER[:-1]:
        p0_gates_out[name] = gate_results[name]
    p0_gates_out["P0-SCORE"] = {
        "name": "P0-SCORE",
        "pass": bool(p0_ok),
        "checks": p0_checks,
        "details": {"gate_results": gates_prior, "global_checks": global_checks},
        "errors": [] if p0_ok else list(base_errors),
    }

    artifacts = {
        "protocol": _artifact_scan_summary(pscan, proto_doc),
        "link": _artifact_scan_summary(link_scan, link_doc),
        "grad": _artifact_scan_summary(grad_scan, grad_doc),
        "g_eval": _artifact_scan_summary(g_scan, g_doc),
    }
    # deterministic strip fields that do not exist on protocol/link? keep common schema
    for k in ("protocol", "link", "grad", "g_eval"):
        artifacts[k]["raw_nonfinite_matches"] = artifacts[k].get("raw_nonfinite_matches") or []
    artifacts["protocol"]["protocol_body_sha256"] = proto_doc.get("protocol_sha256")
    artifacts["protocol"]["protocol_file_sha256"] = pctx.get("protocol_file_sha256")
    artifacts["protocol"]["frozen_checks_all_ok"] = (proto_doc.get("frozen_checks") or {}).get("all_ok") if isinstance(proto_doc.get("frozen_checks"), dict) else None
    artifacts["link"]["gate_pass_bool"] = link_doc.get("link_gate_pass") if isinstance(link_doc, dict) else None
    artifacts["grad"]["gate_pass_bool"] = grad_doc.get("grad_gate_pass") if isinstance(grad_doc, dict) else None
    artifacts["g_eval"]["gate_pass_bool"] = g_doc.get("cov_gate_pass") if isinstance(g_doc, dict) else None

    design_actual = V.sha_file(V.ROOT / V.DESIGN_DOC)
    plan_actual = V.sha_file(V.ROOT / V.PLAN_DOC)
    actual_proto_body = pctx.get("checks", {}).get("protocol_body_sha256")
    actual_proto_file = pctx.get("protocol_file_sha256")
    frozen_checks = {
        "all_ok": bool(
            proto_res["pass"]
            and const_res["pass"]
            and v1_res["pass"]
            and surface["pass"]
            and design_actual == V.EXPECTED_DESIGN_SHA
            and plan_actual == V.EXPECTED_PLAN_SHA
            and unchanged
        ),
        "protocol_sha256": actual_proto_body,
        "protocol_file_sha256": actual_proto_file,
        "design_sha256": design_actual,
        "design_expected_sha256": V.EXPECTED_DESIGN_SHA,
        "design_sha_ok": bool(design_actual == V.EXPECTED_DESIGN_SHA and proto_doc.get("design_sha256") == design_actual),
        "plan_sha256": plan_actual,
        "plan_expected_sha256": V.EXPECTED_PLAN_SHA,
        "plan_sha_ok": bool(plan_actual == V.EXPECTED_PLAN_SHA and proto_doc.get("plan_sha256") == plan_actual),
        "protocol_checks_all_ok": bool(proto_res["pass"]),
        "constants_checks_all_ok": bool(const_res["pass"]),
        "v1_preserved": bool(v1_res["pass"]),
        "v1_frozen_count": len(proto_doc.get("v1_frozen", {})) if isinstance(proto_doc.get("v1_frozen"), dict) else None,
        "historical_frozen_count": len(proto_doc.get("historical_frozen", {})) if isinstance(proto_doc.get("historical_frozen"), dict) else None,
        "historical_fails_checked": len(proto_doc.get("historical_fails", {})) if isinstance(proto_doc.get("historical_fails"), dict) else None,
        "v1_score_fail_preserved": bool(v1_res["checks"].get("v1_score_fail_flags_ok") and v1_res["checks"].get("v1_score_gates_exact")),
        "v1_g_still_blocked": bool(v1_res["checks"].get("v1_g_still_blocked_ok")),
        "v1_zfm_cell_sha256": snap_before.get(REL_V1_ZFM_CELL),
        "inputs_unchanged_during_assessment": unchanged,
        "input_files_sha256": snap_before,
        "v2_surface_ok": bool(surface["pass"]),
    }
    frozen_checks["all_ok"] = bool(
        frozen_checks["all_ok"]
        and frozen_checks["design_sha_ok"]
        and frozen_checks["plan_sha_ok"]
        and frozen_checks["v1_score_fail_preserved"]
        and frozen_checks["v1_g_still_blocked"]
    )

    compliance_summary = {
        "protocol_compliance": proto_doc.get("compliance"),
        "link_compliance": link_doc.get("compliance") if isinstance(link_doc, dict) else None,
        "grad_compliance": grad_doc.get("compliance") if isinstance(grad_doc, dict) else None,
        "cov_compliance": g_doc.get("compliance") if isinstance(g_doc, dict) else None,
        "no_p1_p2": bool(no_p1["pass"]),
        "no_real_panel_joint_fit": bool(no_real["pass"]),
        "no_promotion": bool(no_prom["pass"]),
        "v1_preserved": bool(v1_res["pass"]),
        "all_prior_p0_gates_pass": bool(all(gates_prior.values())),
    }
    summary = {
        "schema": V.SCHEMA_SCORE,
        "protocol_sha256": actual_proto_body,
        "protocol_file_sha256": actual_proto_file,
        "design_sha256": design_actual,
        "plan_sha256": plan_actual,
        "baseline_commit": BASELINE_COMMIT,
        "status_text": V.STATUS_TEXT,
        "same_mice_caveat": V.SAME_MICE_CAVEAT,
        "g_dev_caveat": V.G_DEV_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "v1_preserved_failed": True,
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "gate_order": list(GATE_ORDER),
        "gates": dict(all_gates),
        "p0_gates": p0_gates_out,
        "gate_pass": bool(gate_pass),
        "all_gates_true": bool(gate_pass),
        "all_p0_gates_pass": bool(gate_pass),
        "failed_gates": list(failed_gates),
        "p0_score_preconditions": bool(p0_ok),
        "v1_preserved_ok": bool(v1_res["pass"]),
        "v1_preservation": v1_res.get("summary"),
        "artifacts": artifacts,
        "raw_nonfinite_count": int(raw_nonfinite_count),
        "raw_nonfinite_paths": raw_paths,
        "raw_parse_error_paths": parse_error_paths,
        "raw_nonfinite_scan": scan_summary,
        "raw_scan_all_strict_ok": bool(raw_scan_all_strict),
        "all_artifacts_finite": bool(all_artifact_finite_ok),
        "all_finite": bool(all_artifact_finite_ok),
        "protocol_checks": proto_res,
        "constants_checks": const_res,
        "frozen_checks": frozen_checks,
        "v2_surface": surface,
        "no_p1_p2": no_p1,
        "no_real_panel_joint_fit": no_real,
        "no_promotion": no_prom,
        "compliance": compliance_summary,
        "inputs_unchanged_during_assessment": bool(unchanged),
        "input_files_sha256": snap_before,
        "errors": list(base_errors),
    }
    return summary


def _score_self_checks(out: dict) -> dict:
    gates = out.get("gates") if isinstance(out.get("gates"), dict) else {}
    p0_gates = out.get("p0_gates") if isinstance(out.get("p0_gates"), dict) else {}
    gate_values = {g: bool(gates.get(g)) for g in GATE_ORDER}
    p0_gate_values = {g: bool((p0_gates.get(g) or {}).get("pass")) if isinstance(p0_gates.get(g), dict) else False for g in GATE_ORDER}
    failed_calc = [g for g in GATE_ORDER if not gate_values[g]]
    checks = {
        "schema_ok": out.get("schema") == V.SCHEMA_SCORE,
        "required_top_fields_present": all(k in out for k in V.REQUIRED_TOP),
        "header_flags_ok": bool(
            out.get("real_panel_joint_fit_authorized") is False
            and out.get("real_panel_joint_fit_executed") is False
            and out.get("scored") is False
            and out.get("promotion") == "none"
            and out.get("v1_preserved_failed") is True
            and out.get("same_mice_caveat") == V.SAME_MICE_CAVEAT
            and out.get("g_dev_caveat") == V.G_DEV_CAVEAT
        ),
        "gate_order_ok": out.get("gate_order") == GATE_ORDER,
        "gates_keys_exact": set(gates.keys()) == set(GATE_ORDER),
        "p0_gates_keys_exact": set(p0_gates.keys()) == set(GATE_ORDER),
        "gate_booleans_consistent": bool(
            gate_values == p0_gate_values
            and out.get("gate_pass") == all(gate_values.values())
            and out.get("all_gates_true") == out.get("gate_pass")
            and out.get("all_p0_gates_pass") == out.get("gate_pass")
            and out.get("failed_gates") == failed_calc
        ),
        "p0_score_preconditions_true": out.get("p0_score_preconditions") is True,
        "v1_preserved_ok_true": out.get("v1_preserved_ok") is True,
        "frozen_checks_all_ok_true": isinstance(out.get("frozen_checks"), dict) and out["frozen_checks"].get("all_ok") is True,
        "all_finite_true": out.get("all_finite") is True,
        "raw_nonfinite_count_zero": out.get("raw_nonfinite_count") == 0,
        "raw_scan_all_strict_ok_true": out.get("raw_scan_all_strict_ok") is True,
        "all_artifacts_finite_true": out.get("all_artifacts_finite") is True,
        "protocol_checks_ok": isinstance(out.get("protocol_checks"), dict) and out["protocol_checks"].get("pass") is True,
        "constants_checks_ok": isinstance(out.get("constants_checks"), dict) and out["constants_checks"].get("pass") is True,
        "v2_surface_ok": isinstance(out.get("v2_surface"), dict) and out["v2_surface"].get("pass") is True,
        "no_p1_p2_ok": isinstance(out.get("no_p1_p2"), dict) and out["no_p1_p2"].get("pass") is True,
        "no_real_panel_joint_fit_ok": isinstance(out.get("no_real_panel_joint_fit"), dict) and out["no_real_panel_joint_fit"].get("pass") is True,
        "no_promotion_ok": isinstance(out.get("no_promotion"), dict) and out["no_promotion"].get("pass") is True,
        "errors_empty": out.get("errors") == [],
    }
    bool_checks = {k: bool(v) for k, v in checks.items()}
    return bool_checks


def run_formal() -> dict:
    t0 = time.time()
    summary = assess()
    out = V.artifact_header(V.SCHEMA_SCORE)
    out.update({
        "module": "experiments.magi_hg_round.etgi_v2_score",
        "mode": "formal",
        "v2_version": "v2",
        "gate_order": list(GATE_ORDER),
        "v2_create_only": True,
        "v1_immutable": True,
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "runtime_seconds_prewrite": None,
    })
    for k in (
        "protocol_sha256", "protocol_file_sha256", "design_sha256", "plan_sha256", "baseline_commit",
        "status_text", "same_mice_caveat", "g_dev_caveat",
        "real_panel_joint_fit_authorized", "real_panel_joint_fit_executed", "scored", "promotion",
        "v1_preserved_failed", "gates", "p0_gates", "gate_pass", "all_gates_true",
        "all_p0_gates_pass", "failed_gates", "p0_score_preconditions", "v1_preserved_ok",
        "v1_preservation", "artifacts", "raw_nonfinite_count", "raw_nonfinite_paths",
        "raw_parse_error_paths", "raw_nonfinite_scan", "raw_scan_all_strict_ok",
        "all_artifacts_finite", "all_finite", "protocol_checks", "constants_checks",
        "frozen_checks", "v2_surface", "no_p1_p2", "no_real_panel_joint_fit",
        "no_promotion", "compliance", "inputs_unchanged_during_assessment",
        "input_files_sha256", "errors",
    ):
        if k in summary:
            out[k] = summary[k]
    out["all_finite"] = bool(summary.get("all_finite") and V.all_finite_obj(summary))
    out["score_checks"] = {}
    self_checks = _score_self_checks(out)
    pre_finite = _self_finite(out)
    self_checks["score_self_prewrite_finite"] = bool(pre_finite)
    if not pre_finite:
        out["all_finite"] = False
        self_checks["all_finite_true"] = False
    out["score_checks"] = self_checks
    failed_self = [k for k, v in self_checks.items() if v is not True]
    if failed_self:
        out["gates"] = dict(out.get("gates") or {})
        out["gates"]["P0-SCORE"] = False
        out["p0_gates"] = dict(out.get("p0_gates") or {})
        p0s = dict(out["p0_gates"].get("P0-SCORE") or {})
        p0s["pass"] = False
        p0s["errors"] = list(p0s.get("errors") or []) + [f"P0-SCORE:self_check:{k}" for k in failed_self]
        out["p0_gates"]["P0-SCORE"] = p0s
        out["gate_pass"] = False
        out["all_gates_true"] = False
        out["all_p0_gates_pass"] = False
        out["failed_gates"] = [g for g in GATE_ORDER if not (out.get("gates") or {}).get(g)]
        out["errors"] = list(out.get("errors") or []) + [f"P0-SCORE:self_check:{k}" for k in failed_self]
    out["runtime_seconds_prewrite"] = float(time.time() - t0)
    out["runtime_seconds"] = out["runtime_seconds_prewrite"]
    # Final strict-finite guard before writing; never write NaN/Infinity.
    if not _self_finite(out):
        raise RuntimeError("refusing to write non-finite score artifact")
    V.write_json(V.SCORE_PATH, out)
    return out


def run_validate() -> dict:
    t0 = time.time()
    proto_ctx, pctx = V.protocol_context()
    proto = proto_ctx if isinstance(proto_ctx, dict) else {}
    base_paths = _base_paths(proto)
    validation_paths = sorted(set(base_paths) | {REL_SCORE})
    snap_before = _snapshot(validation_paths)
    score_scan, score_data = _scan_file(REL_SCORE)
    summary = assess()
    snap_after_assess = _snapshot(validation_paths)
    unchanged_assess = snap_before == snap_after_assess
    unchanged_diff = _snapshot_diff(snap_before, snap_after_assess)

    cs = _Checks("VALIDATION")
    score = score_data if isinstance(score_data, dict) else {}
    cs.add(
        "score_scan_strict_finite",
        bool(
            score_scan.get("exists") is True
            and score_scan.get("parse_ok") is True
            and score_scan.get("raw_nonfinite_count") == 0
            and score_scan.get("strict_finite") is True
            and V.all_finite_obj(score_data)
        ),
        {
            "path": REL_SCORE, "exists": score_scan.get("exists"), "parse_ok": score_scan.get("parse_ok"),
            "parse_error": score_scan.get("parse_error"),
            "raw_nonfinite_count": score_scan.get("raw_nonfinite_count"),
            "all_finite_recursive": score_scan.get("all_finite_recursive"),
            "strict_finite": score_scan.get("strict_finite"),
        },
        error="score artifact is missing/nonfinite/unparseable",
    )
    cs.add("score_schema_ok", score.get("schema") == V.SCHEMA_SCORE, {"schema": score.get("schema")})
    cs.add("score_required_top_fields_present", all(k in score for k in V.REQUIRED_TOP), {"missing": [k for k in V.REQUIRED_TOP if k not in score]})
    cs.add(
        "score_header_flags_ok",
        bool(
            score.get("real_panel_joint_fit_authorized") is False
            and score.get("real_panel_joint_fit_executed") is False
            and score.get("scored") is False
            and score.get("promotion") == "none"
            and score.get("v1_preserved_failed") is True
            and score.get("p1_authorized") is False
            and score.get("p2_authorized") is False
            and score.get("p1_p2_executed") is False
        ),
        {
            "real_panel_joint_fit_authorized": score.get("real_panel_joint_fit_authorized"),
            "real_panel_joint_fit_executed": score.get("real_panel_joint_fit_executed"),
            "scored": score.get("scored"), "promotion": score.get("promotion"),
            "v1_preserved_failed": score.get("v1_preserved_failed"),
            "p1_authorized": score.get("p1_authorized"), "p2_authorized": score.get("p2_authorized"),
            "p1_p2_executed": score.get("p1_p2_executed"),
        },
    )
    cs.add(
        "score_protocol_design_plan_sha_ok",
        bool(
            score.get("protocol_sha256") == summary.get("protocol_sha256")
            and score.get("protocol_file_sha256") == summary.get("protocol_file_sha256")
            and score.get("design_sha256") == summary.get("design_sha256")
            and score.get("design_sha256") == V.EXPECTED_DESIGN_SHA
            and score.get("plan_sha256") == summary.get("plan_sha256")
            and score.get("plan_sha256") == V.EXPECTED_PLAN_SHA
        ),
        {
            "score": {k: score.get(k) for k in ("protocol_sha256", "protocol_file_sha256", "design_sha256", "plan_sha256")},
            "recomputed": {k: summary.get(k) for k in ("protocol_sha256", "protocol_file_sha256", "design_sha256", "plan_sha256")},
        },
        error="score provenance SHA mismatch",
    )
    cs.add("score_gates_match_recomputed", score.get("gates") == summary.get("gates"), {"score": score.get("gates"), "recomputed": summary.get("gates")})
    cs.add("score_gate_flags_match_recomputed", bool(
        score.get("gate_pass") == summary.get("gate_pass")
        and score.get("all_gates_true") == summary.get("all_gates_true")
        and score.get("all_p0_gates_pass") == summary.get("all_p0_gates_pass")
        and score.get("failed_gates") == summary.get("failed_gates")
    ), {
        "score_gate_pass": score.get("gate_pass"), "recomputed_gate_pass": summary.get("gate_pass"),
        "score_failed_gates": score.get("failed_gates"), "recomputed_failed_gates": summary.get("failed_gates"),
    })
    cs.add("score_p0_gates_match_recomputed", score.get("p0_gates") == summary.get("p0_gates"), {"error": "p0_gates differ from recomputed assessment"} if score.get("p0_gates") != summary.get("p0_gates") else None)
    cs.add("score_artifacts_match_recomputed", score.get("artifacts") == summary.get("artifacts"), {"error": "artifacts differ from recomputed assessment"} if score.get("artifacts") != summary.get("artifacts") else None)
    cs.add("score_errors_match_recomputed", score.get("errors") == summary.get("errors"), {"score_errors": score.get("errors"), "recomputed_errors": summary.get("errors")})
    cs.add("score_frozen_checks_match_recomputed", score.get("frozen_checks") == summary.get("frozen_checks"), {"error": "frozen_checks differ from recomputed assessment"} if score.get("frozen_checks") != summary.get("frozen_checks") else None)
    cs.add("score_v1_preserved_ok", score.get("v1_preserved_ok") is True and summary.get("v1_preserved_ok") is True and score.get("v1_preservation") == summary.get("v1_preservation"), {"score_v1_preserved_ok": score.get("v1_preserved_ok"), "recomputed_v1_preserved_ok": summary.get("v1_preserved_ok")})
    cs.add("score_raw_scan_match_recomputed", score.get("raw_nonfinite_scan") == summary.get("raw_nonfinite_scan") and score.get("raw_nonfinite_count") == summary.get("raw_nonfinite_count") and score.get("raw_nonfinite_paths") == summary.get("raw_nonfinite_paths"), {
        "score_count": score.get("raw_nonfinite_count"), "recomputed_count": summary.get("raw_nonfinite_count"),
        "score_paths": score.get("raw_nonfinite_paths"), "recomputed_paths": summary.get("raw_nonfinite_paths"),
    })
    cs.add("score_self_checks_all_true", isinstance(score.get("score_checks"), dict) and bool(score.get("score_checks")) and all(v is True for v in score["score_checks"].values()), {
        "score_checks": score.get("score_checks"),
    })
    cs.add("score_errors_empty", score.get("errors") == [], {"score_errors": score.get("errors")})
    cs.add("score_all_gates_true", bool(isinstance(score.get("gates"), dict) and set(score["gates"].keys()) == set(GATE_ORDER) and all(score["gates"].get(g) is True for g in GATE_ORDER)), {"score_gates": score.get("gates")})
    cs.add("score_gate_pass_true", score.get("gate_pass") is True and score.get("all_gates_true") is True and score.get("all_p0_gates_pass") is True and score.get("failed_gates") == [], {
        "gate_pass": score.get("gate_pass"), "all_gates_true": score.get("all_gates_true"),
        "all_p0_gates_pass": score.get("all_p0_gates_pass"), "failed_gates": score.get("failed_gates"),
    })
    cs.add("score_no_p1_p2_ok", isinstance(score.get("no_p1_p2"), dict) and score["no_p1_p2"].get("pass") is True and summary.get("no_p1_p2", {}).get("pass") is True, {"score": (score.get("no_p1_p2") or {}).get("pass"), "recomputed": (summary.get("no_p1_p2") or {}).get("pass")})
    cs.add("score_no_real_panel_joint_fit_ok", isinstance(score.get("no_real_panel_joint_fit"), dict) and score["no_real_panel_joint_fit"].get("pass") is True and summary.get("no_real_panel_joint_fit", {}).get("pass") is True, {"score": (score.get("no_real_panel_joint_fit") or {}).get("pass"), "recomputed": (summary.get("no_real_panel_joint_fit") or {}).get("pass")})
    cs.add("score_no_promotion_ok", isinstance(score.get("no_promotion"), dict) and score["no_promotion"].get("pass") is True and summary.get("no_promotion", {}).get("pass") is True, {"score": (score.get("no_promotion") or {}).get("pass"), "recomputed": (summary.get("no_promotion") or {}).get("pass")})

    # Explicit validation checks required by design
    cs.add("protocol_sha_ok", summary.get("frozen_checks", {}).get("protocol_sha256") == pctx.get("checks", {}).get("protocol_body_sha256") and pctx.get("checks", {}).get("all_ok") is True, {"protocol_checks": pctx.get("checks")})
    cs.add("design_sha_ok", summary.get("design_sha256") == V.EXPECTED_DESIGN_SHA, {"actual": summary.get("design_sha256"), "expected": V.EXPECTED_DESIGN_SHA})
    cs.add("plan_sha_ok", summary.get("plan_sha256") == V.EXPECTED_PLAN_SHA, {"actual": summary.get("plan_sha256"), "expected": V.EXPECTED_PLAN_SHA})
    v1p = summary.get("v1_preservation") if isinstance(summary.get("v1_preservation"), dict) else {}
    cs.add(
        "historical_frozen_shas_unchanged",
        bool(summary.get("frozen_checks", {}).get("historical_frozen_count") == 19 and len(v1p.get("historical_frozen", {}).get("actual_sha256", {})) == 19 and (summary.get("v1_preservation") is not None) and (summary.get("v1_preserved_ok") is True)),
        {"count": summary.get("frozen_checks", {}).get("historical_frozen_count")},
    )
    cs.add("v1_frozen_shas_unchanged", bool(summary.get("frozen_checks", {}).get("v1_frozen_count") == 30 and len(v1p.get("v1_frozen", {}).get("actual_sha256", {})) == 30 and summary.get("v1_preserved_ok") is True), {"count": summary.get("frozen_checks", {}).get("v1_frozen_count")})
    cs.add("historical_fails_preserved", bool({k: (summary.get("protocol_checks", {}).get("checks", {}).get("protocol_frozen_checks_ok") is True) for k in ("historical",)}.get("historical") and v1p.get("historical_fails", {}).get("count") == 11 and summary.get("v1_preserved_ok") is True), {"count": (v1p.get("historical_fails") or {}).get("count")})
    cs.add("v1_score_fail_preserved", bool(summary.get("v1_preservation", {}).get("v1_score", {}).get("gates") == V1_SCORE_GATES and summary.get("v1_preservation", {}).get("v1_score", {}).get("gate_pass") is False and summary.get("v1_preservation", {}).get("v1_score", {}).get("all_gates_true") is False), {"v1_score": summary.get("v1_preservation", {}).get("v1_score")})
    cs.add("v1_validation_preserved", bool(summary.get("v1_preservation", {}).get("v1_validation", {}).get("all_checks_pass") is True and summary.get("v1_preservation", {}).get("v1_validation", {}).get("errors") == []), {"v1_validation": summary.get("v1_preservation", {}).get("v1_validation")})
    cs.add("v1_g_still_blocked", bool(summary.get("v1_preservation", {}).get("v1_g", {}).get("still_blocked") is True and summary.get("v1_preservation", {}).get("v1_g", {}).get("blocked_by_f_gate") is True and summary.get("v1_preservation", {}).get("v1_g", {}).get("gates") == {"all_ok": False, "blocked_by_f_gate": True}), {"v1_g": summary.get("v1_preservation", {}).get("v1_g")})
    cs.add("v1_zfm_fail_preserved", bool(summary.get("v1_preservation", {}).get("v1_zfm_cell", {}).get("sha256") == V1_ZFM_CELL_SHA and summary.get("v1_preservation", {}).get("v1_zfm_cell", {}).get("selected") == {k: V1_ZFM_EXPECTED[k] for k in ("fit_ok", "optimizer_status", "optimizer_reason", "optimizer_message", "optimizer_nit", "optimizer_nfev", "objective", "projected_grad_inf", "tau_param", "tau_top")}), {"v1_zfm_cell": summary.get("v1_preservation", {}).get("v1_zfm_cell")})
    cs.add("v1_c2_dir_exact", bool(summary.get("v1_preservation", {}).get("v1_c2_dir", {}).get("expected") == summary.get("v1_preservation", {}).get("v1_c2_dir", {}).get("actual") and len(summary.get("v1_preservation", {}).get("v1_c2_dir", {}).get("actual", [])) == 6), {"v1_c2_dir": summary.get("v1_preservation", {}).get("v1_c2_dir")})
    cs.add("v1_thresholds_preserved", bool(summary.get("v1_preservation", {}).get("v1_thresholds", {}).get("mismatches") == [] and summary.get("v1_preservation", {}).get("v1_thresholds", {}).get("meta_ok") is True), {"v1_thresholds": summary.get("v1_preservation", {}).get("v1_thresholds")})
    cs.add("protocol_checks_all_ok", isinstance(summary.get("protocol_checks"), dict) and summary["protocol_checks"].get("pass") is True, {"protocol_checks_errors": (summary.get("protocol_checks") or {}).get("errors")})
    cs.add("constants_checks_all_ok", isinstance(summary.get("constants_checks"), dict) and summary["constants_checks"].get("pass") is True, {"constants_checks_errors": (summary.get("constants_checks") or {}).get("errors")})
    cs.add("frozen_checks_all_ok", isinstance(summary.get("frozen_checks"), dict) and summary["frozen_checks"].get("all_ok") is True and summary["frozen_checks"].get("inputs_unchanged_during_assessment") is True, {"frozen_checks": summary.get("frozen_checks")})
    p0_names = ("P0-LINK", "P0-GRAD-SYNTH", "P0-GRAD-ZFM", "P0-COV")
    cs.add("p0_artifacts_complete_gate_consistent", bool(
        isinstance(summary.get("artifacts"), dict)
        and set(summary["artifacts"].keys()) == {"protocol", "link", "grad", "g_eval"}
        and all(summary["artifacts"][k].get("exists") is True and summary["artifacts"][k].get("strict_finite") is True for k in summary["artifacts"])
        and all(summary.get("gates", {}).get(g) is True and (summary.get("p0_gates", {}).get(g) or {}).get("pass") is True for g in p0_names)
    ), {"artifacts": summary.get("artifacts"), "gates": summary.get("gates")})
    cs.add("p0_gates_all_true", bool(isinstance(summary.get("gates"), dict) and set(summary["gates"].keys()) == set(GATE_ORDER) and all(summary["gates"].get(g) is True for g in GATE_ORDER)), {"gates": summary.get("gates")})
    cs.add("no_p1_p2_ok", isinstance(summary.get("no_p1_p2"), dict) and summary["no_p1_p2"].get("pass") is True, {"no_p1_p2": summary.get("no_p1_p2")})
    cs.add("no_real_panel_joint_fit_ok", isinstance(summary.get("no_real_panel_joint_fit"), dict) and summary["no_real_panel_joint_fit"].get("pass") is True and score.get("real_panel_joint_fit_authorized") is False and score.get("real_panel_joint_fit_executed") is False, {"no_real_panel_joint_fit": summary.get("no_real_panel_joint_fit")})
    cs.add("no_promotion_ok", isinstance(summary.get("no_promotion"), dict) and summary["no_promotion"].get("pass") is True and score.get("promotion") == "none" and score.get("scored") is False, {"no_promotion": summary.get("no_promotion")})
    cs.add("v2_surface_ok", isinstance(summary.get("v2_surface"), dict) and summary["v2_surface"].get("pass") is True, {"v2_surface": summary.get("v2_surface")})
    cs.add("inputs_unchanged_before_write", unchanged_assess, {"diff": unchanged_diff} if not unchanged_assess else None)

    base_raw_count = int(summary.get("raw_nonfinite_count") or 0)
    score_raw_count = int(score_scan.get("raw_nonfinite_count") or 0)
    validation_raw_count = base_raw_count + score_raw_count
    all_finite_base = bool(summary.get("all_finite") is True and summary.get("raw_scan_all_strict_ok") is True and base_raw_count == 0)
    validation_checks = dict(cs.checks)
    v1_all_ok = bool(
        cs.checks.get("historical_frozen_shas_unchanged")
        and cs.checks.get("v1_frozen_shas_unchanged")
        and cs.checks.get("historical_fails_preserved")
        and cs.checks.get("v1_score_fail_preserved")
        and cs.checks.get("v1_validation_preserved")
        and cs.checks.get("v1_g_still_blocked")
        and cs.checks.get("v1_zfm_fail_preserved")
        and cs.checks.get("v1_c2_dir_exact")
        and cs.checks.get("v1_thresholds_preserved")
    )
    frozen_checks = {
        "all_ok": bool(v1_all_ok and summary.get("protocol_checks", {}).get("pass") is True and summary.get("constants_checks", {}).get("pass") is True and summary.get("frozen_checks", {}).get("all_ok") is True and cs.checks.get("protocol_sha_ok") and cs.checks.get("design_sha_ok") and cs.checks.get("plan_sha_ok") and cs.checks.get("inputs_unchanged_before_write")),
        "protocol_sha256": summary.get("protocol_sha256"),
        "protocol_file_sha256": summary.get("protocol_file_sha256"),
        "design_sha256": summary.get("design_sha256"),
        "design_expected_sha256": V.EXPECTED_DESIGN_SHA,
        "design_sha_ok": bool(cs.checks.get("design_sha_ok")),
        "plan_sha256": summary.get("plan_sha256"),
        "plan_expected_sha256": V.EXPECTED_PLAN_SHA,
        "plan_sha_ok": bool(cs.checks.get("plan_sha_ok")),
        "protocol_checks_all_ok": bool(summary.get("protocol_checks", {}).get("pass")),
        "constants_checks_all_ok": bool(summary.get("constants_checks", {}).get("pass")),
        "v1_preserved": v1_all_ok,
        "v1_frozen_count": summary.get("frozen_checks", {}).get("v1_frozen_count"),
        "historical_frozen_count": summary.get("frozen_checks", {}).get("historical_frozen_count"),
        "historical_fails_checked": summary.get("frozen_checks", {}).get("historical_fails_checked"),
        "v1_zfm_cell_sha256": summary.get("frozen_checks", {}).get("v1_zfm_cell_sha256"),
        "score_path": REL_SCORE,
        "score_sha256": score_scan.get("sha256"),
        "inputs_unchanged_before_write": bool(unchanged_assess),
        "input_files_sha256": snap_before,
    }
    cs.add("frozen_checks_all_ok_derived", frozen_checks["all_ok"] is True, {"frozen_checks": frozen_checks})
    validation_checks = dict(cs.checks)
    all_checks_pass = bool(validation_checks and all(validation_checks.values()) and not cs.errors)
    errors = list(cs.errors)
    if not all_checks_pass and not errors:
        errors.append("VALIDATION: one or more validation checks failed")

    out = V.artifact_header(V.SCHEMA_VALIDATION)
    out.update({
        "module": "experiments.magi_hg_round.etgi_v2_score",
        "mode": "validate",
        "v2_version": "v2",
        "baseline_commit": BASELINE_COMMIT,
        "status_text": V.STATUS_TEXT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "v1_preserved_failed": True,
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "score_path": REL_SCORE,
        "score_sha256": score_scan.get("sha256"),
        "score_schema": score.get("schema"),
        "checks": validation_checks,
        "all_checks_pass": all_checks_pass,
        "errors": errors,
        "all_finite": all_finite_base,
        "raw_nonfinite_count": validation_raw_count,
        "raw_nonfinite_paths": [e["path"] for e in summary.get("raw_nonfinite_scan", []) if (e.get("raw_nonfinite_count") or 0) > 0] + ([REL_SCORE] if score_raw_count > 0 else []),
        "raw_nonfinite_scan": list(summary.get("raw_nonfinite_scan", [])) + [score_scan],
        "raw_scan_all_strict_ok": bool(summary.get("raw_scan_all_strict_ok") is True and score_scan.get("strict_finite") is True),
        "score_all_gates_true": bool(isinstance(score.get("gates"), dict) and score.get("gate_pass") is True and score.get("all_gates_true") is True and all(score["gates"].get(g) is True for g in GATE_ORDER)),
        "score_gate_pass": score.get("gate_pass"),
        "score_gates": score.get("gates"),
        "recomputed_gates": summary.get("gates"),
        "frozen_checks": frozen_checks,
        "inputs_unchanged_before_write": bool(unchanged_assess),
        "input_files_sha256": snap_before,
        "runtime_seconds": float(time.time() - t0),
    })
    # Validate final recursive finiteness before writing.
    if not _self_finite(out):
        out["all_finite"] = False
        out["all_checks_pass"] = False
        out["errors"] = list(out.get("errors") or []) + ["VALIDATION: output self finite check failed"]
        # Do not write nonfinite values; if values themselves are nonfinite, fail loudly rather than emit NaN/Infinity.
        if not _self_finite(out):
            raise RuntimeError("refusing to write non-finite validation artifact")
    # Ensure no input changed between the initial snapshot and score/assessment work.
    if not unchanged_assess:
        if V.VALIDATION_PATH.exists():
            try:
                V.VALIDATION_PATH.unlink()
            except Exception:
                pass
        raise RuntimeError(f"input files changed during validation: {unchanged_diff}")
    if not _self_finite(out):
        raise RuntimeError("refusing to write non-finite validation artifact")
    V.write_json(V.VALIDATION_PATH, out)
    # Final post-write check: validation must not mutate any input/artifact.
    snap_final = _snapshot(validation_paths)
    if snap_final != snap_before:
        if V.VALIDATION_PATH.exists():
            try:
                V.VALIDATION_PATH.unlink()
            except Exception:
                pass
        raise RuntimeError(f"input files changed during validation write: {_snapshot_diff(snap_before, snap_final)}")
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in ("formal", "validate"):
        print("usage: python -m experiments.magi_hg_round.etgi_v2_score <formal|validate>", file=sys.stderr)
        return 2
    mode = argv[0]
    if mode == "formal":
        out = run_formal()
        print(json.dumps({
            "mode": "formal",
            "out": REL_SCORE,
            "sha256": V.sha_file(V.SCORE_PATH),
            "gate_pass": out.get("gate_pass"),
            "all_gates_true": out.get("all_gates_true"),
            "gates": out.get("gates"),
            "all_finite": out.get("all_finite"),
            "raw_nonfinite_count": out.get("raw_nonfinite_count"),
            "runtime_seconds": out.get("runtime_seconds"),
        }, ensure_ascii=False))
        return 0 if out.get("gate_pass") is True else 1
    out = run_validate()
    print(json.dumps({
        "mode": "validate",
        "out": REL_VALIDATION,
        "sha256": V.sha_file(V.VALIDATION_PATH),
        "all_checks_pass": out.get("all_checks_pass"),
        "all_finite": out.get("all_finite"),
        "raw_nonfinite_count": out.get("raw_nonfinite_count"),
        "errors": out.get("errors"),
        "runtime_seconds": out.get("runtime_seconds"),
    }, ensure_ascii=False))
    return 0 if out.get("all_checks_pass") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
