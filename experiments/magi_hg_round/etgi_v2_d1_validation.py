#!/usr/bin/env python3
"""Independent structural, provenance, and consistency validation for ETGI v2 D1.

Validation deliberately separates structural validity from scientific success:
a complete, strictly finite, self-consistent D1 result whose frozen scientific
gates are false is structurally valid.  Missing/overwritten inputs, non-finite
JSON, changed P0/v1 files, or inconsistent gates/fail validation.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v2_d1_common as D1
from experiments.magi_hg_round import etgi_v2_common as V

ROOT = D1.ROOT
REL_PROTOCOL = D1.OUTPUT_PATHS["protocol_path"]
REL_RESULT = D1.OUTPUT_PATHS["result_path"]
REL_VALIDATION = D1.OUTPUT_PATHS["validation_path"]

_D1_INPUT_MODULES = [
    "experiments/magi_hg_round/etgi_v2_d1_common.py",
    "experiments/magi_hg_round/etgi_v2_d1_synthetic.py",
    "scripts/magi_hg_etgi_v2_d1_freeze_protocol.py",
]


class _Checks:
    def __init__(self):
        self.checks = {}
        self.errors = []

    def add(self, name, ok, detail=None, errors=None):
        ok = bool(ok)
        rec = {"ok": ok}
        if detail is not None:
            rec["detail"] = detail
        if errors:
            rec["errors"] = _finite_safe(list(errors)[:40])
            self.errors.extend(str(x) for x in list(errors)[:40])
        if not ok and not errors:
            self.errors.append(f"check_failed:{name}")
        self.checks[name] = rec
        return ok

    def ok(self):
        return bool(all(c["ok"] is True for c in self.checks.values())
                    and not self.errors)


def _finite_safe(obj):
    """Readable JSON-safe view (nonfinite numbers become None)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return _finite_safe(obj.item())
    if isinstance(obj, np.ndarray):
        return _finite_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _finite_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_safe(v) for v in obj]
    return obj


def _is_num(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def _close(a, b, atol=1e-10, rtol=1e-10):
    if not (_is_num(a) and _is_num(b)):
        return False
    return abs(float(a) - float(b)) <= atol + rtol * max(
        abs(float(a)), abs(float(b)))


def _close_or_none(a, b, atol=1e-10, rtol=1e-10):
    if a is None or b is None:
        return a is None and b is None
    return _close(a, b, atol=atol, rtol=rtol)


def _num_tree_finite(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    if isinstance(x, np.generic):
        return _num_tree_finite(x.item())
    if isinstance(x, np.ndarray):
        return bool(np.isfinite(x).all())
    if isinstance(x, (list, tuple)):
        return all(_num_tree_finite(v) for v in x)
    if isinstance(x, dict):
        return all(_num_tree_finite(v) for v in x.values())
    return False


def _arr(v, shape):
    try:
        a = np.asarray(v, dtype=np.float64)
    except Exception:
        return None
    if a.shape != tuple(shape) or not np.isfinite(a).all():
        return None
    return a


def _strict_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_NONFINITE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:-?Infinity|NaN)(?![A-Za-z0-9_])")


def _scan_json(rel_path):
    path = ROOT / rel_path
    out = {
        "path": rel_path,
        "exists": bool(path.is_file()),
        "size_bytes": None,
        "parse_ok": False,
        "raw_nonfinite_count": None,
        "recursive_finite": False,
        "strict_finite": False,
        "error": None,
        "sha256": None,
        "doc": None,
    }
    if not path.is_file():
        out["error"] = "missing"
        return out
    try:
        raw = path.read_bytes()
        out["size_bytes"] = len(raw)
        out["sha256"] = D1.sha_file(path)
        text = raw.decode("utf-8")
        stripped = _STRING_RE.sub('""', text)
        out["raw_nonfinite_count"] = len(_NONFINITE_RE.findall(stripped))
        doc = json.loads(text, parse_constant=_strict_constant)
        out["parse_ok"] = True
        out["recursive_finite"] = bool(V.all_finite_obj(doc))
        out["doc"] = doc
        out["strict_finite"] = bool(
            out["raw_nonfinite_count"] == 0 and out["recursive_finite"])
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return out


def _input_rel_paths():
    paths = [D1.DESIGN_DOC, D1.PLAN_DOC, REL_PROTOCOL, REL_RESULT]
    paths.extend(_D1_INPUT_MODULES)
    paths.extend(D1.P0_FROZEN_FILE_SHA.keys())
    paths.extend(D1.V1_PINNED_SHA.keys())
    return sorted(set(paths))


def _snapshot():
    out = {}
    for rel in _input_rel_paths():
        p = ROOT / rel
        out[rel] = D1.sha_file(p) if p.is_file() else None
    return out


def _expected_keys():
    return [(name, int(d), int(seed))
            for name in D1.TRUTH_NAMES
            for d in D1.D1_DIMS
            for seed in D1.D1_SEEDS]


def _expected_thresholds():
    return {
        "LBFGS_MAXITER": int(D1.LBFGS_MAXITER),
        "LBFGS_FTOL": float(D1.LBFGS_FTOL),
        "LBFGS_GTOL": float(D1.LBFGS_GTOL),
        "FIT_LBFGS_MEMORY": int(D1.FIT_LBFGS_MEMORY),
        "FIT_STEP_CAP_RAW": float(D1.FIT_STEP_CAP_RAW),
        "MODE_TOL": float(D1.MODE_TOL),
        "MODE_GRAD_TOL": float(D1.MODE_GRAD_TOL),
        "MODE_TIGHT_GRAD_TOL": float(V.MODE_TIGHT_GRAD_TOL),
        "MODE_TIGHT_STEP_TOL": float(V.MODE_TIGHT_STEP_TOL),
        "MODE_TIGHT_MAX_ITER": int(V.MODE_TIGHT_MAX_ITER),
        "MODE_ACCEPT_MAX_GRAD": float(V.MODE_ACCEPT_MAX_GRAD),
        "KKT_TOL": float(D1.KKT_TOL),
        "FD_EPS": [float(x) for x in D1.FD_EPS],
        "FD_DIRS": int(D1.FD_DIRS),
        "FD_TOL": float(D1.FD_TOL),
        "REC_MEAN_REL_TOL": float(D1.REC_MEAN_REL_TOL),
        "REC_VAR_REL_TOL": float(D1.REC_VAR_REL_TOL),
        "REC_COV_FROB_TOL": float(D1.REC_COV_FROB_TOL),
        "REC_NLL_GAP_TOL": float(D1.REC_NLL_GAP_TOL),
        "REC_MIN_SEED_FRAC": float(D1.REC_MIN_SEED_FRAC),
        "GH_MATCH_ORDER": int(D1.D1_GH_MATCH_ORDER),
        "EXP_LINEAR_SMOOTH_WIDTH": float(D1.EXP_LINEAR_SMOOTH_WIDTH),
        "INIT_PERTURB_FRAC": float(D1.D1_INIT_PERTURB_FRAC),
        "IDENT_PERTURB_FRAC": float(D1.D1_IDENT_PERTURB_FRAC),
        "IDENT_DIRS": int(D1.D1_IDENT_DIRS),
    }


def _expected_seed_prefixes():
    return {
        "raw": dict(D1.SEED_PREFIXES),
        "effective": dict(D1.EFFECTIVE_SEED_PREFIXES),
        "payload_format": "ETGI_V2|<prefix>|<parts...>",
    }


RECORD_KEYS = {
    "truth_name", "link", "family", "d", "seed", "truth_params",
    "Y_shape", "fit_flags", "fit_init", "fd", "fit", "fit_params",
    "params_finite_parts", "final_tight", "numeric_checks", "numeric_ok",
    "recovery", "recovery_ok", "test_nll", "identifiability",
    "recovery_pass", "all_finite", "error", "runtime_seconds",
}
TIGHT_KEYS = {
    "ok", "error", "error_type", "mode_converged", "mode_reason",
    "mode_accept", "accepted_reason", "mode_info", "mode_iterations",
    "mode_max_grad", "mode_info_max_grad", "objective", "f_joint",
    "logdet_H", "newton_decrement", "grad_inf", "grad_finite",
    "z_finite", "projected_grad_inf", "projected_error",
    "projected_rule", "all_finite",
}
SIDE_KEYS = {
    "ok", "error", "error_type", "mode_converged", "mode_reason",
    "mode_iterations", "mode_max_grad", "objective", "all_finite",
    "grad_finite", "z_finite",
}
FD_KEYS = {
    "ok", "error", "objective", "base", "directions", "n_rows_total",
    "n_rows_finite", "n_rows_ok", "max_rel_error", "tol", "eps_values",
    "comparison_point", "all_finite",
}
FD_DIR_KEYS = {
    "dir_index", "direction_seed", "direction_norm", "analytic",
    "eps_rows", "max_rel_error", "ok", "all_finite", "error",
}
FD_ROW_KEYS = {
    "eps", "finite", "ok", "fd", "analytic", "abs_error", "rel_error",
    "rel_denom", "plus", "minus", "error", "all_finite",
}
FIT_KEYS = {
    "optimizer_success", "optimizer_status", "optimizer_message",
    "optimizer_reason", "optimizer_nit", "optimizer_nfev",
    "optimizer_njev", "optimizer_gtol_reached", "optimizer_kkt_history",
    "optimizer_objective_history", "failure_messages",
    "n_failure_messages", "final_eval_ok", "final_error",
    "objective_final", "mode_converged", "mode_reason",
    "mode_iterations", "mode_max_grad", "mode_info",
    "projected_grad_inf", "grad_inf", "raw_final", "all_finite_result",
    "runtime_seconds",
}
FIT_INIT_KEYS = {
    "n_raw", "n_clipped", "perturb_frac", "perturb_norm", "step_norm",
    "raw_truth_in_bounds", "raw0_in_bounds", "raw_truth", "raw0",
    "bounds", "all_finite", "error",
}
NUMERIC_KEYS = {
    "fd_ok", "final_eval_ok", "mode_converged", "mode_max_grad_ok",
    "optimizer_gtol_reached", "kkt_ok", "result_all_finite",
    "params_finite", "fd_all_finite",
}
RECOVERY_KEYS = {
    "sets", "mean_rel_max", "var_rel_max", "cov_frob_rel_max",
    "all_finite", "error", "rho_clip_count", "max_abs_rho_excess",
    "gh_order",
}
RECOVERY_SET_KEYS = {
    "truth_mean", "truth_var", "truth_cov", "fit_mean", "fit_var",
    "fit_cov", "mean_rel", "var_rel", "cov_frob_rel", "rho_clip_count",
    "max_abs_rho_excess", "all_finite",
}
TEST_NLL_KEYS = {
    "nll_true", "nll_fit", "abs_gap", "ok", "all_finite", "error",
    "test_shape", "gh_order",
}
IDENT_KEYS = {
    "directions", "total_max_relative_difference",
    "total_nll_abs_diff_max", "all_finite", "error",
    "perturb_fraction", "n_dirs_expected",
}
IDENT_DIR_KEYS = {
    "dir_index", "direction_seed", "step_norm", "plus_n_clipped",
    "minus_n_clipped", "moments_rel_diff", "nll_plus", "nll_minus",
    "nll_abs_diff", "max_relative_difference", "all_finite", "error",
}
PARAMS_PARTS_KEYS = {
    "params_all_finite", "raw_final_ok", "raw_roundtrip",
}
ROUNDTRIP_KEYS = {
    "ok", "params_decode_finite", "raw_roundtrip_finite",
    "raw_roundtrip_max_abs", "raw_final_in_bounds", "error",
}


def _expected_fit_flags(link, family):
    return {
        "A": True, "Q": True, "V0": True, "mu0": True,
        "C": True, "b": True,
        "r": bool(family == "nb"),
        "gain": bool(link == "gain_softplus"),
        "tau": bool(link == "exp_linear"),
    }


def _param_required(link, family):
    req = {"A": "mat", "Q": "mat", "V0": "mat", "mu0": "vec",
           "C": "C", "b": "vec"}
    if family == "nb":
        req["r"] = "vec"
    if link == "gain_softplus":
        req["gain"] = "scalar"
    if link == "exp_linear":
        req["tau"] = "scalar"
    return req


def _params_expected_finite(params, link, family):
    if not isinstance(params, dict):
        return False
    req = _param_required(link, family)
    if not all(k in params for k in req):
        return False
    if not _num_tree_finite(params):
        return False
    m = int(D1.D1_M)
    for k, kind in req.items():
        if kind == "scalar":
            if not _is_num(params.get(k)):
                return False
        elif kind == "vec":
            try:
                va = np.asarray(params.get(k), dtype=np.float64)
            except Exception:
                return False
            if va.ndim != 1 or va.size < 1 or not np.isfinite(va).all():
                return False
        elif kind == "mat":
            try:
                ma = np.asarray(params.get(k), dtype=np.float64)
            except Exception:
                return False
            if (ma.ndim != 2 or ma.shape[0] < 1 or ma.shape[1] < 1
                    or not np.isfinite(ma).all()):
                return False
        elif kind == "C":
            try:
                ca = np.asarray(params.get(k), dtype=np.float64)
            except Exception:
                return False
            if (ca.ndim != 2 or ca.shape[0] != m or ca.shape[1] < 1
                    or not np.isfinite(ca).all()):
                return False
    return True


def _params_expected_finite_dim(params, link, family, d):
    if not _params_expected_finite(params, link, family):
        return False
    req_shape = {"A": (d, d), "Q": (d, d), "V0": (d, d),
                 "mu0": (d,), "C": (int(D1.D1_M), d),
                 "b": (int(D1.D1_M),)}
    if family == "nb":
        req_shape["r"] = (int(D1.D1_M),)
    for k, shape in req_shape.items():
        if _arr(params.get(k), shape) is None:
            return False
    return True


def _rel_vec_np(a, b):
    try:
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        if aa.shape != bb.shape or not (np.isfinite(aa).all()
                                        and np.isfinite(bb).all()):
            return None
        rel = np.abs(aa - bb) / np.maximum(1e-12, np.abs(bb))
        val = float(np.max(rel)) if rel.size else 0.0
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _rel_frob_np(a, b):
    try:
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        if (aa.shape != bb.shape or aa.ndim != 2
                or not (np.isfinite(aa).all() and np.isfinite(bb).all())):
            return None
        val = float(np.linalg.norm(aa - bb) /
                    max(1e-12, float(np.linalg.norm(bb))))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _check_tight_summary(obj, label, errs):
    if not isinstance(obj, dict):
        errs.append(f"{label}:not_dict")
        return
    if set(obj.keys()) != TIGHT_KEYS:
        errs.append(f"{label}:keys_diff_missing={sorted(TIGHT_KEYS - set(obj.keys()))}"
                    f":extra={sorted(set(obj.keys()) - TIGHT_KEYS)}")
    for k in ("ok", "mode_converged", "mode_accept", "grad_finite",
              "z_finite", "all_finite"):
        if not isinstance(obj.get(k), bool):
            errs.append(f"{label}:{k}:not_bool")
    if obj.get("projected_rule") != "v1_laplace.project_gradient(raw_bounds)":
        errs.append(f"{label}:projected_rule_mismatch")
    scalar_keys = ("objective", "f_joint", "logdet_H",
                   "newton_decrement", "mode_max_grad")
    scalar_ok = all(_is_num(obj.get(k)) for k in scalar_keys)
    mode_ok = bool(obj.get("ok") is True
                   and obj.get("mode_converged") is True)
    z_fin = obj.get("z_finite") is True
    grad_fin = obj.get("grad_finite") is True
    proj_fin = _is_num(obj.get("projected_grad_inf"))
    expected_all = bool(mode_ok and scalar_ok and z_fin and grad_fin
                        and proj_fin)
    if obj.get("all_finite") is not expected_all:
        errs.append(f"{label}:all_finite_inconsistent:saved={obj.get('all_finite')}"
                    f":expected={expected_all}")
    if grad_fin:
        if not (_is_num(obj.get("grad_inf")) and float(obj["grad_inf"]) >= 0.0):
            errs.append(f"{label}:grad_inf_invalid")
    elif obj.get("grad_inf") is not None:
        errs.append(f"{label}:grad_inf_should_be_null_when_not_finite")
    if (obj.get("projected_error") is None) != (obj.get("projected_grad_inf") is not None):
        errs.append(f"{label}:projected_error_presence_inconsistent")
    for k in ("objective", "f_joint", "logdet_H", "newton_decrement",
              "mode_max_grad", "grad_inf", "projected_grad_inf"):
        v = obj.get(k)
        if v is not None and not _is_num(v):
            errs.append(f"{label}:{k}:not_finite_number_or_null")
    if obj.get("mode_info_max_grad") is not None and not _is_num(
            obj.get("mode_info_max_grad")):
        errs.append(f"{label}:mode_info_max_grad:not_finite_number_or_null")


def _check_side_summary(obj, label, errs):
    if not isinstance(obj, dict):
        errs.append(f"{label}:not_dict")
        return
    if set(obj.keys()) != SIDE_KEYS:
        errs.append(f"{label}:keys_mismatch")
    for k in ("ok", "mode_converged", "all_finite", "grad_finite", "z_finite"):
        if not isinstance(obj.get(k), bool):
            errs.append(f"{label}:{k}:not_bool")
    for k in ("mode_max_grad", "objective"):
        if obj.get(k) is not None and not _is_num(obj.get(k)):
            errs.append(f"{label}:{k}:not_finite_number_or_null")


def _check_fd(rec, truth_name, d, seed, n_raw, errs):
    fd = rec.get("fd")
    if not isinstance(fd, dict):
        errs.append("fd:not_dict")
        return None
    if set(fd.keys()) != FD_KEYS:
        errs.append("fd:keys_mismatch")
    if fd.get("tol") != float(D1.FD_TOL):
        errs.append("fd:tol_mismatch")
    if fd.get("eps_values") != [float(x) for x in D1.FD_EPS]:
        errs.append("fd:eps_values_mismatch")
    if fd.get("comparison_point") != "raw0_init_truth_d1_perturbed":
        errs.append("fd:comparison_point_mismatch")
    base = fd.get("base")
    _check_tight_summary(base, "fd.base", errs)
    if not _close_or_none(fd.get("objective"),
                          base.get("objective") if isinstance(base, dict) else None):
        errs.append("fd:objective_vs_base_mismatch")
    dirs = fd.get("directions")
    if not isinstance(dirs, list):
        errs.append("fd:directions:not_list")
        dirs = []
    tol = float(D1.FD_TOL)
    eps_list = [float(x) for x in D1.FD_EPS]
    n_rows_total = 0
    n_rows_finite = 0
    n_rows_ok = 0
    finite_rels = []
    all_dirs_ok = True
    all_dirs_fin = True
    for di, dr in enumerate(dirs):
        dlabel = f"fd.direction[{di}]"
        if not isinstance(dr, dict):
            errs.append(f"{dlabel}:not_dict")
            all_dirs_ok = False
            all_dirs_fin = False
            continue
        if set(dr.keys()) != FD_DIR_KEYS:
            errs.append(f"{dlabel}:keys_mismatch")
        if dr.get("dir_index") != di:
            errs.append(f"{dlabel}:dir_index_mismatch")
        exp_seed = D1.d1_seed_fd(truth_name, int(d), int(seed), int(di))
        if dr.get("direction_seed") != exp_seed:
            errs.append(f"{dlabel}:direction_seed_mismatch")
        dir_analytic_fin = _is_num(dr.get("analytic"))
        dir_norm_ok = False
        if n_raw is not None and 0 < n_raw < 100000:
            rng = np.random.default_rng(exp_seed)
            vec = np.asarray(rng.standard_normal(n_raw), dtype=np.float64)
            nrm = float(np.linalg.norm(vec))
            dir_norm_ok = _is_num(dr.get("direction_norm")) and _close(
                dr["direction_norm"], nrm, atol=1e-12, rtol=1e-12)
        if not dir_norm_ok:
            errs.append(f"{dlabel}:direction_norm_mismatch")
        rows = dr.get("eps_rows")
        if not isinstance(rows, list):
            errs.append(f"{dlabel}:eps_rows:not_list")
            rows = []
        dir_rels = []
        rows_ok_all = True
        rows_fin_all = True
        for ei, row in enumerate(rows):
            rlabel = f"{dlabel}.eps[{ei}]"
            if not isinstance(row, dict):
                errs.append(f"{rlabel}:not_dict")
                rows_ok_all = False
                rows_fin_all = False
                continue
            if set(row.keys()) != FD_ROW_KEYS:
                errs.append(f"{rlabel}:keys_mismatch")
            n_rows_total += 1
            if ei >= len(eps_list) or not _close(row.get("eps"), eps_list[ei],
                                                 atol=1e-15, rtol=1e-15):
                errs.append(f"{rlabel}:eps_mismatch")
            plus = row.get("plus")
            minus = row.get("minus")
            _check_side_summary(plus, f"{rlabel}.plus", errs)
            _check_side_summary(minus, f"{rlabel}.minus", errs)
            p_fin = bool(isinstance(plus, dict)
                         and plus.get("all_finite") is True
                         and _is_num(plus.get("objective")))
            m_fin = bool(isinstance(minus, dict)
                         and minus.get("all_finite") is True
                         and _is_num(minus.get("objective")))
            expected_fin = bool(p_fin and m_fin and dir_analytic_fin)
            row_fin = row.get("finite")
            if not isinstance(row_fin, bool):
                errs.append(f"{rlabel}:finite_not_bool")
                row_fin = False
            if row_fin != expected_fin:
                errs.append(f"{rlabel}:finite_inconsistent")
            expected_all_fin = bool(expected_fin and p_fin and m_fin)
            if row.get("all_finite") is not expected_all_fin:
                errs.append(f"{rlabel}:all_finite_inconsistent")
            if expected_fin:
                eps = float(row["eps"])
                fd_val = ((float(plus["objective"]) - float(minus["objective"]))
                          / (2.0 * eps))
                analytic = float(dr["analytic"])
                denom = max(1e-8, abs(fd_val), abs(analytic))
                abs_err = abs(fd_val - analytic)
                rel = abs_err / denom
                checks_vals = {
                    "fd": fd_val, "analytic": analytic,
                    "abs_error": abs_err, "rel_error": rel,
                    "rel_denom": denom,
                }
                for k, vv in checks_vals.items():
                    if not _is_num(row.get(k)) or not _close(
                            row[k], vv, atol=1e-11, rtol=1e-9):
                        errs.append(f"{rlabel}:{k}:inconsistent")
                expected_ok = bool(rel <= tol)
                if row.get("ok") is not expected_ok:
                    errs.append(f"{rlabel}:ok_inconsistent")
                if row_fin:
                    n_rows_finite += 1
                    finite_rels.append(rel)
                if expected_ok:
                    n_rows_ok += 1
                    dir_rels.append(rel)
            else:
                for k in ("fd", "abs_error", "rel_error", "rel_denom"):
                    if row.get(k) is not None:
                        errs.append(f"{rlabel}:{k}:expected_null")
                if row.get("ok") is not False:
                    errs.append(f"{rlabel}:ok_must_be_false")
                rows_ok_all = False
            if not expected_all_fin:
                rows_fin_all = False
        expected_dir_fin = bool(
            dir_analytic_fin and len(rows) == len(eps_list)
            and all(isinstance(r, dict) and r.get("all_finite") is True
                    for r in rows))
        expected_dir_ok = bool(
            expected_dir_fin and all(isinstance(r, dict)
                                     and r.get("ok") is True for r in rows))
        if dr.get("all_finite") is not expected_dir_fin:
            errs.append(f"{dlabel}:all_finite_inconsistent")
        if dr.get("ok") is not expected_dir_ok:
            errs.append(f"{dlabel}:ok_inconsistent")
        if expected_dir_fin:
            rels = [float(r["rel_error"]) for r in rows]
            exp_max = max(rels) if rels else 0.0
            if not _close_or_none(dr.get("max_rel_error"), exp_max,
                                  atol=1e-12, rtol=1e-12):
                errs.append(f"{dlabel}:max_rel_error_inconsistent")
        elif dr.get("max_rel_error") is not None:
            errs.append(f"{dlabel}:max_rel_error_expected_null")
        if not expected_dir_ok:
            all_dirs_ok = False
        if not expected_dir_fin:
            all_dirs_fin = False
        if not rows_ok_all:
            pass
        if not rows_fin_all:
            pass
    expected_rows = int(D1.FD_DIRS) * len(D1.FD_EPS)
    expected_fd_fin = bool(
        isinstance(base, dict) and base.get("all_finite") is True
        and all_dirs_fin
        and len(dirs) == int(D1.FD_DIRS)
        and n_rows_total == expected_rows
        and n_rows_finite == expected_rows
        and all(isinstance(d, dict) and d.get("all_finite") is True
                for d in dirs)
        and all(isinstance(r, dict) and r.get("all_finite") is True
                for d in dirs if isinstance(d, dict)
                for r in (d.get("eps_rows") or [])))
    expected_fd_ok = bool(
        expected_fd_fin and all_dirs_ok
        and len(dirs) == int(D1.FD_DIRS)
        and all(isinstance(d, dict) and d.get("ok") is True for d in dirs)
        and n_rows_ok == expected_rows)
    if fd.get("n_rows_total") != n_rows_total:
        errs.append("fd:n_rows_total_inconsistent")
    if fd.get("n_rows_finite") != n_rows_finite:
        errs.append("fd:n_rows_finite_inconsistent")
    if fd.get("n_rows_ok") != n_rows_ok:
        errs.append("fd:n_rows_ok_inconsistent")
    if fd.get("all_finite") is not expected_fd_fin:
        errs.append("fd:all_finite_inconsistent")
    if fd.get("ok") is not expected_fd_ok:
        errs.append("fd:ok_inconsistent")
    if expected_fd_fin:
        exp_max = max(finite_rels) if finite_rels else 0.0
        if not _close_or_none(fd.get("max_rel_error"), exp_max,
                              atol=1e-12, rtol=1e-12):
            errs.append("fd:max_rel_error_inconsistent")
    elif fd.get("max_rel_error") is not None:
        errs.append("fd:max_rel_error_expected_null")
    if not expected_fd_fin and fd.get("error") is None:
        errs.append("fd:error_required_when_not_finite")
    if expected_fd_fin and fd.get("error") is not None:
        errs.append("fd:error_expected_null_when_finite")
    return fd


def _check_fit_init(rec, truth_name, d, seed, is_error, errs):
    fi = rec.get("fit_init")
    if not isinstance(fi, dict):
        errs.append("fit_init:not_dict")
        return None
    if set(fi.keys()) != FIT_INIT_KEYS:
        errs.append("fit_init:keys_mismatch")
    if fi.get("perturb_frac") != float(D1.D1_INIT_PERTURB_FRAC):
        errs.append("fit_init:perturb_frac_mismatch")
    n_raw = fi.get("n_raw")
    if is_error:
        if fi.get("all_finite") is not False:
            errs.append("fit_init:error_record_all_finite_not_false")
        if not isinstance(fi.get("error"), str) or not fi.get("error"):
            errs.append("fit_init:error_record_error_missing")
        return None
    if not (isinstance(n_raw, int) and not isinstance(n_raw, bool) and n_raw > 0):
        errs.append("fit_init:n_raw_invalid")
        return None
    bounds = _arr(fi.get("bounds"), (n_raw, 2))
    raw_truth = _arr(fi.get("raw_truth"), (n_raw,))
    raw0 = _arr(fi.get("raw0"), (n_raw,))
    if bounds is None:
        errs.append("fit_init:bounds_invalid")
    if raw_truth is None:
        errs.append("fit_init:raw_truth_invalid")
    if raw0 is None:
        errs.append("fit_init:raw0_invalid")
    if bounds is None or raw_truth is None or raw0 is None:
        return None
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    if np.any(lo > hi):
        errs.append("fit_init:bounds_lower_gt_upper")
    rt_in = bool(np.all(raw_truth >= lo) and np.all(raw_truth <= hi))
    r0_in = bool(np.all(raw0 >= lo) and np.all(raw0 <= hi))
    if fi.get("raw_truth_in_bounds") is not rt_in:
        errs.append("fit_init:raw_truth_in_bounds_inconsistent")
    if fi.get("raw0_in_bounds") is not r0_in:
        errs.append("fit_init:raw0_in_bounds_inconsistent")
    if not (rt_in and r0_in):
        errs.append("fit_init:raw_points_out_of_bounds")
    seed_p = D1.d1_seed_perturb(truth_name, int(d), int(seed))
    g = np.asarray(np.random.default_rng(seed_p).standard_normal(n_raw),
                   dtype=np.float64)
    perturb_norm = float(np.linalg.norm(g))
    step = float(D1.D1_INIT_PERTURB_FRAC) * (hi - lo) * g
    step_norm = float(np.linalg.norm(step))
    raw_pre = raw_truth + step
    raw0_exp = np.clip(raw_pre, lo, hi)
    n_clipped_exp = int(np.sum(raw_pre != raw0_exp))
    if not (_is_num(fi.get("perturb_norm"))
            and _close(fi["perturb_norm"], perturb_norm,
                       atol=1e-12, rtol=1e-12)):
        errs.append("fit_init:perturb_norm_inconsistent")
    if not (_is_num(fi.get("step_norm"))
            and _close(fi["step_norm"], step_norm, atol=1e-11, rtol=1e-10)):
        errs.append("fit_init:step_norm_inconsistent")
    if not np.allclose(raw0, raw0_exp, rtol=0.0, atol=1e-12):
        errs.append("fit_init:raw0_inconsistent_with_seed_perturbation")
    if fi.get("n_clipped") != n_clipped_exp:
        errs.append("fit_init:n_clipped_inconsistent")
    if fi.get("all_finite") is not True:
        errs.append("fit_init:all_finite_must_be_true")
    if fi.get("error") is not None:
        errs.append("fit_init:error_must_be_null")
    return {"n_raw": n_raw, "bounds": bounds, "raw_truth": raw_truth,
            "raw0": raw0}


def _check_fit_summary(rec, n_raw, errs):
    fit = rec.get("fit")
    if not isinstance(fit, dict):
        errs.append("fit:not_dict")
        return None
    if set(fit.keys()) != FIT_KEYS:
        errs.append("fit:keys_mismatch")
    for k in ("optimizer_success", "optimizer_gtol_reached", "final_eval_ok",
              "mode_converged", "all_finite_result"):
        if not isinstance(fit.get(k), bool):
            errs.append(f"fit:{k}:not_bool")
    for k in ("objective_final", "mode_max_grad", "projected_grad_inf",
              "grad_inf", "runtime_seconds"):
        v = fit.get(k)
        if v is not None and not _is_num(v):
            errs.append(f"fit:{k}:not_finite_number_or_null")
    if not _is_num(fit.get("runtime_seconds")):
        errs.append("fit:runtime_seconds_invalid")
    elif float(fit["runtime_seconds"]) < 0.0:
        errs.append("fit:runtime_seconds_negative")
    nfm = fit.get("n_failure_messages")
    if not (isinstance(nfm, int) and not isinstance(nfm, bool) and nfm >= 0):
        errs.append("fit:n_failure_messages_invalid")
    msgs = fit.get("failure_messages")
    if not isinstance(msgs, list) or not all(isinstance(x, str) for x in msgs):
        errs.append("fit:failure_messages_invalid")
    elif len(msgs) > 20:
        errs.append("fit:failure_messages_too_long")
    elif isinstance(nfm, int) and nfm <= 20 and len(msgs) != nfm:
        errs.append("fit:failure_messages_count_inconsistent")
    raw_final = fit.get("raw_final")
    if raw_final is not None:
        if not isinstance(raw_final, list):
            errs.append("fit:raw_final_not_list")
        elif n_raw is not None and len(raw_final) != n_raw:
            errs.append("fit:raw_final_length_mismatch")
    return fit


def _check_params_parts(rec, link, family, d, fit_init, fit, truth_name, seed, errs):
    parts = rec.get("params_finite_parts")
    if not isinstance(parts, dict):
        errs.append("params_finite_parts:not_dict")
        parts = {}
    if set(parts.keys()) != PARAMS_PARTS_KEYS:
        errs.append("params_finite_parts:keys_mismatch")
    params = rec.get("fit_params")
    expected_params_finite = _params_expected_finite_dim(params, link, family, d)
    n_raw = fit_init.get("n_raw") if isinstance(fit_init, dict) else None
    bounds = fit_init.get("bounds") if isinstance(fit_init, dict) else None
    raw_final = fit.get("raw_final") if isinstance(fit, dict) else None
    expected_raw_final_ok = bool(
        isinstance(raw_final, list) and n_raw is not None
        and len(raw_final) == n_raw and all(_is_num(v) for v in raw_final))
    if parts.get("params_all_finite") is not expected_params_finite:
        errs.append("params_finite_parts:params_all_finite_inconsistent")
    if parts.get("raw_final_ok") is not expected_raw_final_ok:
        errs.append("params_finite_parts:raw_final_ok_inconsistent")
    rt = parts.get("raw_roundtrip")
    rt_ok = False
    if not isinstance(rt, dict):
        errs.append("raw_roundtrip:not_dict")
        rt = {}
    if set(rt.keys()) != ROUNDTRIP_KEYS:
        errs.append("raw_roundtrip:keys_mismatch")
    for k in ("ok", "params_decode_finite", "raw_roundtrip_finite",
              "raw_final_in_bounds"):
        if not isinstance(rt.get(k), bool):
            errs.append(f"raw_roundtrip:{k}:not_bool")
    rt_ok = rt.get("ok") is True
    expected_rt_ok = bool(rt.get("params_decode_finite") is True
                          and rt.get("raw_roundtrip_finite") is True)
    if rt_ok != expected_rt_ok:
        errs.append("raw_roundtrip:ok_inconsistent")
    if rt.get("raw_roundtrip_finite") is True:
        if not (_is_num(rt.get("raw_roundtrip_max_abs"))
                and float(rt["raw_roundtrip_max_abs"]) >= 0.0):
            errs.append("raw_roundtrip:max_abs_invalid")
    elif rt.get("raw_roundtrip_max_abs") is not None:
        errs.append("raw_roundtrip:max_abs_expected_null")
    bounds_arr = None
    if n_raw is not None and isinstance(n_raw, int) and not isinstance(n_raw, bool):
        bounds_arr = _arr(bounds, (int(n_raw), 2))
    expected_in_bounds = False
    if expected_raw_final_ok and bounds_arr is not None:
        rf = np.asarray(raw_final, dtype=np.float64)
        expected_in_bounds = bool(np.all(rf >= bounds_arr[:, 0])
                                  and np.all(rf <= bounds_arr[:, 1]))
    if rt.get("raw_final_in_bounds") is not expected_in_bounds:
        errs.append("raw_roundtrip:raw_final_in_bounds_inconsistent")
    if rt_ok and rt.get("error") is not None:
        errs.append("raw_roundtrip:error_expected_null_when_ok")
    if not rt_ok and not (isinstance(rt.get("error"), str) and rt.get("error")):
        errs.append("raw_roundtrip:error_required_when_not_ok")
    expected_params_finite = bool(
        expected_params_finite and expected_raw_final_ok and rt_ok)
    return expected_params_finite


def _check_numeric(rec, fit, final_tight, params_finite, fd, n_raw, errs):
    nc = rec.get("numeric_checks")
    if not isinstance(nc, dict):
        errs.append("numeric_checks:not_dict")
        nc = {}
    if set(nc.keys()) != NUMERIC_KEYS:
        errs.append("numeric_checks:keys_mismatch")
    for k in NUMERIC_KEYS:
        if not isinstance(nc.get(k), bool):
            errs.append(f"numeric_checks:{k}:not_bool")
    if not isinstance(fit, dict):
        fit = {}
    if not isinstance(final_tight, dict):
        final_tight = {}
    expected = {
        "fd_ok": bool(isinstance(fd, dict) and fd.get("ok") is True),
        "final_eval_ok": bool(fit.get("final_eval_ok") is True
                              and final_tight.get("ok") is True),
        "mode_converged": bool(fit.get("mode_converged") is True
                               and final_tight.get("mode_converged") is True),
        "mode_max_grad_ok": bool(
            _is_num(fit.get("mode_max_grad"))
            and float(fit["mode_max_grad"]) <= float(D1.MODE_GRAD_TOL)
            and _is_num(final_tight.get("mode_max_grad"))
            and float(final_tight["mode_max_grad"]) <= float(D1.MODE_GRAD_TOL)),
        "optimizer_gtol_reached": bool(fit.get("optimizer_gtol_reached") is True),
        "kkt_ok": bool(_is_num(final_tight.get("projected_grad_inf"))
                       and float(final_tight["projected_grad_inf"])
                       <= float(D1.KKT_TOL)),
        "result_all_finite": bool(fit.get("all_finite_result") is True
                                  and final_tight.get("all_finite") is True),
        "params_finite": bool(params_finite),
        "fd_all_finite": bool(isinstance(fd, dict)
                              and fd.get("all_finite") is True),
    }
    for k, v in expected.items():
        if nc.get(k) is not v:
            errs.append(f"numeric_checks:{k}:inconsistent")
    if rec.get("numeric_ok") is not bool(all(nc.get(k) is True
                                             for k in NUMERIC_KEYS)):
        errs.append("numeric_ok:inconsistent")
    return expected


def _check_recovery(rec, errs):
    r = rec.get("recovery")
    if not isinstance(r, dict):
        errs.append("recovery:not_dict")
        r = {}
    if set(r.keys()) != RECOVERY_KEYS:
        errs.append("recovery:keys_mismatch")
    if r.get("gh_order") != int(D1.D1_GH_MATCH_ORDER):
        errs.append("recovery:gh_order_mismatch")
    all_fin = r.get("all_finite")
    if not isinstance(all_fin, bool):
        errs.append("recovery:all_finite:not_bool")
        all_fin = False
    sets = r.get("sets")
    expected_ok = False
    if all_fin:
        if not isinstance(sets, dict) or set(sets.keys()) != {"init", "stationary"}:
            errs.append("recovery:sets_keys_mismatch")
            sets = {}
        max_vals = {"mean_rel": 0.0, "var_rel": 0.0, "cov_frob_rel": 0.0}
        clip_total = 0
        excess_list = []
        for label in ("init", "stationary"):
            row = sets.get(label)
            if not isinstance(row, dict):
                errs.append(f"recovery:{label}:not_dict")
                expected_ok = False
                continue
            if set(row.keys()) != RECOVERY_SET_KEYS:
                errs.append(f"recovery:{label}:keys_mismatch")
            m = int(D1.D1_M)
            tm = _arr(row.get("truth_mean"), (m,))
            tv = _arr(row.get("truth_var"), (m,))
            tc = _arr(row.get("truth_cov"), (m, m))
            fm = _arr(row.get("fit_mean"), (m,))
            fv = _arr(row.get("fit_var"), (m,))
            fc = _arr(row.get("fit_cov"), (m, m))
            row_arrays_ok = all(x is not None for x in (tm, tv, tc, fm, fv, fc))
            if not row_arrays_ok:
                errs.append(f"recovery:{label}:arrays_invalid")
            expected_m = _rel_vec_np(fm, tm) if row_arrays_ok else None
            expected_v = _rel_vec_np(fv, tv) if row_arrays_ok else None
            expected_c = _rel_frob_np(fc, tc) if row_arrays_ok else None
            vals = {k: row.get(k) for k in ("mean_rel", "var_rel", "cov_frob_rel")}
            expected_vals = {"mean_rel": expected_m, "var_rel": expected_v,
                             "cov_frob_rel": expected_c}
            for k, ev in expected_vals.items():
                if not _close_or_none(vals[k], ev, atol=1e-11, rtol=1e-9):
                    errs.append(f"recovery:{label}:{k}:inconsistent")
            row_fin = bool(
                row_arrays_ok and all(x is not None for x in expected_vals.values()))
            if row.get("all_finite") is not row_fin:
                errs.append(f"recovery:{label}:all_finite_inconsistent")
            if row_fin:
                for k in ("mean_rel", "var_rel", "cov_frob_rel"):
                    max_vals[k] = max(max_vals[k], float(expected_vals[k]))
            rc = row.get("rho_clip_count")
            if not (isinstance(rc, int) and not isinstance(rc, bool) and rc >= 0):
                errs.append(f"recovery:{label}:rho_clip_count_invalid")
            else:
                clip_total += int(rc)
            ex = row.get("max_abs_rho_excess")
            if ex is not None and not _is_num(ex):
                errs.append(f"recovery:{label}:max_abs_rho_excess_invalid")
            elif _is_num(ex):
                excess_list.append(float(ex))
        expected_max = {
            "mean_rel_max": max_vals["mean_rel"],
            "var_rel_max": max_vals["var_rel"],
            "cov_frob_rel_max": max_vals["cov_frob_rel"],
        }
        for k, ev in expected_max.items():
            if not _close_or_none(r.get(k), ev, atol=1e-11, rtol=1e-9):
                errs.append(f"recovery:{k}:inconsistent")
        if r.get("rho_clip_count") != clip_total:
            errs.append("recovery:rho_clip_count_inconsistent")
        expected_excess = max(excess_list) if excess_list else 0.0
        if not _close_or_none(r.get("max_abs_rho_excess"), expected_excess,
                              atol=1e-12, rtol=1e-10):
            errs.append("recovery:max_abs_rho_excess_inconsistent")
        expected_ok = bool(
            all(_is_num(r.get(k)) for k in expected_max)
            and max_vals["mean_rel"] <= float(D1.REC_MEAN_REL_TOL)
            and max_vals["var_rel"] <= float(D1.REC_VAR_REL_TOL)
            and max_vals["cov_frob_rel"] <= float(D1.REC_COV_FROB_TOL))
    else:
        for k in ("mean_rel_max", "var_rel_max", "cov_frob_rel_max"):
            if r.get(k) is not None:
                errs.append(f"recovery:{k}:expected_null_when_not_finite")
    if rec.get("recovery_ok") is not expected_ok:
        errs.append("recovery_ok:inconsistent")
    return r, expected_ok


def _check_test_nll(rec, errs):
    t = rec.get("test_nll")
    if not isinstance(t, dict):
        errs.append("test_nll:not_dict")
        t = {}
    if set(t.keys()) != TEST_NLL_KEYS:
        errs.append("test_nll:keys_mismatch")
    if t.get("test_shape") != [int(D1.D1_TEST_T), int(D1.D1_M)]:
        errs.append("test_nll:test_shape_mismatch")
    if t.get("gh_order") != int(D1.D1_GH_MATCH_ORDER):
        errs.append("test_nll:gh_order_mismatch")
    all_fin = t.get("all_finite")
    if not isinstance(all_fin, bool):
        errs.append("test_nll:all_finite:not_bool")
        all_fin = False
    if all_fin:
        vals = ("nll_true", "nll_fit", "abs_gap")
        if not all(_is_num(t.get(k)) for k in vals):
            errs.append("test_nll:values_invalid_when_all_finite")
            expected_ok = False
        else:
            gap = abs(float(t["nll_true"]) - float(t["nll_fit"]))
            if not _close(t["abs_gap"], gap, atol=1e-11, rtol=1e-9):
                errs.append("test_nll:abs_gap_inconsistent")
            expected_ok = bool(gap <= float(D1.REC_NLL_GAP_TOL))
    else:
        for k in ("nll_true", "nll_fit", "abs_gap"):
            if t.get(k) is not None:
                errs.append(f"test_nll:{k}:expected_null_when_not_finite")
        expected_ok = False
    if t.get("ok") is not expected_ok:
        errs.append("test_nll:ok_inconsistent")
    if all_fin and t.get("error") is not None:
        errs.append("test_nll:error_expected_null_when_finite")
    if t.get("ok") is True and not all_fin:
        errs.append("test_nll:ok_true_without_finite")
    return t, expected_ok


def _check_identifiability(rec, truth_name, d, seed, fit_init, fit, errs):
    ident = rec.get("identifiability")
    if not isinstance(ident, dict):
        errs.append("identifiability:not_dict")
        return
    if set(ident.keys()) != IDENT_KEYS:
        errs.append("identifiability:keys_mismatch")
    if ident.get("perturb_fraction") != float(D1.D1_IDENT_PERTURB_FRAC):
        errs.append("identifiability:perturb_fraction_mismatch")
    if ident.get("n_dirs_expected") != int(D1.D1_IDENT_DIRS):
        errs.append("identifiability:n_dirs_expected_mismatch")
    all_fin = ident.get("all_finite")
    if not isinstance(all_fin, bool):
        errs.append("identifiability:all_finite:not_bool")
        all_fin = False
    dirs = ident.get("directions")
    if not isinstance(dirs, list):
        errs.append("identifiability:directions:not_list")
        dirs = []
    n_raw = fit_init.get("n_raw") if isinstance(fit_init, dict) else None
    bounds = fit_init.get("bounds") if isinstance(fit_init, dict) else None
    raw_fit = fit.get("raw_final") if isinstance(fit, dict) else None
    bounds_arr = None
    raw_arr = None
    if isinstance(bounds, list):
        try:
            b = np.asarray(bounds, dtype=np.float64)
            if b.ndim == 2 and b.shape[1] == 2 and np.isfinite(b).all():
                bounds_arr = b
        except Exception:
            bounds_arr = None
    if isinstance(raw_fit, list) and all(_is_num(v) for v in raw_fit):
        raw_arr = np.asarray(raw_fit, dtype=np.float64)
    max_rel_list = []
    nll_diff_list = []
    dirs_fin_ok = True
    if all_fin and len(dirs) != int(D1.D1_IDENT_DIRS):
        errs.append("identifiability:direction_count_mismatch_when_finite")
        dirs_fin_ok = False
    for di, dr in enumerate(dirs):
        label = f"identifiability.direction[{di}]"
        if not isinstance(dr, dict):
            errs.append(f"{label}:not_dict")
            dirs_fin_ok = False
            continue
        if set(dr.keys()) != IDENT_DIR_KEYS:
            errs.append(f"{label}:keys_mismatch")
        if dr.get("dir_index") != di:
            errs.append(f"{label}:dir_index_mismatch")
        exp_seed = D1.d1_seed_ident(truth_name, int(d), int(seed), int(di))
        if dr.get("direction_seed") != exp_seed:
            errs.append(f"{label}:direction_seed_mismatch")
        if n_raw is not None and 0 < n_raw < 100000:
            rng = np.random.default_rng(exp_seed)
            vec = np.asarray(rng.standard_normal(n_raw), dtype=np.float64)
            nrm = float(np.linalg.norm(vec))
            direction = vec / nrm if nrm > 0.0 and math.isfinite(nrm) else None
            if direction is not None and bounds_arr is not None:
                lo = bounds_arr[:, 0]
                hi = bounds_arr[:, 1]
                step = float(D1.D1_IDENT_PERTURB_FRAC) * (hi - lo) * direction
                step_norm = float(np.linalg.norm(step))
                if not (_is_num(dr.get("step_norm"))
                        and _close(dr["step_norm"], step_norm,
                                   atol=1e-10, rtol=1e-9)):
                    errs.append(f"{label}:step_norm_inconsistent")
                if raw_arr is not None and raw_arr.shape == (n_raw,):
                    plus_pre = raw_arr + step
                    minus_pre = raw_arr - step
                    plus_raw = np.clip(plus_pre, lo, hi)
                    minus_raw = np.clip(minus_pre, lo, hi)
                    exp_plus_clip = int(np.sum(plus_pre != plus_raw))
                    exp_minus_clip = int(np.sum(minus_pre != minus_raw))
                    if dr.get("plus_n_clipped") != exp_plus_clip:
                        errs.append(f"{label}:plus_n_clipped_inconsistent")
                    if dr.get("minus_n_clipped") != exp_minus_clip:
                        errs.append(f"{label}:minus_n_clipped_inconsistent")
        mrd = dr.get("moments_rel_diff")
        dir_fin = dr.get("all_finite")
        if not isinstance(dir_fin, bool):
            errs.append(f"{label}:all_finite:not_bool")
            dir_fin = False
        if dir_fin:
            if not isinstance(mrd, dict):
                errs.append(f"{label}:moments_rel_diff_invalid")
                dirs_fin_ok = False
            else:
                mrd_max = mrd.get("max_relative_difference")
                if not _is_num(mrd_max):
                    errs.append(f"{label}:moments_rel_diff_max_invalid")
                    dirs_fin_ok = False
                elif not _close_or_none(dr.get("max_relative_difference"),
                                        mrd_max, atol=1e-11, rtol=1e-9):
                    errs.append(f"{label}:max_relative_difference_inconsistent")
                else:
                    max_rel_list.append(float(mrd_max))
            if not all(_is_num(dr.get(k)) for k in
                       ("nll_plus", "nll_minus", "nll_abs_diff")):
                errs.append(f"{label}:nll_values_invalid")
                dirs_fin_ok = False
            else:
                diff = abs(float(dr["nll_plus"]) - float(dr["nll_minus"]))
                if not _close(dr["nll_abs_diff"], diff,
                              atol=1e-11, rtol=1e-9):
                    errs.append(f"{label}:nll_abs_diff_inconsistent")
                else:
                    nll_diff_list.append(diff)
            if dr.get("error") is not None:
                errs.append(f"{label}:error_expected_null_when_finite")
        else:
            dirs_fin_ok = False
            if dr.get("error") is None:
                errs.append(f"{label}:error_missing_when_not_finite")
    if all_fin:
        if not dirs_fin_ok:
            errs.append("identifiability:all_finite_true_but_directions_failed")
        if max_rel_list:
            if not _close_or_none(ident.get("total_max_relative_difference"),
                                  max(max_rel_list), atol=1e-11, rtol=1e-9):
                errs.append("identifiability:total_max_relative_difference_inconsistent")
        else:
            errs.append("identifiability:total_max_relative_difference_missing")
        if nll_diff_list:
            if not _close_or_none(ident.get("total_nll_abs_diff_max"),
                                  max(nll_diff_list), atol=1e-11, rtol=1e-9):
                errs.append("identifiability:total_nll_abs_diff_max_inconsistent")
        else:
            errs.append("identifiability:total_nll_abs_diff_max_missing")
        if ident.get("error") is not None:
            errs.append("identifiability:error_expected_null_when_finite")
    else:
        if ident.get("total_max_relative_difference") is not None:
            errs.append("identifiability:total_max_relative_difference_expected_null")
        if ident.get("total_nll_abs_diff_max") is not None:
            errs.append("identifiability:total_nll_abs_diff_max_expected_null")


def _validate_record(rec, expected_key):
    errs = []
    if not isinstance(rec, dict):
        return ["record:not_dict"]
    truth_name, d, seed = expected_key
    if set(rec.keys()) != RECORD_KEYS:
        errs.append(f"record:keys_mismatch:missing={sorted(RECORD_KEYS - set(rec.keys()))}"
                    f":extra={sorted(set(rec.keys()) - RECORD_KEYS)}")
    if rec.get("truth_name") != truth_name:
        errs.append("record:truth_name_mismatch")
    if rec.get("d") != int(d):
        errs.append("record:d_mismatch")
    if rec.get("seed") != int(seed):
        errs.append("record:seed_mismatch")
    link, family = D1.TRUTH_LINK_FAMILY[truth_name]
    if rec.get("link") != link:
        errs.append("record:link_mismatch")
    if rec.get("family") != family:
        errs.append("record:family_mismatch")
    if rec.get("Y_shape") != [int(D1.D1_T), int(D1.D1_M)]:
        errs.append("record:Y_shape_mismatch")
    if not _is_num(rec.get("runtime_seconds")) or float(rec["runtime_seconds"]) < 0.0:
        errs.append("record:runtime_seconds_invalid")
    is_error = rec.get("error") is not None
    if is_error and not (isinstance(rec.get("error"), str) and rec.get("error")):
        errs.append("record:error_not_nonempty_string")
    truth_params = rec.get("truth_params")
    if not is_error:
        if not _params_expected_finite_dim(truth_params, link, family, int(d)):
            errs.append("record:truth_params_invalid")
        expected_flags = _expected_fit_flags(link, family)
        if rec.get("fit_flags") != expected_flags:
            errs.append("record:fit_flags_mismatch")
    else:
        if truth_params != {}:
            errs.append("record:error_record_truth_params_not_empty")
        if rec.get("fit_flags") != {}:
            errs.append("record:error_record_fit_flags_not_empty")
    fit_init = _check_fit_init(rec, truth_name, int(d), int(seed), is_error, errs)
    n_raw = fit_init.get("n_raw") if isinstance(fit_init, dict) else None
    fd = _check_fd(rec, truth_name, int(d), int(seed), n_raw, errs)
    fit = _check_fit_summary(rec, n_raw, errs)
    final_tight = rec.get("final_tight")
    _check_tight_summary(final_tight, "final_tight", errs)
    params_finite = _check_params_parts(
        rec, link, family, int(d), fit_init, fit, truth_name, int(seed), errs)
    _check_numeric(rec, fit, final_tight, params_finite, fd, n_raw, errs)
    recovery, recovery_ok = _check_recovery(rec, errs)
    test_nll, test_ok = _check_test_nll(rec, errs)
    _check_identifiability(rec, truth_name, int(d), int(seed),
                           fit_init, fit, errs)
    expected_recovery_pass = bool(
        recovery_ok and test_ok
        and recovery.get("all_finite") is True
        and test_nll.get("all_finite") is True)
    if rec.get("recovery_pass") is not expected_recovery_pass:
        errs.append("recovery_pass:inconsistent")
    expected_all_fin = bool(
        isinstance(fd, dict) and fd.get("all_finite") is True
        and isinstance(rec.get("numeric_checks"), dict)
        and rec["numeric_checks"].get("result_all_finite") is True
        and params_finite
        and recovery.get("all_finite") is True
        and test_nll.get("all_finite") is True
        and isinstance(final_tight, dict)
        and final_tight.get("all_finite") is True)
    if rec.get("all_finite") is not expected_all_fin:
        errs.append("record:all_finite_inconsistent")
    if is_error:
        nc = rec.get("numeric_checks")
        if not isinstance(nc, dict) or any(v is not False for v in nc.values()):
            errs.append("record:error_record_numeric_checks_not_all_false")
        if rec.get("numeric_ok") is not False:
            errs.append("record:error_record_numeric_ok_not_false")
        if rec.get("recovery_ok") is not False:
            errs.append("record:error_record_recovery_ok_not_false")
        if rec.get("recovery_pass") is not False:
            errs.append("record:error_record_recovery_pass_not_false")
        if rec.get("all_finite") is not False:
            errs.append("record:error_record_all_finite_not_false")
        if rec.get("fit_params") is not None:
            errs.append("record:error_record_fit_params_not_null")
    return [f"{truth_name}|d={int(d)}|seed={int(seed)}:{e}" for e in errs]


def _recompute_groups(results):
    group_summaries = {}
    group_gates = {}
    n_seeds = len(D1.D1_SEEDS)
    min_pass = int(math.ceil(float(D1.REC_MIN_SEED_FRAC) * n_seeds - 1e-12))
    all_groups_complete = True
    all_frac_ok = True
    for truth_name in D1.TRUTH_NAMES:
        link, family = D1.TRUTH_LINK_FAMILY[truth_name]
        for d in D1.D1_DIMS:
            key = f"{truth_name}|d={int(d)}"
            grp = [r for r in results
                   if isinstance(r, dict)
                   and r.get("truth_name") == truth_name
                   and r.get("d") == int(d)]
            n_rec = len(grp)
            n_pass = int(sum(1 for r in grp if r.get("recovery_pass") is True))
            frac = float(n_pass / n_rec) if n_rec else None
            complete = bool(n_rec == n_seeds)
            frac_ok = bool(complete and n_pass >= min_pass)
            grp_numeric = bool(bool(grp) and all(
                r.get("numeric_ok") is True for r in grp))
            grp_fd = bool(bool(grp) and all(
                isinstance(r.get("fd"), dict)
                and r["fd"].get("ok") is True
                and r["fd"].get("all_finite") is True for r in grp))
            grp_mode = bool(bool(grp) and all(
                isinstance(r.get("numeric_checks"), dict)
                and r["numeric_checks"].get("mode_converged") is True
                and r["numeric_checks"].get("mode_max_grad_ok") is True
                for r in grp))
            grp_kkt = bool(bool(grp) and all(
                isinstance(r.get("numeric_checks"), dict)
                and r["numeric_checks"].get("kkt_ok") is True
                and r["numeric_checks"].get("optimizer_gtol_reached") is True
                and r["numeric_checks"].get("final_eval_ok") is True
                for r in grp))
            grp_finite = bool(bool(grp) and all(
                r.get("all_finite") is True for r in grp))
            group_summaries[key] = {
                "truth_name": truth_name, "link": link, "family": family,
                "d": int(d), "n_records": int(n_rec),
                "n_recovery_pass": int(n_pass),
                "recovery_fraction": C.safe_float(frac),
                "min_pass_required": int(min_pass),
                "recovery_pass_seeds": [int(r["seed"]) for r in grp
                                        if r.get("recovery_pass") is True],
                "failed_recovery_seeds": [int(r["seed"]) for r in grp
                                          if r.get("recovery_pass") is not True],
                "n_numeric_ok": int(sum(1 for r in grp
                                        if r.get("numeric_ok") is True)),
                "n_fd_ok": int(sum(1 for r in grp
                                   if isinstance(r.get("fd"), dict)
                                   and r["fd"].get("ok") is True
                                   and r["fd"].get("all_finite") is True)),
                "all_fit_numeric_ok": grp_numeric,
                "all_fd_ok": grp_fd,
                "all_mode_ok": grp_mode,
                "all_kkt_ok": grp_kkt,
                "all_seed_recovery_pass": bool(
                    bool(grp) and all(r.get("recovery_pass") is True
                                      for r in grp)),
                "all_finite": grp_finite,
            }
            group_gates[key] = {
                "complete": complete,
                "recovery_fraction_ok": frac_ok,
                "all_fit_numeric_ok": grp_numeric,
                "all_fd_ok": grp_fd,
                "all_mode_ok": grp_mode,
                "all_kkt_ok": grp_kkt,
                "all_finite": grp_finite,
            }
            all_groups_complete = all_groups_complete and complete
            all_frac_ok = all_frac_ok and frac_ok
    return group_summaries, group_gates, all_groups_complete, all_frac_ok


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


def build_document():
    t0 = time.time()
    snapshot_start = _snapshot()
    proto_ctx = D1.check_protocol()
    p0_ctx = D1.check_p0_prerequisite()
    cs = _Checks()

    proto_scan = _scan_json(REL_PROTOCOL)
    result_scan = _scan_json(REL_RESULT)
    cs.add("protocol_strict_finite", bool(
        proto_scan["exists"] and proto_scan["parse_ok"]
        and proto_scan["strict_finite"]),
        detail={k: proto_scan[k] for k in
                ("path", "exists", "parse_ok", "raw_nonfinite_count",
                 "recursive_finite", "strict_finite", "error", "sha256")})
    cs.add("result_strict_finite", bool(
        result_scan["exists"] and result_scan["parse_ok"]
        and result_scan["strict_finite"]),
        detail={k: result_scan[k] for k in
                ("path", "exists", "parse_ok", "raw_nonfinite_count",
                 "recursive_finite", "strict_finite", "error", "sha256")})

    proto_ok = bool(
        proto_ctx.get("ok") is True
        and not proto_ctx.get("errors")
        and proto_ctx.get("proto") is not None
        and proto_ctx.get("checks", {}).get("schema_ok") is True
        and proto_ctx.get("checks", {}).get("canonical_body_sha_ok") is True)
    cs.add("protocol_checks", proto_ok, detail={
        "ok": proto_ctx.get("ok"),
        "errors": proto_ctx.get("errors"),
        "protocol_sha256": proto_ctx.get("protocol_sha256"),
        "protocol_file_sha256": proto_ctx.get("protocol_file_sha256"),
        "body_sha256": proto_ctx.get("body_sha256"),
        "design_sha256": proto_ctx.get("design_sha256"),
        "plan_sha256": proto_ctx.get("plan_sha256"),
    }, errors=proto_ctx.get("errors") if not proto_ok else None)

    cs.add("p0_prerequisite", bool(
        p0_ctx.get("ok") is True and not p0_ctx.get("errors")),
        detail={
            "ok": p0_ctx.get("ok"),
            "errors": p0_ctx.get("errors"),
            "checks": p0_ctx.get("checks"),
            "p0_score_summary": p0_ctx.get("p0_score_summary"),
            "p0_validation_summary": p0_ctx.get("p0_validation_summary"),
        }, errors=p0_ctx.get("errors") if p0_ctx.get("ok") is not True else None)

    p0_actual_now = {rel: (D1.sha_file(ROOT / rel) if (ROOT / rel).is_file()
                           else None)
                     for rel in D1.P0_FROZEN_FILE_SHA}
    v1_actual_now = {rel: (D1.sha_file(ROOT / rel) if (ROOT / rel).is_file()
                           else None)
                     for rel in D1.V1_PINNED_SHA}
    cs.add("p0_frozen_sha_preserved",
           bool(p0_actual_now == D1.P0_FROZEN_FILE_SHA),
           detail={"n_expected": len(D1.P0_FROZEN_FILE_SHA),
                   "n_matched": sum(1 for k, v in D1.P0_FROZEN_FILE_SHA.items()
                                    if p0_actual_now.get(k) == v)})
    cs.add("v1_pinned_sha_preserved",
           bool(v1_actual_now == D1.V1_PINNED_SHA),
           detail={"n_expected": len(D1.V1_PINNED_SHA),
                   "n_matched": sum(1 for k, v in D1.V1_PINNED_SHA.items()
                                    if v1_actual_now.get(k) == v)})

    res = result_scan.get("doc") if result_scan["parse_ok"] else None
    has_res = isinstance(res, dict)
    cs.add("result_present_dict", has_res, detail={"present": has_res})

    result_header_ok = False
    grid_ok = False
    complete_ok = False
    record_errs_all = []
    group_summaries_ok = False
    group_gates_ok = False
    gates_ok = False
    d1_gate_ok = False
    counts_ok = False
    result_finite_field_ok = False
    recomputed_gates = {}
    recomputed_group_summaries = {}
    recomputed_group_gates = {}
    record_count = 0
    unique_count = 0
    group_complete_count = 0
    failed_gate_list = []
    scientific_all_ok = False
    result_gates_saved = {}
    if has_res:
        result_header_ok = bool(
            res.get("schema") == D1.SCHEMA_RESULT
            and res.get("module") == "etgi_v2_d1_synthetic"
            and res.get("command") == "formal"
            and res.get("protocol_sha256") == proto_ctx.get("protocol_sha256")
            and res.get("protocol_file_sha256")
            == proto_ctx.get("protocol_file_sha256")
            and res.get("design_sha256") == proto_ctx.get("design_sha256")
            and res.get("plan_sha256") == proto_ctx.get("plan_sha256")
            and res.get("protocol_path") == REL_PROTOCOL
            and res.get("p0_protocol_sha256") == p0_ctx.get("p0_protocol_sha256")
            and res.get("p0_protocol_file_sha256")
            == p0_ctx.get("p0_protocol_file_sha256")
            and res.get("p0_design_sha256") == p0_ctx.get("p0_design_sha256")
            and res.get("p0_plan_sha256") == p0_ctx.get("p0_plan_sha256")
            and res.get("p0_score_sha256") == p0_ctx.get("p0_score_sha256")
            and res.get("p0_validation_sha256")
            == p0_ctx.get("p0_validation_sha256")
            and res.get("p0_prerequisite_ok") is True
            and res.get("v1_preserved_failed") is True
            and res.get("same_mice_caveat") == D1.SAME_MICE_CAVEAT
            and res.get("g_dev_caveat") == D1.G_DEV_CAVEAT
            and res.get("baseline_commit") == C.ETGI_BASELINE_COMMIT
            and res.get("status_text") == D1.STATUS_TEXT
            and res.get("schema_protocol") == {
                "path": REL_PROTOCOL,
                "sha256": proto_ctx.get("protocol_sha256")}
            and _compliance_flags_ok(res)
        )
        cs.add("result_header_provenance_and_flags", result_header_ok,
               errors=None if result_header_ok else ["result_header_mismatch"])
        p0_block = res.get("p0_prerequisite")
        p0_block_ok = bool(
            isinstance(p0_block, dict)
            and p0_block.get("ok") is True
            and p0_block.get("errors") == []
            and p0_block.get("checks") == p0_ctx.get("checks")
            and p0_block.get("p0_score_summary")
            == p0_ctx.get("p0_score_summary")
            and p0_block.get("p0_validation_summary")
            == p0_ctx.get("p0_validation_summary"))
        cs.add("result_p0_prerequisite_block", p0_block_ok,
               errors=None if p0_block_ok else ["result_p0_prerequisite_block_mismatch"])
        cs.add("result_blocked_flags_clear", bool(
            res.get("blocked_by_p0") is False
            and res.get("blocked_by_protocol") is False
            and res.get("blocked_by") == []
            and res.get("blocked_reasons") == []),
            errors=None if (res.get("blocked_by_p0") is False
                            and res.get("blocked_by_protocol") is False
                            and res.get("blocked_by") == []
                            and res.get("blocked_reasons") == [])
            else ["result_blocked_flags_not_clear"])
        cs.add("result_protocol_checks_match",
               res.get("protocol_checks") == proto_ctx.get("checks"),
               errors=None if res.get("protocol_checks") == proto_ctx.get("checks")
               else ["result_protocol_checks_mismatch"])

        grid_expected = {
            "truths": list(D1.TRUTH_NAMES),
            "truth_link_family": {
                k: {"link": v[0], "family": v[1]}
                for k, v in D1.TRUTH_LINK_FAMILY.items()},
            "dims": [int(x) for x in D1.D1_DIMS],
            "seeds": [int(x) for x in D1.D1_SEEDS],
            "T": int(D1.D1_T), "M": int(D1.D1_M),
            "test_T": int(D1.D1_TEST_T),
            "gh_match_order": int(D1.D1_GH_MATCH_ORDER),
            "thresholds": _expected_thresholds(),
            "seed_prefixes": _expected_seed_prefixes(),
            "gate_order": list(D1.GATE_ORDER),
        }
        grid_errs = [f"grid:{k}:mismatch" for k, v in grid_expected.items()
                     if res.get(k) != v]
        if res.get("gate_order") is not None and res.get("gate_order") != list(D1.GATE_ORDER):
            if "grid:gate_order:mismatch" not in grid_errs:
                grid_errs.append("grid:gate_order:mismatch")
        grid_ok = not grid_errs
        cs.add("result_grid_and_thresholds", grid_ok, errors=grid_errs or None)

        results = res.get("results")
        if not isinstance(results, list):
            results = []
            record_errs_all.append("results:not_list")
        expected_keys = _expected_keys()
        observed_keys = [
            (r.get("truth_name"), r.get("d"), r.get("seed"))
            if isinstance(r, dict) else (None, None, None)
            for r in results]
        unique_keys = set(observed_keys)
        record_count = len(results)
        unique_count = len(unique_keys)
        complete_ok = bool(
            record_count == len(expected_keys)
            and observed_keys == expected_keys
            and unique_count == len(expected_keys)
            and not record_errs_all)
        if record_count != len(expected_keys):
            record_errs_all.append(
                f"results:count_mismatch:got={record_count}:expected={len(expected_keys)}")
        if observed_keys != expected_keys:
            record_errs_all.append("results:grid_order_or_keys_mismatch")
        if unique_count != len(expected_keys):
            record_errs_all.append(
                f"results:unique_count_mismatch:got={unique_count}:expected={len(expected_keys)}")
        if not isinstance(res.get("results"), list):
            complete_ok = False
        cs.add("results_exact_90_unique_grid", complete_ok,
               detail={"n_records": record_count,
                       "n_unique": unique_count,
                       "n_expected": len(expected_keys)},
               errors=None if complete_ok else record_errs_all[:20])

        per_record_errs = []
        for i, rec in enumerate(results):
            if i >= len(expected_keys):
                break
            errs = _validate_record(rec, expected_keys[i])
            if errs:
                per_record_errs.extend(errs[:20])
                if len(per_record_errs) >= 80:
                    break
        cs.add("record_structure_gate_consistency", not per_record_errs,
               detail={"n_records_checked": record_count,
                       "n_error_lines": len(per_record_errs)},
               errors=None if not per_record_errs else per_record_errs[:80])

        all_groups_complete_re = False
        all_frac_ok_re = False
        if results:
            (recomputed_group_summaries, recomputed_group_gates,
             all_groups_complete_re, all_frac_ok_re) = _recompute_groups(results)
        else:
            (recomputed_group_summaries, recomputed_group_gates,
             all_groups_complete_re, all_frac_ok_re) = _recompute_groups([])
        group_keys_expected = set(recomputed_group_summaries.keys())
        group_summaries_ok = bool(
            isinstance(res.get("group_summaries"), dict)
            and set(res.get("group_summaries").keys()) == group_keys_expected
            and res.get("group_summaries") == recomputed_group_summaries)
        cs.add("group_summaries_recomputed_match", group_summaries_ok,
               detail={"n_groups_expected": len(group_keys_expected),
                       "n_groups_saved": len(res.get("group_summaries"))
                       if isinstance(res.get("group_summaries"), dict) else None},
               errors=None if group_summaries_ok else ["group_summaries_mismatch"])
        group_gates_ok = bool(
            isinstance(res.get("group_gates"), dict)
            and set(res.get("group_gates").keys()) == group_keys_expected
            and res.get("group_gates") == recomputed_group_gates)
        cs.add("group_gates_recomputed_match", group_gates_ok,
               detail={"n_groups_expected": len(group_keys_expected),
                       "n_groups_saved": len(res.get("group_gates"))
                       if isinstance(res.get("group_gates"), dict) else None},
               errors=None if group_gates_ok else ["group_gates_mismatch"])

        all_fit_numeric_ok_re = bool(
            bool(results) and all(isinstance(r, dict)
                                  and r.get("numeric_ok") is True
                                  for r in results))
        fd_all_ok_re = bool(
            bool(results) and all(
                isinstance(r, dict) and isinstance(r.get("fd"), dict)
                and r["fd"].get("ok") is True
                and r["fd"].get("all_finite") is True
                for r in results))
        mode_all_ok_re = bool(
            bool(results) and all(
                isinstance(r, dict)
                and isinstance(r.get("numeric_checks"), dict)
                and r["numeric_checks"].get("mode_converged") is True
                and r["numeric_checks"].get("mode_max_grad_ok") is True
                for r in results))
        kkt_all_ok_re = bool(
            bool(results) and all(
                isinstance(r, dict)
                and isinstance(r.get("numeric_checks"), dict)
                and r["numeric_checks"].get("kkt_ok") is True
                and r["numeric_checks"].get("optimizer_gtol_reached") is True
                and r["numeric_checks"].get("final_eval_ok") is True
                for r in results))
        finite_all_ok_re = bool(
            bool(results) and all(isinstance(r, dict)
                                  and r.get("all_finite") is True
                                  for r in results))
        recomputed_gates = {
            "p0_prerequisite_ok": bool(p0_ctx.get("ok") is True),
            "protocol_ok": bool(proto_ctx.get("ok") is True),
            "complete_all_records": bool(complete_ok),
            "all_fit_numeric_ok": bool(all_fit_numeric_ok_re),
            "fd_all_ok": bool(fd_all_ok_re),
            "mode_all_ok": bool(mode_all_ok_re),
            "kkt_all_ok": bool(kkt_all_ok_re),
            "finite_all_ok": bool(finite_all_ok_re),
            "all_groups_complete": bool(all_groups_complete_re),
            "recovery_fraction_all_ok": bool(all_frac_ok_re),
        }
        recomputed_gates["all_ok"] = bool(
            all(recomputed_gates[g] is True
                for g in D1.GATE_ORDER if g != "all_ok"))
        recomputed_gates = {g: bool(recomputed_gates[g])
                            for g in D1.GATE_ORDER}
        result_gates_saved = res.get("gates") if isinstance(res.get("gates"), dict) else {}
        gates_ok = bool(
            isinstance(res.get("gates"), dict)
            and res.get("gates") == recomputed_gates)
        cs.add("top_level_gates_recomputed_match", gates_ok,
               detail={"saved": _finite_safe(result_gates_saved),
                       "recomputed": _finite_safe(recomputed_gates)},
               errors=None if gates_ok else ["top_level_gates_mismatch"])
        d1_gate_saved = res.get("d1_gate")
        expected_d1_gate = {
            "pass": bool(recomputed_gates["all_ok"]),
            "gates": recomputed_gates,
            "failed_gates": [g for g in D1.GATE_ORDER
                             if g != "all_ok" and recomputed_gates[g] is not True],
            "blocked_by": [],
        }
        d1_gate_ok = bool(isinstance(d1_gate_saved, dict)
                          and d1_gate_saved == expected_d1_gate)
        cs.add("d1_gate_block_recomputed_match", d1_gate_ok,
               errors=None if d1_gate_ok else ["d1_gate_mismatch"])
        saved_group_gates = res.get("group_gates") if isinstance(
            res.get("group_gates"), dict) else {}
        n_groups_complete_re = int(sum(
            1 for g in recomputed_group_gates.values()
            if isinstance(g, dict) and g.get("complete") is True))
        counts_ok = bool(
            res.get("n_records") == len(results)
            and res.get("expected_n_records") == len(expected_keys)
            and res.get("n_unique_records") == len(unique_keys)
            and res.get("n_groups") == len(recomputed_group_summaries)
            and res.get("n_groups_complete") == n_groups_complete_re)
        cs.add("result_counts_recomputed_match", counts_ok,
               detail={"n_records": res.get("n_records"),
                       "n_unique_records": res.get("n_unique_records"),
                       "n_groups": res.get("n_groups"),
                       "n_groups_complete": res.get("n_groups_complete")},
               errors=None if counts_ok else ["result_counts_mismatch"])
        result_finite_field_ok = bool(
            res.get("all_finite") is bool(
                recomputed_gates["finite_all_ok"]
                and result_scan.get("strict_finite") is True))
        cs.add("result_all_finite_flag_consistent", result_finite_field_ok,
               errors=None if result_finite_field_ok else
               ["result_all_finite_flag_inconsistent"])
        scientific_all_ok = bool(recomputed_gates.get("all_ok") is True)
        failed_gate_list = [g for g in D1.GATE_ORDER
                            if g != "all_ok" and recomputed_gates.get(g) is not True]
        group_complete_count = n_groups_complete_re

    snapshot_before_write = _snapshot()
    unchanged_before_write = bool(snapshot_start == snapshot_before_write)
    cs.add("inputs_unchanged_before_write", unchanged_before_write,
           detail={"n_inputs": len(snapshot_start)},
           errors=None if unchanged_before_write else
           ["input_file_changed_during_validation"])

    for key in ("protocol_strict_finite", "result_strict_finite",
                "protocol_checks", "p0_prerequisite", "p0_frozen_sha_preserved",
                "v1_pinned_sha_preserved", "result_present_dict",
                "result_header_provenance_and_flags",
                "result_p0_prerequisite_block", "result_blocked_flags_clear",
                "result_protocol_checks_match", "result_grid_and_thresholds",
                "results_exact_90_unique_grid",
                "record_structure_gate_consistency",
                "group_summaries_recomputed_match",
                "group_gates_recomputed_match",
                "top_level_gates_recomputed_match",
                "d1_gate_block_recomputed_match", "result_counts_recomputed_match",
                "result_all_finite_flag_consistent",
                "inputs_unchanged_before_write"):
        if key not in cs.checks:
            cs.add(key, False, errors=[f"check_missing:{key}"])

    all_checks_pass = bool(cs.ok() and not cs.errors)
    all_inputs_finite = bool(
        proto_scan.get("strict_finite") is True
        and result_scan.get("strict_finite") is True)
    doc = D1.d1_header(D1.SCHEMA_VALIDATION, proto_ctx, p0_ctx)
    doc.update({
        "module": "etgi_v2_d1_validation",
        "command": "formal",
        "protocol_sha256": proto_ctx.get("protocol_sha256"),
        "protocol_file_sha256": proto_ctx.get("protocol_file_sha256"),
        "design_sha256": proto_ctx.get("design_sha256"),
        "plan_sha256": proto_ctx.get("plan_sha256"),
        "result_path": REL_RESULT,
        "result_file_sha256": result_scan.get("sha256"),
        "result_schema": res.get("schema") if isinstance(res, dict) else None,
        "p0_frozen_file_sha256": p0_actual_now,
        "v1_pinned_sha256": v1_actual_now,
        "checks": cs.checks,
        "checks_order": list(cs.checks.keys()),
        "n_checks": len(cs.checks),
        "n_checks_passed": int(sum(1 for c in cs.checks.values()
                                   if c.get("ok") is True)),
        "all_checks_pass": all_checks_pass,
        "errors": list(cs.errors),
        "inputs_unchanged_before_write": unchanged_before_write,
        "input_files_sha256": snapshot_before_write,
        "n_inputs": len(snapshot_before_write),
        "n_records": int(record_count),
        "n_unique_records": int(unique_count),
        "n_groups_complete": int(group_complete_count),
        "scientific_all_ok": bool(scientific_all_ok),
        "scientific_failed_gates": list(failed_gate_list),
        "saved_gates": _finite_safe(result_gates_saved),
        "recomputed_gates": _finite_safe(recomputed_gates),
        "validation_scope": (
            "structural/provenance/consistency validation only; "
            "scientific failures are reported, not converted to passes"),
        "runtime_seconds": C.safe_float(float(time.time() - t0)),
        "all_finite": bool(all_inputs_finite and V.all_finite_obj(cs.checks)),
    })
    doc["all_finite"] = bool(all_inputs_finite and V.all_finite_obj(doc))
    strict_doc = bool(V.all_finite_obj(doc))
    if not strict_doc:
        doc = _finite_safe(doc)
        all_checks_pass = False
        doc["all_checks_pass"] = False
        doc["errors"].append("validation_artifact_nonfinite")
        doc["all_finite"] = False
    return doc


def cmd_formal():
    doc = build_document()
    if not V.all_finite_obj(doc):
        raise RuntimeError("D1 validation document contains non-finite values")
    if not doc.get("inputs_unchanged_before_write", False):
        if D1.VALIDATION_PATH.exists():
            D1.VALIDATION_PATH.unlink()
        raise RuntimeError("D1 validation inputs changed before write")
    D1.write_json(D1.VALIDATION_PATH, doc)
    after = _snapshot()
    if after != doc.get("input_files_sha256"):
        if D1.VALIDATION_PATH.exists():
            D1.VALIDATION_PATH.unlink()
        raise RuntimeError("D1 validation inputs changed after write")
    print(f"WROTE {D1.VALIDATION_PATH} all_checks_pass={doc['all_checks_pass']} "
          f"errors={len(doc['errors'])} scientific_all_ok={doc['scientific_all_ok']} "
          f"runtime={doc['runtime_seconds']:.2f}s")
    if not doc["all_checks_pass"]:
        print("D1_VALIDATION_FAILED")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["formal"])
    args = ap.parse_args()
    if args.mode == "formal":
        doc = cmd_formal()
        sys.exit(0 if doc.get("all_checks_pass") is True else 1)


if __name__ == "__main__":
    main()
