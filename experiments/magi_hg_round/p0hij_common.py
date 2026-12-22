"""Shared helpers for MAGI-HG P0-H/I/J (new files only; frozen modules read-only)."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq
from scipy.special import betainc, gammainc, gammaln

from experiments.magi_hg_round import p0defg_common as C

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/p0hij_protocol.json"
DESIGN_DOC = "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md"
SCHEMA = "magi_hg.p0hij.protocol.v1"

FROZEN_SHA = {
    "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md": "71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc",
    "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md": "ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6",
    "results/magi_hg/p0defg_protocol.json": "5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2",
    "experiments/magi_hg_round/m6_plds.py": "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e",
    "docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md": "fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c",
    "results/magi_hg/p0e_emission_ablation_sim.json": "968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4",
    "experiments/magi_hg_round/p0defg_common.py": "8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560",
    "experiments/magi_hg_round/p0e_emission_ablation.py": "c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708",
    "experiments/magi_hg_round/p0g_optimizer_audit.py": "9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa",
}

ANIMALS = C.ANIMALS
PROBES = C.PROBES
DT = C.DT
FIT_BINS = C.FIT_BINS
EVAL_BINS = C.EVAL_BINS
TOTAL_BINS = C.TOTAL_BINS
ORIGINS = C.ORIGINS
HORIZON = C.HORIZON
GH_ORDER = 128
LMAX = 500.0
TAIL_THRESHOLDS = C.TAIL_THRESHOLDS


def sha_file(path: str | Path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_json(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8"))


def json_native(obj):
    if isinstance(obj, dict):
        return {str(k): json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return obj
    return obj


def write_json(path: str | Path, obj: dict) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(json_native(obj), indent=1, sort_keys=True, allow_nan=True) + "\n",
                   encoding="utf-8")
    tmp.replace(p)
    return p


def all_finite(obj) -> bool:
    if obj is None or isinstance(obj, (str, bool)):
        return True
    if isinstance(obj, (int, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(np.isfinite(obj))
    if isinstance(obj, dict):
        return all(all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_finite(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all()) if np.issubdtype(obj.dtype, np.number) else True
    return True


def seed_for(*parts) -> int:
    return C.seed_for(*parts)


def params_np(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = float(v)
        elif isinstance(v, str):
            out[k] = v
        else:
            out[k] = np.asarray(v, dtype=np.float64).copy()
    return out


def sha_check_protocol(proto: dict | None = None) -> dict:
    proto = load_json(PROTOCOL_PATH) if proto is None else proto
    checks = {}
    checks["schema"] = proto.get("schema") == SCHEMA
    checks["scored_false"] = proto.get("scored") is False
    checks["promotion_none"] = proto.get("promotion") == "none"
    checks["design_doc"] = proto.get("design_doc") == DESIGN_DOC
    checks["design_doc_sha"] = (
        bool((ROOT / DESIGN_DOC).is_file())
        and proto.get("design_doc_sha256") == sha_file(DESIGN_DOC)
    )
    scope = proto.get("scope", {})
    checks["hold"] = (
        scope.get("real_panel_joint_fit_authorized") is False
        and scope.get("real_panel_joint_fit_executed") is False
    )
    frozen_ok = True
    frozen_actual = {}
    for rel, exp in FROZEN_SHA.items():
        actual = sha_file(rel) if (ROOT / rel).is_file() else None
        frozen_actual[rel] = actual
        frozen_ok = frozen_ok and actual == exp
    checks["frozen_files"] = bool(frozen_ok)
    refs_ok = True
    ref_details = {}
    for key, ref in proto.get("references", {}).items():
        path = ref.get("path")
        actual = sha_file(path) if path and (ROOT / path).is_file() else None
        ok = actual == ref.get("sha256")
        refs_ok = refs_ok and ok
        ref_details[key] = {"path": path, "expected": ref.get("sha256"), "actual": actual, "ok": ok}
    checks["references"] = bool(refs_ok)
    return {
        "ok": bool(all(checks.values())),
        "checks": checks,
        "protocol_sha256": sha_file(PROTOCOL_PATH),
        "design_sha256": sha_file(DESIGN_DOC),
        "frozen_actual": frozen_actual,
        "reference_details": ref_details,
    }


def require_protocol() -> dict:
    proto = load_json(PROTOCOL_PATH)
    info = sha_check_protocol(proto)
    if not info["ok"]:
        bad = [k for k, v in info["checks"].items() if not v]
        raise RuntimeError(f"protocol verification failed: {bad}")
    return proto


def poisson_tail_upper(k: np.ndarray | int, lam: np.ndarray) -> np.ndarray:
    """Correct Poisson upper tail P(Y >= k) = gammainc(k, lam)."""
    k_arr = np.asarray(k, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    return gammainc(k_arr, lam)


def nb_tail_upper(k: np.ndarray | int, lam: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Correct NB upper tail P(Y >= k) = betainc(k, r, lam/(r+lam))."""
    return betainc(np.asarray(k, dtype=np.float64), np.asarray(r, dtype=np.float64),
                   np.asarray(lam, dtype=np.float64) / (np.asarray(lam, dtype=np.float64) + np.asarray(r, dtype=np.float64)))


def check_tail_direction() -> dict:
    """Unit check: gammainc(k, lam) equals 1 - sum_{j<k} Poisson pmf."""
    lambdas = np.array([1e-3, 0.1, 1.0, 5.0, 20.0, 80.0, 200.0])
    ks = np.array(TAIL_THRESHOLDS, dtype=np.int64)
    diffs = {}
    max_abs = 0.0
    for k in ks:
        direct = np.zeros_like(lambdas)
        for j in range(int(k)):
            direct += np.exp(-lambdas + j * np.log(np.maximum(lambdas, 1e-300)) - gammaln(j + 1.0))
        direct = 1.0 - direct
        got = poisson_tail_upper(k, lambdas)
        d = float(np.max(np.abs(got - direct)))
        diffs[str(int(k))] = d
        max_abs = max(max_abs, d)
    # Also verify direction at a simple point: k=10, lam=20 upper tail > 0.5; lower tail < 0.5.
    direction_ok = bool(poisson_tail_upper(10, 20.0) > 0.5 and gammainc(10, 20.0) > gammaincc_compat(10, 20.0))
    return {"max_abs_diff": max_abs, "per_k": diffs, "direction_ok": direction_ok,
            "ok": bool(max_abs <= 1e-12 and direction_ok)}


def gammaincc_compat(a: float, x: float) -> float:
    from scipy.special import gammaincc
    return float(gammaincc(a, x))


def sym_floor(P: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    P = 0.5 * (np.asarray(P, dtype=np.float64) + np.asarray(P, dtype=np.float64).T)
    w, V = np.linalg.eigh(P)
    w = np.maximum(w, floor)
    out = (V * w) @ V.T
    return 0.5 * (out + out.T)


def stationary_geometry(params: dict) -> dict:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = sym_floor(params["Q"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    Pinf = sym_floor(Pinf, 1e-12)
    v = np.einsum("ui,ij,uj->u", Cmat, Pinf, Cmat, optimize=True)
    v = np.maximum(v, 0.0)
    return {"Pinf": Pinf, "v": v, "Pinf_trace": float(np.trace(Pinf))}


def _link_g_link(model: str):
    link, family = C.model_link_family(model)
    return link, family


def stationary_moments(params: dict, model: str, dt: float = DT, order: int = GH_ORDER,
                       lmax: float = LMAX, b_override=None, C_override=None,
                       r_override=None) -> dict:
    link, family = _link_g_link(model)
    p = dict(params)
    if b_override is not None:
        p["b"] = np.asarray(b_override, dtype=np.float64)
    if C_override is not None:
        p["C"] = np.asarray(C_override, dtype=np.float64)
    if "A" not in p or "Q" not in p or "C" not in p:
        raise ValueError("params missing A/Q/C")
    geom = stationary_geometry(p)
    Cmat = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    v = geom["v"]
    u, w = C.gh_nodes(order)
    u = np.asarray(u, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    eta = b[:, None] + np.sqrt(2.0 * np.maximum(v, 0.0))[:, None] * u[None, :]
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, logg, l1, l2 = C.link_eval(e, link, lmax)
    lam = dt * g
    if family == "poisson":
        var_node = lam
    elif family == "nb":
        r = np.asarray(p["r"] if r_override is None else r_override, dtype=np.float64)
        var_node = lam + lam * lam / r[:, None]
    else:
        raise ValueError(family)
    mean = np.sum(w[None, :] * lam, axis=1)
    var = np.sum(w[None, :] * (var_node + (lam - mean[:, None]) ** 2), axis=1)
    fano = var / np.maximum(mean, 1e-300)
    tails = {}
    for thr in TAIL_THRESHOLDS:
        if family == "poisson":
            tp = np.sum(w[None, :] * poisson_tail_upper(thr, lam), axis=1)
        else:
            r = np.asarray(p["r"] if r_override is None else r_override, dtype=np.float64)
            tp = np.sum(w[None, :] * nb_tail_upper(thr, lam, r[:, None]), axis=1)
        tails[str(int(thr))] = tp
    return {
        "mean": mean, "var": var, "fano": fano,
        "v_latent_proj": v, "Pinf": geom["Pinf"], "Pinf_trace": geom["Pinf_trace"],
        "b_used": b, "C_used": Cmat, "link": link, "family": family,
        "mean_counts_by_unit": mean, "var_counts_by_unit": var, "fano_by_unit": fano,
        "stationary_mean_rel_err": None,
        "tail_prob_by_unit": tails,
        "probes": list(PROBES),
    }


def _single_mean(link: str, b: np.ndarray | float, v: np.ndarray | float, dt: float,
                 u: np.ndarray, w: np.ndarray, lmax: float) -> np.ndarray | float:
    b_arr = np.asarray(b, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    scalar = bool(b_arr.ndim == 0 and v_arr.ndim == 0)
    eta = b_arr[..., None] + np.sqrt(2.0 * np.maximum(v_arr, 0.0))[..., None] * u
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, _, _, _ = C.link_eval(e, link, lmax)
    lam = dt * g
    out = np.sum(w[None, :] * lam, axis=-1)
    if scalar:
        return float(np.asarray(out).reshape(-1)[0])
    return out


def _single_moments(link: str, family: str, b: np.ndarray | float, v: np.ndarray | float,
                    r: np.ndarray | float | None, dt: float, u: np.ndarray, w: np.ndarray,
                    lmax: float) -> tuple[np.ndarray | float, np.ndarray | float]:
    b_arr = np.asarray(b, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    scalar = bool(b_arr.ndim == 0 and v_arr.ndim == 0)
    eta = b_arr[..., None] + np.sqrt(2.0 * np.maximum(v_arr, 0.0))[..., None] * u
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, _, _, _ = C.link_eval(e, link, lmax)
    lam = dt * g
    if family == "poisson":
        var_node = lam
    else:
        rr = np.asarray(r, dtype=np.float64)
        var_node = lam + lam * lam / rr[..., None]
    mean = np.sum(w[None, :] * lam, axis=-1)
    var = np.sum(w[None, :] * (var_node + (lam - mean[..., None]) ** 2), axis=-1)
    if scalar:
        return float(np.asarray(mean).reshape(-1)[0]), float(np.asarray(var).reshape(-1)[0])
    return mean, var


def calibrate_mean(params: dict, model: str, dt: float, ybar: np.ndarray,
                   order: int = GH_ORDER, lmax: float = LMAX,
                   b_bounds: tuple[float, float] = (-60.0, 60.0),
                   root_tol: float = 1e-12, mean_rel_tol: float = 1e-6) -> dict:
    link, family = _link_g_link(model)
    p = params_np(params)
    ybar = np.asarray(ybar, dtype=np.float64)
    geom = stationary_geometry(p)
    v = geom["v"]
    n = ybar.shape[0]
    u, w = C.gh_nodes(order)
    u = np.asarray(u, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    b_new = np.array(p["b"], dtype=np.float64, copy=True)
    feasible = np.ones(n, dtype=bool)
    reasons = []
    b_roots = np.zeros(n)
    for i in range(n):
        target = float(ybar[i])
        vi = float(v[i])
        if not np.isfinite(target) or target <= 0.0:
            feasible[i] = False
            reasons.append("nonpositive_target_mean")
            b_roots[i] = np.nan
            continue
        if link == "exp":
            # Closed form for E[dt*exp(b + sqrt(v)Z)] = dt*exp(b+v/2), with
            # clipping check via quadrature.
            b_star = math.log(target / dt) - 0.5 * vi
        else:
            lo, hi = float(b_bounds[0]), float(b_bounds[1])
            f = lambda bb: float(_single_mean(link, bb, vi, dt, u, w, lmax)) - target
            flo, fhi = f(lo), f(hi)
            if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0.0:
                feasible[i] = False
                reasons.append(f"no_root_in_bracket f_lo={flo} f_hi={fhi}")
                # best boundary
                b_star = lo if abs(flo) <= abs(fhi) else hi
            else:
                b_star = float(brentq(f, lo, hi, xtol=root_tol, rtol=root_tol, maxiter=200))
        b_new[i] = b_star
        b_roots[i] = b_star
    p_new = dict(p)
    p_new["b"] = b_new
    mom = stationary_moments(p_new, model, dt, order=order, lmax=lmax)
    achieved_mean = mom["mean"]
    mean_rel_err = np.abs(achieved_mean - ybar) / np.maximum(np.abs(ybar), 1e-12)
    if link == "exp":
        # Mark infeasible if clipping prevents achieving target within tolerance.
        bad = mean_rel_err > mean_rel_tol
        if np.any(bad):
            feasible = feasible & (~bad)
            for i in np.where(bad)[0]:
                reasons.append(f"clip_infeasible_probe_{int(i)}")
    cal_ok = feasible & (mean_rel_err <= mean_rel_tol)
    return {
        "params": p_new,
        "b_new": b_new,
        "v0": v,
        "Pinf": geom["Pinf"],
        "target_mean": ybar,
        "achieved_mean": achieved_mean,
        "mean_rel_err": mean_rel_err,
        "mean_abs_err": np.abs(achieved_mean - ybar),
        "feasible": feasible,
        "calibrated_ok": cal_ok,
        "reasons": reasons,
        "link": link, "family": family,
        "order": order, "root_tol": root_tol, "mean_rel_tol": mean_rel_tol,
    }


def _variance_solution_for_probe(link: str, family: str, b_old: float, v0: float,
                                 r_i: float | None, ybar: float, vbar: float,
                                 dt: float, u: np.ndarray, w: np.ndarray,
                                 lmax: float, s_log_bounds: tuple[float, float],
                                 n_grid: int, root_tol: float, b_bounds: tuple[float, float],
                                 mean_rel_tol: float) -> dict:
    lo, hi = float(s_log_bounds[0]), float(s_log_bounds[1])
    blo, bhi = float(b_bounds[0]), float(b_bounds[1])

    def solve_b(vv: float) -> float:
        if link == "exp":
            return math.log(max(ybar / dt, 1e-300)) - 0.5 * vv
        fm = lambda bb: float(_single_mean(link, bb, vv, dt, u, w, lmax)) - ybar
        flo, fhi = fm(blo), fm(bhi)
        if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0.0:
            return blo if abs(flo) <= abs(fhi) else bhi
        return float(brentq(fm, blo, bhi, xtol=root_tol, rtol=root_tol, maxiter=200))

    def eval_ls(ls: float) -> dict:
        vv = v0 * math.exp(2.0 * ls)
        bb = solve_b(vv)
        mm, vv2 = _single_moments(link, family, bb, vv, r_i, dt, u, w, lmax)
        return {
            "ls": float(ls), "s": float(math.exp(ls)), "b": float(bb), "v": float(vv),
            "mean": float(mm), "var": float(vv2), "f": float(vv2) - vbar,
            "mean_rel": abs(float(mm) - ybar) / max(abs(ybar), 1e-12),
            "var_rel": abs(float(vv2) - vbar) / max(abs(vbar), 1e-12),
            "var_abs": abs(float(vv2) - vbar),
        }

    logs = np.linspace(lo, hi, int(n_grid))
    evals = [eval_ls(float(ls)) for ls in logs]
    f_vals = np.array([e["f"] for e in evals], dtype=np.float64)
    brackets = []
    for j in range(len(logs) - 1):
        a, b = float(f_vals[j]), float(f_vals[j + 1])
        if a == 0.0:
            brackets.append((j, j, float(logs[j])))
        elif a * b < 0.0:
            brackets.append((j, j + 1, 0.5 * float(logs[j] + logs[j + 1])))
    if f_vals[-1] == 0.0:
        brackets.append((len(logs) - 1, len(logs) - 1, float(logs[-1])))
    feasible = False
    reason = None
    if brackets:
        a_idx, b_idx, mid = min(brackets, key=lambda x: abs(x[2]))
        if a_idx == b_idx:
            best_eval = evals[a_idx]
            feasible = True
        else:
            def fvar(ls):
                return eval_ls(ls)["f"]
            xa, xb = float(logs[a_idx]), float(logs[b_idx])
            fa_x, fb_x = float(f_vals[a_idx]), float(f_vals[b_idx])
            if np.isfinite(fa_x) and np.isfinite(fb_x) and fa_x * fb_x <= 0.0:
                ls_star = float(brentq(fvar, xa, xb, xtol=root_tol, rtol=root_tol, maxiter=200))
                best_eval = eval_ls(ls_star)
                feasible = True
            else:
                best_eval = min(evals, key=lambda e: abs(e["f"]))
                reason = "root_endpoint_failed"
    else:
        best_eval = min(evals, key=lambda e: abs(e["f"]))
        if best_eval["ls"] <= lo + 1e-12:
            reason = "below_min_variance_no_sign_change_s_lower_endpoint"
        else:
            reason = "above_max_variance_no_sign_change_s_upper_endpoint"
    if feasible and (best_eval["mean_rel"] > mean_rel_tol):
        feasible = False
        reason = "mean_tol_failed"
    if feasible and (best_eval["var_rel"] > 1e-5):
        feasible = False
        reason = "var_rel_tol_failed"
    return {
        "s": best_eval["s"], "log_s": best_eval["ls"], "b": best_eval["b"],
        "target_mean": float(ybar), "achieved_mean": best_eval["mean"],
        "mean_rel_err": best_eval["mean_rel"],
        "target_var": float(vbar), "achieved_var": best_eval["var"],
        "var_rel_err": best_eval["var_rel"], "var_abs_err": best_eval["var_abs"],
        "feasible": bool(feasible), "reason": reason,
        "min_grid_abs_var_resid": float(np.min(np.abs(f_vals))),
        "s_log_bounds": [lo, hi], "n_grid": int(n_grid),
    }

def calibrate_mean_var(params: dict, model: str, dt: float, ybar: np.ndarray, vbar: np.ndarray,
                       order: int = GH_ORDER, lmax: float = LMAX,
                       s_log_bounds: tuple[float, float] = (math.log(1e-4), math.log(1e2)),
                       n_grid: int = 81, root_tol: float = 1e-10,
                       b_bounds: tuple[float, float] = (-60.0, 60.0),
                       mean_rel_tol: float = 1e-6) -> dict:
    link, family = _link_g_link(model)
    p = params_np(params)
    ybar = np.asarray(ybar, dtype=np.float64)
    vbar = np.asarray(vbar, dtype=np.float64)
    geom = stationary_geometry(p)
    v0 = geom["v"]
    n = ybar.shape[0]
    r_arr = np.asarray(p["r"], dtype=np.float64) if family == "nb" else None
    u, w = C.gh_nodes(order)
    u = np.asarray(u, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    C_new = np.asarray(p["C"], dtype=np.float64).copy()
    b_new = np.asarray(p["b"], dtype=np.float64).copy()
    per = []
    feasible = np.ones(n, dtype=bool)
    reasons = []
    for i in range(n):
        ri = float(r_arr[i]) if r_arr is not None else None
        if not np.isfinite(ybar[i]) or ybar[i] <= 0.0 or not np.isfinite(vbar[i]) or vbar[i] < 0.0:
            feasible[i] = False
            reasons.append("invalid_target")
            per.append({"feasible": False, "s": 1.0, "b": float(b_new[i]), "reason": "invalid_target"})
            continue
        res = _variance_solution_for_probe(
            link, family, float(b_new[i]), float(v0[i]), ri, float(ybar[i]), float(vbar[i]),
            dt, u, w, lmax, s_log_bounds, n_grid, root_tol, b_bounds, mean_rel_tol)
        s_i = res["s"]
        C_new[i] = s_i * C_new[i]
        b_new[i] = res["b"]
        feasible[i] = res["feasible"]
        if not res["feasible"]:
            reasons.append(f"probe_{int(i)}:{res.get('reason')}")
        per.append(res)
    p_new = dict(p)
    p_new["C"] = C_new
    p_new["b"] = b_new
    mom = stationary_moments(p_new, model, dt, order=order, lmax=lmax)
    mean_rel = np.abs(mom["mean"] - ybar) / np.maximum(np.abs(ybar), 1e-12)
    var_rel = np.abs(mom["var"] - vbar) / np.maximum(np.abs(vbar), 1e-12)
    feasible_mask = feasible & (mean_rel <= mean_rel_tol) & (var_rel <= 1e-5)
    return {
        "params": p_new,
        "s": np.array([x.get("s", 1.0) for x in per], dtype=np.float64),
        "b_new": b_new,
        "v0": v0,
        "Pinf": geom["Pinf"],
        "target_mean": ybar, "target_var": vbar,
        "achieved_mean": mom["mean"], "achieved_var": mom["var"],
        "mean_rel_err": mean_rel, "var_rel_err": var_rel,
        "var_abs_err": np.abs(mom["var"] - vbar),
        "feasible": feasible_mask,
        "raw_feasible": feasible,
        "reasons": reasons,
        "per_probe": per,
        "link": link, "family": family,
        "order": order, "root_tol": root_tol,
        "s_log_bounds": [float(s_log_bounds[0]), float(s_log_bounds[1])],
        "n_grid": int(n_grid), "mean_rel_tol": mean_rel_tol,
    }


def fit_slice_prep(animal: str) -> dict:
    """Load frozen P1 counts and slice training probes (no fitting)."""
    from experiments.magi_hg_round import p1_external_mouse_replication as p1
    p1_proto, p1_info = p1.load_protocol()
    loaded = p1.load_animal_counts(p1_proto, animal)
    Yfull = np.asarray(loaded["Y"], dtype=np.float64)
    Yprobes = Yfull[:, list(PROBES)]
    Yfit = Yprobes[:FIT_BINS]
    return {
        "p1_protocol": p1_proto, "p1_info": p1_info, "loaded": loaded,
        "Yfull": Yfull, "Yprobes": Yprobes, "Yfit": Yfit,
        "Yfit_mean": Yfit.mean(axis=0), "Yfit_var": Yfit.var(axis=0, ddof=0),
    }
