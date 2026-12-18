"""Shared pre-registered helpers for P0-K..P0-O and P0-D v2 (new files only)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import betainc, gammainc, gammaln, logsumexp, roots_hermitenorm

from . import p0defg_common as C
from . import p0hij_common as H

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/p0klmnop_protocol.json"
DESIGN_DOC = "docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_DESIGN.zh-CN.md"
PROTOCOL_SCHEMA = "magi_hg.p0klmnop.protocol.v1"
DT = C.DT
LMAX = 500.0
GH_ORDER_MAX = 1024
GH_ORDER_GRID = (16, 32, 64, 128, 256, 512, 1024)
ANIMALS = C.ANIMALS
PRIORITY_ANIMALS = C.PRIORITY_ANIMALS
PROBES = C.PROBES
POOL = C.POOL
FIT_BINS = C.FIT_BINS
EVAL_BINS = C.EVAL_BINS
TOTAL_BINS = C.TOTAL_BINS
ORIGINS = C.ORIGINS
HORIZON = C.HORIZON
TAIL_THRESHOLDS = C.TAIL_THRESHOLDS
COUNTS_CACHE = "/tmp/magi_p0_counts_cache.npz"

# All 13 older frozen files + 14 read-only files from the previous round.
EXPECTED_FROZEN = {
    "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md": "71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc",
    "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md": "ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6",
    "results/magi_hg/p0defg_protocol.json": "5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2",
    "experiments/magi_hg_round/m6_plds.py": "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e",
    "docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md": "fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c",
    "results/magi_hg/p0e_emission_ablation_sim.json": "968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4",
    "experiments/magi_hg_round/p0defg_common.py": "8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560",
    "experiments/magi_hg_round/p0e_emission_ablation.py": "c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708",
    "experiments/magi_hg_round/p0g_optimizer_audit.py": "9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa",
    "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md": "9a0f0306bc15619539229fcd0ea0ea9188444c44569dc47850007b8ef5cf3695",
    "experiments/magi_hg_round/p0d_quadrature_tail_audit.py": "071a917cea56226d3b0f28a0898313dadd236da228cc7a2163c1dc8a48a18bcf",
    "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md": "b1bfb309de3825e5fa6d5646360e48ba786821dfb530b80d3aaa7025df234583",
    "results/magi_hg/p0hij_protocol.json": "40f404958a53d09865303a5922ec3702c35fe32f53f041d584230d2a2291bacb",
    "experiments/magi_hg_round/p0hij_common.py": "5ad1b085cf3a2f198a8d347737d9381545afe91558f28b3acac7a6bc01939212",
    "experiments/magi_hg_round/p0h_stationary_calibration.py": "38612a720818dbcd92bc430ee2e695b8e14310448b173c78dc2f4df83c0ee675",
    "experiments/magi_hg_round/p0i_laplace_direct.py": "4da5d0d3e166a53f52189e1c9a6950ae628ef528616bc776b857e4a31d86f161",
    "experiments/magi_hg_round/p0j_mismatch_decomposition.py": "0a6c90a7f15b56b48411bf778c3c681d028538b8878045dc543cbdf489ee25b3",
    "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_RESULTS.zh-CN.md": "9afdd05de1ccc165c8222cab9802790fb6fb3958bc7c49d50bbb7122cc4d43da",
    "results/magi_hg/p0h_stationary_calibration_score.json": "799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628",
    "results/magi_hg/p0h_stationary_calibration_validation.json": "aeecaefddcc91acf118ea87a280e8ef07346808c987c458d181003fd3b9a234f",
    "results/magi_hg/p0i_laplace_direct_score.json": "805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3",
    "results/magi_hg/p0i_laplace_direct_validation.json": "3e3e0477ab6c565400ac6bfb62e0e8f7d9f1956ddf78dae0da6f57875eb4e53e",
    "results/magi_hg/p0j_mismatch_decomposition_score.json": "6b3503af48d140e20b1d8e27cabeefecc0255228f8775cd3379788ce4080b862",
    "results/magi_hg/p0j_mismatch_decomposition_validation.json": "efc3967677b43619fbb5f9a920002f92a824e5e8c95b8abee0d02095ca1a296f",
    "results/magi_hg/p0d_quadrature_tail_audit_score.json": "4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36",
    "results/magi_hg/p0d_quadrature_tail_audit_validation.json": "d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230",
    "scripts/magi_hg_p0hij_freeze_protocol.py": "0c93074e0d4328be616ec9ffce166fbc0a7b205430b4eb2bafa40a7058b8a6ed",
}


def sha_file(path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return hashlib_sha256(p.read_bytes())


def hashlib_sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def load_json(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text())


def json_native(obj):
    return C.json_native(obj)


def write_json(path, obj) -> None:
    """Write new JSON atomically with the pre-registered formatting."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(json_native(obj), indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(p)


def all_finite(obj) -> bool:
    return bool(C.all_finite(obj))


def seed_for(*parts) -> int:
    return int(C.seed_for(*parts))


def json_safe(x, digits: int = 12):
    if isinstance(x, dict):
        return {str(k): json_safe(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist(), digits)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if not math.isfinite(v):
            return None
        return round(v, digits) if abs(v) < 1e15 else v
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


# ---------------------------------------------------------------------------
# Protocol and frozen SHA validation
# ---------------------------------------------------------------------------

def sha_check_protocol(proto: dict | None = None) -> dict:
    if proto is None:
        proto = load_json(PROTOCOL_PATH)
    checks = {}
    checks["schema_ok"] = proto.get("schema") == PROTOCOL_SCHEMA
    checks["scored_false"] = proto.get("scored") is False
    checks["promotion_none"] = proto.get("promotion") == "none"
    scope = proto.get("scope", {})
    checks["hold_authorized_false"] = scope.get("real_panel_joint_fit_authorized") is False
    checks["hold_executed_false"] = scope.get("real_panel_joint_fit_executed") is False
    checks["thresholds_pre_registered"] = bool(scope.get("thresholds_pre_registered_no_post_hoc_adjustment"))
    design_path = proto.get("design_doc")
    checks["design_doc_match"] = design_path == DESIGN_DOC
    actual_design = sha_file(DESIGN_DOC)
    checks["design_sha_match"] = bool(design_path is not None) and (proto.get("design_sha256") == actual_design)
    frozen_proto = proto.get("frozen_sha256", {})
    frozen_actual = {}
    frozen_ok = True
    for rel, exp in EXPECTED_FROZEN.items():
        try:
            act = sha_file(rel)
        except FileNotFoundError:
            act = None
        frozen_actual[rel] = act
        ok = (act == exp) and (frozen_proto.get(rel) == exp)
        if not ok:
            frozen_ok = False
    checks["frozen_sha_ok"] = frozen_ok
    checks["frozen_count_ok"] = len(frozen_proto) == len(EXPECTED_FROZEN)
    refs = proto.get("references", {})
    ref_details = {}
    refs_ok = True
    for key, rec in refs.items():
        path = rec.get("path")
        exp = rec.get("sha256")
        try:
            act = sha_file(path)
        except Exception:
            act = None
        ok = (act is not None) and (act == exp)
        ref_details[key] = {"path": path, "ok": bool(ok), "sha256": act}
        if not ok:
            refs_ok = False
    checks["references_ok"] = refs_ok
    checks["references_count_ok"] = len(refs) >= 14
    gates = proto.get("gates", {})
    checks["archive_readonly_true"] = gates.get("G-ALL-ARCHIVE-READONLY") is True
    checks["no_nll_only_promotion_true"] = gates.get("no_nll_only_promotion") is True
    checks["promotion_policy_true"] = gates.get("promotion_requires_all_gates_and_explicit_policy") is True
    checks["real_fit_authorized_false_gate"] = gates.get("real_panel_joint_fit_authorized") is False
    ok = all(bool(v) for v in checks.values())
    return {
        "ok": bool(ok),
        "checks": {k: bool(v) for k, v in checks.items()},
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": sha_file(PROTOCOL_PATH),
        "design_doc": DESIGN_DOC,
        "design_sha256": actual_design,
        "frozen_actual": frozen_actual,
        "reference_details": ref_details,
    }


def require_protocol() -> dict:
    proto = load_json(PROTOCOL_PATH)
    info = sha_check_protocol(proto)
    if not info["ok"]:
        bad = [k for k, v in info["checks"].items() if not v]
        raise RuntimeError(f"p0klmnop protocol check failed: {bad}")
    return proto


# ---------------------------------------------------------------------------
# Stable Gauss-Hermite nodes (no hermgauss instability) and upper tails
# ---------------------------------------------------------------------------

_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def stable_gh_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalized standard-normal GH nodes: sum(w)=1, eta=m+sqrt(v)*z.

    roots_hermitenorm gives nodes/weights for weight exp(-x^2/2); the
    standard-normal expectation uses those nodes directly and w/sqrt(2*pi)
    (E[z]=0, E[z^2]=1). Scaling nodes by sqrt(2) again would double variance.
    """
    order = int(order)
    if order not in _GH_CACHE:
        x, w = roots_hermitenorm(order)
        z = np.asarray(x, dtype=np.float64)
        wn = np.asarray(w, dtype=np.float64) / math.sqrt(2.0 * math.pi)
        s = float(np.sum(wn))
        if not np.isfinite(s) or abs(s - 1.0) > 1e-12:
            raise RuntimeError(f"stable GH normalization failed order={order} sum={s}")
        _GH_CACHE[order] = (z, wn)
    z, wn = _GH_CACHE[order]
    return z.copy(), wn.copy()


def poisson_tail_upper(k, lam):
    """P(Y >= k) for Y ~ Poisson(lam) = gammainc(k, lam)."""
    return gammainc(np.asarray(k, dtype=np.float64), np.maximum(np.asarray(lam, dtype=np.float64), 0.0))


def nb_tail_upper(k, lam, r):
    """P(Y >= k) for Y ~ NB(mean=lam, dispersion=r) = betainc(k, r, lam/(lam+r))."""
    kk = np.asarray(k, dtype=np.float64)
    ll = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    rr = np.maximum(np.asarray(r, dtype=np.float64), 1e-300)
    p = ll / (ll + rr)
    p = np.clip(p, 0.0, 1.0)
    return betainc(kk, rr, p)


def nb_logpmf(y, lam, r):
    yy = np.asarray(y, dtype=np.float64)
    ll = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    rr = np.maximum(np.asarray(r, dtype=np.float64), 1e-300)
    return (gammaln(yy + rr) - gammaln(rr) - gammaln(yy + 1.0)
            + rr * np.log(rr) + yy * (np.log(ll) - np.log(rr + ll))
            - rr * np.log(rr + ll))


def poisson_logpmf(y, lam):
    yy = np.asarray(y, dtype=np.float64)
    ll = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    return yy * np.log(ll) - ll - gammaln(yy + 1.0)


def check_tail_upper() -> dict:
    """Direct-sum check of upper-tail functions and monotone direction."""
    per = {"poisson": {}, "nb": {}}
    poisson_max = 0.0
    nb_max = 0.0
    monotone_ok = True
    # Poisson direct sum from k to Kmax using recurrence.
    for lam in (0.7, 2.3, 5.0):
        for k in range(1, 9):
            kk = int(k)
            # P(Y >= k) = 1 - sum_{y=0}^{k-1} pmf(y)
            cdf = 0.0
            for yv in range(kk):
                cdf += math.exp(-lam + yv * math.log(lam) - math.lgamma(yv + 1.0))
            direct = max(0.0, 1.0 - cdf)
            val = float(poisson_tail_upper(kk, lam))
            diff = abs(val - direct)
            poisson_max = max(poisson_max, diff)
            per["poisson"][f"lam{lam}_k{kk}"] = {"value": val, "direct": direct, "abs_diff": diff}
        vals = [float(poisson_tail_upper(kk, lam)) for kk in range(1, 9)]
        if any(vals[i + 1] > vals[i] + 1e-15 for i in range(len(vals) - 1)):
            monotone_ok = False
    # NB direct sum using scipy.stats nbinom if available, else recursive pmf.
    try:
        from scipy.stats import nbinom

        for r in (0.8, 2.5, 7.0):
            for lam in (0.7, 3.0, 9.0):
                for k in range(1, 9):
                    kk = int(k)
                    # scipy nbinom parameterization: p = r/(r+lam), sf(k-1)
                    p_nb = r / (r + lam)
                    direct = float(nbinom.sf(kk - 1, r, p_nb))
                    val = float(nb_tail_upper(kk, lam, r))
                    diff = abs(val - direct)
                    nb_max = max(nb_max, diff)
                    per["nb"][f"r{r}_lam{lam}_k{kk}"] = {"value": val, "direct": direct, "abs_diff": diff}
                vals = [float(nb_tail_upper(kk, lam, r)) for kk in range(1, 9)]
                if any(vals[i + 1] > vals[i] + 1e-15 for i in range(len(vals) - 1)):
                    monotone_ok = False
    except Exception as exc:  # pragma: no cover
        per["nb"]["error"] = str(exc)
        nb_max = float("inf")
    max_diff = max(poisson_max, nb_max)
    return {
        "ok": bool(math.isfinite(max_diff) and max_diff <= 1e-12 and monotone_ok),
        "max_abs_diff": float(max_diff),
        "poisson_max_abs_diff": float(poisson_max),
        "nb_max_abs_diff": float(nb_max),
        "monotone_ok": bool(monotone_ok),
        "per_case": per,
    }


# ---------------------------------------------------------------------------
# Stationary geometry and stable GH moments
# ---------------------------------------------------------------------------

def sym_floor(P, floor: float = 1e-12) -> np.ndarray:
    return H.sym_floor(P, floor)


def stationary_geometry(params: dict) -> dict:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = sym_floor(params["Q"], 1e-12)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    Pinf = sym_floor(Pinf, 1e-12)
    v = np.einsum("ui,ij,uj->u", Cmat, Pinf, Cmat, optimize=True)
    v = np.maximum(v, 0.0)
    return {"Pinf": Pinf, "v": v, "Pinf_trace": float(np.trace(Pinf))}


def stationary_moments_stable(params: dict, model: str, order: int = 512,
                              dt: float = DT, lmax: float = LMAX,
                              b_override=None, C_override=None,
                              r_override=None) -> dict:
    link, family = C.model_link_family(model)
    p = dict(params)
    if b_override is not None:
        p["b"] = np.asarray(b_override, dtype=np.float64)
    if C_override is not None:
        p["C"] = np.asarray(C_override, dtype=np.float64)
    geom = stationary_geometry(p)
    Cmat = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    v = geom["v"]
    z, w = stable_gh_nodes(order)
    eta = b[:, None] + np.sqrt(np.maximum(v, 0.0))[:, None] * z[None, :]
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
    emit_var = np.sum(w[None, :] * var_node, axis=1)
    lam_second = np.sum(w[None, :] * lam * lam, axis=1)
    lam_var = np.maximum(lam_second - mean * mean, 0.0)
    var = emit_var + lam_var
    fano = var / np.maximum(mean, 1e-300)
    return {
        "mean": mean,
        "var": var,
        "fano": fano,
        "emit_var": emit_var,
        "lam_var": lam_var,
        "v_latent_proj": v,
        "Pinf": geom["Pinf"],
        "Pinf_trace": geom["Pinf_trace"],
        "order": int(order),
        "gh_sum": float(np.sum(w)),
        "link": link,
        "family": family,
    }


def mixture_moments_stable(eta_mean, v_latent, model: str, order: int = 256,
                           dt: float = DT, lmax: float = LMAX, r_vec=None) -> dict:
    """Stable GH moments of a normal latent projection mixture.

    eta_mean: array (..., n); v_latent: broadcastable array (..., n) or scalar.
    Returns mean/var/emit_var/lam_var with same leading shape.
    """
    link, family = C.model_link_family(model)
    em = np.asarray(eta_mean, dtype=np.float64)
    vl = np.asarray(v_latent, dtype=np.float64)
    if vl.ndim == 0:
        vl = np.full_like(em, float(vl))
    vl = np.broadcast_to(vl, em.shape)
    z, w = stable_gh_nodes(order)
    eta = em[..., None] + np.sqrt(np.maximum(vl, 0.0))[..., None] * z
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, logg, l1, l2 = C.link_eval(e, link, lmax)
    lam = dt * g
    if family == "poisson":
        var_node = lam
    elif family == "nb":
        if r_vec is None:
            raise ValueError("NB r_vec missing")
        r = np.asarray(r_vec, dtype=np.float64)
        r = r.reshape((1,) * (eta.ndim - 2) + (len(r), 1))
        var_node = lam + lam * lam / r
    else:
        raise ValueError(family)
    mean = np.sum(w * lam, axis=-1)
    emit_var = np.sum(w * var_node, axis=-1)
    lam_second = np.sum(w * lam * lam, axis=-1)
    lam_var = np.maximum(lam_second - mean * mean, 0.0)
    var = emit_var + lam_var
    return {
        "mean": mean,
        "var": var,
        "emit_var": emit_var,
        "lam_var": lam_var,
        "order": int(order),
    }


def mixture_predictive_stable(eta_mean, v_latent, obs, model: str, order: int = 64,
                              dt: float = DT, lmax: float = LMAX, r_vec=None) -> dict:
    """Stable GH mixture moments and NLL for observational forecasts."""
    link, family = C.model_link_family(model)
    em = np.asarray(eta_mean, dtype=np.float64)
    vl = np.asarray(v_latent, dtype=np.float64)
    yy = np.asarray(obs, dtype=np.float64)
    vl = np.broadcast_to(vl, em.shape)
    yy = np.broadcast_to(yy, em.shape)
    z, w = stable_gh_nodes(order)
    eta = em[..., None] + np.sqrt(np.maximum(vl, 0.0))[..., None] * z
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, logg, l1, l2 = C.link_eval(e, link, lmax)
    lam = dt * g
    if family == "poisson":
        var_node = lam
        logpmf = (yy[..., None] * np.log(np.maximum(lam, 1e-300)) - lam
                  - gammaln(yy[..., None] + 1.0))
    elif family == "nb":
        if r_vec is None:
            raise ValueError("NB r_vec missing")
        r = np.asarray(r_vec, dtype=np.float64)
        r = r.reshape((1,) * (eta.ndim - 2) + (len(r), 1))
        var_node = lam + lam * lam / r
        logpmf = nb_logpmf(yy[..., None], lam, r)
    else:
        raise ValueError(family)
    mean = np.sum(w * lam, axis=-1)
    emit_var = np.sum(w * var_node, axis=-1)
    lam_second = np.sum(w * lam * lam, axis=-1)
    lam_var = np.maximum(lam_second - mean * mean, 0.0)
    var = emit_var + lam_var
    logw = np.log(w)
    logp_mix = logsumexp(logpmf + logw, axis=-1)
    nll = -np.maximum(logp_mix, math.log(C.NLL_FLOOR))
    return {
        "mean": mean,
        "var": var,
        "emit_var": emit_var,
        "lam_var": lam_var,
        "nll": nll,
        "logp": logp_mix,
        "order": int(order),
    }


def mixture_tail_stable(eta_mean, v_latent, thresholds=TAIL_THRESHOLDS, model: str = "E1",
                        order: int = 256, dt: float = DT, lmax: float = LMAX, r_vec=None) -> dict:
    link, family = C.model_link_family(model)
    em = np.asarray(eta_mean, dtype=np.float64)
    vl = np.asarray(v_latent, dtype=np.float64)
    vl = np.broadcast_to(vl, em.shape)
    z, w = stable_gh_nodes(order)
    eta = em[..., None] + np.sqrt(np.maximum(vl, 0.0))[..., None] * z
    e = eta if link == "softplus" else np.clip(eta, -C.ETA_CLIP, C.ETA_CLIP)
    g, _, _, _ = C.link_eval(e, link, lmax)
    lam = dt * g
    out = {}
    if family == "nb" and r_vec is None:
        raise ValueError("NB r_vec missing")
    for thr in thresholds:
        if family == "poisson":
            tp = np.sum(w * poisson_tail_upper(float(thr), lam), axis=-1)
        else:
            r = np.asarray(r_vec, dtype=np.float64)
            r_shape = (1,) * (eta.ndim - 2) + (len(r), 1)
            tp = np.sum(w * nb_tail_upper(float(thr), lam, np.asarray(r).reshape(r_shape)), axis=-1)
        out[str(int(thr))] = tp
    return out


# ---------------------------------------------------------------------------
# Counts cache
# ---------------------------------------------------------------------------

def load_counts_cache() -> dict:
    z = np.load(COUNTS_CACHE)
    out = {}
    for animal in ANIMALS:
        out[animal] = {
            "Yfull": np.asarray(z[f"{animal}_Yfull"]),
            "Yprobes": np.asarray(z[f"{animal}_Yprobes"], dtype=np.float64),
            "Yfit": np.asarray(z[f"{animal}_Yfit"], dtype=np.float64),
        }
    return out


def load_animal_counts(animal: str) -> dict:
    z = np.load(COUNTS_CACHE)
    return {
        "Yfull": np.asarray(z[f"{animal}_Yfull"]),
        "Yprobes": np.asarray(z[f"{animal}_Yprobes"], dtype=np.float64),
        "Yfit": np.asarray(z[f"{animal}_Yfit"], dtype=np.float64),
    }


def counts_sha_full(Yfull) -> str:
    arr = np.ascontiguousarray(np.asarray(Yfull).astype("<i8"))
    return hashlib_sha256(arr.tobytes())


def array_sha_float64(arr) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
    return hashlib_sha256(a.tobytes())


def old_p0h_cell_path(animal: str) -> str:
    return f"results/magi_hg/p0h_stationary_calibration_cells/{animal}_p0h_stationary_calibration_cell.json"


def old_p0i_cell_path(key: str) -> str:
    return f"results/magi_hg/p0i_laplace_direct_cells/{key}_p0i_laplace_direct_cell.json"


def old_p0b_cell_path(animal: str) -> str:
    return f"results/magi_hg/p0b_distribution_ablation_cells/{animal}_p0b_distribution_ablation_cell.json"


def old_p1_cell_path(animal: str) -> str:
    return f"results/magi_hg/p1_external_mouse_replication_cells/{animal}_external_mouse_replication_cell.json"


def old_p0d_cell_path(animal: str) -> str:
    return f"results/magi_hg/p0d_quadrature_tail_audit_cells/{animal}_p0d_quadrature_tail_audit_cell.json"
