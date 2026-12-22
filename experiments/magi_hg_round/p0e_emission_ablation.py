"""MAGI-HG P0-E emission-function ablation (E0-E4) and diagnostics.

New P0-E runner only. Reads frozen protocol/archives and P1 counts read-only;
does not modify m6_plds.py, the frozen design/protocol or any prior archive.
All outputs carry scored=false and promotion="none".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import betainc, gammainc, gammaincc, gammaln, logsumexp

from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p1_external_mouse_replication as p1
from experiments.magi_hg_round import m6_plds as m6

ROOT = Path(__file__).resolve().parents[2]
M6_PATH = "experiments/magi_hg_round/m6_plds.py"
M6_SHA256 = "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e"
P0B_PROTOCOL_PATH = "results/magi_hg/p0b_distribution_ablation_protocol.json"
P0B_CELL_DIR = "results/magi_hg/p0b_distribution_ablation_cells"


def _p0b_cell_path(animal: str) -> str:
    return f"{P0B_CELL_DIR}/{animal}_p0b_distribution_ablation_cell.json"
OUT_DIR = "results/magi_hg"
SIM_PATH = f"{OUT_DIR}/p0e_emission_ablation_sim.json"
CELL_DIR = f"{OUT_DIR}/p0e_emission_ablation_cells"
SCORE_PATH = f"{OUT_DIR}/p0e_emission_ablation_score.json"
VALID_PATH = f"{OUT_DIR}/p0e_emission_ablation_validation.json"

SCHEMA_SIM = "magi_hg.p0e_emission_ablation_sim.v1"
SCHEMA_CELL = "magi_hg.p0e_emission_ablation_cell.v1"
SCHEMA_SCORE = "magi_hg.p0e_emission_ablation_score.v1"
SCHEMA_VALID = "magi_hg.p0e_emission_ablation_validation.v1"

MODELS = ("E0", "E1", "E2", "E3", "E4")
ANIMALS = C.ANIMALS
PRIORITY_ANIMALS = C.PRIORITY_ANIMALS
PROBES = C.PROBES
POOL = C.POOL
DT = C.DT
FIT_BINS = C.FIT_BINS
TOTAL_BINS = C.TOTAL_BINS
EVAL_BINS = C.EVAL_BINS
ORIGINS = C.ORIGINS
HORIZON = C.HORIZON
H1S = C.H1S
H2S = C.H2S
TAIL_THRESHOLDS = C.TAIL_THRESHOLDS
LMAX = 500.0
SOFTPLUS_BETA = 1.0
NB_R_MIN = 0.1
NB_R_MAX = 100.0
E4_REG_GRID = (0.01, 0.1, 1.0, 10.0)

Q_LEVELS = (0.5, 0.9, 0.99)
FREE_DRAWS = 16
FREE_STEPS = 280
FREE_PREFIX = "p0e_free|"
PIT_PREFIX = "p0e_pit|"
SIM_FIT_CFG = {
    "max_iterations": 25,
    "rel_tol": 1e-8,
    "spectral_cap": 0.995,
    "ridge": 1e-6,
    "m_inner": 25,
    "m_tol": 1e-8,
    "alpha_max_halvings": 12,
    "lmax": LMAX,
}
REAL_FIT_CFG = {
    "max_iterations": 35,
    "rel_tol": 1e-8,
    "spectral_cap": 0.995,
    "ridge": 1e-6,
    "m_inner": 25,
    "m_tol": 1e-8,
    "alpha_max_halvings": 12,
    "lmax": LMAX,
}
P0E_GATES = (
    "G-PROTO", "G-DATA", "G-SIM-GRAD", "G-SIM-MONO", "G-FIT-FINITE",
    "G-MONO", "G-REPRO", "G-CAUSAL", "G-FIN",
)
# Implementation verification tolerances (NOT protocol thresholds).
GRAD_REL_TOL = 1e-4
MONO_TOL = 1e-9
REPRO_TOL = 1e-8
CAUSAL_TOL = 1e-10
GH_ORDER = 128
QUANTILE_ORDER = 64
PSD_FLOOR = 1e-8
MAX_COUNT_CLIP = 1e7


def _design_key(proto: dict) -> str:
    for k, v in proto.items():
        if isinstance(v, str) and v == C.DESIGN_DOC_SHA256:
            return str(k)
    raise RuntimeError("design SHA key not found in protocol")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _base_doc(schema: str) -> dict:
    proto, info = C.verify_protocol()
    C.require(info["pass"], "protocol verification failed")
    dk = _design_key(proto)
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "protocol_path": C.PROTOCOL_PATH,
        "protocol_sha256": C.PROTOCOL_SHA256,
        "design_doc": C.DESIGN_DOC,
        dk: C.DESIGN_DOC_SHA256,
        "m6_path": M6_PATH,
        "m6_sha256": M6_SHA256,
        "m6_sha_actual": C.sha_file(M6_PATH),
        "scope_note": (
            "same animals/different endpoints or dimensions; not independent cohort replication; "
            "real_panel_joint_fit_authorized=false; real_panel_joint_fit_executed=false"
        ),
    }


def _p0e_protocol_checks(proto: dict) -> dict:
    p = proto.get("p0e", {})
    common = proto.get("common", {})
    sim = p.get("sim", {})
    real = p.get("real", {})
    scoring = p.get("scoring", {})
    checks = {
        "p0e_present": bool(p),
        "models": p.get("models") == list(MODELS),
        "latent_dim": p.get("latent_dim") == 4,
        "fit_columns": p.get("fit_columns") == "probes",
        "lmax": float(p.get("lmax_spikes_per_s", -1.0)) == LMAX,
        "softplus_beta": float(p.get("softplus_beta", -1.0)) == SOFTPLUS_BETA,
        "nb_r_min": float(p.get("nb_r_min", -1.0)) == NB_R_MIN,
        "nb_r_max": float(p.get("nb_r_max", -1.0)) == NB_R_MAX,
        "e4_reg_grid": [float(x) for x in p.get("e4_reg_grid", [])] == list(E4_REG_GRID),
        "sim_seeds": list(sim.get("seeds", [])) == ["p0e_sim_exp_v1", "p0e_sim_softplus_v1"],
        "sim_latent_dim": int(sim.get("latent_dim", -1)) == 2,
        "sim_n_units": int(sim.get("n_units", -1)) == 8,
        "sim_T": int(sim.get("T", -1)) == 320,
        "sim_dt": float(sim.get("dt", -1.0)) == 0.25,
        "sim_max_iterations": int(sim.get("max_iterations", -1)) == 25,
        "sim_rel_tol": float(sim.get("rel_tol", -1.0)) == 1e-8,
        "real_max_iterations": int(real.get("max_iterations", -1)) == 35,
        "real_rel_tol": float(real.get("rel_tol", -1.0)) == 1e-8,
        "real_spectral_cap": float(real.get("spectral_cap", -1.0)) == 0.995,
        "real_ridge": float(real.get("ridge", -1.0)) == 1e-6,
        "real_m_inner": int(real.get("m_inner", -1)) == 25,
        "real_m_tol": float(real.get("m_tol", -1.0)) == 1e-8,
        "scoring_free_gen_draws": int(scoring.get("free_gen_draws", -1)) == FREE_DRAWS,
        "scoring_free_gen_seed_prefix": scoring.get("free_gen_seed_prefix") == FREE_PREFIX,
        "scoring_free_gen_steps": int(scoring.get("free_gen_steps", -1)) == FREE_STEPS,
        "scoring_origin_seed_prefix": scoring.get("origin_seed_prefix") == PIT_PREFIX,
        "scoring_quantile_levels": [float(x) for x in scoring.get("quantile_levels", [])] == list(Q_LEVELS),
        "scoring_tail_thresholds": [int(x) for x in scoring.get("tail_thresholds", [])] == list(TAIL_THRESHOLDS),
        "common_dt": float(common.get("dt", -1.0)) == DT,
        "common_fit_bins": int(common.get("fit_bins", -1)) == FIT_BINS,
        "common_eval_bins": int(common.get("eval_bins", -1)) == EVAL_BINS,
        "common_total_bins": int(common.get("total_bins", -1)) == TOTAL_BINS,
        "common_horizon": int(common.get("horizon", -1)) == HORIZON,
        "common_h1s_h2s": int(common.get("h1s", -1)) == H1S and int(common.get("h2s", -1)) == H2S,
        "common_origins": [int(x) for x in common.get("origins", [])] == list(ORIGINS),
        "common_probes": [int(x) for x in common.get("probes", [])] == list(PROBES),
        "common_pool": [int(x) for x in common.get("pool", [])] == list(POOL),
        "common_animals": list(common.get("animals", [])) == list(ANIMALS),
        "common_priority_animals": list(common.get("priority_animals", [])) == list(PRIORITY_ANIMALS),
        "common_tail_thresholds": [int(x) for x in common.get("tail_thresholds", [])] == list(TAIL_THRESHOLDS),
        "gates": p.get("gates") == list(P0E_GATES),
    }
    scope = proto.get("scope", {})
    for k in (
        "frozen_archive_read_only", "no_latent_dimension_expansion",
        "no_new_random_seeds_for_p0a", "p0_a_gradient_quadrature_decoder_not_substitute",
        "same_animals_different_endpoint_not_independent_replication",
        "thresholds_pre_registered_no_post_hoc_adjustment",
    ):
        checks[f"scope_{k}"] = scope.get(k) is True
    checks["scope_joint_hold"] = (
        scope.get("real_panel_joint_fit_authorized") is False
        and scope.get("real_panel_joint_fit_executed") is False
    )
    checks["scope_errata"] = scope.get("p0a_errata_std_resid_count") == "10/12 (not 12/12)"
    return checks


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------

def _safe_div(num: np.ndarray | float, den: np.ndarray | float, eps: float = 1e-12) -> Any:
    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    out = np.where(np.abs(den_a) > eps, num_a / np.where(np.abs(den_a) > eps, den_a, 1.0), 0.0)
    if np.ndim(num) == 0 and np.ndim(den) == 0:
        return float(out)
    return out


def _sym(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P + np.swapaxes(P, -1, -2))


def _sym_floor_batch(P: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    Ps = _sym(np.asarray(P, dtype=np.float64))
    if Ps.ndim == 2:
        return m6._sym_floor(Ps, floor)
    w, v = np.linalg.eigh(Ps)
    w = np.maximum(w, floor)
    return np.einsum("...ij,...j,...kj->...ik", v, w, v)


def _corr_from_cov(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(cov), 0.0))
    den = np.outer(d, d)
    return np.where(den > 1e-12, cov / np.where(den > 1e-12, den, 1.0), 0.0)


def _ks_uniform(vals: np.ndarray) -> float:
    s = np.sort(np.clip(np.asarray(vals, dtype=np.float64), 0.0, 1.0))
    n = s.size
    if n == 0:
        return 0.0
    i = np.arange(1, n + 1, dtype=np.float64)
    j = np.arange(0, n, dtype=np.float64)
    return float(max(np.max(i / n - s), np.max(s - j / n)))


def _vec_seed(prefix: str, *parts: Any) -> int:
    payload = prefix + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16) % (2 ** 31)


def _param_copy(params: dict) -> dict:
    return {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}


def _params_summary(params: dict) -> dict:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    out = {
        "A_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "Q_min_eig": float(np.min(np.linalg.eigvalsh(_sym(Q)))),
        "Q_max_eig": float(np.max(np.linalg.eigvalsh(_sym(Q)))),
        "V0_min_eig": float(np.min(np.linalg.eigvalsh(_sym(V0)))),
        "C_max_abs": float(np.max(np.abs(Cm))),
        "b_min": float(np.min(np.asarray(params["b"], dtype=np.float64))),
        "b_max": float(np.max(np.asarray(params["b"], dtype=np.float64))),
    }
    if "r" in params:
        rv = np.asarray(params["r"], dtype=np.float64)
        out["r_min"] = float(np.min(rv))
        out["r_max"] = float(np.max(rv))
        out["r_vector"] = [float(x) for x in rv]
    return out


def _fit_execute(Y: np.ndarray, k: int, model: str, cfg: dict, seed: int,
                 init_params: dict | None = None) -> tuple[dict, dict]:
    rng = np.random.default_rng(int(seed))
    init = (
        C.init_general(Y, k, model, DT, float(cfg.get("lmax", LMAX)), rng)
        if init_params is None else _param_copy(init_params)
    )
    # init_general uses moment init that ignores rng; still seed recorded.
    res = C.fit_general(Y, k, model, DT, cfg, init_params=init, rng=rng)
    return res, init


def _fit_summary(Y: np.ndarray, model: str, fit: dict, cfg: dict, seed: int,
                 init_params: dict, t_seconds: float) -> dict:
    params = fit["params"]
    reg = float(cfg.get("e4_reg", 0.0)) if model == "E4" else 0.0
    lmax = float(cfg.get("lmax", LMAX))
    est_final = C.laplace_estep_general(Y, params, model, DT, max_newton=500, tol=1e-9, lmax=lmax)
    penalty = C.projection_penalty(params, reg)
    ll = float(est_final["loglik"])
    obj_re = float(ll - penalty)
    obj = float(fit["objective"])
    hist = fit["history"]
    acc = [r for r in hist if r["accepted"]]
    rej = [r for r in hist if not r["accepted"]]
    min_acc = float(min((r["accepted_delta"] for r in acc), default=0.0))
    max_rej_abs = float(max((abs(r["accepted_delta"]) for r in rej), default=0.0))
    violations = [int(r["iter"]) for r in acc if float(r["accepted_delta"]) < -MONO_TOL]
    rej_bad = [int(r["iter"]) for r in rej if abs(float(r["accepted_delta"])) > MONO_TOL]
    init_F = float(hist[0]["F_before"]) if hist else obj
    objective_ok = bool(obj >= init_F - MONO_TOL)
    finite_params = bool(C.all_finite(params))
    finite_hist = bool(C.all_finite(hist))
    est_finite = bool(
        C.all_finite({
            "mode": est_final["mode"], "Sigma": est_final["Sigma"],
            "cross": est_final["cross"], "loglik": est_final["loglik"],
            "logjoint": est_final["logjoint"], "logdet": est_final["logdet"],
            "min_sigma_eig": est_final["min_sigma_eig"],
        })
        and math.isfinite(obj_re)
    )
    recompute_diff = abs(obj_re - obj)
    recompute_ok = bool(recompute_diff <= 1e-6 * max(1.0, abs(obj)))
    monotone = bool(
        finite_params and finite_hist and est_finite and not violations and not rej_bad and objective_ok
    )
    r_init = np.asarray(init_params["r"], dtype=np.float64) if "r" in init_params else None
    r_final = np.asarray(params["r"], dtype=np.float64) if "r" in params else None
    r_diff = float(np.max(np.abs(r_init - r_final))) if r_init is not None and r_final is not None else 0.0
    return {
        "model": model,
        "seed": int(seed),
        "cfg": {k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v)
                for k, v in cfg.items()},
        "init_params": C.json_native(init_params),
        "params": C.json_native(params),
        "params_summary": _params_summary(params),
        "objective": obj,
        "objective_recomputed": obj_re,
        "objective_recompute_diff": float(recompute_diff),
        "objective_recompute_ok": recompute_ok,
        "unpenalized_loglik": ll,
        "projection_penalty": float(penalty),
        "iterations": int(fit["iterations"]),
        "converged": bool(fit["converged"]),
        "fit_finite_flag": bool(fit["finite"]),
        "finite_params": finite_params,
        "finite_history": finite_hist,
        "est_finite": est_finite,
        "initial_F": init_F,
        "final_F": obj,
        "accepted_steps": len(acc),
        "rejected_steps": len(rej),
        "accepted_alphas": [float(r["alpha"]) for r in acc],
        "rejected_alphas": [float(r["alpha"]) for r in rej],
        "first_rejected_iter": int(rej[0]["iter"]) if rej else None,
        "min_accepted_delta": min_acc,
        "max_rejected_abs_delta": max_rej_abs,
        "monotone_violations": violations,
        "rejected_nonzero": rej_bad,
        "objective_initial_ok": objective_ok,
        "monotone": monotone,
        "newton_converged_count": int(sum(1 for r in hist if r["newton_converged"])),
        "newton_iters_max": int(max((r["newton_iters"] for r in hist), default=0)),
        "min_sigma_eig_min": float(min((r["min_sigma_eig"] for r in hist), default=0.0)),
        "final_newton_converged": bool(est_final["newton_converged"]),
        "final_newton_iters": int(est_final["newton_iters"]),
        "final_min_sigma_eig": float(est_final["min_sigma_eig"]),
        "r_source": "train_window_moment" if model == "E3" else "none",
        "r_frozen_diff": float(r_diff) if model == "E3" else 0.0,
        "r_frozen": bool(r_diff == 0.0) if model == "E3" else True,
        "history": C.json_native(hist),
        "seconds": float(t_seconds),
    }


def _repro_short(Y: np.ndarray, k: int, model: str, cfg: dict, seed: int) -> dict:
    short_cfg = dict(cfg)
    short_cfg["max_iterations"] = 3
    r1, _ = _fit_execute(Y, k, model, short_cfg, seed)
    r2, _ = _fit_execute(Y, k, model, short_cfg, seed)
    diffs = []
    for key in ("A", "Q", "mu0", "V0", "C", "b"):
        diffs.append(float(np.max(np.abs(np.asarray(r1["params"][key]) - np.asarray(r2["params"][key])))))
    if "r" in r1["params"]:
        diffs.append(float(np.max(np.abs(np.asarray(r1["params"]["r"]) - np.asarray(r2["params"]["r"])))))
    obj_diff = abs(float(r1["objective"]) - float(r2["objective"]))
    max_diff = max(diffs + [obj_diff])
    return {
        "iterations": 3,
        "seed": int(seed),
        "max_abs_diff": float(max_diff),
        "param_max_abs_diff": float(max(diffs)),
        "objective_abs_diff": float(obj_diff),
        "pass": bool(max_diff <= REPRO_TOL),
    }


# ---------------------------------------------------------------------------
# Simulation truth + stationary descriptive behavior
# ---------------------------------------------------------------------------

def _make_sim_truth(seed_name: str, panel_kind: str) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(C.seed_for("p0e_sim_truth_v1", seed_name))
    k = 2
    n = 8
    T = 320
    dt = 0.25
    # Stable rotation with moderate autocorrelation.
    rho = 0.62
    theta = 0.35
    A = rho * np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    Q = np.array([[0.22, 0.05], [0.05, 0.16]], dtype=np.float64)
    mu0 = np.zeros(k, dtype=np.float64)
    V0 = solve_discrete_lyapunov(A, Q)
    V0 = _sym_floor_batch(V0, 1e-6)
    Cm = rng.normal(0.0, 0.45, size=(n, k))
    # Ensure some separation in loadings.
    Cm += np.linspace(0.35, -0.35, n)[:, None] * np.array([1.0, -0.6])[None, :]
    if panel_kind == "exp":
        b = np.linspace(-0.8, 0.6, n)
    else:
        # target mean counts 2..10 at dt=.25; softplus inverse log(expm1(rate))
        target_counts = np.linspace(2.0, 10.0, n)
        rates = target_counts / dt
        b = np.array([math.log(max(math.expm1(float(r)), 1e-12)) for r in rates], dtype=np.float64)
        b = b - np.mean(Cm @ mu0, axis=0) * 0.0
    params = {"A": A, "Q": Q, "mu0": mu0, "V0": V0, "C": Cm, "b": b}
    z = np.zeros((T, k), dtype=np.float64)
    z[0] = rng.multivariate_normal(mu0, V0)
    Lq = cholesky(_sym_floor_batch(Q, 1e-12), lower=True)
    for t in range(1, T):
        z[t] = A @ z[t - 1] + Lq @ rng.standard_normal(k)
    link = "exp" if panel_kind == "exp" else "softplus"
    eta = z @ Cm.T + b[None, :]
    g, _, _, _ = C.link_eval(eta, link, LMAX)
    lam = dt * g
    Y = rng.poisson(np.minimum(lam, 1e6)).astype(np.int64)
    meta = {
        "seed_name": seed_name,
        "panel_kind": panel_kind,
        "link": link,
        "family": "poisson",
        "latent_dim": k,
        "n_units": n,
        "T": T,
        "dt": dt,
        "counts_sha256": _sha_bytes(np.ascontiguousarray(Y.astype("<i8")).tobytes()),
        "counts_shape": [T, n],
        "counts_mean": [float(x) for x in Y.mean(axis=0)],
        "counts_var": [float(x) for x in Y.var(axis=0)],
        "counts_max": int(Y.max()),
    }
    return params, z, Y, meta


def _stationary_behavior(params: dict, model: str, dt: float, lmax: float) -> dict:
    link, family = C.model_link_family(model)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    Pinf = solve_discrete_lyapunov(A, Q)
    Pinf = _sym_floor_batch(Pinf, 1e-12)
    v = np.einsum("ui,ij,uj->u", Cm, Pinf, Cm)
    v = np.maximum(v, 0.0)
    u, w = C.gh_nodes(GH_ORDER)
    eta_nodes = b[:, None] + np.sqrt(2.0 * v)[:, None] * u[None, :]
    g, logg, _, _ = C.link_eval(eta_nodes, link, lmax)
    lam = np.maximum(dt * g, 1e-300)
    mean = np.sum(w[None, :] * lam, axis=1)
    if family == "poisson":
        var_node = lam
    else:
        rv = np.asarray(params["r"], dtype=np.float64)
        var_node = lam + (lam ** 2) / rv[:, None]
    var = np.sum(w[None, :] * (var_node + (lam - mean[:, None]) ** 2), axis=1)
    fano = _safe_div(var, mean)
    tails = {}
    for thr in TAIL_THRESHOLDS:
        if family == "poisson":
            surv = gammainc(float(thr), lam)
        else:
            p_node = lam / (rv[:, None] + lam)
            surv = betainc(float(thr), rv[:, None], p_node)
        tails[str(thr)] = float(np.mean(np.sum(w[None, :] * surv, axis=1)))
    return {
        "model": model,
        "link": link,
        "family": family,
        "Pinf_trace": float(np.trace(Pinf)),
        "projected_variance_mean": float(np.mean(v)),
        "projected_variance_max": float(np.max(v)),
        "mean_counts_per_bin_mean": float(np.mean(mean)),
        "var_counts_per_bin_mean": float(np.mean(var)),
        "fano_mean": float(np.mean(fano)),
        "fano_max": float(np.max(fano)),
        "mean_counts_by_unit": [float(x) for x in mean],
        "var_counts_by_unit": [float(x) for x in var],
        "fano_by_unit": [float(x) for x in fano],
        "tail_prob_mean_by_threshold": tails,
        "in_sample_descriptive_only": True,
    }


# ---------------------------------------------------------------------------
# Gradient checks (finite differences)
# ---------------------------------------------------------------------------

def _logjoint_z_grad(Y: np.ndarray, z: np.ndarray, params: dict, model: str, dt: float,
                     lmax: float) -> np.ndarray:
    link, family = C.model_link_family(model)
    A = np.asarray(params["A"], dtype=np.float64)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    k = A.shape[0]
    Q = m6._sym_floor(params["Q"], 1e-12)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    r = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    eta = z @ Cm.T + b[None, :]
    et = C.emission_terms(Y, eta, family, link, dt, r, lmax)
    grad = et["grad_eta"] @ Cm
    grad[0] += -V0inv @ (z[0] - mu0)
    if Y.shape[0] > 1:
        R = z[1:] - z[:-1] @ A.T
        RQ = R @ Qinv
        grad[:-1] += RQ @ A
        grad[1:] -= RQ
    return grad


def _gradient_checks_for_model(Y: np.ndarray, z: np.ndarray, model: str, panel: str,
                               reg: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(int(seed))
    init = C.init_general(Y, z.shape[1], model, DT, LMAX, rng)
    link, family = C.model_link_family(model)
    checks: list[dict] = []

    # Link derivatives on deterministic eta grid.
    eta_grid = np.linspace(-6.0, 6.0, 25)
    for lname in ("exp", "softplus", "bounded"):
        g, logg, dlogg, d2 = C.link_eval(eta_grid, lname, LMAX)
        eps = 1e-5
        _, loggp, d1p, _ = C.link_eval(eta_grid + eps, lname, LMAX)
        _, loggm, d1m, _ = C.link_eval(eta_grid - eps, lname, LMAX)
        fd1 = (loggp - loggm) / (2 * eps)
        fd2 = (d1p - d1m) / (2 * eps)
        rel1 = float(np.max(np.abs(fd1 - dlogg) / np.maximum(1.0, np.maximum(np.abs(fd1), np.abs(dlogg)))))
        rel2 = float(np.max(np.abs(fd2 - d2) / np.maximum(1.0, np.maximum(np.abs(fd2), np.abs(d2)))))
        checks.append({
            "kind": "link", "panel": panel, "model": model, "name": lname,
            "max_rel_diff": float(max(rel1, rel2)),
            "rel_dlogg": rel1, "rel_d2logg": rel2,
            "finite": bool(C.all_finite({"g": g, "logg": logg, "dlogg": dlogg, "d2": d2})),
        })

    # Emission logp gradient wrt eta (directional derivative).
    eta = z @ init["C"].T + init["b"][None, :]
    r = init["r"] if family == "nb" else None
    et = C.emission_terms(Y, eta, family, link, DT, r, LMAX)
    d_eta = rng.normal(0.0, 1.0, size=eta.shape)
    d_eta /= max(float(np.linalg.norm(d_eta)), 1e-12)
    ana = float(np.sum(et["grad_eta"] * d_eta))
    eps = 1e-6
    et_p = C.emission_terms(Y, eta + eps * d_eta, family, link, DT, r, LMAX)
    et_m = C.emission_terms(Y, eta - eps * d_eta, family, link, DT, r, LMAX)
    fd = float((np.sum(et_p["logp"]) - np.sum(et_m["logp"])) / (2 * eps))
    rel = abs(fd - ana) / max(1.0, abs(fd), abs(ana))
    checks.append({
        "kind": "emission_grad_eta", "panel": panel, "model": model, "name": link + "/" + family,
        "analytic": ana, "fd": fd, "max_rel_diff": float(rel),
        "finite": bool(math.isfinite(ana) and math.isfinite(fd) and C.all_finite(et["logp"])),
    })

    # Logjoint gradient wrt z (directional derivative).
    gz = _logjoint_z_grad(Y, z, init, model, DT, LMAX)
    dz = rng.normal(0.0, 1.0, size=z.shape)
    dz /= max(float(np.linalg.norm(dz)), 1e-12)
    ana_z = float(np.sum(gz * dz))
    f0 = C.gyro_logjoint_general(Y, z, init, model, DT)
    fp = C.gyro_logjoint_general(Y, z + eps * dz, init, model, DT)
    fm = C.gyro_logjoint_general(Y, z - eps * dz, init, model, DT)
    fd_z = float((fp - fm) / (2 * eps))
    rel_z = abs(fd_z - ana_z) / max(1.0, abs(fd_z), abs(ana_z))
    checks.append({
        "kind": "logjoint_grad_z", "panel": panel, "model": model,
        "analytic": ana_z, "fd": fd_z, "max_rel_diff": float(rel_z),
        "finite": bool(math.isfinite(ana_z) and math.isfinite(fd_z)),
    })

    # Logjoint param gradient wrt C,b (directional derivative).
    gC = et["grad_eta"].T @ z
    gb = np.sum(et["grad_eta"], axis=0)
    dC = rng.normal(0.0, 1.0, size=init["C"].shape)
    db = rng.normal(0.0, 1.0, size=init["b"].shape)
    norm = math.sqrt(float(np.sum(dC * dC) + np.sum(db * db)))
    dC /= max(norm, 1e-12)
    db /= max(norm, 1e-12)
    ana_p = float(np.sum(gC * dC) + np.sum(gb * db))
    p_plus = _param_copy(init)
    p_minus = _param_copy(init)
    p_plus["C"] = p_plus["C"] + eps * dC
    p_plus["b"] = p_plus["b"] + eps * db
    p_minus["C"] = p_minus["C"] - eps * dC
    p_minus["b"] = p_minus["b"] - eps * db
    fp = C.gyro_logjoint_general(Y, z, p_plus, model, DT)
    fm = C.gyro_logjoint_general(Y, z, p_minus, model, DT)
    fd_p = float((fp - fm) / (2 * eps))
    rel_p = abs(fd_p - ana_p) / max(1.0, abs(fd_p), abs(ana_p))
    checks.append({
        "kind": "logjoint_grad_Cb", "panel": panel, "model": model,
        "analytic": ana_p, "fd": fd_p, "max_rel_diff": float(rel_p),
        "finite": bool(math.isfinite(ana_p) and math.isfinite(fd_p)),
    })

    if model == "E4":
        # Projection penalty gradient wrt C.
        Pinf = solve_discrete_lyapunov(init["A"], m6._sym_floor(init["Q"], 1e-12))
        Pinf = _sym(Pinf)
        dC = rng.normal(0.0, 1.0, size=init["C"].shape)
        dC /= max(float(np.linalg.norm(dC)), 1e-12)
        ana_pen = float(np.sum((init["C"] @ Pinf) * dC) * reg)
        pp = _param_copy(init)
        pm = _param_copy(init)
        pp["C"] = pp["C"] + eps * dC
        pm["C"] = pm["C"] - eps * dC
        fd_pen = float(
            (C.projection_penalty(pp, reg) - C.projection_penalty(pm, reg)) / (2 * eps)
        )
        rel_pen = abs(fd_pen - ana_pen) / max(1.0, abs(fd_pen), abs(ana_pen))
        checks.append({
            "kind": "projection_penalty_grad_C", "panel": panel, "model": model, "reg": float(reg),
            "analytic": ana_pen, "fd": fd_pen, "max_rel_diff": float(rel_pen),
            "finite": bool(math.isfinite(ana_pen) and math.isfinite(fd_pen)),
        })
    return checks


# ---------------------------------------------------------------------------
# Simulation subcommand
# ---------------------------------------------------------------------------

def cmd_sim(_args: argparse.Namespace) -> None:
    t_start = time.time()
    proto, proto_info = C.verify_protocol()
    p0e_checks = _p0e_protocol_checks(proto)
    C.require(all(p0e_checks.values()), f"p0e protocol checks failed: {p0e_checks}")
    sim_cfg = proto["p0e"]["sim"]
    panel_kinds = [("p0e_sim_exp_v1", "exp"), ("p0e_sim_softplus_v1", "softplus")]
    panels: dict[str, dict] = {}
    for seed_name, kind in panel_kinds:
        truth, z_truth, Y, meta = _make_sim_truth(seed_name, kind)
        T, n = Y.shape
        k = int(sim_cfg["latent_dim"])
        fits: dict[str, dict] = {}
        grid_fits: dict[str, dict] = {}
        for model in MODELS:
            cfg = dict(SIM_FIT_CFG)
            if model == "E4":
                for reg in E4_REG_GRID:
                    c2 = dict(cfg)
                    c2["e4_reg"] = float(reg)
                    seed = C.seed_for("p0e_sim_fit", seed_name, model, reg)
                    t0 = time.time()
                    fit, init = _fit_execute(Y, k, model, c2, seed)
                    rec = _fit_summary(Y, model, fit, c2, seed, init, time.time() - t0)
                    rec["stationary_behavior"] = _stationary_behavior(fit["params"], model, DT, LMAX)
                    grid_fits[str(reg)] = rec
                continue
            seed = C.seed_for("p0e_sim_fit", seed_name, model)
            t0 = time.time()
            fit, init = _fit_execute(Y, k, model, cfg, seed)
            rec = _fit_summary(Y, model, fit, cfg, seed, init, time.time() - t0)
            rec["stationary_behavior"] = _stationary_behavior(fit["params"], model, DT, LMAX)
            fits[model] = rec
        # Short deterministic reproduction check on each panel/model/reg (3 iters x2).
        repro: dict[str, dict] = {}
        for model in MODELS:
            regs = list(E4_REG_GRID) if model == "E4" else [None]
            for reg in regs:
                cfg = dict(SIM_FIT_CFG)
                if model == "E4":
                    cfg["e4_reg"] = float(reg)
                seed = C.seed_for("p0e_sim_fit", seed_name, model, reg) if model == "E4" else C.seed_for(
                    "p0e_sim_fit", seed_name, model
                )
                key = f"{model}_reg_{reg}" if model == "E4" else model
                repro[key] = _repro_short(Y, k, model, cfg, seed)
        panels[seed_name] = {
            "meta": meta,
            "truth_params": C.json_native(truth),
            "fits": fits,
            "e4_grid_fits": grid_fits,
            "repro": repro,
            "all_fit_finite": bool(
                all(v["finite_params"] and v["finite_history"] and v["est_finite"]
                    for v in fits.values())
                and all(v["finite_params"] and v["finite_history"] and v["est_finite"]
                        for v in grid_fits.values())
            ),
            "all_fit_monotone": bool(
                all(v["monotone"] for v in fits.values())
                and all(v["monotone"] for v in grid_fits.values())
            ),
        }

    # E4 regularization selection: maximize mean penalized objective over sim panels.
    grid_values = {}
    for reg in E4_REG_GRID:
        vals = [panels[s]["e4_grid_fits"][str(reg)]["objective"] for s, _ in panel_kinds]
        grid_values[str(reg)] = {
            "objectives": [float(v) for v in vals],
            "mean_objective": float(np.mean(vals)),
        }
    ranked = sorted(
        [(float(reg), grid_values[str(reg)]["mean_objective"]) for reg in E4_REG_GRID],
        key=lambda x: (-x[1], x[0]),
    )
    selected_reg = float(ranked[0][0])
    selection = {
        "grid": [float(x) for x in E4_REG_GRID],
        "panels": [s for s, _ in panel_kinds],
        "values": grid_values,
        "rule": "maximize mean penalized generalized objective across simulation panels; tie-break smallest reg",
        "selected_reg": selected_reg,
        "selected_mean_objective": float(ranked[0][1]),
        "ranked": [{"reg": r, "mean_objective": v} for r, v in ranked],
    }

    # Gradient checks on both simulation panels for all models.
    grad_checks: list[dict] = []
    for seed_name, kind in panel_kinds:
        truth, z_truth, Y, meta = _make_sim_truth(seed_name, kind)
        for model in MODELS:
            regs = list(E4_REG_GRID) if model == "E4" else [0.0]
            for reg in regs:
                seed = C.seed_for("p0e_sim_grad", seed_name, model, reg)
                grad_checks.extend(_gradient_checks_for_model(Y, z_truth, model, seed_name, float(reg), seed))
    grad_rels = [float(c["max_rel_diff"]) for c in grad_checks if "max_rel_diff" in c]
    grad_finite = all(bool(c["finite"]) for c in grad_checks)
    grad_max_rel = float(max(grad_rels)) if grad_rels else math.inf
    gradients = {
        "engine": "central_finite_difference",
        "eps": 1e-6,
        "rel_tol": float(GRAD_REL_TOL),
        "checks": grad_checks,
        "check_count": len(grad_checks),
        "max_rel_diff": grad_max_rel,
        "all_finite": bool(grad_finite),
        "all_pass": bool(grad_finite and len(grad_checks) > 0 and grad_max_rel <= GRAD_REL_TOL),
    }

    # Assemble simulation monotonicity / repro summaries.
    sim_fit_records = []
    for seed_name, _ in panel_kinds:
        for m, rec in panels[seed_name]["fits"].items():
            sim_fit_records.append(rec)
        for rk, rec in panels[seed_name]["e4_grid_fits"].items():
            sim_fit_records.append(rec)
    sim_monotone_violations = [
        {"model": r["model"], "violations": r["monotone_violations"], "rejected_nonzero": r["rejected_nonzero"]}
        for r in sim_fit_records
        if (r["monotone_violations"] or r["rejected_nonzero"])
    ]
    sim_monotone = {
        "mono_tol": float(MONO_TOL),
        "all_monotone": bool(all(r["monotone"] for r in sim_fit_records)),
        "all_finite": bool(all(r["finite_params"] and r["finite_history"] and r["est_finite"] for r in sim_fit_records)),
        "violations": sim_monotone_violations,
        "min_accepted_delta": float(min((r["min_accepted_delta"] for r in sim_fit_records), default=0.0)),
        "max_rejected_abs_delta": float(max((r["max_rejected_abs_delta"] for r in sim_fit_records), default=0.0)),
    }
    repro_records = []
    for seed_name, _ in panel_kinds:
        for key, rec in panels[seed_name]["repro"].items():
            repro_records.append(rec)
    sim_repro = {
        "repro_tol": float(REPRO_TOL),
        "records": repro_records,
        "max_abs_diff": float(max((r["max_abs_diff"] for r in repro_records), default=0.0)),
        "all_pass": bool(all(r["pass"] for r in repro_records)),
        "scope": "3-iteration deterministic re-run from identical seed for every sim panel/model/reg",
    }

    doc = _base_doc(SCHEMA_SIM)
    doc.update({
        "protocol_info": C.json_native(proto_info),
        "p0e_protocol_checks": p0e_checks,
        "sim_cfg": sim_cfg,
        "fit_cfg": SIM_FIT_CFG,
        "panels": panels,
        "e4_reg_selection": selection,
        "gradients": gradients,
        "sim_monotone": sim_monotone,
        "repro": sim_repro,
        "all_finite": bool(C.all_finite({
            "panels": panels, "e4_reg_selection": selection, "gradients": gradients,
            "sim_monotone": sim_monotone, "repro": sim_repro,
        })),
        "seconds": float(time.time() - t_start),
    })
    C.require(doc["all_finite"], "simulation output non-finite")
    C.write_json(SIM_PATH, doc)
    print(json.dumps({
        "sim_path": SIM_PATH,
        "sha256": C.sha_file(SIM_PATH),
        "e4_reg_selected": selected_reg,
        "grad_max_rel": grad_max_rel,
        "grad_pass": gradients["all_pass"],
        "sim_monotone": sim_monotone["all_monotone"],
        "sim_repro": sim_repro["all_pass"],
        "seconds": doc["seconds"],
    }, indent=1, sort_keys=True))


# ---------------------------------------------------------------------------
# Causal Laplace filter and forecasting
# ---------------------------------------------------------------------------

def _filter_laplace_general(Yhist: np.ndarray, params: dict, model: str, dt: float,
                            n_steps: int, lmax: float = LMAX, max_newton: int = 25,
                            tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray, dict]:
    link, family = C.model_link_family(model)
    Yhist = np.asarray(Yhist, dtype=np.float64)
    T_avail = Yhist.shape[0]
    n_steps = int(min(n_steps, T_avail))
    k = np.asarray(params["A"]).shape[0]
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    V0 = m6._sym_floor(params["V0"], 1e-12)
    r_full = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    ms = np.empty((n_steps, k), dtype=np.float64)
    Ps = np.empty((n_steps, k, k), dtype=np.float64)
    m_prev = mu0.copy()
    P_prev = V0.copy()
    converged = 0
    max_iters = 0
    min_eig = math.inf
    for t in range(n_steps):
        if t == 0:
            m_pred = m_prev.copy()
            P_pred = P_prev.copy()
        else:
            m_pred = A @ m_prev
            P_pred = A @ P_prev @ A.T + Q
        P_pred = m6._sym_floor(P_pred, 1e-12)
        J = np.linalg.solve(P_pred, np.eye(k))
        z = m_pred.copy()
        r_t = r_full
        f_cur = -0.5 * float((z - m_pred) @ J @ (z - m_pred))
        et = C.emission_terms(Yhist[t][None, :], (z @ Cm.T + b)[None, :], family, link, dt, r_t, lmax)
        f_cur += float(np.sum(et["logp"]))
        conv = False
        nit = 0
        for nit in range(1, max_newton + 1):
            eta = (z @ Cm.T + b)[None, :]
            et = C.emission_terms(Yhist[t][None, :], eta, family, link, dt, r_t, lmax)
            w = np.maximum(et["weight"][0], 0.0)
            grad = et["grad_eta"][0] @ Cm - J @ (z - m_pred)
            H = J + (Cm.T * w[None, :]) @ Cm
            H = _sym(H)
            try:
                delta = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(H, grad, rcond=None)[0]
            if not np.isfinite(delta).all():
                break
            if float(np.max(np.abs(delta))) < tol:
                z = z + delta
                conv = True
                break
            step = 1.0
            accepted = False
            accepted_z = z
            for _ in range(20):
                z_try = z + step * delta
                et_try = C.emission_terms(Yhist[t][None, :], (z_try @ Cm.T + b)[None, :], family, link, dt, r_t, lmax)
                f_try = -0.5 * float((z_try - m_pred) @ J @ (z_try - m_pred)) + float(np.sum(et_try["logp"]))
                if math.isfinite(f_try) and f_try >= f_cur:
                    accepted = True
                    accepted_z = z_try
                    f_cur = f_try
                    break
                step *= 0.5
            if accepted:
                z = accepted_z
            else:
                # take the final damped step if it remains finite
                z_try = z + step * delta
                et_try = C.emission_terms(Yhist[t][None, :], (z_try @ Cm.T + b)[None, :], family, link, dt, r_t, lmax)
                f_try = -0.5 * float((z_try - m_pred) @ J @ (z_try - m_pred)) + float(np.sum(et_try["logp"]))
                if math.isfinite(f_try):
                    z = z_try
                    f_cur = f_try
                break
            if float(np.max(np.abs(step * delta))) < tol:
                conv = True
                break
        eta = (z @ Cm.T + b)[None, :]
        et = C.emission_terms(Yhist[t][None, :], eta, family, link, dt, r_t, lmax)
        w = np.maximum(et["weight"][0], 0.0)
        H = _sym(J + (Cm.T * w[None, :]) @ Cm)
        P_post = _sym_floor_batch(np.linalg.inv(H), 1e-12)
        ms[t] = z
        Ps[t] = P_post
        m_prev = z
        P_prev = P_post
        converged += int(conv)
        max_iters = max(max_iters, nit)
        min_eig = min(min_eig, float(np.min(np.linalg.eigvalsh(P_post))))
    info = {
        "n_steps": n_steps,
        "max_newton": int(max_newton),
        "tol": float(tol),
        "newton_converged_count": int(converged),
        "newton_converged_fraction": float(converged / max(n_steps, 1)),
        "max_newton_iters": int(max_iters),
        "min_posterior_eig": float(min_eig),
        "finite": bool(C.all_finite({"ms": ms, "Ps": Ps})),
    }
    return ms, Ps, info


def _forecast_general(ms: np.ndarray, Ps: np.ndarray, params: dict, model: str,
                      origins: tuple[int, ...] = ORIGINS, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    idx = np.array([r0 - 1 for r0 in origins], dtype=np.int64)
    m = ms[idx].copy()
    P = Ps[idx].copy()
    O = len(origins)
    n = Cm.shape[0]
    eta_out = np.empty((O, horizon, n), dtype=np.float64)
    v_out = np.empty((O, horizon, n), dtype=np.float64)
    for hi in range(horizon):
        m = m @ A.T
        P = np.matmul(A[None, :, :], P) @ A.T[None, :, :] + Q[None, :, :]
        P = _sym_floor_batch(P, 1e-12)
        eta_out[:, hi, :] = m @ Cm.T + b[None, :]
        v_out[:, hi, :] = np.einsum("ui,oij,uj->ou", Cm, P, Cm)
    return eta_out, np.maximum(v_out, 0.0)


def _pit_uniforms(animal: str) -> np.ndarray:
    out = np.empty((len(ORIGINS), HORIZON, len(PROBES)), dtype=np.float64)
    for oi, r0 in enumerate(ORIGINS):
        for hi in range(HORIZON):
            for ui, probe in enumerate(PROBES):
                seed = _vec_seed(PIT_PREFIX, animal, int(r0), hi + 1, int(probe))
                out[oi, hi, ui] = float(np.random.default_rng(seed).random())
    return out


# ---------------------------------------------------------------------------
# General predictive mixture metrics
# ---------------------------------------------------------------------------

def _mixture_predictive(
    eta_pred: np.ndarray,
    v_pred: np.ndarray,
    obs_future: np.ndarray,
    model: str,
    dt: float,
    lmax: float,
    r_vec: np.ndarray | None,
    pit_u: np.ndarray,
    order: int = GH_ORDER,
) -> dict:
    link, family = C.model_link_family(model)
    O, H, n = eta_pred.shape
    eta_flat = np.asarray(eta_pred, dtype=np.float64).reshape(-1)
    v_flat = np.maximum(np.asarray(v_pred, dtype=np.float64).reshape(-1), 0.0)
    y_flat = np.asarray(obs_future, dtype=np.float64).reshape(-1)
    u_idx = np.tile(np.arange(n, dtype=np.int64), O * H)
    M = eta_flat.size
    u, w = C.gh_nodes(order)
    sd = np.sqrt(2.0 * v_flat)
    eta_nodes = eta_flat[:, None] + sd[:, None] * u[None, :]
    g, logg, _, _ = C.link_eval(eta_nodes, link, lmax)
    lam = np.maximum(dt * g, 1e-300)
    logw = np.log(np.maximum(w, 1e-300))
    if family == "poisson":
        logpmf = y_flat[:, None] * np.log(lam) - lam - gammaln(y_flat[:, None] + 1.0)
        mean_node = lam
        var_node = lam
        p_nodes = None
        r_nodes = None
    else:
        C.require(r_vec is not None, "NB mixture requires r vector")
        r_nodes = np.asarray(r_vec, dtype=np.float64)[u_idx][:, None]
        logpmf = (
            gammaln(y_flat[:, None] + r_nodes) - gammaln(r_nodes) - gammaln(y_flat[:, None] + 1.0)
            + r_nodes * np.log(r_nodes)
            + y_flat[:, None] * (math.log(dt) + logg - np.log(r_nodes + lam))
            - r_nodes * np.log(r_nodes + lam)
        )
        mean_node = lam
        var_node = lam + (lam ** 2) / r_nodes
        p_nodes = lam / (r_nodes + lam)
    logp_mix = logsumexp(logpmf + logw[None, :], axis=1)
    logp_mix = np.minimum(logp_mix, 0.0)
    log_floor = math.log(C.NLL_FLOOR)
    nll = -np.maximum(logp_mix, log_floor)
    pmf_obs = np.exp(np.maximum(logp_mix, log_floor))
    # CDF at y-1
    if family == "poisson":
        cdf_prev_nodes = np.where(y_flat[:, None] >= 1.0, gammaincc(y_flat[:, None], lam), 0.0)
    else:
        cdf_prev_nodes = np.where(
            y_flat[:, None] >= 1.0,
            betainc(r_nodes, y_flat[:, None], 1.0 - p_nodes),
            0.0,
        )
    F_prev = np.sum(w[None, :] * cdf_prev_nodes, axis=1)
    pit = np.clip(F_prev + np.asarray(pit_u, dtype=np.float64).reshape(-1) * pmf_obs, 0.0, 1.0)
    # Predictive moments
    mean_mix = np.sum(w[None, :] * mean_node, axis=1)
    var_mix = np.sum(w[None, :] * (var_node + (mean_node - mean_mix[:, None]) ** 2), axis=1)
    # Tails
    tail_node_arrays = []
    for thr in TAIL_THRESHOLDS:
        if family == "poisson":
            surv = gammainc(float(thr), lam)
        else:
            surv = betainc(float(thr), r_nodes, p_nodes)
        tail_node_arrays.append(np.sum(w[None, :] * surv, axis=1))
    tail_pred_pt = np.clip(np.stack(tail_node_arrays, axis=1), 0.0, 1.0)

    eta_3 = eta_pred
    v_3 = np.maximum(v_pred, 0.0)
    obs_3 = np.asarray(obs_future, dtype=np.float64)
    nll_3 = nll.reshape(O, H, n)
    pit_3 = pit.reshape(O, H, n)
    mean_3 = mean_mix.reshape(O, H, n)
    var_3 = var_mix.reshape(O, H, n)
    tail_pred_3 = tail_pred_pt.reshape(O, H, n, len(TAIL_THRESHOLDS))
    emp_mean = np.mean(obs_3, axis=0)
    emp_var = np.var(obs_3, axis=0, ddof=1)
    emp_fano = _safe_div(emp_var, emp_mean)
    tail_emp = np.empty((H, n, len(TAIL_THRESHOLDS)), dtype=np.float64)
    for ki, thr in enumerate(TAIL_THRESHOLDS):
        tail_emp[:, :, ki] = np.mean((obs_3 >= thr).astype(np.float64), axis=0)
    tail_pred_mean = np.mean(tail_pred_3, axis=0)
    tail_abs = np.abs(tail_pred_mean - tail_emp)

    nll_mean_by_o = np.mean(nll_3, axis=0)
    nll_mean_h = np.mean(nll_3, axis=1)
    pit_mean_h = np.mean(pit_3, axis=0)
    pit_var_h = np.var(pit_3, axis=0, ddof=0)
    pit_ks_h = np.array([[_ks_uniform(pit_3[:, hi, ui]) for ui in range(n)] for hi in range(H)])
    cond_mean_mean = np.mean(mean_3, axis=0)
    cond_var_mean = np.mean(var_3, axis=0)
    cond_fano_mean = np.mean(_safe_div(var_3, mean_3), axis=0)
    cond_var_abs_h = np.abs(cond_var_mean - emp_var)
    cond_var_rel_h = _safe_div(cond_var_abs_h, np.maximum(emp_var, 1e-6))
    cond_mean_abs_h = np.abs(cond_mean_mean - emp_mean)
    cond_mean_rel_h = _safe_div(cond_mean_abs_h, np.maximum(emp_mean, 1e-12))
    bias_abs_h = np.abs(np.mean(mean_3 - obs_3, axis=0))
    mse_3 = (obs_3 - mean_3) ** 2
    # Poisson deviance with mean clip
    mu_safe = np.maximum(mean_3, 1e-12)
    dev_3 = 2.0 * np.where(
        obs_3 > 0,
        obs_3 * np.log(np.maximum(obs_3, 1e-300) / mu_safe) - (obs_3 - mu_safe),
        mu_safe,
    )
    dev_3 = np.maximum(dev_3, 0.0)
    std_resid_3 = (obs_3 - mean_3) / np.sqrt(np.maximum(var_3, 1e-12))
    std_resid_sq_3 = std_resid_3 ** 2
    bias_3 = mean_3 - obs_3

    def _scope_summary(hi: int | None) -> dict:
        if hi is not None:
            sel = np.s_[..., hi, :]  # not used; kept explicit below
            nll_s = float(np.mean(nll_3[:, hi, :]))
            pit_vals = pit_3[:, hi, :].reshape(-1)
            pit_mean_s = float(np.mean(pit_vals))
            pit_var_s = float(np.var(pit_vals, ddof=0))
            pit_ks_s = float(np.mean(pit_ks_h[hi, :]))
            tail_mae_s = float(np.mean(tail_abs[hi, :, :]))
            tail_max_s = float(np.max(tail_abs[hi, :, :]))
            cond_var_abs_s = float(np.mean(cond_var_abs_h[hi, :]))
            cond_var_rel_s = float(np.mean(cond_var_rel_h[hi, :]))
            cond_mean_rel_s = float(np.mean(cond_mean_rel_h[hi, :]))
            cond_mean_abs_max_s = float(np.max(cond_mean_abs_h[hi, :]))
            bias_abs_max_s = float(np.max(bias_abs_h[hi, :]))
            bias_mean_s = float(np.mean(bias_3[:, hi, :]))
            mse_s = float(np.mean(mse_3[:, hi, :]))
            dev_s = float(np.mean(dev_3[:, hi, :]))
            std_mean_s = float(np.mean(std_resid_sq_3[:, hi, :]))
            std_frac_s = float(np.mean(std_resid_sq_3[:, hi, :] > 1.0))
            return {
                "nll": nll_s,
                "tail_mae": tail_mae_s,
                "tail_max_abs": tail_max_s,
                "cond_var_abs_err": cond_var_abs_s,
                "cond_var_rel_err": cond_var_rel_s,
                "cond_mean_rel_err": cond_mean_rel_s,
                "cond_mean_abs_err_max": cond_mean_abs_max_s,
                "mean_bias_abs_max": bias_abs_max_s,
                "mean_bias_mean": bias_mean_s,
                "mse": mse_s,
                "poisson_deviance": dev_s,
                "std_resid_sq_mean": std_mean_s,
                "std_resid_sq_frac_gt1": std_frac_s,
                "pit_mean": pit_mean_s,
                "pit_var": pit_var_s,
                "pit_ks": pit_ks_s,
            }
        # all-horizon mean over probes/horizons (matching P0-B all scope convention)
        return {
            "nll": float(np.mean(nll_3)),
            "tail_mae": float(np.mean(tail_abs)),
            "tail_max_abs": float(np.max(tail_abs)),
            "cond_var_abs_err": float(np.mean(cond_var_abs_h)),
            "cond_var_rel_err": float(np.mean(cond_var_rel_h)),
            "cond_mean_rel_err": float(np.mean(cond_mean_rel_h)),
            "cond_mean_abs_err_max": float(np.max(cond_mean_abs_h)),
            "mean_bias_abs_max": float(np.max(bias_abs_h)),
            "mean_bias_mean": float(np.mean(bias_3)),
            "mse": float(np.mean(mse_3)),
            "poisson_deviance": float(np.mean(dev_3)),
            "std_resid_sq_mean": float(np.mean(std_resid_sq_3)),
            "std_resid_sq_frac_gt1": float(np.mean(std_resid_sq_3 > 1.0)),
            "pit_mean": float(np.mean(pit_3)),
            "pit_var": float(np.mean(np.var(pit_3, axis=0, ddof=0))),
            "pit_ks": float(np.mean(pit_ks_h)),
        }

    scopes = {
        "h4": _scope_summary(H1S - 1),
        "h8": _scope_summary(H2S - 1),
        "all": _scope_summary(None),
    }
    # By-probe all-horizon summaries
    by_probe: dict[str, dict] = {}
    for ui, probe in enumerate(PROBES):
        tail_abs_probe = tail_abs[:, ui, :]
        by_probe[str(probe)] = {
            "probe": int(probe),
            "nll_all": float(np.mean(nll_3[:, :, ui])),
            "tail_mae_all": float(np.mean(tail_abs_probe)),
            "tail_max_abs_all": float(np.max(tail_abs_probe)),
            "cond_var_abs_err_all": float(np.mean(cond_var_abs_h[:, ui])),
            "cond_var_rel_err_all": float(np.mean(cond_var_rel_h[:, ui])),
            "cond_mean_rel_err_all": float(np.mean(cond_mean_rel_h[:, ui])),
            "mean_bias_abs_max_all": float(np.max(bias_abs_h[:, ui])),
            "mse_all": float(np.mean(mse_3[:, :, ui])),
            "poisson_deviance_all": float(np.mean(dev_3[:, :, ui])),
            "std_resid_sq_mean_all": float(np.mean(std_resid_sq_3[:, :, ui])),
            "std_resid_sq_frac_gt1_all": float(np.mean(std_resid_sq_3[:, :, ui] > 1.0)),
            "pit_mean_all": float(np.mean(pit_3[:, :, ui])),
            "pit_var_all": float(np.mean(np.var(pit_3[:, :, ui], axis=0, ddof=0))),
            "pit_ks_all": float(np.mean(pit_ks_h[:, ui])),
            "emp_mean_all": float(np.mean(emp_mean[:, ui])),
            "emp_var_all": float(np.mean(emp_var[:, ui])),
            "emp_fano_all": float(np.mean(emp_fano[:, ui])),
        }
    tails_summary = {
        "thresholds": [int(x) for x in TAIL_THRESHOLDS],
        "tail_mae_by_threshold_all": [float(x) for x in np.mean(tail_abs, axis=(0, 1))],
        "tail_max_abs_by_threshold_all": [float(x) for x in np.max(tail_abs, axis=(0, 1))],
        "tail_pred_mean_all_by_threshold": [float(x) for x in np.mean(tail_pred_mean, axis=(0, 1))],
        "tail_emp_mean_all_by_threshold": [float(x) for x in np.mean(tail_emp, axis=(0, 1))],
        "tail_mae_by_threshold_h4": [float(x) for x in np.mean(tail_abs[H1S - 1], axis=0)],
        "tail_mae_by_threshold_h8": [float(x) for x in np.mean(tail_abs[H2S - 1], axis=0)],
    }
    pit_summary = {
        "mean_h4": [float(x) for x in pit_mean_h[H1S - 1]],
        "mean_h8": [float(x) for x in pit_mean_h[H2S - 1]],
        "var_h4": [float(x) for x in pit_var_h[H1S - 1]],
        "var_h8": [float(x) for x in pit_var_h[H2S - 1]],
        "ks_h4": [float(x) for x in pit_ks_h[H1S - 1]],
        "ks_h8": [float(x) for x in pit_ks_h[H2S - 1]],
    }
    return {
        "scopes": scopes,
        "by_probe": by_probe,
        "tails": tails_summary,
        "pit": pit_summary,
        "empirical": {
            "emp_mean": emp_mean,
            "emp_var": emp_var,
            "emp_fano": emp_fano,
        },
        "_arrays": {
            "eta_3": eta_3,
            "v_3": v_3,
            "obs_3": obs_3,
            "mean_3": mean_3,
            "var_3": var_3,
            "pit_3": pit_3,
            "nll_3": nll_3,
            "std_resid_sq_3": std_resid_sq_3,
        },
    }




def _quantile_metrics(
    eta_pred: np.ndarray,
    v_pred: np.ndarray,
    obs_future: np.ndarray,
    model: str,
    dt: float,
    lmax: float,
    r_vec: np.ndarray | None,
) -> dict:
    O, H, n = eta_pred.shape
    L = len(Q_LEVELS)
    q_3, cap_count = _mixture_quantiles_point(
        eta_pred, v_pred, model, dt, lmax, r_vec, Q_LEVELS, QUANTILE_ORDER
    )
    obs_3 = np.asarray(obs_future, dtype=np.float64)
    pred_q_mean = np.mean(q_3, axis=0)
    emp_q = np.stack([np.quantile(obs_3, float(lv), axis=0) for lv in Q_LEVELS], axis=-1)
    abs_err = np.abs(pred_q_mean - emp_q)
    coverage_h_n_L = np.mean((obs_3[..., None] <= q_3).astype(np.float64), axis=0)

    def _scope(hi: int | None) -> dict:
        if hi is not None:
            cov = np.mean(coverage_h_n_L[hi, :, :], axis=0)
            err = abs_err[hi, :, :]
            return {
                "count_quantile_coverage_by_level": [float(x) for x in cov],
                "count_quantile_abs_err": float(np.mean(err)),
                "count_quantile_abs_err_by_level": [float(x) for x in np.mean(err, axis=0)],
            }
        cov = np.mean(coverage_h_n_L, axis=(0, 1))
        return {
            "count_quantile_coverage_by_level": [float(x) for x in cov],
            "count_quantile_abs_err": float(np.mean(abs_err)),
            "count_quantile_abs_err_by_level": [float(x) for x in np.mean(abs_err, axis=(0, 1))],
        }

    by_probe = {}
    for ui, probe in enumerate(PROBES):
        by_probe[str(probe)] = {
            "count_quantile_abs_err_all": float(np.mean(abs_err[:, ui, :])),
            "count_quantile_coverage_50_all": float(np.mean(coverage_h_n_L[:, ui, 0])),
            "count_quantile_coverage_90_all": float(np.mean(coverage_h_n_L[:, ui, 1])),
            "count_quantile_coverage_99_all": float(np.mean(coverage_h_n_L[:, ui, 2])),
        }
    return {
        "order": int(QUANTILE_ORDER),
        "levels": [float(x) for x in Q_LEVELS],
        "cap_count": int(cap_count),
        "scopes": {"h4": _scope(H1S - 1), "h8": _scope(H2S - 1), "all": _scope(None)},
        "by_probe": by_probe,
    }


def _mixture_quantiles_point(
    eta_pred: np.ndarray,
    v_pred: np.ndarray,
    model: str,
    dt: float,
    lmax: float,
    r_vec: np.ndarray | None,
    levels: tuple[float, ...],
    order: int,
) -> tuple[np.ndarray, int]:
    link, family = C.model_link_family(model)
    O, H, n = eta_pred.shape
    eta_flat = np.asarray(eta_pred, dtype=np.float64).reshape(-1)
    v_flat = np.maximum(np.asarray(v_pred, dtype=np.float64).reshape(-1), 0.0)
    M = eta_flat.size
    u_idx = np.tile(np.arange(n, dtype=np.int64), O * H)
    u, w = C.gh_nodes(order)
    eta_nodes = eta_flat[:, None] + np.sqrt(2.0 * v_flat)[:, None] * u[None, :]
    g, logg, _, _ = C.link_eval(eta_nodes, link, lmax)
    lam = np.maximum(dt * g, 1e-300)
    if family == "poisson":
        mean_node = lam
        var_node = lam
        p_nodes = None
        r_nodes = None
    else:
        r_nodes = np.asarray(r_vec, dtype=np.float64)[u_idx][:, None]
        mean_node = lam
        var_node = lam + (lam ** 2) / r_nodes
        p_nodes = lam / (r_nodes + lam)
    mean_mix = np.sum(w[None, :] * mean_node, axis=1)
    var_mix = np.sum(w[None, :] * (var_node + (mean_node - mean_mix[:, None]) ** 2), axis=1)
    L = len(levels)
    level_arr = np.asarray(levels, dtype=np.float64)
    hi = np.maximum(10.0, np.ceil(mean_mix[:, None] + 8.0 * np.sqrt(np.maximum(var_mix[:, None], 0.0)) + 20.0))
    hi = np.broadcast_to(hi, (M, L)).astype(np.int64).copy()
    lo = np.full((M, L), -1, dtype=np.int64)

    def cdf_at(mid: np.ndarray) -> np.ndarray:
        mid_f = mid.astype(np.float64)[:, :, None]
        if family == "poisson":
            vals = gammaincc(mid_f + 1.0, lam[:, None, :])
        else:
            rr = np.asarray(r_vec, dtype=np.float64)[u_idx][:, None, None]
            vals = betainc(rr, mid_f + 1.0, 1.0 - p_nodes[:, None, :])
        return np.sum(w[None, None, :] * vals, axis=2)

    for _ in range(30):
        cdf_hi = cdf_at(hi)
        need = (cdf_hi < level_arr[None, :] - 1e-12) & (hi < MAX_COUNT_CLIP)
        if not np.any(need):
            break
        hi = np.where(need, np.minimum(hi * 2, MAX_COUNT_CLIP), hi)
    cdf_hi = cdf_at(hi)
    cap_count = int(np.sum(cdf_hi < level_arr[None, :] - 1e-12))
    for _ in range(40):
        active = (hi - lo) > 1
        if not np.any(active):
            break
        mid = (hi + lo) // 2
        cdf_mid = cdf_at(mid)
        below = cdf_mid < level_arr[None, :]
        lo = np.where(active & below, mid, lo)
        hi = np.where(active & ~below, mid, hi)
    return hi.reshape(O, H, n, L).astype(np.float64), cap_count


# ---------------------------------------------------------------------------
# Free generation
# ---------------------------------------------------------------------------

def _simulate_free_counts(params: dict, model: str, animal: str, draws: int = FREE_DRAWS,
                          steps: int = FREE_STEPS, lmax: float = LMAX) -> tuple[np.ndarray, dict]:
    link, family = C.model_link_family(model)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6._sym_floor(params["Q"], 1e-12)
    Cm = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    k = A.shape[0]
    n = Cm.shape[0]
    Pstat = solve_discrete_lyapunov(A, Q)
    Pstat = _sym_floor_batch(Pstat, 1e-12)
    Lp = cholesky(Pstat, lower=True)
    Lq = cholesky(Q, lower=True)
    r_vec = np.asarray(params["r"], dtype=np.float64) if family == "nb" else None
    out = np.empty((draws, steps, n), dtype=np.int64)
    max_lam = 0.0
    clipped = 0
    for d in range(draws):
        seed = _vec_seed(FREE_PREFIX, animal, model, d)
        rng = np.random.default_rng(seed)
        z = Lp @ rng.standard_normal(k)
        for t in range(steps):
            if t > 0:
                z = A @ z + Lq @ rng.standard_normal(k)
            eta = Cm @ z + b
            g, _, _, _ = C.link_eval(eta[None, :], link, lmax)
            lam = np.maximum(DT * g[0], 0.0)
            max_lam = max(max_lam, float(np.max(lam)))
            over = lam > MAX_COUNT_CLIP
            if np.any(over):
                clipped += int(np.sum(over))
                lam = np.minimum(lam, MAX_COUNT_CLIP)
            if family == "poisson":
                y = rng.poisson(lam)
            else:
                scale = np.maximum(lam, 0.0) / r_vec
                lam_draw = rng.gamma(shape=r_vec, scale=np.where(scale > 0, scale, 1e-300))
                lam_draw = np.where(lam > 0, lam_draw, 0.0)
                y = rng.poisson(np.minimum(lam_draw, MAX_COUNT_CLIP))
            out[d, t] = y.astype(np.int64)
    info = {
        "draws": int(draws),
        "steps": int(steps),
        "seed_prefix": FREE_PREFIX,
        "seed_rule": "per draw seed=sha256(prefix + animal|model|draw_index)",
        "initial_state": "stationary N(0,Pinf), Pinf=solve_discrete_lyapunov(A,Q)",
        "max_lambda": float(max_lam),
        "lambda_clip_count": int(clipped),
        "finite": bool(np.isfinite(out).all()),
    }
    return out, info


def _psd_matrix_log_metrics(cov_gen: np.ndarray, cov_emp: np.ndarray, floor: float = PSD_FLOOR) -> dict:
    wg, vg = np.linalg.eigh(_sym(cov_gen))
    we, ve = np.linalg.eigh(_sym(cov_emp))
    wg = np.maximum(wg, floor)
    we = np.maximum(we, floor)
    lg = vg @ np.diag(np.log(wg)) @ vg.T
    le = ve @ np.diag(np.log(we)) @ ve.T
    num = float(np.linalg.norm(lg - le, ord="fro"))
    den = float(np.linalg.norm(le, ord="fro"))
    return {
        "eig_log_mae": float(np.mean(np.abs(np.log(wg) - np.log(we)))),
        "matrix_log_rel_frob": float(num / max(den, 1e-12)),
        "floor": float(floor),
    }


def _free_generation_metrics(gen: np.ndarray, emp: np.ndarray) -> dict:
    D, T, n = gen.shape
    gf = gen.astype(np.float64)
    ef = emp.astype(np.float64)
    gen_mean = np.mean(gf, axis=(0, 1))
    emp_mean = np.mean(ef, axis=0)
    gen_var = np.var(gf, axis=(0, 1), ddof=0)
    emp_var = np.var(ef, axis=0, ddof=0)
    gen_fano = _safe_div(gen_var, gen_mean)
    emp_fano = _safe_div(emp_var, emp_mean)
    mean_rel = np.abs(gen_mean - emp_mean) / np.maximum(emp_mean, 1e-12)
    mean_abs = np.abs(gen_mean - emp_mean)
    fano_abs = np.abs(gen_fano - emp_fano)
    fano_signed = gen_fano - emp_fano
    gen_lag1 = np.empty(n, dtype=np.float64)
    for j in range(n):
        vals = []
        for d in range(D):
            x = gf[d, :, j]
            x = x - np.mean(x)
            den = float(np.dot(x[:-1], x[:-1]))
            vals.append(float(np.dot(x[:-1], x[1:]) / den) if den > 1e-18 else 0.0)
        gen_lag1[j] = float(np.mean(vals))
    emp_lag1 = np.empty(n, dtype=np.float64)
    for j in range(n):
        x = ef[:, j] - np.mean(ef[:, j])
        den = float(np.dot(x[:-1], x[:-1]))
        emp_lag1[j] = float(np.dot(x[:-1], x[1:]) / den) if den > 1e-18 else 0.0
    lag1_abs = np.abs(gen_lag1 - emp_lag1)
    cov_gen = np.cov(gf.reshape(-1, n), rowvar=False, bias=True)
    cov_emp = np.cov(ef, rowvar=False, bias=True)
    corr_gen = _corr_from_cov(cov_gen)
    corr_emp = _corr_from_cov(cov_emp)
    cov_rel = float(
        np.linalg.norm(cov_gen - cov_emp, ord="fro")
        / max(float(np.linalg.norm(cov_emp, ord="fro")), 1e-12)
    )
    corr_rel = float(
        np.linalg.norm(corr_gen - corr_emp, ord="fro")
        / max(float(np.linalg.norm(corr_emp, ord="fro")), 1e-12)
    )
    psd_mat = _psd_matrix_log_metrics(cov_gen, cov_emp)
    # Periodogram PSD (per-probe, deterministic FFT, DC excluded, log10 floor).
    freqs = np.fft.rfftfreq(T, d=DT)
    xg = gf - np.mean(gf, axis=1, keepdims=True)
    xe = ef - np.mean(ef, axis=0, keepdims=True)
    Xg = np.fft.rfft(xg, axis=1)
    Xe = np.fft.rfft(xe, axis=0)
    psd_g = np.mean(np.abs(Xg) ** 2, axis=0) / float(T)
    psd_e = np.abs(Xe) ** 2 / float(T)
    use = slice(1, None)
    log_psd_mae = float(np.mean(np.abs(
        np.log10(psd_g[use] + PSD_FLOOR) - np.log10(psd_e[use] + PSD_FLOOR)
    )))
    return {
        "free_mean_rel_err": float(np.mean(mean_rel)),
        "free_mean_rel_err_max": float(np.max(mean_rel)),
        "free_mean_abs_err": float(np.mean(mean_abs)),
        "free_fano_abs_err": float(np.mean(fano_abs)),
        "free_fano_abs_err_max": float(np.max(fano_abs)),
        "free_fano_signed_err": float(np.mean(fano_signed)),
        "free_fano_gen_mean": float(np.mean(gen_fano)),
        "free_fano_emp_mean": float(np.mean(emp_fano)),
        "free_lag1_abs_err": float(np.mean(lag1_abs)),
        "free_lag1_abs_err_max": float(np.max(lag1_abs)),
        "free_cov_rel_frob": float(cov_rel),
        "free_corr_rel_frob": float(corr_rel),
        "free_psd_eig_log_mae": float(psd_mat["eig_log_mae"]),
        "free_psd_matrix_log_rel_frob": float(psd_mat["matrix_log_rel_frob"]),
        "free_psd_log_spectral_mae": log_psd_mae,
        "free_lag1_mae": float(np.mean(lag1_abs)),
        "freegen_lag1_mae": float(np.mean(lag1_abs)),
        "freegen_corr_rel_frob": float(corr_rel),
        "gen_mean_by_probe": [float(x) for x in gen_mean],
        "emp_mean_by_probe": [float(x) for x in emp_mean],
        "gen_fano_by_probe": [float(x) for x in gen_fano],
        "emp_fano_by_probe": [float(x) for x in emp_fano],
        "gen_lag1_by_probe": [float(x) for x in gen_lag1],
        "emp_lag1_by_probe": [float(x) for x in emp_lag1],
        "lag1_abs_diff_by_probe": [float(x) for x in lag1_abs],
        "mean_rel_err_by_probe": [float(x) for x in mean_rel],
        "fano_abs_err_by_probe": [float(x) for x in fano_abs],
        "fano_signed_err_by_probe": [float(x) for x in fano_signed],
        "_arrays": {
            "mean_rel": mean_rel,
            "fano_abs": fano_abs,
            "fano_signed": fano_signed,
            "lag1_abs": lag1_abs,
        },
        "_psd": {
            "freqs": freqs,
            "psd_gen": psd_g,
            "psd_emp": psd_e,
        },
    }


def _free_scope_metrics(metrics: dict, probes: tuple[int, ...] = PROBES) -> dict:
    arrays = metrics["_arrays"]
    return {
        "free_mean_rel_err": float(np.mean(arrays["mean_rel"])),
        "free_fano_abs_err": float(np.mean(arrays["fano_abs"])),
        "free_fano_signed_err": float(np.mean(arrays["fano_signed"])),
        "free_lag1_abs_err": float(np.mean(arrays["lag1_abs"])),
        "probe_count": len(probes),
    }


# ---------------------------------------------------------------------------
# Real animal cell
# ---------------------------------------------------------------------------

def _load_sim_artifact() -> tuple[dict, str]:
    path = ROOT / SIM_PATH
    C.require(path.is_file(), f"missing simulation artifact: {SIM_PATH}; run sim first")
    sha = C.sha_file(SIM_PATH)
    sim = C.load_json(SIM_PATH)
    C.require(sim.get("schema") == SCHEMA_SIM, "sim schema mismatch")
    C.require(sim.get("scored") is False and sim.get("promotion") == "none", "sim top flags")
    C.require(sim.get("all_finite") is True, "sim not finite")
    sel = sim.get("e4_reg_selection", {})
    reg = float(sel.get("selected_reg", -1.0))
    C.require(reg in E4_REG_GRID, "sim selected_reg missing/invalid")
    return sim, sha


def _data_checks(animal: str, loaded: dict, Y: np.ndarray, p1_info: dict, proto_checks: dict) -> dict:
    source = loaded["source"]
    y_sha = _sha_bytes(np.ascontiguousarray(Y.astype("<i8")).tobytes())
    p0b_proto = C.load_json(P0B_PROTOCOL_PATH)
    p0b_path = _p0b_cell_path(animal)
    p0b = C.load_json(p0b_path)
    p1_rec = p0b_proto["model"]["p1_cells"][animal]
    p1_path = p1_rec["cell_path"]
    p1_cell = C.load_json(p1_path)
    return {
        "counts_shape": list(Y.shape) == [TOTAL_BINS, 40],
        "counts_sha_actual": y_sha,
        "counts_sha_source": source["counts_sha256"],
        "p0b_counts_sha_match": y_sha == p0b["source"]["counts_sha256"],
        "p1_counts_sha_match": y_sha == p1_cell["source"]["counts_sha256"],
        "p1_protocol_counts_sha": p1_rec.get("counts_sha256") == y_sha,
        "p0b_shape_match": list(Y.shape) == list(p0b["source"]["counts_shape"]),
        "p1_shape_match": list(Y.shape) == list(p1_cell["source"]["counts_shape"]),
        "probes_match": source["probe_indices"] == list(PROBES)
        and p0b["source"]["probe_indices"] == list(PROBES),
        "pool_match": source["pool_indices"] == list(POOL)
        and p0b["source"]["pool_indices"] == list(POOL),
        "window_match": source["window_s_half_open"] == p0b["source"]["window_s_half_open"]
        and source["window_s_half_open"] == p1_cell["source"]["window_s_half_open"],
        "p1_gdata_checks": bool(all(loaded["gdata_checks"].values())),
        "p0b_gdata_checks": bool(all(p0b["gdata_checks"].values())),
        "p1_protocol_pass": bool(p1_info.get("pass") is True),
        "proto_checks_pass": bool(all(proto_checks.values())),
        "p1_cell_path": p1_path,
        "p0b_cell_path": p0b_path,
    }


def _causal_check(
    Yfull: np.ndarray,
    params: dict,
    model: str,
    animal: str,
    main_ms: np.ndarray,
    main_Ps: np.ndarray,
) -> dict:
    # Perturb all future observations from the first evaluation origin onward.
    Ypert = Yfull.copy()
    r0 = int(ORIGINS[0])
    idx = np.arange(r0, TOTAL_BINS, dtype=np.int64)
    Ypert[r0:, :] = Yfull[r0:, :] + (1.0 + (idx % 3)[:, None]).astype(np.float64)
    ms_p, Ps_p, info_p = _filter_laplace_general(Ypert, params, model, DT, n_steps=int(max(ORIGINS)), lmax=LMAX)
    # Compare everything strictly before the perturbation origin.
    d_ms = float(np.max(np.abs(ms_p[:r0] - main_ms[:r0])))
    d_Ps = float(np.max(np.abs(Ps_p[:r0] - main_Ps[:r0])))
    max_diff = max(d_ms, d_Ps)
    return {
        "perturb_origin": r0,
        "perturbation": "Y[t>=480] += 1 + (t mod 3); fit window (t<440) unchanged",
        "filter_prefix_compare_rows": r0,
        "ms_max_abs_diff": d_ms,
        "Ps_max_abs_diff": d_Ps,
        "max_abs_diff": float(max_diff),
        "pass": bool(max_diff <= CAUSAL_TOL and info_p["finite"]),
    }


def _run_animal(animal: str) -> dict:
    t_all = time.time()
    proto, proto_info = C.verify_protocol()
    p0e_checks = _p0e_protocol_checks(proto)
    C.require(all(p0e_checks.values()), f"p0e protocol checks failed: {p0e_checks}")
    sim, sim_sha = _load_sim_artifact()
    e4_reg = float(sim["e4_reg_selection"]["selected_reg"])
    p1_proto, p1_info = p1.load_protocol()
    loaded = p1.load_animal_counts(p1_proto, animal)
    Y = np.asarray(loaded["Y"], dtype=np.int64)
    hist_full = Y.astype(np.float64)
    data_checks = _data_checks(animal, loaded, Y, p1_info, p0e_checks)
    C.require(all(data_checks.values()), f"data checks failed for {animal}: {data_checks}")
    Yfull_probes = hist_full[:, list(PROBES)]
    Yfit = Yfull_probes[:FIT_BINS]
    obs_future = np.stack([Yfull_probes[int(r0):int(r0) + HORIZON, :] for r0 in ORIGINS], axis=0)
    pit_u = _pit_uniforms(animal)

    fit_records: dict[str, dict] = {}
    causal_records: dict[str, dict] = {}
    pred_records: dict[str, dict] = {}
    free_records: dict[str, dict] = {}
    repro_short: dict[str, dict] = {}
    repro_full: dict[str, dict] = {}
    filter_infos: dict[str, dict] = {}
    init_false = False
    for model in MODELS:
        cfg = dict(REAL_FIT_CFG)
        if model == "E4":
            cfg["e4_reg"] = e4_reg
        seed = C.seed_for("p0e_real_fit_v1", animal, model)
        t0 = time.time()
        fit, init = _fit_execute(Yfit, 4, model, cfg, seed)
        rec = _fit_summary(Yfit, model, fit, cfg, seed, init, time.time() - t0)
        fit_records[model] = rec
        params = _param_copy(fit["params"])
        # short deterministic reproduction from identical seed
        repro_short[model] = _repro_short(Yfit, 4, model, cfg, seed)
        if animal in PRIORITY_ANIMALS:
            t0 = time.time()
            fit2, _ = _fit_execute(Yfit, 4, model, cfg, seed)
            diffs = []
            for key in ("A", "Q", "mu0", "V0", "C", "b"):
                diffs.append(float(np.max(np.abs(np.asarray(fit["params"][key]) - np.asarray(fit2["params"][key])))))
            if "r" in fit["params"]:
                diffs.append(float(np.max(np.abs(np.asarray(fit["params"]["r"]) - np.asarray(fit2["params"]["r"])))))
            obj_diff = abs(float(fit["objective"]) - float(fit2["objective"]))
            repro_full[model] = {
                "seed": int(seed),
                "param_max_abs_diff": float(max(diffs)),
                "objective_abs_diff": float(obj_diff),
                "max_abs_diff": float(max(diffs + [obj_diff])),
                "iterations_first": int(fit["iterations"]),
                "iterations_second": int(fit2["iterations"]),
                "pass": bool(max(diffs + [obj_diff]) <= REPRO_TOL),
                "seconds": float(time.time() - t0),
            }
        # causal filter on full probe history
        n_steps = int(max(ORIGINS))
        t0 = time.time()
        ms, Ps, finfo = _filter_laplace_general(Yfull_probes, params, model, DT, n_steps=n_steps, lmax=LMAX)
        finfo["seconds"] = float(time.time() - t0)
        filter_infos[model] = finfo
        C.require(finfo["finite"], f"non-finite filter {animal} {model}")
        causal_records[model] = _causal_check(Yfull_probes, params, model, animal, ms, Ps)
        eta_pred, v_pred = _forecast_general(ms, Ps, params, model)
        pred = _mixture_predictive(
            eta_pred, v_pred, obs_future, model, DT, LMAX,
            np.asarray(params["r"], dtype=np.float64) if model == "E3" else None,
            pit_u,
        )
        qmet = _quantile_metrics(
            eta_pred, v_pred, obs_future, model, DT, LMAX,
            np.asarray(params["r"], dtype=np.float64) if model == "E3" else None,
        )
        # attach quantile summaries into scopes and by_probe
        for sc in ("h4", "h8", "all"):
            pred["scopes"][sc].update(qmet["scopes"][sc])
        for ui, probe in enumerate(PROBES):
            pred["by_probe"][str(probe)].update(qmet["by_probe"][str(probe)])
        # free generation from stationary state
        gen, ginfo = _simulate_free_counts(params, model, animal)
        fmet = _free_generation_metrics(gen, hist_full[FIT_BINS:, list(PROBES)])
        free_records[model] = {
            "method": {
                "draws": FREE_DRAWS,
                "steps": FREE_STEPS,
                "seed_prefix": FREE_PREFIX,
                "seed_rule": ginfo["seed_rule"],
                "initial_state": ginfo["initial_state"],
                "max_lambda": ginfo["max_lambda"],
                "lambda_clip_count": ginfo["lambda_clip_count"],
                "metrics_note": (
                    "mean/fano/lag1 over per-probe metrics; cov/corr bias=True covariance; "
                    "PSD log spectral MAE = mean |log10(periodogram+1e-8)| over probes and non-DC rfft frequencies; "
                    "PSD eig log MAE = mean |log(eig(cov)+1e-8)|; PSD matrix log rel Fro = ||logm(cov_gen)-logm(cov_emp)||_F / ||logm(cov_emp)||_F"
                ),
            },
            "metrics": {k: v for k, v in fmet.items() if not k.startswith("_")},
            "scopes": {"h4": None, "h8": None, "all": _free_scope_metrics(fmet)},
        }
        pred_records[model] = {
            "model": model,
            "link": C.model_link_family(model)[0],
            "family": C.model_link_family(model)[1],
            "r": [float(x) for x in params["r"]] if "r" in params else None,
            "filter": finfo,
            "scopes": pred["scopes"],
            "by_probe": pred["by_probe"],
            "tails": pred["tails"],
            "pit": pred["pit"],
            "empirical": C.json_native({
                "emp_mean": pred["empirical"]["emp_mean"],
                "emp_var": pred["empirical"]["emp_var"],
                "emp_fano": pred["empirical"]["emp_fano"],
            }),
            "predictive_method": {
                "quadrature": "Gauss-Hermite on eta~N(m,v)",
                "gh_order": GH_ORDER,
                "pit": "randomized PIT: F(y-1)+u*p(y), u from p0e_pit| seeds",
                "tail_thresholds": [int(x) for x in TAIL_THRESHOLDS],
                "quantile_levels": [float(x) for x in Q_LEVELS],
                "quantile_order": QUANTILE_ORDER,
                "quantile_cap_count": qmet["cap_count"],
                "forecast_start": "filtered state at origin-1; propagate origin..origin+7",
                "std_resid_note": (
                    "P0-A errata: E[(Y-mu_q)^2/V_q]=(V_*+(mu_*-mu_q)^2)/V_q; "
                    "std_resid_sq>1 alone does not establish variance failure"
                ),
            },
        }

    fit_finite_all = bool(
        all(r["finite_params"] and r["finite_history"] and r["est_finite"] and r["objective_recompute_ok"]
            for r in fit_records.values())
    )
    fit_monotone_all = bool(all(r["monotone"] for r in fit_records.values()))
    repro_all = bool(all(r["pass"] for r in repro_short.values()) and all(r["pass"] for r in repro_full.values()))
    repro_max = max(
        [r["max_abs_diff"] for r in repro_short.values()]
        + [r["max_abs_diff"] for r in repro_full.values()]
    )
    causal_all = bool(all(r["pass"] for r in causal_records.values()))
    causal_max = max(r["max_abs_diff"] for r in causal_records.values())
    r_frozen_all = bool(all(r["r_frozen"] for r in fit_records.values()))
    # Fit-data causality metadata
    fit_input_sha = _sha_bytes(np.ascontiguousarray(Yfit.astype("<i8")).tobytes())
    eval_sha = _sha_bytes(np.ascontiguousarray(hist_full[FIT_BINS:].astype("<i8")).tobytes())
    fit_input_check = {
        "fit_bins": FIT_BINS,
        "fit_shape": list(Yfit.shape),
        "fit_input_sha256": fit_input_sha,
        "eval_full_sha256": eval_sha,
        "fit_input_is_train_slice": bool(np.array_equal(Yfit, hist_full[:FIT_BINS, list(PROBES)])),
        "fit_uses_only_train_bins": True,
        "e4_reg_selected_from_simulation": e4_reg,
        "nb_r_training_only": r_frozen_all,
    }
    checks = {
        "p0e_protocol_pass": bool(all(p0e_checks.values())),
        "data_pass": bool(all(data_checks.values())),
        "fit_finite_all": fit_finite_all,
        "fit_monotone_all": fit_monotone_all,
        "repro_all": repro_all,
        "repro_max_abs_diff": float(repro_max),
        "causal_all": causal_all,
        "causal_max_abs_diff": float(causal_max),
        "fit_input_causal": bool(fit_input_check["fit_input_is_train_slice"] and fit_input_check["nb_r_training_only"]),
        "all_models_finite": bool(
            all(C.all_finite(pred_records[m]["scopes"]) and C.all_finite(pred_records[m]["by_probe"])
                and C.all_finite(pred_records[m]["tails"]) and C.all_finite(pred_records[m]["pit"])
                for m in MODELS)
            and all(C.all_finite(free_records[m]["metrics"]) for m in MODELS)
        ),
    }
    doc = _base_doc(SCHEMA_CELL)
    dk = _design_key(proto)
    doc.update({
        "animal": animal,
        "source": C.json_native(loaded["source"]),
        "p1_gdata_checks": C.json_native(loaded["gdata_checks"]),
        "protocol_info": C.json_native(proto_info),
        "p0e_protocol_checks": p0e_checks,
        "p1_protocol_info": C.json_native(p1_info),
        "data_checks": data_checks,
        "sim_artifact": {"path": SIM_PATH, "sha256": sim_sha, "e4_reg_selected": e4_reg},
        "fit_cfg": REAL_FIT_CFG,
        "fit": {
            "models": fit_records,
            "repro_short": repro_short,
            "repro_full_priority": repro_full,
            "causal": causal_records,
            "filter": filter_infos,
            "fit_input_check": fit_input_check,
            "fit_finite_all": fit_finite_all,
            "fit_monotone_all": fit_monotone_all,
        },
        "predictive": {
            "method_note": (
                "General link/family mixture predictive for E0-E4; eta integration by GH; "
                "forecast indexed by P0-D origins (480+4i, i=0..47), H=8"
            ),
            "models": pred_records,
            "free_generation": free_records,
        },
        "checks": checks,
        "all_finite": bool(C.all_finite({
            "fit": fit_records, "repro_short": repro_short, "repro_full": repro_full,
            "causal": causal_records, "filter": filter_infos, "predictive": pred_records,
            "free": free_records, "checks": checks,
        })),
        "seconds": float(time.time() - t_all),
    })
    C.require(doc["all_finite"], f"non-finite cell output: {animal}")
    return doc


def cmd_check(_args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    p0e = _p0e_protocol_checks(proto)
    p1_proto, p1_info = p1.load_protocol()
    out = {
        "protocol_pass": bool(info["pass"]),
        "protocol_info": info,
        "p0e_checks": p0e,
        "p0e_pass": bool(all(p0e.values())),
        "p1_protocol_pass": bool(p1_info.get("pass") is True),
        "m6_sha_actual": C.sha_file(M6_PATH),
        "m6_sha_match": C.sha_file(M6_PATH) == M6_SHA256,
        "sim_artifact_present": (ROOT / SIM_PATH).is_file(),
    }
    C.require(out["protocol_pass"] and out["p0e_pass"] and out["p1_protocol_pass"] and out["m6_sha_match"],
              f"P0-E check failed: {out}")
    print(json.dumps(out, indent=1, sort_keys=True))


def cmd_cell(args: argparse.Namespace) -> None:
    animal = args.animal
    C.require(animal in ANIMALS, f"unknown animal: {animal}")
    doc = _run_animal(animal)
    path = f"{CELL_DIR}/{animal}_p0e_emission_ablation_cell.json"
    C.write_json(path, doc)
    summary = {
        "animal": animal,
        "path": path,
        "sha256": C.sha_file(path),
        "checks": doc["checks"],
        "e4_reg_selected": doc["sim_artifact"]["e4_reg_selected"],
        "models": {
            m: {
                "fit_objective": doc["fit"]["models"][m]["objective"],
                "fit_iterations": doc["fit"]["models"][m]["iterations"],
                "fit_converged": doc["fit"]["models"][m]["converged"],
                "fit_monotone": doc["fit"]["models"][m]["monotone"],
                "nll_all": doc["predictive"]["models"][m]["scopes"]["all"]["nll"],
                "tail_mae_all": doc["predictive"]["models"][m]["scopes"]["all"]["tail_mae"],
                "free_mean_rel_err": doc["predictive"]["free_generation"][m]["metrics"]["free_mean_rel_err"],
                "free_fano_abs_err": doc["predictive"]["free_generation"][m]["metrics"]["free_fano_abs_err"],
            }
            for m in MODELS
        },
        "seconds": doc["seconds"],
    }
    print(json.dumps(summary, indent=1, sort_keys=True))


def _cell_path(animal: str) -> str:
    return f"{CELL_DIR}/{animal}_p0e_emission_ablation_cell.json"


def _cohort_metric_summary(cells: dict[str, dict]) -> dict:
    keys = (
        "nll", "tail_mae", "tail_max_abs", "cond_var_abs_err", "cond_var_rel_err",
        "cond_mean_rel_err", "cond_mean_abs_err_max", "mean_bias_abs_max", "mean_bias_mean",
        "mse", "poisson_deviance", "std_resid_sq_mean", "std_resid_sq_frac_gt1",
        "pit_mean", "pit_var", "pit_ks", "count_quantile_abs_err",
    )
    free_keys = (
        "free_mean_rel_err", "free_mean_rel_err_max", "free_fano_abs_err",
        "free_fano_signed_err", "free_fano_gen_mean", "free_fano_emp_mean",
        "free_lag1_abs_err", "free_cov_rel_frob", "free_corr_rel_frob",
        "free_psd_eig_log_mae", "free_psd_matrix_log_rel_frob", "free_psd_log_spectral_mae",
    )
    out = {"predictive": {}, "free": {}}
    for model in MODELS:
        out["predictive"][model] = {}
        for scope in ("all", "h4", "h8"):
            out["predictive"][model][scope] = {}
            for key in keys:
                vals = [float(cells[a]["predictive"]["models"][model]["scopes"][scope][key]) for a in ANIMALS]
                out["predictive"][model][scope][key] = {
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
        out["free"][model] = {}
        for key in free_keys:
            vals = [float(cells[a]["predictive"]["free_generation"][model]["metrics"][key]) for a in ANIMALS]
            out["free"][model][key] = {
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
    return out


def cmd_aggregate(_args: argparse.Namespace) -> None:
    t0 = time.time()
    proto, proto_info = C.verify_protocol()
    p0e_checks = _p0e_protocol_checks(proto)
    sim, sim_sha = _load_sim_artifact()
    sim_grad = sim.get("gradients", {})
    sim_mono = sim.get("sim_monotone", {})
    sim_repro = sim.get("repro", {})
    cells = {}
    cell_meta = {}
    for animal in ANIMALS:
        path = _cell_path(animal)
        C.require((ROOT / path).is_file(), f"missing cell: {path}")
        cell = C.load_json(path)
        cells[animal] = cell
        cell_meta[animal] = {
            "path": path, "sha256": C.sha_file(path), "seconds": cell.get("seconds"),
            "all_finite": cell.get("all_finite"), "e4_reg_selected": cell["sim_artifact"]["e4_reg_selected"],
        }
        C.require(cell["animal"] == animal, f"animal mismatch in {path}")
        C.require(cell["sim_artifact"]["sha256"] == sim_sha, f"sim sha mismatch in {animal}")
    sim_grad_pass = bool(
        sim_grad.get("all_pass") is True and sim_grad.get("all_finite") is True
        and int(sim_grad.get("check_count", 0)) > 0
        and float(sim_grad.get("max_rel_diff", math.inf)) <= GRAD_REL_TOL
    )
    sim_mono_pass = bool(
        sim_mono.get("all_monotone") is True and sim_mono.get("all_finite") is True
        and not sim_mono.get("violations")
        and float(sim_mono.get("min_accepted_delta", -math.inf)) >= -MONO_TOL
    )
    fit_finite_all = all(bool(c["fit"]["fit_finite_all"]) for c in cells.values())
    mono_all = all(bool(c["fit"]["fit_monotone_all"]) for c in cells.values())
    repro_all = bool(
        all(bool(c["checks"]["repro_all"]) for c in cells.values())
        and sim_repro.get("all_pass") is True
        and float(sim_repro.get("max_abs_diff", math.inf)) <= REPRO_TOL
    )
    repro_max = max(
        [float(c["checks"]["repro_max_abs_diff"]) for c in cells.values()]
        + [float(sim_repro.get("max_abs_diff", 0.0))]
    )
    causal_all = all(bool(c["checks"]["causal_all"]) and bool(c["checks"]["fit_input_causal"]) for c in cells.values())
    causal_max = max(float(c["checks"]["causal_max_abs_diff"]) for c in cells.values())
    proto_all = bool(
        proto_info.get("pass") is True and all(p0e_checks.values())
        and all(all(c["p0e_protocol_checks"].values()) for c in cells.values())
        and sim.get("p0e_protocol_checks") == p0e_checks
        and C.sha_file(M6_PATH) == M6_SHA256
    )
    data_all = bool(
        all(all(c["data_checks"].values()) for c in cells.values())
        and all(bool(c["p1_protocol_info"].get("pass") is True) for c in cells.values())
        and all(c["animal"] in ANIMALS for c in cells.values())
    )
    finite_all = bool(
        sim.get("all_finite") is True
        and all(c.get("all_finite") is True for c in cells.values())
        and all(bool(c["checks"]["all_models_finite"]) for c in cells.values())
    )
    gates = {
        "G-PROTO": bool(proto_all),
        "G-DATA": bool(data_all),
        "G-SIM-GRAD": bool(sim_grad_pass),
        "G-SIM-MONO": bool(sim_mono_pass),
        "G-FIT-FINITE": bool(fit_finite_all),
        "G-MONO": bool(mono_all),
        "G-REPRO": bool(repro_all),
        "G-CAUSAL": bool(causal_all),
        "G-FIN": bool(finite_all),
    }
    all_gates = bool(all(gates.values()))
    verdict = "PASS" if all_gates else "FAIL"
    cohort = _cohort_metric_summary(cells)
    empty_digest = {
        "aggregate_repro": {
            "note": "deterministic recomputation of cohort summary from frozen cells",
            "cohort_mean_nll_E0": cohort["predictive"]["E0"]["all"]["nll"]["mean"],
        }
    }
    doc = _base_doc(SCHEMA_SCORE)
    dk = _design_key(proto)
    doc.update({
        "protocol_info": C.json_native(proto_info),
        "p0e_protocol_checks": p0e_checks,
        "p1_protocol_info": C.json_native(p1.load_protocol()[1]),
        "simulation": {
            "path": SIM_PATH,
            "sha256": sim_sha,
            "e4_reg_selection": sim["e4_reg_selection"],
            "gradients": {
                "engine": sim_grad.get("engine"),
                "eps": sim_grad.get("eps"),
                "rel_tol": sim_grad.get("rel_tol"),
                "check_count": sim_grad.get("check_count"),
                "max_rel_diff": sim_grad.get("max_rel_diff"),
                "all_finite": sim_grad.get("all_finite"),
                "all_pass": sim_grad.get("all_pass"),
            },
            "sim_monotone": sim_mono,
            "sim_repro": {
                "repro_tol": sim_repro.get("repro_tol"),
                "max_abs_diff": sim_repro.get("max_abs_diff"),
                "all_pass": sim_repro.get("all_pass"),
                "scope": sim_repro.get("scope"),
                "records": len(sim_repro.get("records", [])),
            },
        },
        "cells": cell_meta,
        "cohort": cohort,
        "checks": {
            "proto_all": proto_all,
            "data_all": data_all,
            "sim_grad_pass": sim_grad_pass,
            "sim_mono_pass": sim_mono_pass,
            "fit_finite_all": fit_finite_all,
            "mono_all": mono_all,
            "repro_all": repro_all,
            "repro_max_abs_diff": float(repro_max),
            "causal_all": causal_all,
            "causal_max_abs_diff": float(causal_max),
            "finite_all": finite_all,
        },
        "thresholds": {
            "note": "implementation verification tolerances; NOT protocol performance thresholds; no post-hoc adjustment",
            "grad_rel_tol": float(GRAD_REL_TOL),
            "mono_tol": float(MONO_TOL),
            "repro_tol": float(REPRO_TOL),
            "causal_tol": float(CAUSAL_TOL),
            "gh_order": int(GH_ORDER),
            "quantile_order": int(QUANTILE_ORDER),
            "psd_floor": float(PSD_FLOOR),
        },
        "gates": gates,
        "all_gates": all_gates,
        "verdict": verdict,
        "scoring": {
            "scored": False,
            "promotion": "none",
            "note": "P0-E is a same-cohort endpoint ablation; no independent cohort; no promotion",
        },
        "aggregate_empty": empty_digest,
        "seconds": float(time.time() - t0),
    })
    doc["all_finite"] = bool(C.all_finite(doc))
    C.require(doc["all_finite"], "score output non-finite")
    C.write_json(SCORE_PATH, doc)
    print(json.dumps({
        "score_path": SCORE_PATH,
        "sha256": C.sha_file(SCORE_PATH),
        "gates": gates,
        "all_gates": all_gates,
        "verdict": verdict,
        "e4_reg_selected": sim["e4_reg_selection"]["selected_reg"],
        "repro_max_abs_diff": repro_max,
        "seconds": doc["seconds"],
    }, indent=1, sort_keys=True))


def cmd_validate(_args: argparse.Namespace) -> None:
    proto, proto_info = C.verify_protocol()
    dk = _design_key(proto)
    p0e_checks = _p0e_protocol_checks(proto)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    score_path = ROOT / SCORE_PATH
    score_present = score_path.is_file()
    checks["score_present"] = bool(score_present)
    score = C.load_json(SCORE_PATH) if score_present else {}
    details["score_sha256"] = C.sha_file(SCORE_PATH) if score_present else None
    checks["score_schema"] = score.get("schema") == SCHEMA_SCORE
    checks["score_scored_false"] = score.get("scored") is False
    checks["score_promotion_none"] = score.get("promotion") == "none"
    checks["design_sha"] = score.get(dk) == C.DESIGN_DOC_SHA256
    checks["protocol_sha"] = score.get("protocol_sha256") == C.PROTOCOL_SHA256
    checks["m6_frozen"] = (
        C.sha_file(M6_PATH) == M6_SHA256
        and score.get("m6_sha256") == M6_SHA256
        and score.get("m6_sha_actual") == M6_SHA256
    )
    checks["score_finite"] = bool(score.get("all_finite") is True and C.all_finite(score))
    sim_present = (ROOT / SIM_PATH).is_file()
    checks["sim_present"] = bool(sim_present)
    sim_sha = C.sha_file(SIM_PATH) if sim_present else None
    sim = C.load_json(SIM_PATH) if sim_present else {}
    checks["sim_sha_match"] = bool(sim_present and sim_sha == score.get("simulation", {}).get("sha256"))
    checks["sim_top_flags"] = bool(sim.get("scored") is False and sim.get("promotion") == "none")
    checks["sim_schema"] = sim.get("schema") == SCHEMA_SIM
    checks["sim_finite"] = bool(sim.get("all_finite") is True and C.all_finite(sim))
    checks["sim_proto_checks"] = sim.get("p0e_protocol_checks") == p0e_checks and all(p0e_checks.values())
    sel_reg = sim.get("e4_reg_selection", {}).get("selected_reg")
    checks["sim_e4_reg_valid"] = bool(
        isinstance(sel_reg, (int, float)) and float(sel_reg) in E4_REG_GRID
    )
    cell_meta = score.get("cells", {})
    checks["cells_all_present"] = bool(all(a in cell_meta for a in ANIMALS))
    cell_sha_ok = True
    cell_flags_ok = True
    cell_reg_ok = True
    cell_finite_ok = True
    cell_paths_ok = True
    for animal in ANIMALS:
        rec = cell_meta.get(animal, {})
        rel = rec.get("path")
        ok_path = isinstance(rel, str) and (ROOT / rel).is_file()
        cell_paths_ok = cell_paths_ok and ok_path
        if not ok_path:
            cell_sha_ok = cell_flags_ok = cell_reg_ok = cell_finite_ok = False
            continue
        cell_sha_ok = cell_sha_ok and (C.sha_file(rel) == rec.get("sha256"))
        cell = C.load_json(rel)
        cell_flags_ok = cell_flags_ok and (
            cell.get("scored") is False and cell.get("promotion") == "none"
            and cell.get(dk) == C.DESIGN_DOC_SHA256
        )
        cell_reg_ok = cell_reg_ok and (
            cell.get("sim_artifact", {}).get("sha256") == sim_sha
            and float(cell.get("sim_artifact", {}).get("e4_reg_selected", -1.0)) == float(sel_reg)
        )
        cell_finite_ok = cell_finite_ok and (
            cell.get("all_finite") is True and C.all_finite(cell)
            and all(cell.get("p0e_protocol_checks", {}).values())
        )
    checks["cells_paths_ok"] = bool(cell_paths_ok)
    checks["cell_shas_match"] = bool(cell_sha_ok)
    checks["cell_top_flags"] = bool(cell_flags_ok)
    checks["cell_e4_reg_match"] = bool(cell_reg_ok)
    checks["cell_finite_and_proto"] = bool(cell_finite_ok)
    gates = score.get("gates", {})
    checks["gate_keys"] = list(gates.keys()) == list(P0E_GATES) or set(gates.keys()) == set(P0E_GATES)
    checks["all_gates_consistent"] = bool(
        score.get("all_gates") is True and all(bool(v) for v in gates.values()) and score.get("verdict") == "PASS"
    ) or bool(
        score.get("all_gates") is False and not all(bool(v) for v in gates.values()) and score.get("verdict") == "FAIL"
    )
    checks["gate_vector_consistent"] = bool(score.get("all_gates") is all([bool(v) for v in gates.values()]))
    checks["scoring_flags"] = bool(
        score.get("scoring", {}).get("scored") is False
        and score.get("scoring", {}).get("promotion") == "none"
    )
    # validate structure, SHA, finite, gate recompute consistency; does not require verdict PASS
    checks["proto_checks_pass"] = bool(all(p0e_checks.values()) and proto_info.get("pass") is True)
    doc = _base_doc(SCHEMA_VALID)
    doc.update({
        "checks": checks,
        "pass": bool(all(checks.values())),
        "details": details,
        "verdict": score.get("verdict"),
        "validation_note": "validation checks structure/SHA/finite/gate consistency; score verdict may be FAIL",
        "score_path": SCORE_PATH,
        "sim_path": SIM_PATH,
        "all_finite": bool(C.all_finite(checks)),
    })
    C.write_json(VALID_PATH, doc)
    print(json.dumps({"validation_path": VALID_PATH, "pass": doc["pass"], "checks": checks,
                      "sha256": C.sha_file(VALID_PATH)}, indent=1, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="P0-E emission-function ablation runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("sim").set_defaults(func=cmd_sim)
    p_cell = sub.add_parser("cell")
    p_cell.add_argument("--animal", required=True)
    p_cell.set_defaults(func=cmd_cell)
    sub.add_parser("aggregate").set_defaults(func=cmd_aggregate)
    sub.add_parser("validate").set_defaults(func=cmd_validate)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
