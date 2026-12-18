"""P0-A Poisson-lognormal moment audit on the frozen P1 six-mouse cohort.

Read-only consumer of the frozen P1 external replication, PLDS, P2
cosmoothing and P2 observation-scaling interfaces.  All outputs carry
``scored=false`` and ``promotion="none"``; this runner does not rescore,
promote, or claim an independent cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import gammaln, gammainc, roots_hermite

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds as m6
from experiments.magi_hg_round import p1_external_mouse_replication as p1
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import p2_obs_scaling as po


PROTOCOL_PATH = "results/magi_hg/p0a_moment_audit_protocol.json"
PROTOCOL_SHA256 = "3dc389e039227463b7fb0fd6425478fbe217019456a5dfd2ef18f0aa4dd922b5"
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"
CELL_DIR = "results/magi_hg/p0a_moment_audit_cells"
SCORE_PATH = "results/magi_hg/p0a_moment_audit_score.json"
VALIDATION_PATH = "results/magi_hg/p0a_moment_audit_validation.json"

PROTOCOL_SCHEMA = "magi_hg.p0a_moment_audit.protocol.v1"
CELL_SCHEMA = "magi_hg.p0a_moment_audit.cell.v1"
SCORE_SCHEMA = "magi_hg.p0a_moment_audit.score.v1"
VALIDATION_SCHEMA = "magi_hg.p0a_moment_audit.validation.v1"

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
PRIORITY_ANIMALS = ("CSH_ZAD_029", "KS094")
PANEL_7 = (
    "CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048",
)
EXPECTED_WINDOWS = {
    "ZM_2240": [30, 210],
    "ZFM-02373": [60, 240],
    "UCLA034": [30, 210],
    "ZM_2241": [30, 210],
    "CSH_ZAD_029": [90, 270],
    "KS094": [180, 360],
}

BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
HORIZON = 8
H1S = 4
H2S = 8
N_ORIGINS = 48
ORIGINS = tuple(480 + 4 * i for i in range(N_ORIGINS))
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
DECODER_RIDGE = 1e-6
K_LAT = 4
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
ETA_CLIP = 40.0
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = (
    1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24,
    25, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39,
)
CAUSAL_ORIGINS = (480, 576, 668)
NLB_SEED = 991
NLB_KEYS = ("A", "Q", "C", "b", "mu0", "V0")
P1_SEED_PREFIX = "magi_hg.p1_external_mouse_replication.v1|"
P0A_SEED_PREFIX = "magi_hg.p0a_moment_audit.v1|"

MC_CONV_REPS = 5
MC_CONV_S = (64, 128, 256, 512, 1024, 4096)
MC_SEED_REPS = 4
MC_SEED_S = 256
TAIL_DRAWS = 8192
TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
FREEGEN_DRAWS = 8192
GH_ORDER = 5
GH_N_NODES = GH_ORDER ** 4
INTEG_RIDGE = 1e-6
INTEG_MAXITER = 300

REPRO_TOL = 1e-8
SPECTRAL_TOL = 1e-9
PMF_ROW_TOL = 1e-8
EIG_TOL = 1e-9
RESID_TOL = 1e-8
OBJ_TOL = 1e-8
EPS = 1e-300


def _require(test: Any, reason: str) -> None:
    if not test:
        raise ValueError(reason)


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(_json_native(obj), indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def _json_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_native(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, np.bool_):
        return True
    if isinstance(obj, np.integer):
        return True
    if isinstance(obj, (bool, int)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    return True


def _p0a_seed(*parts: Any) -> int:
    payload = P0A_SEED_PREFIX + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def _rel_err(value: float, reference: float) -> float:
    return float(abs(float(value) - float(reference)) / max(abs(float(reference)), 1e-15))


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if abs(float(den)) > 1e-15 else 0.0

def _analytic_count_moments(eta: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
    """Standard Poisson-lognormal moments per design doc section 2.

    Frozen protocol JSON's count_var string carries an extra exp(v) factor
    (2*v in the exponent); design doc decomposition fixes E[Y]^2*(exp(v)-1),
    i.e. dt^2*exp(2*(b+c^T m)+v)*(exp(v)-1). Implementation follows the
    design formula; discrepancy is disclosed in the P0-A results note.
    """
    eta_a = np.asarray(eta, dtype=np.float64)
    v_a = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    log_mean = eta_a + 0.5 * v_a
    mean = DT * np.exp(np.clip(log_mean, -745.0, 700.0))
    em1 = np.expm1(v_a)
    pos = em1 > 0.0
    log_em1 = np.where(pos, np.log(np.where(pos, em1, 1.0)), 0.0)
    log_ln_var = 2.0 * math.log(DT) + 2.0 * log_mean + log_em1
    ln_var = np.where(pos, np.exp(np.clip(log_ln_var, -745.0, 700.0)), 0.0)
    return mean, mean + ln_var


def _projection_cov(C: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.einsum("mi,ij,mj->m", C, P, C)


def _projection_cov_one(c: np.ndarray, P: np.ndarray) -> float:
    return float(c @ P @ c)


def _chol_psd(P: np.ndarray) -> np.ndarray:
    P = m6._sym(np.asarray(P, dtype=np.float64))
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(m6._sym_floor(P, 1e-12))


def _array_sha(params: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in ("A", "Q", "mu0", "V0", "C_pool", "b_pool", "decoder_a_plugin", "decoder_W_plugin"):
        arr = np.asarray(params[key], dtype=np.float64)
        h.update(key.encode("utf-8"))
        h.update(b"|")
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(b"|")
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def _gh_tensor() -> tuple[np.ndarray, np.ndarray]:
    x, w = roots_hermite(GH_ORDER)
    nodes = np.sqrt(2.0) * np.asarray(x, dtype=np.float64)
    weights = np.asarray(w, dtype=np.float64) / math.sqrt(math.pi)
    grids = np.meshgrid(*([nodes] * K_LAT), indexing="ij")
    points = np.stack([g.reshape(-1) for g in grids], axis=1)
    wgrids = np.meshgrid(*([weights] * K_LAT), indexing="ij")
    omega = np.ones(GH_N_NODES, dtype=np.float64)
    for g in wgrids:
        omega *= g.reshape(-1)
    omega /= omega.sum()
    return points, omega


def verify_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.is_file(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode("utf-8"))
    design_path = contract.ROOT / DESIGN_DOC
    _require(design_path.is_file(), f"design doc missing: {DESIGN_DOC}")
    design_sha = _sha_file(design_path)

    refs = proto.get("references", {})
    ref_mismatches = []
    if not isinstance(refs, dict) or not refs:
        ref_mismatches.append({"path": None, "reason": "references missing/empty"})
    else:
        for rel in sorted(refs):
            ref_path = contract.ROOT / rel
            expected = str(refs[rel])
            if not ref_path.is_file():
                ref_mismatches.append(
                    {"path": rel, "expected": expected, "actual": None, "exists": False}
                )
            else:
                actual = _sha_file(ref_path)
                if actual != expected:
                    ref_mismatches.append(
                        {"path": rel, "expected": expected, "actual": actual, "exists": True}
                    )

    geom = proto.get("geometry", {})
    model = proto.get("model", {})
    audit = proto.get("audit", {})
    indep = proto.get("independence", {})
    animals = proto.get("animals", {})
    p1_cells = model.get("p1_cells", {})
    expected_gates = {"G-PROTO", "G-DATA", "G-REPRO", "G-CAUSAL", "G-NLB", "G-FIN"}
    mc_conv = audit.get("mc_convergence", {})
    mc_seed = audit.get("mc_seed_variability", {})
    tail = audit.get("tail", {})
    freegen = audit.get("stationary_free_generation", {})
    integ = audit.get("decoder_integration", {})
    formulas = audit.get("projection_formulas", {})
    gates_proto = proto.get("gates", {})

    checks = {
        "protocol_sha_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": proto.get("schema") == PROTOCOL_SCHEMA,
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
        "design_doc_path_ok": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha_ok": proto.get("design_doc_sha256") == design_sha,
        "references_ok": bool(len(ref_mismatches) == 0),
        "animals_order_ok": tuple(proto.get("animals_order", [])) == ANIMALS,
        "animals_fields_ok": bool(
            set(animals) == set(ANIMALS)
            and all(
                animals[a].get("subject") == a
                and animals[a].get("window_s_half_open") == EXPECTED_WINDOWS[a]
                and animals[a].get("counts_shape") == [TOTAL_BINS, 40]
                and tuple(animals[a].get("probe_indices", [])) == PROBES
                and tuple(animals[a].get("pool_indices", [])) == POOL
                and len(animals[a].get("all_m3_windows_s_half_open", [])) == 3
                and bool(animals[a].get("eid"))
                and bool(animals[a].get("pid"))
                and bool(animals[a].get("lab"))
                for a in ANIMALS
            )
        ),
        "independence_ok": bool(
            indep.get("overlap_with_7_panel") == []
            and indep.get("same_public_release_as_7_panel") is True
            and indep.get("same_animals_as_p1_external_mouse_replication") is True
            and indep.get("independent_cohort_replication_claim") is False
            and indep.get("m3_assay_score_reuse") is False
            and indep.get("p2_obs_scaling_archive_rescored") is False
            and indep.get("new_laboratory_or_external_cohort_claim") is False
            and indep.get("source_side_isolation_partition_claim") is False
            and tuple(indep.get("seven_panel_animals", [])) == PANEL_7
            and "H(p*,q)=H(p*)+D_KL(p*||q)" in str(indep.get("p2_erratum_v2_boundary", ""))
        ),
        "geometry_ok": bool(
            int(geom.get("bin_ms", -1)) == BIN_MS
            and float(geom.get("dt", -1)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("total_bins", -1)) == TOTAL_BINS
            and int(geom.get("horizon_bins", -1)) == HORIZON
            and int(geom.get("h1s_bins", -1)) == H1S
            and int(geom.get("h2s_bins", -1)) == H2S
            and int(geom.get("n_origins", -1)) == N_ORIGINS
            and int(geom.get("origin_step_bins", -1)) == 4
            and tuple(geom.get("origins_r0", [])) == ORIGINS
            and int(geom.get("n_grid", -1)) == N_GRID
            and int(geom.get("mc_draws", -1)) == MC_DRAWS
            and int(geom.get("mc_seed_base", -1)) == MC_SEED_BASE
            and int(geom.get("mc_seed_stride", -1)) == MC_SEED_STRIDE
            and float(geom.get("decoder_ridge", -1)) == DECODER_RIDGE
            and int(geom.get("k_lat", -1)) == K_LAT
            and float(geom.get("eta_clip", -1)) == ETA_CLIP
            and geom.get("em_config") == EMCFG
            and tuple(geom.get("probes", [])) == PROBES
            and tuple(geom.get("pool", [])) == POOL
        ),
        "model_ok": bool(
            model.get("kind") == "poisson_plds"
            and model.get("source") == "p1_external_mouse_replication full-pool fit"
            and model.get("seed_prefix") == P1_SEED_PREFIX
            and "('fit','full',animal)" in str(model.get("seed_rule", ""))
            and int(model.get("decoder_fit_window_bins", -1)) == FIT_BINS
            and int(model.get("filter_steps", -1)) == max(ORIGINS)
            and float(model.get("repro_tol", -1)) == REPRO_TOL
            and tuple(model.get("repro_check_fields", [])) == (
                "seed", "em_iterations", "converged", "fit_loglik_laplace",
                "spectral_radius_A", "risk1_mean", "risk2_mean", "entropy1_mean",
            )
        ),
        "p1_cells_ok": bool(
            set(p1_cells) == set(ANIMALS)
            and all(
                p1_cells[a].get("cell_path")
                == f"results/magi_hg/p1_external_mouse_replication_cells/{a}_external_mouse_replication_cell.json"
                and p1_cells[a].get("decoder_available_in_archive") is False
                and isinstance(p1_cells[a].get("counts_sha256"), str)
                and len(p1_cells[a].get("counts_sha256", "")) == 64
                and set(p1_cells[a].get("model_full", {}))
                >= {"seed", "em_iterations", "converged", "fit_loglik_laplace", "spectral_radius_A"}
                and set(p1_cells[a].get("risk_full", {}))
                >= {"risk1_mean", "risk2_mean", "entropy1_mean"}
                for a in ANIMALS
            )
        ),
        "audit_mc_conv_ok": bool(
            int(mc_conv.get("reps", -1)) == MC_CONV_REPS
            and tuple(mc_conv.get("s_grid", [])) == MC_CONV_S
            and mc_conv.get("nested_prefix") is True
            and P0A_SEED_PREFIX in str(mc_conv.get("seed_rule", ""))
            and "mc_conv|animal|rep|origin_index" in str(mc_conv.get("seed_rule", ""))
        ),
        "audit_mc_seed_ok": bool(
            int(mc_seed.get("reps", -1)) == MC_SEED_REPS
            and int(mc_seed.get("s", -1)) == MC_SEED_S
            and P0A_SEED_PREFIX in str(mc_seed.get("seed_rule", ""))
            and "mc_seed|animal|rep|origin_index" in str(mc_seed.get("seed_rule", ""))
        ),
        "audit_tail_ok": bool(
            int(tail.get("reference_draws", -1)) == TAIL_DRAWS
            and tuple(tail.get("thresholds", [])) == TAIL_THRESHOLDS
            and int(tail.get("grid_pmf", {}).get("mc_draws", -1)) == MC_DRAWS
            and int(tail.get("grid_pmf", {}).get("n_grid", -1)) == N_GRID
            and "mc_tail|animal|origin_index" in str(tail.get("reference_seed_rule", ""))
        ),
        "audit_freegen_ok": bool(
            int(freegen.get("mc_draws", -1)) == FREEGEN_DRAWS
            and str(freegen.get("init", "")) == "mu0=0, V0=P_inf"
            and "mc_freegen|animal|probe_ordinal" in str(freegen.get("seed_rule", ""))
        ),
        "audit_decoder_integration_ok": bool(
            int(integ.get("order", -1)) == GH_ORDER
            and int(integ.get("n_nodes", -1)) == GH_N_NODES
            and float(integ.get("ridge", -1)) == INTEG_RIDGE
            and int(integ.get("maxiter", -1)) == INTEG_MAXITER
            and integ.get("optimizer") == "L-BFGS-B"
            and integ.get("require_converged") is True
            and float(integ.get("objective_improvement_tol", -1)) == OBJ_TOL
            and "fit_probe_decoders" in str(integ.get("init", ""))
        ),
        "audit_formulas_ok": bool(
            set(formulas) >= {
                "state_mean", "state_cov", "Q_h_recursion", "count_mean",
                "count_var", "pooled_moments", "stationary_cov",
            }
        ),
        "gates_ok": bool(set(gates_proto) == expected_gates),
        "metrics_ok": bool(
            all(k in proto.get("metrics", {}) for k in ("per_probe", "per_probe_horizon", "raw_archive"))
        ),
    }
    info = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "checks": checks,
        "references_mismatch_count": len(ref_mismatches),
        "reference_mismatches": ref_mismatches,
        "pass": bool(all(checks.values())),
    }
    return proto, info


def _archive_p1_cell(proto: dict, animal: str) -> tuple[Path, dict]:
    rel = proto["model"]["p1_cells"][animal]["cell_path"]
    path = contract.ROOT / rel
    _require(path.is_file(), f"archived P1 cell missing: {rel}")
    return path, json.loads(path.read_text())


def _load_air(animal: str, proto: dict) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    p1_proto, p1_info = p1.load_protocol()
    _require(p1_info.get("pass"), f"P1 protocol checks failed: {p1_info}")
    loaded = p1.load_animal_counts(p1_proto, animal)
    arch_path, arch_cell = _archive_p1_cell(proto, animal)
    archive = proto["model"]["p1_cells"][animal]
    source = loaded["source"]
    gdata_checks = loaded["gdata_checks"]
    source_checks = {
        "counts_sha256_archive": source.get("counts_sha256") == arch_cell["source"].get("counts_sha256"),
        "counts_sha256_protocol": source.get("counts_sha256") == archive.get("counts_sha256"),
        "counts_shape_archive": list(source.get("counts_shape", [])) == list(arch_cell["source"].get("counts_shape", [])),
        "counts_shape_protocol": list(source.get("counts_shape", [])) == [TOTAL_BINS, 40],
        "counts_shape_loaded": list(np.asarray(loaded["Y"]).shape) == [TOTAL_BINS, 40],
        "window_archive": source.get("window_s_half_open") == arch_cell["source"].get("window_s_half_open"),
        "window_protocol": source.get("window_s_half_open") == EXPECTED_WINDOWS[animal],
        "probes_archive": list(source.get("probe_indices", [])) == list(arch_cell["source"].get("probe_indices", [])),
        "probes_protocol": tuple(source.get("probe_indices", [])) == PROBES,
        "pool_archive": list(source.get("pool_indices", [])) == list(arch_cell["source"].get("pool_indices", [])),
        "pool_protocol": tuple(source.get("pool_indices", [])) == POOL,
    }
    gdata_pass = bool(
        all(bool(v) for v in gdata_checks.values()) and all(source_checks.values())
    )
    return {
        "p1_proto_info": p1_info,
        "loaded": loaded,
        "arch_path": arch_path,
        "arch_cell": arch_cell,
        "archive": archive,
        "source_checks": source_checks,
        "gdata_pass": gdata_pass,
    }


def _fit_summary_with_timing(full_fit: dict, full_seed: int, fit_seconds: float) -> dict:
    summary = p1._fit_summary(full_fit)
    return {
        "seed": int(full_seed),
        **summary,
        "fit_seconds": float(fit_seconds),
    }


def _risk_repro_summary(full_risk: dict, archived_risk: dict) -> tuple[dict, dict]:
    rec = {
        "risk1_mean": float(full_risk["risk1_mean"]),
        "risk2_mean": float(full_risk["risk2_mean"]),
        "entropy1_mean": float(full_risk["entropy1_mean"]),
        "nll_finite": bool(full_risk["nll_finite"]),
        "entropy_finite": bool(full_risk["entropy_finite"]),
    }
    archived = {k: float(archived_risk[k]) for k in ("risk1_mean", "risk2_mean", "entropy1_mean")}
    diffs = {
        k: abs(rec[k] - archived[k]) for k in ("risk1_mean", "risk2_mean", "entropy1_mean")
    }
    return rec, {"archived": archived, "abs_diffs": diffs, "max_abs_diff": max(diffs.values())}


def _stationary_freegen(
    params: dict[str, np.ndarray],
    C: np.ndarray,
    b: np.ndarray,
    P_inf: np.ndarray,
    hist_full: np.ndarray,
    animal: str,
) -> list[dict]:
    out = []
    L_inf = _chol_psd(P_inf)
    eval_obs = hist_full[FIT_BINS:]
    for ui, probe in enumerate(PROBES):
        c = C[ui]
        v_inf = float(c @ P_inf @ c)
        eta_base = float(b[ui])
        mean_an_a, var_an_a = _analytic_count_moments(eta_base, v_inf)
        mean_an = float(mean_an_a)
        var_an = float(var_an_a)
        fano_an = _safe_div(var_an, mean_an)
        ln_exact = float((mean_an ** 2) * math.expm1(v_inf))
        ln_lin = float((mean_an ** 2) * v_inf)
        seed = _p0a_seed("mc_freegen", animal, ui)
        rng = m6._make_rng(seed)
        z = rng.standard_normal((FREEGEN_DRAWS, K_LAT)) @ L_inf.T
        lam = DT * m6._safe_exp(eta_base + z @ c)
        mean_mc = float(np.mean(lam))
        var_mc = float(np.mean(lam + lam * lam) - mean_mc * mean_mc)
        fano_mc = _safe_div(var_mc, mean_mc)
        obs_eval = np.asarray(eval_obs[:, probe], dtype=np.float64)
        mean_emp = float(np.mean(obs_eval))
        var_emp = float(np.var(obs_eval, ddof=1))
        fano_emp = _safe_div(var_emp, mean_emp)
        out.append(
            {
                "probe": int(probe),
                "ordinal": int(ui),
                "v_inf": v_inf,
                "mc_seed": int(seed),
                "mc_draws": FREEGEN_DRAWS,
                "analytic_mean": mean_an,
                "analytic_var": var_an,
                "analytic_fano": fano_an,
                "mc_mean": mean_mc,
                "mc_var": var_mc,
                "mc_fano": fano_mc,
                "empirical_n_bins": EVAL_BINS,
                "empirical_mean": mean_emp,
                "empirical_var": var_emp,
                "empirical_fano": fano_emp,
                "mc_mean_rel_err": _rel_err(mean_mc, mean_an),
                "mc_var_rel_err": _rel_err(var_mc, var_an),
                "mc_fano_rel_err": _rel_err(fano_mc, fano_an),
                "analytic_mean_rel_err_vs_empirical": _rel_err(mean_an, mean_emp),
                "analytic_var_rel_err_vs_empirical": _rel_err(var_an, var_emp),
                "poisson_fraction": _safe_div(mean_an, var_an),
                "lognormal_fraction": _safe_div(ln_exact, var_an),
                "linearization_rel_diff": _safe_div(abs(ln_exact - ln_lin), ln_exact),
            }
        )
    return out


def _integrated_decoder(
    ms: np.ndarray,
    Ps: np.ndarray,
    hist_full: np.ndarray,
    plugin_a: np.ndarray,
    plugin_W: np.ndarray,
) -> tuple[list[dict], dict]:
    """Fit posterior-integrated Poisson-lognormal decoders on fit window."""
    nodes, omega = _gh_tensor()
    log_omega = np.log(omega)
    log_dt = math.log(DT)
    m_fit = np.asarray(ms[:FIT_BINS], dtype=np.float64)
    P_fit = np.asarray(Ps[:FIT_BINS], dtype=np.float64)
    L_fit = np.stack([_chol_psd(P_fit[t]) for t in range(FIT_BINS)], axis=0)
    results = []
    max_abs_eta = 0.0
    for ui, probe in enumerate(PROBES):
        y = np.asarray(hist_full[:FIT_BINS, probe], dtype=np.float64)
        y_gl = gammaln(y + 1.0)
        a0 = float(plugin_a[ui])
        w0 = np.asarray(plugin_W[ui], dtype=np.float64)
        x0 = np.concatenate(([a0], w0))
        def fun_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal max_abs_eta
            a = float(theta[0])
            w = np.asarray(theta[1:], dtype=np.float64)
            alpha = a + m_fit @ w
            beta = np.einsum("tij,i->tj", L_fit, w)
            eta = alpha[:, None] + beta @ nodes.T
            max_abs_eta = max(max_abs_eta, float(np.max(np.abs(eta))))
            eta_eff = np.clip(eta, -700.0, 700.0)
            lam = DT * np.exp(eta_eff)
            logits = log_omega[None, :] + y[:, None] * (eta_eff + log_dt) - lam
            mx = np.max(logits, axis=1, keepdims=True)
            ex = np.exp(logits - mx)
            ssum = np.sum(ex, axis=1)
            lse = mx[:, 0] + np.log(ssum)
            ll = float(np.sum(lse - y_gl))
            resid = (ex / ssum[:, None]) * (y[:, None] - lam)
            resid = np.where(np.abs(eta) < 700.0, resid, 0.0)
            grad_a = float(np.sum(resid))
            grad_w = (
                m_fit.T @ np.sum(resid, axis=1)
                + np.einsum("tij,tj->i", L_fit, resid @ nodes)
            )
            obj = ll - 0.5 * INTEG_RIDGE * float(w @ w)
            grad = np.concatenate(([grad_a], grad_w - INTEG_RIDGE * w))
            return -obj, -grad

        init_neg, _ = fun_and_grad(x0)
        obj_initial = -float(init_neg)
        ll_initial = obj_initial + 0.5 * INTEG_RIDGE * float(w0 @ w0)
        res = minimize(
            fun_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": INTEG_MAXITER, "ftol": 1e-12, "gtol": 1e-8},
        )
        final_neg, _ = fun_and_grad(np.asarray(res.x, dtype=np.float64))
        obj_final = -float(final_neg)
        a1 = float(res.x[0])
        w1 = np.asarray(res.x[1:], dtype=np.float64)
        ll_final = obj_final + 0.5 * INTEG_RIDGE * float(w1 @ w1)
        converged = bool(
            res.success
            and bool(np.all(np.isfinite(res.x)))
            and math.isfinite(float(res.fun))
        )
        results.append(
            {
                "probe": int(probe),
                "ordinal": int(ui),
                "converged": converged,
                "success": bool(res.success),
                "message": str(res.message),
                "n_iter": int(res.nit),
                "n_fev": int(res.nfev),
                "objective_initial": float(obj_initial),
                "objective_final": float(obj_final),
                "objective_improvement": float(obj_final - obj_initial),
                "loglik_initial": float(ll_initial),
                "loglik_final": float(ll_final),
                "a_plugin": float(a0),
                "w_plugin": [float(v) for v in w0],
                "a_integrated": float(a1),
                "w_integrated": [float(v) for v in w1],
                "delta_a": float(a1 - a0),
                "delta_w_l2": float(np.linalg.norm(w1 - w0)),
                "delta_w_max_abs": float(np.max(np.abs(w1 - w0))),
            }
        )
    summary = {
        "n_probes": len(results),
        "n_converged": int(sum(1 for r in results if r["converged"])),
        "n_failed": int(sum(1 for r in results if not r["converged"])),
        "max_n_iter": int(max(r["n_iter"] for r in results)),
        "min_objective_improvement": float(min(r["objective_improvement"] for r in results)),
        "mean_objective_improvement": float(np.mean([r["objective_improvement"] for r in results])),
        "max_abs_eta_fit": float(max_abs_eta),
    }
    return results, summary



def _compute_origin_draws(
    m_o: np.ndarray,
    P_o: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
    a: np.ndarray,
    seed: int,
    S: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate p2.single_unit_predictive_pmf RNG sequence for all probes.

    Returns lam (H,S,m), eta (H,S,m), P_steps (H,4,4).
    """
    rng = m6._make_rng(seed)
    m_cur = np.asarray(m_o, dtype=np.float64).copy()
    P_cur = m6._sym_floor(np.asarray(P_o, dtype=np.float64), 1e-12)
    d = int(A.shape[0])
    m = int(W.shape[0])
    lam_out = np.empty((horizon, S, m), dtype=np.float64)
    eta_out = np.empty((horizon, S, m), dtype=np.float64)
    P_steps = np.empty((horizon, d, d), dtype=np.float64)
    eta_base = a
    for hi in range(horizon):
        m_cur, P_cur = m6._propagate_gaussian(m_cur, P_cur, A, Q, 1)
        P_steps[hi] = P_cur
        P_sym = m6._sym(P_cur)
        try:
            L = np.linalg.cholesky(P_sym)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(m6._sym_floor(P_cur, 1e-12))
        z = rng.standard_normal((S, d))
        eta = (m_cur @ W.T + eta_base)[None, :] + z @ (W @ L).T
        eta_out[hi] = eta
        lam_out[hi] = DT * m6._safe_exp(eta)
    return lam_out, eta_out, P_steps


def _shared_baseline_moments(
    m_o: np.ndarray,
    P_o: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
    a: np.ndarray,
    oi: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Baseline P1 MC moments/tails and projection variance error.

    Returns mean (H,m), var (H,m), eta_var (H,m), tail (H,m,K).
    """
    seed = MC_SEED_BASE + oi * MC_SEED_STRIDE
    lam, eta, _ = _compute_origin_draws(
        m_o, P_o, A, Q, W, a, seed, MC_DRAWS, HORIZON
    )
    mean = np.mean(lam, axis=1)
    var = np.mean(lam + lam * lam, axis=1) - mean * mean
    eta_var = np.var(eta, axis=1)
    tail = np.empty((HORIZON, len(PROBES), len(TAIL_THRESHOLDS)), dtype=np.float64)
    for ki, k in enumerate(TAIL_THRESHOLDS):
        tail[:, :, ki] = np.mean(gammainc(k, lam), axis=1)
    return mean, var, eta_var, tail, lam



def _shared_grid_pmf_from_lam(lam: np.ndarray) -> np.ndarray:
    """Verify shared baseline draws reproduce p2 mixture pmf exactly."""
    H = lam.shape[0]
    out = []
    for hi in range(H):
        pmf = m6._mixture_pmf(lam[hi][:, None], None, N_GRID, "poisson", MC_DRAWS)
        out.append(pmf[0])
    return np.stack(out, axis=0)


def _convergence_and_seed_audit(
    m_o: np.ndarray,
    P_o: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
    a: np.ndarray,
    analytic_mean: np.ndarray,
    analytic_var: np.ndarray,
    animal: str,
    oi: int,
    conv_mean_sum: np.ndarray,
    conv_mean_max: np.ndarray,
    conv_var_sum: np.ndarray,
    conv_var_max: np.ndarray,
    conv_fano_sum: np.ndarray,
    conv_fano_max: np.ndarray,
    seed_mean_sum: np.ndarray,
    seed_mean_max: np.ndarray,
    seed_var_sum: np.ndarray,
    seed_var_max: np.ndarray,
    seed_fano_sum: np.ndarray,
    seed_fano_max: np.ndarray,
    seed_std_mean_sum: np.ndarray,
    seed_std_var_sum: np.ndarray,
    seed_std_fano_sum: np.ndarray,
) -> None:
    """Accumulate convergence and extra-seed relative errors for one origin."""
    H = HORIZON
    m = len(PROBES)
    s_grid_arr = np.asarray(MC_CONV_S, dtype=np.int64)
    # mc_conv: one S_max draw per rep, prefix sums at requested S.
    for rep in range(MC_CONV_REPS):
        seed = _p0a_seed("mc_conv", animal, rep, oi)
        rng = m6._make_rng(seed)
        m_cur = np.asarray(m_o, dtype=np.float64).copy()
        P_cur = m6._sym_floor(np.asarray(P_o, dtype=np.float64), 1e-12)
        for hi in range(H):
            m_cur, P_cur = m6._propagate_gaussian(m_cur, P_cur, A, Q, 1)
            P_sym = m6._sym(P_cur)
            try:
                L = np.linalg.cholesky(P_sym)
            except np.linalg.LinAlgError:
                L = np.linalg.cholesky(m6._sym_floor(P_cur, 1e-12))
            z = rng.standard_normal((int(s_grid_arr[-1]), K_LAT))
            eta = (m_cur @ W.T + a)[None, :] + z @ (W @ L).T
            lam = DT * m6._safe_exp(eta)
            cs = np.cumsum(lam, axis=0)
            cs2 = np.cumsum(lam * lam, axis=0)
            an_mean = analytic_mean[oi, hi]
            an_var = analytic_var[oi, hi]
            an_fano = an_var / an_mean
            for si, S in enumerate(MC_CONV_S):
                mean_mc = cs[S - 1] / S
                var_mc = mean_mc + cs2[S - 1] / S - mean_mc * mean_mc
                fano_mc = var_mc / mean_mc
                rm = np.abs(mean_mc / an_mean - 1.0)
                rv = np.abs(var_mc / an_var - 1.0)
                rf = np.abs(fano_mc / an_fano - 1.0)
                conv_mean_sum[hi, :, si] += rm
                conv_mean_max[hi, :, si] = np.maximum(conv_mean_max[hi, :, si], rm)
                conv_var_sum[hi, :, si] += rv
                conv_var_max[hi, :, si] = np.maximum(conv_var_max[hi, :, si], rv)
                conv_fano_sum[hi, :, si] += rf
                conv_fano_max[hi, :, si] = np.maximum(conv_fano_max[hi, :, si], rf)
    # extra 4 seeds at S=256.
    rel_means = np.empty((MC_SEED_REPS, H, m), dtype=np.float64)
    rel_vars = np.empty((MC_SEED_REPS, H, m), dtype=np.float64)
    rel_fanos = np.empty((MC_SEED_REPS, H, m), dtype=np.float64)
    for rep in range(MC_SEED_REPS):
        seed = _p0a_seed("mc_seed", animal, rep, oi)
        lam, _, _ = _compute_origin_draws(
            m_o, P_o, A, Q, W, a, seed, MC_SEED_S, H
        )
        mean_mc = np.mean(lam, axis=1)
        var_mc = np.mean(lam + lam * lam, axis=1) - mean_mc * mean_mc
        fano_mc = var_mc / mean_mc
        an_mean = analytic_mean[oi]
        an_var = analytic_var[oi]
        an_fano = an_var / an_mean
        rm = np.abs(mean_mc / an_mean - 1.0)
        rv = np.abs(var_mc / an_var - 1.0)
        rf = np.abs(fano_mc / an_fano - 1.0)
        rel_means[rep] = rm
        rel_vars[rep] = rv
        rel_fanos[rep] = rf
        seed_mean_sum += rm
        seed_mean_max[...] = np.maximum(seed_mean_max, rm)
        seed_var_max[...] = np.maximum(seed_var_max, rv)
        seed_fano_max[...] = np.maximum(seed_fano_max, rf)
    # seed variability across reps per origin (std over reps), averaged over origins.
    seed_std_mean_sum += np.std(rel_means, axis=0, ddof=1)
    seed_std_var_sum += np.std(rel_vars, axis=0, ddof=1)
    seed_std_fano_sum += np.std(rel_fanos, axis=0, ddof=1)


def _tail_reference(
    m_o: np.ndarray,
    P_o: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
    a: np.ndarray,
    animal: str,
    oi: int,
) -> np.ndarray:
    seed = _p0a_seed("mc_tail", animal, oi)
    lam, _, _ = _compute_origin_draws(
        m_o, P_o, A, Q, W, a, seed, TAIL_DRAWS, HORIZON
    )
    tail = np.empty((HORIZON, len(PROBES), len(TAIL_THRESHOLDS)), dtype=np.float64)
    for ki, k in enumerate(TAIL_THRESHOLDS):
        tail[:, :, ki] = np.mean(gammainc(k, lam), axis=1)
    return tail


def run_animal_cell(animal: str) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    t_all = time.time()
    proto, proto_info = verify_protocol()
    _require(proto_info["pass"], f"G-PROTO failed: {proto_info['checks']}")
    data = _load_air(animal, proto)
    loaded = data["loaded"]
    arch_cell = data["arch_cell"]
    archive = data["archive"]
    Y = loaded["Y"]
    hist_full = Y.astype(np.float64)
    Yfit = hist_full[:FIT_BINS]
    Yev = hist_full[FIT_BINS:]

    # Frozen P1 full-pool fit and score (G-REPRO).
    t0 = time.time()
    full_seed = p1._seed_stream("fit", "full", animal)
    full_fit = p1._refit(Yfit, POOL, full_seed)
    full_score = p1._score_subset(Y, POOL, full_fit)
    full_fit_summary = _fit_summary_with_timing(full_fit, full_seed, time.time() - t0)
    full_risk = p1._risk_summary(full_score)
    fit_seconds = float(full_fit_summary["fit_seconds"])
    archived_model = arch_cell["model_full"]
    archived_risk = arch_cell["risk"]["full"]
    rec_risk, repro_risk = _risk_repro_summary(full_risk, archived_risk)
    repro_checks = {
        "seed": full_fit_summary["seed"] == int(archived_model["seed"]),
        "em_iterations": full_fit_summary["em_iterations"] == int(archived_model["em_iterations"]),
        "converged": bool(full_fit_summary["converged"]) is bool(archived_model["converged"]),
        "fit_loglik_laplace": abs(float(full_fit_summary["fit_loglik_laplace"]) - float(archived_model["fit_loglik_laplace"])) <= REPRO_TOL,
        "spectral_radius_A": abs(float(full_fit_summary["spectral_radius_A"]) - float(archived_model["spectral_radius_A"])) <= REPRO_TOL,
        "risk1_mean": abs(rec_risk["risk1_mean"] - float(archived_risk["risk1_mean"])) <= REPRO_TOL,
        "risk2_mean": abs(rec_risk["risk2_mean"] - float(archived_risk["risk2_mean"])) <= REPRO_TOL,
        "entropy1_mean": abs(rec_risk["entropy1_mean"] - float(archived_risk["entropy1_mean"])) <= REPRO_TOL,
    }
    repro_max_diff = max(
        abs(float(full_fit_summary["fit_loglik_laplace"]) - float(archived_model["fit_loglik_laplace"])),
        abs(float(full_fit_summary["spectral_radius_A"]) - float(archived_model["spectral_radius_A"])),
        repro_risk["max_abs_diff"],
    )
    g_repro = bool(all(repro_checks.values()))
    _require(
        g_repro,
        f"G-REPRO failed for {animal}: checks={repro_checks} max_diff={repro_max_diff}",
    )

    params = full_fit["params"]
    A = np.asarray(params["A"], dtype=np.float64)
    Q_raw = np.asarray(params["Q"], dtype=np.float64)
    Q_calc = m6._sym_floor(Q_raw, 1e-12)
    mu0 = np.asarray(params["mu0"], dtype=np.float64)
    V0 = np.asarray(params["V0"], dtype=np.float64)
    C_pool = np.asarray(params["C"], dtype=np.float64)
    b_pool = np.asarray(params["b"], dtype=np.float64)
    ms = np.asarray(full_score["ms"], dtype=np.float64)
    Ps = np.asarray(full_score["Ps"], dtype=np.float64)
    _require(ms.shape[1] == K_LAT and Ps.shape[1:] == (K_LAT, K_LAT), "filter dims mismatch")
    plugin_dec = po.fit_probe_decoders(ms[:FIT_BINS], hist_full[:FIT_BINS], list(PROBES), DT)
    plugin_a = np.asarray(plugin_dec["a"], dtype=np.float64)
    plugin_W = np.asarray(plugin_dec["W"], dtype=np.float64)
    full_dec_a = np.asarray(full_score["decoder"]["a"], dtype=np.float64)
    full_dec_W = np.asarray(full_score["decoder"]["W"], dtype=np.float64)
    decoder_plugin_match = float(
        max(np.max(np.abs(plugin_a - full_dec_a)), np.max(np.abs(plugin_W - full_dec_W)))
    )
    params_aug = dict(params)
    params_aug["C"] = plugin_W
    params_aug["b"] = plugin_a

    # Lyapunov stationary covariance and projection quantities.
    P_inf = m6._sym(solve_discrete_lyapunov(A, Q_calc))
    lyap_abs = P_inf - A @ P_inf @ A.T - Q_calc
    lyap_res_abs = float(np.max(np.abs(lyap_abs)))
    lyap_res_rel = float(
        lyap_res_abs / max(float(np.max(np.abs(P_inf))), float(np.max(np.abs(Q_calc))), 1e-15)
    )
    Q_min_eig_raw = float(np.min(np.linalg.eigvalsh(m6._sym(Q_raw))))
    P_inf_min_eig = float(np.min(np.linalg.eigvalsh(P_inf)))
    cPinf_c = _projection_cov(plugin_W, P_inf)
    cQc = _projection_cov(plugin_W, Q_calc)

    # Analytic per-origin / per-horizon propagation and grid baseline.
    n_o = len(ORIGINS)
    m = len(PROBES)
    analytic_mean = np.empty((n_o, HORIZON, m), dtype=np.float64)
    analytic_var = np.empty((n_o, HORIZON, m), dtype=np.float64)
    cPc = np.empty((n_o, HORIZON, m), dtype=np.float64)
    post_proj = np.empty((n_o, HORIZON, m), dtype=np.float64)
    qh_proj = np.empty((n_o, HORIZON, m), dtype=np.float64)
    cov_res_abs = np.empty((n_o, HORIZON, m), dtype=np.float64)
    cov_res_rel = np.empty((n_o, HORIZON, m), dtype=np.float64)
    c_h = np.empty(HORIZON, dtype=np.float64)
    P_h_stack = np.empty((HORIZON, K_LAT, K_LAT), dtype=np.float64)
    post_h_stack = np.empty((HORIZON, K_LAT, K_LAT), dtype=np.float64)
    Q_h_stack = np.empty((HORIZON, K_LAT, K_LAT), dtype=np.float64)
    for orig_r0_index, r0 in enumerate(ORIGINS):
        m_o = ms[r0 - 1]
        P_o = m6._sym(Ps[r0 - 1])
        m_pred = m_o.copy()
        P_full = P_o.copy()
        P_post = P_o.copy()
        Q_h = np.zeros((K_LAT, K_LAT), dtype=np.float64)
        for hi in range(HORIZON):
            m_pred = A @ m_pred
            P_full = m6._sym(A @ P_full @ A.T + Q_calc)
            P_post = m6._sym(A @ P_post @ A.T)
            Q_h = m6._sym(A @ Q_h @ A.T + Q_calc)
            if orig_r0_index == 0:
                P_h_stack[hi] = P_full
                post_h_stack[hi] = P_post
                Q_h_stack[hi] = Q_h
            v_proj = _projection_cov(plugin_W, P_full)
            post_v = _projection_cov(plugin_W, P_post)
            q_v = _projection_cov(plugin_W, Q_h)
            cPc[orig_r0_index, hi] = v_proj
            post_proj[orig_r0_index, hi] = post_v
            qh_proj[orig_r0_index, hi] = q_v
            res = np.abs(v_proj - post_v - q_v)
            cov_res_abs[orig_r0_index, hi] = res
            denom = np.maximum(np.maximum(np.abs(v_proj), np.abs(post_v) + np.abs(q_v)), 1e-15)
            cov_res_rel[orig_r0_index, hi] = res / denom
            eta_i = plugin_a + plugin_W @ m_pred
            mean_i, var_i = _analytic_count_moments(eta_i, v_proj)
            analytic_mean[orig_r0_index, hi] = mean_i
            analytic_var[orig_r0_index, hi] = var_i
    # cPc per h is by origin; mean/min/max and q_h means arrive later.
    q_finite_mean = np.mean(qh_proj, axis=0)  # (H,m) but Q_h origin-independent

    # MC convergence / seed accumulators.
    conv_mean_sum = np.zeros((HORIZON, m, len(MC_CONV_S)), dtype=np.float64)
    conv_mean_max = np.zeros((HORIZON, m, len(MC_CONV_S)), dtype=np.float64)
    conv_var_sum = np.zeros((HORIZON, m, len(MC_CONV_S)), dtype=np.float64)
    conv_var_max = np.zeros((HORIZON, m, len(MC_CONV_S)), dtype=np.float64)
    conv_fano_sum = np.zeros((HORIZON, m, len(MC_CONV_S)), dtype=np.float64)
    conv_fano_max = np.zeros((HORIZON, m, len(MC_CONV_S)), dtype=np.float64)
    seed_mean_sum = np.zeros((HORIZON, m), dtype=np.float64)
    seed_mean_max = np.zeros((HORIZON, m), dtype=np.float64)
    seed_var_sum = np.zeros((HORIZON, m), dtype=np.float64)
    seed_var_max = np.zeros((HORIZON, m), dtype=np.float64)
    seed_fano_sum = np.zeros((HORIZON, m), dtype=np.float64)
    seed_fano_max = np.zeros((HORIZON, m), dtype=np.float64)
    seed_std_mean_sum = np.zeros((HORIZON, m), dtype=np.float64)
    seed_std_var_sum = np.zeros((HORIZON, m), dtype=np.float64)
    seed_std_fano_sum = np.zeros((HORIZON, m), dtype=np.float64)

    # Baseline MC conditional moments / eta variance / tail probabilities.
    base_mean = np.empty((n_o, HORIZON, m), dtype=np.float64)
    base_var = np.empty((n_o, HORIZON, m), dtype=np.float64)
    base_eta_var = np.empty((n_o, HORIZON, m), dtype=np.float64)
    base_tail = np.empty((n_o, HORIZON, m, len(TAIL_THRESHOLDS)), dtype=np.float64)
    shared_grid_tail = np.empty((n_o, HORIZON, m, len(TAIL_THRESHOLDS)), dtype=np.float64)
    tail_mass_200 = np.empty((n_o, HORIZON, m), dtype=np.float64)
    base_pmf_match_max = 0.0
    base_pmf_row_sum_max = 0.0
    for oi, r0 in enumerate(ORIGINS):
        m_o = ms[r0 - 1]
        P_o = m6._sym_floor(Ps[r0 - 1], 1e-12)
        bm, bv, bev, bt, lam_shared = _shared_baseline_moments(
            m_o, P_o, A, Q_calc, plugin_W, plugin_a, oi
        )
        base_mean[oi] = bm
        base_var[oi] = bv
        base_eta_var[oi] = bev
        base_tail[oi] = bt
        # Verify shared lam reproduces p2 pmf and collect grid tails.
        for ui in range(m):
            pmf_p2 = p2.single_unit_predictive_pmf(
                params_aug, ui, ms[r0 - 1], Ps[r0 - 1], DT, HORIZON, N_GRID,
                MC_SEED_BASE + oi * MC_SEED_STRIDE, MC_DRAWS,
            )
            pmf_shared = _shared_grid_pmf_from_lam(lam_shared[:, :, ui])
            base_pmf_match_max = max(
                base_pmf_match_max, float(np.max(np.abs(pmf_p2 - pmf_shared)))
            )
            base_pmf_row_sum_max = max(
                base_pmf_row_sum_max, float(np.max(np.abs(pmf_p2.sum(axis=1) - 1.0)))
            )
            for hi in range(HORIZON):
                row = pmf_p2[hi]
                p200 = float(row[N_GRID])
                tail_mass_200[oi, hi, ui] = p200
                for ki, k in enumerate(TAIL_THRESHOLDS):
                    if k == N_GRID:
                        shared_grid_tail[oi, hi, ui, ki] = p200
                    else:
                        shared_grid_tail[oi, hi, ui, ki] = float(np.sum(row[k:]))
        # mc convergence/seed and tail reference.
        _convergence_and_seed_audit(
            m_o, m6._sym_floor(Ps[r0 - 1], 1e-12), A, Q_calc, plugin_W, plugin_a,
            analytic_mean, analytic_var, animal, oi,
            conv_mean_sum, conv_mean_max, conv_var_sum, conv_var_max,
            conv_fano_sum, conv_fano_max, seed_mean_sum, seed_mean_max,
            seed_var_sum, seed_var_max, seed_fano_sum, seed_fano_max,
            seed_std_mean_sum, seed_std_var_sum, seed_std_fano_sum,
        )
    # Tail references (S=8192) per origin.
    tail_ref_sum = np.zeros((HORIZON, m, len(TAIL_THRESHOLDS)), dtype=np.float64)
    for oi, r0 in enumerate(ORIGINS):
        ref_tail = _tail_reference(
            ms[r0 - 1], m6._sym_floor(Ps[r0 - 1], 1e-12), A, Q_calc,
            plugin_W, plugin_a, animal, oi,
        )
        tail_ref_sum += ref_tail

    # Empirical future observations.
    obs_future = np.stack(
        [hist_full[int(r0):int(r0) + HORIZON, list(PROBES)] for r0 in ORIGINS],
        axis=0,
    )  # (O,H,m)
    # Stationary free generation.
    stationary_rows = _stationary_freegen(
        params, plugin_W, plugin_a, P_inf, hist_full, animal
    )

    # Integrated decoder fit on fit window; then analytic moments/restats.
    integrated_rows, integrated_summary = _integrated_decoder(
        ms, Ps, hist_full, plugin_a, plugin_W
    )
    integrated_num_pass = bool(
        integrated_summary["n_failed"] == 0
        and all(
            r["converged"] and r["objective_improvement"] >= -OBJ_TOL
            for r in integrated_rows
        )
    )

    # Per probe/h audit table.
    probes_payload = {}
    for ui, probe in enumerate(PROBES):
        a_i = float(plugin_a[ui])
        w_i = plugin_W[ui]
        c_i_pinf = float(cPinf_c[ui])
        c_i_q = float(cQc[ui])
        int_row = integrated_rows[ui]
        a_int = float(int_row["a_integrated"])
        w_int = np.asarray(int_row["w_integrated"], dtype=np.float64)
        by_h = {}
        for hi in range(HORIZON):
            h = hi + 1
            obs_h = obs_future[:, hi, ui]
            v_an = analytic_mean[:, hi, ui]
            var_an = analytic_var[:, hi, ui]
            mc_mean_h = base_mean[:, hi, ui]
            mc_var_h = base_var[:, hi, ui]
            rel_mc_mean = np.abs(mc_mean_h / v_an - 1.0)
            rel_mc_var = np.abs(mc_var_h / var_an - 1.0)
            fano_mc_o = mc_var_h / mc_mean_h
            fano_an_o = var_an / v_an
            rel_mc_fano = np.abs(fano_mc_o / fano_an_o - 1.0)
            pooled_var_an = float(np.mean(var_an) + np.var(v_an, ddof=1))
            pooled_mean_an = float(np.mean(v_an))
            pooled_fano_an = _safe_div(pooled_var_an, pooled_mean_an)
            pooled_var_mc = float(np.mean(mc_var_h) + np.var(mc_mean_h, ddof=1))
            pooled_mean_mc = float(np.mean(mc_mean_h))
            pooled_fano_mc = _safe_div(pooled_var_mc, pooled_mean_mc)
            emp_mean = float(np.mean(obs_h))
            emp_var = float(np.var(obs_h, ddof=1))
            emp_fano = _safe_div(emp_var, emp_mean)
            std_resid_sq = float(np.mean((obs_h - v_an) ** 2 / var_an))
            # Projection variances for this probe/h.
            cPc_h = cPc[:, hi, ui]
            post_h = post_proj[:, hi, ui]
            qh_h = qh_proj[:, hi, ui]
            qh_mean = float(np.mean(qh_h))
            # Variance components use v_{o,h,i} = cPc.
            ln_exact_o = (v_an ** 2) * np.expm1(cPc[:, hi, ui])
            ln_lin_o = (v_an ** 2) * cPc[:, hi, ui]
            # Fano / variance components aggregate (mean over origins).
            poisson_fraction = float(np.mean(v_an / var_an))
            lognormal_fraction = float(np.mean(ln_exact_o / var_an))
            lin_rel_diff_o = np.abs(ln_exact_o - ln_lin_o) / np.maximum(ln_exact_o, 1e-15)
            # MC convergence arrays.
            conv_sum_mean = conv_mean_sum[hi, ui] / (n_o * MC_CONV_REPS)
            conv_mean_max_v = conv_mean_max[hi, ui]
            conv_sum_var = conv_var_sum[hi, ui] / (n_o * MC_CONV_REPS)
            conv_var_max_v = conv_var_max[hi, ui]
            conv_sum_fano = conv_fano_sum[hi, ui] / (n_o * MC_CONV_REPS)
            conv_fano_max_v = conv_fano_max[hi, ui]
            seed_m_mean = seed_mean_sum[hi, ui] / (n_o * MC_SEED_REPS)
            seed_m_max = float(seed_mean_max[hi, ui])
            seed_v_mean = seed_var_sum[hi, ui] / (n_o * MC_SEED_REPS)
            seed_v_max = float(seed_var_max[hi, ui])
            seed_f_mean = seed_fano_sum[hi, ui] / (n_o * MC_SEED_REPS)
            seed_f_max = float(seed_fano_max[hi, ui])
            # Tail aggregates over origins.
            base_tail_mean = np.mean(base_tail[:, hi, ui, :], axis=0)
            grid_tail_mean = np.mean(shared_grid_tail[:, hi, ui, :], axis=0)
            ref_tail_mean = tail_ref_sum[hi, ui, :] / n_o
            emp_tail = np.array([
                float(np.mean(obs_h >= k)) for k in TAIL_THRESHOLDS
            ])
            base_vs_ref_abs = np.abs(base_tail_mean - ref_tail_mean)
            base_vs_ref_rel = np.array([
                _rel_err(base_tail_mean[k], ref_tail_mean[k])
                for k in range(len(TAIL_THRESHOLDS))
            ])
            grid_vs_ref_abs = np.abs(grid_tail_mean - ref_tail_mean)
            grid_vs_ref_rel = np.array([
                _rel_err(grid_tail_mean[k], ref_tail_mean[k])
                for k in range(len(TAIL_THRESHOLDS))
            ])
            # Integrated analytic moments and residual comparison.
            # Compute integrated moments over origins for this probe/h.
            int_means = np.empty(n_o, dtype=np.float64)
            int_vars = np.empty(n_o, dtype=np.float64)
            for oi, r0 in enumerate(ORIGINS):
                m_o = ms[r0 - 1]
                P_o = m6._sym(Ps[r0 - 1])
                m_pred = m_o.copy()
                P_pred = P_o.copy()
                for _ in range(h):
                    m_pred = A @ m_pred
                    P_pred = m6._sym(A @ P_pred @ A.T + Q_calc)
                v_int = float(w_int @ P_pred @ w_int)
                eta_int = a_int + float(w_int @ m_pred)
                mean_int_a, var_int_a = _analytic_count_moments(eta_int, v_int)
                mean_int = float(mean_int_a)
                int_means[oi] = mean_int
                int_vars[oi] = float(var_int_a)
            int_pooled_mean = float(np.mean(int_means))
            int_pooled_var = float(np.mean(int_vars) + np.var(int_means, ddof=1))
            int_pooled_fano = _safe_div(int_pooled_var, int_pooled_mean)
            int_std_resid_sq = float(np.mean((obs_h - int_means) ** 2 / int_vars))
            # For integrated decoder record also this horizon's deltas.
            by_h[str(h)] = {
                "horizon": int(h),
                "cPc_mean": float(np.mean(cPc_h)),
                "cPc_min": float(np.min(cPc_h)),
                "cPc_max": float(np.max(cPc_h)),
                "cPc_by_origin": [float(v) for v in cPc_h],
                "posterior_proj_var_mean": float(np.mean(post_h)),
                "posterior_proj_var_min": float(np.min(post_h)),
                "posterior_proj_var_max": float(np.max(post_h)),
                "q_finite_proj_var": qh_mean,
                "cQh": qh_mean,
                "cov_decomp_max_abs_residual": float(np.max(cov_res_abs[:, hi, ui])),
                "cov_decomp_max_rel_residual": float(np.max(cov_res_rel[:, hi, ui])),
                "cQh_over_cPc_mean": _safe_div(qh_mean, float(np.mean(cPc_h))),
                "cQh_over_cPinf_c": _safe_div(qh_mean, c_i_pinf),
                "analytic": {
                    "conditional_mean_mean_over_origins": pooled_mean_an,
                    "conditional_var_mean_over_origins": float(np.mean(var_an)),
                    "conditional_fano_mean_over_origins": float(np.mean(fano_an_o)),
                    "pooled_mean": pooled_mean_an,
                    "pooled_var": pooled_var_an,
                    "pooled_fano": pooled_fano_an,
                    "pooled_var_decomposition": {
                        "mean_conditional_var": float(np.mean(var_an)),
                        "var_of_conditional_mean_ddof1": float(np.var(v_an, ddof=1)),
                        "sum": float(np.mean(var_an) + np.var(v_an, ddof=1)),
                    },
                    "std_resid_sq_mean": std_resid_sq,
                    "mean_abs_error": float(np.mean(np.abs(obs_h - v_an))),
                    "mean_rel_err_vs_empirical": _rel_err(pooled_mean_an, emp_mean),
                    "var_rel_err_vs_empirical": _rel_err(pooled_var_an, emp_var),
                    "fano_diff_vs_empirical": float(pooled_fano_an - emp_fano),
                },
                "empirical": {
                    "n": int(n_o),
                    "mean": emp_mean,
                    "var": emp_var,
                    "fano": emp_fano,
                    "max_future_count": int(np.max(obs_h)),
                    "min_future_count": int(np.min(obs_h)),
                },
                "variance_components": {
                    "poisson_var_mean": float(np.mean(v_an)),
                    "lognormal_var_exact_mean": float(np.mean(ln_exact_o)),
                    "lognormal_var_linearized_mean": float(np.mean(ln_lin_o)),
                    "total_var_mean": float(np.mean(var_an)),
                    "poisson_fraction_mean": poisson_fraction,
                    "lognormal_fraction_mean": lognormal_fraction,
                    "linearization_rel_diff_mean": float(np.mean(lin_rel_diff_o)),
                    "linearization_rel_diff_max": float(np.max(lin_rel_diff_o)),
                },
                "mc_baseline": {
                    "conditional_mean_mean_over_origins": float(np.mean(mc_mean_h)),
                    "conditional_var_mean_over_origins": float(np.mean(mc_var_h)),
                    "conditional_mean_rel_err_mean": float(np.mean(rel_mc_mean)),
                    "conditional_mean_rel_err_max": float(np.max(rel_mc_mean)),
                    "conditional_var_rel_err_mean": float(np.mean(rel_mc_var)),
                    "conditional_var_rel_err_max": float(np.max(rel_mc_var)),
                    "pooled_mean": pooled_mean_mc,
                    "pooled_var": pooled_var_mc,
                    "pooled_fano": pooled_fano_mc,
                    "pooled_mean_rel_err": _rel_err(pooled_mean_mc, pooled_mean_an),
                    "pooled_var_rel_err": _rel_err(pooled_var_mc, pooled_var_an),
                    "pooled_fano_rel_err": _rel_err(pooled_fano_mc, pooled_fano_an),
                    "fano_mean_over_origins": float(np.mean(fano_mc_o)),
                    "fano_rel_err_mean": float(np.mean(rel_mc_fano)),
                    "fano_rel_err_max": float(np.max(rel_mc_fano)),
                    "eta_var_mean_over_origins": float(np.mean(base_eta_var[:, hi, ui])),
                    "eta_var_rel_err_mean": float(np.mean(
                        np.abs(base_eta_var[:, hi, ui] / cPc_h - 1.0)
                    )),
                    "eta_var_rel_err_max": float(np.max(
                        np.abs(base_eta_var[:, hi, ui] / cPc_h - 1.0)
                    )),
                },
                "mc_convergence": {
                    "reps": MC_CONV_REPS,
                    "s_grid": list(MC_CONV_S),
                    "mean_abs_rel_err_mean_by_s": [float(v) for v in conv_sum_mean],
                    "mean_abs_rel_err_max_by_s": [float(v) for v in conv_mean_max_v],
                    "var_abs_rel_err_mean_by_s": [float(v) for v in conv_sum_var],
                    "var_abs_rel_err_max_by_s": [float(v) for v in conv_var_max_v],
                    "fano_abs_rel_err_mean_by_s": [float(v) for v in conv_sum_fano],
                    "fano_abs_rel_err_max_by_s": [float(v) for v in conv_fano_max_v],
                    "s4096": {
                        "mean_abs_rel_err_mean": float(conv_sum_mean[-1]),
                        "mean_abs_rel_err_max": float(conv_mean_max_v[-1]),
                        "var_abs_rel_err_mean": float(conv_sum_var[-1]),
                        "var_abs_rel_err_max": float(conv_var_max_v[-1]),
                        "fano_abs_rel_err_mean": float(conv_sum_fano[-1]),
                        "fano_abs_rel_err_max": float(conv_fano_max_v[-1]),
                    },
                },
                "mc_seed_variability": {
                    "reps": MC_SEED_REPS,
                    "s": MC_SEED_S,
                    "mean_abs_rel_err_mean": seed_m_mean,
                    "mean_abs_rel_err_max": seed_m_max,
                    "var_abs_rel_err_mean": seed_v_mean,
                    "var_abs_rel_err_max": seed_v_max,
                    "fano_abs_rel_err_mean": seed_f_mean,
                    "fano_abs_rel_err_max": seed_f_max,
                    "rep_relative_std_mean": float(seed_std_mean_sum[hi, ui] / n_o),
                    "rep_relative_std_var": float(seed_std_var_sum[hi, ui] / n_o),
                    "rep_relative_std_fano": float(seed_std_fano_sum[hi, ui] / n_o),
                },
                "tail": {
                    "thresholds": list(TAIL_THRESHOLDS),
                    "base_tail": [float(v) for v in base_tail_mean],
                    "reference_tail": [float(v) for v in ref_tail_mean],
                    "grid_tail": [float(v) for v in grid_tail_mean],
                    "empirical_tail": [float(v) for v in emp_tail],
                    "base_vs_reference_abs_diff": [float(v) for v in base_vs_ref_abs],
                    "base_vs_reference_rel_err": [float(v) for v in base_vs_ref_rel],
                    "grid_vs_reference_abs_diff": [float(v) for v in grid_vs_ref_abs],
                    "grid_vs_reference_rel_err": [float(v) for v in grid_vs_ref_rel],
                    "grid_tail_mass_at_n_grid_mean": float(np.mean(tail_mass_200[:, hi, ui])),
                    "empirical_count_ge_by_threshold": [
                        int(np.sum(obs_h >= k)) for k in TAIL_THRESHOLDS
                    ],
                },
                "decoder_integrated": {
                    "pooled_mean": int_pooled_mean,
                    "pooled_var": int_pooled_var,
                    "pooled_fano": int_pooled_fano,
                    "mean_rel_err_vs_empirical": _rel_err(int_pooled_mean, emp_mean),
                    "var_rel_err_vs_empirical": _rel_err(int_pooled_var, emp_var),
                    "std_resid_sq_mean": int_std_resid_sq,
                    "delta_pooled_mean_vs_plugin": float(int_pooled_mean - pooled_mean_an),
                    "delta_pooled_var_vs_plugin": float(int_pooled_var - pooled_var_an),
                    "delta_std_resid_sq_vs_plugin": float(int_std_resid_sq - std_resid_sq),
                },
            }
        # Per-probe stationary summary entry for score/overall.
        st = stationary_rows[ui]
        probe_dec = {k: int_row[k] for k in int_row if k not in ("w_plugin", "w_integrated")}
        probe_dec["w_plugin"] = int_row["w_plugin"]
        probe_dec["w_integrated"] = int_row["w_integrated"]
        probe_dec["delta_std_resid_sq_all"] = float(
            np.mean([
                by_h[str(h)]["decoder_integrated"]["std_resid_sq_mean"]
                - by_h[str(h)]["analytic"]["std_resid_sq_mean"]
                for h in range(1, HORIZON + 1)
            ])
        )
        probe_dec["integrated_pooled_mean_h4"] = by_h[str(H1S)]["decoder_integrated"]["pooled_mean"]
        probe_dec["integrated_pooled_var_h4"] = by_h[str(H1S)]["decoder_integrated"]["pooled_var"]
        probe_dec["integrated_pooled_mean_h8"] = by_h[str(H2S)]["decoder_integrated"]["pooled_mean"]
        probe_dec["integrated_pooled_var_h8"] = by_h[str(H2S)]["decoder_integrated"]["pooled_var"]
        probes_payload[str(probe)] = {
            "probe": int(probe),
            "ordinal": int(ui),
            "decoder_a_plugin": a_i,
            "decoder_W_plugin": [float(v) for v in w_i],
            "cPinf_c": c_i_pinf,
            "cQc": c_i_q,
            "cQ_to_cPinf": _safe_div(c_i_q, c_i_pinf),
            "max_obs_eval": int(np.max(hist_full[FIT_BINS:, probe])),
            "max_obs_all": int(np.max(hist_full[:, probe])),
            "n_obs_ge_grid_eval": int(np.sum(hist_full[FIT_BINS:, probe] >= N_GRID)),
            "n_obs_gt_grid_eval": int(np.sum(hist_full[FIT_BINS:, probe] > N_GRID)),
            "n_obs_ge_grid_all": int(np.sum(hist_full[:, probe] >= N_GRID)),
            "n_obs_gt_grid_all": int(np.sum(hist_full[:, probe] > N_GRID)),
            "stationary": st,
            "decoder_integration": probe_dec,
            "by_horizon": by_h,
        }

    # Global G-FIN quantities.
    pmf_row_sum_max = max(base_pmf_row_sum_max, 0.0)
    min_P_h_eig = float(np.min([np.min(np.linalg.eigvalsh(P_h_stack[hi])) for hi in range(HORIZON)]))
    min_post_eig = float(np.min([np.min(np.linalg.eigvalsh(post_h_stack[hi])) for hi in range(HORIZON)]))
    max_cov_res_rel = float(np.max(cov_res_rel))
    max_cov_res_abs = float(np.max(cov_res_abs))
    max_rho = float(full_fit_summary["spectral_radius_A"])
    full_params_finite = bool(full_fit_summary.get("params_finite"))
    # G-CAUSAL and G-NLB using frozen P1 interfaces.
    t_gate = time.time()
    causal_worst = po.causality_check(
        Y, list(POOL), full_fit, list(PROBES), list(CAUSAL_ORIGINS),
        DT, HORIZON, N_GRID, MC_DRAWS,
    )
    causal_pass = bool(float(causal_worst) == 0.0)
    Yperm = Yfit.copy()
    perm_rng = np.random.default_rng(NLB_SEED)
    for probe in PROBES:
        Yperm[:, probe] = perm_rng.permutation(Yfit[:, probe])
    perm_fit = p1._refit(Yperm, POOL, full_seed)
    nlb_maxdiff = 0.0
    for key in NLB_KEYS:
        nlb_maxdiff = max(
            nlb_maxdiff,
            float(np.max(np.abs(
                np.asarray(full_fit["params"][key], dtype=np.float64)
                - np.asarray(perm_fit["params"][key], dtype=np.float64)
            ))),
        )
    nlb_pass = bool(nlb_maxdiff == 0.0)
    t_gate = time.time() - t_gate

    # Overall summaries.
    def _probe_vals(key_path: list[str]) -> list[float]:
        vals = []
        for p_data in probes_payload.values():
            for h in range(1, HORIZON + 1):
                obj: Any = p_data["by_horizon"][str(h)]
                for k in key_path:
                    obj = obj[k]
                vals.append(float(obj))
        return vals

    def _h_mean(h: int, key_path: list[str]) -> float:
        vals = []
        for p_data in probes_payload.values():
            obj: Any = p_data["by_horizon"][str(h)]
            for k in key_path:
                obj = obj[k]
            vals.append(float(obj))
        return float(np.mean(vals))

    stationary_summary = {
        "analytic_fano_mean": float(np.mean([r["analytic_fano"] for r in stationary_rows])),
        "mc_fano_mean": float(np.mean([r["mc_fano"] for r in stationary_rows])),
        "empirical_fano_mean": float(np.mean([r["empirical_fano"] for r in stationary_rows])),
        "mc_mean_rel_err_mean": float(np.mean([r["mc_mean_rel_err"] for r in stationary_rows])),
        "mc_var_rel_err_mean": float(np.mean([r["mc_var_rel_err"] for r in stationary_rows])),
        "mc_fano_rel_err_mean": float(np.mean([r["mc_fano_rel_err"] for r in stationary_rows])),
        "mc_mean_rel_err_max": float(np.max([r["mc_mean_rel_err"] for r in stationary_rows])),
        "mc_var_rel_err_max": float(np.max([r["mc_var_rel_err"] for r in stationary_rows])),
        "analytic_mean_rel_err_vs_empirical_mean": float(np.mean([
            r["analytic_mean_rel_err_vs_empirical"] for r in stationary_rows
        ])),
        "analytic_var_rel_err_vs_empirical_mean": float(np.mean([
            r["analytic_var_rel_err_vs_empirical"] for r in stationary_rows
        ])),
    }
    probe_overall = {
        "cPc_mean_h4": _h_mean(H1S, ["cPc_mean"]),
        "cPc_mean_h8": _h_mean(H2S, ["cPc_mean"]),
        "posterior_proj_var_mean_h4": _h_mean(H1S, ["posterior_proj_var_mean"]),
        "posterior_proj_var_mean_h8": _h_mean(H2S, ["posterior_proj_var_mean"]),
        "q_finite_proj_var_h4": _h_mean(H1S, ["q_finite_proj_var"]),
        "q_finite_proj_var_h8": _h_mean(H2S, ["q_finite_proj_var"]),
        "cQh_over_cPc_mean_h4": _h_mean(H1S, ["cQh_over_cPc_mean"]),
        "cQh_over_cPc_mean_h8": _h_mean(H2S, ["cQh_over_cPc_mean"]),
        "cQh_over_cPinf_c_h4": _h_mean(H1S, ["cQh_over_cPinf_c"]),
        "cQh_over_cPinf_c_h8": _h_mean(H2S, ["cQh_over_cPinf_c"]),
        "max_cov_decomp_rel_residual": float(max_cov_res_rel),
        "max_cov_decomp_abs_residual": float(max_cov_res_abs),
        "analytic_pooled_mean_h4": _h_mean(H1S, ["analytic", "pooled_mean"]),
        "analytic_pooled_var_h4": _h_mean(H1S, ["analytic", "pooled_var"]),
        "analytic_fano_h4": _h_mean(H1S, ["analytic", "pooled_fano"]),
        "analytic_pooled_mean_h8": _h_mean(H2S, ["analytic", "pooled_mean"]),
        "analytic_pooled_var_h8": _h_mean(H2S, ["analytic", "pooled_var"]),
        "analytic_fano_h8": _h_mean(H2S, ["analytic", "pooled_fano"]),
        "empirical_mean_h4": _h_mean(H1S, ["empirical", "mean"]),
        "empirical_var_h4": _h_mean(H1S, ["empirical", "var"]),
        "empirical_fano_h4": _h_mean(H1S, ["empirical", "fano"]),
        "empirical_mean_h8": _h_mean(H2S, ["empirical", "mean"]),
        "empirical_var_h8": _h_mean(H2S, ["empirical", "var"]),
        "empirical_fano_h8": _h_mean(H2S, ["empirical", "fano"]),
        "std_resid_sq_h4": _h_mean(H1S, ["analytic", "std_resid_sq_mean"]),
        "std_resid_sq_h8": _h_mean(H2S, ["analytic", "std_resid_sq_mean"]),
        "std_resid_sq_all_mean": float(np.mean(_probe_vals(["analytic", "std_resid_sq_mean"]))),
        "mc_fano_h4": _h_mean(H1S, ["mc_baseline", "fano_mean_over_origins"]),
        "mc_fano_h8": _h_mean(H2S, ["mc_baseline", "fano_mean_over_origins"]),
        "mc_fano_rel_err_h4": _h_mean(H1S, ["mc_baseline", "fano_rel_err_mean"]),
        "mc_fano_rel_err_h8": _h_mean(H2S, ["mc_baseline", "fano_rel_err_mean"]),
        "mc_mean_rel_err_h4": _h_mean(H1S, ["mc_baseline", "conditional_mean_rel_err_mean"]),
        "mc_var_rel_err_h4": _h_mean(H1S, ["mc_baseline", "conditional_var_rel_err_mean"]),
        "mc_mean_rel_err_h8": _h_mean(H2S, ["mc_baseline", "conditional_mean_rel_err_mean"]),
        "mc_var_rel_err_h8": _h_mean(H2S, ["mc_baseline", "conditional_var_rel_err_mean"]),
        "mc_eta_var_rel_err_h4": _h_mean(H1S, ["mc_baseline", "eta_var_rel_err_mean"]),
        "mc_eta_var_rel_err_h8": _h_mean(H2S, ["mc_baseline", "eta_var_rel_err_mean"]),
        "mc_pooled_mean_rel_err_h4": _h_mean(H1S, ["mc_baseline", "pooled_mean_rel_err"]),
        "mc_pooled_var_rel_err_h4": _h_mean(H1S, ["mc_baseline", "pooled_var_rel_err"]),
        "mc_pooled_mean_rel_err_h8": _h_mean(H2S, ["mc_baseline", "pooled_mean_rel_err"]),
        "mc_pooled_var_rel_err_h8": _h_mean(H2S, ["mc_baseline", "pooled_var_rel_err"]),
        "poisson_fraction_h4": _h_mean(H1S, ["variance_components", "poisson_fraction_mean"]),
        "lognormal_fraction_h4": _h_mean(H1S, ["variance_components", "lognormal_fraction_mean"]),
        "poisson_fraction_h8": _h_mean(H2S, ["variance_components", "poisson_fraction_mean"]),
        "lognormal_fraction_h8": _h_mean(H2S, ["variance_components", "lognormal_fraction_mean"]),
        "linearization_rel_diff_h4": _h_mean(H1S, ["variance_components", "linearization_rel_diff_mean"]),
        "linearization_rel_diff_h8": _h_mean(H2S, ["variance_components", "linearization_rel_diff_mean"]),
        "conv_s4096_mean_abs_rel_err_h4": _h_mean(H1S, ["mc_convergence", "s4096", "mean_abs_rel_err_mean"]),
        "conv_s4096_var_abs_rel_err_h4": _h_mean(H1S, ["mc_convergence", "s4096", "var_abs_rel_err_mean"]),
        "conv_s4096_fano_abs_rel_err_h4": _h_mean(H1S, ["mc_convergence", "s4096", "fano_abs_rel_err_mean"]),
        "conv_s4096_mean_abs_rel_err_h8": _h_mean(H2S, ["mc_convergence", "s4096", "mean_abs_rel_err_mean"]),
        "conv_s4096_var_abs_rel_err_h8": _h_mean(H2S, ["mc_convergence", "s4096", "var_abs_rel_err_mean"]),
        "conv_s4096_fano_abs_rel_err_h8": _h_mean(H2S, ["mc_convergence", "s4096", "fano_abs_rel_err_mean"]),
        "seed_mean_abs_rel_err_max_h4": _h_mean(H1S, ["mc_seed_variability", "mean_abs_rel_err_max"]),
        "seed_var_abs_rel_err_max_h4": _h_mean(H1S, ["mc_seed_variability", "var_abs_rel_err_max"]),
        "seed_fano_abs_rel_err_max_h4": _h_mean(H1S, ["mc_seed_variability", "fano_abs_rel_err_max"]),
        "seed_mean_abs_rel_err_max_h8": _h_mean(H2S, ["mc_seed_variability", "mean_abs_rel_err_max"]),
        "seed_var_abs_rel_err_max_h8": _h_mean(H2S, ["mc_seed_variability", "var_abs_rel_err_max"]),
        "seed_fano_abs_rel_err_max_h8": _h_mean(H2S, ["mc_seed_variability", "fano_abs_rel_err_max"]),
        "grid_tail_mass_200_h4": _h_mean(H1S, ["tail", "grid_tail_mass_at_n_grid_mean"]),
        "grid_tail_mass_200_h8": _h_mean(H2S, ["tail", "grid_tail_mass_at_n_grid_mean"]),
        "grid_vs_ref_abs_diff_mean_h4": float(np.mean([
            float(np.mean(probes_payload[str(p)]["by_horizon"][str(H1S)]["tail"]["grid_vs_reference_abs_diff"]))
            for p in PROBES
        ])),
        "grid_vs_ref_abs_diff_mean_h8": float(np.mean([
            float(np.mean(probes_payload[str(p)]["by_horizon"][str(H2S)]["tail"]["grid_vs_reference_abs_diff"]))
            for p in PROBES
        ])),
        "cPinf_c_mean": float(np.mean(cPinf_c)),
        "cQc_mean": float(np.mean(cQc)),
        "cQ_to_cPinf_mean": float(np.mean([_safe_div(cQc[i], cPinf_c[i]) for i in range(m)])),
        "n_obs_ge_grid_eval_total": int(sum(p["n_obs_ge_grid_eval"] for p in probes_payload.values())),
        "n_obs_gt_grid_eval_total": int(sum(p["n_obs_gt_grid_eval"] for p in probes_payload.values())),
        "n_obs_ge_grid_all_total": int(sum(p["n_obs_ge_grid_all"] for p in probes_payload.values())),
        "n_obs_gt_grid_all_total": int(sum(p["n_obs_gt_grid_all"] for p in probes_payload.values())),
        "max_obs_eval": int(max(p["max_obs_eval"] for p in probes_payload.values())),
        "max_obs_all": int(max(p["max_obs_all"] for p in probes_payload.values())),
        "integrated_mean_delta_a_abs": float(np.mean([abs(r["delta_a"]) for r in integrated_rows])),
        "integrated_mean_delta_w_l2": float(np.mean([r["delta_w_l2"] for r in integrated_rows])),
        "integrated_mean_delta_std_resid_sq_all": float(np.mean([
            probes_payload[str(p)]["decoder_integration"]["delta_std_resid_sq_all"]
            for p in PROBES
        ])),
        "integrated_n_converged": int(integrated_summary["n_converged"]),
        "integrated_n_failed": int(integrated_summary["n_failed"]),
        "min_integrated_objective_improvement": float(integrated_summary["min_objective_improvement"]),
    }

    # Gates.
    g_proto = bool(proto_info["pass"])
    g_data = bool(data["gdata_pass"])
    g_fin_finite = bool(_all_finite({
        "model_full": full_fit_summary,
        "probes": probes_payload,
        "stationary": stationary_rows,
        "summary": probe_overall,
        "stationary_summary": stationary_summary,
        "gate_details_core": {
            "causal_worst": causal_worst,
            "nlb_maxdiff": nlb_maxdiff,
            "max_rho": max_rho,
            "pmf_row_sum_max": pmf_row_sum_max,
            "min_P_h_eig": min_P_h_eig,
            "min_post_eig": min_post_eig,
            "max_cov_res_rel": max_cov_res_rel,
            "lyap_res_rel": lyap_res_rel,
        },
    }))
    g_fin_spectral = bool(max_rho <= EMCFG["spectral_cap"] + SPECTRAL_TOL)
    g_fin_pmf = bool(pmf_row_sum_max <= PMF_ROW_TOL and base_pmf_match_max <= 1e-8)
    g_fin_eig = bool(min_P_h_eig >= -EIG_TOL and min_post_eig >= -EIG_TOL and P_inf_min_eig >= -EIG_TOL)
    g_fin_resid = bool(max_cov_res_rel <= RESID_TOL and lyap_res_rel <= RESID_TOL)
    g_fin_internal = bool(decoder_plugin_match <= 1e-8)
    g_fin_integrated = bool(
        integrated_num_pass
        and integrated_summary["min_objective_improvement"] >= -OBJ_TOL
    )
    g_fin = bool(
        full_params_finite
        and g_fin_finite
        and g_fin_spectral
        and g_fin_pmf
        and g_fin_eig
        and g_fin_resid
        and g_fin_internal
        and g_fin_integrated
    )
    gates = {
        "G-PROTO": g_proto,
        "G-DATA": g_data,
        "G-REPRO": g_repro,
        "G-CAUSAL": causal_pass,
        "G-NLB": nlb_pass,
        "G-FIN": g_fin,
    }
    gate_details = {
        "protocol_checks": proto_info["checks"],
        "references_mismatch_count": proto_info["references_mismatch_count"],
        "source_checks": data["source_checks"],
        "gdata_checks": loaded["gdata_checks"],
        "repro_checks": repro_checks,
        "repro_max_abs_diff": float(repro_max_diff),
        "repro_tol": REPRO_TOL,
        "causal_worst_abs_diff": float(causal_worst),
        "causal_origins": list(CAUSAL_ORIGINS),
        "nlb_seed": NLB_SEED,
        "nlb_max_abs_diff": float(nlb_maxdiff),
        "nlb_keys": list(NLB_KEYS),
        "all_scalars_finite": g_fin_finite,
        "params_finite": full_params_finite,
        "max_spectral_radius_A": max_rho,
        "spectral_cap": EMCFG["spectral_cap"],
        "spectral_tol": SPECTRAL_TOL,
        "pmf_row_sum_max_abs_dev": pmf_row_sum_max,
        "pmf_row_tol": PMF_ROW_TOL,
        "P_h_min_eig": min_P_h_eig,
        "post_P_h_min_eig": min_post_eig,
        "P_inf_min_eig": P_inf_min_eig,
        "eig_tol": EIG_TOL,
        "cov_decomp_max_rel_residual": max_cov_res_rel,
        "cov_decomp_max_abs_residual": max_cov_res_abs,
        "lyapunov_abs_residual_max": lyap_res_abs,
        "lyapunov_rel_residual": lyap_res_rel,
        "resid_tol": RESID_TOL,
        "integrated_num_pass": integrated_num_pass,
        "integrated_summary": integrated_summary,
        "objective_improvement_tol": OBJ_TOL,
        "decoder_plugin_match_max_abs_diff": decoder_plugin_match,
        "base_pmf_match_max_abs_diff": base_pmf_match_max,
        "Q_min_eig_raw": Q_min_eig_raw,
        "Q_calc_equals_sym_floor": bool(np.max(np.abs(Q_raw - Q_calc)) <= 1e-12),
    }
    cell = {
        "schema": CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "animal": animal,
        "scored": False,
        "promotion": "none",
        "source": loaded["source"],
        "transport": loaded["transport"],
        "gdata_checks": loaded["gdata_checks"],
        "source_checks": data["source_checks"],
        "archived_p1": {
            "cell_path": str(data["arch_path"].relative_to(contract.ROOT)),
            "cell_sha256": _sha_file(data["arch_path"]),
            "counts_sha256": archive["counts_sha256"],
            "model_full": archived_model,
            "risk_full": archived_risk,
        },
        "model_full": full_fit_summary,
        "risk_repro": {
            "recalculated": rec_risk,
            "archived": repro_risk["archived"],
            "abs_diffs": repro_risk["abs_diffs"],
            "max_abs_diff": float(repro_risk["max_abs_diff"]),
        },
        "params": {
            "A": A.tolist(),
            "Q": Q_raw.tolist(),
            "mu0": mu0.tolist(),
            "V0": V0.tolist(),
            "C_pool": C_pool.tolist(),
            "b_pool": b_pool.tolist(),
            "decoder_a_plugin": plugin_a.tolist(),
            "decoder_W_plugin": plugin_W.tolist(),
        },
        "params_sha256": _array_sha({
            "A": A, "Q": Q_raw, "mu0": mu0, "V0": V0,
            "C_pool": C_pool, "b_pool": b_pool,
            "decoder_a_plugin": plugin_a, "decoder_W_plugin": plugin_W,
        }),
        "stationary": {
            "mu0": mu0.tolist(),
            "V0_init": V0.tolist(),
            "P_inf": P_inf.tolist(),
            "P_inf_min_eig": P_inf_min_eig,
            "lyapunov_abs_residual_max": lyap_res_abs,
            "lyapunov_rel_residual": lyap_res_rel,
            "per_probe": stationary_rows,
            "summary": stationary_summary,
        },
        "decoder_integration": {
            "setup": {
                "order": GH_ORDER,
                "n_nodes": GH_N_NODES,
                "ridge": INTEG_RIDGE,
                "maxiter": INTEG_MAXITER,
                "objective_improvement_tol": OBJ_TOL,
                "fit_bins": FIT_BINS,
                "method": "tensor Gauss-Hermite posterior-integrated Poisson-lognormal ridge",
            },
            "summary": integrated_summary,
            "n_failed": integrated_summary["n_failed"],
            "num_pass": integrated_num_pass,
            "per_probe": integrated_rows,
        },
        "probes": probes_payload,
        "overall": probe_overall,
        "stationary_summary": stationary_summary,
        "decoder_integration_summary": integrated_summary,
        "gates": gates,
        "gate_details": gate_details,
        "seconds": {
            "full_fit": fit_seconds,
            "gates_causal_nlb": float(t_gate),
            "total": float(time.time() - t_all),
        },
    }
    _require(all(gates.values()), f"animal gates failed for {animal}: {gates} details={gate_details}")
    out_path = contract.ROOT / CELL_DIR / f"{animal}_p0a_moment_audit_cell.json"
    _write_json(out_path, cell)
    print(json.dumps({
        "animal": animal,
        "cell_path": str(out_path.relative_to(contract.ROOT)),
        "gates": gates,
        "em_iterations": full_fit_summary["em_iterations"],
        "fit_loglik_laplace": full_fit_summary["fit_loglik_laplace"],
        "spectral_radius_A": full_fit_summary["spectral_radius_A"],
        "h4_analytic_fano": probe_overall["analytic_fano_h4"],
        "h4_mc_fano": probe_overall["mc_fano_h4"],
        "h4_empirical_fano": probe_overall["empirical_fano_h4"],
        "h4_std_resid_sq": probe_overall["std_resid_sq_h4"],
        "seconds": cell["seconds"]["total"],
    }, indent=1))
    return cell


def _cell_path(animal: str) -> Path:
    return contract.ROOT / CELL_DIR / f"{animal}_p0a_moment_audit_cell.json"


def _load_cells() -> dict[str, dict]:
    proto, proto_info = verify_protocol()
    _require(proto_info["pass"], f"G-PROTO failed: {proto_info['checks']}")
    cells = {}
    for animal in ANIMALS:
        path = _cell_path(animal)
        _require(path.is_file(), f"missing P0-A cell: {path}")
        cell = json.loads(path.read_text())
        _require(cell.get("schema") == CELL_SCHEMA, f"bad cell schema: {animal}")
        _require(cell.get("animal") == animal, f"cell animal mismatch: {animal}")
        _require(cell.get("scored") is False and cell.get("promotion") == "none", f"cell flags bad: {animal}")
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256, f"cell protocol sha bad: {animal}")
        _require(cell.get("protocol_recalculated_sha256") == proto_info["protocol_recalculated_sha256"], f"cell protocol recalc sha bad: {animal}")
        _require(cell.get("design_doc_sha256") == proto_info["design_doc_sha256"], f"cell design sha bad: {animal}")
        _require(set(cell.get("gates", {})) == {"G-PROTO", "G-DATA", "G-REPRO", "G-CAUSAL", "G-NLB", "G-FIN"}, f"cell gates keys bad: {animal}")
        cells[animal] = cell
    return cells


def _main_row(cell: dict) -> dict:
    ov = cell["overall"]
    mf = cell["model_full"]
    row = {
        "animal": cell["animal"],
        "scored": False,
        "promotion": "none",
        "gates": cell["gates"],
        "gates_pass": bool(all(cell["gates"].values())),
        "em_iterations": int(mf["em_iterations"]),
        "converged": bool(mf["converged"]),
        "fit_loglik_laplace": float(mf["fit_loglik_laplace"]),
        "spectral_radius_A": float(mf["spectral_radius_A"]),
        "params_sha256": cell["params_sha256"],
        "fit_seconds": float(mf.get("fit_seconds", 0.0)),
        "h4_analytic_fano": ov["analytic_fano_h4"],
        "h4_mc_fano": ov["mc_fano_h4"],
        "h4_empirical_fano": ov["empirical_fano_h4"],
        "h4_mc_fano_rel_err": ov["mc_fano_rel_err_h4"],
        "h4_std_resid_sq": ov["std_resid_sq_h4"],
        "h4_mc_mean_rel_err": ov["mc_mean_rel_err_h4"],
        "h4_mc_var_rel_err": ov["mc_var_rel_err_h4"],
        "h4_mc_eta_var_rel_err": ov["mc_eta_var_rel_err_h4"],
        "h4_mc_pooled_mean_rel_err": ov["mc_pooled_mean_rel_err_h4"],
        "h4_mc_pooled_var_rel_err": ov["mc_pooled_var_rel_err_h4"],
        "h4_lognormal_fraction": ov["lognormal_fraction_h4"],
        "h4_linearization_rel_diff": ov["linearization_rel_diff_h4"],
        "h4_conv_s4096_mean_abs_rel_err": ov["conv_s4096_mean_abs_rel_err_h4"],
        "h4_conv_s4096_var_abs_rel_err": ov["conv_s4096_var_abs_rel_err_h4"],
        "h4_conv_s4096_fano_abs_rel_err": ov["conv_s4096_fano_abs_rel_err_h4"],
        "h4_grid_tail_mass_200": ov["grid_tail_mass_200_h4"],
        "h4_grid_vs_ref_abs_diff_mean": ov["grid_vs_ref_abs_diff_mean_h4"],
        "h8_analytic_fano": ov["analytic_fano_h8"],
        "h8_mc_fano": ov["mc_fano_h8"],
        "h8_empirical_fano": ov["empirical_fano_h8"],
        "h8_mc_fano_rel_err": ov["mc_fano_rel_err_h8"],
        "h8_std_resid_sq": ov["std_resid_sq_h8"],
        "h8_mc_mean_rel_err": ov["mc_mean_rel_err_h8"],
        "h8_mc_var_rel_err": ov["mc_var_rel_err_h8"],
        "h8_mc_eta_var_rel_err": ov["mc_eta_var_rel_err_h8"],
        "h8_mc_pooled_mean_rel_err": ov["mc_pooled_mean_rel_err_h8"],
        "h8_mc_pooled_var_rel_err": ov["mc_pooled_var_rel_err_h8"],
        "h8_lognormal_fraction": ov["lognormal_fraction_h8"],
        "h8_linearization_rel_diff": ov["linearization_rel_diff_h8"],
        "h8_conv_s4096_mean_abs_rel_err": ov["conv_s4096_mean_abs_rel_err_h8"],
        "h8_conv_s4096_var_abs_rel_err": ov["conv_s4096_var_abs_rel_err_h8"],
        "h8_conv_s4096_fano_abs_rel_err": ov["conv_s4096_fano_abs_rel_err_h8"],
        "h8_grid_tail_mass_200": ov["grid_tail_mass_200_h8"],
        "h8_grid_vs_ref_abs_diff_mean": ov["grid_vs_ref_abs_diff_mean_h8"],
        "std_resid_sq_all_mean": ov["std_resid_sq_all_mean"],
        "cPinf_c_mean": ov["cPinf_c_mean"],
        "cQc_mean": ov["cQc_mean"],
        "cQ_to_cPinf_mean": ov["cQ_to_cPinf_mean"],
        "cQh_over_cPc_mean_h4": ov["cQh_over_cPc_mean_h4"],
        "cQh_over_cPc_mean_h8": ov["cQh_over_cPc_mean_h8"],
        "max_cov_decomp_rel_residual": ov["max_cov_decomp_rel_residual"],
        "stationary_analytic_fano_mean": cell["stationary_summary"]["analytic_fano_mean"],
        "stationary_mc_fano_mean": cell["stationary_summary"]["mc_fano_mean"],
        "stationary_empirical_fano_mean": cell["stationary_summary"]["empirical_fano_mean"],
        "stationary_mc_mean_rel_err_mean": cell["stationary_summary"]["mc_mean_rel_err_mean"],
        "stationary_mc_var_rel_err_mean": cell["stationary_summary"]["mc_var_rel_err_mean"],
        "integrated_mean_delta_a_abs": ov["integrated_mean_delta_a_abs"],
        "integrated_mean_delta_w_l2": ov["integrated_mean_delta_w_l2"],
        "integrated_mean_delta_std_resid_sq_all": ov["integrated_mean_delta_std_resid_sq_all"],
        "integrated_n_converged": ov["integrated_n_converged"],
        "integrated_n_failed": ov["integrated_n_failed"],
        "n_obs_ge_grid_eval_total": ov["n_obs_ge_grid_eval_total"],
        "n_obs_gt_grid_eval_total": ov["n_obs_gt_grid_eval_total"],
        "max_obs_eval": ov["max_obs_eval"],
        "max_obs_all": ov["max_obs_all"],
    }
    return row


def _priority_probe_rows(cell: dict) -> list[dict]:
    rows = []
    for probe in PROBES:
        p = cell["probes"][str(probe)]
        h4 = p["by_horizon"][str(H1S)]
        h8 = p["by_horizon"][str(H2S)]
        di = p["decoder_integration"]
        rows.append({
            "probe": int(probe),
            "ordinal": p["ordinal"],
            "cPinf_c": p["cPinf_c"],
            "cQc": p["cQc"],
            "cQ_to_cPinf": p["cQ_to_cPinf"],
            "max_obs_eval": p["max_obs_eval"],
            "max_obs_all": p["max_obs_all"],
            "n_obs_ge_grid_eval": p["n_obs_ge_grid_eval"],
            "n_obs_gt_grid_eval": p["n_obs_gt_grid_eval"],
            "cPc_mean_h4": h4["cPc_mean"],
            "cPc_mean_h8": h8["cPc_mean"],
            "cQh_over_cPc_mean_h4": h4["cQh_over_cPc_mean"],
            "cQh_over_cPc_mean_h8": h8["cQh_over_cPc_mean"],
            "analytic_pooled_mean_h4": h4["analytic"]["pooled_mean"],
            "analytic_pooled_var_h4": h4["analytic"]["pooled_var"],
            "analytic_fano_h4": h4["analytic"]["pooled_fano"],
            "empirical_mean_h4": h4["empirical"]["mean"],
            "empirical_var_h4": h4["empirical"]["var"],
            "empirical_fano_h4": h4["empirical"]["fano"],
            "std_resid_sq_h4": h4["analytic"]["std_resid_sq_mean"],
            "mc_fano_h4": h4["mc_baseline"]["fano_mean_over_origins"],
            "mc_fano_rel_err_h4": h4["mc_baseline"]["fano_rel_err_mean"],
            "mc_mean_rel_err_h4": h4["mc_baseline"]["conditional_mean_rel_err_mean"],
            "mc_var_rel_err_h4": h4["mc_baseline"]["conditional_var_rel_err_mean"],
            "lognormal_fraction_mean_h4": h4["variance_components"]["lognormal_fraction_mean"],
            "linearization_rel_diff_mean_h4": h4["variance_components"]["linearization_rel_diff_mean"],
            "grid_tail_mass_200_h4": h4["tail"]["grid_tail_mass_at_n_grid_mean"],
            "conv_s4096_mean_abs_rel_err_h4": h4["mc_convergence"]["s4096"]["mean_abs_rel_err_mean"],
            "conv_s4096_var_abs_rel_err_h4": h4["mc_convergence"]["s4096"]["var_abs_rel_err_mean"],
            "conv_s4096_fano_abs_rel_err_h4": h4["mc_convergence"]["s4096"]["fano_abs_rel_err_mean"],
            "analytic_pooled_mean_h8": h8["analytic"]["pooled_mean"],
            "analytic_pooled_var_h8": h8["analytic"]["pooled_var"],
            "analytic_fano_h8": h8["analytic"]["pooled_fano"],
            "empirical_mean_h8": h8["empirical"]["mean"],
            "empirical_var_h8": h8["empirical"]["var"],
            "empirical_fano_h8": h8["empirical"]["fano"],
            "std_resid_sq_h8": h8["analytic"]["std_resid_sq_mean"],
            "mc_fano_h8": h8["mc_baseline"]["fano_mean_over_origins"],
            "mc_fano_rel_err_h8": h8["mc_baseline"]["fano_rel_err_mean"],
            "mc_mean_rel_err_h8": h8["mc_baseline"]["conditional_mean_rel_err_mean"],
            "mc_var_rel_err_h8": h8["mc_baseline"]["conditional_var_rel_err_mean"],
            "lognormal_fraction_mean_h8": h8["variance_components"]["lognormal_fraction_mean"],
            "linearization_rel_diff_mean_h8": h8["variance_components"]["linearization_rel_diff_mean"],
            "grid_tail_mass_200_h8": h8["tail"]["grid_tail_mass_at_n_grid_mean"],
            "conv_s4096_mean_abs_rel_err_h8": h8["mc_convergence"]["s4096"]["mean_abs_rel_err_mean"],
            "conv_s4096_var_abs_rel_err_h8": h8["mc_convergence"]["s4096"]["var_abs_rel_err_mean"],
            "conv_s4096_fano_abs_rel_err_h8": h8["mc_convergence"]["s4096"]["fano_abs_rel_err_mean"],
            "decoder_integrated_converged": di["converged"],
            "decoder_integrated_n_iter": di["n_iter"],
            "decoder_delta_a": di["delta_a"],
            "decoder_delta_w_l2": di["delta_w_l2"],
            "decoder_delta_std_resid_sq_all": di["delta_std_resid_sq_all"],
            "decoder_integrated_std_resid_sq_h4": h4["decoder_integrated"]["std_resid_sq_mean"],
            "decoder_integrated_std_resid_sq_h8": h8["decoder_integrated"]["std_resid_sq_mean"],
        })
    return rows


def _build_score(cells: dict[str, dict]) -> dict:
    _, proto_info = verify_protocol()
    rows = [_main_row(cells[a]) for a in ANIMALS]
    # Deterministic unweighted cohort means over the six animals for numeric columns.
    numeric_keys = [
        k for k, v in rows[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    cohort_means = {
        k: float(np.mean([float(r[k]) for r in rows])) for k in numeric_keys
    }
    cells_meta = {}
    for a in ANIMALS:
        path = _cell_path(a)
        cells_meta[a] = {
            "cell_path": str(path.relative_to(contract.ROOT)),
            "cell_sha256": _sha_file(path),
        }
    priority = {}
    for a in PRIORITY_ANIMALS:
        cell = cells[a]
        priority[a] = {
            "animal": a,
            "main": _main_row(cell),
            "gates": cell["gates"],
            "gate_details": cell["gate_details"],
            "overall": cell["overall"],
            "stationary_summary": cell["stationary_summary"],
            "decoder_integration_summary": cell["decoder_integration_summary"],
            "probe_rows_h4_h8": _priority_probe_rows(cell),
        }
    return {
        "schema": SCORE_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "scored": False,
        "promotion": "none",
        "animals_order": list(ANIMALS),
        "priority_animals": list(PRIORITY_ANIMALS),
        "independence": {
            "overlap_with_7_panel": [],
            "same_public_release_as_7_panel": True,
            "same_animals_as_p1_external_mouse_replication": True,
            "independent_cohort_replication_claim": False,
        },
        "cells": cells_meta,
        "table": rows,
        "cohort_means": cohort_means,
        "priority_summary": priority,
    }


def aggregate() -> dict:
    cells = _load_cells()
    _require(
        all(all(cell["gates"].values()) for cell in cells.values()),
        "cannot aggregate: not all cells pass gates",
    )
    score = _build_score(cells)
    _write_json(contract.ROOT / SCORE_PATH, score)
    print(json.dumps({
        "score_path": SCORE_PATH,
        "animals": list(ANIMALS),
        "gates_all_pass": True,
        "priority_animals": list(PRIORITY_ANIMALS),
        "cohort_means_h4_analytic_fano": score["cohort_means"]["h4_analytic_fano"],
        "cohort_means_h4_mc_fano": score["cohort_means"]["h4_mc_fano"],
        "cohort_means_h4_empirical_fano": score["cohort_means"]["h4_empirical_fano"],
        "cohort_means_h4_std_resid_sq": score["cohort_means"]["h4_std_resid_sq"],
    }, indent=1))
    return score


def _canonical_equal(a: Any, b: Any) -> bool:
    return json.dumps(_json_native(a), sort_keys=True, allow_nan=False) == json.dumps(
        _json_native(b), sort_keys=True, allow_nan=False
    )


def validate() -> dict:
    proto, proto_info = verify_protocol()
    cells = _load_cells()
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.is_file(), f"score missing: {SCORE_PATH}")
    saved = json.loads(score_path.read_text())
    recalc = _build_score(cells)
    score_matches = bool(_canonical_equal(saved, recalc))
    cell_flags_ok = bool(all(
        c.get("scored") is False
        and c.get("promotion") == "none"
        and c.get("schema") == CELL_SCHEMA
        and c.get("protocol_sha256") == PROTOCOL_SHA256
        and c.get("protocol_recalculated_sha256") == proto_info["protocol_recalculated_sha256"]
        and c.get("design_doc_sha256") == proto_info["design_doc_sha256"]
        for c in cells.values()
    ))
    cells_gates_ok = bool(all(all(c["gates"].values()) for c in cells.values()))
    score_flags_ok = bool(
        saved.get("schema") == SCORE_SCHEMA
        and saved.get("scored") is False
        and saved.get("promotion") == "none"
        and saved.get("protocol_sha256") == PROTOCOL_SHA256
        and saved.get("protocol_recalculated_sha256") == proto_info["protocol_recalculated_sha256"]
        and saved.get("design_doc_sha256") == proto_info["design_doc_sha256"]
    )
    cells_meta_ok = bool(
        all(
            saved.get("cells", {}).get(a, {}).get("cell_sha256") == _sha_file(_cell_path(a))
            for a in ANIMALS
        )
    )
    checks = {
        "G-PROTO": bool(proto_info["pass"]),
        "references_mismatch_zero": bool(proto_info["references_mismatch_count"] == 0),
        "protocol_sha_constant": bool(proto_info["protocol_recalculated_sha256"] == PROTOCOL_SHA256),
        "cells_present": bool(set(cells) == set(ANIMALS)),
        "cell_flags_ok": cell_flags_ok,
        "cells_gates_all_pass": cells_gates_ok,
        "score_flags_ok": score_flags_ok,
        "score_schema_ok": bool(saved.get("schema") == SCORE_SCHEMA),
        "score_recalculated_matches": score_matches,
        "score_cells_sha_ok": cells_meta_ok,
    }
    all_pass = bool(all(checks.values()))
    validation = {
        "schema": VALIDATION_SCHEMA,
        "scored": False,
        "promotion": "none",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "score_path": SCORE_PATH,
        "score_sha256": _sha_file(score_path),
        "animals_order": list(ANIMALS),
        "cells": {
            a: {
                "cell_path": str(_cell_path(a).relative_to(contract.ROOT)),
                "cell_sha256": _sha_file(_cell_path(a)),
                "gates": cells[a]["gates"],
                "scored": cells[a]["scored"],
                "promotion": cells[a]["promotion"],
            }
            for a in ANIMALS
        },
        "checks": checks,
        "references_mismatch_count": proto_info["references_mismatch_count"],
        "gate_summary": {
            "all_cells_gates": {
                a: cells[a]["gates"] for a in ANIMALS
            },
            "all_gate_details": {
                a: {
                    k: cells[a]["gate_details"].get(k)
                    for k in (
                        "causal_worst_abs_diff",
                        "nlb_max_abs_diff",
                        "repro_max_abs_diff",
                        "max_spectral_radius_A",
                        "pmf_row_sum_max_abs_dev",
                        "P_h_min_eig",
                        "cov_decomp_max_rel_residual",
                        "lyapunov_rel_residual",
                        "integrated_num_pass",
                        "all_scalars_finite",
                    )
                }
                for a in ANIMALS
            },
        },
        "all_pass": all_pass,
    }
    _write_json(contract.ROOT / VALIDATION_PATH, validation)
    print(json.dumps({
        "validation_path": VALIDATION_PATH,
        "checks": checks,
        "all_pass": all_pass,
    }, indent=1))
    _require(all_pass, f"validation failed: {checks}")
    return validation


def check() -> dict:
    proto, info = verify_protocol()
    out = {
        "scored": False,
        "promotion": "none",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": info["design_doc_sha256"],
        "checks": info["checks"],
        "pass": info["pass"],
        "references_mismatch_count": info["references_mismatch_count"],
        "reference_mismatches": info["reference_mismatches"],
        "animals_order": list(proto.get("animals_order", [])),
        "gates_expected": list(proto.get("gates", {}).keys()),
        "p1_cells_present": sorted(proto.get("model", {}).get("p1_cells", {}).keys()),
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    _require(info["pass"], f"protocol checks failed: {info['checks']}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-A Poisson-lognormal moment audit")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p_cell = sub.add_parser("animal-cell")
    p_cell.add_argument("animal")
    sub.add_parser("aggregate")
    sub.add_parser("validate")
    args = parser.parse_args()
    try:
        if args.cmd == "check":
            check()
        elif args.cmd == "animal-cell":
            run_animal_cell(args.animal)
        elif args.cmd == "aggregate":
            aggregate()
        elif args.cmd == "validate":
            validate()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
