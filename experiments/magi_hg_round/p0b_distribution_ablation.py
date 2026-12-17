"""P0-B paired predictive-distribution ablation S0-S4 across six mice.

Protocol: results/magi_hg/p0b_distribution_ablation_protocol.json (frozen).
Design: docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md section 3.

Scoring layer only; no state-transition (A,Q) or generative-law modification is
claimed by S3/S4 calibration.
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
from scipy.spatial.distance import pdist
from scipy.special import erfc, gammaln, gammainc, logsumexp, roots_hermite

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds as m6
from experiments.magi_hg_round import p1_external_mouse_replication as p1
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import p2_obs_scaling as po

PROTOCOL_PATH = "results/magi_hg/p0b_distribution_ablation_protocol.json"
PROTOCOL_SHA256 = "cf9e1ea926edcef853ee285572745e8cdaec7a4417cded02fbfaa96786adcebc"
CELL_DIR = "results/magi_hg/p0b_distribution_ablation_cells"
SCORE_PATH = "results/magi_hg/p0b_distribution_ablation_score.json"
VALIDATION_PATH = "results/magi_hg/p0b_distribution_ablation_validation.json"
PROTOCOL_SCHEMA = "magi_hg.p0b_distribution_ablation.protocol.v1"
CELL_SCHEMA = "magi_hg.p0b_distribution_ablation.cell.v1"
SCORE_SCHEMA = "magi_hg.p0b_distribution_ablation.score.v1"
VALIDATION_SCHEMA = "magi_hg.p0b_distribution_ablation.validation.v1"
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"
DESIGN_DOC_SHA256 = "71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc"

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
PRIORITY_ANIMALS = ("CSH_ZAD_029", "KS094")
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
S3_TRAIN_ORIGINS = tuple(200 + 4 * i for i in range(60))
S3_TRAIN_HORIZON = 4
S3_S_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
S3_TIE_TOL = 1e-12
TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
COVERAGE_LEVELS = (0.5, 0.9)
NLL_FLOOR = 1e-300
ENTROPY_FLOOR = 1e-300
LOG_NLL_FLOOR = math.log(NLL_FLOOR)

QUAD_LO = math.log(1e-8)
QUAD_HI = math.log(500.0)
QUAD_N_NODES = 987
QUAD_U = np.linspace(QUAD_LO, QUAD_HI, QUAD_N_NODES)
QUAD_DU = float(QUAD_U[1] - QUAD_U[0])
QUAD_W = np.full(QUAD_N_NODES, QUAD_DU, dtype=np.float64)
QUAD_W[0] *= 0.5
QUAD_W[-1] *= 0.5
QUAD_LOGW = np.log(QUAD_W)
QUAD_EXPU = np.exp(QUAD_U)
QUAD_Y = np.arange(N_GRID, dtype=np.float64)
GAMMALN_Y = gammaln(np.arange(N_GRID + 1, dtype=np.float64) + 1.0)
QUAD_POIS_MAT = np.exp(np.clip(
    QUAD_Y[None, :] * QUAD_U[:, None] - QUAD_EXPU[:, None] - GAMMALN_Y[None, :N_GRID],
    -745.0, 700.0,
))

JOINT_H = 4
S_PRED_DRAWS = 2048
S_ENERGY_DRAWS = 256
JOINT_ETA_CLIP = 30.0
COEXCEED_THRESHOLDS = (10, 20, 50)
CAUSAL_ORIGINS = (480, 576, 668)
NLB_SEED = 991
NLB_KEYS = ("A", "Q", "C", "b", "mu0", "V0")
P1_SEED_PREFIX = "magi_hg.p1_external_mouse_replication.v1|"
P0B_SEED_PREFIX = "magi_hg.p0b_distribution_ablation.v1|"

REPRO_TOL = 1e-8
SPECTRAL_TOL = 1e-9
PMF_ROW_TOL = 1e-8
EIG_TOL = 1e-9
RESID_TOL = 1e-8
TINY = 1e-300

ARM_ORDER = ("S0", "S1", "S2", "S3", "S4", "S4_uncal")
JOINT_METRIC_KEYS = (
    "cov_rel_frob", "corr_rel_frob", "trace_ratio",
    "offdiag_abs_mean_pred", "offdiag_abs_mean_emp",
    "energy_score_1s", "energy_score_ind_1s", "energy_dependence_skill",
)
SCALAR_SUMMARY_KEYS = (
    "nll_mean_over_origins",
    "entropy_mean_over_origins",
    "coverage_50_mean_over_origins",
    "coverage_90_mean_over_origins",
    "pit_mean_over_origins",
    "pit_var_over_origins",
    "pit_ks_over_origins",
    "conditional_mean_mean_over_origins",
    "conditional_var_mean_over_origins",
    "conditional_fano_mean_over_origins",
    "pooled_mean",
    "pooled_var",
    "pooled_fano",
    "tail_abs_diff_mean",
    "emp_mean",
    "emp_var",
    "emp_fano",
)


# ---------------------------------------------------------------------------
# Basic helpers and protocol verification
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(rel_path: str) -> dict:
    path = contract.ROOT / rel_path
    _require(path.is_file(), f"missing file: {rel_path}")
    return json.loads(path.read_text())


def _canonical_equal(a: Any, b: Any) -> bool:
    return json.dumps(_json_native(a), sort_keys=True, allow_nan=False) == json.dumps(
        _json_native(b), sort_keys=True, allow_nan=False
    )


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
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    return obj


def _write_json(rel_path: str, obj: Any) -> None:
    path = contract.ROOT / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_native(obj), indent=1, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload)
    tmp.replace(path)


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


def _p0b_seed(*parts: Any) -> int:
    payload = P0B_SEED_PREFIX + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def _safe_div(num: Any, den: Any) -> np.ndarray:
    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    out = np.zeros(np.broadcast_shapes(num_a.shape, den_a.shape), dtype=np.float64)
    ok = np.abs(den_a) > 1e-15
    np.divide(num_a, den_a, out=out, where=ok)
    return out


def _ks_uniform(vals: np.ndarray) -> float:
    n = int(vals.size)
    s = np.sort(np.asarray(vals, dtype=np.float64))
    i = np.arange(1, n + 1, dtype=np.float64)
    return float(max(np.max(i / n - s), np.max(s - (i - 1.0) / n)))


def verify_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.is_file(), f"missing protocol: {PROTOCOL_PATH}")
    proto_bytes = path.read_bytes()
    proto_sha = _sha256_bytes(proto_bytes)
    proto = json.loads(proto_bytes.decode("utf-8"))
    geometry = proto.get("geometry", {})
    model = proto.get("model", {})
    arms = proto.get("arms", {})
    branches = proto.get("branches", {})
    gates = proto.get("gates", {})
    references = proto.get("references", {})
    independence = proto.get("independence", {})
    quadrature = geometry.get("quadrature", {})
    checks = {
        "schema": proto.get("schema") == PROTOCOL_SCHEMA,
        "physical_sha": proto_sha == PROTOCOL_SHA256,
        "design_doc": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha": proto.get("design_doc_sha256") == DESIGN_DOC_SHA256,
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
        "animals_order": tuple(proto.get("animals_order", [])) == ANIMALS,
        "animals_keys": set(proto.get("animals", {}).keys()) == set(ANIMALS),
        "independence": {
            "overlap_with_7_panel": independence.get("overlap_with_7_panel") == [],
            "same_animals_as_p1_external_mouse_replication": independence.get("same_animals_as_p1_external_mouse_replication") is True,
            "same_animals_as_p0a_moment_audit": independence.get("same_animals_as_p0a_moment_audit") is True,
            "independent_cohort_replication_claim": independence.get("independent_cohort_replication_claim") is False,
            "new_laboratory_or_external_cohort_claim": independence.get("new_laboratory_or_external_cohort_claim") is False,
            "external_validation_claim": independence.get("external_validation_claim") is False,
            "same_public_release_as_7_panel": independence.get("same_public_release_as_7_panel") is True,
            "source_side_isolation_partition_claim": independence.get("source_side_isolation_partition_claim") is False,
            "m3_assay_score_reuse": independence.get("m3_assay_score_reuse") is False,
            "p2_obs_scaling_archive_rescored": independence.get("p2_obs_scaling_archive_rescored") is False,
            "same_cohort_different_endpoint_or_dimension_not_independent_replication": independence.get("same_cohort_different_endpoint_or_dimension_not_independent_replication") is True,
            "thresholds_pre_registered_no_post_hoc_adjustment": independence.get("thresholds_pre_registered_no_post_hoc_adjustment") is True,
        },
        "geometry": (
            int(geometry.get("bin_ms", -1)) == BIN_MS
            and float(geometry.get("dt", -1)) == DT
            and int(geometry.get("fit_bins", -1)) == FIT_BINS
            and int(geometry.get("eval_bins", -1)) == EVAL_BINS
            and int(geometry.get("total_bins", -1)) == TOTAL_BINS
            and int(geometry.get("horizon_bins", -1)) == HORIZON
            and int(geometry.get("h1s_bins", -1)) == H1S
            and int(geometry.get("h2s_bins", -1)) == H2S
            and int(geometry.get("origin_step_bins", -1)) == 4
            and int(geometry.get("n_origins", -1)) == N_ORIGINS
            and tuple(int(x) for x in geometry.get("origins_r0", [])) == ORIGINS
            and tuple(int(x) for x in geometry.get("probes", [])) == PROBES
            and tuple(int(x) for x in geometry.get("pool", [])) == POOL
            and int(geometry.get("n_grid", -1)) == N_GRID
            and int(geometry.get("mc_draws", -1)) == MC_DRAWS
            and int(geometry.get("mc_seed_base", -1)) == MC_SEED_BASE
            and int(geometry.get("mc_seed_stride", -1)) == MC_SEED_STRIDE
            and float(geometry.get("decoder_ridge", -1)) == DECODER_RIDGE
            and int(geometry.get("k_lat", -1)) == K_LAT
            and geometry.get("em_config") == EMCFG
            and float(geometry.get("eta_clip", -1)) == ETA_CLIP
            and tuple(int(x) for x in geometry.get("s3_train_origins_r0", [])) == S3_TRAIN_ORIGINS
            and int(geometry.get("s3_train_horizon", -1)) == S3_TRAIN_HORIZON
            and tuple(float(x) for x in geometry.get("s3_s_grid", [])) == S3_S_GRID
            and float(geometry.get("s3_tie_tol", -1)) == S3_TIE_TOL
            and tuple(int(x) for x in geometry.get("tail_thresholds", [])) == TAIL_THRESHOLDS
            and tuple(float(x) for x in geometry.get("coverage_levels", [])) == COVERAGE_LEVELS
            and float(geometry.get("nll_floor", -1)) == NLL_FLOOR
            and float(geometry.get("entropy_floor", -1)) == ENTROPY_FLOOR
        ),
        "quadrature": (
            abs(float(quadrature.get("log_lambda_min", 99)) - QUAD_LO) <= 1e-15
            and abs(float(quadrature.get("log_lambda_max", 99)) - QUAD_HI) <= 1e-15
            and abs(float(quadrature.get("max_step", -1)) - 0.025) <= 1e-15
            and int(quadrature.get("n_nodes", -1)) == QUAD_N_NODES
            and int(quadrature.get("n_nodes", -1)) == len(QUAD_U)
            and isinstance(quadrature.get("lower_tail_at_y0"), str)
            and len(quadrature.get("lower_tail_at_y0", "")) > 0
            and isinstance(quadrature.get("terminal_mass"), str)
            and len(quadrature.get("terminal_mass", "")) > 0
        ),
        "model": (
            model.get("kind") == "poisson_plds"
            and model.get("seed_prefix") == P1_SEED_PREFIX
            and int(model.get("filter_steps", -1)) == max(ORIGINS)
            and int(model.get("decoder_fit_window_bins", -1)) == FIT_BINS
            and float(model.get("decoder_ridge", -1)) == DECODER_RIDGE
            and model.get("decoder_source") == "p2_obs_scaling.fit_probe_decoders(ms[:440], hist_full[:440], probes, 0.25)"
            and float(model.get("repro_tol", -1)) == REPRO_TOL
            and tuple(model.get("repro_check_fields", [])) == (
                "seed", "em_iterations", "converged", "fit_loglik_laplace",
                "spectral_radius_A", "risk1_mean", "risk2_mean", "entropy1_mean",
            )
            and float(model.get("p1_joint_repro_tol", -1)) == REPRO_TOL
            and float(model.get("s2_p0a_tail_repro_tol", -1)) == REPRO_TOL
            and set(model.get("p1_cells", {}).keys()) == set(ANIMALS)
            and set(model.get("p0a_cells", {}).keys()) == set(ANIMALS)
        ),
        "arms_order": tuple(arms.get("order", [])) == ARM_ORDER,
        "arms_keys": all(arm in arms for arm in ARM_ORDER) and "common_mean" in arms and "joint_common" in arms,
        "branches": (
            int(branches.get("n_animals", -1)) == len(ANIMALS)
            and int(branches.get("threshold_animals", -1)) == 5
            and float(branches.get("threshold_cohort_mean", 99)) == 0.0
            and "latent_uncertainty_marginal" in branches
            and "shared_dependence_joint" in branches
            and "questions" in branches
        ),
        "gates_keys": set(gates.keys()) == {"G-CAUSAL", "G-DATA", "G-FIN", "G-NLB", "G-PROTO", "G-REPRO"},
        "joint_common": (
            int(arms.get("joint_common", {}).get("horizon_bins", -1)) == JOINT_H
            and int(arms.get("joint_common", {}).get("s_pred_draws", -1)) == S_PRED_DRAWS
            and int(arms.get("joint_common", {}).get("s_energy_draws", -1)) == S_ENERGY_DRAWS
            and float(arms.get("joint_common", {}).get("eta_clip", -1)) == JOINT_ETA_CLIP
        ),
        "references_nonempty": isinstance(references, dict) and len(references) > 0,
        "design_sha_written": proto.get("design_doc_sha256") == DESIGN_DOC_SHA256,
    }
    references_mismatches = []
    if isinstance(references, dict):
        for rel, expected in references.items():
            p = contract.ROOT / rel
            actual = _sha_file(p) if p.is_file() else None
            if actual != expected:
                references_mismatches.append({"path": rel, "expected": expected, "actual": actual})
    checks["references_mismatch_zero"] = len(references_mismatches) == 0
    if isinstance(checks["independence"], dict):
        checks["independence_all"] = all(bool(v) for v in checks["independence"].values())
    else:
        checks["independence_all"] = False
    info = {
        "pass": bool(all(bool(v) for k, v in checks.items() if k != "independence") and checks["independence_all"]),
        "checks": checks,
        "protocol_physical_sha256": proto_sha,
        "protocol_recalculated_sha256": proto_sha,
        "design_doc_sha256": proto.get("design_doc_sha256"),
        "references_count": len(references) if isinstance(references, dict) else 0,
        "references_mismatch_count": len(references_mismatches),
        "references_mismatches": references_mismatches[:10],
    }
    return proto, info


def check() -> dict:
    proto, info = verify_protocol()
    out = {
        "protocol": PROTOCOL_PATH,
        "schema": proto.get("schema"),
        "pass": info["pass"],
        "checks": info["checks"],
        "references_count": info["references_count"],
        "references_mismatch_count": info["references_mismatch_count"],
        "protocol_sha256": info["protocol_physical_sha256"],
        "animals": list(ANIMALS),
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    _require(info["pass"], f"protocol checks failed: {info['checks']}")
    return out


# ---------------------------------------------------------------------------
# Archived model loading and reproducibility checks
# ---------------------------------------------------------------------------
def _archive_p1_cell(proto: dict, animal: str) -> tuple[Path, dict]:
    rel = proto["model"]["p1_cells"][animal]["cell_path"]
    path = contract.ROOT / rel
    _require(path.is_file(), f"archived P1 cell missing: {rel}")
    return path, json.loads(path.read_text())


def _archive_p0a_cell(proto: dict, animal: str) -> tuple[Path, dict]:
    rel = proto["model"]["p0a_cells"][animal]["cell_path"]
    path = contract.ROOT / rel
    _require(path.is_file(), f"archived P0-A cell missing: {rel}")
    return path, json.loads(path.read_text())


def _load_air(animal: str, proto: dict) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    p1_proto, p1_info = p1.load_protocol()
    _require(p1_info.get("pass"), f"P1 protocol checks failed: {p1_info}")
    loaded = p1.load_animal_counts(p1_proto, animal)
    arch_path, arch_cell = _archive_p1_cell(proto, animal)
    archive = proto["model"]["p1_cells"][animal]
    p0a_path, p0a_cell = _archive_p0a_cell(proto, animal)
    p0a_archive = proto["model"]["p0a_cells"][animal]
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
        "p0a_cell_schema": p0a_cell.get("schema") == "magi_hg.p0a_moment_audit.cell.v1",
        "p0a_counts_sha": p0a_cell.get("source", {}).get("counts_sha256") == source.get("counts_sha256"),
        "p0a_tail_grid_present": all(
            str(probe) in p0a_cell.get("probes", {})
            for probe in PROBES
        ),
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
        "p0a_path": p0a_path,
        "p0a_cell": p0a_cell,
        "p0a_archive": p0a_archive,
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


# ---------------------------------------------------------------------------
# Model algebra and distribution helpers
# ---------------------------------------------------------------------------

def _projection_cov(C: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.einsum("mi,ij,mj->m", C, P, C)


def _chol_psd(P: np.ndarray) -> np.ndarray:
    Psym = m6._sym(P)
    try:
        return cholesky(Psym, lower=True)
    except Exception:
        return cholesky(m6._sym_floor(P, 1e-12), lower=True)


def _analytic_count_moments(eta: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
    """Frozen P0-A analytic Poisson-lognormal moments."""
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


def _moments_from_logmean_v(log_mean: np.ndarray, v_param: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean/var where log_mean is log E_lambda[lambda] (unclipped log dt term included)."""
    v_a = np.maximum(np.asarray(v_param, dtype=np.float64), 0.0)
    mean = DT * np.exp(np.clip(log_mean, -745.0, 700.0))
    em1 = np.expm1(v_a)
    pos = em1 > 0.0
    log_em1 = np.where(pos, np.log(np.where(pos, em1, 1.0)), 0.0)
    log_ln_var = 2.0 * math.log(DT) + 2.0 * np.asarray(log_mean, dtype=np.float64) + log_em1
    ln_var = np.where(pos, np.exp(np.clip(log_ln_var, -745.0, 700.0)), 0.0)
    return mean, mean + ln_var


def _finalize_from_first(first: np.ndarray) -> np.ndarray:
    first = np.array(first, dtype=np.float64, copy=True)
    ssum = first.sum(axis=-1)
    over = ssum > 1.0
    if np.any(over):
        denom = ssum[over].reshape((-1, 1)) if first.ndim >= 2 else ssum[over]
        first[over] = first[over] / denom
    first = np.maximum(first, 0.0)
    out = np.empty(first.shape[:-1] + (first.shape[-1] + 1,), dtype=np.float64)
    out[..., :N_GRID] = first
    out[..., N_GRID] = np.maximum(1.0 - first.sum(axis=-1), 0.0)
    return out



def _poisson_first(mu: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    log_mu = np.log(np.maximum(mu_a, TINY))
    logp = (
        QUAD_Y[None, :] * log_mu[..., None]
        - mu_a[..., None]
        - GAMMALN_Y[None, :N_GRID]
    )
    return np.exp(np.clip(logp, -745.0, 700.0))


def _poisson_grid_pmf(mu: np.ndarray) -> np.ndarray:
    return _finalize_from_first(_poisson_first(mu))


def _poisson_point_logprob(mu: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    log_mu = np.log(np.maximum(mu_a, TINY))
    logp = y_a * log_mu - mu_a - gammaln(y_a + 1.0)
    return np.maximum(logp, LOG_NLL_FLOOR)


def _nb_grid_pmf(mu: np.ndarray, vp: np.ndarray) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    vp_a = np.asarray(vp, dtype=np.float64)
    shape = mu_a.shape
    m_flat = mu_a.reshape(-1)
    v_flat = vp_a.reshape(-1)
    out = np.zeros((m_flat.size, N_GRID + 1), dtype=np.float64)
    pos = v_flat > 0.0
    neg = ~pos
    if np.any(neg):
        out[neg] = _poisson_grid_pmf(m_flat[neg])
    if np.any(pos):
        mu_p = np.maximum(m_flat[pos], TINY)
        vp_p = v_flat[pos]
        r = np.where(
            vp_p <= 700.0,
            1.0 / np.expm1(np.minimum(vp_p, 700.0)),
            1e-300,
        )
        log_mu = np.log(mu_p)
        log_r = np.log(r)
        log_rm = np.logaddexp(log_r, log_mu)
        log_p = log_r - log_rm
        log_1mp = log_mu - log_rm
        ar = np.arange(N_GRID, dtype=np.float64)[None, :]
        cs = np.cumsum(np.log(r[:, None] + ar), axis=1)
        logpoch = np.concatenate(
            [np.zeros((r.size, 1), dtype=np.float64), cs[:, : N_GRID - 1]],
            axis=1,
        )
        logpmf = (
            logpoch
            - GAMMALN_Y[None, :N_GRID]
            + (r * log_p)[:, None]
            + QUAD_Y[None, :] * log_1mp[:, None]
        )
        first = np.exp(np.clip(logpmf, -745.0, 700.0))
        out[pos] = _finalize_from_first(first)
    return out.reshape(shape + (N_GRID + 1,))


def _quadrature_pmf_grid(mu_eta: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Log-rate uniform trapezoid quadrature for calibrated Poisson-lognormal pmf."""
    me_flat = np.asarray(mu_eta, dtype=np.float64).reshape(-1)
    v_flat = np.asarray(v, dtype=np.float64).reshape(-1)
    shape = np.asarray(mu_eta).shape
    out = np.zeros((me_flat.size, N_GRID + 1), dtype=np.float64)
    pos = v_flat > 0.0
    neg = ~pos
    if np.any(neg):
        # Poisson limit with mean exp(mu_eta) (mu_eta already includes log dt)
        lam_neg = np.exp(np.clip(me_flat[neg], -745.0, 700.0))
        out[neg] = _poisson_grid_pmf(lam_neg)
    if np.any(pos):
        me = me_flat[pos]
        vv = v_flat[pos]
        sd = np.sqrt(vv)
        diff = (QUAD_U[None, :] - me[:, None]) / sd[:, None]
        log_prior = -0.5 * diff * diff - np.log(sd[:, None]) - 0.5 * math.log(2.0 * math.pi)
        prior = np.exp(log_prior)
        pw = prior * QUAD_W[None, :]
        first = pw @ QUAD_POIS_MAT
        tail0 = 0.5 * erfc((me - QUAD_LO) / (sd * math.sqrt(2.0)))
        first[:, 0] += tail0
        row = _finalize_from_first(first)
        out[pos] = row
    return out.reshape(shape + (N_GRID + 1,))


def _quadrature_point_logprob(mu_eta: np.ndarray, v: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
    me_flat = np.asarray(mu_eta, dtype=np.float64).reshape(-1)
    v_flat = np.asarray(v, dtype=np.float64).reshape(-1)
    y_flat = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    logp = np.empty(me_flat.size, dtype=np.float64)
    pos = v_flat > 0.0
    neg = ~pos
    if np.any(neg):
        lam = np.exp(np.clip(me_flat[neg], -745.0, 700.0))
        logp[neg] = _poisson_point_logprob(lam, y_flat[neg])
    if np.any(pos):
        me = me_flat[pos]
        vv = v_flat[pos]
        yy = y_flat[pos]
        sd = np.sqrt(vv)
        diff = (QUAD_U[None, :] - me[:, None]) / sd[:, None]
        log_prior = -0.5 * diff * diff - np.log(sd[:, None]) - 0.5 * math.log(2.0 * math.pi)
        log_pois = (
            yy[:, None] * QUAD_U[None, :]
            - QUAD_EXPU[None, :]
            - gammaln(yy[:, None] + 1.0)
        )
        terms = log_prior + log_pois + QUAD_LOGW[None, :]
        log_main = logsumexp(terms, axis=1)
        p_main = np.exp(log_main)
        tail0 = 0.5 * erfc((me - QUAD_LO) / (sd * math.sqrt(2.0)))
        p0 = np.where(yy == 0.0, p_main + tail0, p_main)
        p0 = np.clip(p0, TINY, 1.0)
        logp[pos] = np.maximum(np.log(p0), LOG_NLL_FLOOR)
    return logp


def _propagate_filter_arrays(
    ms: np.ndarray,
    Ps: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
    a: np.ndarray,
    origins: tuple[int, ...],
    horizon: int,
    track_eig: bool = False,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    O = len(origins)
    m = W.shape[0]
    eta = np.empty((O, horizon, m), dtype=np.float64)
    vp_raw = np.empty((O, horizon, m), dtype=np.float64)
    min_eig = float("inf") if track_eig else None
    for oi, r0 in enumerate(origins):
        r0 = int(r0)
        m_pred = np.asarray(ms[r0 - 1], dtype=np.float64).copy()
        P_pred = m6._sym(np.asarray(Ps[r0 - 1], dtype=np.float64))
        for hi in range(horizon):
            m_pred = A @ m_pred
            P_pred = m6._sym(A @ P_pred @ A.T + Q)
            if track_eig:
                min_eig = min(min_eig, float(np.min(np.linalg.eigvalsh(P_pred))))
            eta[oi, hi] = a + W @ m_pred
            vp_raw[oi, hi] = _projection_cov(W, P_pred)
    return eta, vp_raw, min_eig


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
) -> np.ndarray:
    """Exact P0-A / p2 shared-latent draw procedure; returns lam (H,S,m)."""
    rng = m6._make_rng(seed)
    m_cur = np.asarray(m_o, dtype=np.float64).copy()
    P_cur = m6._sym_floor(np.asarray(P_o, dtype=np.float64), 1e-12)
    d = int(A.shape[0])
    m = int(W.shape[0])
    lam_out = np.empty((horizon, S, m), dtype=np.float64)
    for hi in range(horizon):
        m_cur, P_cur = m6._propagate_gaussian(m_cur, P_cur, A, Q, 1)
        P_sym = m6._sym(P_cur)
        try:
            L = np.linalg.cholesky(P_sym)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(m6._sym_floor(P_cur, 1e-12))
        z = rng.standard_normal((S, d))
        eta = (m_cur @ W.T + a)[None, :] + z @ (W @ L).T
        lam_out[hi] = DT * m6._safe_exp(eta)
    return lam_out


# ---------------------------------------------------------------------------
# S3 fit-window calibration
# ---------------------------------------------------------------------------

def _select_s3_scales(
    animal: str,
    eta_train: np.ndarray,
    vp_train: np.ndarray,
    obs_train: np.ndarray,
) -> dict:
    """Select per-probe variance scale s_i using fit-window origins only."""
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    _require(
        eta_train.shape == (len(S3_TRAIN_ORIGINS), S3_TRAIN_HORIZON, len(PROBES)),
        f"eta_train shape: {eta_train.shape}",
    )
    _require(vp_train.shape == eta_train.shape, f"vp_train shape: {vp_train.shape}")
    _require(obs_train.shape == eta_train.shape, f"obs_train shape: {obs_train.shape}")
    log_dt = math.log(DT)
    vp_train = np.maximum(vp_train, 0.0)
    selected = []
    per_probe = {}
    target_bins_min = int(S3_TRAIN_ORIGINS[0])
    target_bins_max = int(S3_TRAIN_ORIGINS[-1] + S3_TRAIN_HORIZON - 1)
    for ui, probe in enumerate(PROBES):
        eb = eta_train[:, :, ui]
        vp = vp_train[:, :, ui]
        yy = obs_train[:, :, ui].astype(np.float64)
        mu_tr, _ = _analytic_count_moments(eb, vp)
        nll_by_s = []
        for s in S3_S_GRID:
            if s == 0.0:
                logp = _poisson_point_logprob(mu_tr, yy)
            else:
                mu_eta = log_dt + eb - 0.5 * (s - 1.0) * vp
                logp = _quadrature_point_logprob(mu_eta, s * vp, yy)
            nll_by_s.append(float(np.mean(-logp)))
        best_idx = 0
        best_val = nll_by_s[0]
        for idx in range(1, len(S3_S_GRID)):
            if nll_by_s[idx] < best_val - S3_TIE_TOL:
                best_val = nll_by_s[idx]
                best_idx = idx
        best_s = float(S3_S_GRID[best_idx])
        selected.append(best_s)
        per_probe[str(probe)] = {
            "probe": int(probe),
            "s_selected": best_s,
            "selected_grid_index": int(best_idx),
            "train_nll_mean": float(best_val),
            "s_grid": [float(x) for x in S3_S_GRID],
            "train_nll_by_s": [float(x) for x in nll_by_s],
            "n_train_points": int(yy.size),
            "n_train_origins": int(len(S3_TRAIN_ORIGINS)),
            "train_horizon": int(S3_TRAIN_HORIZON),
        }
    s_vec = np.asarray(selected, dtype=np.float64)
    counts = {str(float(s)): int(np.sum(s_vec == s)) for s in S3_S_GRID}
    return {
        "s_selected_by_probe": selected,
        "s_selected_mean": float(np.mean(s_vec)),
        "s_selected_min": float(np.min(s_vec)),
        "s_selected_max": float(np.max(s_vec)),
        "grid_counts": counts,
        "n_zero": int(np.sum(s_vec == 0.0)),
        "n_one": int(np.sum(s_vec == 1.0)),
        "train_origins_r0": [int(x) for x in S3_TRAIN_ORIGINS],
        "train_horizon": int(S3_TRAIN_HORIZON),
        "bin_indexing": "zero_based_array_index_in_hist_full",
        "target_bin_min": target_bins_min,
        "target_bin_max": target_bins_max,
        "fit_window_last_bin": FIT_BINS - 1,
        "target_bin_min_1based": int(target_bins_min + 1),
        "target_bin_max_1based": int(target_bins_max + 1),
        "fit_window_last_bin_1based": int(FIT_BINS),
        "all_target_bins_in_fit_window": bool(target_bins_max <= FIT_BINS - 1),
        "no_eval_window_data_used": bool(target_bins_max <= FIT_BINS - 1),
        "selected_in_frozen_grid": bool(all(s in S3_S_GRID for s in selected)),
        "tie_tol": S3_TIE_TOL,
        "per_probe": per_probe,
    }


def _sample_nb_draws(rng: np.random.Generator, mu: np.ndarray, vp: np.ndarray, S: int) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=np.float64)
    vp_a = np.asarray(vp, dtype=np.float64)
    m = mu_a.size
    out = np.zeros((S, m), dtype=np.float64)
    pos = vp_a > 0.0
    if np.any(pos):
        r = 1.0 / np.expm1(vp_a[pos])
        p = r / (r + np.maximum(mu_a[pos], TINY))
        valid = p > 1e-280
        if np.any(valid):
            idx = np.flatnonzero(pos)[valid]
            out[:, idx] = rng.negative_binomial(
                r[valid][None, :], p[valid][None, :], size=(S, int(valid.sum()))
            ).astype(np.float64)
        if np.any(~valid):
            idx2 = np.flatnonzero(pos)[~valid]
            out[:, idx2] = rng.poisson(mu_a[idx2][None, :], size=(S, int((~valid).sum()))).astype(np.float64)
    neg = ~pos
    if np.any(neg):
        idx = np.flatnonzero(neg)
        out[:, idx] = rng.poisson(mu_a[idx][None, :], size=(S, len(idx))).astype(np.float64)
    return out


def _empirical_moments(obs_future: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    emp_mean = np.mean(obs_future, axis=0)
    emp_var = np.var(obs_future, axis=0, ddof=1)
    emp_fano = _safe_div(emp_var, emp_mean)
    return emp_mean, emp_var, emp_fano


def _arm_metrics_by_probe_horizon(
    arm: str,
    pmf: np.ndarray,
    obs_future: np.ndarray,
    pit_u: np.ndarray,
    mu_common: np.ndarray,
    cond_var: np.ndarray,
    emp_mean: np.ndarray,
    emp_var: np.ndarray,
    emp_fano: np.ndarray,
) -> tuple[dict, dict]:
    O, H, m, _ = pmf.shape
    obs_idx = np.minimum(obs_future, N_GRID).astype(np.int64)
    probs = np.take_along_axis(pmf, obs_idx[..., None], axis=-1)[..., 0]
    nll = -np.log(np.maximum(probs, NLL_FLOOR))
    nll_mean = np.mean(nll, axis=0)
    entropy = -np.sum(pmf * np.log(np.maximum(pmf, ENTROPY_FLOOR)), axis=-1)
    entropy_mean = np.mean(entropy, axis=0)
    cdf = np.cumsum(pmf, axis=-1)
    coverage = {}
    for level in COVERAGE_LEVELS:
        alpha = (1.0 - level) / 2.0
        L = np.argmax(cdf >= alpha, axis=-1)
        U = np.argmax(cdf >= 1.0 - alpha, axis=-1)
        covered = ((L <= obs_idx) & (obs_idx <= U)).astype(np.float64)
        coverage[level] = np.mean(covered, axis=0)
    F_prev = np.concatenate(
        [np.zeros(cdf.shape[:-1] + (1,), dtype=np.float64), cdf[..., :-1]],
        axis=-1,
    )
    F_prev_obs = np.take_along_axis(F_prev, obs_idx[..., None], axis=-1)[..., 0]
    pit_vals = np.clip(F_prev_obs + pit_u * probs, 0.0, 1.0)
    pit_mean = np.mean(pit_vals, axis=0)
    pit_var = np.var(pit_vals, axis=0, ddof=0)
    tail_pred = np.empty((H, m, len(TAIL_THRESHOLDS)), dtype=np.float64)
    tail_emp = np.empty((H, m, len(TAIL_THRESHOLDS)), dtype=np.float64)
    for ki in range(len(TAIL_THRESHOLDS)):
        k = TAIL_THRESHOLDS[ki]
        tail_probs = 1.0 - cdf[..., k - 1]
        tail_pred[:, :, ki] = np.mean(tail_probs, axis=0)
        tail_emp[:, :, ki] = np.mean((obs_future >= k).astype(np.float64), axis=0)
    tail_abs = np.abs(tail_pred - tail_emp)
    cond_mean_mean = np.mean(mu_common, axis=0)
    cond_var_mean = np.mean(cond_var, axis=0)
    cond_fano_mean = np.mean(_safe_div(cond_var, mu_common), axis=0)
    pooled_var = cond_var_mean + np.var(mu_common, axis=0, ddof=1)
    pooled_fano = _safe_div(pooled_var, cond_mean_mean)
    probes_payload: dict[str, dict] = {}
    for ui, probe in enumerate(PROBES):
        by_h: dict[str, dict] = {}
        for hi in range(H):
            h = hi + 1
            pit_u_vals = pit_vals[:, hi, ui]
            by_h[str(h)] = {
                "nll_mean_over_origins": float(nll_mean[hi, ui]),
                "entropy_mean_over_origins": float(entropy_mean[hi, ui]),
                "coverage_50_mean_over_origins": float(coverage[0.5][hi, ui]),
                "coverage_90_mean_over_origins": float(coverage[0.9][hi, ui]),
                "pit_mean_over_origins": float(pit_mean[hi, ui]),
                "pit_var_over_origins": float(pit_var[hi, ui]),
                "pit_ks_over_origins": _ks_uniform(pit_u_vals),
                "conditional_mean_mean_over_origins": float(cond_mean_mean[hi, ui]),
                "conditional_var_mean_over_origins": float(cond_var_mean[hi, ui]),
                "conditional_fano_mean_over_origins": float(cond_fano_mean[hi, ui]),
                "pooled_mean": float(cond_mean_mean[hi, ui]),
                "pooled_var": float(pooled_var[hi, ui]),
                "pooled_fano": float(pooled_fano[hi, ui]),
                "tail_pred_by_threshold": [float(x) for x in tail_pred[hi, ui]],
                "tail_emp_by_threshold": [float(x) for x in tail_emp[hi, ui]],
                "tail_abs_diff_by_threshold": [float(x) for x in tail_abs[hi, ui]],
                "tail_abs_diff_mean": float(np.mean(tail_abs[hi, ui])),
                "emp_mean": float(emp_mean[hi, ui]),
                "emp_var": float(emp_var[hi, ui]),
                "emp_fano": float(emp_fano[hi, ui]),
            }
        probes_payload[str(probe)] = {
            "probe": int(probe),
            "arm": arm,
            "by_horizon": by_h,
        }
    summary_by_probe = probes_payload
    tail_arrays = {
        "tail_pred": tail_pred,
        "tail_emp": tail_emp,
        "tail_abs": tail_abs,
    }
    return summary_by_probe, tail_arrays


def _joint_metrics_for_arm(
    arm: str,
    animal: str,
    hist_full: np.ndarray,
    ms: np.ndarray,
    Ps: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
    a: np.ndarray,
    mu_eval: np.ndarray,
    eta_eval: np.ndarray,
    v_eval: np.ndarray,
    s_vec: np.ndarray,
) -> dict:
    probes = list(PROBES)
    m = len(probes)
    k = int(A.shape[0])
    LQ = np.linalg.cholesky(Q)
    emp_vectors = np.stack(
        [hist_full[int(r0) : int(r0) + JOINT_H, probes].sum(axis=0) for r0 in ORIGINS],
        axis=0,
    ).astype(np.float64)
    cov_emp = np.cov(emp_vectors, rowvar=False, ddof=0)
    corr_emp = p1._corr_from_cov(cov_emp)
    fro_norm = float(np.linalg.norm(cov_emp, ord="fro"))
    corr_fro_norm = float(np.linalg.norm(corr_emp, ord="fro"))
    _require(fro_norm > 0.0 and corr_fro_norm > 0.0, "degenerate empirical covariance")
    sqrt_s = np.sqrt(np.maximum(s_vec, 0.0))
    log_dt = math.log(DT)
    # Co-exceedance empirical baseline
    emp_co_by_thr = []
    for c in COEXCEED_THRESHOLDS:
        ind = (emp_vectors >= c).astype(np.float64)
        mat = ind.T @ ind / float(len(ORIGINS))
        off_mean = float((mat.sum() - np.trace(mat)) / (m * (m - 1)))
        emp_co_by_thr.append(off_mean)
    if arm == "S2":
        seed = int(p1._seed_stream("joint", animal))
    else:
        seed = int(_p0b_seed("joint", arm, animal))
    rng = np.random.default_rng(seed)
    cov_pred_sum = np.zeros((m, m), dtype=np.float64)
    energy_joint = []
    energy_ind = []
    co_sum = np.zeros((len(COEXCEED_THRESHOLDS),), dtype=np.float64)
    for oi, r0 in enumerate(ORIGINS):
        r0 = int(r0)
        P0 = 0.5 * (
            np.asarray(Ps[r0 - 1], dtype=np.float64)
            + np.asarray(Ps[r0 - 1], dtype=np.float64).T
        )
        LP = p1._safe_chol(P0)
        if arm == "S2":
            z = np.asarray(ms[r0 - 1], dtype=np.float64)[None, :] + rng.standard_normal((S_PRED_DRAWS, k)) @ LP.T
            cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
            for _ in range(JOINT_H):
                z = z @ A.T + rng.standard_normal((S_PRED_DRAWS, k)) @ LQ.T
                eta = z @ W.T + a[None, :]
                mu_draw = DT * np.exp(np.clip(eta, -JOINT_ETA_CLIP, JOINT_ETA_CLIP))
                cum += rng.poisson(mu_draw).astype(np.float64)
        elif arm == "S0":
            cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
            for hi in range(JOINT_H):
                mu_h = mu_eval[oi, hi]
                cum += rng.poisson(mu_h[None, :], size=(S_PRED_DRAWS, m)).astype(np.float64)
        elif arm == "S1":
            cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
            for hi in range(JOINT_H):
                mu_h = mu_eval[oi, hi]
                vp_h = v_eval[oi, hi]
                cum += _sample_nb_draws(rng, mu_h, vp_h, S_PRED_DRAWS)
        elif arm == "S3":
            delta = rng.standard_normal((S_PRED_DRAWS, k)) @ LP.T
            cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
            corr_base = eta_eval[oi] - 0.5 * (s_vec[None, :] - 1.0) * v_eval[oi]
            for hi in range(JOINT_H):
                delta = delta @ A.T + rng.standard_normal((S_PRED_DRAWS, k)) @ LQ.T
                proj = delta @ W.T
                eta = corr_base[hi][None, :] + proj * sqrt_s[None, :]
                mu_draw = DT * np.exp(np.clip(eta, -JOINT_ETA_CLIP, JOINT_ETA_CLIP))
                cum += rng.poisson(mu_draw).astype(np.float64)
        elif arm == "S4":
            delta = np.einsum("skm,lk->slm", rng.standard_normal((S_PRED_DRAWS, k, m)), LP)
            cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
            corr_base = eta_eval[oi] - 0.5 * (s_vec[None, :] - 1.0) * v_eval[oi]
            for hi in range(JOINT_H):
                w = rng.standard_normal((S_PRED_DRAWS, k, m))
                delta = np.einsum("skm,lk->slm", delta, A) + np.einsum("skm,lk->slm", w, LQ)
                proj = np.einsum("skm,mk->sm", delta, W)
                eta = corr_base[hi][None, :] + proj * sqrt_s[None, :]
                mu_draw = DT * np.exp(np.clip(eta, -JOINT_ETA_CLIP, JOINT_ETA_CLIP))
                cum += rng.poisson(mu_draw).astype(np.float64)
        elif arm == "S4_uncal":
            delta = np.einsum("skm,lk->slm", rng.standard_normal((S_PRED_DRAWS, k, m)), LP)
            cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
            for hi in range(JOINT_H):
                w = rng.standard_normal((S_PRED_DRAWS, k, m))
                delta = np.einsum("skm,lk->slm", delta, A) + np.einsum("skm,lk->slm", w, LQ)
                proj = np.einsum("skm,mk->sm", delta, W)
                eta = eta_eval[oi, hi][None, :] + proj
                mu_draw = DT * np.exp(np.clip(eta, -JOINT_ETA_CLIP, JOINT_ETA_CLIP))
                cum += rng.poisson(mu_draw).astype(np.float64)
        else:
            raise RuntimeError(f"unknown joint arm: {arm}")
        cov_pred_sum += np.cov(cum, rowvar=False, ddof=0)
        draws = cum[:S_ENERGY_DRAWS]
        y = emp_vectors[oi]
        es_joint = float(
            np.linalg.norm(draws - y[None, :], axis=1).mean()
            - 0.5 * pdist(draws, metric="euclidean").mean()
        )
        ind = np.empty_like(draws)
        for j in range(m):
            ind[:, j] = draws[rng.permutation(S_ENERGY_DRAWS), j]
        es_ind = float(
            np.linalg.norm(ind - y[None, :], axis=1).mean()
            - 0.5 * pdist(ind, metric="euclidean").mean()
        )
        energy_joint.append(es_joint)
        energy_ind.append(es_ind)
        for ki, c in enumerate(COEXCEED_THRESHOLDS):
            ind_c = (cum >= c).astype(np.float64)
            mat = ind_c.T @ ind_c / float(S_PRED_DRAWS)
            co_sum[ki] += (mat.sum() - np.trace(mat)) / (m * (m - 1))
    cov_pred = cov_pred_sum / len(ORIGINS)
    corr_pred = p1._corr_from_cov(cov_pred)
    off = ~np.eye(m, dtype=bool)
    pred_co_by_thr = co_sum / len(ORIGINS)
    pred_co_by_thr_list = [float(x) for x in pred_co_by_thr]
    emp_co_by_thr_list = [float(x) for x in emp_co_by_thr]
    abs_diff_by_thr = [abs(p - e) for p, e in zip(pred_co_by_thr_list, emp_co_by_thr_list)]
    metrics = {
        "cov_rel_frob": float(np.linalg.norm(cov_pred - cov_emp, ord="fro") / fro_norm),
        "corr_rel_frob": float(np.linalg.norm(corr_pred - corr_emp, ord="fro") / corr_fro_norm),
        "trace_ratio": float(np.trace(cov_pred) / np.trace(cov_emp)),
        "offdiag_abs_mean_pred": float(np.abs(corr_pred[off]).mean()),
        "offdiag_abs_mean_emp": float(np.abs(corr_emp[off]).mean()),
        "energy_score_1s": float(np.mean(energy_joint)),
        "energy_score_ind_1s": float(np.mean(energy_ind)),
        "energy_dependence_skill": float(np.mean(energy_ind) - np.mean(energy_joint)),
    }
    _require(all(math.isfinite(float(v)) for v in metrics.values()), f"nonfinite joint metrics: {arm}")
    coexceed = {
        "thresholds": [int(x) for x in COEXCEED_THRESHOLDS],
        "n_probe_pairs": int(m * (m - 1) // 2),
        "pred_mean_over_pairs_by_threshold": pred_co_by_thr_list,
        "emp_mean_over_pairs_by_threshold": emp_co_by_thr_list,
        "abs_diff_by_threshold": abs_diff_by_thr,
        "pred_mean": float(np.mean(pred_co_by_thr_list)),
        "emp_mean": float(np.mean(emp_co_by_thr_list)),
        "abs_diff_mean": float(np.mean(abs_diff_by_thr)),
    }
    return {
        "arm": arm,
        "seed": int(seed),
        "metrics": metrics,
        "coexceed": coexceed,
        "cov_pred": cov_pred.tolist(),
        "cov_emp": cov_emp.tolist(),
        "corr_pred": corr_pred.tolist(),
        "corr_emp": corr_emp.tolist(),
    }


# ---------------------------------------------------------------------------
# Animal cell driver
# ---------------------------------------------------------------------------

def _cell_path(animal: str) -> Path:
    return contract.ROOT / CELL_DIR / f"{animal}_p0b_distribution_ablation_cell.json"


def run_animal_cell(animal: str) -> dict:
    proto, proto_info = verify_protocol()
    _require(proto_info["pass"], f"protocol checks failed: {proto_info['checks']}")
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    t_all = time.time()
    data = _load_air(animal, proto)
    _require(data["gdata_pass"], f"G-DATA failed: {data['source_checks']}")
    loaded = data["loaded"]
    arch_cell = data["arch_cell"]
    archive = data["archive"]
    p0a_cell = data["p0a_cell"]
    Y = np.asarray(loaded["Y"], dtype=np.int64)
    hist_full = Y.astype(np.float64)
    Yfit = hist_full[:FIT_BINS]
    t0 = time.time()
    full_seed = int(p1._seed_stream("fit", "full", animal))
    full_fit = p1._refit(Yfit, list(POOL), full_seed)
    fit_seconds = time.time() - t0
    full_fit_summary = _fit_summary_with_timing(full_fit, full_seed, fit_seconds)
    t0 = time.time()
    full_score = p1._score_subset(Y, list(POOL), full_fit)
    full_risk = p1._risk_summary(full_score)
    score_seconds = time.time() - t0
    params = full_fit["params"]
    A = np.asarray(params["A"], dtype=np.float64)
    Q_raw = np.asarray(params["Q"], dtype=np.float64)
    Q_calc = m6._sym_floor(Q_raw, 1e-12)
    C_pool = np.asarray(params["C"], dtype=np.float64)
    b_pool = np.asarray(params["b"], dtype=np.float64)
    mu0 = params.get("mu0")
    V0 = params.get("V0")
    ms = np.asarray(full_score["ms"], dtype=np.float64)
    Ps = np.asarray(full_score["Ps"], dtype=np.float64)
    _require(ms.shape[1:] == (K_LAT,), f"ms shape {ms.shape}")
    _require(Ps.shape[1:] == (K_LAT, K_LAT), f"Ps shape {Ps.shape}")
    _require(int(ms.shape[0]) >= max(ORIGINS) and int(Ps.shape[0]) >= max(ORIGINS),
             f"filter arrays shorter than origins: {ms.shape} {Ps.shape}")

    # P1 model/risk reproducibility
    repro_checks: dict[str, bool] = {}
    repro_diffs: dict[str, float] = {}
    archived_model = arch_cell["model_full"]
    for field in proto["model"]["repro_check_fields"]:
        if field in ("seed", "em_iterations", "converged"):
            ok = full_fit_summary.get(field) == archived_model.get(field)
            diff = 0.0 if ok else -1.0
        elif field in ("risk1_mean", "risk2_mean", "entropy1_mean"):
            rec = float(full_risk[field])
            arch = float(archive["risk_full"][field])
            diff = abs(rec - arch)
            ok = diff <= REPRO_TOL
        else:
            rec = float(full_fit_summary[field])
            arch = float(archived_model[field])
            diff = abs(rec - arch)
            ok = diff <= REPRO_TOL
        repro_checks[field] = bool(ok)
        repro_diffs[field] = float(diff)
    repro_max_diff = float(max(
        max(repro_diffs.values()) if repro_diffs else 0.0,
        0.0,
    ))
    p1_repro_pass = bool(all(repro_checks.values()))

    # Plugin decoders on fit window
    plugin_dec = po.fit_probe_decoders(ms[:FIT_BINS], hist_full[:FIT_BINS], list(PROBES), DT)
    plugin_a = np.asarray(plugin_dec["a"], dtype=np.float64)
    plugin_W = np.asarray(plugin_dec["W"], dtype=np.float64)
    score_dec = full_score["decoder"]
    decoder_plugin_match = float(max(
        float(np.max(np.abs(plugin_a - np.asarray(score_dec["a"], dtype=np.float64)))),
        float(np.max(np.abs(plugin_W - np.asarray(score_dec["W"], dtype=np.float64)))),
    ))
    decoder_plugin_match_zero = bool(decoder_plugin_match == 0.0)
    params_aug = dict(params)
    params_aug["C"] = plugin_W
    params_aug["b"] = plugin_a

    # Common analytic evaluation arrays
    eta_eval, v_raw_eval, min_P_h_eig = _propagate_filter_arrays(
        ms, Ps, A, Q_calc, plugin_W, plugin_a, ORIGINS, HORIZON, track_eig=True
    )
    mu_common, var_analytic = _analytic_count_moments(eta_eval, v_raw_eval)
    v_eval = np.maximum(v_raw_eval, 0.0)
    log_mean_orig = eta_eval + 0.5 * v_eval
    obs_future = np.stack(
        [hist_full[int(r0) : int(r0) + HORIZON, list(PROBES)] for r0 in ORIGINS],
        axis=0,
    ).astype(np.float64)
    emp_mean, emp_var, emp_fano = _empirical_moments(obs_future)

    # PIT uniforms shared across arms
    pit_u = np.empty((N_ORIGINS, HORIZON, len(PROBES)), dtype=np.float64)
    for oi in range(N_ORIGINS):
        for hi in range(HORIZON):
            for ui, probe in enumerate(PROBES):
                pit_u[oi, hi, ui] = np.random.default_rng(
                    _p0b_seed("pit", animal, oi, hi + 1, probe)
                ).random()

    # S0: fixed-mean Poisson
    pmf_S0 = _poisson_grid_pmf(mu_common)

    # S1: variance-matched NB
    pmf_S1 = _nb_grid_pmf(mu_common, v_eval)

    # S2: original frozen Poisson-lognormal PLDS mixture
    pmf_S2 = np.empty((N_ORIGINS, HORIZON, len(PROBES), N_GRID + 1), dtype=np.float64)
    s2_mc_mean_rel_dev = np.empty((N_ORIGINS, HORIZON, len(PROBES)), dtype=np.float64)
    s2_mc_mean_rel_dev_abs = np.empty_like(s2_mc_mean_rel_dev)
    base_pmf_match_max = 0.0
    base_pmf_row_sum_max = 0.0
    s2_seed_used = MC_SEED_BASE
    for oi, r0 in enumerate(ORIGINS):
        r0 = int(r0)
        seed = int(MC_SEED_BASE + oi * MC_SEED_STRIDE)
        if oi == 0:
            s2_seed_used = seed
        P_o_floor = m6._sym_floor(Ps[r0 - 1], 1e-12)
        lam = _compute_origin_draws(
            ms[r0 - 1], P_o_floor, A, Q_calc, plugin_W, plugin_a, seed, MC_DRAWS, HORIZON
        )
        mean_lam = np.mean(lam, axis=1)
        rel = np.abs(mean_lam / np.maximum(mu_common[oi], TINY) - 1.0)
        s2_mc_mean_rel_dev[oi] = mean_lam / np.maximum(mu_common[oi], TINY) - 1.0
        s2_mc_mean_rel_dev_abs[oi] = rel
        for hi in range(HORIZON):
            pmf = m6._mixture_pmf(lam[hi], None, N_GRID, "poisson", MC_DRAWS)
            base_pmf_row_sum_max = max(
                base_pmf_row_sum_max,
                float(np.max(np.abs(pmf.sum(axis=-1) - 1.0))),
            )
            pmf_S2[oi, hi] = pmf
        for ui in range(len(PROBES)):
            pmf_p2 = p2.single_unit_predictive_pmf(
                params_aug, ui, ms[r0 - 1], Ps[r0 - 1], DT, HORIZON,
                N_GRID, seed, MC_DRAWS,
            )
            base_pmf_match_max = max(
                base_pmf_match_max,
                float(np.max(np.abs(pmf_p2 - pmf_S2[oi, :, ui, :]))),
            )
            base_pmf_row_sum_max = max(
                base_pmf_row_sum_max,
                float(np.max(np.abs(pmf_p2.sum(axis=-1) - 1.0))),
            )
    s2_mc_mean_dev_summary = {
        "abs_rel_mean_by_probe_h": {},
        "mean_rel_dev_overall": float(np.mean(np.abs(s2_mc_mean_rel_dev_abs))),
        "max_abs_rel_dev_overall": float(np.max(s2_mc_mean_rel_dev_abs)),
        "signed_mean_overall": float(np.mean(s2_mc_mean_rel_dev)),
    }
    for ui, probe in enumerate(PROBES):
        by_h = {}
        for hi in range(HORIZON):
            by_h[str(hi + 1)] = {
                "abs_rel_mean": float(np.mean(s2_mc_mean_rel_dev_abs[:, hi, ui])),
                "abs_rel_max": float(np.max(s2_mc_mean_rel_dev_abs[:, hi, ui])),
                "signed_mean": float(np.mean(s2_mc_mean_rel_dev[:, hi, ui])),
            }
        s2_mc_mean_dev_summary["abs_rel_mean_by_probe_h"][str(probe)] = by_h

    # P0-A S2 tail + analytic reproduction
    p0a_tail_max_diff = 0.0
    p0a_tail_by_probe_h: dict[str, dict] = {}
    cdf_s2 = np.cumsum(pmf_S2, axis=-1)
    for ui, probe in enumerate(PROBES):
        p_probe = p0a_cell["probes"][str(probe)]
        by_h_out = {}
        for hi in range(HORIZON):
            h = hi + 1
            arch_h = p_probe["by_horizon"][str(h)]
            arch_tail = np.asarray(arch_h["tail"]["grid_tail"], dtype=np.float64)
            arch_thr = tuple(int(x) for x in arch_h["tail"].get("thresholds", TAIL_THRESHOLDS))
            _require(arch_thr == TAIL_THRESHOLDS, f"P0-A thresholds mismatch {animal} {probe} h={h}")
            our_tail = np.empty(len(TAIL_THRESHOLDS), dtype=np.float64)
            for ki in range(len(TAIL_THRESHOLDS)):
                k = TAIL_THRESHOLDS[ki]
                our_tail[ki] = float(np.mean(1.0 - cdf_s2[:, hi, ui, k - 1]))
            diff = float(np.max(np.abs(our_tail - arch_tail)))
            p0a_tail_max_diff = max(p0a_tail_max_diff, diff)
            if h in (4, 8):
                by_h_out[str(h)] = {
                    "our_tail": [float(x) for x in our_tail],
                    "archived_grid_tail": [float(x) for x in arch_tail],
                    "abs_diff": [float(x) for x in np.abs(our_tail - arch_tail)],
                    "max_abs_diff": diff,
                }
        p0a_tail_by_probe_h[str(probe)] = by_h_out
    archived_mean = np.empty((HORIZON, len(PROBES)), dtype=np.float64)
    archived_var = np.empty((HORIZON, len(PROBES)), dtype=np.float64)
    for ui, probe in enumerate(PROBES):
        p_probe = p0a_cell["probes"][str(probe)]
        for hi in range(HORIZON):
            arch_h = p_probe["by_horizon"][str(hi + 1)]["analytic"]
            archived_mean[hi, ui] = float(arch_h["conditional_mean_mean_over_origins"])
            archived_var[hi, ui] = float(arch_h["conditional_var_mean_over_origins"])
    our_mean_mean = np.mean(mu_common, axis=0)
    our_var_mean = np.mean(var_analytic, axis=0)
    p0a_mean_rel = float(np.max(
        np.abs(our_mean_mean - archived_mean) / np.maximum(np.abs(archived_mean), 1e-15)
    ))
    p0a_var_rel = float(np.max(
        np.abs(our_var_mean - archived_var) / np.maximum(np.abs(archived_var), 1e-15)
    ))
    p0a_mean_abs = float(np.max(np.abs(our_mean_mean - archived_mean)))
    p0a_var_abs = float(np.max(np.abs(our_var_mean - archived_var)))

    # S3 fit-window calibration
    t0 = time.time()
    eta_train, v_raw_train, _ = _propagate_filter_arrays(
        ms, Ps, A, Q_calc, plugin_W, plugin_a, S3_TRAIN_ORIGINS, S3_TRAIN_HORIZON
    )
    vp_train = np.maximum(v_raw_train, 0.0)
    obs_train = np.stack(
        [
            [hist_full[int(r0) + hi, list(PROBES)] for hi in range(S3_TRAIN_HORIZON)]
            for r0 in S3_TRAIN_ORIGINS
        ],
        axis=0,
    ).astype(np.float64)
    calib = _select_s3_scales(animal, eta_train, vp_train, obs_train)
    calibration_seconds = time.time() - t0
    s_vec = np.asarray(calib["s_selected_by_probe"], dtype=np.float64)
    log_dt = math.log(DT)

    # S3 calibrated per-probe marginals (log-rate quadrature)
    mu_eta_s3 = log_dt + eta_eval - 0.5 * (s_vec[None, None, :] - 1.0) * v_eval
    v_s3 = s_vec[None, None, :] * v_eval
    pmf_S3 = _quadrature_pmf_grid(mu_eta_s3, v_s3)
    # exact Poisson limit for s=0 probes
    for ui in range(len(PROBES)):
        if s_vec[ui] == 0.0:
            pmf_S3[:, :, ui, :] = pmf_S0[:, :, ui, :]

    # S4_uncal: uncalibrated marginals (s=1, no correction), exact quadrature
    mu_eta_uncal = log_dt + eta_eval
    pmf_S4_uncal = _quadrature_pmf_grid(mu_eta_uncal, v_eval)

    arm_pmfs = {
        "S0": pmf_S0,
        "S1": pmf_S1,
        "S2": pmf_S2,
        "S3": pmf_S3,
        "S4": pmf_S3,
        "S4_uncal": pmf_S4_uncal,
    }
    row_sum_max_by_arm = {
        arm: float(np.max(np.abs(pmf.sum(axis=-1) - 1.0)))
        for arm, pmf in arm_pmfs.items()
    }
    row_sum_max_all = float(max(row_sum_max_by_arm.values()))
    # (tail validity below checks all arm tail probabilities explicitly)
    tail_values_valid = True
    for pmf in arm_pmfs.values():
        cdf = np.cumsum(pmf, axis=-1)
        for k in TAIL_THRESHOLDS:
            tv = 1.0 - cdf[..., k - 1]
            if not bool(np.isfinite(tv).all()) or float(np.min(tv)) < -1e-9 or float(np.max(tv)) > 1.0 + 1e-9:
                tail_values_valid = False
    # conditional variance arrays by arm
    cond_var_by_arm = {}
    for arm in ARM_ORDER:
        if arm == "S0":
            cond_var_by_arm[arm] = mu_common.copy()
        elif arm in ("S3", "S4"):
            _, cv = _moments_from_logmean_v(log_mean_orig, v_s3)
            cond_var_by_arm[arm] = cv
        else:
            _, cv = _moments_from_logmean_v(log_mean_orig, v_eval)
            cond_var_by_arm[arm] = cv

    # Marginal metrics per arm
    probes_payload: dict[str, dict] = {
        str(probe): {"probe": int(probe), "arms": {}} for probe in PROBES
    }
    arm_summary_h: dict[str, dict] = {}
    row_summary: dict[str, dict] = {}
    for arm in ARM_ORDER:
        pmfs, _ = _arm_metrics_by_probe_horizon(
            arm, arm_pmfs[arm], obs_future, pit_u, mu_common,
            cond_var_by_arm[arm], emp_mean, emp_var, emp_fano,
        )
        for probe in PROBES:
            probes_payload[str(probe)]["arms"][arm] = {
                "by_horizon": pmfs[str(probe)]["by_horizon"]
            }
        arm_summary_h[arm] = {}
        for h in (4, 8):
            scal = {}
            for key in SCALAR_SUMMARY_KEYS:
                vals = [
                    float(pmfs[str(probe)]["by_horizon"][str(h)][key])
                    for probe in PROBES
                ]
                scal[key] = float(np.mean(vals))
            arm_summary_h[arm][f"h{h}"] = scal
        # all-horizon mean over probes/horizons
        scal_all = {}
        for key in SCALAR_SUMMARY_KEYS:
            vals = [
                float(pmfs[str(probe)]["by_horizon"][str(h)][key])
                for probe in PROBES for h in range(1, HORIZON + 1)
            ]
            scal_all[key] = float(np.mean(vals))
        arm_summary_h[arm]["all"] = scal_all
        row_summary[arm] = {
            "pmf_row_sum_max_abs_dev": row_sum_max_by_arm[arm],
            "tail_probs_valid": bool(tail_values_valid),
        }

    # S2 p2/tail reproduction summary
    s2_p2_match_pass = bool(base_pmf_match_max <= REPRO_TOL)
    s2_p0a_tail_pass = bool(p0a_tail_max_diff <= REPRO_TOL)
    p0a_analytic_pass = bool(p0a_mean_rel <= REPRO_TOL and p0a_var_rel <= REPRO_TOL)

    # Joint metrics per arm
    t_joint_start = time.time()
    joint_payload: dict[str, dict] = {}
    for arm in ARM_ORDER:
        jm = _joint_metrics_for_arm(
            arm, animal, hist_full, ms, Ps, A, Q_calc, plugin_W, plugin_a,
            mu_common, eta_eval, v_eval, s_vec,
        )
        joint_payload[arm] = jm
    joint_seconds = time.time() - t_joint_start

    # S2 joint reproduction against archived P1 joint metrics
    arch_joint = arch_cell["joint_prediction"]
    arch_metrics = arch_joint["metrics"]
    s2_metrics = joint_payload["S2"]["metrics"]
    joint_metric_diffs = {
        key: abs(float(s2_metrics[key]) - float(arch_metrics[key]))
        for key in JOINT_METRIC_KEYS
    }
    s2_joint_metrics_max_diff = float(max(joint_metric_diffs.values()))
    matrix_diffs = {}
    for key in ("cov_pred", "cov_emp", "corr_pred", "corr_emp"):
        rec = np.asarray(joint_payload["S2"][key], dtype=np.float64)
        arch = np.asarray(arch_joint[key], dtype=np.float64)
        matrix_diffs[key] = float(np.max(np.abs(rec - arch)))
    s2_joint_matrix_max_diff = float(max(matrix_diffs.values()))
    s2_joint_repro_pass = bool(s2_joint_metrics_max_diff <= REPRO_TOL)
    # Drop heavy matrices except S2 already compared; keep output lean
    for arm in ARM_ORDER:
        for key in ("cov_pred", "cov_emp", "corr_pred", "corr_emp"):
            joint_payload[arm].pop(key, None)

    # Branch statistics
    def _mean_nll(arm: str, h: int) -> float:
        return float(np.mean([
            probes_payload[str(p)]["arms"][arm]["by_horizon"][str(h)]["nll_mean_over_origins"]
            for p in PROBES
        ]))

    rel_by_arm_h = {}
    for arm in ARM_ORDER:
        rel_by_arm_h[arm] = {
            "h4": arm_summary_h[arm]["h4"],
            "h8": arm_summary_h[arm]["h8"],
            "all": arm_summary_h[arm]["all"],
        }
    marginal_stat = float(_mean_nll("S0", 4) - _mean_nll("S2", 4))
    marginal_secondary = {
        "mean_probe(NLL_S0_1s - NLL_S3_1s)": float(_mean_nll("S0", 4) - _mean_nll("S3", 4)),
        "mean_probe(NLL_S1_1s - NLL_S2_1s)": float(_mean_nll("S1", 4) - _mean_nll("S2", 4)),
        "mean_probe(NLL_S0_1s - NLL_S2_1s) at h=8": float(_mean_nll("S0", 8) - _mean_nll("S2", 8)),
    }
    marginal_additional = {
        "mean_probe_NLL_S0_minus_S3_2s": float(_mean_nll("S0", 8) - _mean_nll("S3", 8)),
        "mean_probe_NLL_S1_minus_S2_2s": float(_mean_nll("S1", 8) - _mean_nll("S2", 8)),
        "mean_probe_NLL_S2_minus_S3_1s": float(_mean_nll("S2", 4) - _mean_nll("S3", 4)),
        "mean_probe_NLL_S2_minus_S3_2s": float(_mean_nll("S2", 8) - _mean_nll("S3", 8)),
    }
    es = {arm: float(joint_payload[arm]["metrics"]["energy_score_1s"]) for arm in ARM_ORDER}
    shared_stat = float(es["S4"] - es["S2"])
    shared_secondary = {
        "energy_skill_S3_vs_S4_1s": float(es["S4"] - es["S3"]),
        "energy_skill_S2_vs_S4_uncal_1s": float(es["S4_uncal"] - es["S2"]),
    }
    shared_additional = {
        "energy_skill_S2_vs_S3_1s": float(es["S3"] - es["S2"]),
        "energy_skill_S4_uncal_vs_S3_1s": float(es["S4_uncal"] - es["S3"]),
    }
    branches = {
        "n_animals": len(ANIMALS),
        "threshold_animals": 5,
        "threshold_cohort_mean": 0.0,
        "latent_uncertainty_marginal": {
            "per_animal_statistic": "mean_probe(NLL_S0_1s - NLL_S2_1s) over 12 probes at h=4",
            "per_animal_statistic_value": marginal_stat,
            "secondary_contrasts": marginal_secondary,
            "additional_contrasts": marginal_additional,
            "supported_if": "at least 5/6 animals have per_animal_statistic > 0 and cohort mean > 0",
            "animal_supported": bool(marginal_stat > 0.0),
        },
        "shared_dependence_joint": {
            "per_animal_statistic": "energy_skill_S2_vs_S4_1s = ES(S4)-ES(S2) at 1 s cumulative counts",
            "per_animal_statistic_value": shared_stat,
            "secondary_contrasts": shared_secondary,
            "additional_contrasts": shared_additional,
            "supported_if": "at least 5/6 animals have per_animal_statistic > 0 and cohort mean > 0",
            "animal_supported": bool(shared_stat > 0.0),
        },
    }

    # Gates
    causal_worst = po.causality_check(
        Y, list(POOL), full_fit, list(PROBES), list(CAUSAL_ORIGINS),
        DT, HORIZON, N_GRID, MC_DRAWS,
    )
    causal_pass = bool(float(causal_worst) == 0.0)
    Yperm = Yfit.copy()
    perm_rng = np.random.default_rng(NLB_SEED)
    for probe in PROBES:
        Yperm[:, probe] = perm_rng.permutation(Yfit[:, probe])
    perm_fit = p1._refit(Yperm, list(POOL), full_seed)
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
    max_rho = float(full_fit_summary["spectral_radius_A"])
    params_finite = bool(full_fit_summary.get("params_finite"))
    s3_selected_in_grid = bool(all(s in S3_S_GRID for s in s_vec.tolist()))
    s3_train_only_fit = bool(calib["all_target_bins_in_fit_window"])

    core_payload = {
        "probes": probes_payload,
        "arm_summary": rel_by_arm_h,
        "row_summary": row_summary,
        "joint": joint_payload,
        "s3_calibration": calib,
        "s2_mc_mean_deviation": s2_mc_mean_dev_summary,
        "s2_repro": {
            "p1_repro_checks": repro_checks,
            "p1_repro_diffs": repro_diffs,
            "p1_repro_max_abs_diff": repro_max_diff,
            "s2_joint_archived_metrics": {k: float(arch_metrics[k]) for k in JOINT_METRIC_KEYS},
            "s2_joint_recalculated_metrics": {k: float(s2_metrics[k]) for k in JOINT_METRIC_KEYS},
            "s2_joint_metric_abs_diffs": joint_metric_diffs,
            "s2_joint_metrics_max_abs_diff": s2_joint_metrics_max_diff,
            "s2_joint_matrix_abs_diffs": matrix_diffs,
            "s2_joint_matrix_max_abs_diff": s2_joint_matrix_max_diff,
            "s2_p2_pmf_match_max_abs_diff": float(base_pmf_match_max),
            "s2_p2_pmf_row_sum_max_abs_dev": float(base_pmf_row_sum_max),
            "s2_p0a_tail_repro_max_abs_diff": float(p0a_tail_max_diff),
            "s2_p0a_tail_repro_probe_h4_h8": p0a_tail_by_probe_h,
            "p0a_analytic_mean_max_rel_diff": float(p0a_mean_rel),
            "p0a_analytic_mean_max_abs_diff": float(p0a_mean_abs),
            "p0a_analytic_var_max_rel_diff": float(p0a_var_rel),
            "p0a_analytic_var_max_abs_diff": float(p0a_var_abs),
            "decoder_plugin_match_max_abs_diff": float(decoder_plugin_match),
            "decoder_plugin_match_exact_zero": bool(decoder_plugin_match_zero),
        },
        "branches": branches,
    }
    all_finite_core = _all_finite(core_payload)
    g_proto = bool(proto_info["pass"])
    g_data = bool(data["gdata_pass"])
    g_repro = bool(
        p1_repro_pass
        and s2_joint_repro_pass
        and s2_p2_match_pass
        and s2_p0a_tail_pass
    )
    g_causal = bool(causal_pass)
    g_nlb = bool(nlb_pass)
    g_fin_spectral = bool(max_rho <= EMCFG["spectral_cap"] + SPECTRAL_TOL)
    g_fin_pmf = bool(row_sum_max_all <= PMF_ROW_TOL and base_pmf_match_max <= REPRO_TOL)
    g_fin_s3 = bool(s3_selected_in_grid and s3_train_only_fit)
    g_fin_tails = bool(tail_values_valid)
    g_fin_eig = bool(min_P_h_eig is not None and float(min_P_h_eig) >= -EIG_TOL)
    g_fin_decoder = bool(decoder_plugin_match_zero)
    g_fin_finite = bool(all_finite_core and params_finite)
    g_fin = bool(
        g_fin_spectral and g_fin_pmf and g_fin_s3 and g_fin_tails
        and g_fin_decoder and g_fin_finite
    )
    gates = {
        "G-PROTO": g_proto,
        "G-DATA": g_data,
        "G-REPRO": g_repro,
        "G-CAUSAL": g_causal,
        "G-NLB": g_nlb,
        "G-FIN": g_fin,
    }
    gate_details = {
        "protocol_checks": proto_info["checks"],
        "references_mismatch_count": proto_info["references_mismatch_count"],
        "source_checks": data["source_checks"],
        "gdata_checks": loaded["gdata_checks"],
        "repro_checks": repro_checks,
        "p1_repro_max_abs_diff": repro_max_diff,
        "p1_repro_pass": p1_repro_pass,
        "s2_joint_repro_pass": s2_joint_repro_pass,
        "s2_p2_match_pass": s2_p2_match_pass,
        "s2_p0a_tail_pass": s2_p0a_tail_pass,
        "p0a_analytic_pass": p0a_analytic_pass,
        "causal_worst": float(causal_worst),
        "causal_origins": [int(x) for x in CAUSAL_ORIGINS],
        "nlb_maxdiff": float(nlb_maxdiff),
        "nlb_seed": int(NLB_SEED),
        "nlb_keys": list(NLB_KEYS),
        "all_scalars_finite": bool(all_finite_core),
        "params_finite": params_finite,
        "max_rho": max_rho,
        "spectral_cap": EMCFG["spectral_cap"],
        "spectral_tol": SPECTRAL_TOL,
        "pmf_row_sum_max_abs_dev_by_arm": row_sum_max_by_arm,
        "pmf_row_sum_max_abs_dev": row_sum_max_all,
        "pmf_row_tol": PMF_ROW_TOL,
        "base_pmf_match_max": float(base_pmf_match_max),
        "base_pmf_row_sum_max": float(base_pmf_row_sum_max),
        "min_P_h_eig": float(min_P_h_eig),
        "tail_values_valid": tail_values_valid,
        "decoder_plugin_match_max_abs_diff": float(decoder_plugin_match),
        "decoder_plugin_match_exact_zero": bool(decoder_plugin_match_zero),
        "s3_selected_in_frozen_grid": s3_selected_in_grid,
        "s3_train_only_fit_window": s3_train_only_fit,
        "s3_train_target_bin_max": int(calib["target_bin_max"]),
        "s3_fit_window_last_bin": FIT_BINS - 1,
        "g_fin_parts": {
            "spectral": g_fin_spectral,
            "pmf": g_fin_pmf,
            "s3": g_fin_s3,
            "tails": g_fin_tails,
            "eig": g_fin_eig,
            "decoder": g_fin_decoder,
            "finite": g_fin_finite,
        },
    }
    total_seconds = time.time() - t_all
    cell = {
        "schema": CELL_SCHEMA,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": DESIGN_DOC_SHA256,
        "animal": animal,
        "scored": False,
        "promotion": "none",
        "source": loaded["source"],
        "transport": loaded.get("transport"),
        "gdata_checks": loaded["gdata_checks"],
        "source_checks": data["source_checks"],
        "archived_p1": {
            "cell_path": str(data["arch_path"].relative_to(contract.ROOT)),
            "cell_sha256": _sha_file(data["arch_path"]),
            "counts_sha256": archive["counts_sha256"],
            "model_full": archived_model,
            "risk_full": archive["risk_full"],
        },
        "archived_p0a": {
            "cell_path": str(data["p0a_path"].relative_to(contract.ROOT)),
            "cell_sha256": _sha_file(data["p0a_path"]),
            "counts_sha256": p0a_cell["source"]["counts_sha256"],
        },
        "model_full": full_fit_summary,
        "params": {
            "A": A,
            "Q_raw": Q_raw,
            "Q_calc": Q_calc,
            "C_pool": C_pool,
            "b_pool": b_pool,
            "mu0": mu0,
            "V0": V0,
            "decoder_a_plugin": plugin_a,
            "decoder_W_plugin": plugin_W,
        },
        "params_sha256": _params_sha256(
            A, Q_raw, Q_calc, C_pool, b_pool, mu0, V0, plugin_a, plugin_W
        ),
        "risk_full": {k: full_risk[k] for k in ("risk1_mean", "risk2_mean", "entropy1_mean") if k in full_risk},
        "core": core_payload,
        "probes": probes_payload,
        "arms": rel_by_arm_h,
        "joint": joint_payload,
        "branches": branches,
        "s3_calibration": calib,
        "s2_mc_mean_deviation": s2_mc_mean_dev_summary,
        "s2_repro": core_payload["s2_repro"],
        "gates": gates,
        "gate_details": gate_details,
        "seconds": {
            "fit": float(fit_seconds),
            "score": float(score_seconds),
            "s3_calibration": float(calibration_seconds),
            "joint": float(joint_seconds),
            "total": float(total_seconds),
        },
    }
    _require(_all_finite(cell), "nonfinite scalar in P0-B cell")
    _require(all(gates.values()), f"P0-B gates failed for {animal}: {gates}")
    out_path = _cell_path(animal)
    _write_json(str(out_path.relative_to(contract.ROOT)), cell)
    print(json.dumps({
        "animal": animal,
        "cell_path": str(out_path.relative_to(contract.ROOT)),
        "gates": gates,
        "branch_stats": {
            "latent_uncertainty_marginal": branches["latent_uncertainty_marginal"]["per_animal_statistic_value"],
            "shared_dependence_joint": branches["shared_dependence_joint"]["per_animal_statistic_value"],
        },
        "s3_selected_by_probe": [float(x) for x in s_vec],
        "s3_selected_mean": calib["s_selected_mean"],
        "s2_joint_metrics_max_abs_diff": s2_joint_metrics_max_diff,
        "s2_p2_pmf_match_max": float(base_pmf_match_max),
        "s2_p0a_tail_repro_max_abs_diff": float(p0a_tail_max_diff),
        "pmf_row_sum_max_abs_dev": row_sum_max_all,
        "seconds_total": float(total_seconds),
    }, indent=1, sort_keys=True))
    return cell


def _params_sha256(
    A: np.ndarray,
    Q_raw: np.ndarray,
    Q_calc: np.ndarray,
    C_pool: np.ndarray,
    b_pool: np.ndarray,
    mu0: Any,
    V0: Any,
    plugin_a: np.ndarray,
    plugin_W: np.ndarray,
) -> str:
    h = hashlib.sha256()
    items = [
        ("A", A), ("Q_raw", Q_raw), ("Q_calc", Q_calc),
        ("C_pool", C_pool), ("b_pool", b_pool),
        ("mu0", mu0), ("V0", V0),
        ("decoder_a_plugin", plugin_a), ("decoder_W_plugin", plugin_W),
    ]
    for key, arr in items:
        a = np.asarray(arr, dtype="<f8")
        h.update(key.encode("utf-8"))
        h.update(b"|")
        h.update(str(a.shape).encode("utf-8"))
        h.update(b"|")
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Aggregation and validation
# ---------------------------------------------------------------------------

def _load_cells() -> dict[str, dict]:
    cells = {}
    for animal in ANIMALS:
        path = _cell_path(animal)
        _require(path.is_file(), f"missing P0-B cell: {path}")
        cell = json.loads(path.read_text())
        _require(cell.get("schema") == CELL_SCHEMA, f"bad cell schema {path}")
        cells[animal] = cell
    return cells


def _cell_branch_row(animal: str, cell: dict) -> dict:
    br = cell["branches"]
    arm = cell["arms"]
    joint = cell["joint"]
    s_sel = cell["s3_calibration"]["s_selected_by_probe"]
    s_cal = cell["s3_calibration"]
    return {
        "animal": animal,
        "scored": False,
        "promotion": "none",
        "gates": cell["gates"],
        "gates_pass": bool(all(cell["gates"].values())),
        "latent_uncertainty_marginal": {
            "per_animal_statistic": br["latent_uncertainty_marginal"]["per_animal_statistic_value"],
            "secondary_contrasts": br["latent_uncertainty_marginal"]["secondary_contrasts"],
            "animal_supported": br["latent_uncertainty_marginal"]["animal_supported"],
        },
        "shared_dependence_joint": {
            "per_animal_statistic": br["shared_dependence_joint"]["per_animal_statistic_value"],
            "secondary_contrasts": br["shared_dependence_joint"]["secondary_contrasts"],
            "animal_supported": br["shared_dependence_joint"]["animal_supported"],
        },
        "s3_selected_by_probe": [float(x) for x in s_sel],
        "s3_selected_mean": float(s_cal["s_selected_mean"]),
        "s3_selected_min": float(s_cal["s_selected_min"]),
        "s3_selected_max": float(s_cal["s_selected_max"]),
        "s3_grid_counts": s_cal["grid_counts"],
        "arms_h4": {a: arm[a]["h4"] for a in ARM_ORDER},
        "arms_h8": {a: arm[a]["h8"] for a in ARM_ORDER},
        "arms_all": {a: arm[a]["all"] for a in ARM_ORDER},
        "joint": {
            a: {
                "metrics": joint[a]["metrics"],
                "coexceed": joint[a]["coexceed"],
                "seed": joint[a]["seed"],
            }
            for a in ARM_ORDER
        },
        "s2_repro": {
            "p1_repro_pass": bool(cell["s2_repro"]["p1_repro_max_abs_diff"] <= REPRO_TOL),
            "s2_joint_metrics_max_abs_diff": cell["s2_repro"]["s2_joint_metrics_max_abs_diff"],
            "s2_joint_matrix_max_abs_diff": cell["s2_repro"]["s2_joint_matrix_max_abs_diff"],
            "s2_p2_pmf_match_max_abs_diff": cell["s2_repro"]["s2_p2_pmf_match_max_abs_diff"],
            "s2_p0a_tail_repro_max_abs_diff": cell["s2_repro"]["s2_p0a_tail_repro_max_abs_diff"],
        },
        "pmf_row_sum_max_abs_dev": cell["gate_details"]["pmf_row_sum_max_abs_dev"],
    }


def _mean_tree(items: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        vals = [float(it[k]) for it in items]
        out[k] = float(np.mean(vals))
    return out


def _build_score(cells: dict[str, dict]) -> dict:
    table_rows = []
    for animal in ANIMALS:
        _require(animal in cells, f"missing cell {animal}")
        table_rows.append(_cell_branch_row(animal, cells[animal]))
    cells_meta = [
        {
            "animal": animal,
            "path": str(_cell_path(animal).relative_to(contract.ROOT)),
            "sha256": _sha_file(_cell_path(animal)),
        }
        for animal in ANIMALS
    ]
    # Cohort means of contrasts
    marginal_stats = [
        float(r["latent_uncertainty_marginal"]["per_animal_statistic"]) for r in table_rows
    ]
    shared_stats = [
        float(r["shared_dependence_joint"]["per_animal_statistic"]) for r in table_rows
    ]
    marginal_sec_names = list(table_rows[0]["latent_uncertainty_marginal"]["secondary_contrasts"].keys())
    shared_sec_names = list(table_rows[0]["shared_dependence_joint"]["secondary_contrasts"].keys())
    cohort_contrasts = {
        "latent_uncertainty_marginal": {
            "cohort_mean": float(np.mean(marginal_stats)),
            "n_positive": int(np.sum(np.asarray(marginal_stats) > 0.0)),
            "threshold_animals": 5,
            "supported": bool(
                int(np.sum(np.asarray(marginal_stats) > 0.0)) >= 5
                and float(np.mean(marginal_stats)) > 0.0
            ),
            "verdict": (
                "latent_uncertainty_marginal_supported"
                if int(np.sum(np.asarray(marginal_stats) > 0.0)) >= 5
                and float(np.mean(marginal_stats)) > 0.0
                else "latent_uncertainty_marginal_not_supported"
            ),
            "per_animal": {r["animal"]: float(r["latent_uncertainty_marginal"]["per_animal_statistic"]) for r in table_rows},
            "secondary_cohort_means": {
                k: float(np.mean([r["latent_uncertainty_marginal"]["secondary_contrasts"][k] for r in table_rows]))
                for k in marginal_sec_names
            },
        },
        "shared_dependence_joint": {
            "cohort_mean": float(np.mean(shared_stats)),
            "n_positive": int(np.sum(np.asarray(shared_stats) > 0.0)),
            "threshold_animals": 5,
            "supported": bool(
                int(np.sum(np.asarray(shared_stats) > 0.0)) >= 5
                and float(np.mean(shared_stats)) > 0.0
            ),
            "verdict": (
                "shared_dependence_joint_supported"
                if int(np.sum(np.asarray(shared_stats) > 0.0)) >= 5
                and float(np.mean(shared_stats)) > 0.0
                else "shared_dependence_joint_not_supported"
            ),
            "per_animal": {r["animal"]: float(r["shared_dependence_joint"]["per_animal_statistic"]) for r in table_rows},
            "secondary_cohort_means": {
                k: float(np.mean([r["shared_dependence_joint"]["secondary_contrasts"][k] for r in table_rows]))
                for k in shared_sec_names
            },
        },
    }
    arms_h4_means = {}
    arms_h8_means = {}
    arms_all_means = {}
    for arm in ARM_ORDER:
        h4_items = [r["arms_h4"][arm] for r in table_rows]
        h8_items = [r["arms_h8"][arm] for r in table_rows]
        all_items = [r["arms_all"][arm] for r in table_rows]
        arms_h4_means[arm] = _mean_tree(h4_items, SCALAR_SUMMARY_KEYS)
        arms_h8_means[arm] = _mean_tree(h8_items, SCALAR_SUMMARY_KEYS)
        arms_all_means[arm] = _mean_tree(all_items, SCALAR_SUMMARY_KEYS)
    joint_means = {}
    for arm in ARM_ORDER:
        joint_means[arm] = {
            "metrics": {
                k: float(np.mean([r["joint"][arm]["metrics"][k] for r in table_rows]))
                for k in JOINT_METRIC_KEYS
            },
            "coexceed_pred_mean": float(np.mean([r["joint"][arm]["coexceed"]["pred_mean"] for r in table_rows])),
            "coexceed_emp_mean": float(np.mean([r["joint"][arm]["coexceed"]["emp_mean"] for r in table_rows])),
            "coexceed_abs_diff_mean": float(np.mean([r["joint"][arm]["coexceed"]["abs_diff_mean"] for r in table_rows])),
            "coexceed_abs_diff_by_threshold": [
                float(np.mean([r["joint"][arm]["coexceed"]["abs_diff_by_threshold"][ki] for r in table_rows]))
                for ki in range(len(COEXCEED_THRESHOLDS))
            ],
            "coexceed_thresholds": [int(x) for x in COEXCEED_THRESHOLDS],
        }
    cohort_means = {
        "n_animals": len(ANIMALS),
        "animals": list(ANIMALS),
        "contrasts": cohort_contrasts,
        "arms_h4": arms_h4_means,
        "arms_h8": arms_h8_means,
        "arms_all": arms_all_means,
        "joint": joint_means,
        "s3_selected_mean": float(np.mean([r["s3_selected_mean"] for r in table_rows])),
    }
    # Priority deeper tables for results note
    priority_summary = {}
    for animal in PRIORITY_ANIMALS:
        cell = cells[animal]
        probe_table = {}
        for probe in PROBES:
            ph = cell["probes"][str(probe)]["arms"]
            probe_table[str(probe)] = {
                "h4": {a: ph[a]["by_horizon"]["4"] for a in ARM_ORDER},
                "h8": {a: ph[a]["by_horizon"]["8"] for a in ARM_ORDER},
            }
        priority_summary[animal] = {
            "s3_selected_by_probe": [float(x) for x in cell["s3_calibration"]["s_selected_by_probe"]],
            "probe_horizon_metrics": probe_table,
            "joint": {
                a: {
                    "metrics": cell["joint"][a]["metrics"],
                    "coexceed": cell["joint"][a]["coexceed"],
                }
                for a in ARM_ORDER
            },
        }
    score = {
        "schema": SCORE_SCHEMA,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": DESIGN_DOC_SHA256,
        "scored": False,
        "promotion": "none",
        "scope": {
            "distribution_ablation": "paired predictive-distribution ablation S0-S4",
            "animals": list(ANIMALS),
            "same_animals_as_p1_external_mouse_replication": True,
            "same_animals_as_p0a_moment_audit": True,
            "independent_cohort_replication_claim": False,
            "new_laboratory_or_external_cohort_claim": False,
            "external_validation_claim": False,
            "overlap_with_7_panel": [],
            "same_public_release_as_7_panel": True,
            "source_side_isolation_partition_claim": False,
            "m3_assay_score_reuse": False,
            "p2_obs_scaling_archive_rescored": False,
            "same_cohort_different_endpoint_or_dimension_not_independent_replication": True,
            "thresholds_pre_registered_no_post_hoc_adjustment": True,
            "s3_limit": "scoring-layer calibrated per-probe marginals; A,Q and generative law unchanged; not a unified stochastic realization",
            "p2_erratum_v2_boundary": "H(p*,q)=H(p*)+D_KL(p*||q); negative E_REAL-E_BAYES_H alone cannot establish over-diffusion",
            "m8_k1_rw_plds_not_usable": True,
        },
        "cells": cells_meta,
        "table": table_rows,
        "cohort_means": cohort_means,
        "priority_summary": priority_summary,
    }
    _require(_all_finite(score), "nonfinite scalar in P0-B score")
    return score


def aggregate() -> dict:
    proto, proto_info = verify_protocol()
    _require(proto_info["pass"], f"protocol checks failed: {proto_info['checks']}")
    cells = _load_cells()
    _require(
        all(all(cell["gates"].values()) for cell in cells.values()),
        "cannot aggregate: not all cells pass gates",
    )
    score = _build_score(cells)
    _write_json(SCORE_PATH, score)
    print(json.dumps({
        "score_path": SCORE_PATH,
        "animals": list(ANIMALS),
        "gates_all_pass": True,
        "branch_verdicts": {
            "latent_uncertainty_marginal": score["cohort_means"]["contrasts"]["latent_uncertainty_marginal"]["verdict"],
            "shared_dependence_joint": score["cohort_means"]["contrasts"]["shared_dependence_joint"]["verdict"],
        },
        "cohort_marginal_stat": score["cohort_means"]["contrasts"]["latent_uncertainty_marginal"]["cohort_mean"],
        "cohort_shared_stat": score["cohort_means"]["contrasts"]["shared_dependence_joint"]["cohort_mean"],
    }, indent=1, sort_keys=True))
    return score


def validate() -> dict:
    proto, proto_info = verify_protocol()
    _require(proto_info["pass"], f"protocol checks failed: {proto_info['checks']}")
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
        and c.get("design_doc_sha256") == DESIGN_DOC_SHA256
        for c in cells.values()
    ))
    cells_gates_ok = bool(all(all(c["gates"].values()) for c in cells.values()))
    score_flags_ok = bool(
        saved.get("schema") == SCORE_SCHEMA
        and saved.get("scored") is False
        and saved.get("promotion") == "none"
        and saved.get("protocol_sha256") == PROTOCOL_SHA256
        and saved.get("design_doc_sha256") == DESIGN_DOC_SHA256
    )
    saved_cells = saved.get("cells", [])
    score_cells_sha_ok = bool(
        len(saved_cells) == len(ANIMALS)
        and all(
            entry.get("path") == str(_cell_path(entry.get("animal", "")).relative_to(contract.ROOT))
            and entry.get("sha256") == _sha_file(_cell_path(entry["animal"]))
            for entry in saved_cells
            if entry.get("animal") in ANIMALS
        )
        and [entry.get("animal") for entry in saved_cells] == list(ANIMALS)
    )
    checks = {
        "G-PROTO": bool(proto_info["pass"]),
        "references_mismatch_zero": bool(proto_info["references_mismatch_count"] == 0),
        "protocol_sha_constant": bool(_sha_file(contract.ROOT / PROTOCOL_PATH) == PROTOCOL_SHA256),
        "cells_present": bool(len(cells) == len(ANIMALS)),
        "cell_flags_ok": cell_flags_ok,
        "cells_gates_all_pass": cells_gates_ok,
        "score_flags_ok": score_flags_ok,
        "score_schema_ok": bool(saved.get("schema") == SCORE_SCHEMA),
        "score_recalculated_matches": score_matches,
        "score_cells_sha_ok": score_cells_sha_ok,
    }
    all_pass = bool(all(checks.values()))
    out = {
        "schema": VALIDATION_SCHEMA,
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": DESIGN_DOC_SHA256,
        "scored": False,
        "promotion": "none",
        "protocol_checks": proto_info["checks"],
        "references_count": proto_info["references_count"],
        "references_mismatch_count": proto_info["references_mismatch_count"],
        "checks": checks,
        "gate_summary": {
            "cells": list(ANIMALS),
            "gates_by_animal": {a: cells[a]["gates"] for a in ANIMALS},
            "gate_details_by_animal": {
                a: {
                    "max_rho": cells[a]["gate_details"]["max_rho"],
                    "pmf_row_sum_max": cells[a]["gate_details"]["pmf_row_sum_max_abs_dev"],
                    "pmf_row_sum_by_arm": cells[a]["gate_details"]["pmf_row_sum_max_abs_dev_by_arm"],
                    "base_pmf_match_max": cells[a]["gate_details"]["base_pmf_match_max"],
                    "min_P_h_eig": cells[a]["gate_details"]["min_P_h_eig"],
                    "causal_worst": cells[a]["gate_details"]["causal_worst"],
                    "nlb_maxdiff": cells[a]["gate_details"]["nlb_maxdiff"],
                    "decoder_plugin_match": cells[a]["gate_details"]["decoder_plugin_match_max_abs_diff"],
                    "s3_selected_by_probe": cells[a]["s3_calibration"]["s_selected_by_probe"],
                    "s2_p0a_tail_repro_max_abs_diff": cells[a]["s2_repro"]["s2_p0a_tail_repro_max_abs_diff"],
                    "s2_joint_metrics_max_abs_diff": cells[a]["s2_repro"]["s2_joint_metrics_max_abs_diff"],
                    "s2_p2_pmf_match_max_abs_diff": cells[a]["s2_repro"]["s2_p2_pmf_match_max_abs_diff"],
                }
                for a in ANIMALS
            },
            "branch_verdicts": {
                "latent_uncertainty_marginal": saved["cohort_means"]["contrasts"]["latent_uncertainty_marginal"]["verdict"],
                "shared_dependence_joint": saved["cohort_means"]["contrasts"]["shared_dependence_joint"]["verdict"],
            },
        },
        "all_pass": all_pass,
    }
    _write_json(VALIDATION_PATH, out)
    print(json.dumps({
        "validation_path": VALIDATION_PATH,
        "all_pass": all_pass,
        "checks": checks,
    }, indent=1, sort_keys=True))
    _require(all_pass, f"validation failed: {checks}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-B paired predictive-distribution ablation S0-S4")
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
