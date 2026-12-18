"""MAGI-HG P2 Multidimensional Drift runner.

Stages: simulation calibration gate (18 datasets x 2 arms), then 250 ms real
7-animal strong-unit panel (OU2 vs RW2, d=2), aggregate and independent
validation.  All thresholds and model formulas are frozen in the protocol.
No archived files are modified; scored=false, promotion="none".
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.magi_hg_round import m6_plds

ROOT = Path(__file__).resolve().parents[2]

PROTOCOL_PATH = "results/magi_hg/p2_multidimensional_drift_protocol.json"
PROTOCOL_SHA256 = "17b17f6e1611f09bd72b26de3d6150dc2f1955640c89da047304a7a762fcd31d"
DESIGN_DOC = "docs/MAGI_HG_P2_MULTIDIMENSIONAL_DRIFT_DESIGN.zh-CN.md"
SIM_CELL_DIR = "results/magi_hg/p2_multidimensional_drift_sim_cells"
SIM_SCORE_PATH = "results/magi_hg/p2_multidimensional_drift_sim_score.json"
REAL_CELL_DIR = "results/magi_hg/p2_multidimensional_drift_cells"
SCORE_PATH = "results/magi_hg/p2_multidimensional_drift_score.json"
VALIDATION_PATH = "results/magi_hg/p2_multidimensional_drift_validation.json"

PROTOCOL_SCHEMA = "magi_hg.p2_multidimensional_drift.protocol.v1"
SIM_CELL_SCHEMA = "magi_hg.p2_multidimensional_drift.sim_cell.v1"
SIM_SCORE_SCHEMA = "magi_hg.p2_multidimensional_drift.sim_score.v1"
REAL_CELL_SCHEMA = "magi_hg.p2_multidimensional_drift.real_cell.v1"
SCORE_SCHEMA = "magi_hg.p2_multidimensional_drift.score.v1"
VALIDATION_SCHEMA = "magi_hg.p2_multidimensional_drift.validation.v1"

PANEL_7 = [
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
]
P1_COHORT = [
    "ZM_2240",
    "ZFM-02373",
    "UCLA034",
    "ZM_2241",
    "CSH_ZAD_029",
    "KS094",
]
BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
K_LAT = 2
MC_DRAWS = 256
N_GRID = 200
PMF_ROWSUM_TOL = 1e-9
PRED_OBS_CAP = 200
STRONG_THRESHOLD = 1.0
FLOOR = 1e-8

SIM_SEEDS = [101, 202, 303]
SIM_TRUTH_SPECS = [
    {"label": "S_OU2_080", "kind": "S_OU2", "a_true": 0.80, "primary": False,
     "role": "boundary_fast_mean_reversion"},
    {"label": "S_OU2_090", "kind": "S_OU2", "a_true": 0.90, "primary": True,
     "role": "primary"},
    {"label": "S_OU2_095", "kind": "S_OU2", "a_true": 0.95, "primary": True,
     "role": "primary"},
    {"label": "S_OU2_098", "kind": "S_OU2", "a_true": 0.98, "primary": False,
     "role": "boundary_near_unit"},
    {"label": "S_OU2_0995", "kind": "S_OU2", "a_true": 0.995, "primary": False,
     "role": "boundary_indistinguishable_from_rw"},
    {"label": "S_RW2", "kind": "S_RW2", "a_true": 1.0, "primary": True,
     "role": "primary"},
]
SIM_TRUTH_BY_LABEL = {s["label"]: s for s in SIM_TRUTH_SPECS}
SIM_TRUTHS = [s["label"] for s in SIM_TRUTH_SPECS]
SIM_PRIMARY_TRUTHS = ["S_OU2_090", "S_OU2_095", "S_RW2"]
SIM_BOUNDARY_TRUTHS = ["S_OU2_080", "S_OU2_098", "S_OU2_0995"]

TRUTH_R_ANG = math.pi / 6.0
TRUTH_AMP = [0.5, 0.15]
TRUTH_MU = 3.0
TRUTH_B = [math.log(TRUTH_MU / DT), math.log(TRUTH_MU / DT)]
RW_Q_DIAG = [0.002, 0.0005]
TRUTH_ETA_CLIP = 30.0

FITTER = {
    "method": "L-BFGS-B",
    "maxiter": 100,
    "ftol": 1e-10,
    "gtol": 1e-6,
    "maxls": 40,
    "b_bounds": [-10.0, 12.0],
    "l00_bounds": [-12.0, 8.0],
    "l10_bounds": [-8.0, 8.0],
    "l11_bounds": [-12.0, 8.0],
    "a_bounds": [0.0, 0.999],
    "rw_a": 1.0,
    "rw_v0": 1e-8,
    "q_floor": 1e-8,
    "smooth_window": 11,
    "init_q_floor": 1e-6,
    "init_q_diag_jitter": 1e-4,
    "ou_a_init_primary": 0.95,
    "ou_a_init_fallback": 0.5,
    "estep_max_newton_opt": 60,
    "estep_tol_opt": 1e-9,
    "estep_max_newton_final": 80,
    "estep_tol_final": 1e-10,
    "filter_max_newton": 25,
    "filter_tol": 1e-9,
    "fallback_on": "optimizer_failure_or_final_newton_not_converged",
}

SIM_GATES = {
    "G-SIM-FIN": {
        "require_all_finite": True,
        "require_final_newton_converged_all": True,
        "pmf_rowsum_max_err_max": PMF_ROWSUM_TOL,
    },
    "G-SIM-OU-LL": {
        "truths": ["S_OU2_090", "S_OU2_095"],
        "delta_ll_min_strict": 1.0,
        "required_count": 6,
    },
    "G-SIM-RW-LL": {
        "truths": ["S_RW2"],
        "delta_ll_max_strict": 0.0,
        "required_count": 3,
    },
    "G-SIM-OU-A": {
        "truths": ["S_OU2_090", "S_OU2_095"],
        "abs_a_err_max": 0.10,
        "required_count": 6,
    },
    "G-SIM-RW-A": {
        "truths": ["S_RW2"],
        "a_hat_ou_min": 0.98,
        "required_count": 3,
    },
    "G-SIM-OPT": {
        "truths": ["S_OU2_090", "S_OU2_095", "S_RW2"],
        "require_success_both_arms": True,
        "required_count": 9,
    },
}

REAL_ENDPOINTS = {
    "ou_evidence_delta_ll_min_strict": 1.0,
    "rw_evidence_delta_ll_max_strict": -1.0,
    "direction_labels": {
        "ou_favored": "delta_ll > 1.0",
        "rw_favored": "delta_ll < -1.0",
        "indistinguishable": "-1.0 <= delta_ll <= 1.0",
    },
    "branch_rule": (
        "n_ou_favored >= 4 and median(delta_ll) > 1.0 and n_rw_favored <= 1 -> "
        "ou_mean_reversion_supported_panel; "
        "n_rw_favored >= 4 and median(delta_ll) < -1.0 and n_ou_favored <= 1 -> "
        "rw_drift_supported_panel; otherwise -> drift_dynamics_not_resolved"
    ),
    "n_ou_favored_min_b1": 4,
    "median_delta_ll_min_b1": 1.0,
    "n_rw_favored_max_b1": 1,
    "n_rw_favored_min_b2": 4,
    "median_delta_ll_max_b2": -1.0,
    "n_ou_favored_max_b2": 1,
    "branch_labels": {
        "b1": "ou_mean_reversion_supported_panel",
        "b2": "rw_drift_supported_panel",
        "b3": "drift_dynamics_not_resolved",
    },
    "secondary_descriptive_only": [
        "predictive_nll",
        "delta_nll",
        "Q_eigenvalues_desc",
        "Q_matrices",
        "b_hat",
    ],
}

GATE_CONSTANTS = {
    "sim_ou_primary_delta_ll_min_strict": 1.0,
    "sim_rw_primary_delta_ll_max_strict": 0.0,
    "sim_ou_primary_abs_a_err_max": 0.10,
    "sim_rw_primary_a_hat_min": 0.98,
    "sim_require_all_finite": True,
    "sim_require_final_newton_converged_all": True,
    "sim_require_primary_opt_success": True,
    "sim_pmf_rowsum_max_err_max": PMF_ROWSUM_TOL,
    "real_ou_evidence_delta_ll_min_strict": 1.0,
    "real_rw_evidence_delta_ll_max_strict": -1.0,
    "real_b1_n_ou_min": 4,
    "real_b1_median_min": 1.0,
    "real_b1_n_rw_max": 1,
    "real_b2_n_rw_min": 4,
    "real_b2_median_max": -1.0,
    "real_b2_n_ou_max": 1,
}

M3_SCOPE = (
    "Independent-animal repeat of the secondary short-time contrast in the same "
    "IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no "
    "online release-clock, cross-animal fit, behavioral predictor, generation, H0 "
    "or Blind-6 access, or changes to existing artifacts or strategies."
)
M4_BOUNDARY = (
    "M4 source audit is a read-only metadata/AP-corroboration audit of six "
    "different subjects (ranks 31-36); it is not P2 data, not an alignment "
    "validation, and does not enter P2 analysis."
)
SEED_PREFIX = "magi_hg.p2_multidimensional_drift.v1|"
OU_DLL_MIN = 1.0
RW_DLL_MAX = -1.0
SIM_OU_DLL_MIN = 1.0
SIM_RW_DLL_MAX = 0.0
SIM_OU_A_ERR_MAX = 0.10
SIM_RW_A_MIN = 0.98
B1_NOU_MIN = 4
B1_MEDIAN_MIN = 1.0
B1_NRW_MAX = 1
B2_NRW_MIN = 4
B2_MEDIAN_MAX = -1.0
B2_NOU_MAX = 1


def _sha_file(rel_or_path: str | Path) -> str:
    path = Path(rel_or_path)
    if not path.is_absolute():
        path = ROOT / path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(rel_or_path: str | Path) -> dict:
    path = Path(rel_or_path)
    if not path.is_absolute():
        path = ROOT / path
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(rel_or_path: str, obj: dict) -> Path:
    path = ROOT / rel_or_path
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _canonical_sha(obj) -> str:
    s = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _seed_stream(*parts) -> int:
    payload = SEED_PREFIX + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2**31)


def _data_sha(Y: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(Y).astype(np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _finite(x) -> bool:
    return bool(np.isfinite(float(x)))


def _all_finite_values(obj) -> bool:
    if isinstance(obj, bool) or obj is None:
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, str):
        return True
    if isinstance(obj, (list, tuple)):
        return all(_all_finite_values(v) for v in obj)
    if isinstance(obj, dict):
        return all(_all_finite_values(v) for v in obj.values())
    return True


def load_protocol() -> tuple[dict, dict]:
    proto_path = ROOT / PROTOCOL_PATH
    _require(proto_path.is_file(), f"missing protocol: {PROTOCOL_PATH}")
    recalc = _sha_file(proto_path)
    proto = _load_json(proto_path)
    design_sha = _sha_file(DESIGN_DOC)
    refs = proto.get("reference_artifacts", {})
    geom = proto.get("geometry", {})
    sim = proto.get("simulation", {})
    gen = sim.get("generator", {})
    seedd = proto.get("seed_derivation", {})
    disc = proto.get("disclosure", {})
    ep = proto.get("endpoints", {})
    animals_data = proto.get("animals_data", {})

    geom_expected = {
        "bin_ms": BIN_MS,
        "dt": DT,
        "fit_bins": FIT_BINS,
        "eval_bins": EVAL_BINS,
        "total_bins": TOTAL_BINS,
        "fit_window_s": FIT_BINS * DT,
        "eval_window_s": EVAL_BINS * DT,
        "latent_dim": K_LAT,
        "mc_draws": MC_DRAWS,
        "n_grid": N_GRID,
        "pred_obs_cap": PRED_OBS_CAP,
        "pmf_rowsum_max_err_tol": PMF_ROWSUM_TOL,
    }
    gen_expected = {
        "r_ang": TRUTH_R_ANG,
        "amp": TRUTH_AMP,
        "mu": TRUTH_MU,
        "b": TRUTH_B,
        "eta_clip": TRUTH_ETA_CLIP,
        "rw_q_diag": RW_Q_DIAG,
        "ou_q_rule": "Q = (1 - a_true^2) * Vss; Vss = R diag(amp) R^T",
        "ou_z0_rule": "z0 = chol(Vss) @ N(0,I_2)",
        "rw_z0_rule": "zeros(2)",
        "rw_q_rule": "Q = R diag(rw_q_diag) R^T; z_{t+1}=z_t+chol(Q)@N(0,I_2)",
        "ou_z_rule": "z_{t+1}=a_true*z_t+chol(Q)@N(0,I_2)",
        "observation_rule": "Y ~ Poisson(dt * exp(clip(b + z, -eta_clip, eta_clip)))",
        "rng_rule": "np.random.default_rng(seed); draw Q/z0, then T-1 2D normals, then Y once",
        "data_sha_rule": "sha256(ascontiguousarray(Y.astype(int64)).tobytes())",
    }
    disc_ok = bool(
        disc.get("same_panel_as_p2_cosmoothing") is True
        and disc.get("independent_cohort_replication_claim") is False
        and disc.get("new_laboratory_or_external_cohort_claim") is False
        and disc.get("external_validation_performed") is False
        and disc.get("overlap_with_p1_joint_cohort") == []
        and disc.get("p1_joint_cohort") == P1_COHORT
        and disc.get("p1_external_replication_reused") is False
        and disc.get("m3_scope_verbatim") == M3_SCOPE
        and disc.get("m4_source_audit_boundary") == M4_BOUNDARY
        and "same" in str(disc.get("panel_source", "")).lower()
    )
    animals_ok = bool(
        isinstance(animals_data, dict)
        and set(animals_data.keys()) == set(PANEL_7)
        and all(
            isinstance(animals_data[a], dict)
            and len(animals_data[a].get("c2_sha256", "")) == 64
            and len(animals_data[a].get("c2", [])) == int(animals_data[a]["strong_unit_rule"]["n_selected"])
            and len(animals_data[a]["c2"][0]) == K_LAT
            for a in PANEL_7
        )
    )
    checks = {
        "schema_ok": proto.get("schema") == PROTOCOL_SCHEMA,
        "protocol_sha_constant": recalc == PROTOCOL_SHA256,
        "design_doc_path_ok": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha_ok": proto.get("design_doc_sha256") == design_sha,
        "design_doc_in_refs_ok": refs.get(DESIGN_DOC) == design_sha,
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
        "animals_order_ok": proto.get("animals_order") == PANEL_7,
        "animals_data_ok": animals_ok,
        "geometry_ok": all(geom.get(k) == v for k, v in geom_expected.items()),
        "simulation_specs_ok": sim.get("truth_specs") == SIM_TRUTH_SPECS,
        "simulation_seeds_ok": sim.get("seeds") == SIM_SEEDS,
        "simulation_primary_ok": sim.get("primary_truths") == SIM_PRIMARY_TRUTHS,
        "simulation_boundary_ok": sim.get("boundary_truths") == SIM_BOUNDARY_TRUTHS,
        "simulation_counts_ok": (
            sim.get("n_datasets") == len(SIM_TRUTH_SPECS) * len(SIM_SEEDS)
            and sim.get("n_primary_datasets") == len(SIM_PRIMARY_TRUTHS) * len(SIM_SEEDS)
            and sim.get("n_boundary_datasets") == len(SIM_BOUNDARY_TRUTHS) * len(SIM_SEEDS)
            and sim.get("n_arms") == 2
            and sim.get("n_fits_total") == len(SIM_TRUTH_SPECS) * len(SIM_SEEDS) * 2
            and sim.get("total_bins") == TOTAL_BINS
            and sim.get("fit_bins") == FIT_BINS
            and sim.get("eval_bins") == EVAL_BINS
            and sim.get("dt") == DT
        ),
        "simulation_generator_ok": all(gen.get(k) == v for k, v in gen_expected.items()),
        "simulation_slices_ok": (
            sim.get("fit_uses_fit_slice") == "Y[:440]"
            and sim.get("prediction_uses") == "filter full Y[:720]; one-step predictive pmf at j=440..719"
        ),
        "fitter_ok": proto.get("fitter") == FITTER,
        "seed_derivation_ok": (
            seedd.get("prefix") == SEED_PREFIX
            and "seed_stream" in str(seedd.get("prediction_rng", ""))
            and seedd.get("sim_cell_label") == "f'{truth_label}_s{seed}'"
            and seedd.get("real_cell_label") == "f'real_{animal}'"
        ),
        "sim_gates_ok": proto.get("sim_gates") == SIM_GATES,
        "endpoints_ok": (
            proto.get("endpoints") == REAL_ENDPOINTS
            and ep.get("ou_evidence_delta_ll_min_strict") == OU_DLL_MIN
            and ep.get("rw_evidence_delta_ll_max_strict") == RW_DLL_MAX
        ),
        "gate_constants_ok": proto.get("gate_constants") == GATE_CONSTANTS,
        "disclosure_ok": disc_ok,
        "scope_flags_ok": (
            proto.get("scope", {}).get("latent_dim") == K_LAT
            and proto.get("scope", {}).get("external_validation") is False
            and proto.get("scope", {}).get("repeats_or_extends_k1_rwplds") is False
            and proto.get("scope", {}).get("fit_window_only") is True
            and proto.get("scope", {}).get("eval_window_never_used_for_estimation") is True
            and proto.get("scope", {}).get("no_post_hoc_real_threshold_changes") is True
        ),
        "n_reference_artifacts_ok": (
            len(refs) == 4 + 4 + 1 + len(PANEL_7) * 4
            and proto.get("n_reference_artifacts") == len(refs)
            and len(refs) == 37
        ),
    }
    info = {
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "design_doc_sha256": design_sha,
        "scored_false": bool(proto.get("scored") is False),
        "promotion_none": bool(proto.get("promotion") == "none"),
        "animals_order": proto.get("animals_order"),
        "geometry": geom,
        "simulation": {
            "truth_specs": sim.get("truth_specs"),
            "seeds": sim.get("seeds"),
            "primary_truths": sim.get("primary_truths"),
            "boundary_truths": sim.get("boundary_truths"),
            "n_datasets": sim.get("n_datasets"),
            "n_primary_datasets": sim.get("n_primary_datasets"),
            "n_boundary_datasets": sim.get("n_boundary_datasets"),
            "n_fits_total": sim.get("n_fits_total"),
        },
        "fitter": proto.get("fitter"),
        "sim_gates": proto.get("sim_gates"),
        "endpoints": proto.get("endpoints"),
        "gate_constants": proto.get("gate_constants"),
        "n_reference_artifacts": proto.get("n_reference_artifacts"),
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    _require(info["pass"], f"protocol checks failed: {[k for k, v in checks.items() if not v]}")
    return proto, info


def verify_reference_artifacts(proto: dict) -> dict:
    refs = proto.get("reference_artifacts", {})
    checked = {}
    mismatches = []
    for rel, expected in sorted(refs.items()):
        path = ROOT / rel
        if not path.is_file():
            mismatches.append({"path": rel, "expected": expected, "actual": None, "reason": "missing"})
            continue
        actual = _sha_file(path)
        checked[rel] = actual
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual, "reason": "sha_mismatch"})
    return {
        "n_checked": int(len(checked)),
        "pass": bool(len(mismatches) == 0 and len(checked) == len(refs)),
        "mismatches": mismatches,
        "checked_sha256": checked,
    }


def _make_truth(spec: dict, seed: int) -> dict:
    kind = spec["kind"]
    a_ou = float(spec["a_true"])
    rng = np.random.default_rng(int(seed))
    R = np.array(
        [[math.cos(TRUTH_R_ANG), -math.sin(TRUTH_R_ANG)],
         [math.sin(TRUTH_R_ANG), math.cos(TRUTH_R_ANG)]],
        dtype=np.float64,
    )
    Vss = R @ np.diag(np.asarray(TRUTH_AMP, dtype=np.float64)) @ R.T
    if kind == "S_RW2":
        a = 1.0
        Q = R @ np.diag(np.asarray(RW_Q_DIAG, dtype=np.float64)) @ R.T
        z = np.zeros((TOTAL_BINS, K_LAT), dtype=np.float64)
        LQ = np.linalg.cholesky(Q)
        for t in range(TOTAL_BINS - 1):
            z[t + 1] = z[t] + LQ @ rng.standard_normal(K_LAT)
    elif kind == "S_OU2":
        a = a_ou
        Q = (1.0 - a * a) * Vss
        z = np.zeros((TOTAL_BINS, K_LAT), dtype=np.float64)
        LQ = np.linalg.cholesky(Q)
        LV = np.linalg.cholesky(Vss)
        z[0] = LV @ rng.standard_normal(K_LAT)
        for t in range(TOTAL_BINS - 1):
            z[t + 1] = a * z[t] + LQ @ rng.standard_normal(K_LAT)
    else:
        raise ValueError(kind)
    b = np.full(K_LAT, TRUTH_B[0], dtype=np.float64)
    Y = rng.poisson(DT * np.exp(np.clip(b[None, :] + z, -TRUTH_ETA_CLIP, TRUTH_ETA_CLIP))).astype(np.float64)
    return {"Y": Y, "z": z, "b": b, "a": float(a), "Q": Q, "Vss": Vss}


def _syme(M: np.ndarray, floor: float = FLOOR) -> np.ndarray:
    return m6_plds._sym_floor(np.asarray(M, dtype=np.float64), floor)


def _init_stats(Y: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Y = np.asarray(Y, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    T, n = Y.shape
    X = np.log((Y + 0.5) / DT)
    k = int(FITTER["smooth_window"])
    kern = np.ones(k, dtype=np.float64) / k
    Xs = np.stack([np.convolve(X[:, j], kern, mode="valid") for j in range(n)], axis=1)
    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    Vobs = (Xc.T @ Xc) / Xc.shape[0]
    Vlat = C.T @ Vobs @ C
    dV = np.diff(Xs, axis=0)
    Qobs = (dV.T @ dV) / (dV.shape[0] - 1)
    Qlat = C.T @ Qobs @ C
    b0 = np.log(np.maximum(Y.mean(axis=0), 1e-3) / DT) - 0.5 * np.diag(C @ Vlat @ C.T)
    return Vlat, Qlat, b0


def _fit_candidate(Y: np.ndarray, C: np.ndarray, mode: str, a_init) -> dict:
    Y = np.asarray(Y, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    T, n = Y.shape
    a0 = 0.95 if a_init is None else float(a_init)
    Vlat, Qlat, b0 = _init_stats(Y, C)
    if mode == "RW2":
        Q_init = _syme(0.5 * Qlat, float(FITTER["init_q_floor"]))
        if Q_init[0, 0] <= 1e-5 and Q_init[1, 1] <= 1e-5:
            Q_init = Q_init + float(FITTER["init_q_diag_jitter"]) * np.eye(K_LAT)
    else:
        Q_init = _syme(((1.0 + a0) / 2.0) * Qlat, float(FITTER["init_q_floor"]))
        if Q_init[0, 0] <= 1e-5 and Q_init[1, 1] <= 1e-5:
            Q_init = Q_init + float(FITTER["init_q_diag_jitter"]) * np.eye(K_LAT)
    L0 = np.linalg.cholesky(Q_init)
    free_a = mode != "RW2"
    z_warm = {"z": None, "nc_false": 0}

    def unpack(th):
        b = np.asarray(th[:n], dtype=np.float64)
        l00 = float(th[n])
        l10 = float(th[n + 1])
        l11 = float(th[n + 2])
        L = np.array([[math.exp(l00), 0.0], [l10, math.exp(l11)]], dtype=np.float64)
        Q = _syme(L @ L.T, FLOOR)
        if mode == "RW2":
            a = float(FITTER["rw_a"])
            V0 = float(FITTER["rw_v0"]) * np.eye(K_LAT)
        else:
            a = float(th[n + 3]) if free_a else float(a0)
            V0 = _syme(Q / max(1e-8, 1.0 - a * a), FLOOR)
        return a, Q, V0, b

    def obj(th):
        a, Q, V0, b = unpack(th)
        params = {
            "A": a * np.eye(K_LAT),
            "Q": Q,
            "mu0": np.zeros(K_LAT),
            "V0": V0,
            "C": C,
            "b": b,
        }
        est = m6_plds._laplace_estep(
            Y,
            params,
            "poisson",
            DT,
            z_init=z_warm["z"],
            max_newton=int(FITTER["estep_max_newton_opt"]),
            tol=float(FITTER["estep_tol_opt"]),
        )
        z_warm["z"] = est["mode"]
        if not est["newton_converged"]:
            z_warm["nc_false"] += 1
        return -float(est["loglik"])

    extra = [float(a_init)] if free_a else []
    th0 = np.array(
        list(b0)
        + [float(math.log(L0[0, 0])), float(L0[1, 0]), float(math.log(L0[1, 1]))]
        + extra,
        dtype=np.float64,
    )
    bb = FITTER["b_bounds"]
    bounds = [tuple(bb)] * n + [
        tuple(FITTER["l00_bounds"]),
        tuple(FITTER["l10_bounds"]),
        tuple(FITTER["l11_bounds"]),
    ]
    if free_a:
        bounds = bounds + [tuple(FITTER["a_bounds"])]
    t0 = time.time()
    res = minimize(
        obj,
        th0,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": int(FITTER["maxiter"]),
            "ftol": float(FITTER["ftol"]),
            "gtol": float(FITTER["gtol"]),
            "maxls": int(FITTER["maxls"]),
        },
    )
    a, Q, V0, b = unpack(res.x)
    params = {
        "A": a * np.eye(K_LAT),
        "Q": Q,
        "mu0": np.zeros(K_LAT),
        "V0": V0,
        "C": C,
        "b": b,
    }
    est = m6_plds._laplace_estep(
        Y,
        params,
        "poisson",
        DT,
        z_init=None,
        max_newton=int(FITTER["estep_max_newton_final"]),
        tol=float(FITTER["estep_tol_final"]),
    )
    return {
        "a_init": a_init,
        "success": bool(res.success),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "message": str(res.message),
        "ll_obj": float(-res.fun),
        "ll": float(est["loglik"]),
        "logdet": float(est["logdet"]),
        "newton_iters": int(est["newton_iters"]),
        "newton_converged": bool(est["newton_converged"]),
        "nc_false": int(z_warm["nc_false"]),
        "a": float(a),
        "Q": Q.tolist(),
        "V0": V0.tolist(),
        "b": b.tolist(),
        "wall_s": float(time.time() - t0),
    }


def _fit_model(Y: np.ndarray, C: np.ndarray, mode: str) -> dict:
    Y = np.asarray(Y, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    n = Y.shape[1]
    a_primary = float(FITTER["ou_a_init_primary"])
    a_fallback = float(FITTER["ou_a_init_fallback"])
    if mode == "RW2":
        requested = [None]
    else:
        requested = [a_primary]
    results = []
    fallback_attempted = False
    for a_init in requested:
        results.append(_fit_candidate(Y, C, mode, a_init))
    if mode == "OU2":
        r0 = results[0]
        if (not r0["success"]) or (not r0["newton_converged"]):
            fallback_attempted = True
            results.append(_fit_candidate(Y, C, mode, a_fallback))
    finite = [r for r in results if np.isfinite(r["ll"])]
    best = max(finite, key=lambda r: (r["ll"], -r["nit"])) if finite else results[0]
    return {
        "mode": mode,
        "a_starts_requested": [x for x in requested if x is not None],
        "fallback_attempted": bool(fallback_attempted),
        "a_fallback": a_fallback if fallback_attempted else None,
        "n_params": int(n + (3 if mode == "RW2" else 4)),
        "best": best,
        "starts": results,
    }


def _predictive_nll(Y_full: np.ndarray, best: dict, C: np.ndarray, label: str) -> dict:
    Y_full = np.asarray(Y_full, dtype=np.float64)
    T, n = Y_full.shape
    C = np.asarray(C, dtype=np.float64)
    a = float(best["a"])
    Q = np.asarray(best["Q"], dtype=np.float64)
    V0 = np.asarray(best["V0"], dtype=np.float64)
    b = np.asarray(best["b"], dtype=np.float64)
    params = {
        "A": a * np.eye(K_LAT),
        "Q": Q,
        "mu0": np.zeros(K_LAT),
        "V0": V0,
        "C": C,
        "b": b,
    }
    _mf, _Pf, sm, sP = m6_plds._filter_history(
        Y_full,
        params,
        "poisson",
        DT,
        max_newton=int(FITTER["filter_max_newton"]),
        tol=float(FITTER["filter_tol"]),
        return_series=True,
    )
    nll = np.empty((T - FIT_BINS, n), dtype=np.float64)
    rowsum_err = 0.0
    obs = Y_full[FIT_BINS:]
    capped = np.minimum(obs, N_GRID).astype(np.int64)
    ar = np.arange(n)
    for r in range(T - FIT_BINS):
        j = FIT_BINS + r
        mp, Pp = m6_plds._propagate_gaussian(sm[j - 1], sP[j - 1], params["A"], Q, 1)
        rng = np.random.default_rng(_seed_stream("pred", label, int(j)))
        pmf = m6_plds._pmf_from_gaussian(
            mp, Pp, C, b, DT, "poisson", None, N_GRID, MC_DRAWS, rng
        )
        rowsum_err = max(rowsum_err, float(np.max(np.abs(pmf.sum(axis=1) - 1.0))))
        nll[r] = -np.log(pmf[ar, capped[r]])
    return {
        "mean_nll": float(nll.mean()),
        "mean_nll_per_unit": nll.mean(axis=0).tolist(),
        "pmf_rowsum_max_err": float(rowsum_err),
        "finite": bool(np.isfinite(nll).all()),
    }


def _canonicalize_c2(U: np.ndarray) -> np.ndarray:
    C = np.array(U[:, :2], dtype=np.float64, copy=True)
    for j in range(C.shape[1]):
        idx = int(np.argmax(np.abs(C[:, j])))
        if C[idx, j] < 0.0:
            C[:, j] *= -1.0
    return C


def _verify_real_assets(proto: dict, animal: str) -> dict:
    entry = proto["animals_data"][animal]
    paths = {
        "fit_counts_path": entry["fit_counts_path"],
        "eval_counts_path": entry["eval_counts_path"],
        "plds_fit_path": entry["plds_fit_path"],
        "fitmeta_path": entry["fitmeta_path"],
    }
    shas = {
        "fit_counts_sha256": entry["fit_counts_sha256"],
        "eval_counts_sha256": entry["eval_counts_sha256"],
        "plds_fit_sha256": entry["plds_fit_sha256"],
        "fitmeta_sha256": entry["fitmeta_sha256"],
    }
    for (pk, rel), (sk, expected) in zip(paths.items(), shas.items()):
        actual = _sha_file(rel)
        _require(actual == expected, f"{animal} {pk} SHA mismatch")
    Y_fit = np.load(ROOT / paths["fit_counts_path"], allow_pickle=False)
    Y_eval = np.load(ROOT / paths["eval_counts_path"], allow_pickle=False)
    fitmeta = _load_json(paths["fitmeta_path"])
    _require(Y_fit.ndim == 2 and Y_eval.ndim == 2, f"{animal} counts ndim")
    _require(
        Y_fit.shape == (FIT_BINS, int(entry["n_units_total"])),
        f"{animal} fit shape {Y_fit.shape}",
    )
    _require(
        Y_eval.shape == (EVAL_BINS, int(entry["n_units_total"])),
        f"{animal} eval shape {Y_eval.shape}",
    )
    _require(int(Y_fit.sum()) == int(entry["fit_counts_sum"]), f"{animal} fit sum")
    _require(int(Y_eval.sum()) == int(entry["eval_counts_sum"]), f"{animal} eval sum")
    _require(
        str(fitmeta.get("plds_fit_sha256", "")) == entry["plds_fit_sha256"],
        f"{animal} fitmeta plds sha",
    )
    _require(
        str(fitmeta.get("plds_fit_path", "")) == entry["plds_fit_path"],
        f"{animal} fitmeta plds path",
    )
    with np.load(ROOT / paths["plds_fit_path"], allow_pickle=False) as z:
        C4 = np.array(z["C"], dtype=np.float64)
    _require(C4.shape == (int(entry["n_units_total"]), 4), f"{animal} C4 shape")
    _require(bool(np.all(np.isfinite(C4))), f"{animal} C4 finite")
    mu_hat = Y_fit.mean(axis=0)
    sqnorm = np.sum(C4 * C4, axis=1)
    w = sqnorm * mu_hat
    units = [int(u) for u in np.where(w >= STRONG_THRESHOLD)[0]]
    rule = entry["strong_unit_rule"]
    _require(units == [int(u) for u in rule["units"]], f"{animal} strong units mismatch")
    _require(len(units) == int(rule["n_selected"]), f"{animal} n_selected")
    idx = np.asarray(units, dtype=np.int64)
    _require(
        float(np.max(np.abs(np.sqrt(sqnorm[idx]) - np.asarray(rule["loading_norm"], float)))) < 1e-5,
        f"{animal} loading_norm",
    )
    _require(
        float(np.max(np.abs(sqnorm[idx] - np.asarray(rule["loading_sqnorm"], float)))) < 1e-5,
        f"{animal} loading_sqnorm",
    )
    _require(
        float(np.max(np.abs(mu_hat[idx] - np.asarray(rule["mu_per_bin"], float)))) < 1e-5,
        f"{animal} mu_per_bin",
    )
    _require(
        float(np.max(np.abs(w[idx] - np.asarray(rule["w"], float)))) < 1e-5,
        f"{animal} w",
    )
    _require(abs(float(w[idx].sum()) - float(rule["sum_w"])) < 1e-4, f"{animal} sum_w")
    C4s = C4[idx, :]
    U, S, _Vt = np.linalg.svd(C4s, full_matrices=False)
    C2_recalc = _canonicalize_c2(U)
    _require(
        float(np.max(np.abs(S[:4] - np.asarray(entry["c4_singular_values_top4"], float)))) < 1e-8,
        f"{animal} singular values",
    )
    C2_proto = np.asarray(entry["c2"], dtype=np.float64)
    c2_diff = float(np.max(np.abs(C2_recalc - C2_proto)))
    _require(c2_diff < 1e-12, f"{animal} C2 mismatch {c2_diff}")
    ortho_err = float(np.max(np.abs(C2_proto.T @ C2_proto - np.eye(K_LAT))))
    _require(ortho_err < 1e-12, f"{animal} C2 orthonormal err {ortho_err}")
    _require(_canonical_sha(C2_proto.tolist()) == entry["c2_sha256"], f"{animal} c2 sha")
    return {
        "entry": entry,
        "Y_fit": Y_fit,
        "Y_eval": Y_eval,
        "C4": C4,
        "C2": C2_proto,
        "C2_recalc": C2_recalc,
        "c2_recompute_max_abs_diff": c2_diff,
        "c2_orthonormal_max_abs_err": ortho_err,
        "units": units,
        "fitmeta": fitmeta,
    }


def _strong_payload(entry: dict) -> dict:
    rule = entry["strong_unit_rule"]
    return {
        "rule": rule["rule"],
        "threshold": float(rule["threshold"]),
        "units": [int(u) for u in rule["units"]],
        "n_selected": int(rule["n_selected"]),
        "loading_norm": [float(x) for x in rule["loading_norm"]],
        "loading_sqnorm": [float(x) for x in rule["loading_sqnorm"]],
        "mu_per_bin": [float(x) for x in rule["mu_per_bin"]],
        "w": [float(x) for x in rule["w"]],
        "sum_w": float(rule["sum_w"]),
    }


def _fit_result_json(r: dict) -> dict:
    return {
        "a_init": r["a_init"],
        "success": bool(r["success"]),
        "nit": int(r["nit"]),
        "nfev": int(r["nfev"]),
        "message": r["message"],
        "ll_obj": float(r["ll_obj"]),
        "ll": float(r["ll"]),
        "logdet": float(r["logdet"]),
        "newton_iters": int(r["newton_iters"]),
        "newton_converged": bool(r["newton_converged"]),
        "nc_false": int(r["nc_false"]),
        "a": float(r["a"]),
        "Q": [[float(x) for x in row] for row in r["Q"]],
        "V0": [[float(x) for x in row] for row in r["V0"]],
        "b": [float(x) for x in r["b"]],
        "wall_s": float(r["wall_s"]),
    }


def _fit_payload(fit: dict) -> dict:
    return {
        "mode": fit["mode"],
        "n_params": int(fit["n_params"]),
        "a_starts_requested": [None if x is None else float(x) for x in fit["a_starts_requested"]],
        "fallback_attempted": bool(fit["fallback_attempted"]),
        "a_fallback": None if fit["a_fallback"] is None else float(fit["a_fallback"]),
        "best": _fit_result_json(fit["best"]),
        "starts": [_fit_result_json(r) for r in fit["starts"]],
    }


def _sim_cell_path(label: str, seed: int) -> str:
    return f"{SIM_CELL_DIR}/sim_{label}_s{seed}.json"


def _real_cell_path(animal: str) -> str:
    return f"{REAL_CELL_DIR}/{animal}_multidimensional_drift_cell.json"


def _arm_finite_ok(fit_best: dict, pred: dict) -> bool:
    vals = [
        fit_best["ll"],
        fit_best["logdet"],
        fit_best["a"],
        *np.ravel(fit_best["Q"]).tolist(),
        *np.ravel(fit_best["V0"]).tolist(),
        *fit_best["b"],
        pred["mean_nll"],
        *pred["mean_nll_per_unit"],
        pred["pmf_rowsum_max_err"],
    ]
    return bool(all(math.isfinite(float(x)) for x in vals))


def _arm_gate_ok(fit_best: dict, pred: dict) -> dict:
    finite = _arm_finite_ok(fit_best, pred)
    newt = bool(fit_best["newton_converged"] is True)
    pred_ok = bool(pred.get("finite") is True and float(pred["pmf_rowsum_max_err"]) <= PMF_ROWSUM_TOL)
    succ = bool(fit_best["success"] is True)
    return {
        "finite_ok": finite,
        "newton_converged": newt,
        "pred_ok": pred_ok,
        "success": succ,
        "pass": bool(finite and newt and pred_ok),
    }


def run_sim_cell(label: str, seed: int) -> dict:
    _require(label in SIM_TRUTH_BY_LABEL, f"unknown truth {label}")
    _require(int(seed) in SIM_SEEDS, f"unknown seed {seed}")
    proto, _info = load_protocol()
    spec = SIM_TRUTH_BY_LABEL[label]
    t0 = time.time()
    truth = _make_truth(spec, int(seed))
    Y = truth["Y"]
    Y_fit = Y[:FIT_BINS]
    C = np.eye(K_LAT, dtype=np.float64)
    fit_ou = _fit_model(Y_fit, C, "OU2")
    fit_rw = _fit_model(Y_fit, C, "RW2")
    cell_label = f"{label}_s{int(seed)}"
    pred_ou = _predictive_nll(Y, fit_ou["best"], C, cell_label)
    pred_rw = _predictive_nll(Y, fit_rw["best"], C, cell_label)
    ll_ou = float(fit_ou["best"]["ll"])
    ll_rw = float(fit_rw["best"]["ll"])
    nll_ou = float(pred_ou["mean_nll"])
    nll_rw = float(pred_rw["mean_nll"])
    payload = {
        "schema": SIM_CELL_SCHEMA,
        "task": "MAGI-HG P2 Multidimensional Drift",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "flags": {
            "scored": False,
            "promotion": "none",
            "simulation_only": True,
            "real_cohort_evidence": False,
        },
        "truth": {
            "label": label,
            "kind": spec["kind"],
            "a_true": float(spec["a_true"]),
            "primary": bool(spec["primary"]),
            "role": spec["role"],
            "seed": int(seed),
            "T": TOTAL_BINS,
            "dt": DT,
            "b_true": [float(x) for x in truth["b"]],
            "Q_true": truth["Q"].tolist(),
            "Vss_true": truth["Vss"].tolist(),
            "a_true_used": float(truth["a"]),
        },
        "latent_C": C.tolist(),
        "data": {
            "sha256": _data_sha(Y),
            "shape": [int(Y.shape[0]), int(Y.shape[1])],
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "counts_sum": int(Y.sum()),
            "fit_counts_sum": int(Y_fit.sum()),
            "eval_counts_sum": int(Y[FIT_BINS:].sum()),
            "sha_rule": "sha256(ascontiguousarray(Y.astype(int64)).tobytes())",
        },
        "fit": {
            "OU2": _fit_payload(fit_ou),
            "RW2": _fit_payload(fit_rw),
        },
        "pred": {"OU2": pred_ou, "RW2": pred_rw},
        "ll_ou": ll_ou,
        "ll_rw": ll_rw,
        "delta_ll": float(ll_ou - ll_rw),
        "nll_ou": nll_ou,
        "nll_rw": nll_rw,
        "delta_nll": float(nll_rw - nll_ou),
        "a_hat_ou": float(fit_ou["best"]["a"]),
        "abs_a_err_ou": float(abs(fit_ou["best"]["a"] - float(spec["a_true"]))),
        "pmf_rowsum_max_err": float(max(pred_ou["pmf_rowsum_max_err"], pred_rw["pmf_rowsum_max_err"])),
        "prediction_endpoint": "j=440..719 one-step predictive pmf; full 720-bin filter",
        "prediction_seed_prefix": SEED_PREFIX,
        "wall_s": float(time.time() - t0),
    }
    path = _sim_cell_path(label, int(seed))
    _write_json(path, payload)
    print(
        json.dumps(
            {
                "sim_cell_path": path,
                "label": label,
                "seed": int(seed),
                "delta_ll": payload["delta_ll"],
                "a_hat_ou": payload["a_hat_ou"],
                "wall_s": payload["wall_s"],
            },
            sort_keys=True,
        )
    )
    return payload


def _sim_summary_from_cell(cell: dict, label: str, seed: int, spec: dict) -> dict:
    fit_ou = cell["fit"]["OU2"]["best"]
    fit_rw = cell["fit"]["RW2"]["best"]
    pred_ou = cell["pred"]["OU2"]
    pred_rw = cell["pred"]["RW2"]
    gate_ou = _arm_gate_ok(fit_ou, pred_ou)
    gate_rw = _arm_gate_ok(fit_rw, pred_rw)
    ll_ou = float(fit_ou["ll"])
    ll_rw = float(fit_rw["ll"])
    nll_ou = float(pred_ou["mean_nll"])
    nll_rw = float(pred_rw["mean_nll"])
    delta_ll = float(ll_ou - ll_rw)
    delta_nll = float(nll_rw - nll_ou)
    consistent = bool(
        abs(float(cell["delta_ll"]) - delta_ll) <= 1e-9
        and abs(float(cell["delta_nll"]) - delta_nll) <= 1e-9
        and abs(float(cell["a_hat_ou"]) - float(fit_ou["a"])) <= 1e-12
        and abs(float(cell["nll_ou"]) - nll_ou) <= 1e-12
        and abs(float(cell["nll_rw"]) - nll_rw) <= 1e-12
    )
    return {
        "label": label,
        "seed": int(seed),
        "primary": bool(spec["primary"]),
        "role": spec["role"],
        "a_true": float(spec["a_true"]),
        "kind": spec["kind"],
        "delta_ll": delta_ll,
        "delta_nll": delta_nll,
        "ll_ou": ll_ou,
        "ll_rw": ll_rw,
        "nll_ou": nll_ou,
        "nll_rw": nll_rw,
        "a_hat_ou": float(fit_ou["a"]),
        "abs_a_err_ou": float(abs(float(fit_ou["a"]) - float(spec["a_true"]))),
        "a_hat_rw": float(fit_rw["a"]),
        "pmf_rowsum_max_err": float(max(float(pred_ou["pmf_rowsum_max_err"]), float(pred_rw["pmf_rowsum_max_err"]))),
        "finite_ok": bool(gate_ou["finite_ok"] and gate_rw["finite_ok"]),
        "newton_converged_ou": bool(gate_ou["newton_converged"]),
        "newton_converged_rw": bool(gate_rw["newton_converged"]),
        "pred_ok_ou": bool(gate_ou["pred_ok"]),
        "pred_ok_rw": bool(gate_rw["pred_ok"]),
        "success_ou": bool(gate_ou["success"]),
        "success_rw": bool(gate_rw["success"]),
        "fit_ok_both": bool(gate_ou["pass"] and gate_rw["pass"]),
        "consistent": consistent,
    }


def _build_sim_score(proto: dict) -> dict:
    refs_art = verify_reference_artifacts(proto)
    cells_summary = []
    data_errors = []
    delta_vector = []
    delta_vector_order = []
    pending_cells = []
    for spec in SIM_TRUTH_SPECS:
        for seed in SIM_SEEDS:
            label = spec["label"]
            rel = _sim_cell_path(label, int(seed))
            path = ROOT / rel
            if not path.is_file():
                data_errors.append({"path": rel, "reason": "missing"})
                continue
            cell = _load_json(path)
            if cell.get("schema") != SIM_CELL_SCHEMA:
                data_errors.append({"path": rel, "reason": "schema"})
            if cell.get("protocol_sha256") != PROTOCOL_SHA256:
                data_errors.append({"path": rel, "reason": "protocol_sha"})
            if cell.get("scored") is not False or cell.get("promotion") != "none":
                data_errors.append({"path": rel, "reason": "flags"})
            truth_meta = cell.get("truth", {})
            if not (
                truth_meta.get("label") == label
                and int(truth_meta.get("seed", -1)) == int(seed)
                and truth_meta.get("kind") == spec["kind"]
                and float(truth_meta.get("a_true", -999)) == float(spec["a_true"])
                and bool(truth_meta.get("primary")) == bool(spec["primary"])
                and truth_meta.get("role") == spec["role"]
            ):
                data_errors.append({"path": rel, "reason": "truth_meta"})
            tr = _make_truth(spec, int(seed))
            Y = tr["Y"]
            if _data_sha(Y) != cell.get("data", {}).get("sha256"):
                data_errors.append({"path": rel, "reason": "data_sha"})
            if int(Y.sum()) != int(cell.get("data", {}).get("counts_sum", -1)):
                data_errors.append({"path": rel, "reason": "counts_sum"})
            if [int(Y.shape[0]), int(Y.shape[1])] != cell.get("data", {}).get("shape"):
                data_errors.append({"path": rel, "reason": "shape"})
            if cell.get("latent_C") != [[1.0, 0.0], [0.0, 1.0]]:
                data_errors.append({"path": rel, "reason": "latent_C"})
            summary = _sim_summary_from_cell(cell, label, int(seed), spec)
            if not summary["consistent"]:
                data_errors.append({"path": rel, "reason": "delta_consistency"})
            summary["cell_path"] = rel
            summary["cell_sha256"] = _sha_file(path)
            cells_summary.append(summary)
            delta_vector.append(float(summary["delta_ll"]))
            delta_vector_order.append(f"{label}_s{int(seed)}")
            pending_cells.append(summary)

    n_expected = len(SIM_TRUTH_SPECS) * len(SIM_SEEDS)
    data_ok = bool(len(cells_summary) == n_expected and len(data_errors) == 0)
    primary_cells = [c for c in cells_summary if c["label"] in SIM_PRIMARY_TRUTHS]
    boundary_cells = [c for c in cells_summary if c["label"] in SIM_BOUNDARY_TRUTHS]
    ou_cells = [c for c in primary_cells if c["label"] in ("S_OU2_090", "S_OU2_095")]
    rw_cells = [c for c in primary_cells if c["label"] == "S_RW2"]

    ou_ll_hits = [c for c in ou_cells if c["delta_ll"] > SIM_OU_DLL_MIN]
    rw_ll_hits = [c for c in rw_cells if c["delta_ll"] < SIM_RW_DLL_MAX]
    ou_a_hits = [c for c in ou_cells if c["abs_a_err_ou"] <= SIM_OU_A_ERR_MAX]
    rw_a_hits = [c for c in rw_cells if c["a_hat_ou"] >= SIM_RW_A_MIN]
    primary_opt_hits = [c for c in primary_cells if c["success_ou"] and c["success_rw"]]

    fin_fail_finite = [f"{c['label']}_s{c['seed']}" for c in cells_summary if not c["finite_ok"]]
    fin_fail_newton = [
        f"{c['label']}_s{c['seed']}"
        for c in cells_summary
        if not (c["newton_converged_ou"] and c["newton_converged_rw"])
    ]
    fin_fail_pred = [
        f"{c['label']}_s{c['seed']}"
        for c in cells_summary
        if not (c["pred_ok_ou"] and c["pred_ok_rw"])
    ]
    pmf_max = max((c["pmf_rowsum_max_err"] for c in cells_summary), default=float("nan"))

    gate_details = {
        "G-SIM-FIN": {
            "pass": bool(
                data_ok
                and len(cells_summary) == n_expected
                and len(fin_fail_finite) == 0
                and len(fin_fail_newton) == 0
                and len(fin_fail_pred) == 0
                and math.isfinite(pmf_max)
                and pmf_max <= PMF_ROWSUM_TOL
            ),
            "n_cells": len(cells_summary),
            "n_fits": 2 * len(cells_summary),
            "data_ok": data_ok,
            "fail_finite": fin_fail_finite,
            "fail_newton": fin_fail_newton,
            "fail_pred": fin_fail_pred,
            "pmf_rowsum_max_err_max": float(pmf_max) if math.isfinite(pmf_max) else None,
            "pmf_rowsum_max_err_tol": PMF_ROWSUM_TOL,
        },
        "G-SIM-OU-LL": {
            "pass": bool(len(ou_ll_hits) == 6 and len(ou_cells) == 6),
            "required_count": 6,
            "n_pass": int(len(ou_ll_hits)),
            "threshold_strict": SIM_OU_DLL_MIN,
            "values": [
                {"key": f"{c['label']}_s{c['seed']}", "delta_ll": c["delta_ll"]} for c in ou_cells
            ],
        },
        "G-SIM-RW-LL": {
            "pass": bool(len(rw_ll_hits) == 3 and len(rw_cells) == 3),
            "required_count": 3,
            "n_pass": int(len(rw_ll_hits)),
            "threshold_strict": SIM_RW_DLL_MAX,
            "values": [
                {"key": f"{c['label']}_s{c['seed']}", "delta_ll": c["delta_ll"]} for c in rw_cells
            ],
        },
        "G-SIM-OU-A": {
            "pass": bool(len(ou_a_hits) == 6 and len(ou_cells) == 6),
            "required_count": 6,
            "n_pass": int(len(ou_a_hits)),
            "abs_a_err_max": SIM_OU_A_ERR_MAX,
            "values": [
                {
                    "key": f"{c['label']}_s{c['seed']}",
                    "a_true": c["a_true"],
                    "a_hat_ou": c["a_hat_ou"],
                    "abs_a_err": c["abs_a_err_ou"],
                }
                for c in ou_cells
            ],
        },
        "G-SIM-RW-A": {
            "pass": bool(len(rw_a_hits) == 3 and len(rw_cells) == 3),
            "required_count": 3,
            "n_pass": int(len(rw_a_hits)),
            "a_hat_ou_min": SIM_RW_A_MIN,
            "values": [
                {"key": f"{c['label']}_s{c['seed']}", "a_hat_ou": c["a_hat_ou"]} for c in rw_cells
            ],
        },
        "G-SIM-OPT": {
            "pass": bool(len(primary_opt_hits) == 9 and len(primary_cells) == 9),
            "required_count": 9,
            "n_pass": int(len(primary_opt_hits)),
            "values": [
                {
                    "key": f"{c['label']}_s{c['seed']}",
                    "success_ou": c["success_ou"],
                    "success_rw": c["success_rw"],
                }
                for c in primary_cells
            ],
        },
    }
    gates = {k: bool(v["pass"]) for k, v in gate_details.items()}
    sim_gate_pass = bool(all(gates.values()))
    boundary_descriptive = {
        f"{c['label']}_s{c['seed']}": {
            "label": c["label"],
            "seed": c["seed"],
            "a_true": c["a_true"],
            "delta_ll": c["delta_ll"],
            "a_hat_ou": c["a_hat_ou"],
            "abs_a_err_ou": c["abs_a_err_ou"],
            "delta_nll": c["delta_nll"],
            "note": "boundary truth; disclosed only; not part of primary sim gates",
        }
        for c in boundary_cells
    }
    primary_delta_vector = [
        float(c["delta_ll"]) for c in cells_summary if c["label"] in SIM_PRIMARY_TRUTHS
    ]
    primary_delta_order = [
        f"{c['label']}_s{c['seed']}" for c in cells_summary if c["label"] in SIM_PRIMARY_TRUTHS
    ]
    return {
        "schema": SIM_SCORE_SCHEMA,
        "task": "MAGI-HG P2 Multidimensional Drift",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(PROTOCOL_PATH),
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "sim_gate_pass": sim_gate_pass,
        "gates": gates,
        "gate_details": gate_details,
        "n_cells_expected": int(n_expected),
        "n_cells_found": int(len(cells_summary)),
        "n_fits_total": int(2 * len(cells_summary)),
        "data_ok": bool(data_ok),
        "data_errors": data_errors,
        "delta_vector": [float(x) for x in delta_vector],
        "delta_vector_order": delta_vector_order,
        "delta_vector_primary": [float(x) for x in primary_delta_vector],
        "delta_vector_primary_order": primary_delta_order,
        "cells": cells_summary,
        "boundary_descriptive": boundary_descriptive,
        "reference_artifacts_pass": bool(refs_art["pass"]),
        "reference_artifacts_n_checked": int(refs_art["n_checked"]),
        "notes": (
            "Simulation calibration only; not real-cohort evidence. Boundary truths "
            "(S_OU2_080/S_OU2_098/S_OU2_0995) are reported descriptively and do not "
            "enter G-SIM-OU-*/RW-* primary gates."
        ),
    }


def run_sim_aggregate() -> dict:
    proto, info = load_protocol()
    art = verify_reference_artifacts(proto)
    _require(art["pass"], "reference artifacts mismatch in sim-aggregate")
    score = _build_sim_score(proto)
    path = _write_json(SIM_SCORE_PATH, score)
    print(
        json.dumps(
            {
                "sim_score_path": SIM_SCORE_PATH,
                "sim_gate_pass": score["sim_gate_pass"],
                "gates": score["gates"],
                "sha256": _sha_file(path),
                "protocol_sha256": PROTOCOL_SHA256,
                "protocol_recalculated_sha256": info["protocol_recalculated_sha256"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(score["sim_gate_pass"], f"simulation gates failed: {score['gates']}")
    return score


def run_animal_cell(animal: str) -> dict:
    _require(animal in PANEL_7, f"unknown animal {animal}")
    proto, _info = load_protocol()
    t0 = time.time()
    assets = _verify_real_assets(proto, animal)
    entry = assets["entry"]
    units = assets["units"]
    idx = np.asarray(units, dtype=np.int64)
    C2 = assets["C2"]
    Y_fit_all = assets["Y_fit"]
    Y_eval_all = assets["Y_eval"]
    Y_fit = Y_fit_all[:, idx]
    Y_eval = Y_eval_all[:, idx]
    Y_full = np.concatenate([Y_fit, Y_eval], axis=0)
    n_sel = int(len(units))
    fit_ou = _fit_model(Y_fit, C2, "OU2")
    fit_rw = _fit_model(Y_fit, C2, "RW2")
    cell_label = f"real_{animal}"
    pred_ou = _predictive_nll(Y_full, fit_ou["best"], C2, cell_label)
    pred_rw = _predictive_nll(Y_full, fit_rw["best"], C2, cell_label)
    ll_ou = float(fit_ou["best"]["ll"])
    ll_rw = float(fit_rw["best"]["ll"])
    delta_ll = float(ll_ou - ll_rw)
    if delta_ll > OU_DLL_MIN:
        direction = "ou_favored"
    elif delta_ll < RW_DLL_MAX:
        direction = "rw_favored"
    else:
        direction = "indistinguishable"
    nll_ou = float(pred_ou["mean_nll"])
    nll_rw = float(pred_rw["mean_nll"])
    Q_ou = np.asarray(fit_ou["best"]["Q"], dtype=np.float64)
    Q_rw = np.asarray(fit_rw["best"]["Q"], dtype=np.float64)
    payload = {
        "schema": REAL_CELL_SCHEMA,
        "task": "MAGI-HG P2 Multidimensional Drift",
        "protocol_sha256": PROTOCOL_SHA256,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "flags": {
            "scored": False,
            "promotion": "none",
            "same_panel_as_p2_cosmoothing": True,
            "independent_cohort_replication_claim": False,
            "external_validation_performed": False,
        },
        "animal": animal,
        "source": {
            "fit_counts_path": entry["fit_counts_path"],
            "fit_counts_sha256": entry["fit_counts_sha256"],
            "eval_counts_path": entry["eval_counts_path"],
            "eval_counts_sha256": entry["eval_counts_sha256"],
            "plds_fit_path": entry["plds_fit_path"],
            "plds_fit_sha256": entry["plds_fit_sha256"],
            "fitmeta_path": entry["fitmeta_path"],
            "fitmeta_sha256": entry["fitmeta_sha256"],
            "n_units_total": int(entry["n_units_total"]),
            "n_selected": n_sel,
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "fit_counts_sum": int(entry["fit_counts_sum"]),
            "eval_counts_sum": int(entry["eval_counts_sum"]),
            "fit_counts_sum_selected": int(Y_fit.sum()),
            "eval_counts_sum_selected": int(Y_eval.sum()),
        },
        "strong_unit_rule": _strong_payload(entry),
        "c2_rule": entry["c2_rule"],
        "c2": C2.tolist(),
        "c2_sha256": entry["c2_sha256"],
        "c2_orthonormal_max_abs_err": float(assets["c2_orthonormal_max_abs_err"]),
        "c2_recompute_max_abs_diff": float(assets["c2_recompute_max_abs_diff"]),
        "c4_singular_values_top4": [float(x) for x in entry["c4_singular_values_top4"]],
        "latent_dim": K_LAT,
        "data": {
            "fit_counts_shape": [int(Y_fit.shape[0]), int(Y_fit.shape[1])],
            "eval_counts_shape": [int(Y_eval.shape[0]), int(Y_eval.shape[1])],
            "full_counts_shape": [int(Y_full.shape[0]), int(Y_full.shape[1])],
            "fit_counts_sha256_selected": _data_sha(Y_fit),
            "eval_counts_sha256_selected": _data_sha(Y_eval),
        },
        "fit": {
            "OU2": _fit_payload(fit_ou),
            "RW2": _fit_payload(fit_rw),
        },
        "pred": {"OU2": pred_ou, "RW2": pred_rw},
        "ll_ou": ll_ou,
        "ll_rw": ll_rw,
        "delta_ll": delta_ll,
        "nll_ou": nll_ou,
        "nll_rw": nll_rw,
        "delta_nll": float(nll_rw - nll_ou),
        "direction": direction,
        "direction_rule": {
            "ou_favored": "delta_ll > 1.0",
            "rw_favored": "delta_ll < -1.0",
            "indistinguishable": "-1.0 <= delta_ll <= 1.0",
        },
        "a_hat_ou": float(fit_ou["best"]["a"]),
        "a_hat_rw": float(fit_rw["best"]["a"]),
        "q_eigenvalues_desc_ou": [float(x) for x in np.linalg.eigvalsh(Q_ou)[::-1]],
        "q_eigenvalues_desc_rw": [float(x) for x in np.linalg.eigvalsh(Q_rw)[::-1]],
        "pmf_rowsum_max_err": float(max(pred_ou["pmf_rowsum_max_err"], pred_rw["pmf_rowsum_max_err"])),
        "prediction_endpoint": "j=440..719 one-step predictive pmf; full 720-bin filter",
        "prediction_seed_prefix": SEED_PREFIX,
        "disclosure": proto["disclosure"],
        "wall_s": float(time.time() - t0),
    }
    path = _real_cell_path(animal)
    _write_json(path, payload)
    print(
        json.dumps(
            {
                "cell_path": path,
                "animal": animal,
                "n_selected": n_sel,
                "delta_ll": delta_ll,
                "direction": direction,
                "a_hat_ou": payload["a_hat_ou"],
                "wall_s": payload["wall_s"],
            },
            sort_keys=True,
        )
    )
    return payload


def _direction_from_delta(delta_ll: float) -> str:
    if delta_ll > OU_DLL_MIN:
        return "ou_favored"
    if delta_ll < RW_DLL_MAX:
        return "rw_favored"
    return "indistinguishable"


def _branch_from_deltas(deltas: list[float]) -> dict:
    n_ou = int(sum(1 for d in deltas if d > OU_DLL_MIN))
    n_rw = int(sum(1 for d in deltas if d < RW_DLL_MAX))
    n_ind = int(len(deltas) - n_ou - n_rw)
    median = float(np.median(np.asarray(deltas, dtype=np.float64)))
    b1 = bool(n_ou >= B1_NOU_MIN and median > B1_MEDIAN_MIN and n_rw <= B1_NRW_MAX)
    b2 = bool(n_rw >= B2_NRW_MIN and median < B2_MEDIAN_MAX and n_ou <= B2_NOU_MAX)
    if b1:
        label = REAL_ENDPOINTS["branch_labels"]["b1"]
    elif b2:
        label = REAL_ENDPOINTS["branch_labels"]["b2"]
    else:
        label = REAL_ENDPOINTS["branch_labels"]["b3"]
    return {
        "label": label,
        "n_animals": int(len(deltas)),
        "n_ou_favored": n_ou,
        "n_rw_favored": n_rw,
        "n_indistinguishable": n_ind,
        "median_delta_ll": median,
        "b1_condition": b1,
        "b2_condition": b2,
    }


def _cell_real_check(proto: dict, animal: str, cell: dict) -> tuple[dict, dict, list[str]]:
    errors = []
    entry = proto["animals_data"][animal]
    if cell.get("schema") != REAL_CELL_SCHEMA:
        errors.append("schema")
    if cell.get("protocol_sha256") != PROTOCOL_SHA256:
        errors.append("protocol_sha256")
    if cell.get("scored") is not False or cell.get("promotion") != "none":
        errors.append("flags")
    if cell.get("animal") != animal:
        errors.append("animal")
    try:
        assets = _verify_real_assets(proto, animal)
        n_c2_diff = float(assets["c2_recompute_max_abs_diff"])
    except AssertionError as exc:
        errors.append(f"assets:{exc}")
        return {}, {}, errors
    src = cell.get("source", {})
    for pk, sk in [
        ("fit_counts_path", "fit_counts_sha256"),
        ("eval_counts_path", "eval_counts_sha256"),
        ("plds_fit_path", "plds_fit_sha256"),
        ("fitmeta_path", "fitmeta_sha256"),
    ]:
        if src.get(pk) != entry[pk] or src.get(sk) != entry[sk]:
            errors.append(f"source_{pk}")
    for k in ["n_units_total", "n_selected", "fit_bins", "eval_bins", "fit_counts_sum", "eval_counts_sum"]:
        expected = len(assets["units"]) if k == "n_selected" else entry[k]
        if int(src.get(k, -1)) != int(expected):
            errors.append(f"source_{k}")
    strong = cell.get("strong_unit_rule", {})
    if [int(u) for u in strong.get("units", [])] != [int(u) for u in entry["strong_unit_rule"]["units"]]:
        errors.append("strong_units")
    if int(strong.get("n_selected", -1)) != int(entry["strong_unit_rule"]["n_selected"]):
        errors.append("strong_n_selected")
    if float(strong.get("threshold", -1)) != STRONG_THRESHOLD:
        errors.append("strong_threshold")
    try:
        C2_cell = np.asarray(cell.get("c2"), dtype=np.float64)
        C2_proto = np.asarray(entry["c2"], dtype=np.float64)
        if C2_cell.shape != C2_proto.shape:
            errors.append("c2_shape")
        elif float(np.max(np.abs(C2_cell - C2_proto))) > 1e-12:
            errors.append("c2_values")
        if cell.get("c2_sha256") != entry["c2_sha256"]:
            errors.append("c2_sha256")
        ortho = float(np.max(np.abs(C2_cell.T @ C2_cell - np.eye(K_LAT))))
        if ortho >= 1e-12:
            errors.append("c2_orthonormal")
        if float(cell.get("c2_recompute_max_abs_diff", 9.0)) > 1e-12:
            errors.append("c2_recompute_diff")
        if float(assets["c2_orthonormal_max_abs_err"]) >= 1e-12:
            errors.append("assets_c2_orthonormal")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"c2:{exc}")
    data = cell.get("data", {})
    if data.get("fit_counts_sha256_selected") != _data_sha(assets["Y_fit"][:, np.asarray(assets["units"], dtype=np.int64)]):
        errors.append("selected_fit_counts_sha")
    if data.get("eval_counts_sha256_selected") != _data_sha(assets["Y_eval"][:, np.asarray(assets["units"], dtype=np.int64)]):
        errors.append("selected_eval_counts_sha")
    data_ok = len(errors) == 0

    fit_ou = cell["fit"]["OU2"]["best"]
    fit_rw = cell["fit"]["RW2"]["best"]
    pred_ou = cell["pred"]["OU2"]
    pred_rw = cell["pred"]["RW2"]
    gate_ou = _arm_gate_ok(fit_ou, pred_ou)
    gate_rw = _arm_gate_ok(fit_rw, pred_rw)
    ll_ou = float(fit_ou["ll"])
    ll_rw = float(fit_rw["ll"])
    delta_ll = float(ll_ou - ll_rw)
    nll_ou = float(pred_ou["mean_nll"])
    nll_rw = float(pred_rw["mean_nll"])
    delta_nll = float(nll_rw - nll_ou)
    direction_recalc = _direction_from_delta(delta_ll)
    consistent = bool(
        abs(float(cell["delta_ll"]) - delta_ll) <= 1e-9
        and abs(float(cell["delta_nll"]) - delta_nll) <= 1e-9
        and abs(float(cell["ll_ou"]) - ll_ou) <= 1e-12
        and abs(float(cell["ll_rw"]) - ll_rw) <= 1e-12
        and abs(float(cell["nll_ou"]) - nll_ou) <= 1e-12
        and abs(float(cell["nll_rw"]) - nll_rw) <= 1e-12
        and abs(float(cell["a_hat_ou"]) - float(fit_ou["a"])) <= 1e-12
    )
    direction_ok = bool(cell.get("direction") == direction_recalc)
    Q_ou = np.asarray(fit_ou["Q"], dtype=np.float64)
    Q_rw = np.asarray(fit_rw["Q"], dtype=np.float64)
    summary = {
        "animal": animal,
        "cell_path": _real_cell_path(animal),
        "cell_sha256": _sha_file(_real_cell_path(animal)),
        "n_selected": int(len(assets["units"])),
        "units": [int(u) for u in assets["units"]],
        "delta_ll": delta_ll,
        "delta_nll": delta_nll,
        "ll_ou": ll_ou,
        "ll_rw": ll_rw,
        "nll_ou": nll_ou,
        "nll_rw": nll_rw,
        "direction": direction_recalc,
        "a_hat_ou": float(fit_ou["a"]),
        "a_hat_rw": float(fit_rw["a"]),
        "q_eigenvalues_desc_ou": [float(x) for x in np.linalg.eigvalsh(Q_ou)[::-1]],
        "q_eigenvalues_desc_rw": [float(x) for x in np.linalg.eigvalsh(Q_rw)[::-1]],
        "pmf_rowsum_max_err_ou": float(pred_ou["pmf_rowsum_max_err"]),
        "pmf_rowsum_max_err_rw": float(pred_rw["pmf_rowsum_max_err"]),
        "newton_converged_ou": bool(gate_ou["newton_converged"]),
        "newton_converged_rw": bool(gate_rw["newton_converged"]),
        "pred_ok_ou": bool(gate_ou["pred_ok"]),
        "pred_ok_rw": bool(gate_rw["pred_ok"]),
        "success_ou": bool(gate_ou["success"]),
        "success_rw": bool(gate_rw["success"]),
        "finite_ok_ou": bool(gate_ou["finite_ok"]),
        "finite_ok_rw": bool(gate_rw["finite_ok"]),
        "finite_ok": bool(gate_ou["finite_ok"] and gate_rw["finite_ok"]),
        "fit_ok_both": bool(gate_ou["pass"] and gate_rw["pass"]),
        "consistent": consistent,
        "direction_ok": direction_ok,
        "data_ok": data_ok,
        "data_errors": errors,
        "c2_recompute_max_abs_diff_vs_protocol": n_c2_diff,
    }
    cell_gate = {
        "cell_present": True,
        "flags_ok": bool(cell.get("scored") is False and cell.get("promotion") == "none"),
        "data_ok": data_ok,
        "finite_ok": bool(gate_ou["finite_ok"] and gate_rw["finite_ok"]),
        "newton_converged_ou": bool(gate_ou["newton_converged"]),
        "newton_converged_rw": bool(gate_rw["newton_converged"]),
        "pred_ok_ou": bool(gate_ou["pred_ok"]),
        "pred_ok_rw": bool(gate_rw["pred_ok"]),
        "consistent": consistent,
        "direction_ok": direction_ok,
    }
    cell_gate["pass"] = bool(all(cell_gate.values()))
    return summary, cell_gate, errors


def _build_real_score(proto: dict) -> dict:
    refs_art = verify_reference_artifacts(proto)
    sim_path = ROOT / SIM_SCORE_PATH
    sim_score_errors = []
    sim_file = None
    if not sim_path.is_file():
        sim_score_errors.append("sim_score_missing")
    else:
        sim_file = _load_json(sim_path)
        if sim_file.get("schema") != SIM_SCORE_SCHEMA:
            sim_score_errors.append("sim_score_schema")
        if sim_file.get("protocol_sha256") != PROTOCOL_SHA256:
            sim_score_errors.append("sim_score_protocol_sha")
        if sim_file.get("scored") is not False or sim_file.get("promotion") != "none":
            sim_score_errors.append("sim_score_flags")
    sim_recomputed = _build_sim_score(proto)
    sim_gate_ok = bool(
        len(sim_score_errors) == 0
        and sim_file is not None
        and sim_file.get("sim_gate_pass") is True
        and sim_recomputed.get("sim_gate_pass") is True
        and sim_file.get("gates") == sim_recomputed.get("gates")
    )
    if len(sim_score_errors) == 0 and sim_file is not None:
        if sim_file.get("sim_gate_pass") is not True:
            sim_score_errors.append("stored_sim_gate_false")
        if sim_recomputed.get("sim_gate_pass") is not True:
            sim_score_errors.append("recomputed_sim_gate_false")
        if sim_file.get("gates") != sim_recomputed.get("gates"):
            sim_score_errors.append("sim_gates_mismatch")

    summaries = []
    cell_gates = {}
    all_data_errors = []
    missing_cells = []
    flags_errors = []
    for animal in PANEL_7:
        rel = _real_cell_path(animal)
        path = ROOT / rel
        if not path.is_file():
            missing_cells.append(rel)
            all_data_errors.append({"path": rel, "reason": "missing"})
            continue
        cell = _load_json(path)
        summary, cgate, errors = _cell_real_check(proto, animal, cell)
        if summary:
            summaries.append(summary)
            cell_gates[animal] = cgate
        if errors:
            all_data_errors.append({"path": rel, "animal": animal, "reasons": errors})
        if cell.get("scored") is not False or cell.get("promotion") != "none":
            flags_errors.append({"path": rel, "reason": "flags"})
    n_expected = len(PANEL_7)
    data_ok = bool(len(summaries) == n_expected and len(missing_cells) == 0 and len(all_data_errors) == 0)
    deltas = [float(s["delta_ll"]) for s in summaries]
    delta_nlls = [float(s["delta_nll"]) for s in summaries]
    a_hats = [float(s["a_hat_ou"]) for s in summaries]
    branch = _branch_from_deltas(deltas) if len(deltas) == n_expected else {
        "label": REAL_ENDPOINTS["branch_labels"]["b3"],
        "n_animals": int(len(deltas)),
        "n_ou_favored": int(sum(1 for d in deltas if d > OU_DLL_MIN)),
        "n_rw_favored": int(sum(1 for d in deltas if d < RW_DLL_MAX)),
        "n_indistinguishable": int(len(deltas) - sum(1 for d in deltas if d > OU_DLL_MIN) - sum(1 for d in deltas if d < RW_DLL_MAX)),
        "median_delta_ll": float(np.median(deltas)) if deltas else float("nan"),
        "b1_condition": False,
        "b2_condition": False,
    }

    fin_fail_finite = [a for a in PANEL_7 if a not in cell_gates or not cell_gates[a]["finite_ok"]]
    fin_fail_newton = [
        a for a in PANEL_7 if a not in cell_gates or not (cell_gates[a]["newton_converged_ou"] and cell_gates[a]["newton_converged_rw"])
    ]
    fin_fail_pred = [
        a for a in PANEL_7 if a not in cell_gates or not (cell_gates[a]["pred_ok_ou"] and cell_gates[a]["pred_ok_rw"])
    ]
    fin_fail_flags = [
        a for a in PANEL_7 if a not in cell_gates or not cell_gates[a]["flags_ok"]
    ]
    fin_fail_consistent = [
        a for a in PANEL_7 if a not in cell_gates or not cell_gates[a]["consistent"]
    ]
    direction_fail = [
        a for a in PANEL_7 if a not in cell_gates or not cell_gates[a]["direction_ok"]
    ]
    branch_ok = bool(
        len(deltas) == n_expected
        and len(direction_fail) == 0
        and branch["label"] == _branch_from_deltas(deltas)["label"]
        and branch["label"] in REAL_ENDPOINTS["branch_labels"].values()
    )
    flags_ok = bool(len(flags_errors) == 0 and sim_file is not None and sim_file.get("scored") is False and sim_file.get("promotion") == "none")
    gate_details = {
        "G-PROTO": {
            "pass": bool(refs_art["pass"] and len(refs_art["mismatches"]) == 0),
            "reference_artifacts_pass": bool(refs_art["pass"]),
            "n_checked": int(refs_art["n_checked"]),
            "mismatches": refs_art["mismatches"],
        },
        "G-DATA": {
            "pass": bool(data_ok),
            "n_cells_found": int(len(summaries)),
            "n_cells_expected": int(n_expected),
            "missing_cells": missing_cells,
            "data_errors": all_data_errors,
            "sim_data_ok": bool(sim_recomputed.get("data_ok") is True),
            "sim_cell_data_errors": sim_recomputed.get("data_errors", []),
        },
        "G-SIM": {
            "pass": bool(sim_gate_ok),
            "sim_score_errors": sim_score_errors,
            "sim_gate_pass_stored": bool(sim_file.get("sim_gate_pass") is True) if sim_file else False,
            "sim_gate_pass_recomputed": bool(sim_recomputed.get("sim_gate_pass") is True),
        },
        "G-FIN": {
            "pass": bool(
                len(summaries) == n_expected
                and len(fin_fail_finite) == 0
                and len(fin_fail_newton) == 0
                and len(fin_fail_pred) == 0
                and len(fin_fail_flags) == 0
                and len(fin_fail_consistent) == 0
            ),
            "n_fits": int(2 * len(summaries)),
            "fail_finite": fin_fail_finite,
            "fail_newton": fin_fail_newton,
            "fail_pred": fin_fail_pred,
            "fail_flags": fin_fail_flags,
            "fail_consistent": fin_fail_consistent,
            "pmf_rowsum_max_err_max": max(
                [max(s["pmf_rowsum_max_err_ou"], s["pmf_rowsum_max_err_rw"]) for s in summaries],
                default=None,
            ),
            "pmf_rowsum_max_err_tol": PMF_ROWSUM_TOL,
        },
        "G-BRANCH": {
            "pass": bool(branch_ok),
            "direction_fail": direction_fail,
            "branch_label": branch["label"],
            "branch_label_recomputed": _branch_from_deltas(deltas)["label"] if deltas else None,
            "n_ou_favored": branch["n_ou_favored"],
            "n_rw_favored": branch["n_rw_favored"],
            "median_delta_ll": branch["median_delta_ll"],
        },
    }
    gates = {k: bool(v["pass"]) for k, v in gate_details.items()}
    all_gates_pass = bool(all(gates.values()))
    all_pass = bool(all_gates_pass and sim_gate_ok and flags_ok)
    sim_sha = _sha_file(sim_path) if sim_path.is_file() else None
    return {
        "schema": SCORE_SCHEMA,
        "task": "MAGI-HG P2 Multidimensional Drift",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": _sha_file(PROTOCOL_PATH),
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "sim_gate_pass": bool(sim_gate_ok),
        "all_gates_pass": all_gates_pass,
        "all_pass": all_pass,
        "flags_ok": flags_ok,
        "flags_errors": flags_errors,
        "gates": gates,
        "gate_details": gate_details,
        "branch": branch,
        "n_ou_favored": int(branch["n_ou_favored"]),
        "n_rw_favored": int(branch["n_rw_favored"]),
        "n_indistinguishable": int(branch["n_indistinguishable"]),
        "median_delta_ll": float(branch["median_delta_ll"]),
        "delta_vector": [float(x) for x in deltas],
        "delta_vector_order": list(PANEL_7),
        "delta_nll_vector": [float(x) for x in delta_nlls],
        "a_hat_vector": [float(x) for x in a_hats],
        "animals": summaries,
        "cell_gates": cell_gates,
        "sim_score_path": SIM_SCORE_PATH,
        "sim_score_sha256": sim_sha,
        "reference_artifacts_pass": bool(refs_art["pass"]),
        "reference_artifacts_n_checked": int(refs_art["n_checked"]),
        "notes": (
            "Same 7 animals as P2 Co-Smoothing (same public IBL Brain-Wide Map "
            "release); no independent-cohort replication or external validation. "
            "Secondary endpoints (predictive NLL, Q eigenvalues, b_hat) are descriptive."
        ),
    }


def run_aggregate() -> dict:
    proto, info = load_protocol()
    score = _build_real_score(proto)
    path = _write_json(SCORE_PATH, score)
    print(
        json.dumps(
            {
                "score_path": SCORE_PATH,
                "all_gates_pass": score["all_gates_pass"],
                "all_pass": score["all_pass"],
                "sim_gate_pass": score["sim_gate_pass"],
                "gates": score["gates"],
                "branch": score["branch"]["label"],
                "delta_vector": score["delta_vector"],
                "sha256": _sha_file(path),
                "protocol_sha256": PROTOCOL_SHA256,
                "protocol_recalculated_sha256": info["protocol_recalculated_sha256"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    return score


def _numeric_diff(a, b, path: str = "", skip_keys: set[str] | None = None) -> tuple[float, list[str]]:
    if skip_keys is None:
        skip_keys = {"created_utc"}
    max_diff = 0.0
    diffs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a.keys()) | set(b.keys())):
            if k in skip_keys:
                continue
            p = f"{path}.{k}" if path else str(k)
            if k not in a:
                diffs.append(f"{p}: missing_in_stored")
                continue
            if k not in b:
                diffs.append(f"{p}: missing_in_recomputed")
                continue
            d, ds = _numeric_diff(a[k], b[k], p, skip_keys)
            if d > max_diff:
                max_diff = d
            diffs.extend(ds)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list_len {len(a)} != {len(b)}")
        for i in range(min(len(a), len(b))):
            d, ds = _numeric_diff(a[i], b[i], f"{path}[{i}]", skip_keys)
            if d > max_diff:
                max_diff = d
            diffs.extend(ds)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append(f"{path}: bool {a!r} != {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(float(a) - float(b))
        if d > max_diff:
            max_diff = d
        if d != 0.0:
            diffs.append(f"{path}: {a!r} != {b!r}")
    else:
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    return float(max_diff), diffs


def _vec_max_diff(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    if len(a) == 0:
        return 0.0
    return float(max(abs(float(x) - float(y)) for x, y in zip(a, b)))


def _flags_all_artifacts() -> tuple[bool, list[dict]]:
    issues = []
    proto = _load_json(PROTOCOL_PATH)
    if proto.get("scored") is not False or proto.get("promotion") != "none":
        issues.append({"path": PROTOCOL_PATH, "reason": "flags"})
    for spec in SIM_TRUTH_SPECS:
        for seed in SIM_SEEDS:
            rel = _sim_cell_path(spec["label"], int(seed))
            p = ROOT / rel
            if not p.is_file():
                issues.append({"path": rel, "reason": "missing"})
                continue
            cell = _load_json(p)
            if cell.get("scored") is not False or cell.get("promotion") != "none":
                issues.append({"path": rel, "reason": "flags"})
    if (ROOT / SIM_SCORE_PATH).is_file():
        sc = _load_json(SIM_SCORE_PATH)
        if sc.get("scored") is not False or sc.get("promotion") != "none":
            issues.append({"path": SIM_SCORE_PATH, "reason": "flags"})
    else:
        issues.append({"path": SIM_SCORE_PATH, "reason": "missing"})
    for animal in PANEL_7:
        rel = _real_cell_path(animal)
        p = ROOT / rel
        if not p.is_file():
            issues.append({"path": rel, "reason": "missing"})
            continue
        cell = _load_json(p)
        if cell.get("scored") is not False or cell.get("promotion") != "none":
            issues.append({"path": rel, "reason": "flags"})
    if (ROOT / SCORE_PATH).is_file():
        sc = _load_json(SCORE_PATH)
        if sc.get("scored") is not False or sc.get("promotion") != "none":
            issues.append({"path": SCORE_PATH, "reason": "flags"})
    else:
        issues.append({"path": SCORE_PATH, "reason": "missing"})
    return bool(len(issues) == 0), issues


def run_validate() -> dict:
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    sim_file = _load_json(SIM_SCORE_PATH)
    sim_recomp = _build_sim_score(proto)
    real_file = _load_json(SCORE_PATH)
    real_recomp = _build_real_score(proto)

    sim_diff, sim_diffs = _numeric_diff(sim_file, sim_recomp)
    real_diff, real_diffs = _numeric_diff(real_file, real_recomp)
    agg_max_diff = float(max(sim_diff, real_diff))
    agg_diffs = [f"sim:{x}" for x in sim_diffs] + [f"score:{x}" for x in real_diffs]
    delta_max_diff = float(
        max(
            _vec_max_diff(sim_file.get("delta_vector", []), sim_recomp.get("delta_vector", [])),
            _vec_max_diff(real_file.get("delta_vector", []), real_recomp.get("delta_vector", [])),
        )
    )

    cell_gates = real_recomp.get("cell_gates", {})
    cell_gates_pass = bool(
        len(cell_gates) == len(PANEL_7) and all(bool(cell_gates[a].get("pass")) for a in PANEL_7 if a in cell_gates)
    )
    score_gates = {k: bool(v) for k, v in real_recomp.get("gates", {}).items()}
    sim_gates = {k: bool(v) for k, v in sim_recomp.get("gates", {}).items()}
    gates_match = bool(
        sim_file.get("gates") == sim_recomp.get("gates")
        and real_file.get("gates") == real_recomp.get("gates")
        and sim_file.get("sim_gate_pass") == sim_recomp.get("sim_gate_pass")
        and real_file.get("sim_gate_pass") == sim_recomp.get("sim_gate_pass")
    )
    sim_gate_pass = bool(
        sim_file.get("sim_gate_pass") is True and sim_recomp.get("sim_gate_pass") is True and all(sim_gates.values())
    )
    all_gates_pass = bool(
        real_file.get("all_gates_pass") is True
        and real_recomp.get("all_gates_pass") is True
        and all(score_gates.values())
    )
    flags_ok, flag_issues = _flags_all_artifacts()
    branch_ok = bool(
        real_recomp.get("gates", {}).get("G-BRANCH") is True
        and real_file.get("gates", {}).get("G-BRANCH") is True
        and real_recomp.get("branch", {}).get("label") == real_file.get("branch", {}).get("label")
        and real_recomp.get("branch", {}).get("label")
        == _branch_from_deltas(real_recomp.get("delta_vector", []))["label"]
    )
    protocol_ok = bool(
        proto_info["protocol_recalculated_sha256"] == PROTOCOL_SHA256
        and proto_info["design_doc_sha256"] == proto.get("design_doc_sha256")
        and proto_info["pass"] is True
    )
    artifacts_ok = bool(art["pass"] and len(art["mismatches"]) == 0)
    score_file_ok = bool(
        real_file.get("scored") is False
        and real_file.get("promotion") == "none"
        and sim_file.get("scored") is False
        and sim_file.get("promotion") == "none"
    )
    all_pass = bool(
        protocol_ok
        and artifacts_ok
        and flags_ok
        and score_file_ok
        and gates_match
        and all_gates_pass
        and sim_gate_pass
        and branch_ok
        and cell_gates_pass
        and agg_max_diff == 0.0
        and len(agg_diffs) == 0
        and real_diff == 0.0
        and len(real_diffs) == 0
        and delta_max_diff == 0.0
    )
    validation = {
        "schema": VALIDATION_SCHEMA,
        "task": "MAGI-HG P2 Multidimensional Drift",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "score_path": SCORE_PATH,
        "score_sha256": _sha_file(SCORE_PATH),
        "sim_score_path": SIM_SCORE_PATH,
        "sim_score_sha256": _sha_file(SIM_SCORE_PATH),
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "reference_artifacts": {
            "n_checked": int(art["n_checked"]),
            "pass": bool(art["pass"]),
            "mismatches": art["mismatches"],
            "checked_sha256": art["checked_sha256"],
        },
        "aggregate_recompute_max_abs_diff": float(agg_max_diff),
        "aggregate_recompute_mismatches": agg_diffs,
        "sim_recompute_max_abs_diff": float(sim_diff),
        "score_recompute_max_abs_diff": float(real_diff),
        "score_recompute_mismatches": real_diffs,
        "delta_max_diff": float(delta_max_diff),
        "cell_gates": cell_gates,
        "score_gates": score_gates,
        "sim_gates": sim_gates,
        "gates_match": gates_match,
        "branch_ok": branch_ok,
        "flags_ok": flags_ok,
        "flags_issues": flag_issues,
        "sim_gate_pass": sim_gate_pass,
        "all_gates_pass": all_gates_pass,
        "all_pass": all_pass,
    }
    _write_json(VALIDATION_PATH, validation)
    print(
        json.dumps(
            {
                "validation_path": VALIDATION_PATH,
                "all_pass": all_pass,
                "all_gates_pass": all_gates_pass,
                "sim_gate_pass": sim_gate_pass,
                "aggregate_recompute_max_abs_diff": agg_max_diff,
                "score_recompute_max_abs_diff": real_diff,
                "delta_max_diff": delta_max_diff,
                "cell_gates": {a: bool(cell_gates.get(a, {}).get("pass")) for a in PANEL_7},
                "reference_artifacts_mismatches": len(art["mismatches"]),
                "gates_match": gates_match,
                "branch_ok": branch_ok,
                "flags_ok": flags_ok,
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(all_pass, f"validation failed: {validation}")
    return validation


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=["check", "sim-cell", "sim-aggregate", "animal-cell", "aggregate", "validate"],
    )
    ap.add_argument("arg1", nargs="?")
    ap.add_argument("arg2", nargs="?")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        proto, info = load_protocol()
        art = verify_reference_artifacts(proto)
        sim_present = (ROOT / SIM_SCORE_PATH).is_file()
        print(
            json.dumps(
                {
                    "G-PROTO": info,
                    "reference_artifacts": {
                        "n_checked": int(art["n_checked"]),
                        "pass": bool(art["pass"]),
                        "mismatches": art["mismatches"],
                    },
                    "sim_score_present": sim_present,
                },
                indent=1,
                sort_keys=True,
            )
        )
        _require(art["pass"], "reference artifact SHA mismatch")
    elif args.cmd == "sim-cell":
        _require(args.arg1 in SIM_TRUTH_BY_LABEL, f"truth required; one of {SIM_TRUTHS}")
        _require(args.arg2 is not None, "seed required")
        seed = int(args.arg2)
        _require(seed in SIM_SEEDS, f"seed must be one of {SIM_SEEDS}")
        run_sim_cell(args.arg1, seed)
    elif args.cmd == "sim-aggregate":
        run_sim_aggregate()
    elif args.cmd == "animal-cell":
        _require(args.arg1 in PANEL_7, f"animal required; one of {PANEL_7}")
        run_animal_cell(args.arg1)
    elif args.cmd == "aggregate":
        run_aggregate()
    elif args.cmd == "validate":
        run_validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
