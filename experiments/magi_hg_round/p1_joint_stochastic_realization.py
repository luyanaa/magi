"""MAGI-HG P1 Joint Stochastic Realization runner.

Frozen protocol: results/magi_hg/p1_joint_stochastic_realization_protocol.json.
Commands: check | sim-cell <truth> <seed> | sim-aggregate |
          animal-cell <animal> | aggregate | validate.
Parameterized simulation calibration (9 cells) gates real animal cells.
Only new files are written; frozen archives and frozen code are read-only.
scored=false, promotion=none.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.spatial.distance import pdist

from . import launch_contract as contract
from . import m0_ibl as m0
from . import m0_ibl_ranges as ranges
from . import m0_ibl_sources as src
from . import m1_ibl_temporal as temporal
from . import m2_ibl_v3_replay as replay
from . import m3_ibl_short_assay as assay
from . import m3_ibl_short_replication as m3
from . import m6_count_lds_v3 as v3
from . import m6_plds
from . import p2_obs_scaling as po

PROTOCOL_PATH = "results/magi_hg/p1_joint_stochastic_realization_protocol.json"
PROTOCOL_SHA256 = "7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b"

DESIGN_DOC = "docs/MAGI_HG_P1_JOINT_STOCHASTIC_REALIZATION_DESIGN.zh-CN.md"
SIM_CELL_DIR = "results/magi_hg/p1_joint_stochastic_realization_sim_cells"
SIM_SCORE_PATH = "results/magi_hg/p1_joint_stochastic_realization_sim_score.json"
CELL_DIR = "results/magi_hg/p1_joint_stochastic_realization_cells"
SCORE_PATH = "results/magi_hg/p1_joint_stochastic_realization_score.json"
VALIDATION_PATH = "results/magi_hg/p1_joint_stochastic_realization_validation.json"

CELL_SCHEMA = "magi_hg.p1_joint_stochastic_realization.cell.v1"
SIM_CELL_SCHEMA = "magi_hg.p1_joint_stochastic_realization.sim_cell.v1"
SIM_SCORE_SCHEMA = "magi_hg.p1_joint_stochastic_realization.sim_score.v1"
SCORE_SCHEMA = "magi_hg.p1_joint_stochastic_realization.score.v1"
VALIDATION_SCHEMA = "magi_hg.p1_joint_stochastic_realization.validation.v1"

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
WINDOWS = {
    "ZM_2240": [30, 210],
    "ZFM-02373": [60, 240],
    "UCLA034": [30, 210],
    "ZM_2241": [30, 210],
    "CSH_ZAD_029": [90, 270],
    "KS094": [180, 360],
}
PANEL_7 = (
    "CSH_ZAD_025",
    "DY_009",
    "DY_016",
    "KS043",
    "PL033",
    "PL050",
    "UCLA048",
)
M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M3_SPLIT = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
M3_RESULTS = "results/magi_hg/m3_ibl_short_replication_v1_results.json"
M0_PROTOCOL = "results/magi_hg/m0_ibl_v1_protocol.json"
M3_CACHE = Path.home() / "Library/Caches/magi-hg/ibl-m3-short-replication-v1"
EVENT_CACHE = Path.home() / "Library/Caches/magi-hg/p1-joint-stochastic-realization-v1"

BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
LAGS = 4
HORIZON = 8
H1S = 4
H2S = 8
ORIGINS = tuple(480 + 4 * i for i in range(48))
N_ORIGINS = 48
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
HELDOUT_SEED = 4242
HELDOUT_N = 12
DECODER_RIDGE = 1e-6
K_LAT = 4
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = tuple(i for i in range(40) if i not in PROBES)
CAUSAL_ORIGINS = (480, 576, 668)
JOINT_H = 4
JOINT_ACT_Q = 0.75
JOINT_ACT_BLOCK_BINS = 4
JOINT_N_FIT_BLOCKS = 110
S_PRED_DRAWS = 4096
S_ENERGY_DRAWS = 256
JOINT_PMF_FLOOR = 1e-6
IND_PMF_FLOOR = 1e-12
ENERGY_PERM_SEED_OFFSET = 104729
FREEGEN_PATHS = 128
FREEGEN_LEN = 280
REQUIRED_POSITIVE = 5
SPECTRAL_TOL = 1e-9
N_REFS = 21
GATE_NAMES = ("G-PROTO", "G-DATA", "G-FIN", "G-CAUSAL", "G-NLB", "G-SIM")

SIM_TRUTHS = ("S_PLDS", "S_IND", "S_GLM")
SIM_SEEDS = (101, 202, 303)
SIM_N_UNITS = 40

# Frozen real-data branch thresholds (verbatim from protocol/design).
J2_COV_PER_ANIMAL_MAX = 0.80
J2_COV_MEAN_MAX = 0.70
J2_CORR_PER_ANIMAL_MAX = 0.65
J2_CORR_MEAN_MAX = 0.55
J3_SYNC_PER_ANIMAL_MAX = 0.35
J3_SYNC_MEAN_MAX = 0.30
J3_ACTIVE_PER_ANIMAL_MAX = 0.15
J3_ACTIVE_MEAN_MAX = 0.12
J4_CRITERIA = {
    "freegen_mean_rel_mae": (0.80, 0.65),
    "freegen_fano_rel_mae": (0.60, 0.45),
    "freegen_lag1_mae": (0.30, 0.25),
    "freegen_corr_rel_frob": (0.60, 0.50),
}

# Frozen simulation calibration thresholds (verbatim from protocol/design).
SIM_PLDS_GAIN_MEAN_MIN = 0.0005
SIM_NULL_GAIN_POS_MAX = 2
SIM_NULL_GAIN_MARGIN = 0.0005
SIM_PLDS_COND_COV_MAX = 0.50
SIM_COND_COV_MEAN_MARGIN = 0.05
SIM_PLDS_SYNC_MAX = 0.35
SIM_PLDS_ACTIVE_MAX = 0.15
SIM_PLDS_MEAN_REL_MAX = 0.60
SIM_PLDS_FANO_REL_MAX = 0.35
SIM_PLDS_LAG1_MAX = 0.18
SIM_PLDS_CORR_FROB_MAX = 0.35


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _seed_stream(*parts) -> int:
    payload = "magi_hg.p1_joint_stochastic_realization.v1|" + "|".join(
        str(p) for p in parts
    )
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2**31)


def load_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.is_file(), f"protocol missing: {PROTOCOL_PATH}")
    raw = path.read_bytes()
    recalc = _sha_bytes(raw)
    proto = json.loads(raw.decode("utf-8"))
    design_path = contract.ROOT / DESIGN_DOC
    _require(design_path.is_file(), f"design doc missing: {DESIGN_DOC}")
    design_sha = _sha_file(design_path)
    geom = proto.get("geometry", {})
    model = proto.get("model", {})
    transport = proto.get("transport", {})
    ep = proto.get("endpoints", {})
    indep = proto.get("independence", {})
    sim = proto.get("simulation", {})
    sim_gates = sim.get("gates", {})
    j1 = ep.get("J1", {})
    j2 = ep.get("J2", {})
    j3 = ep.get("J3", {})
    j4 = ep.get("J4", {})
    j0 = ep.get("J0_background", {})
    checks = {
        "protocol_sha_constant": bool(recalc == PROTOCOL_SHA256),
        "schema_ok": proto.get("schema")
        == "magi_hg.p1_joint_stochastic_realization.protocol.v1",
        "design_doc_path_ok": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha_ok": proto.get("design_doc_sha256") == design_sha,
        "animals_order_ok": tuple(proto.get("animals_order", [])) == ANIMALS,
        "animals_windows_ok": bool(
            all(
                proto.get("animals", {}).get(a, {}).get("window_s_half_open")
                == WINDOWS[a]
                for a in ANIMALS
            )
        ),
        "independence_ok": bool(
            indep.get("overlap_with_7_panel") == []
            and indep.get("overlap_with_m3_excluded") == []
            and indep.get("same_public_release") is True
            and indep.get("same_as_p1_external_replication_cohort") is True
            and tuple(indep.get("external_replication_animals", [])) == ANIMALS
            and indep.get("new_laboratory_or_external_cohort_claim") is False
            and indep.get("independent_cohort_replication_claim") is False
            and indep.get("external_t4_results_reused_as_evidence") is False
            and indep.get("source_side_isolation_partition_claim") is False
            and tuple(indep.get("seven_panel_animals", [])) == PANEL_7
        ),
        "m3_scope_ok": "No new laboratory or external-cohort claim"
        in str(proto.get("m3_source_caveat_verbatim", "")),
        "geometry_ok": bool(
            int(geom.get("bin_ms", -1)) == BIN_MS
            and float(geom.get("dt", -1)) == DT
            and int(geom.get("fit_bins", -1)) == FIT_BINS
            and int(geom.get("eval_bins", -1)) == EVAL_BINS
            and int(geom.get("total_bins", -1)) == TOTAL_BINS
            and int(geom.get("lags", -1)) == LAGS
            and int(geom.get("horizon_bins", -1)) == HORIZON
            and int(geom.get("h1s_bins", -1)) == H1S
            and int(geom.get("h2s_bins", -1)) == H2S
            and tuple(geom.get("origins_r0", [])) == ORIGINS
            and int(geom.get("n_origins", -1)) == N_ORIGINS
            and int(geom.get("n_grid", -1)) == N_GRID
            and int(geom.get("mc_draws", -1)) == MC_DRAWS
            and int(geom.get("mc_seed_base", -1)) == MC_SEED_BASE
            and int(geom.get("mc_seed_stride", -1)) == MC_SEED_STRIDE
            and int(geom.get("heldout_seed", -1)) == HELDOUT_SEED
            and int(geom.get("heldout_n", -1)) == HELDOUT_N
            and tuple(geom.get("probes", [])) == PROBES
            and tuple(geom.get("pool", [])) == POOL
            and float(geom.get("decoder_ridge", -1)) == DECODER_RIDGE
            and int(geom.get("joint_horizon_bins", -1)) == JOINT_H
            and float(geom.get("joint_activation_quantile", -1)) == JOINT_ACT_Q
            and int(geom.get("joint_activation_block_bins", -1))
            == JOINT_ACT_BLOCK_BINS
            and int(geom.get("joint_n_fit_blocks", -1)) == JOINT_N_FIT_BLOCKS
            and int(geom.get("S_pred_draws", -1)) == S_PRED_DRAWS
            and int(geom.get("S_energy_draws", -1)) == S_ENERGY_DRAWS
            and float(geom.get("joint_pmf_floor", -1)) == JOINT_PMF_FLOOR
            and float(geom.get("ind_pmf_floor", -1)) == IND_PMF_FLOOR
            and int(geom.get("freegen_paths", -1)) == FREEGEN_PATHS
            and int(geom.get("freegen_len_bins", -1)) == FREEGEN_LEN
            and int(geom.get("energy_perm_seed_offset", -1))
            == ENERGY_PERM_SEED_OFFSET
        ),
        "model_ok": bool(
            model.get("kind") == "poisson_plds"
            and int(model.get("latent_dim", -1)) == K_LAT
            and int(model.get("em_config", {}).get("max_iterations", -1))
            == EMCFG["max_iterations"]
            and float(model.get("em_config", {}).get("rel_tol", -1))
            == EMCFG["rel_tol"]
            and float(model.get("em_config", {}).get("spectral_cap", -1))
            == EMCFG["spectral_cap"]
            and bool(model.get("fit_window_only", False))
            and bool(model.get("eval_window_never_used_for_estimation", False))
            and bool(model.get("probes_never_enter_plds_fit", False))
            and "default_rng(seed+13)" in str(model.get("seed_rule", ""))
            and "default_rng(31337)" in str(model.get("joint_rng_rule", ""))
            and model.get("seed_prefix")
            == "magi_hg.p1_joint_stochastic_realization.v1|"
        ),
        "transport_ok": bool(
            transport.get("sidecar_offline_GETs_required") == 0
            and str(transport.get("event_cache_dir", "")).endswith(
                "p1-joint-stochastic-realization-v1"
            )
            and int(transport.get("max_total_GETs", -1)) == 42
            and int(transport.get("max_total_bytes", -1)) == 113434412
            and all(
                int(transport.get("per_animal_max_GETs", {}).get(a, -1))
                == int(proto["animals"][a]["n_allowed_requests"])
                for a in ANIMALS
            )
            and all(
                int(transport.get("per_animal_exact_bytes", {}).get(a, -1))
                == int(proto["animals"][a]["projected_bytes"])
                for a in ANIMALS
            )
        ),
        "endpoints_j1_ok": bool(
            j1.get("metric") == "joint_pmf_dependency_gain"
            and j1.get("branch_rule") == "n_positive >= 5 of 6 and cohort mean > 0"
            and j1.get("labels", {}).get("supported")
            == "joint_pmf_dependency_supported"
            and j1.get("labels", {}).get("otherwise")
            == "joint_pmf_dependency_not_supported"
            and float(j1.get("joint_activation_quantile", -1)) == JOINT_ACT_Q
            and float(j1.get("joint_pmf_floor", -1)) == JOINT_PMF_FLOOR
            and float(j1.get("ind_pmf_floor", -1)) == IND_PMF_FLOOR
        ),
        "endpoints_j2_ok": bool(
            j2.get("primary_metric") == "cond_cov_rel_frob"
            and float(j2.get("thresholds", {}).get("cond_cov_rel_frob_per_animal_max", -1))
            == J2_COV_PER_ANIMAL_MAX
            and float(j2.get("thresholds", {}).get("cond_cov_rel_frob_mean_max", -1))
            == J2_COV_MEAN_MAX
            and float(j2.get("thresholds", {}).get("cond_corr_rel_frob_per_animal_max", -1))
            == J2_CORR_PER_ANIMAL_MAX
            and float(j2.get("thresholds", {}).get("cond_corr_rel_frob_mean_max", -1))
            == J2_CORR_MEAN_MAX
            and j2.get("labels", {}).get("cov_calibrated") == "cond_cov_calibrated"
            and j2.get("labels", {}).get("cov_otherwise")
            == "cond_cov_not_calibrated"
            and j2.get("labels", {}).get("corr_calibrated")
            == "cond_corr_calibrated"
            and j2.get("labels", {}).get("corr_otherwise")
            == "cond_corr_not_calibrated"
            and j2.get("labels", {}).get("calibrated")
            == "conditional_covariance_calibrated"
            and j2.get("labels", {}).get("otherwise")
            == "conditional_covariance_not_calibrated"
            and j2.get("raw_background_only") is True
        ),
        "endpoints_j3_ok": bool(
            float(j3.get("thresholds", {}).get("sync_rate_rel_err_per_animal_max", -1))
            == J3_SYNC_PER_ANIMAL_MAX
            and float(j3.get("thresholds", {}).get("sync_rate_rel_err_mean_max", -1))
            == J3_SYNC_MEAN_MAX
            and float(j3.get("thresholds", {}).get("active_rate_rel_err_per_animal_max", -1))
            == J3_ACTIVE_PER_ANIMAL_MAX
            and float(j3.get("thresholds", {}).get("active_rate_rel_err_mean_max", -1))
            == J3_ACTIVE_MEAN_MAX
            and j3.get("labels", {}).get("sync_calibrated")
            == "sync_rate_calibrated"
            and j3.get("labels", {}).get("sync_otherwise")
            == "sync_rate_not_calibrated"
            and j3.get("labels", {}).get("active_calibrated")
            == "active_rate_calibrated"
            and j3.get("labels", {}).get("active_otherwise")
            == "active_rate_not_calibrated"
            and j3.get("labels", {}).get("calibrated")
            == "joint_activation_rates_calibrated"
            and j3.get("labels", {}).get("otherwise")
            == "joint_activation_rates_not_calibrated"
        ),
        "endpoints_j4_ok": bool(
            j4.get("labels", {}).get("calibrated") == "free_generation_calibrated"
            and j4.get("labels", {}).get("otherwise")
            == "free_generation_not_calibrated"
            and all(
                float(j4.get("criteria", {}).get(k, {}).get("per_animal_max", -1))
                == v[0]
                and float(j4.get("criteria", {}).get(k, {}).get("mean_max", -1))
                == v[1]
                for k, v in J4_CRITERIA.items()
            )
        ),
        "endpoints_j0_ok": bool(
            j0.get("descriptive_only") is True
            and int(j0.get("energy_perm_seed_offset", -1))
            == ENERGY_PERM_SEED_OFFSET
        ),
        "simulation_ok": bool(
            tuple(sim.get("truths", [])) == SIM_TRUTHS
            and tuple(sim.get("seeds", [])) == SIM_SEEDS
            and int(sim.get("n_units", -1)) == SIM_N_UNITS
            and int(sim.get("total_bins", -1)) == TOTAL_BINS
            and float(sim.get("dt", -1)) == DT
            and int(sim.get("S_pred_draws", -1)) == S_PRED_DRAWS
            and int(sim.get("S_energy_draws", -1)) == S_ENERGY_DRAWS
            and int(sim.get("freegen_paths", -1)) == FREEGEN_PATHS
            and int(sim.get("freegen_len_bins", -1)) == FREEGEN_LEN
            and float(sim.get("joint_activation_quantile", -1)) == JOINT_ACT_Q
            and int(sim.get("joint_horizon_bins", -1)) == JOINT_H
            and "default_rng(seed+13)" in str(sim.get("seed_rule", ""))
            and "default_rng(31337)" in str(sim.get("seed_rule", ""))
            and "('simgen',truth,seed)" in str(sim.get("seed_rule", ""))
            and int(sim.get("em_config", {}).get("max_iterations", -1))
            == EMCFG["max_iterations"]
            and sim.get("generators", {}).get("S_PLDS", {}).get("simulate_seed_suffix")
            == 7
            and float(sim.get("generators", {}).get("S_IND", {}).get("phi", -1))
            == 0.9
            and float(sim.get("generators", {}).get("S_IND", {}).get("sigma", -1))
            == 0.3
            and float(
                sim.get("generators", {}).get("S_GLM", {}).get("positive_weight_cap", -1)
            )
            == 0.6
            and int(sim_gates.get("SIM-J1-GAIN", {}).get("S_PLDS_positive_min", -1))
            == 3
            and float(
                sim_gates.get("SIM-J1-GAIN", {}).get("S_PLDS_mean_min", -1)
            )
            == SIM_PLDS_GAIN_MEAN_MIN
            and int(sim_gates.get("SIM-J1-GAIN", {}).get("null_positive_max", -1))
            == SIM_NULL_GAIN_POS_MAX
            and float(
                sim_gates.get("SIM-J1-GAIN", {}).get("null_mean_margin", -1)
            )
            == SIM_NULL_GAIN_MARGIN
            and float(
                sim_gates.get("SIM-J2-COV", {}).get("S_PLDS_cond_cov_max", -1)
            )
            == SIM_PLDS_COND_COV_MAX
            and float(
                sim_gates.get("SIM-J2-COV", {}).get(
                    "S_PLDS_mean_margin_vs_null", -1
                )
            )
            == SIM_COND_COV_MEAN_MARGIN
            and float(
                sim_gates.get("SIM-J3-RATES", {}).get(
                    "S_PLDS_sync_rel_err_max", -1
                )
            )
            == SIM_PLDS_SYNC_MAX
            and float(
                sim_gates.get("SIM-J3-RATES", {}).get(
                    "S_PLDS_active_rel_err_max", -1
                )
            )
            == SIM_PLDS_ACTIVE_MAX
            and float(
                sim_gates.get("SIM-J4-FREEGEN", {}).get(
                    "S_PLDS_mean_rel_mae_max", -1
                )
            )
            == SIM_PLDS_MEAN_REL_MAX
            and float(
                sim_gates.get("SIM-J4-FREEGEN", {}).get(
                    "S_PLDS_fano_rel_mae_max", -1
                )
            )
            == SIM_PLDS_FANO_REL_MAX
            and float(
                sim_gates.get("SIM-J4-FREEGEN", {}).get("S_PLDS_lag1_mae_max", -1)
            )
            == SIM_PLDS_LAG1_MAX
            and float(
                sim_gates.get("SIM-J4-FREEGEN", {}).get(
                    "S_PLDS_corr_rel_frob_max", -1
                )
            )
            == SIM_PLDS_CORR_FROB_MAX
        ),
        "gates_constants_ok": bool(
            tuple(proto.get("gates", {}).get("causal_check_origins", []))
            == CAUSAL_ORIGINS
            and "G-SIM" in proto.get("gates", {})
        ),
        "refs_count_ok": bool(len(proto.get("reference_artifacts", {})) == N_REFS),
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
    }
    info = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256_constant": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": recalc,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    _require(info["pass"], f"G-PROTO failed: {checks}")
    return proto, info


def verify_reference_artifacts(proto: dict) -> dict:
    refs = proto.get("reference_artifacts", {})
    _require(
        isinstance(refs, dict) and len(refs) == N_REFS,
        f"reference_artifacts must contain {N_REFS} entries",
    )
    checked = {}
    mismatches = []
    for rel in sorted(refs):
        expected = str(refs[rel])
        path = contract.ROOT / rel
        if not path.exists():
            mismatches.append(
                {"path": rel, "expected": expected, "actual": None, "exists": False}
            )
            continue
        actual = _sha_file(path)
        checked[rel] = actual
        if actual != expected:
            mismatches.append(
                {"path": rel, "expected": expected, "actual": actual, "exists": True}
            )
    out = {
        "n_checked": len(refs),
        "checked_sha256": checked,
        "mismatches": mismatches,
        "pass": bool(len(mismatches) == 0 and len(checked) == len(refs)),
    }
    _require(out["pass"], f"reference artifact SHA mismatch: {mismatches[:3]}")
    return out


def _refit(Yfit: np.ndarray, subset: tuple[int, ...] | list[int], seed: int):
    fit = m6_plds.fit_plds(
        np.asarray(Yfit[:, list(subset)], dtype=np.float64),
        K_LAT,
        DT,
        "poisson",
        dict(EMCFG),
        np.random.default_rng(int(seed)),
    )
    _require(fit is not None and "params" in fit, "fit_plds failed")
    return fit


def _fit_summary(fit) -> dict:
    params = fit["params"]
    finite = True
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        finite = finite and bool(
            np.isfinite(np.asarray(params[key], dtype=np.float64)).all()
        )
    rho = float(
        np.max(np.abs(np.linalg.eigvals(np.asarray(params["A"], dtype=np.float64))))
    )
    return {
        "em_iterations": int(fit["em_iterations"]),
        "converged": bool(fit["converged"]),
        "fit_loglik_laplace": float(fit["fit_loglik_laplace"]),
        "spectral_radius_A": rho,
        "params_finite": bool(finite),
    }


def _risk_summary(score: dict) -> dict:
    nll = np.asarray(score["nll"], dtype=np.float64)
    ent = np.asarray(score["ent"], dtype=np.float64)
    r1 = nll[:, :H1S, :].mean(axis=(0, 1))
    r2 = nll[:, :H2S, :].mean(axis=(0, 1))
    e1 = ent[:, :H1S, :].mean(axis=(0, 1))
    return {
        "risk1_per_probe": [float(x) for x in r1],
        "risk2_per_probe": [float(x) for x in r2],
        "entropy1_per_probe": [float(x) for x in e1],
        "risk1_mean": float(r1.mean()),
        "risk2_mean": float(r2.mean()),
        "entropy1_mean": float(e1.mean()),
        "nll_finite": bool(np.isfinite(nll).all()),
        "entropy_finite": bool(np.isfinite(ent).all()),
    }


def _score_subset(hist_full: np.ndarray, subset, fit) -> dict:
    return po.score_cell_e_real(
        hist_full,
        list(subset),
        fit,
        list(PROBES),
        list(ORIGINS),
        DT,
        HORIZON,
        N_GRID,
        MC_DRAWS,
    )


def _safe_chol(M: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    M = 0.5 * (M + M.T)
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(M)
        vals = np.maximum(vals, floor)
        P = (vecs * vals) @ vecs.T
        return np.linalg.cholesky(0.5 * (P + P.T))


def _corr_from_cov(M: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(M), 1e-12))
    return M / np.outer(d, d)


def _lag1_per_probe(x_prev: np.ndarray, x_next: np.ndarray) -> np.ndarray:
    m = x_prev.shape[1]
    out = np.zeros(m, dtype=np.float64)
    for j in range(m):
        a = x_prev[:, j]
        b = x_next[:, j]
        da = a - a.mean()
        db = b - b.mean()
        denom = math.sqrt(float(da @ da) * float(db @ db))
        out[j] = float(da @ db) / denom if denom > 1e-18 else 0.0
    return out


def joint_prediction_metrics(
    hist_full: np.ndarray,
    decoder: dict,
    params: dict,
    ms: np.ndarray,
    Ps: np.ndarray,
    seed: int,
) -> dict:
    """Joint PMF NLL gain, conditional covariance/correlation, synchrony, energy."""
    probes = list(PROBES)
    m = len(probes)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    C = np.asarray(decoder["W"], dtype=np.float64)
    b = np.asarray(decoder["a"], dtype=np.float64)
    k = A.shape[0]
    LQ = _safe_chol(Q)
    rng = np.random.default_rng(int(seed))
    perm_rng = np.random.default_rng(
        (int(seed) + ENERGY_PERM_SEED_OFFSET) % (2**31)
    )
    fit_counts = np.asarray(hist_full[:FIT_BINS, probes], dtype=np.float64)
    blocks = fit_counts.reshape(JOINT_N_FIT_BLOCKS, JOINT_ACT_BLOCK_BINS, m).sum(
        axis=1
    )
    thresholds = np.quantile(blocks, JOINT_ACT_Q, axis=0)
    emp_vectors = np.stack(
        [
            np.asarray(hist_full[int(r0) : int(r0) + JOINT_H, probes], dtype=np.float64)
            .sum(axis=0)
            for r0 in ORIGINS
        ],
        axis=0,
    )
    emp_bin = (emp_vectors >= thresholds[None, :]).astype(np.float64)
    mean_preds = np.zeros((len(ORIGINS), m), dtype=np.float64)
    cov_pred_sum = np.zeros((m, m), dtype=np.float64)
    energy_joint = []
    energy_ind = []
    nll_joint = 0.0
    nll_ind = 0.0
    brier = 0.0
    sync_pred_list = []
    sync_emp_list = []
    active_pred_list = []
    active_emp_list = []
    active_pred_probe_sum = np.zeros(m, dtype=np.float64)
    active_emp_probe_sum = np.zeros(m, dtype=np.float64)
    pair_denom = float(len(ORIGINS) * (m * (m - 1) // 2))
    for oi, r0 in enumerate(ORIGINS):
        r0 = int(r0)
        P0 = 0.5 * (
            np.asarray(Ps[r0 - 1], dtype=np.float64)
            + np.asarray(Ps[r0 - 1], dtype=np.float64).T
        )
        E, V = np.linalg.eigh(P0)
        LP = V * np.sqrt(np.maximum(E, 1e-12))
        z = np.asarray(ms[r0 - 1], dtype=np.float64)[None, :] + rng.standard_normal(
            (S_PRED_DRAWS, k)
        ) @ LP.T
        cum = np.zeros((S_PRED_DRAWS, m), dtype=np.float64)
        for _ in range(JOINT_H):
            z = z @ A.T + rng.standard_normal((S_PRED_DRAWS, k)) @ LQ.T
            eta = z @ C.T + b[None, :]
            mu = DT * np.exp(np.clip(eta, -30.0, 30.0))
            cum += rng.poisson(mu).astype(np.float64)
        mean_preds[oi] = cum.mean(axis=0)
        cov_pred_sum += np.cov(cum, rowvar=False, ddof=0)
        bin_draws = (cum >= thresholds[None, :]).astype(np.float64)
        p = bin_draws.mean(axis=0)
        q11 = (bin_draws.T @ bin_draws) / float(S_PRED_DRAWS)
        q10 = p[:, None] - q11
        q01 = p[None, :] - q11
        q00 = 1.0 - p[:, None] - p[None, :] + q11
        ai_vec = emp_bin[oi]
        for i in range(m):
            ai = float(ai_vec[i])
            for j in range(i + 1, m):
                aj = float(ai_vec[j])
                if ai > 0.5:
                    q_sel = q11[i, j] if aj > 0.5 else q10[i, j]
                    pi = p[i]
                else:
                    q_sel = q01[i, j] if aj > 0.5 else q00[i, j]
                    pi = 1.0 - p[i]
                pj = p[j] if aj > 0.5 else 1.0 - p[j]
                nll_joint += -math.log(max(float(q_sel), JOINT_PMF_FLOOR))
                nll_ind += -math.log(max(float(pi * pj), IND_PMF_FLOOR))
                brier += (float(q11[i, j]) - ai * aj) ** 2
                sync_pred_list.append(float(q11[i, j]))
                sync_emp_list.append(ai * aj)
        active_pred_list.append(float(p.mean()))
        active_emp_list.append(float(ai_vec.mean()))
        active_pred_probe_sum += p
        active_emp_probe_sum += ai_vec
        draws = cum[:S_ENERGY_DRAWS]
        y = emp_vectors[oi]
        es_joint = float(
            np.linalg.norm(draws - y[None, :], axis=1).mean()
            - 0.5 * pdist(draws, metric="euclidean").mean()
        )
        ind = np.empty_like(draws)
        for j in range(m):
            ind[:, j] = draws[perm_rng.permutation(S_ENERGY_DRAWS), j]
        es_ind = float(
            np.linalg.norm(ind - y[None, :], axis=1).mean()
            - 0.5 * pdist(ind, metric="euclidean").mean()
        )
        energy_joint.append(es_joint)
        energy_ind.append(es_ind)
    cov_pred = cov_pred_sum / float(len(ORIGINS))
    cov_emp_cond = np.cov(emp_vectors - mean_preds, rowvar=False, ddof=0)
    cov_emp_raw = np.cov(emp_vectors, rowvar=False, ddof=0)
    corr_pred = _corr_from_cov(cov_pred)
    corr_emp_cond = _corr_from_cov(cov_emp_cond)
    corr_emp_raw = _corr_from_cov(cov_emp_raw)
    cond_fro = float(np.linalg.norm(cov_emp_cond, ord="fro"))
    cond_corr_fro = float(np.linalg.norm(corr_emp_cond, ord="fro"))
    raw_fro = float(np.linalg.norm(cov_emp_raw, ord="fro"))
    raw_corr_fro = float(np.linalg.norm(corr_emp_raw, ord="fro"))
    _require(
        cond_fro > 0.0
        and cond_corr_fro > 0.0
        and raw_fro > 0.0
        and raw_corr_fro > 0.0,
        "degenerate empirical covariance",
    )
    off = ~np.eye(m, dtype=bool)
    joint_pmf_nll = nll_joint / pair_denom
    ind_pmf_nll = nll_ind / pair_denom
    sync_pred = float(np.mean(sync_pred_list))
    sync_emp = float(np.mean(sync_emp_list))
    active_pred = float(np.mean(active_pred_list))
    active_emp = float(np.mean(active_emp_list))
    metrics = {
        "cond_cov_rel_frob": float(
            np.linalg.norm(cov_pred - cov_emp_cond, ord="fro") / cond_fro
        ),
        "cond_corr_rel_frob": float(
            np.linalg.norm(corr_pred - corr_emp_cond, ord="fro") / cond_corr_fro
        ),
        "cond_trace_ratio": float(
            np.trace(cov_pred) / max(float(np.trace(cov_emp_cond)), 1e-12)
        ),
        "cond_offdiag_abs_mean_pred": float(np.abs(corr_pred[off]).mean()),
        "cond_offdiag_abs_mean_emp": float(np.abs(corr_emp_cond[off]).mean()),
        "raw_cov_rel_frob": float(
            np.linalg.norm(cov_pred - cov_emp_raw, ord="fro") / raw_fro
        ),
        "raw_corr_rel_frob": float(
            np.linalg.norm(corr_pred - corr_emp_raw, ord="fro") / raw_corr_fro
        ),
        "raw_trace_ratio": float(
            np.trace(cov_pred) / max(float(np.trace(cov_emp_raw)), 1e-12)
        ),
        "joint_pmf_nll": float(joint_pmf_nll),
        "ind_pmf_nll": float(ind_pmf_nll),
        "joint_pmf_dependency_gain": float(ind_pmf_nll - joint_pmf_nll),
        "joint_pmf_brier": float(brier / pair_denom),
        "sync_rate_pred": float(sync_pred),
        "sync_rate_emp": float(sync_emp),
        "sync_rate_rel_err": float(
            abs(sync_pred - sync_emp) / max(sync_emp, 1e-12)
        ),
        "active_rate_pred": float(active_pred),
        "active_rate_emp": float(active_emp),
        "active_rate_rel_err": float(
            abs(active_pred - active_emp) / max(active_emp, 1e-12)
        ),
        "energy_score_1s": float(np.mean(energy_joint)),
        "energy_score_ind_1s": float(np.mean(energy_ind)),
        "energy_dependence_skill": float(
            np.mean(energy_ind) - np.mean(energy_joint)
        ),
    }
    matrices = {
        "cov_pred": cov_pred,
        "cov_emp_cond": cov_emp_cond,
        "cov_emp_raw": cov_emp_raw,
        "corr_pred": corr_pred,
        "corr_emp_cond": corr_emp_cond,
        "corr_emp_raw": corr_emp_raw,
        "mean_preds": mean_preds,
        "emp_vectors": emp_vectors,
        "emp_bin": emp_bin,
        "thresholds": thresholds,
    }
    finite = bool(
        all(math.isfinite(float(v)) for v in metrics.values())
        and all(bool(np.isfinite(np.asarray(m, dtype=np.float64)).all()) for m in matrices.values())
    )
    _require(finite, "nonfinite joint metrics")
    return {
        "metrics": metrics,
        "thresholds": [float(x) for x in thresholds],
        "active_pred_per_probe": [
            float(x / len(ORIGINS)) for x in active_pred_probe_sum
        ],
        "active_emp_per_probe": [
            float(x / len(ORIGINS)) for x in active_emp_probe_sum
        ],
        "cov_pred": cov_pred.tolist(),
        "cov_emp_cond": cov_emp_cond.tolist(),
        "cov_emp_raw": cov_emp_raw.tolist(),
        "corr_pred": corr_pred.tolist(),
        "corr_emp_cond": corr_emp_cond.tolist(),
        "corr_emp_raw": corr_emp_raw.tolist(),
        "finite": finite,
    }


def free_generation_metrics(
    Yev: np.ndarray, decoder: dict, params: dict, seed: int
) -> dict:
    """Stationary free generation of 12 probe count paths (280 bins x 128 paths)."""
    probes = list(PROBES)
    m = len(probes)
    A = np.asarray(params["A"], dtype=np.float64)
    Q = m6_plds._sym_floor(params["Q"], 1e-12)
    C = np.asarray(decoder["W"], dtype=np.float64)
    b = np.asarray(decoder["a"], dtype=np.float64)
    Pstat = solve_discrete_lyapunov(A, Q)
    Pstat = m6_plds._sym_floor(0.5 * (Pstat + Pstat.T), 1e-12)
    gen_params = {
        "A": A,
        "Q": Q,
        "mu0": np.zeros(A.shape[0], dtype=np.float64),
        "V0": Pstat,
        "C": C,
        "b": b,
    }
    rng = np.random.default_rng(int(seed))
    gen = np.empty((FREEGEN_PATHS, FREEGEN_LEN, m), dtype=np.int64)
    for r in range(FREEGEN_PATHS):
        Y, _ = m6_plds._simulate_counts(
            gen_params, FREEGEN_LEN, DT, rng, arm="poisson"
        )
        gen[r] = Y
    emp = np.asarray(Yev[:, probes], dtype=np.float64)
    gen_f = gen.astype(np.float64)
    gen_mean = gen_f.mean(axis=(0, 1))
    emp_mean = emp.mean(axis=0)
    gen_var = gen_f.var(axis=(0, 1))
    emp_var = emp.var(axis=0)
    gen_fano = gen_var / np.maximum(gen_mean, 1e-12)
    emp_fano = emp_var / np.maximum(emp_mean, 1e-12)
    gen_lag1 = _lag1_per_probe(
        gen_f[:, :-1, :].reshape(-1, m), gen_f[:, 1:, :].reshape(-1, m)
    )
    emp_lag1 = _lag1_per_probe(emp[:-1], emp[1:])
    gen_flat = gen_f.reshape(-1, m)
    emp_flat = emp.reshape(-1, m)
    corr_gen = np.corrcoef(gen_flat, rowvar=False)
    corr_emp = np.corrcoef(emp_flat, rowvar=False)
    corr_norm = float(np.linalg.norm(corr_emp, ord="fro"))
    _require(corr_norm > 0.0, "degenerate empirical correlation")
    metrics = {
        "freegen_mean_rel_mae": float(
            np.mean(np.abs(gen_mean - emp_mean) / np.maximum(emp_mean, 1e-12))
        ),
        "freegen_fano_mae": float(np.mean(np.abs(gen_fano - emp_fano))),
        "freegen_fano_rel_mae": float(
            np.mean(np.abs(gen_fano - emp_fano) / np.maximum(emp_fano, 1e-12))
        ),
        "freegen_lag1_mae": float(np.mean(np.abs(gen_lag1 - emp_lag1))),
        "freegen_corr_rel_frob": float(
            np.linalg.norm(corr_gen - corr_emp, ord="fro") / corr_norm
        ),
    }
    arrays = {
        "gen_mean": gen_mean,
        "emp_mean": emp_mean,
        "gen_fano": gen_fano,
        "emp_fano": emp_fano,
        "gen_lag1": gen_lag1,
        "emp_lag1": emp_lag1,
        "corr_gen": corr_gen,
        "corr_emp": corr_emp,
    }
    finite = bool(
        all(math.isfinite(float(v)) for v in metrics.values())
        and all(bool(np.isfinite(np.asarray(a, dtype=np.float64)).all()) for a in arrays.values())
    )
    _require(finite, "nonfinite freegen metrics")
    return {
        "metrics": metrics,
        "gen_mean": [float(x) for x in gen_mean],
        "emp_mean": [float(x) for x in emp_mean],
        "gen_fano": [float(x) for x in gen_fano],
        "emp_fano": [float(x) for x in emp_fano],
        "gen_lag1": [float(x) for x in gen_lag1],
        "emp_lag1": [float(x) for x in emp_lag1],
        "corr_gen": corr_gen.tolist(),
        "corr_emp": corr_emp.tolist(),
        "finite": finite,
    }


def _sim_generate(truth: str, seed: int) -> np.ndarray:
    """Frozen parameterized simulation generators for 40 units x 720 bins."""
    seed = int(seed)
    rng = np.random.default_rng(seed)
    if truth == "S_PLDS":
        A = np.eye(K_LAT) * 0.95 + rng.standard_normal((K_LAT, K_LAT)) * 0.03
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        A = A * (0.95 / rho)
        Q = np.eye(K_LAT) * 0.025
        C = rng.standard_normal((SIM_N_UNITS, K_LAT)) * 0.45
        rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), SIM_N_UNITS))
        params = {
            "A": A,
            "Q": Q,
            "C": C,
            "b": np.log(rates),
            "mu0": np.zeros(K_LAT, dtype=np.float64),
            "V0": np.eye(K_LAT) * 0.05,
        }
        Y, _ = v3.simulate_plds(params, TOTAL_BINS, DT, seed + 7)
        return np.asarray(Y, dtype=np.int64)
    if truth == "S_IND":
        rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), SIM_N_UNITS))
        phi = 0.9
        sigma = 0.3
        sd = sigma / math.sqrt(1.0 - phi * phi)
        x = np.empty((TOTAL_BINS, SIM_N_UNITS), dtype=np.float64)
        x[0] = rng.normal(0.0, sd, SIM_N_UNITS)
        eps = rng.normal(0.0, sigma, (TOTAL_BINS - 1, SIM_N_UNITS))
        for t in range(TOTAL_BINS - 1):
            x[t + 1] = phi * x[t] + eps[t]
        lam = 0.25 * np.exp(x + np.log(rates)[None, :] - 0.5 * sd * sd)
        Y = rng.poisson(np.maximum(lam, 1e-12)).astype(np.int64)
        return Y
    if truth == "S_GLM":
        W = np.zeros((SIM_N_UNITS, LAGS), dtype=np.float64)
        for i in range(SIM_N_UNITS):
            n_terms = int(rng.integers(1, 4))
            for _ in range(n_terms):
                lag = int(rng.integers(0, LAGS))
                mag = float(rng.uniform(0.1, 0.5))
                sign = -1.0 if rng.random() < 0.7 else 1.0
                W[i, lag] += mag * sign
            pos = float(W[i][W[i] > 0.0].sum())
            if pos > 0.6:
                W[i][W[i] > 0.0] *= 0.6 / pos
        rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), SIM_N_UNITS))
        a = np.log(rates) - np.log(0.25)
        Y = np.zeros((TOTAL_BINS, SIM_N_UNITS), dtype=np.int64)
        Xh = np.zeros((SIM_N_UNITS, LAGS), dtype=np.float64)
        for t in range(TOTAL_BINS):
            eta = a + np.einsum("nl,nl->n", np.log1p(Xh), W)
            mu = 0.25 * np.exp(np.clip(eta, -30.0, 30.0))
            Y[t] = rng.poisson(mu)
            Xh[:, 1:] = Xh[:, :-1]
            Xh[:, 0] = Y[t]
        return Y
    raise ValueError(f"unknown simulation truth: {truth}")


def load_animal_counts(proto: dict, animal: str) -> dict:
    """Load exact M3 sidecars + whitelisted event ranges for the first phase window."""
    refs = proto["reference_artifacts"]
    split = contract.pinned_json({"path": M3_SPLIT, "sha256": refs[M3_SPLIT]})
    results = contract.pinned_json({"path": M3_RESULTS, "sha256": refs[M3_RESULTS]})
    m3cfg = contract.pinned_json({"path": M3_PROTOCOL, "sha256": refs[M3_PROTOCOL]})
    _require(split.get("subjects") == list(ANIMALS), "M3 split subjects mismatch")
    _require(split.get("admission_complete") is True, "M3 split incomplete")
    _require(split.get("event_rows_opened") == 0, "M3 split opened event rows")
    _require(
        [a["subject"] for a in results["animals"]] == list(ANIMALS),
        "M3 results subjects mismatch",
    )
    _require(not (set(ANIMALS) & set(PANEL_7)), "cohort overlaps 7-panel")
    row = next((r for r in split["screened"] if r["subject"] == animal), None)
    _require(row is not None, f"M3 split row missing: {animal}")
    mrow = next((a for a in results["animals"] if a["subject"] == animal), None)
    _require(mrow is not None, f"M3 results row missing: {animal}")
    target, meta = row["selected"], row["footer"]
    _require(
        row["disposition"] == "eligible" and target.get("eligible") is True,
        "M3 row not eligible",
    )
    _require(mrow.get("engineering_pass") is True, "M3 mouse engineering_pass is false")
    windows_all = [[int(w[0]), int(w[1])] for w in target["windows_s_half_open"]]
    _require(len(windows_all) == 3, "M3 expected 3 phase windows")
    _require(windows_all[0] == WINDOWS[animal], f"window mismatch for {animal}")
    _require(
        int(target["projected_bytes"])
        == int(proto["animals"][animal]["projected_bytes"]),
        "projected bytes mismatch",
    )
    _require(
        int(len(target["planned_ranges"]))
        == int(proto["animals"][animal]["n_planned_ranges"]),
        "planned ranges mismatch",
    )
    proto_panel = proto["animals"][animal]["panel"]
    proto_support = proto["animals"][animal]["fit_support"]
    _require(
        mrow["panel"] == proto_panel, "M3 results panel differs from frozen protocol"
    )
    _require(
        mrow["fit_support"] == proto_support,
        "M3 results fit_support differs from frozen protocol",
    )

    base, exposure = m3.materials(m3cfg)
    _require(split.get("excluded_identities") == exposure, "M3 exposure ledger mismatch")
    metadata = m3.metadata_receipts(split)
    old, allowed = m3.range_plan(row, m3cfg, base["sources"]["bucket"], metadata)
    _require(
        len(allowed) == int(proto["animals"][animal]["n_allowed_requests"]),
        "allowed request count mismatch",
    )
    _require(
        M3_CACHE.is_dir() and not M3_CACHE.is_symlink(),
        "M3 sidecar cache missing or symlink",
    )
    _require(not EVENT_CACHE.is_symlink(), "event cache must not be a symlink")
    EVENT_CACHE.mkdir(mode=0o700, exist_ok=True)
    offline = src.PublicSources(
        M3_CACHE,
        base["sources"]["bucket"],
        {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1},
    )
    client = m3.IBLClient(
        EVENT_CACHE,
        base,
        m3cfg["transport"],
        len(allowed),
        int(target["projected_bytes"]),
        allowed=allowed,
    )
    files = replay._sidecar_files(row, offline)
    bpod = replay._clock_recheck(row, m3cfg, base, files)
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    asset = src.Asset(**row["asset"])
    gate = base["clock_gate"]
    caps, enroll = m3cfg["transport"], m3cfg["enrollment"]
    followup = {
        "row_groups_per_window": target["row_groups_per_window"],
        "sorted_projected_bytes": target["projected_bytes"],
        "max_sorted_projected_bytes": caps["max_projected_bytes_per_target"],
    }
    policy = {
        "max_sorted_range_bytes": caps["max_sort_logical_object_bytes"],
        "max_footer_bytes": caps["max_footer_bytes"],
    }
    with TemporaryFile(dir=EVENT_CACHE) as spool:
        view = ranges.SpikeProjection(
            client, asset, spool, policy, meta["sha256"], meta["upper_bytes"]
        )
        m3.require(
            [r["purpose"] for r in client.ledger] == list(m3.META)
            and all(r == old[r["purpose"]] for r in client.ledger),
            "Versioned Parquet metadata changed from screening",
        )
        groups = temporal._plan_groups(view, windows_all, followup)
        expected = replay._check_ranges(view, meta, groups, target, caps, asset)
        replay._fetch_ranges(view, client, expected, asset)
        m3.require(
            client.bytes_received == target["projected_bytes"]
            and len(client.ledger) == len(allowed),
            "Signal transport did not reconcile with exact projected bytes",
        )
        loaded = replay._load_events(view, groups)
    phases = []
    for window, g in zip(windows_all, groups, strict=True):
        t, _, c, ap = replay._clip_phase(
            loaded, g, window, gate, fs, knots, row["ap_anchor_span_s"]
        )
        phases.append({"span": window, "times": t, "clusters": c, "ap": ap})
    panel_replay, support_replay = replay.fit_panel(
        phases[0]["clusters"],
        row["qualified_units"],
        enroll["regions"],
        enroll["units_per_region"],
        enroll["fit_min_spikes_per_unit"],
    )
    _require(
        panel_replay == proto_panel, "replayed panel differs from frozen protocol"
    )
    _require(
        support_replay == proto_support,
        "replayed fit_support differs from frozen protocol",
    )
    _require(
        panel_replay == mrow["panel"]
        and support_replay == mrow["fit_support"],
        "replayed panel/support differs from M3 results",
    )
    flat_panel = [int(u) for u in panel_replay[0]] + [
        int(u) for u in panel_replay[1]
    ]
    _require(
        len(flat_panel) == 40 and len(set(flat_panel)) == 40,
        "panel must contain 40 unique units",
    )
    bins = assay.bin_panel(
        phases[0]["times"],
        phases[0]["clusters"],
        flat_panel,
        phases[0]["span"],
    )
    quarter = np.asarray(bins.quarter, dtype=np.int64)
    coarse = np.asarray(bins.coarse, dtype=np.int64)
    _require(
        quarter.shape == (TOTAL_BINS, 40), f"quarter shape mismatch: {quarter.shape}"
    )
    _require(
        coarse.shape == (180, 40), f"coarse shape mismatch: {coarse.shape}"
    )
    recon = np.abs(quarter.reshape(180, 4, 40).sum(axis=1) - coarse)
    coarse_ok = bool(int(recon.max()) == 0)
    _require(coarse_ok, "250ms -> 1000ms conservation failed")
    region_sums = []
    for ri, reg in enumerate(("Isocortex", "TH")):
        fs_reg = support_replay[reg]
        block = quarter[:, ri * 20 : (ri + 1) * 20]
        qsum = [int(x) for x in block.sum(axis=0)]
        _require(
            qsum == [int(x) for x in fs_reg["selected_fit_events"]],
            f"selected per-unit counts differ: {animal} {reg}",
        )
        _require(
            int(block.sum()) == int(fs_reg["fit_events"]),
            f"region fit_events differ: {animal} {reg}",
        )
        region_sums.append(
            {
                "region": reg,
                "total_counts": int(block.sum()),
                "fit_events": int(fs_reg["fit_events"]),
            }
        )
    transport = {
        "GETs": int(client.request_count),
        "bytes": int(client.bytes_received),
        "offline_GETs": int(offline.request_count),
        "n_ledger": int(len(client.ledger)),
        "n_allowed": int(len(allowed)),
        "n_opens": int(len(client.opens)),
        "ledger": client.ledger,
    }
    transport_ok = bool(
        transport["GETs"] <= int(proto["animals"][animal]["n_allowed_requests"])
        and transport["bytes"] == int(target["projected_bytes"])
        and transport["offline_GETs"] == 0
        and transport["n_ledger"] == len(allowed)
    )
    _require(transport_ok, "transport budget/ledger reconciliation failed")
    gdata_checks = {
        "m3_pins_ok": True,
        "engineering_pass": bool(mrow.get("engineering_pass") is True),
        "cohort_subject_order_ok": split.get("subjects") == list(ANIMALS),
        "disjoint_7_panel": not (set(ANIMALS) & set(PANEL_7)),
        "windows_match": windows_all[0] == WINDOWS[animal],
        "sidecar_offline_ok": bool(
            transport["offline_GETs"] == 0
            and bpod is not None
            and all(
                str(k) in files
                for k in ("ap_meta", "sync", "trial", "bpod", "wheel_t", "wheel_x")
            )
        ),
        "transport_reconciled": transport_ok,
        "panel_matches_protocol": panel_replay == proto_panel,
        "fit_support_matches_protocol": support_replay == proto_support,
        "panel_matches_m3_results": panel_replay == mrow["panel"],
        "fit_support_matches_m3_results": support_replay == mrow["fit_support"],
        "quarter_shape_ok": quarter.shape == (TOTAL_BINS, 40),
        "coarse_conservation_ok": coarse_ok,
        "counts_conserved": bool(
            all(r["total_counts"] == r["fit_events"] for r in region_sums)
        ),
    }
    y_sha = _sha_bytes(np.ascontiguousarray(quarter.astype("<i8")).tobytes())
    return {
        "Y": quarter,
        "panel": panel_replay,
        "support": support_replay,
        "source": {
            "subject": animal,
            "eid": row["eid"],
            "pid": row["pid"],
            "lab": row["lab"],
            "window_s_half_open": windows_all[0],
            "all_m3_windows_s_half_open": windows_all,
            "projected_bytes": int(target["projected_bytes"]),
            "n_planned_ranges": int(len(target["planned_ranges"])),
            "panel": panel_replay,
            "probe_indices": list(PROBES),
            "pool_indices": list(POOL),
            "counts_sha256": y_sha,
            "counts_shape": [int(TOTAL_BINS), int(40)],
            "region_event_totals": region_sums,
            "bpod": bpod,
        },
        "transport": transport,
        "gdata_checks": gdata_checks,
    }


def _sim_cell_path(truth: str, seed: int) -> str:
    return f"{SIM_CELL_DIR}/sim_{truth}_s{int(seed)}.json"


def run_sim_cell(truth: str, seed: int) -> dict:
    _require(truth in SIM_TRUTHS, f"unknown sim truth: {truth}")
    _require(int(seed) in SIM_SEEDS, f"unknown sim seed: {seed}")
    seed = int(seed)
    t_all = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    Y = _sim_generate(truth, seed)
    hist_full = Y.astype(np.float64)
    Yfit = hist_full[:FIT_BINS]
    Yev = hist_full[FIT_BINS:]
    t0 = time.time()
    fit_seed = int(seed) + 13
    fit = _refit(Yfit, POOL, fit_seed)
    sc = _score_subset(Y, POOL, fit)
    fit_summary = _fit_summary(fit)
    risk = _risk_summary(sc)
    fit_seconds = time.time() - t0
    decoder_arr = {
        "a": np.asarray(sc["decoder"]["a"], dtype=np.float64),
        "W": np.asarray(sc["decoder"]["W"], dtype=np.float64),
    }
    params = fit["params"]
    t0 = time.time()
    joint = joint_prediction_metrics(
        hist_full,
        decoder_arr,
        params,
        np.asarray(sc["ms"], dtype=np.float64),
        np.asarray(sc["Ps"], dtype=np.float64),
        31337,
    )
    t_joint = time.time() - t0
    t0 = time.time()
    freegen = free_generation_metrics(
        Yev, decoder_arr, params, _seed_stream("simgen", truth, seed)
    )
    t_gen = time.time() - t0
    max_rho = float(fit_summary["spectral_radius_A"])
    finite = bool(
        risk["nll_finite"]
        and risk["entropy_finite"]
        and joint["finite"]
        and freegen["finite"]
        and fit_summary["params_finite"]
        and math.isfinite(max_rho)
        and math.isfinite(float(fit_summary["fit_loglik_laplace"]))
    )
    spectral_ok = bool(max_rho <= EMCFG["spectral_cap"] + SPECTRAL_TOL)
    gates = {"G-SIM-FIN": bool(finite and spectral_ok)}
    cell = {
        "schema": SIM_CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "truth": truth,
        "seed": seed,
        "n_units": SIM_N_UNITS,
        "total_bins": TOTAL_BINS,
        "fit": {
            "seed": int(fit_seed),
            **fit_summary,
            "fit_seconds": float(fit_seconds),
        },
        "risk": risk,
        "joint_prediction": joint,
        "free_generation": freegen,
        "gates": gates,
        "gate_details": {
            "all_scalars_finite": finite,
            "max_spectral_radius_A": max_rho,
            "spectral_cap": EMCFG["spectral_cap"],
            "spectral_tol": SPECTRAL_TOL,
            "spectral_ok": spectral_ok,
        },
        "seconds": {
            "fit_and_score": float(fit_seconds),
            "joint": float(t_joint),
            "free_generation": float(t_gen),
            "total": float(time.time() - t_all),
        },
    }
    out_path = contract.ROOT / _sim_cell_path(truth, seed)
    _write_json(out_path, cell)
    print(
        json.dumps(
            {
                "truth": truth,
                "seed": seed,
                "sim_cell_path": _sim_cell_path(truth, seed),
                "joint_pmf_dependency_gain": joint["metrics"][
                    "joint_pmf_dependency_gain"
                ],
                "cond_cov_rel_frob": joint["metrics"]["cond_cov_rel_frob"],
                "sync_rate_rel_err": joint["metrics"]["sync_rate_rel_err"],
                "active_rate_rel_err": joint["metrics"]["active_rate_rel_err"],
                "freegen_metrics": freegen["metrics"],
                "fit": fit_summary,
                "gates": gates,
                "seconds": cell["seconds"]["total"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(all(gates.values()), f"sim cell gates failed: {truth} {seed} {gates}")
    return cell


def _load_sim_cells() -> dict[tuple[str, int], dict]:
    proto, _ = load_protocol()
    cells = {}
    for truth in SIM_TRUTHS:
        for seed in SIM_SEEDS:
            rel = _sim_cell_path(truth, seed)
            path = contract.ROOT / rel
            _require(path.is_file(), f"sim cell missing: {rel}")
            cell = json.loads(path.read_text(encoding="utf-8"))
            _require(cell.get("schema") == SIM_CELL_SCHEMA, f"sim cell schema mismatch: {rel}")
            _require(cell.get("truth") == truth, f"sim cell truth mismatch: {rel}")
            _require(int(cell.get("seed", -1)) == int(seed), f"sim cell seed mismatch: {rel}")
            _require(
                cell.get("protocol_sha256") == PROTOCOL_SHA256,
                f"sim cell protocol SHA mismatch: {rel}",
            )
            _require(
                cell.get("scored") is False and cell.get("promotion") == "none",
                f"sim cell flags mismatch: {rel}",
            )
            _require(
                bool(cell.get("gates", {}).get("G-SIM-FIN")) is True,
                f"sim cell finite gate failed: {rel}",
            )
            cells[(truth, int(seed))] = cell
    return cells


def _sim_compact_cell(cell: dict) -> dict:
    jm = {k: float(v) for k, v in cell["joint_prediction"]["metrics"].items()}
    fm = {k: float(v) for k, v in cell["free_generation"]["metrics"].items()}
    fm_all = dict(fm)
    return {
        "truth": cell["truth"],
        "seed": int(cell["seed"]),
        "fit": {
            "seed": int(cell["fit"]["seed"]),
            "em_iterations": int(cell["fit"]["em_iterations"]),
            "converged": bool(cell["fit"]["converged"]),
            "fit_loglik_laplace": float(cell["fit"]["fit_loglik_laplace"]),
            "spectral_radius_A": float(cell["fit"]["spectral_radius_A"]),
            "params_finite": bool(cell["fit"]["params_finite"]),
        },
        "joint_metrics": jm,
        "freegen_metrics": fm_all,
        "gates": {k: bool(v) for k, v in cell["gates"].items()},
    }


def _sim_gate_checks(sim_cells: dict[tuple[str, int], dict]) -> dict:
    complete = bool(len(sim_cells) == len(SIM_TRUTHS) * len(SIM_SEEDS))

    def vals(truth: str, section: str, key: str) -> list[float]:
        out = []
        for seed in SIM_SEEDS:
            cell = sim_cells[(truth, int(seed))]
            if section == "joint":
                out.append(float(cell["joint_prediction"]["metrics"][key]))
            elif section == "freegen":
                out.append(float(cell["free_generation"]["metrics"][key]))
            else:
                raise ValueError(section)
        return out

    gains = {t: vals(t, "joint", "joint_pmf_dependency_gain") for t in SIM_TRUTHS}
    gain_means = {t: float(np.mean(v)) for t, v in gains.items()}
    n_pos = {t: int(sum(1 for x in v if x > 0.0)) for t, v in gains.items()}
    j1_ok = bool(
        n_pos["S_PLDS"] >= 3
        and gain_means["S_PLDS"] > SIM_PLDS_GAIN_MEAN_MIN
        and n_pos["S_IND"] <= SIM_NULL_GAIN_POS_MAX
        and n_pos["S_GLM"] <= SIM_NULL_GAIN_POS_MAX
        and gain_means["S_IND"] < gain_means["S_PLDS"] - SIM_NULL_GAIN_MARGIN
        and gain_means["S_GLM"] < gain_means["S_PLDS"] - SIM_NULL_GAIN_MARGIN
    )
    cond = {t: vals(t, "joint", "cond_cov_rel_frob") for t in SIM_TRUTHS}
    cond_means = {t: float(np.mean(v)) for t, v in cond.items()}
    j2_ok = bool(
        all(x <= SIM_PLDS_COND_COV_MAX for x in cond["S_PLDS"])
        and cond_means["S_PLDS"] + SIM_COND_COV_MEAN_MARGIN < cond_means["S_IND"]
        and cond_means["S_PLDS"] + SIM_COND_COV_MEAN_MARGIN < cond_means["S_GLM"]
    )
    sync_errs = vals("S_PLDS", "joint", "sync_rate_rel_err")
    active_errs = vals("S_PLDS", "joint", "active_rate_rel_err")
    j3_ok = bool(
        all(x <= SIM_PLDS_SYNC_MAX for x in sync_errs)
        and all(x <= SIM_PLDS_ACTIVE_MAX for x in active_errs)
    )
    fmean = vals("S_PLDS", "freegen", "freegen_mean_rel_mae")
    ffano = vals("S_PLDS", "freegen", "freegen_fano_rel_mae")
    flag1 = vals("S_PLDS", "freegen", "freegen_lag1_mae")
    fcorr = vals("S_PLDS", "freegen", "freegen_corr_rel_frob")
    j4_ok = bool(
        all(x <= SIM_PLDS_MEAN_REL_MAX for x in fmean)
        and all(x <= SIM_PLDS_FANO_REL_MAX for x in ffano)
        and all(x <= SIM_PLDS_LAG1_MAX for x in flag1)
        and all(x <= SIM_PLDS_CORR_FROB_MAX for x in fcorr)
    )
    return {
        "SIM-COMPLETE": {
            "pass": complete,
            "n_cells": int(len(sim_cells)),
        },
        "SIM-J1-GAIN": {
            "pass": j1_ok,
            "n_positive": n_pos,
            "means": gain_means,
            "S_PLDS_mean_min": SIM_PLDS_GAIN_MEAN_MIN,
            "null_positive_max": SIM_NULL_GAIN_POS_MAX,
            "null_mean_margin": SIM_NULL_GAIN_MARGIN,
        },
        "SIM-J2-COV": {
            "pass": j2_ok,
            "values": cond,
            "means": cond_means,
            "S_PLDS_max": SIM_PLDS_COND_COV_MAX,
            "S_PLDS_mean_margin_vs_null": SIM_COND_COV_MEAN_MARGIN,
        },
        "SIM-J3-RATES": {
            "pass": j3_ok,
            "sync_rate_rel_err": sync_errs,
            "active_rate_rel_err": active_errs,
            "sync_max": SIM_PLDS_SYNC_MAX,
            "active_max": SIM_PLDS_ACTIVE_MAX,
        },
        "SIM-J4-FREEGEN": {
            "pass": j4_ok,
            "freegen_mean_rel_mae": fmean,
            "freegen_fano_rel_mae": ffano,
            "freegen_lag1_mae": flag1,
            "freegen_corr_rel_frob": fcorr,
            "maxima": {
                "freegen_mean_rel_mae": SIM_PLDS_MEAN_REL_MAX,
                "freegen_fano_rel_mae": SIM_PLDS_FANO_REL_MAX,
                "freegen_lag1_mae": SIM_PLDS_LAG1_MAX,
                "freegen_corr_rel_frob": SIM_PLDS_CORR_FROB_MAX,
            },
        },
    }


def run_sim_aggregate() -> dict:
    t0 = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    sim_cells = _load_sim_cells()
    checks = _sim_gate_checks(sim_cells)
    sim_gate_pass = bool(all(bool(v["pass"]) for v in checks.values()))
    compact_cells = {}
    by_truth: dict[str, dict] = {}
    for truth in SIM_TRUTHS:
        by_truth[truth] = {}
        for seed in SIM_SEEDS:
            cell = sim_cells[(truth, int(seed))]
            key = f"{truth}_s{int(seed)}"
            compact_cells[key] = {
                "path": _sim_cell_path(truth, seed),
                "sha256": _sha_file(contract.ROOT / _sim_cell_path(truth, seed)),
                **_sim_compact_cell(cell),
            }
        joint_keys = list(compact_cells[f"{truth}_s{SIM_SEEDS[0]}"]["joint_metrics"])
        freegen_keys = list(
            compact_cells[f"{truth}_s{SIM_SEEDS[0]}"]["freegen_metrics"]
        )
        by_truth[truth]["joint_metrics"] = {
            k: _stat_summary(
                [
                    float(sim_cells[(truth, int(s))]["joint_prediction"]["metrics"][k])
                    for s in SIM_SEEDS
                ]
            )
            for k in joint_keys
        }
        by_truth[truth]["freegen_metrics"] = {
            k: _stat_summary(
                [
                    float(sim_cells[(truth, int(s))]["free_generation"]["metrics"][k])
                    for s in SIM_SEEDS
                ]
            )
            for k in freegen_keys
        }
        by_truth[truth]["fit"] = {
            "spectral_radius_A": _stat_summary(
                [
                    float(sim_cells[(truth, int(s))]["fit"]["spectral_radius_A"])
                    for s in SIM_SEEDS
                ]
            ),
            "em_iterations": [
                int(sim_cells[(truth, int(s))]["fit"]["em_iterations"])
                for s in SIM_SEEDS
            ],
            "converged": [
                bool(sim_cells[(truth, int(s))]["fit"]["converged"])
                for s in SIM_SEEDS
            ],
        }
    score = {
        "schema": SIM_SCORE_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "reference_artifacts": {
            "n_checked": int(art["n_checked"]),
            "pass": bool(art["pass"]),
            "mismatches": art["mismatches"],
            "checked_sha256": art["checked_sha256"],
        },
        "simulation_spec": {
            "truths": list(SIM_TRUTHS),
            "seeds": list(SIM_SEEDS),
            "n_units": SIM_N_UNITS,
            "total_bins": TOTAL_BINS,
            "dt": DT,
            "S_pred_draws": S_PRED_DRAWS,
            "freegen_paths": FREEGEN_PATHS,
            "freegen_len_bins": FREEGEN_LEN,
            "joint_activation_quantile": JOINT_ACT_Q,
            "joint_horizon_bins": JOINT_H,
        },
        "cells": compact_cells,
        "by_truth": by_truth,
        "gates": checks,
        "sim_gate_pass": sim_gate_pass,
        "aggregate_seconds": float(time.time() - t0),
    }
    path = contract.ROOT / SIM_SCORE_PATH
    _write_json(path, score)
    print(
        json.dumps(
            {
                "sim_score_path": SIM_SCORE_PATH,
                "sim_gate_pass": sim_gate_pass,
                "gates": {k: bool(v["pass"]) for k, v in checks.items()},
                "gain_means": checks["SIM-J1-GAIN"]["means"],
                "gain_n_positive": checks["SIM-J1-GAIN"]["n_positive"],
                "cond_cov_means": checks["SIM-J2-COV"]["means"],
                "aggregate_seconds": score["aggregate_seconds"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(sim_gate_pass, f"simulation calibration gates failed: {checks}")
    return score


def _load_sim_score_for_real() -> dict:
    path = contract.ROOT / SIM_SCORE_PATH
    _require(path.is_file(), f"sim score missing: {SIM_SCORE_PATH}")
    score = json.loads(path.read_text(encoding="utf-8"))
    _require(score.get("schema") == SIM_SCORE_SCHEMA, "sim score schema mismatch")
    _require(
        score.get("protocol_sha256") == PROTOCOL_SHA256,
        "sim score protocol SHA mismatch",
    )
    _require(
        score.get("protocol_recalculated_sha256") == PROTOCOL_SHA256,
        "sim score protocol recalculated SHA mismatch",
    )
    _require(
        score.get("scored") is False and score.get("promotion") == "none",
        "sim score flags mismatch",
    )
    _require(
        score.get("sim_gate_pass") is True,
        "sim_gate_pass is not true; real animal cells are gated on simulation calibration",
    )
    gates = score.get("gates", {})
    _require(
        isinstance(gates, dict)
        and bool(gates)
        and all(bool(v.get("pass", False)) for v in gates.values()),
        "sim score gates not all pass",
    )
    out = dict(score)
    out["_sha256"] = _sha_file(path)
    return out


def run_animal_cell(animal: str) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    t_all = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    sim = _load_sim_score_for_real()
    loaded = load_animal_counts(proto, animal)
    Y = loaded["Y"]
    hist_full = Y.astype(np.float64)
    Yfit = hist_full[:FIT_BINS]
    Yev = hist_full[FIT_BINS:]

    t0 = time.time()
    full_seed = _seed_stream("fit", "full", animal)
    full_fit = _refit(Yfit, POOL, full_seed)
    full_score = _score_subset(Y, POOL, full_fit)
    full_fit_summary = _fit_summary(full_fit)
    full_risk = _risk_summary(full_score)
    full_seconds = time.time() - t0
    full_params = full_fit["params"]
    decoder_arr = {
        "a": np.asarray(full_score["decoder"]["a"], dtype=np.float64),
        "W": np.asarray(full_score["decoder"]["W"], dtype=np.float64),
    }

    t0 = time.time()
    joint = joint_prediction_metrics(
        hist_full,
        decoder_arr,
        full_params,
        np.asarray(full_score["ms"], dtype=np.float64),
        np.asarray(full_score["Ps"], dtype=np.float64),
        _seed_stream("joint", animal),
    )
    t_joint = time.time() - t0
    t0 = time.time()
    freegen = free_generation_metrics(
        Yev, decoder_arr, full_params, _seed_stream("gen", animal)
    )
    t_gen = time.time() - t0

    t0 = time.time()
    causal_worst = po.causality_check(
        Y,
        list(POOL),
        full_fit,
        list(PROBES),
        list(CAUSAL_ORIGINS),
        DT,
        HORIZON,
        N_GRID,
        MC_DRAWS,
    )
    causal_pass = bool(causal_worst == 0.0)
    t_causal = time.time() - t0

    Yperm = Yfit.copy()
    perm_rng = np.random.default_rng(991)
    for j in PROBES:
        Yperm[:, j] = perm_rng.permutation(Yfit[:, j])
    perm_fit = _refit(Yperm, POOL, full_seed)
    nlb_maxdiff = 0.0
    for key in ("A", "Q", "C", "b", "mu0", "V0"):
        nlb_maxdiff = max(
            nlb_maxdiff,
            float(
                np.abs(
                    np.asarray(full_fit["params"][key], dtype=np.float64)
                    - np.asarray(perm_fit["params"][key], dtype=np.float64)
                ).max()
            ),
        )
    nlb_pass = bool(nlb_maxdiff == 0.0)

    fin_finite = bool(
        full_risk["nll_finite"]
        and full_risk["entropy_finite"]
        and joint["finite"]
        and freegen["finite"]
        and full_fit_summary["params_finite"]
    )
    max_rho = float(full_fit_summary["spectral_radius_A"])
    fin_spectral = bool(max_rho <= EMCFG["spectral_cap"] + SPECTRAL_TOL)
    g_fin_pass = bool(fin_finite and fin_spectral)
    gdata_pass = bool(all(loaded["gdata_checks"].values()))
    gates = {
        "G-PROTO": bool(proto_info["pass"] and art["pass"]),
        "G-DATA": gdata_pass,
        "G-FIN": g_fin_pass,
        "G-CAUSAL": causal_pass,
        "G-NLB": nlb_pass,
        "G-SIM": bool(sim["sim_gate_pass"] is True),
    }
    cell = {
        "schema": CELL_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "animal": animal,
        "scored": False,
        "promotion": "none",
        "source": loaded["source"],
        "transport": loaded["transport"],
        "gdata_checks": loaded["gdata_checks"],
        "sim_gate_ref": {
            "sim_score_path": SIM_SCORE_PATH,
            "sim_score_sha256": sim["_sha256"],
            "sim_gate_pass": True,
            "sim_gate_checks": {
                k: bool(v["pass"]) for k, v in sim["gates"].items()
            },
        },
        "model_full": {
            "seed": int(full_seed),
            **full_fit_summary,
            "fit_seconds": float(full_seconds),
        },
        "risk": {"full": full_risk},
        "joint_prediction": joint,
        "free_generation": freegen,
        "gates": gates,
        "gate_details": {
            "causal_worst_abs_diff": float(causal_worst),
            "nlb_max_abs_diff": float(nlb_maxdiff),
            "max_spectral_radius_A": max_rho,
            "spectral_tol": float(SPECTRAL_TOL),
            "all_scalars_finite": bool(fin_finite),
        },
        "seconds": {
            "full_fit_and_score": float(full_seconds),
            "joint": float(t_joint),
            "free_generation": float(t_gen),
            "causal": float(t_causal),
            "total": float(time.time() - t_all),
        },
    }
    _require(all(gates.values()), f"animal gates failed for {animal}: {gates}")
    out_path = (
        contract.ROOT
        / CELL_DIR
        / f"{animal}_joint_stochastic_realization_cell.json"
    )
    _write_json(out_path, cell)
    print(
        json.dumps(
            {
                "animal": animal,
                "cell_path": str(out_path.relative_to(contract.ROOT)),
                "joint_pmf_dependency_gain": joint["metrics"][
                    "joint_pmf_dependency_gain"
                ],
                "cond_cov_rel_frob": joint["metrics"]["cond_cov_rel_frob"],
                "cond_corr_rel_frob": joint["metrics"]["cond_corr_rel_frob"],
                "sync_rate_rel_err": joint["metrics"]["sync_rate_rel_err"],
                "active_rate_rel_err": joint["metrics"]["active_rate_rel_err"],
                "freegen_metrics": freegen["metrics"],
                "gates": gates,
                "seconds": cell["seconds"]["total"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    return cell


def _stat_summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    k = int((a > 0).sum())
    n = int(a.size)
    p = (
        float(sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n))
        if n
        else None
    )
    return {
        "n": n,
        "values": [float(x) for x in a],
        "mean": float(a.mean()) if n else None,
        "median": float(np.median(a)) if n else None,
        "min": float(a.min()) if n else None,
        "max": float(a.max()) if n else None,
        "n_positive": k,
        "n_negative": int((a < 0).sum()),
        "n_zero": int((a == 0).sum()),
        "sign_test_one_sided_p_positive": p,
    }


def _load_cells(proto: dict) -> dict[str, dict]:
    cells = {}
    for animal in ANIMALS:
        rel = f"{CELL_DIR}/{animal}_joint_stochastic_realization_cell.json"
        path = contract.ROOT / rel
        _require(path.is_file(), f"cell missing: {rel}")
        cell = json.loads(path.read_text(encoding="utf-8"))
        _require(cell.get("schema") == CELL_SCHEMA, f"cell schema mismatch: {rel}")
        _require(cell.get("animal") == animal, f"cell animal mismatch: {rel}")
        _require(
            cell.get("protocol_sha256") == PROTOCOL_SHA256,
            f"cell protocol SHA mismatch: {rel}",
        )
        _require(
            cell.get("scored") is False and cell.get("promotion") == "none",
            f"cell flags mismatch: {rel}",
        )
        cells[animal] = cell
    return cells


def _analyze_cell(cell: dict) -> dict:
    animal = cell["animal"]
    full = cell["risk"]["full"]
    return {
        "animal": animal,
        "full_model": {
            "seed": int(cell["model_full"]["seed"]),
            "em_iterations": int(cell["model_full"]["em_iterations"]),
            "converged": bool(cell["model_full"]["converged"]),
            "fit_loglik_laplace": float(cell["model_full"]["fit_loglik_laplace"]),
            "spectral_radius_A": float(cell["model_full"]["spectral_radius_A"]),
        },
        "joint_prediction": {
            k: float(v) for k, v in cell["joint_prediction"]["metrics"].items()
        },
        "free_generation": {
            k: float(v) for k, v in cell["free_generation"]["metrics"].items()
        },
        "full_risk": {
            "risk1_mean": float(full["risk1_mean"]),
            "risk2_mean": float(full["risk2_mean"]),
            "entropy1_mean": float(full["entropy1_mean"]),
            "risk1_per_probe": [float(x) for x in full["risk1_per_probe"]],
        },
        "counts": {
            "counts_sha256": cell["source"]["counts_sha256"],
            "counts_shape": cell["source"]["counts_shape"],
            "region_event_totals": cell["source"]["region_event_totals"],
        },
        "transport": {
            "GETs": int(cell["transport"]["GETs"]),
            "bytes": int(cell["transport"]["bytes"]),
            "offline_GETs": int(cell["transport"]["offline_GETs"]),
            "n_ledger": int(cell["transport"]["n_ledger"]),
            "n_allowed": int(cell["transport"]["n_allowed"]),
        },
    }


def _branch_label(values: list[float], positive: str, otherwise: str) -> tuple[str, dict]:
    s = _stat_summary(values)
    ok = bool(s["n_positive"] >= REQUIRED_POSITIVE and float(s["mean"]) > 0.0)
    return (positive if ok else otherwise), s


def _threshold_label(
    values: list[float],
    per_animal_max: float,
    mean_max: float,
    positive: str,
    otherwise: str,
) -> tuple[str, dict]:
    s = _stat_summary(values)
    n_le = int(sum(1 for x in values if float(x) <= float(per_animal_max)))
    ok = bool(n_le >= REQUIRED_POSITIVE and float(s["mean"]) <= float(mean_max))
    return (positive if ok else otherwise), {
        "summary": s,
        "n_le_per_animal_max": n_le,
        "per_animal_max": float(per_animal_max),
        "mean_max": float(mean_max),
        "rule": f"n_le_{per_animal_max} >= 5 of 6 and cohort mean <= {mean_max}",
        "pass": ok,
    }


def build_score(
    cells: dict[str, dict],
    proto: dict,
    proto_info: dict,
    art: dict,
    sim: dict,
    *,
    include_timing: bool,
) -> dict:
    _require(
        tuple(ANIMALS) == tuple(proto.get("animals_order", [])),
        "protocol animals mismatch",
    )
    per_animal = {a: _analyze_cell(cells[a]) for a in ANIMALS}

    j1_vals = [per_animal[a]["joint_prediction"]["joint_pmf_dependency_gain"] for a in ANIMALS]
    j1_label, j1_summary = _branch_label(
        j1_vals,
        "joint_pmf_dependency_supported",
        "joint_pmf_dependency_not_supported",
    )
    cov_vals = [per_animal[a]["joint_prediction"]["cond_cov_rel_frob"] for a in ANIMALS]
    corr_vals = [per_animal[a]["joint_prediction"]["cond_corr_rel_frob"] for a in ANIMALS]
    cov_label, cov_info = _threshold_label(
        cov_vals,
        J2_COV_PER_ANIMAL_MAX,
        J2_COV_MEAN_MAX,
        "cond_cov_calibrated",
        "cond_cov_not_calibrated",
    )
    corr_label, corr_info = _threshold_label(
        corr_vals,
        J2_CORR_PER_ANIMAL_MAX,
        J2_CORR_MEAN_MAX,
        "cond_corr_calibrated",
        "cond_corr_not_calibrated",
    )
    j2_overall = bool(cov_info["pass"] and corr_info["pass"])
    j2_label = (
        "conditional_covariance_calibrated"
        if j2_overall
        else "conditional_covariance_not_calibrated"
    )

    sync_vals = [per_animal[a]["joint_prediction"]["sync_rate_rel_err"] for a in ANIMALS]
    active_vals = [per_animal[a]["joint_prediction"]["active_rate_rel_err"] for a in ANIMALS]
    sync_label, sync_info = _threshold_label(
        sync_vals,
        J3_SYNC_PER_ANIMAL_MAX,
        J3_SYNC_MEAN_MAX,
        "sync_rate_calibrated",
        "sync_rate_not_calibrated",
    )
    active_label, active_info = _threshold_label(
        active_vals,
        J3_ACTIVE_PER_ANIMAL_MAX,
        J3_ACTIVE_MEAN_MAX,
        "active_rate_calibrated",
        "active_rate_not_calibrated",
    )
    j3_overall = bool(sync_info["pass"] and active_info["pass"])
    j3_label = (
        "joint_activation_rates_calibrated"
        if j3_overall
        else "joint_activation_rates_not_calibrated"
    )

    j4_checks = {}
    for key, (per_max, mean_max) in J4_CRITERIA.items():
        vals = [per_animal[a]["free_generation"][key] for a in ANIMALS]
        label, info = _threshold_label(
            vals, per_max, mean_max, "pass", "fail"
        )
        j4_checks[key] = {"label": label, **info}
    j4_overall = bool(all(bool(v["pass"]) for v in j4_checks.values()))
    j4_label = (
        "free_generation_calibrated"
        if j4_overall
        else "free_generation_not_calibrated"
    )

    joint_summary = {
        key: _stat_summary(
            [per_animal[a]["joint_prediction"][key] for a in ANIMALS]
        )
        for key in per_animal[ANIMALS[0]]["joint_prediction"]
    }
    freegen_summary = {
        key: _stat_summary(
            [per_animal[a]["free_generation"][key] for a in ANIMALS]
        )
        for key in per_animal[ANIMALS[0]]["free_generation"]
    }
    fit_summary = {
        "converged_false_count": {
            a: int(not per_animal[a]["full_model"]["converged"]) for a in ANIMALS
        },
        "max_spectral_radius_A": float(
            max(per_animal[a]["full_model"]["spectral_radius_A"] for a in ANIMALS)
        ),
        "em_iterations": [
            int(per_animal[a]["full_model"]["em_iterations"]) for a in ANIMALS
        ],
    }
    cohort = {
        "n_animals": int(len(ANIMALS)),
        "joint_prediction": joint_summary,
        "free_generation": freegen_summary,
        "fit": fit_summary,
        "transport_totals": {
            "GETs": int(sum(per_animal[a]["transport"]["GETs"] for a in ANIMALS)),
            "bytes": int(sum(per_animal[a]["transport"]["bytes"] for a in ANIMALS)),
            "offline_GETs": int(
                sum(per_animal[a]["transport"]["offline_GETs"] for a in ANIMALS)
            ),
            "n_ledger": int(
                sum(per_animal[a]["transport"]["n_ledger"] for a in ANIMALS)
            ),
        },
    }
    raw_background = {
        key: joint_summary[key]
        for key in (
            "raw_cov_rel_frob",
            "raw_corr_rel_frob",
            "raw_trace_ratio",
            "cond_trace_ratio",
            "cond_offdiag_abs_mean_pred",
            "cond_offdiag_abs_mean_emp",
            "energy_score_1s",
            "energy_score_ind_1s",
            "energy_dependence_skill",
        )
    }
    branch_readout = {
        "J1_joint_pmf_dependency": {
            "metric": "joint_pmf_dependency_gain",
            "label": j1_label,
            "summary": j1_summary,
            "rule": "n_positive >= 5 of 6 and cohort mean > 0",
        },
        "J2_conditional_covariance": {
            "primary_metric": "cond_cov_rel_frob",
            "label": j2_label,
            "overall_rule": "both cond_cov and cond_corr calibration rules pass",
            "cov": {"label": cov_label, **cov_info},
            "corr": {"label": corr_label, **corr_info},
            "descriptive_background": raw_background,
        },
        "J3_joint_activation_rates": {
            "label": j3_label,
            "overall_rule": "both sync_rate and active_rate calibration rules pass",
            "sync": {"label": sync_label, **sync_info},
            "active": {"label": active_label, **active_info},
            "descriptive_rates": {
                "sync_rate_pred": joint_summary["sync_rate_pred"],
                "sync_rate_emp": joint_summary["sync_rate_emp"],
                "active_rate_pred": joint_summary["active_rate_pred"],
                "active_rate_emp": joint_summary["active_rate_emp"],
            },
        },
        "J4_free_generation": {
            "label": j4_label,
            "overall_rule": "all four criteria pass with >=5 of 6 per-animal and cohort mean",
            "checks": j4_checks,
        },
    }
    sim_gates = sim.get("gates", {})
    gates = {
        "G-PROTO": bool(
            proto_info["pass"]
            and proto_info["protocol_recalculated_sha256"] == PROTOCOL_SHA256
            and art["pass"]
        ),
        "G-DATA": bool(
            all(bool(cells[a]["gates"]["G-DATA"]) for a in ANIMALS)
            and all(bool(cells[a]["gdata_checks"]) for a in ANIMALS)
        ),
        "G-FIN": bool(all(bool(cells[a]["gates"]["G-FIN"]) for a in ANIMALS)),
        "G-CAUSAL": bool(all(bool(cells[a]["gates"]["G-CAUSAL"]) for a in ANIMALS)),
        "G-NLB": bool(all(bool(cells[a]["gates"]["G-NLB"]) for a in ANIMALS)),
        "G-SIM": bool(
            sim.get("sim_gate_pass") is True
            and sim.get("protocol_sha256") == PROTOCOL_SHA256
            and isinstance(sim_gates, dict)
            and bool(sim_gates)
            and all(bool(v.get("pass", False)) for v in sim_gates.values())
        ),
    }
    sim_calibration = {
        "sim_score_path": SIM_SCORE_PATH,
        "sim_score_sha256": str(sim.get("_sha256", "")),
        "sim_gate_pass": bool(sim.get("sim_gate_pass") is True),
        "gates": {
            k: {"pass": bool(v.get("pass", False)), **{
                kk: vv for kk, vv in v.items() if kk != "pass"
            }}
            for k, v in sim_gates.items()
        },
        "by_truth_metric_summaries": {
            truth: {
                "joint_pmf_dependency_gain": sim["by_truth"][truth]["joint_metrics"][
                    "joint_pmf_dependency_gain"
                ],
                "cond_cov_rel_frob": sim["by_truth"][truth]["joint_metrics"][
                    "cond_cov_rel_frob"
                ],
                "sync_rate_rel_err": sim["by_truth"][truth]["joint_metrics"][
                    "sync_rate_rel_err"
                ],
                "active_rate_rel_err": sim["by_truth"][truth]["joint_metrics"][
                    "active_rate_rel_err"
                ],
                "freegen_mean_rel_mae": sim["by_truth"][truth]["freegen_metrics"][
                    "freegen_mean_rel_mae"
                ],
                "freegen_fano_rel_mae": sim["by_truth"][truth]["freegen_metrics"][
                    "freegen_fano_rel_mae"
                ],
                "freegen_lag1_mae": sim["by_truth"][truth]["freegen_metrics"][
                    "freegen_lag1_mae"
                ],
                "freegen_corr_rel_frob": sim["by_truth"][truth]["freegen_metrics"][
                    "freegen_corr_rel_frob"
                ],
            }
            for truth in SIM_TRUTHS
        },
    }
    score = {
        "schema": SCORE_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "scored": False,
        "promotion": "none",
        "disclosures": proto.get("disclosures", []),
        "non_goals": proto.get("non_goals", []),
        "reference_artifacts": art,
        "per_animal": per_animal,
        "cohort": cohort,
        "branch_readout": branch_readout,
        "sim_calibration": sim_calibration,
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
        "aggregate_seconds": 0.0,
    }
    if include_timing:
        score["created_utc"] = _utc_now()
    else:
        score["created_utc"] = None
        score["aggregate_seconds"] = 0.0
    return score


def run_aggregate() -> dict:
    t0 = time.time()
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    sim = _load_sim_score_for_real()
    cells = _load_cells(proto)
    score = build_score(cells, proto, proto_info, art, sim, include_timing=True)
    score["aggregate_seconds"] = float(time.time() - t0)
    _require(score["all_gates_pass"], f"aggregate gates failed: {score['gates']}")
    path = contract.ROOT / SCORE_PATH
    _write_json(path, score)
    print(
        json.dumps(
            {
                "score_path": SCORE_PATH,
                "branch_labels": {
                    k: v.get("label")
                    for k, v in score["branch_readout"].items()
                    if "label" in v
                },
                "gates": score["gates"],
                "all_gates_pass": score["all_gates_pass"],
                "aggregate_seconds": score["aggregate_seconds"],
            },
            indent=1,
            sort_keys=True,
        )
    )
    return score


def _numeric_diff(
    x: Any, y: Any, path: str = "root", diffs: list | None = None
) -> tuple[float, list]:
    if diffs is None:
        diffs = []
    if isinstance(x, dict) and isinstance(y, dict):
        keys = sorted(set(x) | set(y))
        max_d = 0.0
        for k in keys:
            if k not in x or k not in y:
                diffs.append(f"{path}.{k}: missing on one side")
                continue
            d, _ = _numeric_diff(x[k], y[k], f"{path}.{k}", diffs)
            max_d = max(max_d, d)
        return max_d, diffs
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            diffs.append(f"{path}: list len {len(x)} != {len(y)}")
            return float("inf"), diffs
        max_d = 0.0
        for i, (a, b) in enumerate(zip(x, y)):
            d, _ = _numeric_diff(a, b, f"{path}[{i}]", diffs)
            max_d = max(max_d, d)
        return max_d, diffs
    if isinstance(x, bool) or isinstance(y, bool):
        if x != y:
            diffs.append(f"{path}: {x} != {y}")
            return float("inf"), diffs
        return 0.0, diffs
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if not (math.isfinite(float(x)) and math.isfinite(float(y))):
            if x == y:
                return 0.0, diffs
            diffs.append(f"{path}: nonfinite {x} != {y}")
            return float("inf"), diffs
        d = float(abs(float(x) - float(y)))
        if d != 0.0:
            diffs.append(f"{path}: {x} != {y}")
        return d, diffs
    if x != y:
        diffs.append(f"{path}: {x!r} != {y!r}")
        return float("inf"), diffs
    return 0.0, diffs


def run_validate() -> dict:
    proto, proto_info = load_protocol()
    art = verify_reference_artifacts(proto)
    sim = _load_sim_score_for_real()
    cells = _load_cells(proto)
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.exists(), f"score missing: {SCORE_PATH}")
    stored = json.loads(score_path.read_text(encoding="utf-8"))
    recomputed = build_score(
        cells, proto, proto_info, art, sim, include_timing=False
    )
    agg_max_diff = 0.0
    agg_diffs: list = []
    for a in ANIMALS:
        fresh = _analyze_cell(cells[a])
        d, ds = _numeric_diff(fresh, stored["per_animal"][a], f"per_animal.{a}")
        agg_max_diff = max(agg_max_diff, float(d))
        agg_diffs.extend(ds)
    stored_cmp = dict(stored)
    stored_cmp.pop("created_utc", None)
    stored_cmp.pop("aggregate_seconds", None)
    rec_cmp = dict(recomputed)
    rec_cmp.pop("created_utc", None)
    rec_cmp.pop("aggregate_seconds", None)
    delta_max_diff, delta_diffs = _numeric_diff(rec_cmp, stored_cmp, "score")
    cell_gates = {
        g: bool(
            all(bool(cells[a]["gates"][g]) for a in ANIMALS)
            if g not in ("G-PROTO", "G-SIM")
            else (
                bool(proto_info["pass"] and art["pass"])
                if g == "G-PROTO"
                else bool(sim.get("sim_gate_pass") is True)
            )
        )
        for g in GATE_NAMES
    }
    score_gates = {
        g: bool(stored.get("gates", {}).get(g, False)) for g in GATE_NAMES
    }
    gates_match = bool(cell_gates == score_gates)
    branch_ok = bool(
        stored.get("branch_readout") == recomputed.get("branch_readout")
        and stored.get("cohort") == recomputed.get("cohort")
        and stored.get("sim_calibration") == recomputed.get("sim_calibration")
    )
    flags_ok = bool(
        stored.get("scored") is False
        and stored.get("promotion") == "none"
        and sim.get("sim_gate_pass") is True
    )
    all_gates_pass = bool(
        all(cell_gates.values())
        and all(score_gates.values())
        and gates_match
        and bool(stored.get("all_gates_pass", False))
        and bool(recomputed.get("all_gates_pass", False))
    )
    all_pass = bool(
        all_gates_pass
        and agg_max_diff == 0.0
        and len(agg_diffs) == 0
        and delta_max_diff == 0.0
        and len(delta_diffs) == 0
        and branch_ok
        and flags_ok
        and art["pass"]
        and sim.get("sim_gate_pass") is True
    )
    validation = {
        "schema": VALIDATION_SCHEMA,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "score_path": SCORE_PATH,
        "score_sha256": _sha_file(score_path),
        "sim_score_path": SIM_SCORE_PATH,
        "sim_score_sha256": sim["_sha256"],
        "sim_gate_pass": bool(sim.get("sim_gate_pass") is True),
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
        "delta_max_diff": float(delta_max_diff),
        "score_recompute_max_abs_diff": float(delta_max_diff),
        "score_recompute_mismatches": delta_diffs,
        "cell_gates": cell_gates,
        "score_gates": score_gates,
        "gates_match": gates_match,
        "branch_ok": branch_ok,
        "flags_ok": flags_ok,
        "all_gates_pass": all_gates_pass,
        "all_pass": all_pass,
    }
    path = contract.ROOT / VALIDATION_PATH
    _write_json(path, validation)
    print(
        json.dumps(
            {
                "validation_path": VALIDATION_PATH,
                "all_pass": all_pass,
                "all_gates_pass": all_gates_pass,
                "aggregate_recompute_max_abs_diff": agg_max_diff,
                "delta_max_diff": delta_max_diff,
                "cell_gates": cell_gates,
                "sim_gate_pass": validation["sim_gate_pass"],
                "reference_artifacts_mismatches": len(art["mismatches"]),
            },
            indent=1,
            sort_keys=True,
        )
    )
    _require(all_pass, f"validation failed: {validation}")
    return validation


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=[
            "check",
            "sim-cell",
            "sim-aggregate",
            "animal-cell",
            "aggregate",
            "validate",
        ],
    )
    ap.add_argument("arg1", nargs="?")
    ap.add_argument("arg2", nargs="?")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        proto, info = load_protocol()
        art = verify_reference_artifacts(proto)
        sim_present = (contract.ROOT / SIM_SCORE_PATH).is_file()
        print(
            json.dumps(
                {
                    "G-PROTO": info,
                    "reference_artifacts": {
                        "n_checked": art["n_checked"],
                        "pass": art["pass"],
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
        _require(args.arg1 in SIM_TRUTHS, f"truth required; one of {SIM_TRUTHS}")
        _require(args.arg2 is not None, "seed required")
        seed = int(args.arg2)
        _require(seed in SIM_SEEDS, f"seed must be one of {SIM_SEEDS}")
        run_sim_cell(args.arg1, seed)
    elif args.cmd == "sim-aggregate":
        run_sim_aggregate()
    elif args.cmd == "animal-cell":
        _require(args.arg1 in ANIMALS, f"animal required; one of {ANIMALS}")
        run_animal_cell(args.arg1)
    elif args.cmd == "aggregate":
        run_aggregate()
    elif args.cmd == "validate":
        run_validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
