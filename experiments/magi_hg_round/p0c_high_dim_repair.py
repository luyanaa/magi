"""P0-C high-dimensional PLDS repair: d=4 reproduction gates, d=8 branch
selection on the fit window, and eval-window-only re-evaluation across six mice.

Protocol: results/magi_hg/p0c_high_dim_repair_protocol.json (frozen).
Design: docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md section 4.

Scoring/evaluation only; no state-transition (A,Q) or generative-law change is
claimed. The six animals are the same P1/P0-A/P0-B public-release cohort, not
independent cohort replication and not external validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds as m6
from experiments.magi_hg_round import p1_external_mouse_replication as p1
from experiments.magi_hg_round import p2_cosmoothing as p2
from experiments.magi_hg_round import p2_obs_scaling as po

PROTOCOL_PATH = "results/magi_hg/p0c_high_dim_repair_protocol.json"
PROTOCOL_SHA256 = "9faad729a0054009bdf38e891823cc89f844e641e4961ec459055df37366030e"
CELL_DIR = "results/magi_hg/p0c_high_dim_repair_cells"
SCORE_PATH = "results/magi_hg/p0c_high_dim_repair_score.json"
VALIDATION_PATH = "results/magi_hg/p0c_high_dim_repair_validation.json"
PROTOCOL_SCHEMA = "magi_hg.p0c_high_dim_repair.protocol.v1"
CELL_SCHEMA = "magi_hg.p0c_high_dim_repair.cell.v1"
SCORE_SCHEMA = "magi_hg.p0c_high_dim_repair.score.v1"
VALIDATION_SCHEMA = "magi_hg.p0c_high_dim_repair.validation.v1"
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
SEVEN_PANEL_ANIMALS = (
    "CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048",
)
P1_CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
P0A_CELL_DIR = "results/magi_hg/p0a_moment_audit_cells"
P0B_CELL_DIR = "results/magi_hg/p0b_distribution_ablation_cells"
P1_CELL_SCHEMA = "magi_hg.p1_external_mouse_replication.cell.v1"
P0A_CELL_SCHEMA = "magi_hg.p0a_moment_audit.cell.v1"
P0B_CELL_SCHEMA = "magi_hg.p0b_distribution_ablation.cell.v1"

BIN_MS = 250
DT = 0.25
LAGS = 4
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
HORIZON = 8
H1S = 4
H2S = 8
N_ORIGINS = 48
ORIGIN_STEP_BINS = 4
ORIGINS = tuple(480 + 4 * i for i in range(N_ORIGINS))
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
DECODER_RIDGE = 1e-6
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = (
    1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24,
    25, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39,
)
K_LAT_LOW = 4
K_LAT_HIGH = 8
K_GRID = (8, 16, 28)
RANDOM_REPS = 2
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
COVERAGE_LEVELS = (0.5, 0.9)
NLL_FLOOR = 1e-300
ENTROPY_FLOOR = 1e-300
RIDGE = 1e-6
COVARIANCE_FLOOR = 1e-6
DEGENERATE_RHO_THRESHOLD = 0.1
NEST_TOL = 1e-6
EM_MONO_TOL = 1e-6
SPECTRAL_TOL = 1e-9
REPRO_TOL = 1e-8
SELECTION_TIE_TOL = 1e-12
CROSSCHECK_TOL = 1e-12
LYAPUNOV_Q_FLOOR = 1e-12
P1_SEED_PREFIX = "magi_hg.p1_external_mouse_replication.v1|"
P0C_SEED_PREFIX = "magi_hg.p0c_high_dim_repair.v1|"
BRANCH_ORDER = ("nested", "random_0", "random_1", "random_2", "random_3")
MODEL_KEYS = ("A", "Q", "C", "b", "mu0", "V0")
GATES_KEYS = (
    "G-PROTO", "G-DATA", "G-REPRO", "G-NEST", "G-EM-MONO", "G-BRANCH-COMPLETE",
)
REPRO_CHECK_FIELDS = (
    "seed", "em_iterations", "converged", "fit_loglik_laplace",
    "spectral_radius_A", "risk1_mean", "risk2_mean", "entropy1_mean",
)
REPRO_PER_PROBE_FIELDS = (
    "risk1_per_probe", "risk2_per_probe", "entropy1_per_probe",
)
REPRO_SMALL_BUDGET_FIELDS = (
    "subset", "seed", "em_iterations", "converged", "fit_loglik_laplace",
    "spectral_radius_A", "params_finite", "nll_finite", "entropy_finite",
    "risk1_mean", "risk2_mean", "entropy1_mean",
    "risk1_per_probe", "risk2_per_probe", "entropy1_per_probe",
)
BRANCH_ARCHIVE_FIELDS = (
    "branch", "rep", "init_method", "seed", "initial_loglik", "final_loglik",
    "loglik_delta", "em_iterations", "converged", "spectral_radius_A",
    "params_finite", "stable_rank_A", "stable_rank_C", "effective_state_rank",
    "degenerate", "fit_seconds", "eval_recorded_only",
)
JOINT_METRIC_KEYS = (
    "cov_rel_frob", "corr_rel_frob", "trace_ratio", "offdiag_abs_mean_pred",
    "offdiag_abs_mean_emp", "energy_score_1s", "energy_score_ind_1s",
    "energy_dependence_skill",
)
SMALL_ROW_ORDER = (
    "full", "task_8", "task_16", "random_0_8", "random_0_16",
    "random_1_8", "random_1_16",
)
SMALL_ROW_BASE_KEYS = (
    "strategy", "rep", "k", "subset", "seed", "em_iterations", "converged",
    "fit_loglik_laplace", "spectral_radius_A", "params_finite",
    "risk1_per_probe", "risk2_per_probe", "entropy1_per_probe",
    "risk1_mean", "risk2_mean", "entropy1_mean", "nll_finite", "entropy_finite",
)
EXPECTED_GEOMETRY = {
    "bin_ms": BIN_MS,
    "coverage_levels": list(COVERAGE_LEVELS),
    "decoder_ridge": DECODER_RIDGE,
    "dt": DT,
    "em_config": dict(EMCFG),
    "entropy_floor": ENTROPY_FLOOR,
    "eval_bins": EVAL_BINS,
    "fit_bins": FIT_BINS,
    "h1s_bins": H1S,
    "h2s_bins": H2S,
    "horizon_bins": HORIZON,
    "k_grid": list(K_GRID),
    "k_lat_high": K_LAT_HIGH,
    "k_lat_low": K_LAT_LOW,
    "lags": LAGS,
    "mc_draws": MC_DRAWS,
    "mc_seed_base": MC_SEED_BASE,
    "mc_seed_stride": MC_SEED_STRIDE,
    "n_grid": N_GRID,
    "n_origins": N_ORIGINS,
    "nll_floor": NLL_FLOOR,
    "origin_step_bins": ORIGIN_STEP_BINS,
    "origins_r0": list(ORIGINS),
    "pool": list(POOL),
    "probes": list(PROBES),
    "random_reps": RANDOM_REPS,
    "total_bins": TOTAL_BINS,
}
EXPECTED_GATE_THRESHOLDS = {
    "G-NEST": {
        "embedded_initial_abs_tol": NEST_TOL,
        "nested_final_not_below_d4_tol": NEST_TOL,
    },
    "G-EM-MONO": {
        "loglik_drop_tol": EM_MONO_TOL,
        "spectral_radius_max": float(EMCFG["spectral_cap"]),
        "spectral_radius_tol": SPECTRAL_TOL,
    },
    "G-REPRO": {
        "full_tol": REPRO_TOL,
        "risk_scalar_tol": REPRO_TOL,
        "risk_per_probe_tol": REPRO_TOL,
        "small_budget_tol": REPRO_TOL,
    },
    "G-BRANCH-COMPLETE": {
        "n_branches": 5,
        "selection_tie_tol": SELECTION_TIE_TOL,
    },
}
EXPECTED_DIAGNOSTICS = {
    "degenerate_rho_threshold": DEGENERATE_RHO_THRESHOLD,
    "degenerate_rule": "degenerate = bool(spectral_radius_A < 0.1); diagnostic label only, not a pass/fail gate",
    "effective_state_rank_rule": "tr(P_inf)^2 / tr(P_inf @ P_inf); 0.0 if denominator <= 1e-30",
    "lyapunov_Q_floor": LYAPUNOV_Q_FLOOR,
    "p_inf_rule": "P_inf = m6_plds._sym(solve_discrete_lyapunov(A, m6_plds._sym_floor(Q, 1e-12)))",
    "spectral_radius_A_rule": "max(abs(eigvals(A))) as in p1._fit_summary",
    "stable_rank_A_rule": "||A||_F^2 / ||A||_2^2, ||A||_2 = largest singular value; 0.0 if denominator <= 1e-30",
    "stable_rank_C_rule": "||C||_F^2 / ||C||_2^2 on the fit_plds loading matrix C (28 x k); 0.0 if denominator <= 1e-30",
    "used_for": ["model_d4", "d8_branches", "d8_selected"],
}


# ---------------------------------------------------------------------------
# Basic helpers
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


def _canonical_equal(a: Any, b: Any) -> bool:
    return json.dumps(_json_native(a), sort_keys=True, allow_nan=False) == json.dumps(
        _json_native(b), sort_keys=True, allow_nan=False
    )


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
    if isinstance(obj, (bool, int, np.bool_, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    return True


def _p0c_seed(*parts: Any) -> int:
    payload = P0C_SEED_PREFIX + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def _mean(values: list[float]) -> float:
    _require(len(values) > 0, "empty mean")
    return float(np.mean(np.asarray([float(v) for v in values], dtype=np.float64)))


def _cell_path(animal: str) -> Path:
    return contract.ROOT / CELL_DIR / f"{animal}_p0c_high_dim_repair_cell.json"


def _p1_cell_rel(animal: str) -> str:
    return f"{P1_CELL_DIR}/{animal}_external_mouse_replication_cell.json"


def _p0a_cell_rel(animal: str) -> str:
    return f"{P0A_CELL_DIR}/{animal}_p0a_moment_audit_cell.json"


def _p0b_cell_rel(animal: str) -> str:
    return f"{P0B_CELL_DIR}/{animal}_p0b_distribution_ablation_cell.json"


# ---------------------------------------------------------------------------
# Protocol verification
# ---------------------------------------------------------------------------


def _archive_p1_cell(animal: str) -> dict:
    cell = _load_json(_p1_cell_rel(animal))
    _require(cell.get("schema") == P1_CELL_SCHEMA, f"P1 cell schema mismatch: {animal}")
    _require(cell.get("animal") == animal, f"P1 cell animal mismatch: {animal}")
    _require(cell.get("scored") is False, f"P1 cell scored flag: {animal}")
    _require(cell.get("promotion") == "none", f"P1 cell promotion flag: {animal}")
    return cell


def _archive_p0a_cell(animal: str) -> dict:
    cell = _load_json(_p0a_cell_rel(animal))
    _require(cell.get("schema") == P0A_CELL_SCHEMA, f"P0-A cell schema mismatch: {animal}")
    _require(cell.get("animal") == animal, f"P0-A cell animal mismatch: {animal}")
    _require(cell.get("scored") is False, f"P0-A cell scored flag: {animal}")
    _require(cell.get("promotion") == "none", f"P0-A cell promotion flag: {animal}")
    return cell


def _archive_p0b_cell(animal: str) -> dict:
    cell = _load_json(_p0b_cell_rel(animal))
    _require(cell.get("schema") == P0B_CELL_SCHEMA, f"P0-B cell schema mismatch: {animal}")
    _require(cell.get("animal") == animal, f"P0-B cell animal mismatch: {animal}")
    _require(cell.get("scored") is False, f"P0-B cell scored flag: {animal}")
    _require(cell.get("promotion") == "none", f"P0-B cell promotion flag: {animal}")
    return cell


def verify_protocol() -> tuple[dict, dict]:
    path = contract.ROOT / PROTOCOL_PATH
    _require(path.is_file(), f"missing protocol: {PROTOCOL_PATH}")
    proto_bytes = path.read_bytes()
    proto_sha = _sha256_bytes(proto_bytes)
    proto = json.loads(proto_bytes.decode("utf-8"))
    geometry = proto.get("geometry", {})
    model = proto.get("model", {})
    d4 = model.get("d4_baseline", {})
    d8 = model.get("d8", {})
    branches = d8.get("branches", {})
    independence = proto.get("independence", {})
    reeval = proto.get("reeval", {})
    gates = proto.get("gates", {})
    references = proto.get("references", {})
    p1_cells = d8.get("p1_cells", {})
    p0a_cells = d8.get("p0a_cells", {})

    expected_ind = {
        "seven_panel_animals": list(SEVEN_PANEL_ANIMALS),
        "overlap_with_7_panel": [],
        "same_animals_as_p1_external_mouse_replication": True,
        "same_animals_as_p0a_moment_audit": True,
        "same_animals_as_p0b_distribution_ablation": True,
        "independent_cohort_replication_claim": False,
        "new_laboratory_or_external_cohort_claim": False,
        "external_validation_claim": False,
        "same_public_release_as_7_panel": True,
        "source_side_isolation_partition_claim": False,
        "m3_assay_score_reuse": False,
        "p2_obs_scaling_archive_rescored": False,
        "m8_k1_rw_plds_not_usable": True,
        "same_cohort_different_endpoint_or_dimension_not_independent_replication": True,
        "thresholds_pre_registered_no_post_hoc_adjustment": True,
        "fit_window_only_selection": True,
        "eval_window_never_used_for_selection": True,
        "p0c_uses_no_p0b_s3_calibration": True,
        "d8_not_interpretable_as_high_dim_neural_dynamics_useless_before_gates_pass": True,
        "d8_negative_result_not_high_dim_dynamics_useless_when_gates_pass": False,
    }
    ind_checks = {
        k: _canonical_equal(independence.get(k), v) for k, v in expected_ind.items()
    }
    boundary_text = independence.get("p2_erratum_v2_boundary", "")
    negative_scope = independence.get("d8_negative_result_scope", "")
    ind_checks["p2_erratum_boundary_text"] = (
        isinstance(boundary_text, str)
        and "H(p*,q)=H(p*)+D_KL(p*||q)" in boundary_text
        and "does not imply over-diffusion" in boundary_text
    )
    ind_checks["d8_negative_scope_text"] = (
        isinstance(negative_scope, str)
        and "G-NEST, G-EM-MONO and G-BRANCH-COMPLETE" in negative_scope
        and "cannot be interpreted" in negative_scope
        and "not independent cohort replication or external validation" in negative_scope
    )
    ind_checks["independence_keys_exact"] = set(independence.keys()) == set(expected_ind.keys()) | {
        "p2_erratum_v2_boundary", "d8_negative_result_scope"
    }

    p1_cells_match = set(p1_cells.keys()) == set(ANIMALS)
    p0a_cells_match = set(p0a_cells.keys()) == set(ANIMALS)
    if p1_cells_match:
        for animal in ANIMALS:
            arch = _archive_p1_cell(animal)
            pc = p1_cells.get(animal, {})
            risk_full_expected = {
                k: arch["risk"]["full"][k]
                for k in (
                    "risk1_mean", "risk2_mean", "entropy1_mean", "nll_finite",
                    "entropy_finite", "risk1_per_probe", "risk2_per_probe",
                    "entropy1_per_probe",
                )
            }
            ok = (
                pc.get("cell_path") == _p1_cell_rel(animal)
                and pc.get("counts_sha256") == arch["source"]["counts_sha256"]
                and _canonical_equal(pc.get("model_full"), arch["model_full"])
                and _canonical_equal(pc.get("risk_full"), risk_full_expected)
                and pc.get("decoder_available_in_archive") is False
                and set(pc.keys()) == {
                    "cell_path", "counts_sha256", "model_full", "risk_full",
                    "decoder_available_in_archive",
                }
            )
            p1_cells_match = p1_cells_match and bool(ok)
    if p0a_cells_match:
        for animal in ANIMALS:
            arch = _archive_p0a_cell(animal)
            pc = p0a_cells.get(animal, {})
            ok = (
                pc.get("cell_path") == _p0a_cell_rel(animal)
                and pc.get("cell_schema") == P0A_CELL_SCHEMA
                and pc.get("counts_sha256") == arch["source"]["counts_sha256"]
                and set(pc.keys()) == {"cell_path", "cell_schema", "counts_sha256"}
            )
            p0a_cells_match = p0a_cells_match and bool(ok)

    nested_init = d8.get("nested_init", {})
    nested_init_expected = {
        "definition": "Embed the frozen full-pool d=4 fit parameters into d=8 by exact block-diagonal extension with a zero-valued second block.",
        "A8": "block_diag(A4, zeros((4, 4))) then _cap_spectral(A8, 0.995)",
        "Q8": "_sym_floor(block_diag(Q4, zeros((4, 4))), 1e-6)",
        "C8": "hstack([C4, zeros((C4.shape[0], 4))]) where C4 has shape (28, 4)",
        "b8": "b4.copy()",
        "mu0_8": "concatenate([mu0_4, zeros(4)])",
        "V0_8": "_sym_floor(block_diag(V0_4, zeros((4, 4))), 1e-6)",
        "postprocess": "A8=_cap_spectral(A8,0.995); Q8=_sym_floor(Q8,1e-6); V0_8=_sym_floor(V0_8,1e-6); C8,b8,mu0_8 cast to float64 unchanged",
        "d4_params_source": "refit d=4 full-pool PLDS with seed p1._seed_stream('fit','full',animal) and EMCFG; verified against archived P1 model_full",
        "initial_loglik_rule": "m6_plds._laplace_loglik(Yfit[:, pool], processed_nested_params, 'poisson', 0.25)",
        "g_nest_initial_tol": NEST_TOL,
    }
    nested_expected = {
        "label": "nested", "rep": -1, "init_method": "nested",
        "seed": None, "init": "model.d8.nested_init",
    }
    random_expected = {
        "labels": list(BRANCH_ORDER[1:]),
        "reps": [0, 1, 2, 3],
        "init_method": "jitter",
        "seed_rule": "p0c_seed('init', animal, rep) = int(sha256((P0C_SEED_PREFIX + '|'.join(map(str, ['init', animal, rep]))).encode()).hexdigest()[:12], 16) % 2**31",
        "init_call": "m6_plds.initialize(Yfit[:, pool], 8, 0.25, 'jitter', np.random.default_rng(seed))",
        "processing": "model.d8.params_processing",
    }
    selection_expected = {
        "criterion": "maximize final_loglik (= fit_loglik_laplace) over all 5 branches; fit window only; eval metrics are recorded only and never used",
        "tie_tol": SELECTION_TIE_TOL,
        "tie_rule": "max_ll = max(final_loglik); tie_candidates = branches with (max_ll - final_loglik) <= tie_tol; selected = tie_candidate minimizing (rep, em_iterations, branch_label); nested has rep=-1, random_<r> has rep=r",
        "ranking_list_rule": "full ranking list sorted by (-final_loglik, rep, em_iterations, branch_label)",
        "eval_never_used": True,
        "mechanical_recompute": "runner recomputes selected_branch and selection_tie_candidates from archived d8_branches with this exact rule and requires equality",
    }
    d4_expected_keys = {
        "fit_call", "k_lat", "repro_archive", "repro_check_fields",
        "repro_per_probe_fields", "repro_per_probe_tol",
        "repro_small_budget_fields", "repro_small_budget_random_order_seed_exact",
        "repro_small_budget_tol", "repro_tol", "seed_rule",
    }
    d8_expected_keys = {
        "branches", "converged_note", "covariance_floor", "final_loglik_rule",
        "fit_call", "floor_rule", "initial_loglik_rule", "k_lat", "nested_init",
        "p0a_cells", "p1_cells", "params_processing", "ridge", "spectral_cap",
    }
    branches_expected_keys = {
        "archive_fields", "n_branches", "n_random", "nested", "order", "random",
        "selection",
    }

    covspec = reeval.get("covariance_spectrum", {})
    pred = reeval.get("predictive_metrics", {})
    sbp = reeval.get("small_budget", {})
    riskp = reeval.get("risk", {})

    checks = {
        "schema": proto.get("schema") == PROTOCOL_SCHEMA,
        "physical_sha": proto_sha == PROTOCOL_SHA256,
        "design_doc": proto.get("design_doc") == DESIGN_DOC,
        "design_doc_sha": proto.get("design_doc_sha256") == DESIGN_DOC_SHA256,
        "scored_false": proto.get("scored") is False,
        "promotion_none": proto.get("promotion") == "none",
        "priority_animals": tuple(proto.get("priority_animals", [])) == PRIORITY_ANIMALS,
        "animals_order": tuple(proto.get("animals_order", [])) == ANIMALS,
        "animals_keys": set(proto.get("animals", {}).keys()) == set(ANIMALS),
        "independence_all": all(bool(v) for v in ind_checks.values()),
        "geometry": _canonical_equal(geometry, EXPECTED_GEOMETRY),
        "model_keys": (
            model.get("kind") == "poisson_plds"
            and _canonical_equal(model.get("em_config"), EMCFG)
            and int(model.get("filter_steps", -1)) == max(ORIGINS)
            and int(model.get("decoder_fit_window_bins", -1)) == FIT_BINS
            and float(model.get("decoder_ridge", -1)) == DECODER_RIDGE
            and model.get("decoder_source") == "p2_obs_scaling.fit_probe_decoders(ms[:440], hist_full[:440], probes, 0.25)"
            and model.get("p1_seed_prefix") == P1_SEED_PREFIX
            and model.get("p0c_seed_prefix") == P0C_SEED_PREFIX
            and model.get("p1_seed_rule") == "int(sha256((P1_SEED_PREFIX + '|'.join(map(str, parts))).encode()).hexdigest()[:12], 16) % 2**31"
            and model.get("p0c_seed_rule") == "p0c_seed('init', animal, rep) = int(sha256((P0C_SEED_PREFIX + '|'.join(map(str, ['init', animal, rep]))).encode()).hexdigest()[:12], 16) % 2**31"
        ),
        "d4_baseline": (
            set(d4.keys()) == d4_expected_keys
            and int(d4.get("k_lat", -1)) == K_LAT_LOW
            and d4.get("seed_rule") == "p1_seed_stream('fit', 'full', animal)"
            and d4.get("fit_call") == "m6_plds.fit_plds(Yfit[:, pool], 4, 0.25, 'poisson', dict(EMCFG), np.random.default_rng(seed))"
            and d4.get("repro_archive") == "P1 archived model_full and risk.full"
            and float(d4.get("repro_tol", -1)) == REPRO_TOL
            and float(d4.get("repro_per_probe_tol", -1)) == REPRO_TOL
            and float(d4.get("repro_small_budget_tol", -1)) == REPRO_TOL
            and d4.get("repro_small_budget_random_order_seed_exact") is True
            and tuple(d4.get("repro_check_fields", [])) == REPRO_CHECK_FIELDS
            and tuple(d4.get("repro_per_probe_fields", [])) == REPRO_PER_PROBE_FIELDS
            and tuple(d4.get("repro_small_budget_fields", [])) == REPRO_SMALL_BUDGET_FIELDS
        ),
        "d8_keys": set(d8.keys()) == d8_expected_keys,
        "d8_constants": (
            int(d8.get("k_lat", -1)) == K_LAT_HIGH
            and float(d8.get("ridge", -1)) == RIDGE
            and float(d8.get("covariance_floor", -1)) == COVARIANCE_FLOOR
            and float(d8.get("spectral_cap", -1)) == float(EMCFG["spectral_cap"])
            and d8.get("fit_call") == "m6_plds.fit_plds(Yfit[:, pool], 8, 0.25, 'poisson', {**EMCFG, 'init_params': processed_init}, None)"
            and d8.get("initial_loglik_rule") == "m6_plds._laplace_loglik(Yfit[:, pool], processed_init, 'poisson', 0.25)"
            and d8.get("final_loglik_rule") == "fit['fit_loglik_laplace'] from the same fit call"
            and d8.get("floor_rule") == "max(cfg['ridge'], 1e-10) where cfg['ridge'] defaults to 1e-6 in m6_plds.fit_plds; fixed to 1e-6 for this protocol"
            and d8.get("params_processing") == "copy raw initial params as float64; A=_cap_spectral(A,0.995); Q=_sym_floor(Q,1e-6); V0=_sym_floor(V0,1e-6); C,b,mu0 unchanged (float64)"
            and d8.get("converged_note") == "EMCFG max_iterations=150; converged=False is allowed and recorded; G-EM-MONO checks final_loglik >= initial_loglik - 1e-6 and finite params/spectral radius, not convergence"
        ),
        "d8_nested_init": _canonical_equal(nested_init, nested_init_expected),
        "d8_branches": (
            set(branches.keys()) == branches_expected_keys
            and tuple(branches.get("order", [])) == BRANCH_ORDER
            and int(branches.get("n_branches", -1)) == 5
            and int(branches.get("n_random", -1)) == 4
            and _canonical_equal(branches.get("nested"), nested_expected)
            and _canonical_equal(branches.get("random"), random_expected)
            and _canonical_equal(branches.get("selection"), selection_expected)
            and tuple(branches.get("archive_fields", [])) == BRANCH_ARCHIVE_FIELDS
        ),
        "p1_cells_match_archive": bool(p1_cells_match),
        "p0a_cells_match_archive": bool(p0a_cells_match),
        "gates_keys": set(gates.keys()) == set(GATES_KEYS),
        "gates_nonempty": all(isinstance(gates.get(k), str) and len(gates.get(k, "")) > 0 for k in GATES_KEYS),
        "gate_thresholds": _canonical_equal(proto.get("gate_thresholds"), EXPECTED_GATE_THRESHOLDS),
        "diagnostics": _canonical_equal(proto.get("diagnostics"), EXPECTED_DIAGNOSTICS),
        "reeval_keys": set(reeval.keys()) == {
            "covariance_spectrum", "eval_never_used_for_selection",
            "eval_window_only", "models", "per_branch_eval_recorded_only",
            "predictive_metrics", "risk", "small_budget",
        },
        "reeval_flags": (
            reeval.get("models") == ["model_d4", "d8_selected"]
            and reeval.get("eval_never_used_for_selection") is True
            and reeval.get("eval_window_only") is True
            and reeval.get("per_branch_eval_recorded_only") is True
        ),
        "reeval_covspec": (
            set(covspec.keys()) == {"source", "seed_rule", "eigenvalues", "metrics_keys", "stored_fields"}
            and covspec.get("source") == "p1.joint_prediction_metrics(hist_full, decoder_arr, params, ms, Ps, seed=p1_seed_stream('joint', animal))"
            and covspec.get("seed_rule") == "p1_seed_stream('joint', animal), identical seed for d4 and d8"
            and covspec.get("eigenvalues") == "np.linalg.eigvalsh(np.asarray(cov_pred)) sorted descending (12 values); same for cov_emp"
            and tuple(covspec.get("metrics_keys", [])) == JOINT_METRIC_KEYS
            and covspec.get("stored_fields") == [
                "metrics", "cov_pred_eigenvalues_desc", "cov_emp_eigenvalues_desc",
                "cov_pred_trace", "cov_pred_frobenius", "cov_emp_trace",
                "cov_emp_frobenius", "seed",
            ]
        ),
        "reeval_predictive": (
            pred.get("hist_full") == "Y.astype(float64) full 720 x 40 panel"
            and pred.get("params_aug") == "fit params with C=decoder.W (12 x k) and b=decoder.a (12); decoder from p1._score_subset = p2_obs_scaling.fit_probe_decoders(ms[:440], hist_full[:440], probes, 0.25)"
            and pred.get("filter_series") == "ms, Ps returned by p1._score_subset with n_steps=max(origins)=668"
            and pred.get("pmf_call") == "p2_obs_scaling.single_unit_predictive_pmf(params_aug, ui, ms[r0-1], Ps[r0-1], 0.25, 8, 200, 90601 + oi*7919, 256) for oi in 0..47, ui in 0..11"
            and pred.get("obs_cap") == "obs_idx = minimum(Y[r0:r0+8, probe], 200).astype(int64)"
            and pred.get("nll_rule") == "-log(max(pmf[h, obs_idx[h]], 1e-300))"
            and pred.get("entropy_rule") == "-sum_y p(y) * log(max(p(y), 1e-300))"
            and pred.get("coverage_cdf") == "cdf = cumsum(pmf, axis=1); alpha=(1-c)/2; L=argmax(cdf >= alpha, axis=1); U=argmax(cdf >= 1-alpha, axis=1); covered=(L <= obs_idx) & (obs_idx <= U)"
            and pred.get("coverage_aggregation") == "per-probe per-horizon mean over 48 origins; summaries mean over probes at horizon 4 (h4), horizon 8 (h8), horizons 1..4 (1s_all), horizons 1..8 (2s_all)"
            and tuple(pred.get("coverage_levels", [])) == COVERAGE_LEVELS
            and pred.get("crosscheck_rule") == "computed nll/ent must match p1._score_subset nll/ent arrays with max abs diff <= 1e-12; recorded as crosscheck_max_abs_diff"
        ),
        "reeval_risk": (
            set(riskp.keys()) == {"entropy1_definition", "per_probe_arrays", "risk1_definition", "risk2_definition", "source"}
            and riskp.get("source") == "p1._score_subset(Y, pool, fit) then p1._risk_summary"
            and riskp.get("risk1_definition") == "mean NLL over origins, horizons 1..4, probes"
            and riskp.get("risk2_definition") == "mean NLL over origins, horizons 1..8, probes"
            and riskp.get("entropy1_definition") == "mean predictive entropy over origins, horizons 1..4, probes"
            and tuple(riskp.get("per_probe_arrays", [])) == REPRO_PER_PROBE_FIELDS
        ),
        "reeval_small_budget": (
            sbp.get("applies_to") == ["model_d4", "d8_selected"]
            and tuple(sbp.get("k_grid", [])) == K_GRID
            and tuple(sbp.get("task_ks", [])) == (8, 16)
            and int(sbp.get("full_k", -1)) == 28
            and int(sbp.get("random_reps", -1)) == RANDOM_REPS
            and _canonical_equal(sbp.get("k_lat_by_model"), {"d8_selected": 8, "model_d4": 4})
            and int(sbp.get("riccati_max_steps", -1)) == 16
            and tuple(sbp.get("row_order", [])) == SMALL_ROW_ORDER
            and tuple(sbp.get("row_base_keys", [])) == SMALL_ROW_BASE_KEYS
            and _canonical_equal(sbp.get("row_optional_keys"), {"d8_full_row": ["branch"], "random_rows": ["random_order_seed"]})
            and sbp.get("fit_call") == "m6_plds.fit_plds(Yfit[:, subset], k_lat_of_model, 0.25, 'poisson', dict(EMCFG), np.random.default_rng(seed)) for subset rows; full row reuses the model full fit"
            and sbp.get("score_call") == "p1._score_subset(Y, subset, fit) then p1._risk_summary"
            and _canonical_equal(sbp.get("fit_seed_rule"), {
                "full_d4": "p1_seed_stream('fit', 'full', animal)",
                "full_d8": "selected branch initialization seed: nested -> null, random_<r> -> p0c_seed('init', animal, r)",
                "random": "p1_seed_stream('fit', animal, 'random', rep, k)",
                "task": "p1_seed_stream('fit', animal, 'task', 0, k)",
            })
            and sbp.get("task_order_rule") == "noise=po.effective_noise(Yfit, list(pool), 0.25); w_task=po.build_w_task(A, W, 4); ric_order=po.riccati_greedy_order(full_fit['params'], list(pool), noise, w_task, max_steps=16); task subset for k is tuple(sorted(ric_order[:k])); A and W come from that model's own full fit and decoder W"
            and sbp.get("random_order_rule") == "rseed=p1_seed_stream('rand', animal, rep); order=po.random_nested_order(list(pool), rseed); subset=tuple(sorted(order[:k])) for rep 0,1"
        ),
        "references_nonempty": isinstance(references, dict) and len(references) > 0,
    }

    references_mismatches = []
    if isinstance(references, dict):
        for rel, expected in references.items():
            p = contract.ROOT / rel
            actual = _sha_file(p) if p.is_file() else None
            if actual != expected:
                references_mismatches.append({"path": rel, "expected": expected, "actual": actual})
    checks["references_mismatch_zero"] = len(references_mismatches) == 0

    info = {
        "pass": bool(all(bool(v) for v in checks.values())),
        "checks": checks,
        "independence_checks": ind_checks,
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
        "independence_checks": info["independence_checks"],
        "references_count": info["references_count"],
        "references_mismatch_count": info["references_mismatch_count"],
        "protocol_sha256": info["protocol_physical_sha256"],
        "animals": list(ANIMALS),
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    _require(info["pass"], f"protocol checks failed: {info['checks']}")
    return out


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_air(proto: dict, animal: str) -> dict:
    p1_proto, p1_info = p1.load_protocol()
    _require(bool(p1_info.get("pass")), f"P1 protocol failed: {animal}")
    loaded = p1.load_animal_counts(p1_proto, animal)
    Y = np.asarray(loaded["Y"], dtype=np.int64)
    source = loaded["source"]
    p1_cell = _archive_p1_cell(animal)
    p0a_cell = _archive_p0a_cell(animal)
    p0b_cell = _archive_p0b_cell(animal)
    counts_sha_recomputed = _sha256_bytes(np.ascontiguousarray(Y.astype("<i8")).tobytes())
    arch_sha = p1_cell["source"]["counts_sha256"]
    proto_sha = proto["model"]["d8"]["p1_cells"][animal]["counts_sha256"]
    source_checks = {
        "counts_sha256_loaded_source": source["counts_sha256"] == arch_sha,
        "counts_sha256_recomputed": counts_sha_recomputed == arch_sha,
        "counts_sha256_protocol": proto_sha == arch_sha,
        "counts_shape": (
            tuple(Y.shape) == (TOTAL_BINS, 40)
            and tuple(source["counts_shape"]) == (TOTAL_BINS, 40)
            and tuple(p1_cell["source"]["counts_shape"]) == (TOTAL_BINS, 40)
        ),
        "window": (
            list(source["window_s_half_open"]) == EXPECTED_WINDOWS[animal]
            and list(p1_cell["source"]["window_s_half_open"]) == EXPECTED_WINDOWS[animal]
        ),
        "probes": (
            tuple(source["probe_indices"]) == PROBES
            and tuple(p1_cell["source"]["probe_indices"]) == PROBES
            and tuple(proto["animals"][animal]["probe_indices"]) == PROBES
        ),
        "pool": (
            tuple(source["pool_indices"]) == POOL
            and tuple(p1_cell["source"]["pool_indices"]) == POOL
            and tuple(proto["animals"][animal]["pool_indices"]) == POOL
        ),
        "p1_cell_source_matches_loaded": _canonical_equal(p1_cell["source"], source),
        "p0a_cell_counts_sha": p0a_cell["source"]["counts_sha256"] == arch_sha,
        "p0a_cell_shape_window": (
            tuple(p0a_cell["source"]["counts_shape"]) == (TOTAL_BINS, 40)
            and list(p0a_cell["source"]["window_s_half_open"]) == EXPECTED_WINDOWS[animal]
        ),
        "p0b_cell_counts_sha": p0b_cell["source"]["counts_sha256"] == arch_sha,
        "p0b_cell_shape_window": (
            tuple(p0b_cell["source"]["counts_shape"]) == (TOTAL_BINS, 40)
            and list(p0b_cell["source"]["window_s_half_open"]) == EXPECTED_WINDOWS[animal]
        ),
        "protocol_animal_metadata": _canonical_equal(
            proto["animals"][animal],
            {
                "subject": animal,
                "lab": source["lab"],
                "eid": source["eid"],
                "pid": source["pid"],
                "window_s_half_open": source["window_s_half_open"],
                "all_m3_windows_s_half_open": source["all_m3_windows_s_half_open"],
                "probe_indices": source["probe_indices"],
                "pool_indices": source["pool_indices"],
                "counts_shape": source["counts_shape"],
            }
        ),
    }
    return {
        "Y": Y,
        "source": source,
        "transport": loaded["transport"],
        "gdata_checks": loaded["gdata_checks"],
        "p1_protocol_pass": bool(p1_info.get("pass")),
        "p1_cell": p1_cell,
        "p0a_cell": p0a_cell,
        "p0b_cell": p0b_cell,
        "source_checks": source_checks,
    }


# ---------------------------------------------------------------------------
# Model fitting, initialization, diagnostics
# ---------------------------------------------------------------------------


def _fit_summary(fit: Any) -> dict:
    return p1._fit_summary(fit)


def _fit_d4(Yfit: np.ndarray, subset: tuple[int, ...] | list[int], seed: int):
    return p1._refit(Yfit, subset, int(seed))


def _refit_k(Yfit: np.ndarray, subset: tuple[int, ...] | list[int], k_lat: int, seed: int):
    if int(k_lat) == K_LAT_LOW:
        return p1._refit(Yfit, subset, int(seed))
    fit = m6.fit_plds(
        np.asarray(Yfit[:, list(subset)], dtype=np.float64),
        int(k_lat),
        DT,
        "poisson",
        dict(EMCFG),
        np.random.default_rng(int(seed)),
    )
    _require(fit is not None and "params" in fit, "fit_plds failed")
    return fit


def _nested_params(d4_params: dict) -> dict:
    A4 = np.asarray(d4_params["A"], dtype=np.float64)
    Q4 = np.asarray(d4_params["Q"], dtype=np.float64)
    C4 = np.asarray(d4_params["C"], dtype=np.float64)
    b4 = np.asarray(d4_params["b"], dtype=np.float64)
    mu0_4 = np.asarray(d4_params["mu0"], dtype=np.float64)
    V0_4 = np.asarray(d4_params["V0"], dtype=np.float64)
    _require(A4.shape == (K_LAT_LOW, K_LAT_LOW), f"d4 A shape: {A4.shape}")
    _require(Q4.shape == (K_LAT_LOW, K_LAT_LOW), f"d4 Q shape: {Q4.shape}")
    _require(C4.shape == (len(POOL), K_LAT_LOW), f"d4 C shape: {C4.shape}")
    _require(b4.shape == (len(POOL),), f"d4 b shape: {b4.shape}")
    _require(mu0_4.shape == (K_LAT_LOW,), f"d4 mu0 shape: {mu0_4.shape}")
    _require(V0_4.shape == (K_LAT_LOW, K_LAT_LOW), f"d4 V0 shape: {V0_4.shape}")
    z44 = np.zeros((4, 4), dtype=np.float64)
    A8 = np.block([[A4, z44], [z44, z44]])
    Q8 = np.block([[Q4, z44], [z44, z44]])
    V0_8 = np.block([[V0_4, z44], [z44, z44]])
    C8 = np.hstack([C4, np.zeros((C4.shape[0], 4), dtype=np.float64)])
    b8 = b4.copy()
    mu0_8 = np.concatenate([mu0_4, np.zeros(4, dtype=np.float64)])
    processed = {
        "A": m6._cap_spectral(A8, float(EMCFG["spectral_cap"])),
        "Q": m6._sym_floor(Q8, COVARIANCE_FLOOR),
        "C": np.asarray(C8, dtype=np.float64),
        "b": np.asarray(b8, dtype=np.float64),
        "mu0": np.asarray(mu0_8, dtype=np.float64),
        "V0": m6._sym_floor(V0_8, COVARIANCE_FLOOR),
    }
    return processed


def _random_init_params(Yfit: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(int(seed))
    raw = m6.initialize(
        np.asarray(Yfit[:, list(POOL)], dtype=np.float64),
        K_LAT_HIGH,
        DT,
        "jitter",
        rng,
    )
    processed = {
        k: np.asarray(raw[k], dtype=np.float64).copy() for k in MODEL_KEYS
    }
    processed["A"] = m6._cap_spectral(processed["A"], float(EMCFG["spectral_cap"]))
    processed["Q"] = m6._sym_floor(processed["Q"], COVARIANCE_FLOOR)
    processed["V0"] = m6._sym_floor(processed["V0"], COVARIANCE_FLOOR)
    return processed


def _fit_d8_branch(Yfit: np.ndarray, processed_init: dict):
    return m6.fit_plds(
        np.asarray(Yfit[:, list(POOL)], dtype=np.float64),
        K_LAT_HIGH,
        DT,
        "poisson",
        {**EMCFG, "init_params": processed_init},
        None,
    )


def _rank_metrics(fit: Any) -> dict:
    params = fit["params"]
    A = np.asarray(params["A"], dtype=np.float64)
    Q = np.asarray(params["Q"], dtype=np.float64)
    C = np.asarray(params["C"], dtype=np.float64)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    sA = np.linalg.svd(A, compute_uv=False)
    sC = np.linalg.svd(C, compute_uv=False)
    denA = float(sA[0] ** 2) if sA.size > 0 else 0.0
    denC = float(sC[0] ** 2) if sC.size > 0 else 0.0
    stable_rank_A = float(np.sum(A * A) / denA) if denA > 1e-30 else 0.0
    stable_rank_C = float(np.sum(C * C) / denC) if denC > 1e-30 else 0.0
    Q_floor = m6._sym_floor(Q, LYAPUNOV_Q_FLOOR)
    P_inf = m6._sym(solve_discrete_lyapunov(A, Q_floor))
    trP = float(np.trace(P_inf))
    trP2 = float(np.trace(P_inf @ P_inf))
    effective_state_rank = float((trP * trP) / trP2) if trP2 > 1e-30 else 0.0
    degenerate = bool(rho < DEGENERATE_RHO_THRESHOLD)
    return {
        "stable_rank_A": stable_rank_A,
        "stable_rank_C": stable_rank_C,
        "effective_state_rank": effective_state_rank,
        "degenerate": degenerate,
    }


def _mechanical_selection(branches: list[dict]) -> dict:
    _require(len(branches) > 0, "no branches for selection")
    max_ll = float(max(float(b["final_loglik"]) for b in branches))
    tie = [
        b for b in branches
        if (max_ll - float(b["final_loglik"])) <= SELECTION_TIE_TOL
    ]
    selected = min(
        tie,
        key=lambda b: (int(b["rep"]), int(b["em_iterations"]), str(b["branch"])),
    )
    ranking_recs = sorted(
        branches,
        key=lambda b: (
            -float(b["final_loglik"]),
            int(b["rep"]),
            int(b["em_iterations"]),
            str(b["branch"]),
        ),
    )
    return {
        "selected": str(selected["branch"]),
        "tie_candidates": [str(b["branch"]) for b in tie],
        "ranking": [str(b["branch"]) for b in ranking_recs],
        "max_final_loglik": max_ll,
    }


# ---------------------------------------------------------------------------
# Re-evaluation helpers
# ---------------------------------------------------------------------------


def _small_row_key(row: dict) -> str:
    strategy = str(row["strategy"])
    if strategy == "full":
        return "full"
    if strategy == "task":
        return f"task_{int(row['k'])}"
    return f"random_{int(row['rep'])}_{int(row['k'])}"


def _small_budget_model(
    animal: str,
    Y: np.ndarray,
    Yfit: np.ndarray,
    fit: Any,
    score: dict,
    risk: dict,
    fit_summary: dict,
    full_seed: Any,
    k_lat: int,
    noise: np.ndarray,
    branch_label: str | None = None,
) -> dict:
    t0 = time.time()
    full_params = fit["params"]
    decoder_arr = {
        "a": np.asarray(score["decoder"]["a"], dtype=np.float64),
        "W": np.asarray(score["decoder"]["W"], dtype=np.float64),
    }
    w_task = po.build_w_task(
        np.asarray(full_params["A"], dtype=np.float64),
        decoder_arr["W"],
        H1S,
    )
    ric_order = po.riccati_greedy_order(
        full_params,
        list(POOL),
        noise,
        w_task,
        max_steps=16,
    )
    ric_order = [int(u) for u in ric_order]
    _require(len(ric_order) == 16, f"riccati order length: {len(ric_order)}")
    _require(len(set(ric_order)) == 16, "riccati order duplicate")
    _require(set(ric_order).issubset(set(POOL)), "riccati order outside pool")

    full_row = {
        "strategy": "full",
        "rep": 0,
        "k": 28,
        "subset": list(POOL),
        "seed": full_seed,
        **fit_summary,
        "risk1_per_probe": [float(x) for x in risk["risk1_per_probe"]],
        "risk2_per_probe": [float(x) for x in risk["risk2_per_probe"]],
        "entropy1_per_probe": [float(x) for x in risk["entropy1_per_probe"]],
        "risk1_mean": float(risk["risk1_mean"]),
        "risk2_mean": float(risk["risk2_mean"]),
        "entropy1_mean": float(risk["entropy1_mean"]),
        "nll_finite": bool(risk["nll_finite"]),
        "entropy_finite": bool(risk["entropy_finite"]),
    }
    if branch_label is not None:
        full_row["branch"] = str(branch_label)
    rows = [full_row]
    task_subsets = {}
    for k in (8, 16):
        subset = tuple(sorted(int(u) for u in ric_order[:k]))
        task_subsets[str(k)] = list(subset)
        seed = int(p1._seed_stream("fit", animal, "task", 0, k))
        fit_k = _refit_k(Yfit, subset, k_lat, seed)
        sc_k = p1._score_subset(Y, subset, fit_k)
        rs_k = p1._risk_summary(sc_k)
        rows.append({
            "strategy": "task",
            "rep": 0,
            "k": int(k),
            "subset": list(subset),
            "seed": int(seed),
            **_fit_summary(fit_k),
            **rs_k,
        })
    for rep in range(RANDOM_REPS):
        rseed = int(p1._seed_stream("rand", animal, rep))
        order = po.random_nested_order(list(POOL), rseed)
        for k in (8, 16):
            subset = tuple(sorted(int(u) for u in order[:k]))
            seed = int(p1._seed_stream("fit", animal, "random", rep, k))
            fit_k = _refit_k(Yfit, subset, k_lat, seed)
            sc_k = p1._score_subset(Y, subset, fit_k)
            rs_k = p1._risk_summary(sc_k)
            rows.append({
                "strategy": "random",
                "rep": int(rep),
                "k": int(k),
                "subset": list(subset),
                "seed": int(seed),
                **_fit_summary(fit_k),
                **rs_k,
                "random_order_seed": int(rseed),
            })
    _require(
        tuple(_small_row_key(r) for r in rows) == SMALL_ROW_ORDER,
        f"small budget row order: {[_small_row_key(r) for r in rows]}",
    )
    out = {
        "k_grid": list(K_GRID),
        "random_reps": RANDOM_REPS,
        "riccati_order": ric_order,
        "task_subsets": task_subsets,
        "rows": rows,
        "seconds": float(time.time() - t0),
    }
    if branch_label is not None:
        out["branch"] = str(branch_label)
    return out


def _coverage_eval(
    animal: str,
    Y: np.ndarray,
    score: dict,
    fit: Any,
    risk: dict,
) -> dict:
    t0 = time.time()
    params_aug = {
        k: np.asarray(fit["params"][k], dtype=np.float64).copy()
        for k in MODEL_KEYS if k in fit["params"]
    }
    params_aug["C"] = np.asarray(score["decoder"]["W"], dtype=np.float64)
    params_aug["b"] = np.asarray(score["decoder"]["a"], dtype=np.float64)
    _require(set(params_aug.keys()) == set(MODEL_KEYS), "params_aug keys mismatch")
    ms = np.asarray(score["ms"], dtype=np.float64)
    Ps = np.asarray(score["Ps"], dtype=np.float64)
    n_origins = len(ORIGINS)
    m_probes = len(PROBES)
    nll_c = np.empty((n_origins, HORIZON, m_probes), dtype=np.float64)
    ent_c = np.empty((n_origins, HORIZON, m_probes), dtype=np.float64)
    cov = {
        str(level): np.zeros((n_origins, HORIZON, m_probes), dtype=bool)
        for level in COVERAGE_LEVELS
    }
    obs_y = np.asarray(Y, dtype=np.int64)
    for oi, r0 in enumerate(ORIGINS):
        r0 = int(r0)
        seed = int(MC_SEED_BASE + oi * MC_SEED_STRIDE)
        obs = obs_y[r0:r0 + HORIZON]
        capped = np.minimum(obs, N_GRID).astype(np.int64)
        for ui, j in enumerate(PROBES):
            pmf = p2.single_unit_predictive_pmf(
                params_aug,
                ui,
                ms[r0 - 1],
                Ps[r0 - 1],
                DT,
                HORIZON,
                N_GRID,
                seed,
                MC_DRAWS,
            )
            pmf = np.asarray(pmf, dtype=np.float64)
            _require(pmf.shape == (HORIZON, N_GRID + 1), f"pmf shape: {pmf.shape}")
            obs_idx = capped[:, int(j)]
            h_idx = np.arange(HORIZON)
            nll_c[oi, :, ui] = -np.log(np.maximum(pmf[h_idx, obs_idx], NLL_FLOOR))
            ent_c[oi, :, ui] = -np.sum(
                np.where(
                    pmf > 0.0,
                    pmf * np.log(np.maximum(pmf, ENTROPY_FLOOR)),
                    0.0,
                ),
                axis=1,
            )
            cdf = np.cumsum(pmf, axis=1)
            for level in COVERAGE_LEVELS:
                alpha = (1.0 - float(level)) / 2.0
                L = np.argmax(cdf >= alpha, axis=1)
                U = np.argmax(cdf >= 1.0 - alpha, axis=1)
                cov[str(level)][oi, :, ui] = (L <= obs_idx) & (obs_idx <= U)

    score_nll = np.asarray(score["nll"], dtype=np.float64)
    score_ent = np.asarray(score["ent"], dtype=np.float64)
    nll_diff = float(np.max(np.abs(nll_c - score_nll)))
    ent_diff = float(np.max(np.abs(ent_c - score_ent)))
    crosscheck_max = float(max(nll_diff, ent_diff))
    summary_by_level = {}
    per_probe_by_level = {}
    for level in COVERAGE_LEVELS:
        key = str(level)
        mean_h = cov[key].mean(axis=0)
        pp = {
            "h4": [float(x) for x in mean_h[H1S - 1]],
            "h8": [float(x) for x in mean_h[H2S - 1]],
            "1s_all": [float(x) for x in mean_h[:H1S].mean(axis=0)],
            "2s_all": [float(x) for x in mean_h.mean(axis=0)],
        }
        per_probe_by_level[key] = pp
        summary_by_level[key] = {k: float(np.mean(v)) for k, v in pp.items()}
    return {
        "levels": list(COVERAGE_LEVELS),
        "summary_by_level": summary_by_level,
        "per_probe_by_level": per_probe_by_level,
        "crosscheck_nll_max_abs_diff": nll_diff,
        "crosscheck_ent_max_abs_diff": ent_diff,
        "crosscheck_max_abs_diff": crosscheck_max,
        "crosscheck_tol": CROSSCHECK_TOL,
        "crosscheck_pass": bool(crosscheck_max <= CROSSCHECK_TOL),
        "nll_finite": bool(risk["nll_finite"]) and bool(np.isfinite(nll_c).all()),
        "entropy_finite": bool(risk["entropy_finite"]) and bool(np.isfinite(ent_c).all()),
        "seconds": float(time.time() - t0),
    }


def _covspec_eval(
    animal: str,
    hist_full: np.ndarray,
    score: dict,
    fit: Any,
) -> dict:
    decoder_arr = {
        "a": np.asarray(score["decoder"]["a"], dtype=np.float64),
        "W": np.asarray(score["decoder"]["W"], dtype=np.float64),
    }
    seed = int(p1._seed_stream("joint", animal))
    joint = p1.joint_prediction_metrics(
        hist_full,
        decoder_arr,
        fit["params"],
        np.asarray(score["ms"], dtype=np.float64),
        np.asarray(score["Ps"], dtype=np.float64),
        seed,
    )
    cov_pred = np.asarray(joint["cov_pred"], dtype=np.float64)
    cov_emp = np.asarray(joint["cov_emp"], dtype=np.float64)
    eig_pred = np.sort(np.linalg.eigvalsh(cov_pred))[::-1]
    eig_emp = np.sort(np.linalg.eigvalsh(cov_emp))[::-1]
    return {
        "metrics": {k: float(joint["metrics"][k]) for k in JOINT_METRIC_KEYS},
        "cov_pred_eigenvalues_desc": [float(x) for x in eig_pred],
        "cov_emp_eigenvalues_desc": [float(x) for x in eig_emp],
        "cov_pred_trace": float(np.trace(cov_pred)),
        "cov_pred_frobenius": float(np.linalg.norm(cov_pred, ord="fro")),
        "cov_emp_trace": float(np.trace(cov_emp)),
        "cov_emp_frobenius": float(np.linalg.norm(cov_emp, ord="fro")),
        "seed": seed,
    }


def _compare_small_budget(recomputed_rows: list[dict], archived_rows: list[dict]) -> dict:
    exact_mismatches = []
    float_max_by_field = {
        f: 0.0 for f in (
            "fit_loglik_laplace", "spectral_radius_A", "risk1_mean",
            "risk2_mean", "entropy1_mean", "risk1_per_probe",
            "risk2_per_probe", "entropy1_per_probe",
        )
    }
    if len(recomputed_rows) != len(archived_rows):
        exact_mismatches.append({
            "row": -1, "field": "row_count",
            "recomputed": len(recomputed_rows), "archived": len(archived_rows),
        })
    for i, (r, a) in enumerate(zip(recomputed_rows, archived_rows)):
        for f in ("strategy", "rep", "k"):
            if not _canonical_equal(r.get(f), a.get(f)):
                exact_mismatches.append({
                    "row": i, "field": f,
                    "recomputed": r.get(f), "archived": a.get(f),
                })
        for f in REPRO_SMALL_BUDGET_FIELDS:
            if f not in r or f not in a:
                exact_mismatches.append({
                    "row": i, "field": f,
                    "recomputed_has": f in r, "archived_has": f in a,
                })
                continue
            if f in (
                "subset", "seed", "em_iterations", "converged",
                "params_finite", "nll_finite", "entropy_finite",
            ):
                if not _canonical_equal(r[f], a[f]):
                    exact_mismatches.append({
                        "row": i, "field": f,
                        "recomputed": r[f], "archived": a[f],
                    })
            else:
                if f.endswith("_per_probe"):
                    diff = float(np.max(np.abs(
                        np.asarray(r[f], dtype=np.float64) - np.asarray(a[f], dtype=np.float64)
                    )))
                else:
                    diff = abs(float(r[f]) - float(a[f]))
                float_max_by_field[f] = max(float_max_by_field[f], diff)
        if str(a.get("strategy")) == "random":
            if "random_order_seed" not in r or "random_order_seed" not in a:
                exact_mismatches.append({
                    "row": i, "field": "random_order_seed",
                    "recomputed_has": "random_order_seed" in r,
                    "archived_has": "random_order_seed" in a,
                })
            elif not _canonical_equal(r["random_order_seed"], a["random_order_seed"]):
                exact_mismatches.append({
                    "row": i, "field": "random_order_seed",
                    "recomputed": r["random_order_seed"],
                    "archived": a["random_order_seed"],
                })
    max_abs_diff = float(max(float_max_by_field.values())) if float_max_by_field else 0.0
    return {
        "exact_mismatch_count": len(exact_mismatches),
        "exact_mismatches": exact_mismatches[:20],
        "float_max_abs_diff_by_field": float_max_by_field,
        "max_abs_diff": max_abs_diff,
        "tol": REPRO_TOL,
        "pass": bool(len(exact_mismatches) == 0 and max_abs_diff <= REPRO_TOL),
    }


def _repro_d4(
    animal: str,
    archived_cell: dict,
    model_d4: dict,
    small_budget: dict,
) -> dict:
    arch = archived_cell["model_full"]
    arch_risk = archived_cell["risk"]["full"]
    risk = model_d4["risk"]
    full_exact = {
        "seed": int(model_d4["seed"]) == int(arch["seed"]),
        "em_iterations": int(model_d4["em_iterations"]) == int(arch["em_iterations"]),
        "converged": bool(model_d4["converged"]) == bool(arch["converged"]),
        "params_finite": bool(model_d4["params_finite"]) is True and bool(arch["params_finite"]) is True,
        "nll_finite": bool(risk["nll_finite"]) is True and bool(arch_risk["nll_finite"]) is True,
        "entropy_finite": bool(risk["entropy_finite"]) is True and bool(arch_risk["entropy_finite"]) is True,
    }
    full_float = {
        "fit_loglik_laplace": abs(float(model_d4["fit_loglik_laplace"]) - float(arch["fit_loglik_laplace"])),
        "spectral_radius_A": abs(float(model_d4["spectral_radius_A"]) - float(arch["spectral_radius_A"])),
        "risk1_mean": abs(float(risk["risk1_mean"]) - float(arch_risk["risk1_mean"])),
        "risk2_mean": abs(float(risk["risk2_mean"]) - float(arch_risk["risk2_mean"])),
        "entropy1_mean": abs(float(risk["entropy1_mean"]) - float(arch_risk["entropy1_mean"])),
    }
    per_probe = {}
    for field in REPRO_PER_PROBE_FIELDS:
        diff = np.abs(
            np.asarray(risk[field], dtype=np.float64)
            - np.asarray(arch_risk[field], dtype=np.float64)
        )
        per_probe[field] = float(np.max(diff))
    small = _compare_small_budget(
        small_budget["rows"],
        archived_cell["small_budget"]["rows"],
    )
    full_pass = bool(
        all(bool(v) for v in full_exact.values())
        and all(float(v) <= REPRO_TOL for v in full_float.values())
        and all(float(v) <= REPRO_TOL for v in per_probe.values())
    )
    return {
        "animal": animal,
        "full_exact": full_exact,
        "full_float_abs_diff": full_float,
        "full_float_tol": REPRO_TOL,
        "per_probe_max_abs_diff": per_probe,
        "per_probe_tol": REPRO_TOL,
        "small_budget": small,
        "pass": bool(full_pass and small["pass"]),
    }


def _pair_diff(a: float, b: float) -> dict:
    return {
        "d4": float(a),
        "d8": float(b),
        "d8_minus_d4": float(b) - float(a),
    }


def _build_comparison(
    model_d4: dict,
    d8_selected: dict,
    d4_cov: dict,
    d8_cov: dict,
    d4_covspec: dict,
    d8_covspec: dict,
    d4_sb: dict,
    d8_sb: dict,
) -> dict:
    d4_risk = model_d4["risk"]
    d8_risk = d8_selected["risk"]
    scalar = {
        "fit_loglik_laplace": _pair_diff(
            model_d4["fit_loglik_laplace"], d8_selected["fit_loglik_laplace"]
        ),
        "spectral_radius_A": _pair_diff(
            model_d4["spectral_radius_A"], d8_selected["spectral_radius_A"]
        ),
        "stable_rank_A": _pair_diff(
            model_d4["stable_rank_A"], d8_selected["stable_rank_A"]
        ),
        "stable_rank_C": _pair_diff(
            model_d4["stable_rank_C"], d8_selected["stable_rank_C"]
        ),
        "effective_state_rank": _pair_diff(
            model_d4["effective_state_rank"], d8_selected["effective_state_rank"]
        ),
        "risk1_mean": _pair_diff(d4_risk["risk1_mean"], d8_risk["risk1_mean"]),
        "risk2_mean": _pair_diff(d4_risk["risk2_mean"], d8_risk["risk2_mean"]),
        "entropy1_mean": _pair_diff(d4_risk["entropy1_mean"], d8_risk["entropy1_mean"]),
    }
    discrete = {
        "em_iterations": {
            "d4": int(model_d4["em_iterations"]),
            "d8": int(d8_selected["em_iterations"]),
        },
        "converged": {
            "d4": bool(model_d4["converged"]),
            "d8": bool(d8_selected["converged"]),
        },
        "degenerate": {
            "d4": bool(model_d4["degenerate"]),
            "d8": bool(d8_selected["degenerate"]),
        },
    }
    coverage = {}
    for level in COVERAGE_LEVELS:
        key = str(level)
        coverage[key] = {
            m: _pair_diff(
                d4_cov["summary_by_level"][key][m],
                d8_cov["summary_by_level"][key][m],
            )
            for m in ("h4", "h8", "1s_all", "2s_all")
        }
    covspec = {
        m: _pair_diff(
            d4_covspec["metrics"][m], d8_covspec["metrics"][m]
        )
        for m in JOINT_METRIC_KEYS
    }
    d4_rows = {_small_row_key(r): r for r in d4_sb["rows"]}
    d8_rows = {_small_row_key(r): r for r in d8_sb["rows"]}
    sb_rows = {}
    for key in SMALL_ROW_ORDER:
        r4 = d4_rows[key]
        r8 = d8_rows[key]
        sb_rows[key] = {
            "d4_risk1_mean": float(r4["risk1_mean"]),
            "d8_risk1_mean": float(r8["risk1_mean"]),
            "d8_minus_d4_risk1_mean": float(r8["risk1_mean"]) - float(r4["risk1_mean"]),
            "d4_risk2_mean": float(r4["risk2_mean"]),
            "d8_risk2_mean": float(r8["risk2_mean"]),
            "d8_minus_d4_risk2_mean": float(r8["risk2_mean"]) - float(r4["risk2_mean"]),
            "d4_entropy1_mean": float(r4["entropy1_mean"]),
            "d8_entropy1_mean": float(r8["entropy1_mean"]),
            "d8_minus_d4_entropy1_mean": float(r8["entropy1_mean"]) - float(r4["entropy1_mean"]),
            "d4_fit_loglik_laplace": float(r4["fit_loglik_laplace"]),
            "d8_fit_loglik_laplace": float(r8["fit_loglik_laplace"]),
            "d8_minus_d4_fit_loglik_laplace": (
                float(r8["fit_loglik_laplace"]) - float(r4["fit_loglik_laplace"])
            ),
            "d4_subset": list(r4["subset"]),
            "d8_subset": list(r8["subset"]),
            "subset_equal": _canonical_equal(r4["subset"], r8["subset"]),
        }
    return {
        "scalar": scalar,
        "discrete": discrete,
        "coverage": coverage,
        "covspec": covspec,
        "small_budget": {
            "rows": sb_rows,
            "riccati_order": {
                "d4": list(d4_sb["riccati_order"]),
                "d8": list(d8_sb["riccati_order"]),
                "equal": _canonical_equal(d4_sb["riccati_order"], d8_sb["riccati_order"]),
            },
        },
    }


# ---------------------------------------------------------------------------
# Animal cell
# ---------------------------------------------------------------------------


def _existing_cell_usable(animal: str) -> dict | None:
    path = _cell_path(animal)
    if not path.is_file():
        return None
    try:
        cell = json.loads(path.read_text())
    except Exception:
        return None
    if not isinstance(cell, dict):
        return None
    gates = cell.get("gates")
    if (
        cell.get("schema") == CELL_SCHEMA
        and cell.get("animal") == animal
        and cell.get("protocol_sha256") == PROTOCOL_SHA256
        and cell.get("protocol_recalculated_sha256") == PROTOCOL_SHA256
        and cell.get("design_doc_sha256") == DESIGN_DOC_SHA256
        and cell.get("scored") is False
        and cell.get("promotion") == "none"
        and isinstance(gates, dict)
        and set(gates.keys()) == set(GATES_KEYS)
    ):
        return cell
    return None


def run_animal_cell(animal: str) -> dict:
    _require(animal in ANIMALS, f"unknown animal: {animal}")
    t_start = time.time()
    existing = _existing_cell_usable(animal)
    if existing is not None:
        out = {
            "animal": animal,
            "status": "skipped_existing_cell",
            "path": f"{CELL_DIR}/{animal}_p0c_high_dim_repair_cell.json",
            "seconds": float(existing.get("seconds", 0.0)),
        }
        print(json.dumps(out, sort_keys=True))
        return existing

    proto, proto_info = verify_protocol()
    _require(bool(proto_info["pass"]), f"P0-C protocol failed: {proto_info['checks']}")
    loaded = _load_air(proto, animal)
    Y = loaded["Y"]
    hist_full = Y.astype(np.float64)
    Yfit = hist_full[:FIT_BINS].copy()
    source_checks = loaded["source_checks"]
    p1_cell = loaded["p1_cell"]

    # --- d=4 full-pool baseline -------------------------------------------------
    full_seed = int(p1._seed_stream("fit", "full", animal))
    t0 = time.time()
    d4_fit = _fit_d4(Yfit, POOL, full_seed)
    d4_fit_seconds = float(time.time() - t0)
    t0 = time.time()
    d4_score = p1._score_subset(Y, POOL, d4_fit)
    d4_risk = p1._risk_summary(d4_score)
    d4_score_seconds = float(time.time() - t0)
    d4_fit_summary = _fit_summary(d4_fit)
    d4_rank = _rank_metrics(d4_fit)
    model_d4 = {
        "k_lat": K_LAT_LOW,
        "seed": int(full_seed),
        "fit_seconds": d4_fit_seconds,
        **d4_fit_summary,
        **d4_rank,
        "risk": d4_risk,
    }
    noise = po.effective_noise(Yfit, list(POOL), DT)

    # --- d=4 re-evaluation (eval window only; never used for selection) ----------
    d4_cov = _coverage_eval(animal, Y, d4_score, d4_fit, d4_risk)
    d4_covspec = _covspec_eval(animal, hist_full, d4_score, d4_fit)
    d4_sb = _small_budget_model(
        animal, Y, Yfit, d4_fit, d4_score, d4_risk, d4_fit_summary,
        int(full_seed), K_LAT_LOW, noise, branch_label=None,
    )
    repro = _repro_d4(animal, p1_cell, model_d4, d4_sb)

    # --- d=8 five-branch fit (fit-window selection only) ------------------------
    d8_branches = []
    branch_fits = {}
    branch_scores = {}
    branch_risks = {}
    for label in BRANCH_ORDER:
        t_branch = time.time()
        if label == "nested":
            rep = -1
            init_method = "nested"
            seed = None
            processed_init = _nested_params(d4_fit["params"])
        else:
            rep = int(label.split("_")[1])
            init_method = "jitter"
            seed = int(_p0c_seed("init", animal, rep))
            processed_init = _random_init_params(Yfit, seed)
        initial_loglik = float(
            m6._laplace_loglik(
                np.asarray(Yfit[:, list(POOL)], dtype=np.float64),
                processed_init,
                "poisson",
                DT,
            )
        )
        fit = _fit_d8_branch(Yfit, processed_init)
        fit_seconds = float(time.time() - t_branch)
        fit_summary = _fit_summary(fit)
        rank = _rank_metrics(fit)
        final_loglik = float(fit_summary["fit_loglik_laplace"])
        sc_b = p1._score_subset(Y, POOL, fit)
        rs_b = p1._risk_summary(sc_b)
        branch_fits[label] = fit
        branch_scores[label] = sc_b
        branch_risks[label] = rs_b
        rec = {
            "branch": label,
            "rep": int(rep),
            "init_method": init_method,
            "seed": seed,
            "initial_loglik": initial_loglik,
            "final_loglik": final_loglik,
            "loglik_delta": float(final_loglik - initial_loglik),
            "em_iterations": int(fit_summary["em_iterations"]),
            "converged": bool(fit_summary["converged"]),
            "spectral_radius_A": float(fit_summary["spectral_radius_A"]),
            "params_finite": bool(fit_summary["params_finite"]),
            "stable_rank_A": float(rank["stable_rank_A"]),
            "stable_rank_C": float(rank["stable_rank_C"]),
            "effective_state_rank": float(rank["effective_state_rank"]),
            "degenerate": bool(rank["degenerate"]),
            "fit_seconds": fit_seconds,
            "eval_recorded_only": {
                "selection_never_uses_eval": True,
                "risk": rs_b,
            },
        }
        d8_branches.append(rec)

    selection = _mechanical_selection(d8_branches)
    selected_branch = selection["selected"]
    ranking = selection["ranking"]
    tie_labels = selection["tie_candidates"]
    selected_rec = next(b for b in d8_branches if b["branch"] == selected_branch)
    selected_fit = branch_fits[selected_branch]
    selected_score = branch_scores[selected_branch]
    selected_risk = branch_risks[selected_branch]
    selected_summary = _fit_summary(selected_fit)
    d8_selected = {
        "branch": selected_branch,
        "k_lat": K_LAT_HIGH,
        "seed": selected_rec["seed"],
        "init_method": selected_rec["init_method"],
        **selected_summary,
        "stable_rank_A": float(selected_rec["stable_rank_A"]),
        "stable_rank_C": float(selected_rec["stable_rank_C"]),
        "effective_state_rank": float(selected_rec["effective_state_rank"]),
        "degenerate": bool(selected_rec["degenerate"]),
        "fit_seconds": float(selected_rec["fit_seconds"]),
        "risk": selected_risk,
    }

    # --- d=8 selected re-evaluation (eval window only) --------------------------
    d8_cov = _coverage_eval(animal, Y, selected_score, selected_fit, selected_risk)
    d8_covspec = _covspec_eval(animal, hist_full, selected_score, selected_fit)
    d8_sb = _small_budget_model(
        animal, Y, Yfit, selected_fit, selected_score, selected_risk,
        selected_summary, selected_rec["seed"], K_LAT_HIGH, noise,
        branch_label=selected_branch,
    )

    comparison = _build_comparison(
        model_d4, d8_selected, d4_cov, d8_cov, d4_covspec, d8_covspec,
        d4_sb, d8_sb,
    )

    # --- Gates ----------------------------------------------------------------
    g_proto = bool(proto_info["pass"])
    gdata_checks = loaded["gdata_checks"]
    gdata_all = bool(
        loaded["p1_protocol_pass"]
        and all(bool(v) for v in gdata_checks.values())
    )
    source_all = bool(all(bool(v) for v in source_checks.values()))
    g_data = bool(gdata_all and source_all)
    g_repro = bool(repro["pass"])

    nested_rec = d8_branches[BRANCH_ORDER.index("nested")]
    d4_ll = float(d4_fit_summary["fit_loglik_laplace"])
    nested_init_diff = abs(float(nested_rec["initial_loglik"]) - d4_ll)
    nested_final_minus_d4 = float(nested_rec["final_loglik"]) - d4_ll
    g_nest = bool(
        nested_rec["branch"] == "nested"
        and int(nested_rec["rep"]) == -1
        and nested_init_diff <= NEST_TOL
        and nested_final_minus_d4 >= -NEST_TOL
    )
    nest_details = {
        "d4_fit_loglik_laplace": d4_ll,
        "nested_initial_loglik": float(nested_rec["initial_loglik"]),
        "nested_final_loglik": float(nested_rec["final_loglik"]),
        "embedded_initial_abs_diff": float(nested_init_diff),
        "embedded_initial_abs_tol": NEST_TOL,
        "nested_final_minus_d4": float(nested_final_minus_d4),
        "nested_final_not_below_d4_tol": NEST_TOL,
        "pass": g_nest,
    }

    em_branches = []
    for rec in d8_branches:
        final_ll = float(rec["final_loglik"])
        init_ll = float(rec["initial_loglik"])
        rho = float(rec["spectral_radius_A"])
        finite_ok = bool(rec["params_finite"]) and bool(math.isfinite(final_ll)) and bool(math.isfinite(rho))
        mono_ok = bool(final_ll >= init_ll - EM_MONO_TOL)
        rho_ok = bool(rho <= float(EMCFG["spectral_cap"]) + SPECTRAL_TOL)
        em_branches.append({
            "branch": rec["branch"],
            "initial_loglik": init_ll,
            "final_loglik": final_ll,
            "final_minus_initial": float(final_ll - init_ll),
            "monotone_ok": mono_ok,
            "spectral_radius_A": rho,
            "rho_ok": rho_ok,
            "params_finite": bool(rec["params_finite"]),
            "finite_ok": finite_ok,
            "pass": bool(mono_ok and rho_ok and finite_ok),
        })
    g_em = bool(all(b["pass"] for b in em_branches))
    em_details = {
        "loglik_drop_tol": EM_MONO_TOL,
        "spectral_radius_max": float(EMCFG["spectral_cap"]),
        "spectral_radius_tol": SPECTRAL_TOL,
        "branches": em_branches,
        "pass": g_em,
    }

    required_missing = []
    for rec in d8_branches:
        missing = [f for f in BRANCH_ARCHIVE_FIELDS if f not in rec]
        if missing:
            required_missing.append({"branch": rec.get("branch"), "missing": missing})
    mech = _mechanical_selection(d8_branches)
    labels_ok = tuple(b["branch"] for b in d8_branches) == BRANCH_ORDER
    selected_ok = mech["selected"] == selected_branch
    tie_ok = mech["tie_candidates"] == tie_labels
    ranking_ok = mech["ranking"] == ranking
    g_branch = bool(
        len(d8_branches) == 5
        and len(required_missing) == 0
        and labels_ok
        and selected_ok
        and tie_ok
        and ranking_ok
    )
    branch_complete_details = {
        "n_branches": len(d8_branches),
        "labels_ok": labels_ok,
        "required_fields_missing": required_missing,
        "mechanical_recomputed": mech,
        "selected_branch": selected_branch,
        "selection_tie_candidates": tie_labels,
        "selected_ranking": ranking,
        "selected_ok": selected_ok,
        "tie_ok": tie_ok,
        "ranking_ok": ranking_ok,
        "tie_tol": SELECTION_TIE_TOL,
        "pass": g_branch,
    }

    gates = {
        "G-PROTO": g_proto,
        "G-DATA": g_data,
        "G-REPRO": g_repro,
        "G-NEST": g_nest,
        "G-EM-MONO": g_em,
        "G-BRANCH-COMPLETE": g_branch,
    }
    gate_details = {
        "G-PROTO": {
            "protocol_sha256": proto_info["protocol_physical_sha256"],
            "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
            "references_count": proto_info["references_count"],
            "references_mismatch_count": proto_info["references_mismatch_count"],
            "independence_all": bool(proto_info["checks"]["independence_all"]),
            "pass": g_proto,
        },
        "G-DATA": {
            "p1_protocol_pass": bool(loaded["p1_protocol_pass"]),
            "gdata_checks": gdata_checks,
            "gdata_all_pass": gdata_all,
            "source_checks": source_checks,
            "source_checks_all_pass": source_all,
            "pass": g_data,
        },
        "G-REPRO": repro,
        "G-NEST": nest_details,
        "G-EM-MONO": em_details,
        "G-BRANCH-COMPLETE": branch_complete_details,
    }

    cell = {
        "schema": CELL_SCHEMA,
        "scored": False,
        "promotion": "none",
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc_sha256": proto_info["design_doc_sha256"],
        "animal": animal,
        "source": loaded["source"],
        "transport": loaded["transport"],
        "gdata_checks": gdata_checks,
        "model_d4": model_d4,
        "d8_branches": d8_branches,
        "selected_branch": selected_branch,
        "selected_ranking": ranking,
        "selection_tie_candidates": tie_labels,
        "d8_selected": d8_selected,
        "d4_reeval": {
            "coverage": d4_cov,
            "covspec": d4_covspec,
            "small_budget": d4_sb,
            "eval_recorded_only": True,
        },
        "d8_reeval": {
            "coverage": d8_cov,
            "covspec": d8_covspec,
            "small_budget": d8_sb,
            "selected_branch": selected_branch,
            "eval_recorded_only": True,
        },
        "comparison": comparison,
        "gates": gates,
        "gate_details": gate_details,
        "seconds": float(time.time() - t_start),
    }
    payload = json.dumps(_json_native(cell), indent=1, sort_keys=True, allow_nan=False) + "\n"
    cell_path = _cell_path(animal)
    cell_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cell_path.with_suffix(cell_path.suffix + ".tmp")
    tmp.write_text(payload)
    tmp.replace(cell_path)
    out = {
        "animal": animal,
        "status": "written",
        "path": f"{CELL_DIR}/{animal}_p0c_high_dim_repair_cell.json",
        "sha256": _sha256_bytes(payload.encode("utf-8")),
        "gates": gates,
        "selected_branch": selected_branch,
        "selection_tie_candidates": tie_labels,
        "selected_ranking": ranking,
        "d4_fit_seconds": d4_fit_seconds,
        "d4_score_seconds": d4_score_seconds,
        "seconds": float(time.time() - t_start),
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    _require(all(bool(v) for v in gates.values()), f"gates failed for {animal}: {gates}")
    return cell


# ---------------------------------------------------------------------------
# Aggregation / score / validation
# ---------------------------------------------------------------------------


def _constants() -> dict:
    return {
        "animals_order": list(ANIMALS),
        "priority_animals": list(PRIORITY_ANIMALS),
        "geometry": {
            "bin_ms": BIN_MS,
            "dt": DT,
            "lags": LAGS,
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "total_bins": TOTAL_BINS,
            "horizon_bins": HORIZON,
            "h1s_bins": H1S,
            "h2s_bins": H2S,
            "n_origins": N_ORIGINS,
            "origin_step_bins": ORIGIN_STEP_BINS,
            "origins_r0": list(ORIGINS),
            "n_grid": N_GRID,
            "mc_draws": MC_DRAWS,
            "mc_seed_base": MC_SEED_BASE,
            "mc_seed_stride": MC_SEED_STRIDE,
            "decoder_ridge": DECODER_RIDGE,
            "probes": list(PROBES),
            "pool": list(POOL),
            "k_lat_low": K_LAT_LOW,
            "k_lat_high": K_LAT_HIGH,
            "k_grid": list(K_GRID),
            "random_reps": RANDOM_REPS,
            "em_config": dict(EMCFG),
            "coverage_levels": list(COVERAGE_LEVELS),
            "nll_floor": NLL_FLOOR,
            "entropy_floor": ENTROPY_FLOOR,
            "branch_order": list(BRANCH_ORDER),
            "p1_seed_prefix": P1_SEED_PREFIX,
            "p0c_seed_prefix": P0C_SEED_PREFIX,
            "covariance_floor": COVARIANCE_FLOOR,
            "ridge": RIDGE,
            "degenerate_rho_threshold": DEGENERATE_RHO_THRESHOLD,
            "nest_tol": NEST_TOL,
            "em_mono_tol": EM_MONO_TOL,
            "spectral_tol": SPECTRAL_TOL,
            "repro_tol": REPRO_TOL,
            "crosscheck_tol": CROSSCHECK_TOL,
            "selection_tie_tol": SELECTION_TIE_TOL,
            "lyapunov_Q_floor": LYAPUNOV_Q_FLOOR,
        },
        "gate_thresholds": EXPECTED_GATE_THRESHOLDS,
        "diagnostics": EXPECTED_DIAGNOSTICS,
    }


def _load_cells() -> tuple[dict[str, dict], list[dict]]:
    cells: dict[str, dict] = {}
    cell_meta: list[dict] = []
    for animal in ANIMALS:
        path = _cell_path(animal)
        _require(path.is_file(), f"missing cell: {animal}")
        cell = json.loads(path.read_text())
        _require(cell.get("schema") == CELL_SCHEMA, f"cell schema: {animal}")
        _require(cell.get("animal") == animal, f"cell animal: {animal}")
        _require(cell.get("scored") is False, f"cell scored flag: {animal}")
        _require(cell.get("promotion") == "none", f"cell promotion flag: {animal}")
        _require(cell.get("protocol_sha256") == PROTOCOL_SHA256, f"cell protocol sha: {animal}")
        _require(
            cell.get("protocol_recalculated_sha256") == PROTOCOL_SHA256,
            f"cell recalculated protocol sha: {animal}",
        )
        _require(cell.get("design_doc_sha256") == DESIGN_DOC_SHA256, f"cell design sha: {animal}")
        gates = cell.get("gates")
        _require(isinstance(gates, dict), f"cell gates type: {animal}")
        _require(set(gates.keys()) == set(GATES_KEYS), f"cell gates keys: {animal}")
        cells[animal] = cell
        cell_meta.append({
            "animal": animal,
            "path": f"{CELL_DIR}/{animal}_p0c_high_dim_repair_cell.json",
            "sha256": _sha_file(path),
        })
    return cells, cell_meta


def _model_scalar_row(model: dict) -> dict:
    risk = model["risk"]
    return {
        "k_lat": int(model["k_lat"]),
        "seed": model.get("seed"),
        "em_iterations": int(model["em_iterations"]),
        "converged": bool(model["converged"]),
        "fit_loglik_laplace": float(model["fit_loglik_laplace"]),
        "spectral_radius_A": float(model["spectral_radius_A"]),
        "params_finite": bool(model["params_finite"]),
        "stable_rank_A": float(model["stable_rank_A"]),
        "stable_rank_C": float(model["stable_rank_C"]),
        "effective_state_rank": float(model["effective_state_rank"]),
        "degenerate": bool(model["degenerate"]),
        "fit_seconds": float(model["fit_seconds"]),
        "risk1_mean": float(risk["risk1_mean"]),
        "risk2_mean": float(risk["risk2_mean"]),
        "entropy1_mean": float(risk["entropy1_mean"]),
        "nll_finite": bool(risk["nll_finite"]),
        "entropy_finite": bool(risk["entropy_finite"]),
    }


def _branch_compact_row(rec: dict) -> dict:
    risk = rec["eval_recorded_only"]["risk"]
    return {
        "branch": rec["branch"],
        "rep": int(rec["rep"]),
        "init_method": rec["init_method"],
        "seed": rec["seed"],
        "initial_loglik": float(rec["initial_loglik"]),
        "final_loglik": float(rec["final_loglik"]),
        "loglik_delta": float(rec["loglik_delta"]),
        "em_iterations": int(rec["em_iterations"]),
        "converged": bool(rec["converged"]),
        "spectral_radius_A": float(rec["spectral_radius_A"]),
        "params_finite": bool(rec["params_finite"]),
        "stable_rank_A": float(rec["stable_rank_A"]),
        "stable_rank_C": float(rec["stable_rank_C"]),
        "effective_state_rank": float(rec["effective_state_rank"]),
        "degenerate": bool(rec["degenerate"]),
        "fit_seconds": float(rec["fit_seconds"]),
        "eval_recorded_only_risk": {
            k: risk[k] for k in (
                "risk1_mean", "risk2_mean", "entropy1_mean",
                "nll_finite", "entropy_finite",
            )
        },
    }


def _score_table_row(cell: dict) -> dict:
    model_d4 = cell["model_d4"]
    d8_selected = cell["d8_selected"]
    return {
        "animal": cell["animal"],
        "scored": False,
        "promotion": "none",
        "model_d4": _model_scalar_row(model_d4),
        "d8_branches": [_branch_compact_row(b) for b in cell["d8_branches"]],
        "selected_branch": cell["selected_branch"],
        "selection_tie_candidates": list(cell["selection_tie_candidates"]),
        "selected_ranking": list(cell["selected_ranking"]),
        "d8_selected": _model_scalar_row(d8_selected),
        "d4_reeval": cell["d4_reeval"],
        "d8_reeval": cell["d8_reeval"],
        "comparison": cell["comparison"],
        "gates": cell["gates"],
        "gates_all_pass": bool(all(bool(v) for v in cell["gates"].values())),
    }


def _mean_model_metrics(rows: list[dict]) -> dict:
    return {
        "n_animals": len(rows),
        "mean_em_iterations": _mean([r["em_iterations"] for r in rows]),
        "converged_count": int(sum(1 for r in rows if r["converged"])),
        "mean_fit_loglik_laplace": _mean([r["fit_loglik_laplace"] for r in rows]),
        "mean_spectral_radius_A": _mean([r["spectral_radius_A"] for r in rows]),
        "mean_stable_rank_A": _mean([r["stable_rank_A"] for r in rows]),
        "mean_stable_rank_C": _mean([r["stable_rank_C"] for r in rows]),
        "mean_effective_state_rank": _mean([r["effective_state_rank"] for r in rows]),
        "degenerate_count": int(sum(1 for r in rows if r["degenerate"])),
        "params_finite_count": int(sum(1 for r in rows if r["params_finite"])),
        "mean_risk1_mean": _mean([r["risk1_mean"] for r in rows]),
        "mean_risk2_mean": _mean([r["risk2_mean"] for r in rows]),
        "mean_entropy1_mean": _mean([r["entropy1_mean"] for r in rows]),
        "nll_finite_count": int(sum(1 for r in rows if r["nll_finite"])),
        "entropy_finite_count": int(sum(1 for r in rows if r["entropy_finite"])),
    }


def _mean_coverage(blocks: list[dict]) -> dict:
    out = {}
    for level in COVERAGE_LEVELS:
        key = str(level)
        out[key] = {
            m: _mean([b["coverage"]["summary_by_level"][key][m] for b in blocks])
            for m in ("h4", "h8", "1s_all", "2s_all")
        }
    return out


def _mean_covspec(blocks: list[dict]) -> dict:
    out = {
        "metrics": {
            m: _mean([b["covspec"]["metrics"][m] for b in blocks])
            for m in JOINT_METRIC_KEYS
        },
        "cov_pred_eigenvalues_desc_mean": [
            _mean([
                b["covspec"]["cov_pred_eigenvalues_desc"][i] for b in blocks
            ])
            for i in range(len(PROBES))
        ],
        "cov_emp_eigenvalues_desc_mean": [
            _mean([
                b["covspec"]["cov_emp_eigenvalues_desc"][i] for b in blocks
            ])
            for i in range(len(PROBES))
        ],
        "mean_cov_pred_trace": _mean([b["covspec"]["cov_pred_trace"] for b in blocks]),
        "mean_cov_pred_frobenius": _mean([b["covspec"]["cov_pred_frobenius"] for b in blocks]),
        "mean_cov_emp_trace": _mean([b["covspec"]["cov_emp_trace"] for b in blocks]),
        "mean_cov_emp_frobenius": _mean([b["covspec"]["cov_emp_frobenius"] for b in blocks]),
    }
    return out


def _mean_small_budget(blocks: list[dict]) -> dict:
    out = {}
    for key in SMALL_ROW_ORDER:
        rows = []
        for b in blocks:
            row = next(r for r in b["small_budget"]["rows"] if _small_row_key(r) == key)
            rows.append(row)
        out[key] = {
            "n_animals": len(rows),
            "mean_risk1_mean": _mean([r["risk1_mean"] for r in rows]),
            "mean_risk2_mean": _mean([r["risk2_mean"] for r in rows]),
            "mean_entropy1_mean": _mean([r["entropy1_mean"] for r in rows]),
            "mean_fit_loglik_laplace": _mean([r["fit_loglik_laplace"] for r in rows]),
            "mean_em_iterations": _mean([r["em_iterations"] for r in rows]),
            "converged_count": int(sum(1 for r in rows if r["converged"])),
            "params_finite_count": int(sum(1 for r in rows if r["params_finite"])),
            "nll_finite_count": int(sum(1 for r in rows if r["nll_finite"])),
            "entropy_finite_count": int(sum(1 for r in rows if r["entropy_finite"])),
        }
    return out


def _build_score(proto: dict, cells: dict[str, dict], cell_meta: list[dict], created_utc: str) -> dict:
    table = [_score_table_row(cells[animal]) for animal in ANIMALS]
    rows_by_animal = {row["animal"]: row for row in table}
    d4_rows = [rows_by_animal[a]["model_d4"] for a in ANIMALS]
    d8_rows = [rows_by_animal[a]["d8_selected"] for a in ANIMALS]
    d4_blocks = [cells[a]["d4_reeval"] for a in ANIMALS]
    d8_blocks = [cells[a]["d8_reeval"] for a in ANIMALS]

    selected_branch_counts = {
        label: int(sum(1 for a in ANIMALS if cells[a]["selected_branch"] == label))
        for label in BRANCH_ORDER
    }
    branch_means = {}
    for label in BRANCH_ORDER:
        recs = [
            next(b for b in cells[a]["d8_branches"] if b["branch"] == label)
            for a in ANIMALS
        ]
        branch_means[label] = {
            "n_animals": len(recs),
            "mean_initial_loglik": _mean([r["initial_loglik"] for r in recs]),
            "mean_final_loglik": _mean([r["final_loglik"] for r in recs]),
            "mean_loglik_delta": _mean([r["loglik_delta"] for r in recs]),
            "mean_em_iterations": _mean([r["em_iterations"] for r in recs]),
            "converged_count": int(sum(1 for r in recs if r["converged"])),
            "mean_spectral_radius_A": _mean([r["spectral_radius_A"] for r in recs]),
            "params_finite_count": int(sum(1 for r in recs if r["params_finite"])),
            "mean_stable_rank_A": _mean([r["stable_rank_A"] for r in recs]),
            "mean_stable_rank_C": _mean([r["stable_rank_C"] for r in recs]),
            "mean_effective_state_rank": _mean([r["effective_state_rank"] for r in recs]),
            "degenerate_count": int(sum(1 for r in recs if r["degenerate"])),
            "mean_eval_risk1_mean": _mean([
                r["eval_recorded_only"]["risk"]["risk1_mean"] for r in recs
            ]),
            "mean_eval_risk2_mean": _mean([
                r["eval_recorded_only"]["risk"]["risk2_mean"] for r in recs
            ]),
            "mean_eval_entropy1_mean": _mean([
                r["eval_recorded_only"]["risk"]["entropy1_mean"] for r in recs
            ]),
        }

    d4_model_mean = _mean_model_metrics(d4_rows)
    d8_model_mean = _mean_model_metrics(d8_rows)
    d4_cov_mean = _mean_coverage(d4_blocks)
    d8_cov_mean = _mean_coverage(d8_blocks)
    d4_covspec_mean = _mean_covspec(d4_blocks)
    d8_covspec_mean = _mean_covspec(d8_blocks)
    d4_sb_mean = _mean_small_budget(d4_blocks)
    d8_sb_mean = _mean_small_budget(d8_blocks)

    scalar_keys = (
        "em_iterations", "fit_loglik_laplace", "spectral_radius_A",
        "stable_rank_A", "stable_rank_C", "effective_state_rank",
        "risk1_mean", "risk2_mean", "entropy1_mean",
    )
    comparison_means = {
        "scalar": {
            k: _pair_diff(
                d4_model_mean[f"mean_{k}"] if f"mean_{k}" in d4_model_mean else 0.0,
                d8_model_mean[f"mean_{k}"] if f"mean_{k}" in d8_model_mean else 0.0,
            )
            for k in scalar_keys
        },
        "coverage": {
            str(level): {
                m: _pair_diff(
                    d4_cov_mean[str(level)][m], d8_cov_mean[str(level)][m]
                )
                for m in ("h4", "h8", "1s_all", "2s_all")
            }
            for level in COVERAGE_LEVELS
        },
        "covspec": {
            m: _pair_diff(
                d4_covspec_mean["metrics"][m], d8_covspec_mean["metrics"][m]
            )
            for m in JOINT_METRIC_KEYS
        },
        "small_budget": {
            key: {
                "d4_mean_risk1_mean": d4_sb_mean[key]["mean_risk1_mean"],
                "d8_mean_risk1_mean": d8_sb_mean[key]["mean_risk1_mean"],
                "d8_minus_d4_mean_risk1_mean": (
                    d8_sb_mean[key]["mean_risk1_mean"] - d4_sb_mean[key]["mean_risk1_mean"]
                ),
                "d4_mean_risk2_mean": d4_sb_mean[key]["mean_risk2_mean"],
                "d8_mean_risk2_mean": d8_sb_mean[key]["mean_risk2_mean"],
                "d8_minus_d4_mean_risk2_mean": (
                    d8_sb_mean[key]["mean_risk2_mean"] - d4_sb_mean[key]["mean_risk2_mean"]
                ),
                "d4_mean_entropy1_mean": d4_sb_mean[key]["mean_entropy1_mean"],
                "d8_mean_entropy1_mean": d8_sb_mean[key]["mean_entropy1_mean"],
                "d8_minus_d4_mean_entropy1_mean": (
                    d8_sb_mean[key]["mean_entropy1_mean"] - d4_sb_mean[key]["mean_entropy1_mean"]
                ),
                "d4_mean_fit_loglik_laplace": d4_sb_mean[key]["mean_fit_loglik_laplace"],
                "d8_mean_fit_loglik_laplace": d8_sb_mean[key]["mean_fit_loglik_laplace"],
                "d8_minus_d4_mean_fit_loglik_laplace": (
                    d8_sb_mean[key]["mean_fit_loglik_laplace"]
                    - d4_sb_mean[key]["mean_fit_loglik_laplace"]
                ),
            }
            for key in SMALL_ROW_ORDER
        },
    }

    gates_per_animal = {a: cells[a]["gates"] for a in ANIMALS}
    gates_all = bool(all(all(bool(v) for v in cells[a]["gates"].values()) for a in ANIMALS))
    per_gate_counts = {
        g: int(sum(1 for a in ANIMALS if cells[a]["gates"][g]))
        for g in GATES_KEYS
    }

    priority_summary = {
        "priority_animals": list(PRIORITY_ANIMALS),
        "selection_definition": "priority animals are reporting focus only; not a gate and not used for selection",
        "animals": {},
    }
    for animal in PRIORITY_ANIMALS:
        cell = cells[animal]
        row = rows_by_animal[animal]
        priority_summary["animals"][animal] = {
            "model_d4": row["model_d4"],
            "d8_branches": row["d8_branches"],
            "selected_branch": cell["selected_branch"],
            "selection_tie_candidates": cell["selection_tie_candidates"],
            "selected_ranking": cell["selected_ranking"],
            "d8_selected": row["d8_selected"],
            "comparison": cell["comparison"],
            "coverage": {
                "d4": cell["d4_reeval"]["coverage"],
                "d8": cell["d8_reeval"]["coverage"],
            },
            "covspec": {
                "d4": cell["d4_reeval"]["covspec"],
                "d8": cell["d8_reeval"]["covspec"],
            },
            "small_budget": {
                "d4": cell["d4_reeval"]["small_budget"],
                "d8": cell["d8_reeval"]["small_budget"],
            },
            "gates": cell["gates"],
        }

    flags = {
        "all_cells_present": len(cells) == len(ANIMALS),
        "all_cells_gates_pass": gates_all,
        "all_scored_false": all(cells[a].get("scored") is False for a in ANIMALS),
        "all_promotion_none": all(cells[a].get("promotion") == "none" for a in ANIMALS),
        "protocol_sha_match_all_cells": all(
            cells[a].get("protocol_sha256") == PROTOCOL_SHA256 for a in ANIMALS
        ),
        "g_repro_all": per_gate_counts["G-REPRO"] == len(ANIMALS),
        "g_nest_all": per_gate_counts["G-NEST"] == len(ANIMALS),
        "g_em_mono_all": per_gate_counts["G-EM-MONO"] == len(ANIMALS),
        "g_branch_complete_all": per_gate_counts["G-BRANCH-COMPLETE"] == len(ANIMALS),
    }

    scope = {
        "cohort": "same six mice as P1 external mouse replication, P0-A and P0-B; public IBL Brain-Wide Map release; disjoint from the 7-panel but not an independent cohort",
        "independent_cohort_replication_claim": False,
        "external_validation_claim": False,
        "new_laboratory_or_external_cohort_claim": False,
        "same_cohort_different_endpoint_or_dimension_not_independent_replication": True,
        "source_side_isolation_partition_claim": False,
        "m3_assay_score_reuse": False,
        "p2_obs_scaling_archive_rescored": False,
        "scoring_layer_calibration_boundary": "P0-C re-evaluates fit/eval distribution behavior; it does not modify A,Q or the generative law and applies no S3/S4 calibration and makes no unified stochastic realization claim",
        "selection_boundary": "d=8 branch selected solely by fit-window final_loglik; eval-window metrics are recorded only and never used for selection",
        "d8_negative_result_scope": proto["independence"]["d8_negative_result_scope"],
        "d8_not_interpretable_as_high_dim_neural_dynamics_useless_before_gates_pass": True,
        "d8_negative_result_not_high_dim_dynamics_useless_when_gates_pass": False,
        "p2_erratum_v2_boundary": proto["independence"]["p2_erratum_v2_boundary"],
        "m8_k1_rw_plds_not_usable": True,
        "thresholds_pre_registered_no_post_hoc_adjustment": True,
    }

    return {
        "schema": SCORE_SCHEMA,
        "created_utc": created_utc,
        "scored": False,
        "promotion": "none",
        "protocol": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": PROTOCOL_SHA256,
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": DESIGN_DOC_SHA256,
        "constants": _constants(),
        "cells_meta": cell_meta,
        "table": table,
        "cohort_means": {
            "n_animals": len(ANIMALS),
            "animals_order": list(ANIMALS),
            "selected_branch_counts": selected_branch_counts,
            "model_d4": d4_model_mean,
            "d8_selected": d8_model_mean,
            "branches": branch_means,
            "coverage": {"d4": d4_cov_mean, "d8": d8_cov_mean},
            "covspec": {"d4": d4_covspec_mean, "d8": d8_covspec_mean},
            "small_budget": {"d4": d4_sb_mean, "d8": d8_sb_mean},
            "comparison": comparison_means,
        },
        "priority_summary": priority_summary,
        "gates_summary": {
            "all_cells_all_gates_pass": gates_all,
            "per_gate_counts": per_gate_counts,
            "per_animal": gates_per_animal,
        },
        "scope": scope,
        "independence": proto["independence"],
        "flags": flags,
    }


def aggregate() -> dict:
    proto, proto_info = verify_protocol()
    _require(bool(proto_info["pass"]), f"P0-C protocol failed: {proto_info['checks']}")
    cells, cell_meta = _load_cells()
    bad = {
        a: cells[a]["gates"] for a in ANIMALS
        if not all(bool(v) for v in cells[a]["gates"].values())
    }
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    score = _build_score(proto, cells, cell_meta, created_utc)
    _write_json(SCORE_PATH, score)
    out = {
        "written": SCORE_PATH,
        "sha256": _sha_file(contract.ROOT / SCORE_PATH),
        "created_utc": created_utc,
        "n_animals": len(cells),
        "all_cells_all_gates_pass": score["gates_summary"]["all_cells_all_gates_pass"],
        "selected_branch_counts": score["cohort_means"]["selected_branch_counts"],
        "failed_gates_by_animal": bad,
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return score


def validate() -> dict:
    proto, proto_info = verify_protocol()
    cells, cell_meta = _load_cells()
    score_path = contract.ROOT / SCORE_PATH
    _require(score_path.is_file(), f"missing score: {SCORE_PATH}")
    score = json.loads(score_path.read_text())
    rebuilt = _build_score(proto, cells, cell_meta, score.get("created_utc", ""))
    score_recalc_equal = _canonical_equal(score, rebuilt)
    expected_constants = _constants()
    proto_expected_geometry = dict(EXPECTED_GEOMETRY)
    proto_expected_geometry["branch_order"] = list(BRANCH_ORDER)
    proto_expected_geometry["p1_seed_prefix"] = P1_SEED_PREFIX
    proto_expected_geometry["p0c_seed_prefix"] = P0C_SEED_PREFIX
    proto_expected_geometry["covariance_floor"] = COVARIANCE_FLOOR
    proto_expected_geometry["ridge"] = RIDGE
    proto_expected_geometry["degenerate_rho_threshold"] = DEGENERATE_RHO_THRESHOLD
    proto_expected_geometry["nest_tol"] = NEST_TOL
    proto_expected_geometry["em_mono_tol"] = EM_MONO_TOL
    proto_expected_geometry["spectral_tol"] = SPECTRAL_TOL
    proto_expected_geometry["repro_tol"] = REPRO_TOL
    proto_expected_geometry["crosscheck_tol"] = CROSSCHECK_TOL
    proto_expected_geometry["selection_tie_tol"] = SELECTION_TIE_TOL
    proto_expected_geometry["lyapunov_Q_floor"] = LYAPUNOV_Q_FLOOR

    cell_meta_matches = []
    for meta in cell_meta:
        path = contract.ROOT / meta["path"]
        actual = _sha_file(path) if path.is_file() else None
        cell_meta_matches.append(actual == meta["sha256"])

    checks = {
        "protocol_pass": bool(proto_info["pass"]),
        "schema": score.get("schema") == SCORE_SCHEMA,
        "scored_false": score.get("scored") is False,
        "promotion_none": score.get("promotion") == "none",
        "protocol_path": score.get("protocol") == PROTOCOL_PATH,
        "protocol_sha": score.get("protocol_sha256") == PROTOCOL_SHA256,
        "protocol_recalculated_sha": score.get("protocol_recalculated_sha256") == PROTOCOL_SHA256,
        "design_doc": score.get("design_doc") == DESIGN_DOC,
        "design_doc_sha": score.get("design_doc_sha256") == DESIGN_DOC_SHA256,
        "constants_match_runner": _canonical_equal(score.get("constants"), expected_constants),
        "constants_match_protocol": (
            _canonical_equal(score["constants"]["animals_order"], proto["animals_order"])
            and _canonical_equal(score["constants"]["priority_animals"], proto["priority_animals"])
            and _canonical_equal(score["constants"]["gate_thresholds"], proto["gate_thresholds"])
            and _canonical_equal(score["constants"]["diagnostics"], proto["diagnostics"])
            and _canonical_equal(score["constants"]["geometry"], proto_expected_geometry)
            and _canonical_equal(score["constants"]["geometry"]["em_config"], proto["geometry"]["em_config"])
            and score["constants"]["geometry"]["bin_ms"] == proto["geometry"]["bin_ms"]
            and score["constants"]["geometry"]["fit_bins"] == proto["geometry"]["fit_bins"]
            and score["constants"]["geometry"]["eval_bins"] == proto["geometry"]["eval_bins"]
            and score["constants"]["geometry"]["total_bins"] == proto["geometry"]["total_bins"]
            and score["constants"]["geometry"]["k_lat_low"] == proto["model"]["d4_baseline"]["k_lat"]
            and score["constants"]["geometry"]["k_lat_high"] == proto["model"]["d8"]["k_lat"]
            and score["constants"]["geometry"]["k_grid"] == proto["geometry"]["k_grid"]
            and score["constants"]["geometry"]["random_reps"] == proto["geometry"]["random_reps"]
            and score["constants"]["geometry"]["probes"] == proto["geometry"]["probes"]
            and score["constants"]["geometry"]["pool"] == proto["geometry"]["pool"]
        ),
        "cells_meta_count": len(score.get("cells_meta", [])) == len(ANIMALS),
        "cells_meta_paths": [m["animal"] for m in score.get("cells_meta", [])] == list(ANIMALS),
        "cells_meta_sha_match_files": bool(all(cell_meta_matches)),
        "cells_meta_equal_expected": _canonical_equal(score.get("cells_meta"), cell_meta),
        "score_recalc_equal": bool(score_recalc_equal),
        "table_count": len(score.get("table", [])) == len(ANIMALS),
        "table_animals": [r.get("animal") for r in score.get("table", [])] == list(ANIMALS),
        "all_cells_gates_pass": bool(
            all(all(bool(v) for v in cells[a]["gates"].values()) for a in ANIMALS)
        ),
        "all_scored_false": bool(
            score.get("scored") is False
            and all(cells[a].get("scored") is False for a in ANIMALS)
            and all("scored" not in r or r.get("scored") is False for r in score.get("table", []))
        ),
        "all_promotion_none": bool(
            score.get("promotion") == "none"
            and all(cells[a].get("promotion") == "none" for a in ANIMALS)
            and all("promotion" not in r or r.get("promotion") == "none" for r in score.get("table", []))
        ),
        "score_flags_all": bool(all(bool(v) for v in score.get("flags", {}).values())),
        "gates_summary_all_pass": bool(
            score.get("gates_summary", {}).get("all_cells_all_gates_pass") is True
            and all(int(v) == len(ANIMALS) for v in score.get("gates_summary", {}).get("per_gate_counts", {}).values())
        ),
        "priority_animals": score.get("priority_summary", {}).get("priority_animals") == list(PRIORITY_ANIMALS),
        "independence_equal_protocol": _canonical_equal(score.get("independence"), proto.get("independence")),
        "scope_boundaries": (
            score.get("scope", {}).get("independent_cohort_replication_claim") is False
            and score.get("scope", {}).get("external_validation_claim") is False
            and score.get("scope", {}).get("new_laboratory_or_external_cohort_claim") is False
            and score.get("scope", {}).get("same_public_release_as_7_panel", True) is True
            and score.get("scope", {}).get("d8_not_interpretable_as_high_dim_neural_dynamics_useless_before_gates_pass") is True
            and score.get("scope", {}).get("d8_negative_result_not_high_dim_dynamics_useless_when_gates_pass") is False
            and score.get("scope", {}).get("thresholds_pre_registered_no_post_hoc_adjustment") is True
        ),
        "cell_fields_match_score_table": _canonical_equal(
            score.get("table", []),
            [_score_table_row(cells[a]) for a in ANIMALS],
        ),
        "all_cells_finite_and_flags": bool(
            all(cells[a].get("protocol_recalculated_sha256") == PROTOCOL_SHA256 for a in ANIMALS)
            and all(cells[a].get("design_doc_sha256") == DESIGN_DOC_SHA256 for a in ANIMALS)
            and all(_all_finite(cells[a]["comparison"]) for a in ANIMALS)
            and all(_all_finite(cells[a]["d4_reeval"]) for a in ANIMALS)
            and all(_all_finite(cells[a]["d8_reeval"]) for a in ANIMALS)
        ),
        "references_mismatch_zero": bool(proto_info["references_mismatch_count"] == 0),
    }
    all_pass = bool(all(bool(v) for v in checks.values()))
    validation = {
        "schema": VALIDATION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scored": False,
        "promotion": "none",
        "protocol": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_recalculated_sha256": proto_info["protocol_recalculated_sha256"],
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": DESIGN_DOC_SHA256,
        "score": SCORE_PATH,
        "score_sha256": _sha_file(score_path),
        "cell_sha256_by_animal": {
            m["animal"]: m["sha256"] for m in cell_meta
        },
        "checks": checks,
        "all_pass": all_pass,
        "gate_counts": score.get("gates_summary", {}).get("per_gate_counts"),
        "selected_branch_counts": score.get("cohort_means", {}).get("selected_branch_counts"),
    }
    _write_json(VALIDATION_PATH, validation)
    print(json.dumps(validation, indent=1, sort_keys=True))
    _require(all_pass, f"P0-C validation failed: {checks}")
    return validation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="P0-C high-dimensional PLDS repair")
    parser.add_argument("cmd", choices=["check", "animal-cell", "aggregate", "validate"])
    parser.add_argument("animals", nargs="*")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        check()
    elif args.cmd == "animal-cell":
        _require(len(args.animals) > 0, "provide at least one animal")
        for animal in args.animals:
            _require(animal in ANIMALS, f"unknown animal: {animal}")
            run_animal_cell(animal)
    elif args.cmd == "aggregate":
        aggregate()
    elif args.cmd == "validate":
        validate()


if __name__ == "__main__":
    main()
