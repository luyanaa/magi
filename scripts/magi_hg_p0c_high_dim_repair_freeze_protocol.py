"""Freeze protocol for MAGI-HG P0-C high-dimensional PLDS repair.

Reads only frozen artifacts/design doc; writes the new protocol JSON.
No archived files are modified. Run from repo root with PYTHONPATH="$(pwd)".
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"
OUT_PATH = "results/magi_hg/p0c_high_dim_repair_protocol.json"

P1_PROTOCOL = "results/magi_hg/p1_external_mouse_replication_protocol.json"
P1_SCORE = "results/magi_hg/p1_external_mouse_replication_score.json"
P1_CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
M3_PROTOCOL = "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
M3_SPLIT = "results/magi_hg/m3_ibl_short_replication_v1_split.json"
M3_RESULTS = "results/magi_hg/m3_ibl_short_replication_v1_results.json"
M0_PROTOCOL = "results/magi_hg/m0_ibl_v1_protocol.json"

P0A_PROTOCOL = "results/magi_hg/p0a_moment_audit_protocol.json"
P0A_SCORE = "results/magi_hg/p0a_moment_audit_score.json"
P0A_VALIDATION = "results/magi_hg/p0a_moment_audit_validation.json"
P0A_CELL_DIR = "results/magi_hg/p0a_moment_audit_cells"
P0A_FREEZE_SCRIPT = "scripts/magi_hg_p0a_moment_audit_freeze_protocol.py"
P0A_RUNNER = "experiments/magi_hg_round/p0a_moment_audit.py"
P0A_RESULTS_DOC = "docs/MAGI_HG_P0A_MOMENT_AUDIT_RESULTS.zh-CN.md"

P0B_PROTOCOL = "results/magi_hg/p0b_distribution_ablation_protocol.json"
P0B_SCORE = "results/magi_hg/p0b_distribution_ablation_score.json"
P0B_VALIDATION = "results/magi_hg/p0b_distribution_ablation_validation.json"
P0B_CELL_DIR = "results/magi_hg/p0b_distribution_ablation_cells"
P0B_FREEZE_SCRIPT = "scripts/magi_hg_p0b_distribution_ablation_freeze_protocol.py"
P0B_RUNNER = "experiments/magi_hg_round/p0b_distribution_ablation.py"
P0B_RESULTS_DOC = "docs/MAGI_HG_P0B_DISTRIBUTION_ABLATION_RESULTS.zh-CN.md"

UPSTREAM_CODE = [
    "experiments/magi_hg_round/launch_contract.py",
    "experiments/magi_hg_round/m0_ibl.py",
    "experiments/magi_hg_round/m0_ibl_ranges.py",
    "experiments/magi_hg_round/m0_ibl_sources.py",
    "experiments/magi_hg_round/m1_ibl_temporal.py",
    "experiments/magi_hg_round/m2_ibl_loao_v2.py",
    "experiments/magi_hg_round/m2_ibl_v3_replay.py",
    "experiments/magi_hg_round/m2_ibl_v3_screen.py",
    "experiments/magi_hg_round/m3_ibl_abc_neural.py",
    "experiments/magi_hg_round/m3_ibl_launch.py",
    "experiments/magi_hg_round/m3_ibl_short_assay.py",
    "experiments/magi_hg_round/m3_ibl_short_replication.py",
    "experiments/magi_hg_round/m6_1a_machinery_v3.py",
    "experiments/magi_hg_round/m6_count_lds_v3.py",
    "experiments/magi_hg_round/m6_plds.py",
    "experiments/magi_hg_round/p2_cosmoothing.py",
    "experiments/magi_hg_round/p2_obs_scaling.py",
    "experiments/magi_hg_round/p1_external_mouse_replication.py",
]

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
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = tuple(i for i in range(40) if i not in PROBES)
ORIGINS = tuple(480 + 4 * i for i in range(48))

BIN_MS = 250
DT = 0.25
FIT_BINS = 440
EVAL_BINS = 280
TOTAL_BINS = 720
HORIZON = 8
H1S = 4
H2S = 8
N_ORIGINS = 48
ORIGIN_STEP_BINS = 4
N_GRID = 200
MC_DRAWS = 256
MC_SEED_BASE = 90601
MC_SEED_STRIDE = 7919
DECODER_RIDGE = 1e-6
K_LAT_LOW = 4
K_LAT_HIGH = 8
EMCFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
COVERAGE_LEVELS = (0.5, 0.9)
NLL_FLOOR = 1e-300
ENTROPY_FLOOR = 1e-300
K_GRID = (8, 16, 28)
RANDOM_REPS = 2
DEGENERATE_RHO_THRESHOLD = 0.1

NEST_TOL = 1e-6
EM_MONO_TOL = 1e-6
SPECTRAL_TOL = 1e-9
REPRO_TOL = 1e-8
SELECTION_TIE_TOL = 1e-12
LYAPUNOV_Q_FLOOR = 1e-12

P1_SEED_PREFIX = "magi_hg.p1_external_mouse_replication.v1|"
P0C_SEED_PREFIX = "magi_hg.p0c_high_dim_repair.v1|"
BRANCH_ORDER = ("nested", "random_0", "random_1", "random_2", "random_3")
REPRO_CHECK_FIELDS = (
    "seed",
    "em_iterations",
    "converged",
    "fit_loglik_laplace",
    "spectral_radius_A",
    "risk1_mean",
    "risk2_mean",
    "entropy1_mean",
)
REPRO_PER_PROBE_FIELDS = ("risk1_per_probe", "risk2_per_probe", "entropy1_per_probe")
REPRO_SMALL_BUDGET_FIELDS = (
    "subset",
    "seed",
    "em_iterations",
    "converged",
    "fit_loglik_laplace",
    "spectral_radius_A",
    "params_finite",
    "nll_finite",
    "entropy_finite",
    "risk1_mean",
    "risk2_mean",
    "entropy1_mean",
    "risk1_per_probe",
    "risk2_per_probe",
    "entropy1_per_probe",
)
BRANCH_ARCHIVE_FIELDS = (
    "branch",
    "rep",
    "init_method",
    "seed",
    "initial_loglik",
    "final_loglik",
    "loglik_delta",
    "em_iterations",
    "converged",
    "spectral_radius_A",
    "params_finite",
    "stable_rank_A",
    "stable_rank_C",
    "effective_state_rank",
    "degenerate",
    "fit_seconds",
    "eval_recorded_only",
)
JOINT_METRIC_KEYS = (
    "cov_rel_frob",
    "corr_rel_frob",
    "trace_ratio",
    "offdiag_abs_mean_pred",
    "offdiag_abs_mean_emp",
    "energy_score_1s",
    "energy_score_ind_1s",
    "energy_dependence_skill",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    assert len(POOL) == 28 and len(ORIGINS) == 48 and ORIGINS[-1] == 668
    assert not (set(ANIMALS) & set(PANEL_7))
    assert tuple(PROBES) == (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)

    p1 = _load_json(P1_PROTOCOL)
    assert tuple(p1["animals_order"]) == ANIMALS
    assert p1["model"]["em_config"] == EMCFG
    m3_split = _load_json(M3_SPLIT)
    m3_results = _load_json(M3_RESULTS)
    assert list(m3_split["subjects"]) == list(ANIMALS)
    assert [a["subject"] for a in m3_results["animals"]] == list(ANIMALS)

    animals = {}
    p1_cells = {}
    for animal in ANIMALS:
        cell_rel = f"{P1_CELL_DIR}/{animal}_external_mouse_replication_cell.json"
        cell = _load_json(cell_rel)
        assert cell["animal"] == animal
        assert cell["scored"] is False and cell["promotion"] == "none"
        assert cell["source"]["counts_shape"] == [720, 40]
        assert cell["source"]["window_s_half_open"] == WINDOWS[animal]
        assert tuple(cell["source"]["probe_indices"]) == PROBES
        assert tuple(cell["source"]["pool_indices"]) == POOL
        p1_animal = p1["animals"][animal]
        animals[animal] = {
            "subject": animal,
            "lab": p1_animal["lab"],
            "eid": p1_animal["eid"],
            "pid": p1_animal["pid"],
            "window_s_half_open": WINDOWS[animal],
            "all_m3_windows_s_half_open": p1_animal["all_m3_windows_s_half_open"],
            "probe_indices": list(PROBES),
            "pool_indices": list(POOL),
            "counts_shape": [720, 40],
        }
        risk_full = cell["risk"]["full"]
        p1_cells[animal] = {
            "cell_path": cell_rel,
            "counts_sha256": cell["source"]["counts_sha256"],
            "model_full": cell["model_full"],
            "risk_full": {
                "risk1_mean": risk_full["risk1_mean"],
                "risk2_mean": risk_full["risk2_mean"],
                "entropy1_mean": risk_full["entropy1_mean"],
                "nll_finite": risk_full["nll_finite"],
                "entropy_finite": risk_full["entropy_finite"],
                "risk1_per_probe": list(risk_full["risk1_per_probe"]),
                "risk2_per_probe": list(risk_full["risk2_per_probe"]),
                "entropy1_per_probe": list(risk_full["entropy1_per_probe"]),
            },
            "decoder_available_in_archive": False,
        }

    p0a_cells = {}
    for animal in ANIMALS:
        cell_rel = f"{P0A_CELL_DIR}/{animal}_p0a_moment_audit_cell.json"
        cell = _load_json(cell_rel)
        assert cell["animal"] == animal
        assert cell["scored"] is False and cell["promotion"] == "none"
        assert cell["source"]["counts_sha256"] == p1_cells[animal]["counts_sha256"]
        p0a_cells[animal] = {
            "cell_path": cell_rel,
            "cell_schema": cell["schema"],
            "counts_sha256": cell["source"]["counts_sha256"],
        }

    p0b_cell_paths = []
    for animal in ANIMALS:
        cell_rel = f"{P0B_CELL_DIR}/{animal}_p0b_distribution_ablation_cell.json"
        cell = _load_json(cell_rel)
        assert cell["animal"] == animal
        assert cell["scored"] is False and cell["promotion"] == "none"
        assert cell["source"]["counts_sha256"] == p1_cells[animal]["counts_sha256"]
        p0b_cell_paths.append(cell_rel)

    refs = {}
    for rel in [
        DESIGN_DOC,
        M0_PROTOCOL,
        M3_PROTOCOL,
        M3_SPLIT,
        M3_RESULTS,
        P1_PROTOCOL,
        P1_SCORE,
        *[v["cell_path"] for v in p1_cells.values()],
        P0A_PROTOCOL,
        P0A_SCORE,
        P0A_VALIDATION,
        *[v["cell_path"] for v in p0a_cells.values()],
        P0A_FREEZE_SCRIPT,
        P0A_RUNNER,
        P0A_RESULTS_DOC,
        P0B_PROTOCOL,
        P0B_SCORE,
        P0B_VALIDATION,
        *p0b_cell_paths,
        P0B_FREEZE_SCRIPT,
        P0B_RUNNER,
        P0B_RESULTS_DOC,
        *UPSTREAM_CODE,
    ]:
        p = ROOT / rel
        assert p.is_file(), f"missing reference: {rel}"
        refs[rel] = _sha(p)
    design_sha = _sha(ROOT / DESIGN_DOC)

    nested_init = {
        "definition": (
            "Embed the frozen full-pool d=4 fit parameters into d=8 by exact "
            "block-diagonal extension with a zero-valued second block."
        ),
        "A8": "block_diag(A4, zeros((4, 4))) then _cap_spectral(A8, 0.995)",
        "Q8": "_sym_floor(block_diag(Q4, zeros((4, 4))), 1e-6)",
        "C8": "hstack([C4, zeros((C4.shape[0], 4))]) where C4 has shape (28, 4)",
        "b8": "b4.copy()",
        "mu0_8": "concatenate([mu0_4, zeros(4)])",
        "V0_8": "_sym_floor(block_diag(V0_4, zeros((4, 4))), 1e-6)",
        "postprocess": (
            "A8=_cap_spectral(A8,0.995); Q8=_sym_floor(Q8,1e-6); "
            "V0_8=_sym_floor(V0_8,1e-6); C8,b8,mu0_8 cast to float64 unchanged"
        ),
        "initial_loglik_rule": (
            "m6_plds._laplace_loglik(Yfit[:, pool], processed_nested_params, "
            "'poisson', 0.25)"
        ),
        "d4_params_source": (
            "refit d=4 full-pool PLDS with seed p1._seed_stream('fit','full',animal) "
            "and EMCFG; verified against archived P1 model_full"
        ),
        "g_nest_initial_tol": NEST_TOL,
    }
    branches = {
        "order": list(BRANCH_ORDER),
        "n_branches": len(BRANCH_ORDER),
        "n_random": 4,
        "nested": {
            "label": "nested",
            "rep": -1,
            "init_method": "nested",
            "seed": None,
            "init": "model.d8.nested_init",
        },
        "random": {
            "labels": list(BRANCH_ORDER[1:]),
            "reps": [0, 1, 2, 3],
            "init_method": "jitter",
            "seed_rule": (
                "p0c_seed('init', animal, rep) = "
                "int(sha256((P0C_SEED_PREFIX + '|'.join(map(str, ['init', animal, rep]))).encode()).hexdigest()[:12], 16) % 2**31"
            ),
            "init_call": (
                "m6_plds.initialize(Yfit[:, pool], 8, 0.25, 'jitter', "
                "np.random.default_rng(seed))"
            ),
            "processing": "model.d8.params_processing",
        },
        "selection": {
            "criterion": (
                "maximize final_loglik (= fit_loglik_laplace) over all 5 branches; "
                "fit window only; eval metrics are recorded only and never used"
            ),
            "eval_never_used": True,
            "tie_tol": SELECTION_TIE_TOL,
            "tie_rule": (
                "max_ll = max(final_loglik); tie_candidates = branches with "
                "(max_ll - final_loglik) <= tie_tol; selected = tie_candidate "
                "minimizing (rep, em_iterations, branch_label); nested has rep=-1, "
                "random_<r> has rep=r"
            ),
            "ranking_list_rule": (
                "full ranking list sorted by (-final_loglik, rep, em_iterations, branch_label)"
            ),
            "mechanical_recompute": (
                "runner recomputes selected_branch and selection_tie_candidates from "
                "archived d8_branches with this exact rule and requires equality"
            ),
        },
        "archive_fields": list(BRANCH_ARCHIVE_FIELDS),
    }

    proto = {
        "schema": "magi_hg.p0c_high_dim_repair.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": (
            "P0-C high-dimensional PLDS repair: frozen d=4 full-pool baseline refit plus "
            "5 d=8 branch fits (1 exact nested block-diagonal initialization and 4 jitter "
            "random initializations) on the frozen six-mouse P1 cohort with the same "
            "geometry, probes and pool. Fit-window-only branch selection; eval-window-only "
            "scoring. Tests G-NEST, G-EM-MONO and G-BRANCH-COMPLETE together with protocol, "
            "data and P1 reproducibility gates before d=8 results may be interpreted. No "
            "rescoring, promotion, independent cohort, external validation, or claim that a "
            "negative d=8 result implies high-dimensional neural dynamics are useless."
        ),
        "scored": False,
        "promotion": "none",
        "priority_animals": ["CSH_ZAD_029", "KS094"],
        "animals_order": list(ANIMALS),
        "animals": animals,
        "independence": {
            "seven_panel_animals": list(PANEL_7),
            "overlap_with_7_panel": sorted(set(ANIMALS) & set(PANEL_7)),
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
            "p2_erratum_v2_boundary": (
                "H(p*,q)=H(p*)+D_KL(p*||q); a negative E_REAL-E_BAYES_H entropy gap alone "
                "does not imply over-diffusion and must be interpreted with coverage, "
                "randomized PIT, conditional variance and tail calibration."
            ),
            "m8_k1_rw_plds_not_usable": True,
            "same_cohort_different_endpoint_or_dimension_not_independent_replication": True,
            "thresholds_pre_registered_no_post_hoc_adjustment": True,
            "fit_window_only_selection": True,
            "eval_window_never_used_for_selection": True,
            "p0c_uses_no_p0b_s3_calibration": True,
            "d8_negative_result_scope": (
                "Before G-NEST, G-EM-MONO and G-BRANCH-COMPLETE pass, a negative or "
                "degenerate d=8 fit cannot be interpreted as evidence that high-dimensional "
                "neural dynamics are useless. After gates pass, the d=8 comparison remains "
                "a single-cohort, same-release, fit-window-selected comparison and is not "
                "independent cohort replication or external validation."
            ),
            "d8_not_interpretable_as_high_dim_neural_dynamics_useless_before_gates_pass": True,
            "d8_negative_result_not_high_dim_dynamics_useless_when_gates_pass": False,
        },
        "geometry": {
            "bin_ms": BIN_MS,
            "dt": DT,
            "lags": 4,
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "total_bins": TOTAL_BINS,
            "horizon_bins": HORIZON,
            "h1s_bins": H1S,
            "h2s_bins": H2S,
            "origins_r0": list(ORIGINS),
            "n_origins": N_ORIGINS,
            "origin_step_bins": ORIGIN_STEP_BINS,
            "probes": list(PROBES),
            "pool": list(POOL),
            "n_grid": N_GRID,
            "mc_draws": MC_DRAWS,
            "mc_seed_base": MC_SEED_BASE,
            "mc_seed_stride": MC_SEED_STRIDE,
            "decoder_ridge": DECODER_RIDGE,
            "k_lat_low": K_LAT_LOW,
            "k_lat_high": K_LAT_HIGH,
            "em_config": dict(EMCFG),
            "coverage_levels": list(COVERAGE_LEVELS),
            "nll_floor": NLL_FLOOR,
            "entropy_floor": ENTROPY_FLOOR,
            "k_grid": list(K_GRID),
            "random_reps": RANDOM_REPS,
        },
        "model": {
            "kind": "poisson_plds",
            "em_config": dict(EMCFG),
            "p1_seed_prefix": P1_SEED_PREFIX,
            "p1_seed_rule": (
                "int(sha256((P1_SEED_PREFIX + '|'.join(map(str, parts))).encode()).hexdigest()[:12], 16) % 2**31"
            ),
            "p0c_seed_prefix": P0C_SEED_PREFIX,
            "p0c_seed_rule": branches["random"]["seed_rule"],
            "filter_steps": max(ORIGINS),
            "decoder_fit_window_bins": FIT_BINS,
            "decoder_ridge": DECODER_RIDGE,
            "decoder_source": (
                "p2_obs_scaling.fit_probe_decoders(ms[:440], hist_full[:440], probes, 0.25)"
            ),
            "d4_baseline": {
                "k_lat": K_LAT_LOW,
                "seed_rule": "p1_seed_stream('fit', 'full', animal)",
                "fit_call": (
                    "m6_plds.fit_plds(Yfit[:, pool], 4, 0.25, 'poisson', "
                    "dict(EMCFG), np.random.default_rng(seed))"
                ),
                "repro_archive": "P1 archived model_full and risk.full",
                "repro_tol": REPRO_TOL,
                "repro_check_fields": list(REPRO_CHECK_FIELDS),
                "repro_per_probe_fields": list(REPRO_PER_PROBE_FIELDS),
                "repro_per_probe_tol": REPRO_TOL,
                "repro_small_budget_tol": REPRO_TOL,
                "repro_small_budget_fields": list(REPRO_SMALL_BUDGET_FIELDS),
                "repro_small_budget_random_order_seed_exact": True,
            },
            "d8": {
                "k_lat": K_LAT_HIGH,
                "ridge": 1e-6,
                "covariance_floor": 1e-6,
                "floor_rule": (
                    "max(cfg['ridge'], 1e-10) where cfg['ridge'] defaults to 1e-6 in "
                    "m6_plds.fit_plds; fixed to 1e-6 for this protocol"
                ),
                "spectral_cap": 0.995,
                "params_processing": (
                    "copy raw initial params as float64; A=_cap_spectral(A,0.995); "
                    "Q=_sym_floor(Q,1e-6); V0=_sym_floor(V0,1e-6); C,b,mu0 unchanged "
                    "(float64)"
                ),
                "fit_call": (
                    "m6_plds.fit_plds(Yfit[:, pool], 8, 0.25, 'poisson', "
                    "{**EMCFG, 'init_params': processed_init}, None)"
                ),
                "initial_loglik_rule": (
                    "m6_plds._laplace_loglik(Yfit[:, pool], processed_init, 'poisson', 0.25)"
                ),
                "final_loglik_rule": "fit['fit_loglik_laplace'] from the same fit call",
                "converged_note": (
                    "EMCFG max_iterations=150; converged=False is allowed and recorded; "
                    "G-EM-MONO checks final_loglik >= initial_loglik - 1e-6 and finite "
                    "params/spectral radius, not convergence"
                ),
                "nested_init": nested_init,
                "branches": branches,
                "p1_cells": p1_cells,
                "p0a_cells": p0a_cells,
            },
        },
        "gates": {
            "G-PROTO": (
                "P0-C protocol physical SHA256 matches runner constant; schema, flags, "
                "constants, gate thresholds, design doc SHA and all frozen references match."
            ),
            "G-DATA": (
                "p1.load_protocol pass; p1.load_animal_counts gdata_checks all pass; loaded "
                "counts SHA256/shape/window/probes/pool equal archived P1 cell, P0-A cell, "
                "P0-B cell and protocol constants."
            ),
            "G-REPRO": (
                "Refit d=4 full-pool baseline with frozen seed reproduces archived P1 "
                "model_full scalars and risk.full means/per-probe arrays within 1e-8; d=4 "
                "small_budget rows reproduce archived P1 small_budget within 1e-8."
            ),
            "G-NEST": (
                "Nested d=8 initial loglik equals frozen d=4 fit loglik within 1e-6; "
                "nested d=8 final loglik >= d=4 fit loglik - 1e-6."
            ),
            "G-EM-MONO": (
                "All 5 d=8 branches: final_loglik >= initial_loglik - 1e-6; all params "
                "finite; spectral_radius_A <= 0.995 + 1e-9."
            ),
            "G-BRANCH-COMPLETE": (
                "All 5 d=8 branches archived with required fields; selection rule "
                "mechanically recomputed from fit-window final_loglik matches archived "
                "selected_branch and tie candidates."
            ),
        },
        "gate_thresholds": {
            "G-NEST": {
                "embedded_initial_abs_tol": NEST_TOL,
                "nested_final_not_below_d4_tol": NEST_TOL,
            },
            "G-EM-MONO": {
                "loglik_drop_tol": EM_MONO_TOL,
                "spectral_radius_max": 0.995,
                "spectral_radius_tol": SPECTRAL_TOL,
            },
            "G-REPRO": {
                "full_tol": REPRO_TOL,
                "risk_scalar_tol": REPRO_TOL,
                "risk_per_probe_tol": REPRO_TOL,
                "small_budget_tol": REPRO_TOL,
            },
            "G-BRANCH-COMPLETE": {
                "n_branches": len(BRANCH_ORDER),
                "selection_tie_tol": SELECTION_TIE_TOL,
            },
        },
        "diagnostics": {
            "degenerate_rho_threshold": DEGENERATE_RHO_THRESHOLD,
            "degenerate_rule": (
                "degenerate = bool(spectral_radius_A < 0.1); diagnostic label only, not a "
                "pass/fail gate"
            ),
            "spectral_radius_A_rule": "max(abs(eigvals(A))) as in p1._fit_summary",
            "stable_rank_A_rule": (
                "||A||_F^2 / ||A||_2^2, ||A||_2 = largest singular value; 0.0 if "
                "denominator <= 1e-30"
            ),
            "stable_rank_C_rule": (
                "||C||_F^2 / ||C||_2^2 on the fit_plds loading matrix C (28 x k); 0.0 if "
                "denominator <= 1e-30"
            ),
            "p_inf_rule": (
                "P_inf = m6_plds._sym(solve_discrete_lyapunov(A, "
                "m6_plds._sym_floor(Q, 1e-12)))"
            ),
            "lyapunov_Q_floor": LYAPUNOV_Q_FLOOR,
            "effective_state_rank_rule": (
                "tr(P_inf)^2 / tr(P_inf @ P_inf); 0.0 if denominator <= 1e-30"
            ),
            "used_for": ["model_d4", "d8_branches", "d8_selected"],
        },
        "reeval": {
            "models": ["model_d4", "d8_selected"],
            "per_branch_eval_recorded_only": True,
            "eval_window_only": True,
            "eval_never_used_for_selection": True,
            "risk": {
                "source": "p1._score_subset(Y, pool, fit) then p1._risk_summary",
                "risk1_definition": "mean NLL over origins, horizons 1..4, probes",
                "risk2_definition": "mean NLL over origins, horizons 1..8, probes",
                "entropy1_definition": "mean predictive entropy over origins, horizons 1..4, probes",
                "per_probe_arrays": ["risk1_per_probe", "risk2_per_probe", "entropy1_per_probe"],
            },
            "predictive_metrics": {
                "hist_full": "Y.astype(float64) full 720 x 40 panel",
                "params_aug": (
                    "fit params with C=decoder.W (12 x k) and b=decoder.a (12); decoder from "
                    "p1._score_subset = p2_obs_scaling.fit_probe_decoders(ms[:440], "
                    "hist_full[:440], probes, 0.25)"
                ),
                "filter_series": (
                    "ms, Ps returned by p1._score_subset with n_steps=max(origins)=668"
                ),
                "pmf_call": (
                    "p2_obs_scaling.single_unit_predictive_pmf(params_aug, ui, ms[r0-1], "
                    "Ps[r0-1], 0.25, 8, 200, 90601 + oi*7919, 256) for oi in 0..47, ui in 0..11"
                ),
                "obs_cap": "obs_idx = minimum(Y[r0:r0+8, probe], 200).astype(int64)",
                "nll_rule": "-log(max(pmf[h, obs_idx[h]], 1e-300))",
                "entropy_rule": "-sum_y p(y) * log(max(p(y), 1e-300))",
                "coverage_cdf": (
                    "cdf = cumsum(pmf, axis=1); alpha=(1-c)/2; L=argmax(cdf >= alpha, axis=1); "
                    "U=argmax(cdf >= 1-alpha, axis=1); covered=(L <= obs_idx) & "
                    "(obs_idx <= U)"
                ),
                "coverage_levels": list(COVERAGE_LEVELS),
                "coverage_aggregation": (
                    "per-probe per-horizon mean over 48 origins; summaries mean over probes "
                    "at horizon 4 (h4), horizon 8 (h8), horizons 1..4 (1s_all), horizons 1..8 "
                    "(2s_all)"
                ),
                "crosscheck_rule": (
                    "computed nll/ent must match p1._score_subset nll/ent arrays with max "
                    "abs diff <= 1e-12; recorded as crosscheck_max_abs_diff"
                ),
            },
            "covariance_spectrum": {
                "source": (
                    "p1.joint_prediction_metrics(hist_full, decoder_arr, params, ms, Ps, "
                    "seed=p1_seed_stream('joint', animal))"
                ),
                "seed_rule": "p1_seed_stream('joint', animal), identical seed for d4 and d8",
                "eigenvalues": (
                    "np.linalg.eigvalsh(np.asarray(cov_pred)) sorted descending (12 values); "
                    "same for cov_emp"
                ),
                "metrics_keys": list(JOINT_METRIC_KEYS),
                "stored_fields": [
                    "metrics",
                    "cov_pred_eigenvalues_desc",
                    "cov_emp_eigenvalues_desc",
                    "cov_pred_trace",
                    "cov_pred_frobenius",
                    "cov_emp_trace",
                    "cov_emp_frobenius",
                    "seed",
                ],
            },
            "small_budget": {
                "applies_to": ["model_d4", "d8_selected"],
                "k_grid": list(K_GRID),
                "task_ks": [8, 16],
                "full_k": 28,
                "random_reps": RANDOM_REPS,
                "k_lat_by_model": {"model_d4": K_LAT_LOW, "d8_selected": K_LAT_HIGH},
                "riccati_max_steps": 16,
                "task_order_rule": (
                    "noise=po.effective_noise(Yfit, list(pool), 0.25); "
                    "w_task=po.build_w_task(A, W, 4); ric_order=po.riccati_greedy_order("
                    "full_fit['params'], list(pool), noise, w_task, max_steps=16); task "
                    "subset for k is tuple(sorted(ric_order[:k])); A and W come from that "
                    "model's own full fit and decoder W"
                ),
                "random_order_rule": (
                    "rseed=p1_seed_stream('rand', animal, rep); "
                    "order=po.random_nested_order(list(pool), rseed); "
                    "subset=tuple(sorted(order[:k])) for rep 0,1"
                ),
                "fit_seed_rule": {
                    "task": "p1_seed_stream('fit', animal, 'task', 0, k)",
                    "random": "p1_seed_stream('fit', animal, 'random', rep, k)",
                    "full_d4": "p1_seed_stream('fit', 'full', animal)",
                    "full_d8": (
                        "selected branch initialization seed: nested -> null, "
                        "random_<r> -> p0c_seed('init', animal, r)"
                    ),
                },
                "fit_call": (
                    "m6_plds.fit_plds(Yfit[:, subset], k_lat_of_model, 0.25, 'poisson', "
                    "dict(EMCFG), np.random.default_rng(seed)) for subset rows; full row "
                    "reuses the model full fit"
                ),
                "score_call": "p1._score_subset(Y, subset, fit) then p1._risk_summary",
                "row_order": [
                    "full",
                    "task_8",
                    "task_16",
                    "random_0_8",
                    "random_0_16",
                    "random_1_8",
                    "random_1_16",
                ],
                "row_base_keys": [
                    "strategy",
                    "rep",
                    "k",
                    "subset",
                    "seed",
                    "em_iterations",
                    "converged",
                    "fit_loglik_laplace",
                    "spectral_radius_A",
                    "params_finite",
                    "risk1_per_probe",
                    "risk2_per_probe",
                    "entropy1_per_probe",
                    "risk1_mean",
                    "risk2_mean",
                    "entropy1_mean",
                    "nll_finite",
                    "entropy_finite",
                ],
                "row_optional_keys": {
                    "random_rows": ["random_order_seed"],
                    "d8_full_row": ["branch"],
                },
            },
        },
        "references": refs,
    }

    out = ROOT / OUT_PATH
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(
        json.dumps(proto, indent=1, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(out)
    print(json.dumps({
        "written": OUT_PATH,
        "sha256": _sha(out),
        "n_references": len(refs),
    }, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
