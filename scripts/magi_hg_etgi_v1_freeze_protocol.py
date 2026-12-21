"""Freeze the ETGI v1 protocol without modifying historical artifacts.

Only writes results/magi_hg/etgi_v1_protocol.json.  Protocol top-level
``protocol_sha256`` is the canonical body SHA with the ``protocol_sha256`` key
excluded; file-byte SHA is stored separately as ``protocol_file_sha256``.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import etgi_v1_laplace as L

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DESIGN_SHA = "bc3bdfbc560a215a16a579574f1c6505c9b80b126b38eba6bf5130824eae5196"
SCHEMA = "magi_hg.etgi_v1.protocol.v1"
DESIGN_DOC = "docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md"

HISTORICAL_FROZEN = {
    "docs/MAGI_HG_ANALYTIC_MOMENT_EMISSION_IDENTIFICATION_DESIGN.zh-CN.md":
        "c2f01434196bba73395b5ef9bc498c75d9940514bc4b0d0065feaa76989e2afc",
    "results/magi_hg/amei_v1_protocol.json":
        "3884293c8258f133272f311eed3c5e57b3bab6e8843c66b7ca0fbf9b745f722c",
    "results/magi_hg/amei_v1_score.json":
        "61b72539845e0123d5b378a61477652ee292fe0c8d7faa54c62a1cb2864c09a1",
    "results/magi_hg/amei_v1_validation.json":
        "2fe4500d25225b9ccafbc4d7e4d6adae1cd3e04d44af2e6fb1e1fcf269a2ef70",
    "docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md":
        "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822",
    "results/magi_hg/stca_v1_protocol.json":
        "ff9906290b8d143463fefc868919d0eb2689cf0456beb5e56bac83cbbabbac3c",
    "results/magi_hg/stca_v1_score.json":
        "97d7b91a40d3e1b08fa04144e9d559a85260898a06e7f537cd7db355faa6c1e1",
    "results/magi_hg/stca_v1_validation.json":
        "a0ef1fb6913a63fe1df69a056aaf37b6c779af48afc67c2f769e2589c45cf200",
    "results/magi_hg/nrc_bridge_b2_score.json":
        "d0f74d8664cb3b6f39403f3e28f5337b4bb2dce6991dca9fe2e2073af6211ae7",
    "results/magi_hg/nrc_bridge_b4_score.json":
        "3fb35e52fc53f202d87b0de6505b877e721d65b5d48a9cfa641a4a99bedb5576",
    "results/magi_hg/p0d_quadrature_tail_audit_score.json":
        "4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36",
    "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json":
        "986dab7c4a7470aa2f13d784c898fe8024aa39ab38bd94ab902909a3aaf44b67",
    "results/magi_hg/p0h_stationary_calibration_score.json":
        "799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628",
    "results/magi_hg/p0i_laplace_direct_score.json":
        "805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3",
    "results/magi_hg/p0k_nb_joint_r_score.json":
        "83f73aa2c9180d5e04b47e99cae5dd894b529837a96e288a70578939f9cfbf1b",
    "results/magi_hg/p0l_variance_decomposition_score.json":
        "d216fe9206d8534c032cc328ca181605e54bca7a3c2e0767c6623c54c2187c9f",
    "results/magi_hg/p0m_stationary_generation_audit_score.json":
        "52226ff07b10eefb2c240a6685abd9aa18a66e19a55a0f488c46077ab63d5633",
    "results/magi_hg/p0n_gauge_whitening_score.json":
        "c15aa507272f24298dfd6f8f1d9d1066d6fc67d100b71d78dbff0f3f712166e1",
    "results/magi_hg/p0o_gradient_mode_audit_score.json":
        "10854c10fde12bff3a57219a9b353ddd6b99f60a3e78b0e8df066afb59b874f0",
}

HISTORICAL_FAILS = {
    "results/magi_hg/nrc_bridge_b2_score.json": ["B2-GH"],
    "results/magi_hg/nrc_bridge_b4_score.json": ["B4-MARGINAL"],
    "results/magi_hg/p0d_quadrature_tail_audit_score.json": [
        "G-ARCHIVE", "G-QUAD", "G-QUAD-XCHECK", "G-TAIL"],
    "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json": [
        "D2-ARCHIVE", "D2-GH", "D2-QUAD", "D2-TAIL"],
    "results/magi_hg/p0h_stationary_calibration_score.json": ["H-CAL", "H-VAR-ABS"],
    "results/magi_hg/p0i_laplace_direct_score.json": ["I-DATA", "I-GRAD-FD"],
    "results/magi_hg/p0k_nb_joint_r_score.json": ["K-JOINT-GAIN"],
    "results/magi_hg/p0l_variance_decomposition_score.json": ["L-GH"],
    "results/magi_hg/p0m_stationary_generation_audit_score.json": [
        "M-GH", "M-MC", "M-SLOW"],
    "results/magi_hg/p0n_gauge_whitening_score.json": ["N-EQUIV", "N-WHITEN-GAIN"],
    "results/magi_hg/p0o_gradient_mode_audit_score.json": ["O-PROFILE"],
}

ETGI_CORE_FILES = (
    "experiments/magi_hg_round/etgi_v1_common.py",
    "experiments/magi_hg_round/etgi_v1_laplace.py",
    "experiments/magi_hg_round/etgi_v1_a_transfer.py",
    "experiments/magi_hg_round/etgi_v1_b_clamp.py",
    "experiments/magi_hg_round/etgi_v1_c_emission.py",
    "experiments/magi_hg_round/etgi_v1_d_synthetic.py",
    "experiments/magi_hg_round/etgi_v1_e_fit.py",
    "experiments/magi_hg_round/etgi_v1_f_fit.py",
    "experiments/magi_hg_round/etgi_v1_g_eval.py",
    "experiments/magi_hg_round/etgi_v1_score.py",
    "scripts/magi_hg_etgi_v1_freeze_protocol.py",
)


def sha_file(rel: str) -> str:
    path = ROOT / rel
    if not path.is_file():
        raise RuntimeError(f"missing file: {rel}")
    return C.sha_file(path)


def verify_map(name: str, expected: dict) -> dict:
    actual = {}
    bad = []
    for rel, exp in expected.items():
        got = sha_file(rel)
        actual[rel] = got
        if got != exp:
            bad.append({"path": rel, "expected": exp, "actual": got})
    if bad:
        raise RuntimeError(f"{name} SHA mismatch: {bad}")
    return {"name": name, "count": len(expected), "all_ok": True, "actual": actual}


def verify_historical_fails() -> dict:
    out = {}
    bad = []
    for rel, gates in HISTORICAL_FAILS.items():
        doc = C.load_json(ROOT / rel)
        top = doc.get("gates") if isinstance(doc, dict) else None
        vals = {}
        for gate in gates:
            val = top.get(gate) if isinstance(top, dict) else None
            vals[gate] = val if isinstance(val, (bool, int, str)) else None
            if val is not False:
                bad.append({"path": rel, "gate": gate, "value": vals[gate]})
        out[rel] = vals
    if bad:
        raise RuntimeError(f"historical FAIL gates not preserved: {bad}")
    return out


def main() -> dict:
    design_sha = sha_file(DESIGN_DOC)
    if design_sha != EXPECTED_DESIGN_SHA:
        raise RuntimeError(f"design SHA mismatch: {design_sha} != {EXPECTED_DESIGN_SHA}")
    hist_map = verify_map("historical_frozen", HISTORICAL_FROZEN)
    fail_map = verify_historical_fails()
    bridge_proto, info, bridge_ctx = B.bridge_protocol_context()
    if not (bridge_ctx.get("all_ok") and bridge_ctx.get("readonly_all_ok")
            and bridge_ctx.get("protocol_sha_ok")):
        raise RuntimeError("Bridge protocol context failed")
    bridge_frozen = B.frozen_checks()
    if not bridge_frozen.get("all_ok"):
        raise RuntimeError("Bridge frozen checks failed")
    cache_path = Path(B.COUNT_CACHE)
    if not cache_path.is_file():
        raise RuntimeError(f"missing count cache: {cache_path}")
    cache_sha = C.sha_file(cache_path)
    core_sha = {rel: sha_file(rel) for rel in ETGI_CORE_FILES}

    frozen_checks = {
        "design_sha256": design_sha,
        "design_sha_ok": True,
        "historical_all_ok": bool(hist_map["all_ok"]),
        "historical_count": hist_map["count"],
        "historical_fails_ok": True,
        "historical_fails_checked": len(fail_map),
        "bridge_protocol_all_ok": bool(bridge_ctx["all_ok"]),
        "bridge_readonly_all_ok": bool(bridge_ctx["readonly_all_ok"]),
        "bridge_frozen_all_ok": bool(bridge_frozen["all_ok"]),
        "bridge_frozen_counts": {
            "frozen": int(bridge_frozen.get("frozen_count", 0)),
            "old_readonly": int(bridge_frozen.get("old_readonly_count", 0)),
            "nrc_v1": int(bridge_frozen.get("nrc_v1_count", 0)),
        },
        "count_cache_path": str(cache_path),
        "count_cache_sha256": cache_sha,
        "etgi_core_code_sha256": core_sha,
        "all_ok": True,
    }

    constants = {
        "animals": list(C.ANIMALS),
        "probes": list(C.PROBES),
        "n_obs": int(C.N_OBS),
        "k_dim": int(C.K_DIM),
        "dt": float(C.DT),
        "t_fit": int(C.T_FIT),
        "total_bins": int(C.TOTAL_BINS),
        "d_seeds": list(C.D_SEEDS),
        "d_synth_seed_prefix": C.D_SYNTH_SEED_PREFIX,
        "d_init_seed_prefix": C.D_INIT_SEED_PREFIX,
        "d_fd_seed_prefix": C.D_FD_SEED_PREFIX,
        "d_test_seed_prefix": C.D_TEST_SEED_PREFIX,
        "d_t": int(C.D_T),
        "d_m": int(C.D_M),
        "d_base_seed": int(C.D_BASE_SEED),
        "d_gh_match_order": int(C.D_GH_MATCH_ORDER),
        "d_lbfgs_maxiter": int(C.D_LBFGS_MAXITER),
        "d_lbfgs_ftol": float(C.D_LBFGS_FTOL),
        "d_lbfgs_gtol": float(C.D_LBFGS_GTOL),
        "d_mode_tol": float(C.D_MODE_TOL),
        "d_mode_grad_tol": float(C.D_MODE_GRAD_TOL),
        "d_kkt_tol": float(C.D_KKT_TOL),
        "d_fd_eps": list(C.D_FD_EPS),
        "d_fd_dirs": int(C.D_FD_DIRS),
        "d_fd_tol": float(C.D_FD_TOL),
        "d_rec_tols": {
            "mean_rel": float(C.D_REC_MEAN_REL_TOL),
            "var_rel": float(C.D_REC_VAR_REL_TOL),
            "cov_frob": float(C.D_REC_COV_FROB_TOL),
            "nll_gap": float(C.D_REC_NLL_GAP_TOL),
            "min_seed_frac": float(C.D_REC_MIN_SEED_FRAC),
        },
        "d_test_t": int(C.D_TEST_T),
        "e_fit_maxiter": int(C.E_FIT_MAXITER),
        "e_fit_ftol": float(C.E_FIT_FTOL),
        "e_fit_gtol": float(C.E_FIT_GTOL),
        "e_kkt_tol": float(C.E_KKT_TOL),
        "e_select_split": list(C.E_SELECT_SPLIT),
        "e_val_split": list(C.E_VAL_SPLIT),
        "e_full_split": list(C.E_FULL_SPLIT),
        "e_restarts": int(C.E_RESTARTS),
        "e_restart_seed_prefix": C.E_RESTART_SEED_PREFIX,
        "e_restart_perturb": float(C.E_RESTART_PERTURB),
        "e_val_gh_order": int(C.E_VAL_GH_ORDER),
        "f_fit_maxiter": int(C.F_FIT_MAXITER),
        "f_fit_ftol": float(C.F_FIT_FTOL),
        "f_fit_gtol": float(C.F_FIT_GTOL),
        "f_kkt_tol": float(C.F_KKT_TOL),
        "param_bounds": {
            "corr_chol_max": float(C.PARAM_CORR_CHOL_MAX),
            "corr_raw": list(C.PARAM_CORR_RAW_BOUNDS),
            "q_log_scale": list(C.PARAM_Q_LOG_SCALE_BOUNDS),
            "v0_log_scale": list(C.PARAM_V0_LOG_SCALE_BOUNDS),
            "A": list(C.PARAM_A_BOUNDS),
            "mu0": list(C.PARAM_MU0_BOUNDS),
            "C": list(C.PARAM_C_BOUNDS),
            "b": list(C.PARAM_B_BOUNDS),
            "r": list(C.PARAM_R_BOUNDS),
            "gain": list(C.PARAM_GAIN_BOUNDS),
            "tau": list(C.PARAM_TAU_BOUNDS),
        },
        "gauge": {
            "c_norm_target_default": float(C.C_NORM_TARGET_DEFAULT),
            "c_fix_norm": bool(C.PARAM_C_FIX_NORM),
            "gauge_default": C.PARAM_C_GAUGE_DEFAULT,
            "q_hidden_var": float(C.PARAM_Q_HIDDEN_VAR),
            "hidden_sign": "argmax(abs(vh[-1])) positive; tie-break first index",
            "pivot_rule": "min cond(C[comb,:]) over combinations; strict improvement 1e-12",
        },
        "optimizer": {
            "memory": int(C.FIT_LBFGS_MEMORY),
            "ls_max_backtracks": int(C.FIT_LS_MAX_BACKTRACKS),
            "armijo_c1": float(C.FIT_ARMIJO_C1),
            "step_cap_raw": float(C.FIT_STEP_CAP_RAW),
            "ftol_streak": int(C.FIT_FTOL_STREAK),
            "ftol_require_gtol": bool(C.FIT_FTOL_REQUIRE_GTOL),
        },
        "a_lags": list(C.LAGS_A),
        "a_boot_b": int(C.A_BOOT_B),
        "a_boot_block": int(C.A_BOOT_BLOCK),
        "a_match_order": int(C.A_MATCH_ORDER),
        "a_match_tol": float(C.A_MATCH_TOL),
        "a_match_max_iter": int(C.A_MATCH_MAX_ITER),
        "a_train_window": list(C.TRAIN_WINDOW_A),
        "a_eval_window": list(C.EVAL_WINDOW_A),
        "a_eval_obs_full": list(C.EVAL_OBS_FULL_A),
        "b_r4_bounds": list(C.R4_BOUNDS),
        "b_match_order": int(C.B_MATCH_ORDER),
        "b_match_tol": float(C.B_MATCH_TOL),
        "b_match_max_iter": int(C.B_MATCH_MAX_ITER),
        "b_eval_order_repro": int(C.B_EVAL_ORDER_REPRO),
        "b_eval_order_scan": int(C.B_EVAL_ORDER_SCAN),
        "b_rmin_grid": list(C.RMIN_GRID_B),
        "b_tail_thresholds": list(C.B_EVAL_TAIL_THRESHOLDS),
        "c_fit_maxiter": int(C.C_FIT_MAXITER),
        "c_gh_fit_order": int(C.C_FIT_GH_ORDER),
        "c_gh_eval_order": int(C.C_EVAL_GH_ORDER),
        "c_gh_consistency_order": int(C.C_CONSISTENCY_ORDER),
        "c_gain_grid": list(C.GAIN_GRID_C),
        "c_tau_grid": list(C.TAU_GRID_C),
        "c_r_profile_grid": list(C.R_PROFILE_GRID_C),
        "c_link_configs_raw": [
            {"link": link, "gain_or_tau": val} for link, val in C.LINK_CONFIGS_C
        ],
        "c2_fit_maxiter": int(C.C2_FIT_MAXITER),
        "c2_kkt_tol": float(C.C2_KKT_TOL),
        "a_gh_moment_order": int(C.A_GH_MOMENT_ORDER),
        "a_gh_order_cross": list(C.A_GH_ORDER_CROSS),
        "a_gh_var_tol": float(C.A_GH_VAR_TOL),
        "a_match_abs_tol": float(C.A_MATCH_ABS_TOL),
        "a_match_rel_tol": float(C.A_MATCH_REL_TOL),
        "a_identity_abs_tol": float(C.A_IDENTITY_ABS_TOL),
        "a_identity_rel_tol": float(C.A_IDENTITY_REL_TOL),
        "a_alpha_tol": float(C.A_ALPHA_TOL),
        "a_bound_tol": float(C.A_BOUND_TOL),
        "a_zero_var_tol": float(C.A_ZERO_VAR_TOL),
        "a_nb_r": float(C.A_NB_R),
        "a_boot_seed_prefix": C.A_BOOT_SEED_PREFIX,
        "a_boot_ci": float(C.A_BOOT_CI),
        "a_bayes_boot_weight_floor": float(C.A_BAYES_BOOT_WEIGHT_FLOOR),
        "b_archive_order": int(C.B_ARCHIVE_ORDER),
        "b_archive_abs_tol": float(C.B_ARCHIVE_ABS_TOL),
        "b_archive_rel_tol": float(C.B_ARCHIVE_REL_TOL),
        "b_archive_count_tol": int(C.B_ARCHIVE_COUNT_TOL),
        "b_r_poisson_limit": float(C.B_R_POISSON_LIMIT),
        "b_pit_seed_prefix": C.B_PIT_SEED_PREFIX,
        "b_pit_illegal_tol": float(C.B_PIT_ILLEGAL_TOL),
        "c_profile_intercept_bounds": list(C.C_PROFILE_INTERCEPT_BOUNDS),
        "c_profile_intercept_tol": float(C.C_PROFILE_INTERCEPT_TOL),
        "c_profile_golden_maxiter": int(C.C_PROFILE_GOLDEN_MAXITER),
        "c_profile_r_tie_tol": float(C.C_PROFILE_R_TIE_TOL),
        "c_families": list(C.C_FAMILIES),
        "c_consistency_abs_tol": float(C.C_CONSISTENCY_ABS_TOL),
        "c_consistency_rel_tol": float(C.C_CONSISTENCY_REL_TOL),
        "c_consistency_ymax": int(C.C_CONSISTENCY_YMAX),
        "c_consistency_origin_indices": list(C.C_CONSISTENCY_ORIGIN_INDICES),
        "c_consistency_horizon_indices": list(C.C_CONSISTENCY_HORIZON_INDICES),
        "c_consistency_zbound": float(C.C_CONSISTENCY_ZBOUND),
        "exp_linear_smooth_width": float(L.EXP_LINEAR_SMOOTH_WIDTH),
        "c_pit_seed_prefix": C.C_PIT_SEED_PREFIX,
        "c_pit_illegal_tol": float(C.C_PIT_ILLEGAL_TOL),
        "c_j3": {
            "a": list(C.C_J3_A),
            "v": list(C.C_J3_V),
            "rho": float(C.C_J3_RHO),
            "k": list(C.C_J3_K),
            "draws": int(C.C_J3_DRAWS),
            "seed": int(C.C_J3_SEED),
            "ess_min_historical": int(C.C_J3_ESS_MIN_HISTORICAL),
        },
        "c2_fit_gtol": float(C.C2_FIT_GTOL),
        "g": {
            "boot_b": int(C.G_BOOT_B),
            "boot_block": int(C.G_BOOT_BLOCK),
            "lags": list(C.G_LAGS),
            "pit_ks_tol": float(C.G_PIT_KS_TOL),
            "pit_mean_tol": float(C.G_PIT_MEAN_TOL),
            "pit_var_tol": float(C.G_PIT_VAR_TOL),
            "tail_abs_tol": float(C.G_TAIL_ABS_TOL),
            "cov_rel_frob_tol": float(C.G_COV_REL_FROB_TOL),
            "lag1_abs_tol": float(C.G_LAG1_ABS_TOL),
            "nll_improve_tol": float(C.G_NLL_IMPROVE_TOL),
            "freegen_draws": int(C.G_FREEGEN_DRAWS),
            "freegen_steps": int(C.G_FREEGEN_STEPS),
            "freegen_seed_prefix": C.G_FREEGEN_SEED_PREFIX,
            "cov_gh_order": int(C.G_COV_GH_ORDER),
            "pit_order": int(C.G_PIT_ORDER),
            "pit_var_target": float(C.G_PIT_VAR_TARGET),
            "mc_ci": float(C.G_MC_CI),
            "dev_caveat": C.G_DEV_CAVEAT,
            "boot_seed_prefix": C.G_BOOT_SEED_PREFIX,
            "pit_seed_prefix": C.G_PIT_SEED_PREFIX,
            "eval_seed_prefix": C.G_EVAL_SEED_PREFIX,
        },
    }

    protocol = {
        "schema": SCHEMA,
        "protocol_path": str(C.PROTOCOL_PATH.relative_to(ROOT)),
        "design_doc": DESIGN_DOC,
        "design_sha256": design_sha,
        "status_text": C.ETGI_STATUS_TEXT,
        "baseline_commit": C.ETGI_BASELINE_COMMIT,
        "same_mice_caveat": C.SAME_MICE_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "amei_p1_status": "HOLD",
        "amei_p1_freegen": False,
        "hold_note": (
            "AMEI P1 continues HOLD (P1-FREEGEN=false); HNU1, high-dimensional "
            "nonlinearity, and real joint drift remain HOLD; no promotion this round."
        ),
        "historical_frozen": dict(HISTORICAL_FROZEN),
        "historical_fails": dict(HISTORICAL_FAILS),
        "historical_verified": hist_map,
        "historical_fails_verified": fail_map,
        "bridge_protocol_checks": {
            "protocol_path": bridge_ctx["protocol_path"],
            "protocol_sha256": bridge_ctx["protocol_sha256"],
            "protocol_sha_expected": bridge_ctx["protocol_sha_expected"],
            "protocol_sha_ok": bool(bridge_ctx["protocol_sha_ok"]),
            "design_sha256": bridge_ctx["design_sha256"],
            "design_sha_ok": bool(bridge_ctx["design_sha_ok"]),
            "readonly_all_ok": bool(bridge_ctx["readonly_all_ok"]),
            "readonly_count": int(bridge_ctx["readonly_count"]),
            "frozen_all_ok": bool(bridge_frozen["all_ok"]),
            "all_ok": bool(bridge_ctx["all_ok"] and bridge_frozen["all_ok"]),
        },
        "frozen_checks": frozen_checks,
        "constants": constants,
        "historical_amei_thresholds": C.AMEI_HISTORICAL_THRESHOLDS,
        "gates": {
            "A": "72 animal-probe transfer audit complete finite; analytic identities and bounds within preregistered tolerances",
            "B": "matched clamp independent audit complete finite; clamp attribution explicit; repro errors in tolerance",
            "C": "C1 numerical consistency and C2 all fits converged KKT<=C2_KKT_TOL finite",
            "D": "all numerical gates (FD/mode/KKT) and >=0.8 seeds recovery per truth x d; else stop E",
            "E": "all E candidate/baseline fits converged KKT<=E_KKT_TOL finite; else stop F",
            "F": "all F candidate/baseline fits converged KKT<=F_KKT_TOL finite; research-only single-animal shared latent",
            "G": "development evaluation reported with fixed thresholds; no promotion this round regardless of outcome",
        },
        "outputs": {
            "protocol_path": "results/magi_hg/etgi_v1_protocol.json",
            "a_path": "results/magi_hg/etgi_v1_a_transfer.json",
            "b_path": "results/magi_hg/etgi_v1_b_clamp.json",
            "c_path": "results/magi_hg/etgi_v1_c_emission.json",
            "c2_cells_dir": "results/magi_hg/etgi_v1_c2_cells",
            "d_path": "results/magi_hg/etgi_v1_d_synthetic.json",
            "e_path": "results/magi_hg/etgi_v1_e_fit.json",
            "f_path": "results/magi_hg/etgi_v1_f_fit.json",
            "g_path": "results/magi_hg/etgi_v1_g_eval.json",
            "score_path": "results/magi_hg/etgi_v1_score.json",
            "validation_path": "results/magi_hg/etgi_v1_validation.json",
            "results_report_path": C.RESULTS_DOC_PATH,
        },
        "protocol_semantics": {
            "protocol_sha256": "canonical body SHA excluding protocol_sha256 field",
            "protocol_file_sha256": "raw file bytes SHA stored separately",
            "derived_artifacts": "protocol_sha256 equals canonical body SHA of frozen protocol",
        },
        "compliance": {
            "new_files_only": True,
            "historical_unchanged": True,
            "no_silent_hessian_jitter": True,
            "no_silent_clip_reinterpretation": True,
            "no_threshold_change_after_final_results": True,
            "no_promotion_this_round": True,
        },
        "all_finite": True,
    }
    if not C.all_finite_obj(protocol):
        raise RuntimeError("protocol contains non-finite values")
    protocol["protocol_sha256"] = C.protocol_body_sha256(protocol)
    protocol["all_finite"] = bool(C.all_finite_obj(protocol))
    C.write_json(C.PROTOCOL_PATH, protocol)
    file_sha = C.sha_file(C.PROTOCOL_PATH)
    ctx = C.protocol_context()
    if not ctx["checks"]["all_ok"]:
        raise RuntimeError(f"protocol verification failed: {ctx['checks']}")
    print(json.dumps({
        "protocol": str(C.PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": protocol["protocol_sha256"],
        "protocol_file_sha256": file_sha,
        "design_sha256": design_sha,
        "historical_count": hist_map["count"],
        "historical_fails_count": len(fail_map),
        "bridge_frozen_all_ok": bool(bridge_frozen["all_ok"]),
        "etgi_core_count": len(core_sha),
        "all_finite": protocol["all_finite"],
    }, indent=1))
    return protocol


if __name__ == "__main__":
    main()
