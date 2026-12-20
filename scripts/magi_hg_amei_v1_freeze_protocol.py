"""Freeze AMEI v1 protocol without modifying any historical artifact."""
from __future__ import annotations

import math
from pathlib import Path

from experiments.magi_hg_round import amei_v1_common as A
from experiments.magi_hg_round import nrc_bridge_common as B

DESIGN_SHA256 = "b357de226961257966f2b2a1c0bc71aa8ca91da36035c9fa5a712a208432cb0e"
STCA_DESIGN_SHA = "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822"
STCA_PROTOCOL_SHA = "ff9906290b8d143463fefc868919d0eb2689cf0456beb5e56bac83cbbabbac3c"
STCA_SCORE_SHA = "97d7b91a40d3e1b08fa04144e9d559a85260898a06e7f537cd7db355faa6c1e1"
STCA_VALIDATION_SHA = "a0ef1fb6913a63fe1df69a056aaf37b6c779af48afc67c2f769e2589c45cf200"


def main() -> dict:
    design_sha = A.sha_file(A.DESIGN_PATH)
    if design_sha != DESIGN_SHA256:
        raise RuntimeError(f"design SHA mismatch: {design_sha}")
    if A.sha_file("docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md") != STCA_DESIGN_SHA:
        raise RuntimeError("STCA design modified")
    if A.sha_file("results/magi_hg/stca_v1_protocol.json") != STCA_PROTOCOL_SHA:
        raise RuntimeError("STCA protocol modified")
    if A.sha_file("results/magi_hg/stca_v1_score.json") != STCA_SCORE_SHA:
        raise RuntimeError("STCA score modified")
    if A.sha_file("results/magi_hg/stca_v1_validation.json") != STCA_VALIDATION_SHA:
        raise RuntimeError("STCA validation modified")

    # Verify Bridge/NRC context read-only.
    protocol_bridge, info, ctx = B.bridge_protocol_context()
    if not (ctx.get("all_ok") and ctx.get("readonly_all_ok") and ctx.get("protocol_sha_ok")):
        raise RuntimeError("Bridge protocol context failed")
    frozen = B.frozen_checks()
    if not frozen.get("all_ok"):
        raise RuntimeError("Bridge frozen checks failed")

    stca_proto = A.load_json("results/magi_hg/stca_v1_protocol.json")
    preserved = {}
    for key in ("frozen_expected", "old_readonly_expected", "nrc_v1_protected",
                "bridge_frozen_expected", "stca_readonly_extra"):
        preserved.update(stca_proto.get(key, {}))
    for item in stca_proto.get("readonly_sources", []):
        path = str(item.get("path", ""))
        sha = str(item.get("sha256", ""))
        if path.startswith("/tmp/"):
            continue
        if path in preserved and preserved[path] != sha:
            raise RuntimeError(f"readonly source SHA conflict for {path}")
        preserved[path] = sha
    stca_files = [
        "docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md",
        "results/magi_hg/stca_v1_protocol.json",
        "results/magi_hg/stca_v1_score.json",
        "results/magi_hg/stca_v1_validation.json",
        "scripts/magi_hg_stca_v1_freeze_protocol.py",
        "experiments/magi_hg_round/stca_v1_common.py",
        "experiments/magi_hg_round/stca_v1_p0.py",
        "experiments/magi_hg_round/stca_v1_p0m.py",
        "experiments/magi_hg_round/stca_v1_p0a.py",
        "experiments/magi_hg_round/stca_v1_p1o.py",
        "experiments/magi_hg_round/stca_v1_nb.py",
        "experiments/magi_hg_round/stca_v1_audit.py",
    ]
    for rel in stca_files:
        preserved[rel] = A.sha_file(rel)
    # Add all legacy/frozen maps explicitly; verify each now.
    A.verify_sha_map(preserved, "preserved_history")

    amei_code = {}
    for rel in sorted((A.ROOT / "experiments/magi_hg_round").glob("amei_v1_*.py")):
        rel_s = str(rel.relative_to(A.ROOT))
        amei_code[rel_s] = A.sha_file(rel_s)

    proto = {
        "schema": A.PROTOCOL_SCHEMA,
        "design_doc": A.DESIGN_PATH,
        "design_sha256": design_sha,
        "protocol_path": A.PROTOCOL_PATH,
        "same_mice_caveat": A.SAME_MICE_CAVEAT,
        **A.REQUIRED_TOP,
        "compliance": {
            "frozen_unchanged": True,
            "new_files_only": True,
            "no_old_p1_fit_reference_as_independent": True,
            "no_silent_jitter_or_clip_reinterpretation": True,
            "historical_nb_pit_preserved": True,
            "conditional_vs_free_generation_separated": True,
        },
        "common": {
            "animals": list(B.ANIMALS),
            "priority_animals": ["CSH_ZAD_029", "KS094"],
            "arms": ["S2", "S3"],
            "base_arm": "S2",
            "dt": float(B.DT),
            "logdt": float(math.log(float(B.DT))),
            "k_dim": int(B.K_DIM),
            "probes": [int(x) for x in B.PROBES],
            "pool": [int(x) for x in B.POOL],
            "fit_bins": int(B.FIT_BINS),
            "total_bins": int(B.TOTAL_BINS),
            "origins": [int(x) for x in B.ORIGINS],
            "horizon": int(B.HORIZON),
            "h4": 4,
            "h8": int(B.HORIZON),
            "train_origins": [int(x) for x in B.S3_TRAIN_ORIGINS],
            "train_horizon": int(B.S3_TRAIN_HORIZON),
            "train_end_bin": int(A.TRAIN_END_BIN),
            "free_window_start": int(A.FREE_WINDOW_START),
            "free_window_end": int(A.FREE_WINDOW_END),
            "free_steps": int(A.FREE_STEPS),
            "free_draws": int(A.FREE_DRAWS),
            "tail_thresholds": list(A.TAIL_THRESHOLDS),
            "rmin_grid": list(A.RMIN_GRID),
            "p0b_cell_path_pattern": "results/magi_hg/p0b_distribution_ablation_cells/{animal}_p0b_distribution_ablation_cell.json",
        },
        "nb_audit": {
            "section": "P0-3",
            "order": 64,
            "r_grid": [0.05, 0.1, 1.0, 10.0, 100.0],
            "lam_grid": [0.2, 0.7, 1.5, 4.7, 12.0, 40.0],
            "y_grid": [0, 1, 2, 3, 5, 10, 25, 60],
            "mp_dps": 80,
            "unit_tol": 1e-11,
            "identity_tol": 1e-12,
            "raw_pit_legality_tol": 1e-12,
            "replay_stca_p1": True,
            "stca_fit_identity_tol": 1e-11,
            "stca_archive": "results/magi_hg/stca_v1_score.json",
            "stca_protocol": "results/magi_hg/stca_v1_protocol.json",
            "pit_seed_prefix_preserved": "magi_hg.stca_v1.nb_pit|",
            "definition_wrong": "CDF_prev=E_GH[betainc(r,y,lam/(lam+r))] for y>0 else 0",
            "definition_correct": "CDF_prev=E_GH[betainc(r,y,r/(r+lam))] for y>0 else 0; PIT=CDF_prev+U*pmf",
        },
        "moments": {
            "section": "P0-1",
            "j0_draws": 2048,
            "gh_order_main": 24,
            "gh_order_check": 64,
            "gh_order_convergence": [16, 24, 32, 48, 64],
            "dblquad_epsabs": 1e-12,
            "dblquad_epsrel": 1e-10,
            "is_draws": 200000,
            "is_tail_threshold": 50,
            "is_ess_min": 20000,
            "is_se_tol": 3.0,
            "mc_rel_frob_tol": 0.08,
            "convergence_rel_tol": 2e-5,
            "dblquad_rel_tol": 2e-6,
            "mean_match_tol": 1e-8,
            "psd_tol": 1e-8,
            "priority_softplus_animals": ["CSH_ZAD_029", "KS094"],
            "synthetic": {
                "seed": 20261221,
                "A": [[0.9, 0.0], [0.0, 0.75]],
                "Q_diag": [0.04, 0.06],
                "W": [[0.8, 0.2], [0.1, 0.9], [0.5, -0.4], [-0.3, 0.7]],
                "b": [0.1, -0.2, 0.3, 0.0],
                "r": [1.5, 2.0, 3.0, 5.0],
                "horizon": 4,
                "origins": 16,
            },
            "j1_archived_mc_admissibility": {
                "admissible_if_trace_rel_se_le": 0.08,
                "within_tol_requires": [
                    "S_cond_rel_frob <= mc_rel_frob_tol",
                    "S_pooled_rel_frob <= mc_rel_frob_tol",
                    "lag1 max_abs_diff <= mc_rel_frob_tol",
                ],
                "nonadmissible_acceptance": "trace_z_approx <= 3.0",
                "note": ("mc_rel_frob_tol=0.08 is unchanged; repeated heavy-tail MC2048 "
                         "nonconvergence is explicitly flagged and never labeled within tolerance; "
                         "analytic trace SE and trace z are diagnostic only"),
            },
        },
        "factorial": {
            "section": "P0-2",
            "models": ["E0", "E1", "E2", "E3", "E4", "E5"],
            "base_arm": "S2",
            "rmin_grid": list(A.RMIN_GRID),
            "r_bounds": [0.01, 1e6],
            "selection": "training_window_mixture_nll_equal_animal_probe_weight",
            "eval_gh_order": 128,
            "train_gh_order": 64,
            "cov_gh_order": 16,
            "cov_gh_check_order": 32,
            "free_draws": int(A.FREE_DRAWS),
            "free_steps": int(A.FREE_STEPS),
            "free_window_start": int(A.FREE_WINDOW_START),
            "free_window_end": int(A.FREE_WINDOW_END),
            "tail_thresholds": list(A.TAIL_THRESHOLDS),
            "mean_match_tol": 1e-8,
            "psd_tol": 1e-8,
            "pit_legality_tol": 1e-12,
            "conditional_seed_prefix": "magi_hg.amei_v1.factorial.pit|",
            "free_seed_prefix": "magi_hg.amei_v1.factorial.free|",
            "layer_rule": "conditional per-cell scores never labeled generative; free generation only fixed stationary parameters",
        },
        "p1_admission": {
            "section": "P1",
            "model": "fixed_parameter_softplus_nb_stationary_state_space",
            "fit_start": 0,
            "fit_end": int(B.FIT_BINS),
            "eval_start": int(B.FIT_BINS),
            "eval_end": int(B.TOTAL_BINS),
            "moment_horizon": 4,
            "moment_mc_draws": 4096,
            "moment_gh_order": 24,
            "eval_gh_order": 128,
            "r_gh_order": 64,
            "r_bounds": [0.01, 1e6],
            "r_profile_grid_count": 9,
            "free_steps": int(B.TOTAL_BINS - B.FIT_BINS),
            "free_draws": 16,
            "sensitivity_b_shift": 0.05,
            "sensitivity_scale": 0.05,
            "marginal_pit_ks_max": 0.20,
            "marginal_mean_rel_mae_max": 0.50,
            "marginal_var_rel_mae_max": 1.00,
            "marginal_tail_abs_mae_max": 0.10,
            "moment_mc_rel_frob_max": 0.15,
            "moment_emp_rel_frob_max": 1.00,
            "moment_psd_tol": 1e-8,
            "freegen_mean_rel_mae_max": 0.50,
            "freegen_var_rel_mae_max": 1.00,
            "freegen_lag1_abs_max": 0.25,
            "freegen_tail_abs_mae_max": 0.10,
            "ident_profile_corr_median_min": 0.20,
            "ident_boundary_fraction_max": 0.25,
            "ident_sensitivity_min_abs_delta": 1e-8,
            "seed_prefix_marginal": "magi_hg.amei_v1.p1.marginal|",
            "seed_prefix_moment_mc": "magi_hg.amei_v1.p1.moment_mc|",
            "seed_prefix_free": "magi_hg.amei_v1.p1.free|",
            "gate_rule": "all four P1 admission gates must be true; otherwise status=HOLD without P1 fit",
        },
        "gates": {
            "expected": ["NB-UNIT", "NB-PIT", "NB-PRESERVE",
                         "J1-PLN", "J2-QUAD", "J3-IS", "J-MOMENT",
                         "FACT-COMPLETE", "FACT-FINITE", "FACT-MATCH",
                         "FACT-IDENT", "FACT-SELECT", "FACT-LAYER", "P1-GATE"],
            "p1_entry_requires": ["NB-UNIT", "NB-PIT", "NB-PRESERVE",
                                  "J1-PLN", "J2-QUAD", "J3-IS", "J-MOMENT",
                                  "FACT-COMPLETE", "FACT-FINITE", "FACT-MATCH",
                                  "FACT-IDENT", "FACT-SELECT", "FACT-LAYER"],
        },
        "preserved_sha256": preserved,
        "amei_code_sha256": amei_code,
        "outputs": {
            "nb_audit_path": "results/magi_hg/amei_v1_nb_audit.json",
            "moments_path": "results/magi_hg/amei_v1_moments.json",
            "factorial_path": "results/magi_hg/amei_v1_factorial.json",
            "p1_path": "results/magi_hg/amei_v1_p1.json",
            "score_path": "results/magi_hg/amei_v1_score.json",
            "validation_path": "results/magi_hg/amei_v1_validation.json",
        },
    }
    # The atomic writer checks all values finite.
    A.write_json(A.PROTOCOL_PATH, proto)
    checked = A.verify_protocol()
    if not checked.get("all_ok"):
        raise RuntimeError("AMEI v1 protocol verification failed")
    print("VERIFY_ALL_OK", checked["all_ok"], "PROTOCOL_SHA256", checked["protocol_sha256"])
    print("WROTE", A.PROTOCOL_PATH)
    print("PROTOCOL_SHA256", A.sha_file(A.PROTOCOL_PATH))
    print("PRESERVED_COUNT", len(preserved))
    print("AMEI_CODE_COUNT", len(amei_code))
    return proto


if __name__ == "__main__":
    main()
