"""Freeze P0-H/I/J protocol from read-only frozen artifacts.

Writes results/magi_hg/p0hij_protocol.json. Does not modify any archived file.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md"
OUT = "results/magi_hg/p0hij_protocol.json"
OLD_PROTOCOL = "results/magi_hg/p0defg_protocol.json"


def sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main() -> None:
    if not (ROOT / DESIGN).is_file():
        raise RuntimeError(f"missing {DESIGN}")
    old = json.loads((ROOT / OLD_PROTOCOL).read_text(encoding="utf-8"))
    refs = {}
    for key, val in old["references"].items():
        rel = val["path"]
        if not (ROOT / rel).is_file():
            raise RuntimeError(f"missing old reference {key}: {rel}")
        refs[key] = {"path": rel, "sha256": sha(rel)}
    extra_refs = {
        "p0defg_design": "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md",
        "p0defg_protocol": "results/magi_hg/p0defg_protocol.json",
        "p0defg_results": "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md",
        "p0g_module": "experiments/magi_hg_round/p0g_optimizer_audit.py",
        "p0e_module": "experiments/magi_hg_round/p0e_emission_ablation.py",
        "p0defg_common_module": "experiments/magi_hg_round/p0defg_common.py",
    }
    for key, rel in extra_refs.items():
        if not (ROOT / rel).is_file():
            raise RuntimeError(f"missing extra reference {key}: {rel}")
        refs[key] = {"path": rel, "sha256": sha(rel)}
    frozen_sha = {
        "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md": sha("docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"),
        "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md": sha("docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md"),
        "results/magi_hg/p0defg_protocol.json": sha("results/magi_hg/p0defg_protocol.json"),
        "experiments/magi_hg_round/m6_plds.py": sha("experiments/magi_hg_round/m6_plds.py"),
        "docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md": sha("docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md"),
        "results/magi_hg/p0e_emission_ablation_sim.json": sha("results/magi_hg/p0e_emission_ablation_sim.json"),
    }
    proto = {
        "schema": "magi_hg.p0hij.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design_doc": DESIGN,
        "design_doc_sha256": sha(DESIGN),
        "scored": False,
        "promotion": "none",
        "scope": {
            "real_panel_joint_fit_authorized": False,
            "real_panel_joint_fit_executed": False,
            "same_animals_different_endpoint_not_independent_replication": True,
            "p0_a_gradient_quadrature_decoder_not_substitute": True,
            "no_new_random_seeds_for_p0a": True,
            "no_latent_dimension_expansion": True,
            "thresholds_pre_registered_no_post_hoc_adjustment": True,
            "frozen_archive_read_only": True,
            "p0a_errata_std_resid_count": "10/12 (not 12/12)",
            "p0d_tail_archive_kept_read_only": True,
            "new_modules_use_correct_upper_tail": True,
        },
        "frozen_sha256": frozen_sha,
        "references": refs,
        "common": {
            "animals": ["ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094"],
            "priority_animals": ["CSH_ZAD_029", "KS094"],
            "bin_ms": 250,
            "dt": 0.25,
            "fit_bins": 440,
            "eval_bins": 280,
            "total_bins": 720,
            "origins": [480 + 4 * i for i in range(48)],
            "horizon": 8,
            "h1s": 4,
            "h2s": 8,
            "n_grid": 200,
            "probes": [12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8],
            "tail_thresholds": [10, 20, 50, 100, 200],
            "nll_floor": 1e-300,
            "eta_clip": 40.0,
            "seed_prefix": "magi_hg.p0defg.v1|",
        },
        "fix_ledger": {
            "3.1_tail_direction": {
                "old_p0d_archive": "read_only_not_rewritten",
                "bug": "gammaincc(k, lambda)=P(Y<=k-1) used where P(Y>=k) required",
                "fix": "new modules use gammainc(k, lambda)=P(Y>=k); unit check against direct Poisson sum",
                "tolerances": [10, 20, 50, 100, 200],
                "unit_check_max_abs": 1e-12,
            },
            "6.1_convergence_gates": {
                "old_p0g_G_CONV": "converged or line_search_exhausted",
                "replacement": ["G-TERMINATE", "G-MONO", "G-STATIONARY", "G-REFERENCE", "G-RECOVERY"],
                "line_search_exhausted_passes": False,
                "mono_tol": 1e-8,
                "projected_grad_tol": 1e-4,
                "reference_tol_sim": 1e-3,
                "recovery_mean_rel_tol": 0.25,
                "recovery_var_rel_tol": 0.50,
                "recovery_cov_rel_tol": 0.50,
                "recovery_lag1_rel_tol": 0.50,
            },
            "6.2_lambda_selection": {
                "old_issue": "maximizing penalized objective biases lambda to grid minimum 0.01",
                "rule": "no penalized-objective lambda maximization; use held-out train-window predictive risk, generated-moment error, or explicit variance constraint",
                "p0h_variance_calibration_uses_lambda": False,
            },
            "6.3_variance_calibration": {
                "old_issue": "S-VAR relative to huge E0 error permitted 3617/2188 relative errors",
                "new_metrics": ["cond_var_abs_err", "cond_var_nmae", "cond_var_rel_floor"],
                "cond_var_nmae_tol": 0.25,
                "free_fano_abs_err_tol": 0.50,
                "rel_floor_eps_mean": 0.05,
                "rel_floor_const": 0.05,
                "old_relative_metric_kept_for_reporting": "cond_var_rel_err",
            },
        },
        "p0h": {
            "latent_dim": 4,
            "fit_columns": "probes",
            "models_base": ["E1", "E3"],
            "arms": ["H0", "H1", "H2", "H3", "H4"],
            "arm_spec": {
                "H0": {"model": "E1", "mean_cal": False, "var_cal": False},
                "H1": {"model": "E1", "mean_cal": True, "var_cal": False},
                "H2": {"model": "E1", "mean_cal": True, "var_cal": True},
                "H3": {"model": "E3", "mean_cal": True, "var_cal": False},
                "H4": {"model": "E3", "mean_cal": True, "var_cal": True},
            },
            "reference_frozen_arm": {"name": "E3_frozen", "model": "E3", "mean_cal": False, "var_cal": False},
            "gh_order": 128,
            "lmax": 500.0,
            "root_tol_mean": 1e-12,
            "root_tol_var": 1e-10,
            "b_bounds": [-60.0, 60.0],
            "s_log_bounds": [-9.210340371976184, 4.605170185988092],
            "s_grid_points": 81,
            "var_grid_point_selection": "closest_to_s_1_among_sign_change_brackets",
            "mean_cal_rel_tol": 1e-6,
            "var_cal_rel_tol": 1e-5,
            "calibration_ddof_var": 0,
            "feasible_fraction_min": 0.75,
            "filter_n_steps": 668,
            "filter_max_newton": 25,
            "filter_tol": 1e-8,
            "free_generation": {"draws": 16, "steps": 280, "seed_prefix": "p0e_free|"},
            "pit": {"seed_prefix": "p0e_pit|"},
            "repro": {
                "p0e_cell_pattern": "results/magi_hg/p0e_emission_ablation_cells/{animal}_p0e_emission_ablation_cell.json",
                "param_max_abs_diff": 1e-12,
                "metric_max_abs_diff": 1e-8,
            },
            "gates": ["H-PROTO", "H-DATA", "H-REPRO", "H-CAL", "H-CAUSAL", "H-FINITE", "H-VAR-ABS"],
            "var_abs_gate": {"cond_var_nmae_tol": 0.25, "free_fano_abs_err_tol": 0.50},
        },
        "p0i": {
            "sim_dims": [1, 2],
            "sim_T": 240,
            "sim_n_units": 8,
            "sim_model": "E0",
            "sim_seed_label": "p0i_sim_v1",
            "sim_truth_internal_prefix": "p0g_sim_v1",
            "sim_init_seed_prefix": "p0i_sim_init_v1",
            "real_model": "E1",
            "real_animals": ["ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094"],
            "real_init_seed_prefix": "p0i_real_init_v1",
            "latent_dim_real": 4,
            "arms": ["I0", "I1", "I2", "I3"],
            "fit_cfg": {
                "max_iterations": 35,
                "rel_tol": 1e-8,
                "spectral_cap": 0.995,
                "ridge": 1e-6,
                "m_inner": 25,
                "m_tol": 1e-8,
                "alpha_max_halvings": 12,
                "max_newton": 500,
                "newton_tol": 1e-9,
                "lmax": 500.0,
            },
            "direct": {
                "method": "L-BFGS-B",
                "maxiter_sim": 200,
                "maxiter_real": 200,
                "maxiter_ref": 500,
                "gtol": 1e-5,
                "ftol": 1e-14,
                "maxls": 30,
                "ref_gtol": 1e-7,
                "ref_ftol": 1e-15,
                "raw_bounds": [-40.0, 40.0],
                "raw_diag_bounds": [-20.0, 10.0],
                "chol_floor": 1e-6,
                "c_frobenius_fixed_from_init": True,
                "spectral_cap": 0.995,
                "grad_fd_eps": 1e-5,
                "grad_fd_tol": 1e-4,
                "projected_grad_tol": 1e-4,
                "mono_tol": 1e-8,
                "reference_tol_sim": 1e-3,
                "reference_tol_real": 1e-6,
                "reference_starts": ["common_init", "truth", "jitter_a", "jitter_b"],
                "jitter_seed_prefix": "p0i_jitter_v1",
                "jitter_scale": 0.1,
            },
            "reference_inference": {
                "d1_grid": {"state_sd_span": 8.0, "grid_points_check": [301, 401, 501], "grid_diff_tol": 1e-3},
                "d2_particle": {"n_particles": 20000, "seeds": 3, "seed_prefix": "p0i_pf_v1",
                                 "ess_min_fraction": 0.05},
            },
            "recovery": {
                "mean_rel_tol": 0.25,
                "var_rel_tol": 0.50,
                "proj_cov_rel_tol": 0.50,
                "lag1_cov_rel_tol": 0.50,
            },
            "gates_core": ["I-PROTO", "I-DATA", "I-GRAD-FD", "I-FINITE"],
            "gates_arm": ["G-TERMINATE", "G-MONO", "G-STATIONARY", "G-REFERENCE", "G-RECOVERY"],
        },
        "p0j": {
            "fit_bins": 440,
            "eval_window": [440, 720],
            "arms": ["H0", "H1", "H2", "E3_frozen", "H3", "H4"],
            "primary_arms": ["H0", "E3_frozen"],
            "identity_tol": 1e-12,
            "classification": {
                "ratio_B_over_A_median_min": 2.0,
                "relA_median_max": 0.10,
                "majority_animals_B_gt_A_min": 5,
                "relB_median_min": 0.10,
            },
            "gates": ["J-PROTO", "J-DATA", "J-FINITE", "J-IDENTITY", "J-FIT-CONSISTENT"],
        },
        "gates": {
            "G-ALL-ARCHIVE-READONLY": True,
            "promotion_requires_all_gates_and_explicit_policy": True,
            "no_nll_only_promotion": True,
            "real_panel_joint_fit_authorized": False,
        },
    }
    out = ROOT / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({
        "path": OUT,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "design_doc_sha256": proto["design_doc_sha256"],
        "reference_count": len(refs),
    }, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
