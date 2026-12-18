#!/usr/bin/env python3
"""Freeze the pre-registered P0-K..P0-O + P0-D v2 protocol (new files only)."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_PROTOCOL = "results/magi_hg/p0hij_protocol.json"
DESIGN = "docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_DESIGN.zh-CN.md"
OUT = "results/magi_hg/p0klmnop_protocol.json"


def sha(rel: str) -> str:
    p = ROOT / rel
    if not p.is_file():
        raise FileNotFoundError(rel)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    old = json.loads((ROOT / OLD_PROTOCOL).read_text())
    frozen_expected = {
        # 13 previously frozen files
        "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md": "71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc",
        "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md": "ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6",
        "results/magi_hg/p0defg_protocol.json": "5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2",
        "experiments/magi_hg_round/m6_plds.py": "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e",
        "docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md": "fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c",
        "results/magi_hg/p0e_emission_ablation_sim.json": "968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4",
        "experiments/magi_hg_round/p0defg_common.py": "8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560",
        "experiments/magi_hg_round/p0e_emission_ablation.py": "c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708",
        "experiments/magi_hg_round/p0g_optimizer_audit.py": "9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa",
        "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md": "9a0f0306bc15619539229fcd0ea0ea9188444c44569dc47850007b8ef5cf3695",
        "experiments/magi_hg_round/p0d_quadrature_tail_audit.py": "071a917cea56226d3b0f28a0898313dadd236da228cc7a2163c1dc8a48a18bcf",
        "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md": "b1bfb309de3825e5fa6d5646360e48ba786821dfb530b80d3aaa7025df234583",
        "results/magi_hg/p0hij_protocol.json": "40f404958a53d09865303a5922ec3702c35fe32f53f041d584230d2a2291bacb",
        # 14 read-only files from the previous round
        "experiments/magi_hg_round/p0hij_common.py": "5ad1b085cf3a2f198a8d347737d9381545afe91558f28b3acac7a6bc01939212",
        "experiments/magi_hg_round/p0h_stationary_calibration.py": "38612a720818dbcd92bc430ee2e695b8e14310448b173c78dc2f4df83c0ee675",
        "experiments/magi_hg_round/p0i_laplace_direct.py": "4da5d0d3e166a53f52189e1c9a6950ae628ef528616bc776b857e4a31d86f161",
        "experiments/magi_hg_round/p0j_mismatch_decomposition.py": "0a6c90a7f15b56b48411bf778c3c681d028538b8878045dc543cbdf489ee25b3",
        "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_RESULTS.zh-CN.md": "9afdd05de1ccc165c8222cab9802790fb6fb3958bc7c49d50bbb7122cc4d43da",
        "results/magi_hg/p0h_stationary_calibration_score.json": "799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628",
        "results/magi_hg/p0h_stationary_calibration_validation.json": "aeecaefddcc91acf118ea87a280e8ef07346808c987c458d181003fd3b9a234f",
        "results/magi_hg/p0i_laplace_direct_score.json": "805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3",
        "results/magi_hg/p0i_laplace_direct_validation.json": "3e3e0477ab6c565400ac6bfb62e0e8f7d9f1956ddf78dae0da6f57875eb4e53e",
        "results/magi_hg/p0j_mismatch_decomposition_score.json": "6b3503af48d140e20b1d8e27cabeefecc0255228f8775cd3379788ce4080b862",
        "results/magi_hg/p0j_mismatch_decomposition_validation.json": "efc3967677b43619fbb5f9a920002f92a824e5e8c95b8abee0d02095ca1a296f",
        "results/magi_hg/p0d_quadrature_tail_audit_score.json": "4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36",
        "results/magi_hg/p0d_quadrature_tail_audit_validation.json": "d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230",
        "scripts/magi_hg_p0hij_freeze_protocol.py": "0c93074e0d4328be616ec9ffce166fbc0a7b205430b4eb2bafa40a7058b8a6ed",
    }
    frozen_actual = {}
    for rel, exp in frozen_expected.items():
        act = sha(rel)
        if act != exp:
            raise RuntimeError(f"frozen SHA mismatch for {rel}: {act} != {exp}")
        frozen_actual[rel] = act

    # Carry forward the previous round's references and recompute all SHAs.
    references = copy.deepcopy(old["references"])
    for key, rec in references.items():
        path = rec["path"]
        rec["sha256"] = sha(path)

    new_refs = {
        "p0klmnop_design": DESIGN,
        "p0klmnop_freeze_script": "scripts/magi_hg_p0klmnop_freeze_protocol.py",
        "p0klmnop_common_module": "experiments/magi_hg_round/p0klmnop_common.py",
        "p0k_module": "experiments/magi_hg_round/p0k_nb_joint_r.py",
        "p0l_module": "experiments/magi_hg_round/p0l_variance_decomposition.py",
        "p0m_module": "experiments/magi_hg_round/p0m_stationary_generation_audit.py",
        "p0n_module": "experiments/magi_hg_round/p0n_gauge_whitening.py",
        "p0o_module": "experiments/magi_hg_round/p0o_gradient_mode_audit.py",
        "p0d_v2_module": "experiments/magi_hg_round/p0d_v2_quadrature_tail_audit.py",
        "p0hij_common_module": "experiments/magi_hg_round/p0hij_common.py",
        "p0h_module": "experiments/magi_hg_round/p0h_stationary_calibration.py",
        "p0i_module": "experiments/magi_hg_round/p0i_laplace_direct.py",
        "p0j_module": "experiments/magi_hg_round/p0j_mismatch_decomposition.py",
        "p0hij_results": "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_RESULTS.zh-CN.md",
        "p0h_score": "results/magi_hg/p0h_stationary_calibration_score.json",
        "p0h_validation": "results/magi_hg/p0h_stationary_calibration_validation.json",
        "p0i_score": "results/magi_hg/p0i_laplace_direct_score.json",
        "p0i_validation": "results/magi_hg/p0i_laplace_direct_validation.json",
        "p0j_score": "results/magi_hg/p0j_mismatch_decomposition_score.json",
        "p0j_validation": "results/magi_hg/p0j_mismatch_decomposition_validation.json",
        "p0d_score": "results/magi_hg/p0d_quadrature_tail_audit_score.json",
        "p0d_validation": "results/magi_hg/p0d_quadrature_tail_audit_validation.json",
        "p0d_module": "experiments/magi_hg_round/p0d_quadrature_tail_audit.py",
    }
    for key, path in new_refs.items():
        references[key] = {"path": path, "sha256": sha(path)}

    design_sha = sha(DESIGN)
    proto = {
        "schema": "magi_hg.p0klmnop.protocol.v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "design_doc": DESIGN,
        "design_sha256": design_sha,
        "scored": False,
        "promotion": "none",
        "scope": {
            "frozen_archive_read_only": True,
            "thresholds_pre_registered_no_post_hoc_adjustment": True,
            "real_panel_joint_fit_authorized": False,
            "real_panel_joint_fit_executed": False,
            "no_latent_dimension_expansion": True,
            "no_new_random_seeds_for_p0a": True,
            "p0_a_gradient_quadrature_decoder_not_substitute": True,
            "old_fail_and_thresholds_unchanged": True,
            "p0e_tail_fix_does_not_close_p0d": True,
            "same_animals_different_endpoint_not_independent_replication": True,
            "p0d_v2_independent_verdict": True,
            "new_modules_use_correct_upper_tail": True,
            "p0d_tail_archive_kept_read_only": True,
            "real_panel_eval_only_no_joint_fit": True,
        },
        "frozen_sha256": frozen_actual,
        "references": references,
        "common": {
            "animals": old["common"]["animals"],
            "priority_animals": old["common"]["priority_animals"],
            "probes": old["common"]["probes"],
            "dt": old["common"]["dt"],
            "fit_bins": old["common"]["fit_bins"],
            "eval_bins": old["common"]["eval_bins"],
            "total_bins": old["common"]["total_bins"],
            "origins": old["common"]["origins"],
            "horizon": old["common"]["horizon"],
            "gh_order_max": 1024,
            "gh_order_grid": [16, 32, 64, 128, 256, 512, 1024],
            "gh_stable_method": "roots_hermitenorm; standard normal nodes z directly (unscaled; E[z]=0,E[z^2]=1); w_norm=w/sqrt(2*pi); eta=m+sqrt(max(v,0))*z",
            "poisson_tail_upper": "gammainc(k, lambda)",
            "nb_tail_upper": "betainc(k, r, lambda/(lambda+r))",
            "counts_cache": "/tmp/magi_p0_counts_cache.npz",
            "new_seed_prefixes": {
                "p0k": "p0k_nb_sim_v1/p0k_init_v1/p0k_nb_joint_v1",
                "p0l": "p0l_long_v1",
                "p0m": "p0m_stationary_v1",
                "p0n": "p0n_gauge_v1",
                "p0o": "p0o_dir_v1",
                "p0d_v2": "p0d2_quad_v1",
            },
        },
        "fix_ledger": {
            "5.1_nb_joint_r": {
                "problem": "init_general marginal-moment r_i and mstep_general frozen r_i",
                "fix": "K1_joint E-step + latent M-step + posterior-predictive GH M-step for r_i; K0_frozen read-only-style copy",
                "real_hold": True,
            },
            "5.2_variance_decomposition": {
                "problem": "condition/ unconditional variance comparison outside identical estimand",
                "fix": "separate latent var, GH mixture cond var, stationary analytic unconditional var, total variance law, horizon vs pooled empirical var",
                "old_fail_kept": "H-VAR-ABS",
            },
            "5.3_stationary_generation": {
                "problem": "free-generation mean/variance mismatch attribution",
                "fix": "multi-draw>=128, multi-seed=3, steps>=1024, stationary Lyapunov initial state, per-draw SE, z<=3, slow-mode check; no dynamics enhancement",
            },
            "5.4_gauge_whitening": {
                "problem": "latent coordinate gauge freedom",
                "fix": "candidate whitening Pinf'=I and Q'=I-A'A'^T; falsifiable equivalence/flatness/Hessian/optimization test; real data transform audit only",
            },
            "5.5_gradient_mode": {
                "problem": "P0-I gradient/mode errors",
                "fix": "strict exact-Hessian mode, dense-vs-block, fixed-z vs warm/cold profile FD, multi-scale eps, random directions, three positions; P0-I archive read-only",
            },
            "5.6_p0d_v2": {
                "problem": "old GH256 non-convergence and independent quadrature/tail mismatch",
                "fix": "independent stable GH up to 1024, scipy quad crosscheck, correct upper tail gammainc/betainc, S3 training-only window; old P0-D verdict read-only",
            },
        },
        "p0k": {
            "panels": ["k_sim_a", "k_sim_b"],
            "model": "E3",
            "latent_dim": 2,
            "n_units": 8,
            "T_train": 240,
            "T_eval": 240,
            "r_true": [0.8, 1.2, 2.0, 3.5, 6.0, 10.0, 18.0, 30.0],
            "init_seed_prefix": "p0k_init_v1",
            "sim_seed_prefix": "p0k_nb_sim_v1",
            "r_gh_order": 16,
            "eval_origins": [96 + 4 * i for i in range(24)],
            "eval_horizon": 8,
            "predictive_gh_order": 64,
            "max_em_iter": 25,
            "r_bounds": [0.05, 200.0],
            "gates": ["K-PROTO", "K-DATA", "K-SOLVER", "K-FINITE", "K-JOINT-GAIN"],
            "gate_thresholds": {
                "joint_r_error_rel_reduction_min": 0.10,
                "cov0_frobenius_allow_increase": 0.02,
                "lag_cov_mean_frobenius_allow_increase": 0.02,
                "eval_nll_allow_increase": 0.02,
                "e_step_converged_fraction_min": 0.95,
                "F_final_minus_initial_min": -1e-6,
            },
        },
        "p0l": {
            "arms": ["H0", "H1", "H2", "H3", "H4", "E3_frozen"],
            "repro_diff_tol": 1e-8,
            "gh_order_grid": [64, 128, 256, 512, 1024],
            "gh_stationary_rel_tol": 1e-6,
            "gh_predictive_rel_tol": 1e-5,
            "identity_tol": 1e-8,
            "long_steps": 2048,
            "long_seed_prefix": "p0l_long_v1",
            "lags": [1, 2, 4, 8],
            "pair_gh_order": 32,
            "gates": ["L-PROTO", "L-DATA", "L-GH", "L-IDENTITY", "L-DIAG"],
        },
        "p0m": {
            "arms": ["H0", "E3_frozen"],
            "draws": 128,
            "steps": 1024,
            "seeds": 3,
            "seed_prefix": "p0m_stationary_v1",
            "gh_order_grid": [128, 256, 512, 1024],
            "gh_rel_tol": 1e-6,
            "z_tol": 3.0,
            "spectral_radius_max": 0.999,
            "half_window_z_tol": 3.0,
            "old_draws": 16,
            "old_steps": 280,
            "gates": ["M-PROTO", "M-DATA", "M-GH", "M-MC", "M-SLOW", "M-OLD", "M-FINITE"],
        },
        "p0n": {
            "real_arms": ["H0", "E3_frozen"],
            "equiv_abs_tol_logjoint": 1e-8,
            "equiv_abs_tol_laplace": 1e-6,
            "equiv_abs_tol_obs": 1e-10,
            "equiv_abs_tol_pinf": 1e-8,
            "equiv_abs_tol_q_identity": 1e-8,
            "flat_tol": 1e-8,
            "synthetic_key": "n_synth_e1",
            "synthetic_latent_dim": 2,
            "synthetic_n_units": 4,
            "synthetic_T": 120,
            "synthetic_model": "E1",
            "seed_prefix": "p0n_gauge_v1",
            "cap_white": 0.9,
            "cap_orig": 0.995,
            "chol_floor": 1e-6,
            "hessian_zero_tol_rel": 1e-8,
            "cond_ratio_max": 0.8,
            "opt_f_allow_drop": 1e-4,
            "opt_gtol": 1e-6,
            "opt_maxiter": 200,
            "gates": ["N-PROTO", "N-DATA", "N-FINITE", "N-EQUIV", "N-HESSIAN", "N-WHITEN-GAIN"],
        },
        "p0o": {
            "keys": ["ZM_2241", "sim_d2"],
            "init_animals": old["common"]["animals"],
            "positions": ["init", "I0", "I1", "I2"],
            "extra_positions": ["I3"],
            "eps_grid": [1e-3, 1e-4, 1e-5, 1e-6, 1e-7],
            "profile_eps_grid": [1e-3, 1e-4, 1e-5, 1e-6],
            "n_random_directions": 8,
            "strict_mode_tol": 1e-13,
            "strict_mode_gz_tol": 1e-10,
            "strict_mode_maxiter": 200,
            "line_search_c": 1e-4,
            "line_search_f_tol": 2e-12,
            "block_tol": 1e-8,
            "fixedz_tol": 1e-4,
            "profile_tol": 1e-3,
            "floor_safe_min_eig": 1e-8,
            "seed_prefix": "p0o_dir_v1",
            "gates": ["O-PROTO", "O-DATA", "O-MODE", "O-BLOCK", "O-FIXEDZ", "O-PROFILE", "O-BOUNDARY", "O-FINITE"],
        },
        "p0d_v2": {
            "arms": ["S0", "S1", "S2", "S3", "S4_uncal"],
            "gh_orders": [16, 32, 64, 128, 256, 512, 1024],
            "gh_lp_tol": 1e-5,
            "gh_tail_tol": 1e-5,
            "quad_tol": 1e-6,
            "quad_nworst": 20,
            "tail_unit_tol": 1e-12,
            "unit_tail_tol": 1e-12,
            "moment_tol": 1e-5,
            "mean_preserve_tol": 1e-6,
            "archive_nll_tol": 5e-3,
            "s3_s_grid": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
            "s3_train_origins": [200 + 4 * i for i in range(60)],
            "s3_train_horizon": 4,
            "s3_tie_tol": 1e-12,
            "tail_thresholds": old["common"]["tail_thresholds"],
            "seed_prefix": "p0d2_quad_v1",
            "gates": ["D2-PROTO", "D2-DATA", "D2-UNIT", "D2-GH", "D2-QUAD", "D2-TAIL", "D2-MOMENT", "D2-REPRO", "D2-ARCHIVE"],
            "gate_thresholds": {
                "gh_lp_tol": 1e-5,
                "gh_tail_tol": 1e-5,
                "quad_tol": 1e-6,
                "unit_tail_tol": 1e-12,
                "moment_tol": 1e-5,
                "mean_preserve_tol": 1e-6,
                "archive_nll_tol": 5e-3,
            },
        },
        "gates": {
            "G-ALL-ARCHIVE-READONLY": True,
            "no_nll_only_promotion": True,
            "promotion_requires_all_gates_and_explicit_policy": True,
            "real_panel_joint_fit_authorized": False,
            "real_panel_joint_fit_executed": False,
        },
    }
    out_path = ROOT / OUT
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(proto, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(out_path)
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(json.dumps({
        "path": OUT,
        "sha256": out_sha,
        "design_sha256": design_sha,
        "reference_count": len(references),
        "frozen_count": len(frozen_actual),
    }, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
