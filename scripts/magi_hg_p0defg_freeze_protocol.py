"""Freeze P0-G/D/E/F protocol from read-only frozen artifacts.

Writes results/magi_hg/p0defg_protocol.json. Does not modify any archived file.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md"
OUT = "results/magi_hg/p0defg_protocol.json"
REFS = {
    "p0_design": "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md",
    "p0a_report": "docs/MAGI_HG_P0A_MOMENT_AUDIT_RESULTS.zh-CN.md",
    "p0a_errata": "docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md",
    "p0b_protocol": "results/magi_hg/p0b_distribution_ablation_protocol.json",
    "p0b_report": "docs/MAGI_HG_P0B_DISTRIBUTION_ABLATION_RESULTS.zh-CN.md",
    "p0c_report": "docs/MAGI_HG_P0C_HIGH_DIM_REPAIR_RESULTS.zh-CN.md",
    "p1_protocol": "results/magi_hg/p1_external_mouse_replication_protocol.json",
    "p1_report": "docs/MAGI_HG_P1_JOINT_DRIFT_IDENTIFIABILITY_RESULTS.zh-CN.md",
}


def sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main() -> None:
    for rel in [DESIGN, *REFS.values()]:
        if not (ROOT / rel).is_file():
            raise RuntimeError(f"missing {rel}")
    proto = {
        "schema": "magi_hg.p0defg.protocol.v1",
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
        },
        "references": {k: {"path": v, "sha256": sha(v)} for k, v in REFS.items()},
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
            "pool": [1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24, 25, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39],
            "mc_seed_base": 90601,
            "mc_seed_stride": 7919,
            "seed_prefix": "magi_hg.p0defg.v1|",
            "tail_thresholds": [10, 20, 50, 100, 200],
            "nll_floor": 1e-300,
            "eta_clip": 40.0,
        },
        "p0g": {
            "dimensions": [1, 2, 4],
            "sim_T": 240,
            "sim_n_units": 8,
            "sim_seed": "p0g_sim_v1",
            "spectral_radius_true_a": 0.6,
            "max_iterations": 30,
            "rel_tol": 1e-8,
            "spectral_cap": 0.995,
            "ridge": 1e-6,
            "alpha_min": 0.00390625,
            "alpha_max_halvings": 8,
            "objective_improve_tol": 1e-8,
            "grad_fd_eps": 1e-5,
            "grad_fd_tol": 1e-4,
            "degenerate": {"true_dim": 1, "fit_dim": 2, "zero_perturbation": 0.0, "tiny_perturbation": 1e-3},
            "gates": ["G-PROTO", "G-DATA", "G-FINITE", "G-GRAD", "G-MONO", "G-CONV", "G-AUDIT"],
        },
        "p0d": {
            "gh_orders": [16, 32, 64, 128, 256],
            "gh_convergence_logprob_tol": 1e-6,
            "gh_convergence_tail_tol": 1e-6,
            "quad_crosscheck_n_worst_per_animal": 20,
            "quad_crosscheck_tol": 1e-7,
            "moment_tol": 1e-7,
            "mean_preserve_tol": 1e-8,
            "archive_nll_tol": 5e-3,
            "s3_s_grid": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
            "s3_train_origins": [200 + 4 * i for i in range(60)],
            "s3_train_horizon": 4,
            "arms": ["S0", "S1", "S2", "S3", "S4", "S4_uncal"],
            "gates": ["G-PROTO", "G-DATA", "G-QUAD", "G-QUAD-XCHECK", "G-TAIL", "G-MOMENT", "G-MEANP", "G-ARCHIVE", "G-REPRO", "G-FIN"],
        },
        "p0e": {
            "models": ["E0", "E1", "E2", "E3", "E4"],
            "latent_dim": 4,
            "fit_columns": "probes",
            "lmax_spikes_per_s": 500.0,
            "softplus_beta": 1.0,
            "nb_r_min": 0.1,
            "nb_r_max": 100.0,
            "e4_reg_grid": [0.01, 0.1, 1.0, 10.0],
            "sim": {
                "latent_dim": 2,
                "n_units": 8,
                "T": 320,
                "dt": 0.25,
                "seeds": ["p0e_sim_exp_v1", "p0e_sim_softplus_v1"],
                "max_iterations": 25,
                "rel_tol": 1e-8,
            },
            "real": {
                "max_iterations": 35,
                "rel_tol": 1e-8,
                "spectral_cap": 0.995,
                "ridge": 1e-6,
                "m_inner": 25,
                "m_tol": 1e-8,
            },
            "scoring": {
                "origin_seed_prefix": "p0e_pit|",
                "free_gen_seed_prefix": "p0e_free|",
                "free_gen_steps": 280,
                "free_gen_draws": 16,
                "quantile_levels": [0.5, 0.9, 0.99],
                "tail_thresholds": [10, 20, 50, 100, 200],
            },
            "gates": ["G-PROTO", "G-DATA", "G-SIM-GRAD", "G-SIM-MONO", "G-FIT-FINITE", "G-MONO", "G-REPRO", "G-CAUSAL", "G-FIN"],
        },
        "p0f": {
            "noninferiority": {
                "nll_add": 0.02,
                "nll_min_improved_animals": 4,
                "tail_mae_add": 0.01,
                "tail_abs_max": 0.10,
                "free_fano_ratio_max": 2.0,
                "free_fano_abs_max": 10.0,
                "cond_var_err_add": 0.25,
                "free_mean_err_add": 0.05,
                "free_mean_err_max": 0.25,
                "pit_mean_range": [0.40, 0.60],
                "pit_var_min": 0.05,
            },
            "pareto_axes": ["nll", "tail_mae", "abs_cond_var_err", "abs_free_fano_err", "free_mean_rel_err"],
            "gates": ["G-PROTO", "G-DATA", "G-METRIC", "G-PARETO", "G-GATE", "G-REPRO", "G-FIN"],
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
    print(json.dumps({"path": OUT, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                      "design_sha256": proto["design_doc_sha256"]}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
