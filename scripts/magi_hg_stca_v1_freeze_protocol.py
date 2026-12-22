"""Freeze the STCA v1 protocol.

Read-only with respect to Bridge v1, NRC v1, and every legacy P0 artifact.
Only writes results/magi_hg/stca_v1_protocol.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import p0klmnop_common as N

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = "results/magi_hg/stca_v1_protocol.json"
DESIGN_DOC = "docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md"
DESIGN_SHA256 = "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822"
SCHEMA = "magi_hg.stca_v1.protocol.v1"

BRIDGE_FROZEN = {
    "docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_DESIGN.zh-CN.md":
        "e308b6c965626c067728427e01e138b95f606a343ed89626a013ba57ace56b1e",
    "docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_RESULTS.zh-CN.md":
        "3f9da6073e450438df7d3de82fe72f8d7f0a3c66cd7c07872067ddd575a6421a",
    "results/magi_hg/nrc_bridge_v1_protocol.json":
        "09834e817324f207cb16deba19504b3b1cf2cd47830c45f874f5a11b5ecb3e88",
    "scripts/magi_hg_nrc_bridge_v1_freeze_protocol.py":
        "e07beee04e32bde5bb0092ee6518f312ac018891d8e3fbcc6336a42d189122f0",
    "experiments/magi_hg_round/nrc_bridge_common.py":
        "90594318c46bffb22c4c7fa82be02d716009340ac6b69382c6233755c3e69e4a",
    "experiments/magi_hg_round/nrc_bridge_b1.py":
        "21494c54a78ccf9cef078dd3e0d0c3637780491b201f1314a3f58b4f8760612e",
    "experiments/magi_hg_round/nrc_bridge_b2.py":
        "9e7ea68d5da06d3f3bf824b3259d01bc820674f1abad55487cfa505b3fd80627",
    "experiments/magi_hg_round/nrc_bridge_b3.py":
        "7ef4ca8fc7b0c6a2f516c8de0bd7ae039d3c692a9da52f8fbe79d181512c4ece",
    "experiments/magi_hg_round/nrc_bridge_b4.py":
        "a4c4a5e1450f10cd4b981998fe1f1929e17ce43446a41b4036daef2b1e30838b",
    "results/magi_hg/nrc_bridge_b1_score.json":
        "7f8641a6bd3289a691541dd458ce71b15af54f186347b632d31383f944f17cc1",
    "results/magi_hg/nrc_bridge_b1_validation.json":
        "d407d0e2e1dec2c3817b94c1fb9f6e55c8cb78099f0fc51c798799da677a4bf5",
    "results/magi_hg/nrc_bridge_b2_score.json":
        "d0f74d8664cb3b6f39403f3e28f5337b4bb2dce6991dca9fe2e2073af6211ae7",
    "results/magi_hg/nrc_bridge_b2_validation.json":
        "8903543d9c4797009a027cc4bb53c878098001bd9b1b7bdc2febe94777aa0ef0",
    "results/magi_hg/nrc_bridge_b3_score.json":
        "b0429f162429eccd1985498f30628479ad3c6f84d40afe1952c292c29f4adc21",
    "results/magi_hg/nrc_bridge_b3_validation.json":
        "e51d5307d4969b0adf8fdd9d952d384b5fd5c6b40d75eb4d49003426c0da221e",
    "results/magi_hg/nrc_bridge_b4_score.json":
        "3fb35e52fc53f202d87b0de6505b877e721d65b5d48a9cfa641a4a99bedb5576",
    "results/magi_hg/nrc_bridge_b4_validation.json":
        "6c56dd3fb2622227584cd0395e340f003e6a807eff99bfd4866f822a22bb9f89",
}

STCA_READONLY_EXTRA = {
    "results/magi_hg/p0e_emission_ablation_sim.json":
        "968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4",
    "results/magi_hg/p0e_emission_ablation_score.json":
        "a3a216b44a66ee8e55870a3dc2f132449f4a7f36aaa825ef457bcc9f0b9e0100",
    "results/magi_hg/p0e_emission_ablation_validation.json":
        "1bd94a7d9cf7578b23cfba3a05b865870f1df283f4e30dc20bb3b52a7d9176db",
    "results/magi_hg/p0e_emission_ablation_cells/CSH_ZAD_029_p0e_emission_ablation_cell.json":
        "5cc70f50e97bf3df6eea9c82249e13bdfcc124e398da43a370c40554e2eee45d",
    "results/magi_hg/p0e_emission_ablation_cells/KS094_p0e_emission_ablation_cell.json":
        "6c0e53b7f33f6efd38cfe82c7da9db0ee75c6ad3830f949fa382003ca71cf806",
    "results/magi_hg/p0e_emission_ablation_cells/UCLA034_p0e_emission_ablation_cell.json":
        "f21266c6230a4860a485455eceaf79b1f7f334501ce7d16ea8012c5098dbf603",
    "results/magi_hg/p0e_emission_ablation_cells/ZFM-02373_p0e_emission_ablation_cell.json":
        "4e0166db5032d32b55940d9342a164dcc7718a023aa75c119b62f705ba4a61ec",
    "results/magi_hg/p0e_emission_ablation_cells/ZM_2240_p0e_emission_ablation_cell.json":
        "3a56b70727c355f8e77cb4d66afeaa48488e92ead371dc0df4e45f36ce2df7b8",
    "results/magi_hg/p0e_emission_ablation_cells/ZM_2241_p0e_emission_ablation_cell.json":
        "559422307f146aa6fd33f32f3ea21e6e1720a1b09ef1a629b06ba7f38e0bd237",
    "results/magi_hg/p0k_nb_joint_r_score.json":
        "83f73aa2c9180d5e04b47e99cae5dd894b529837a96e288a70578939f9cfbf1b",
    "results/magi_hg/p0k_nb_joint_r_validation.json":
        "67ad4f74d8c812bdcd6239518f8c34d4fe331abcb4fca0e858cfe16b5122c0e5",
    "results/magi_hg/p0k_nb_joint_r_cells/k_sim_a_p0k_nb_joint_r_cell.json":
        "adce22f670163828a3e02c1f5fce171a50231584f295b74e124d0de156af0e71",
    "results/magi_hg/p0k_nb_joint_r_cells/k_sim_b_p0k_nb_joint_r_cell.json":
        "d1653e46c2578d8c7e2952520f9bd079ee2b0342f3f087b028052dd1206ecce5",
    "results/magi_hg/p0l_variance_decomposition_score.json":
        "d216fe9206d8534c032cc328ca181605e54bca7a3c2e0767c6623c54c2187c9f",
    "results/magi_hg/p0l_variance_decomposition_validation.json":
        "98abb6c0169e05583775ccb71461fe65fb91235c077431f580b762a35b662968",
    "results/magi_hg/p0o_gradient_mode_audit_score.json":
        "10854c10fde12bff3a57219a9b353ddd6b99f60a3e78b0e8df066afb59b874f0",
    "results/magi_hg/p0o_gradient_mode_audit_validation.json":
        "ff82798609b0e22617fdde242b4d2c877c09375d8620b928392b9eb6e065d198",
}


def sha_file(rel: str) -> str:
    path = ROOT / rel
    if not path.is_file():
        raise RuntimeError(f"missing frozen input: {rel}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def main() -> dict:
    # Bridge protocol context independently verifies Bridge protocol, design,
    # NRC v1 frozen files, and all 24 Bridge read-only sources.
    protocol_bridge, info, ctx = B.bridge_protocol_context()
    if not (ctx.get("all_ok") and ctx.get("readonly_all_ok") and ctx.get("protocol_sha_ok")):
        raise RuntimeError("Bridge protocol context failed")
    frozen = B.frozen_checks()
    if not frozen.get("all_ok"):
        raise RuntimeError("Bridge frozen checks failed")

    design_sha = sha_file(DESIGN_DOC)
    if design_sha != DESIGN_SHA256:
        raise RuntimeError(f"design SHA mismatch: {design_sha}")

    bridge_map = verify_map("bridge_frozen", BRIDGE_FROZEN)
    extra_map = verify_map("stca_readonly_extra", STCA_READONLY_EXTRA)
    bridge_readonly = protocol_bridge.get("readonly_sources", {})
    readonly_records = []
    for path, exp in bridge_readonly.items():
        got = sha_file(path)
        if got != exp:
            raise RuntimeError(f"bridge readonly mismatch: {path}")
        readonly_records.append({"path": path, "sha256": got})
    for rel, exp in STCA_READONLY_EXTRA.items():
        readonly_records.append({"path": rel, "sha256": exp})
    readonly_records.sort(key=lambda x: x["path"])

    common = {
        "animals": list(B.ANIMALS),
        "priority_animals": ["CSH_ZAD_029", "KS094"],
        "arms": ["S2", "S3"],
        "dt": B.DT,
        "model_label": B.MODEL,
        "k_dim": B.K_DIM,
        "n_obs": B.N_OBS,
        "n_probes": len(B.PROBES),
        "n_pool": len(B.POOL),
        "probes": list(B.PROBES),
        "pool": list(B.POOL),
        "fit_bins": B.FIT_BINS,
        "total_bins": B.TOTAL_BINS,
        "origins": list(B.ORIGINS),
        "n_origins": len(B.ORIGINS),
        "horizon": B.HORIZON,
        "h4": B.H4 if hasattr(B, "H4") else 4,
        "h8": B.HORIZON,
        "n_grid": B.N_GRID,
        "tail_thresholds": list(B.TAIL_THRESHOLDS),
        "coexceed_thresholds": list(B.COEXCEED_THRESHOLDS),
        "gh_orders": list(B.GH_ORDERS),
        "moment_orders": list(B.MOMENT_ORDERS),
        "quad_tol": B.QUAD_TOL,
        "gh_lp_tol": B.GH_LP_TOL,
        "gh_tail_tol": B.GH_TAIL_TOL,
        "moment_tol": B.MOMENT_TOL,
        "archive_tol": B.ARCHIVE_TOL,
        "decoder_repro_tol": B.DECODER_REPRO_TOL,
        "mp_dps": B.MP_DPS,
        "joint_draws": 2048,
        "energy_draws": 256,
        "eta_clip": 30.0,
        "count_cache": B.COUNT_CACHE,
        "b2_score": "results/magi_hg/nrc_bridge_b2_score.json",
        "b4_score": "results/magi_hg/nrc_bridge_b4_score.json",
        "b3_score": "results/magi_hg/nrc_bridge_b3_score.json",
        "old_p0b_score": "results/magi_hg/p0b_distribution_ablation_score.json",
        "old_p0d_v2_score": "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json",
    }

    tail = {
        "section": "P0-T",
        "grid_shape": [len(B.ORIGINS), B.HORIZON, len(B.PROBES)],
        "top_fractions": [0.01, 0.05, 0.10],
        "variance_formula": "var=mu+mu^2*max(expm1(v),0), mu=exp(clip(lm+0.5*v,-745,700))",
        "analytic_tail_gh_order": 512,
        "counterfactual_zero_pooled_C": True,
        "decoder_direction_top_eigen": True,
    }
    cov = {
        "section": "P0-C",
        "joint_draws": 2048,
        "definitions": [
            "S_cond=mean_o Cov_sim(Y_o|o)",
            "C_mu=Cov_o(mu_o)",
            "S_pooled=S_cond+C_mu",
            "S_resid_pred=mean_o E_sim[(Y_o-mu_o)(Y_o-mu_o)^T]",
            "S_resid_emp=Cov_o(Y_o-mu_o)",
            "T_pooled=T_cond+Cov_o(mu_o_trajectory)",
        ],
        "bridge_b4_duplicate_residual_accumulation_claim": "false; source has one r_sum_s accumulation",
        "embed_old_b4_reference": True,
    }
    prob = {
        "section": "P0-P",
        "eta_clip": 30.0,
        "formal_clip_expectation": 0,
        "s3_mean_preservation_tol": 1e-10,
    }
    quad = {
        "section": "P0-Q",
        "gh_accept": {"v_max": 4.0, "k_max": 50, "lp_diff_abs_max": 1e-7,
                      "tail_abs_max": 1e-8, "tail_rel_max": 1e-5},
        "adaptive_quad": {"epsabs": 1e-12, "epsrel": 1e-10, "limit": 200,
                          "breaks": [-40, -30, -20, -15, -10, -6, -3, -1, 0,
                                     1, 3, 6, 10, 15, 20, 30, 40]},
        "stress_lm": [-8.0, -4.0, -2.0, 0.0, 2.0],
        "stress_v": [0.25, 1.0, 4.0, 9.0, 16.0, 25.0],
        "stress_k": [10, 50, 100, 200],
        "mp_dps": 50,
        "gate_pmf_abs": 1e-6,
        "gate_tail_abs": 1e-6,
        "gate_tail_rel": 1e-5,
        "b2_hard_points": True,
        "gh1024_comparison": True,
        "f_e_candidate_separate": True,
    }
    mc = {
        "section": "P0-M",
        "old_p0b_semantics": {
            "draws": 256, "seed_base": 90601, "seed_stride": 7919,
            "eta_clip": 40.0, "n_grid": 200,
        },
        "jensen_S": [256, 512, 1024, 2048, 4096],
        "jensen_animals": ["CSH_ZAD_029", "KS094"],
        "jensen_cells_per_animal_arm": 8,
        "gh_reference_order": 512,
        "nll_floor": 1e-300,
    }
    ablation = {
        "section": "P0-A",
        "models": ["T0", "T1", "T2", "T3", "T4", "T5"],
        "base_arm": "S2",
        "s3_scale_from": "S3_TRAIN_ORIGINS/frozen s_vec",
        "gh_matching_order": 512,
        "matching_bisection_tol": 1e-12,
        "matching_max_iter": 100,
        "joint_draws": 1024,
        "energy_draws": 256,
        "free_draws": 16,
        "free_steps": 280,
        "free_seed_prefix": "magi_hg.stca_v1.abl|",
        "psd_floor": 1e-8,
        "max_count_clip": 1e7,
        "variogram_p": 0.5,
        "tail_thresholds": [10, 20, 50, 100, 200],
        "r4_bounds": [0.05, 1e6],
    }
    opt = {
        "section": "P1-O",
        "animal": "ZM_2241",
        "model": "E1",
        "arms": ["I0", "I2"],
        "configs": ["F-E", "E-E"],
        "reference_b3_configs": ["F-F", "F-E", "E-F", "E-E"],
        "lbfgsb": {"maxiter": 20, "maxfun": 80, "maxls": 20,
                   "ftol": 0.0, "gtol": 0.0, "maxcor": 10},
        "penalty_target": "1e12+sum((x-x0)^2)",
        "penalty_gradient": "2*(x-x0)",
        "penalty_gradient_consistent": True,
        "raw_param": {"c0": "norm(C)", "cap": 0.999},
        "old_raw_param": {"c0": 2.0, "cap": 0.995},
        "no_hessian_jitter": True,
        "fisher_exact_separate": True,
        "f_e_candidate_separate": True,
    }
    nb = {
        "section": "P1-N",
        "panels": ["k_sim_a", "k_sim_b"],
        "k_dim": 2,
        "n_units": 8,
        "T_train": 240,
        "T_eval": 240,
        "dt": 0.25,
        "model": "E3",
        "r_true": [0.8, 1.2, 2.0, 3.5, 6.0, 10.0, 18.0, 30.0],
        "r_bounds": [0.05, 200.0],
        "rho": 0.62,
        "thetas": {"k_sim_a": 0.35, "k_sim_b": 1.05},
        "Q_diag": [0.22, 0.14],
        "C_scales": [0.65, 0.85, 1.05, 1.25, 0.75, 0.95, 1.15, 0.55],
        "target_means": [2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 5.0, 12.0],
        "sim_seed_prefix": "magi_hg.stca_v1.nb_sim|",
        "init_seed_prefix": "magi_hg.stca_v1.nb_init|",
        "T_init_global": 60,
        "T_eval_gh_order": 64,
        "em_max_iter": 25,
        "em_rel_tol": 1e-8,
        "lmax": 500.0,
        "newton_max_iter": 500,
        "newton_tol": 1e-9,
        "r_gh_order": 16,
        "eval_origins": [96 + 4 * i for i in range(24)],
        "eval_horizon": 8,
        "recovery_gates": {
            "F_final_minus_initial_min": -1e-6,
            "cov0_frobenius_allow_increase": 0.02,
            "e_step_converged_fraction_min": 0.95,
            "eval_nll_allow_increase": 0.02,
            "joint_r_error_rel_reduction_min": 0.1,
            "lag_cov_mean_frobenius_allow_increase": 0.02,
        },
    }
    gates = {
        "STCA-TAIL": "grid complete finite; concentration, P0/Q/C sources, C counterfactual recorded",
        "STCA-COV": "pooled/conditional joint+temporal, residual outer product, spectra, old B4 comparison complete finite",
        "STCA-PROB": "clip audit, analytic vs simulated moments, S3 mean preservation, B4 recheck complete finite",
        "STCA-QUAD": "all B2 hard points and stress grid adaptive results meet mpmath tolerances and fallback audit complete",
        "STCA-MC": "old NLL/difference reproduction, Jensen bias and S convergence audit complete finite",
        "STCA-ABLATION": "T0-T5 complete; moment matching errors/clamps recorded; all metrics finite",
        "STCA-OPT": "consistent penalty gradient check, F-E/E-E results, convergence and B3 comparison complete finite",
        "STCA-NB": "synthetic data SHA/truth, EM convergence, oracle recovery metrics and eval NLL complete finite",
    }

    protocol = {
        "schema": SCHEMA,
        "protocol_path": PROTOCOL_PATH,
        "design_doc": DESIGN_DOC,
        "design_sha256": design_sha,
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_hold": True,
        "same_mice_caveat": (
            "All six animals are the same historical mice across endpoints/dimensions; "
            "this is not independent cohort replication."
        ),
        "frozen_expected": dict(B.N.EXPECTED_FROZEN),
        "old_readonly_expected": dict(B.N.OLD_READONLY),
        "nrc_v1_protected": dict(B.NRC_V1_FILES),
        "bridge_frozen_expected": dict(BRIDGE_FROZEN),
        "stca_readonly_extra": dict(STCA_READONLY_EXTRA),
        "bridge_protocol_checks": {
            "protocol_path": ctx["protocol_path"],
            "protocol_sha256": ctx["protocol_sha256"],
            "protocol_sha_expected": ctx["protocol_sha_expected"],
            "protocol_sha_ok": ctx["protocol_sha_ok"],
            "design_sha256": ctx["design_sha256"],
            "design_sha_ok": ctx["design_sha_ok"],
            "readonly_all_ok": ctx["readonly_all_ok"],
            "readonly_count": ctx["readonly_count"],
            "frozen_all_ok": frozen["all_ok"],
            "all_ok": bool(ctx["all_ok"] and frozen["all_ok"]),
        },
        "readonly_sources": readonly_records,
        "readonly_count": len(readonly_records),
        "common": common,
        "tail_attribution": tail,
        "covariance": cov,
        "probability": prob,
        "quadrature": quad,
        "mc": mc,
        "ablation": ablation,
        "optimizer": opt,
        "nb": nb,
        "gates": gates,
        "outputs": {
            "score_path": "results/magi_hg/stca_v1_score.json",
            "validation_path": "results/magi_hg/stca_v1_validation.json",
        },
        "compliance": {
            "new_files_only": True,
            "frozen_unchanged": True,
            "no_old_metric_imports": True,
            "no_silent_jitter_or_clip_reinterpretation": True,
            "fisher_exact_separate": True,
        },
    }
    if not B.all_finite(protocol):
        raise RuntimeError("protocol contains non-finite values")
    for key in ("scored", "promotion", "real_panel_joint_fit_authorized",
                "real_panel_joint_fit_executed"):
        protocol[key] = protocol[key]
    B.write_json(PROTOCOL_PATH, protocol)
    sha = sha_file(PROTOCOL_PATH)
    print(json.dumps({
        "protocol": PROTOCOL_PATH,
        "protocol_sha256": sha,
        "design_sha256": design_sha,
        "bridge_frozen_count": bridge_map["count"],
        "stca_readonly_extra_count": extra_map["count"],
        "readonly_count": len(readonly_records),
        "all_finite": True,
    }, indent=1))
    return protocol


if __name__ == "__main__":
    main()
