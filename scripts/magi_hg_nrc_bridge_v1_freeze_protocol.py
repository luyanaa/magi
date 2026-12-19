"""Freeze MAGI NRC-to-Production Bridge v1 protocol (new file only).

Verifies all old frozen/read-only SHAs, the NRC v1 protected files, and the
new read-only inputs; writes the Bridge protocol JSON atomically.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.magi_hg_round import nrc_bridge_common as B

READONLY_SOURCES = {
    "results/magi_hg/p0i_laplace_direct_cells/ZM_2241_p0i_laplace_direct_cell.json":
        "56b2704b9f395ed42be406ee472187dd4590bdc147a9aa0ed890d55b571eeb8e",
    "results/magi_hg/p0o_gradient_mode_audit_cells/ZM_2241_p0o_gradient_mode_audit_cell.json":
        "c20faaadbcafd8270c9c2020c362573bd7e877fa444a8bd72054bf333b1b9674",
    "results/magi_hg/p0b_distribution_ablation_protocol.json":
        "cf9e1ea926edcef853ee285572745e8cdaec7a4417cded02fbfaa96786adcebc",
    "results/magi_hg/p0b_distribution_ablation_score.json":
        "8b591a9a7d3cf45289f076633af8e4d7001328fbaa34d1ff53ee69377ff58098",
    "results/magi_hg/p0b_distribution_ablation_validation.json":
        "19d81bf514574d1e340d17695d445abf02a19849101ed91f5fceee1fc404903c",
    "results/magi_hg/p0klmnop_protocol.json":
        "688c8b66dd0132a9f7576bbe760f79508e916a6660f6b250dc6c5eb31380a873",
    "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json":
        "986dab7c4a7470aa2f13d784c898fe8024aa39ab38bd94ab902909a3aaf44b67",
    "results/magi_hg/p0d_v2_quadrature_tail_audit_validation.json":
        "aad9a0378c55ff7b3175de3c1c6d4e54762b554da2469f14603e5b0d684f84e0",
    "results/magi_hg/p0i_laplace_direct_cells/sim_d2_p0i_laplace_direct_cell.json":
        "04b9c7f9b7f009a889335635e63631fd713c43e38823ad673ad4c5315ecdf7fb",
    "results/magi_hg/p0o_gradient_mode_audit_cells/sim_d2_p0o_gradient_mode_audit_cell.json":
        "4d18524b67434e83e2109ca43b925f3abc8aa365d5f52caf7e227b33b903a67b",
    "results/magi_hg/p0n_gauge_whitening_cells/UCLA034_E3_frozen_p0n_gauge_whitening_cell.json":
        "b2458e17e954c6a9a21455d5055c8e44caa0e3d73b47d1b2ffc6e2aff9719594",
    "/tmp/magi_p0_counts_cache.npz":
        "66feca13407f5ebab9b45bf06b6e12aec0bcfca88680072a80030d8b536046d5",
}
P0B_CELL_SHA = {
    "UCLA034": "006af5d3f7231387185ecbc0156785d9100ede38b0988eb5729ecfa66423b9f2",
    "ZFM-02373": "286519ce5b8b42262a25fff1a0373fede07329d9d5f92267beb50eb94d38b40c",
    "ZM_2241": "deecf478be9ae8df445b0714b4a28c28018f14093efc61df6ff7680a22c3cc68",
    "ZM_2240": "660b6ec639a9295e5e952c1bb5d48cb0d4428e5503d61738b1da88790215d12a",
    "CSH_ZAD_029": "ab7659d0f38d75d04ae106d13c922fc16c60c1200c8ed10ff9d71c1581ac16ad",
    "KS094": "ca47e6e2a7364979ac0a089bf2ba8421e6466c28dcc18d34849299c8a4bb492f",
}
P0D2_CELL_SHA = {
    "UCLA034": "c5eddac665db91e7712fd0da24fec5e58b50ef9bc648df7fcff8ddfa0a5e0745",
    "ZFM-02373": "de6243095a1ca2383116da8914cc0e0e1adb4458a58b311711e3e3ebdb057019",
    "ZM_2241": "fbe93d872f19cef28b65169d2d736e677ca4410a8493a54373a55e40eb811727",
    "ZM_2240": "121591544519e9d0e4abf3520ba9f6f4f6dab772521defd7342fdb1c399390bb",
    "CSH_ZAD_029": "1c7cf60f198fca3644d0861559dc94f5bafc8d519b1d7beb8a3c98a60792a20d",
    "KS094": "20b92f4aea2712212eefba3d9e2a52416a7e5734ecb1add035de09b5b9aa8e9a",
}
for _animal, _sha in P0B_CELL_SHA.items():
    READONLY_SOURCES[
        f"results/magi_hg/p0b_distribution_ablation_cells/{_animal}_p0b_distribution_ablation_cell.json"
    ] = _sha
for _animal, _sha in P0D2_CELL_SHA.items():
    READONLY_SOURCES[
        f"results/magi_hg/p0d_v2_quadrature_tail_audit_cells/{_animal}_p0d_v2_quadrature_tail_audit_cell.json"
    ] = _sha


def main() -> int:
    checks = B.frozen_checks()
    if not checks["all_ok"]:
        bad = ([k for k, v in checks["frozen"].items() if not v["ok"]]
               + [k for k, v in checks["old_readonly"].items() if not v["ok"]]
               + [k for k, v in checks["nrc_v1_files"].items() if not v["ok"]])
        raise SystemExit(f"frozen/readonly SHA mismatch: {bad}")
    for rel, exp in sorted(READONLY_SOURCES.items()):
        got = B.sha_file(rel)
        if got != exp:
            raise SystemExit(f"new readonly source SHA mismatch: {rel}: {got} != {exp}")
    design_sha = B.sha_file(B.DESIGN_DOC)

    protocol = {
        "schema": "magi_hg.nrc_bridge_v1.protocol.v1",
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "protocol_path": B.PROTOCOL_PATH,
        "design_doc": B.DESIGN_DOC,
        "design_sha256": design_sha,
        "frozen_expected": dict(B.N.EXPECTED_FROZEN),
        "old_readonly_expected": dict(B.N.OLD_READONLY),
        "nrc_v1_protected": dict(B.NRC_V1_FILES),
        "frozen_count": int(checks["frozen_count"]),
        "old_readonly_count": int(checks["old_readonly_count"]),
        "nrc_v1_count": int(checks["nrc_v1_count"]),
        "frozen_checks_summary": B.checks_summary(checks),
        "readonly_sources": dict(sorted(READONLY_SOURCES.items())),
        "same_mice_caveat": (
            "All real-data diagnostics use the same six animals with different "
            "endpoints/dimensions; this is not independent cohort replication."
        ),
        "real_panel_joint_fit_hold": True,
        "common": {
            "schema": B.SCHEMA,
            "dt": B.DT,
            "model": B.MODEL,
            "k": B.K_DIM,
            "n_obs": B.N_OBS,
            "T_fit": B.T_FIT,
            "counts_cache": B.COUNT_CACHE,
            "probes": list(B.PROBES),
            "pool": list(B.POOL),
            "horizon": B.HORIZON,
            "origins": list(B.ORIGINS),
            "s3_train_origins": list(B.S3_TRAIN_ORIGINS),
            "s3_train_horizon": B.S3_TRAIN_HORIZON,
            "s3_s_grid": list(B.S3_S_GRID),
            "s3_tie_tol": B.S3_TIE_TOL,
            "tail_thresholds": list(B.TAIL_THRESHOLDS),
            "gh_orders": list(B.GH_ORDERS),
            "moment_orders": list(B.MOMENT_ORDERS),
            "fit_bins": B.FIT_BINS,
            "total_bins": B.TOTAL_BINS,
            "animals": list(B.ANIMALS),
            "ml_weights": "roots_hermitenorm standard-normal weights divided by sqrt(2*pi)",
            "pack_order": ["A_rowmajor", "Q_lower_rowmajor_incl_diag",
                           "V0_lower_rowmajor_incl_diag", "mu0", "C_rowmajor", "b"],
            "e0_disabled_note": (
                "sim_d2 E0 files are read-only reference-only diagnostics and are "
                "not used as B3 optimization truth or B3 formal configurations."
            ),
            "mpmath_version": "1.3.0",
            "mp_dps": B.MP_DPS,
            "decoder_repro_tol": B.DECODER_REPRO_TOL,
            "archive_tol": B.ARCHIVE_TOL,
            "nll_floor": B.NLL_FLOOR,
            "yfit_sha": {
                "ZM_2241": "08aca694423773e3aaa5aa28fe04a97e15aacea83b05eb572a76aec42d204843",
            },
        },
        "b1": {
            "animal": "ZM_2241",
            "model": "E1",
            "k": 4,
            "n_obs": 12,
            "T": 440,
            "dt": 0.25,
            "arms": ["I0", "I2"],
            "p0i_cell": "results/magi_hg/p0i_laplace_direct_cells/ZM_2241_p0i_laplace_direct_cell.json",
            "p0o_cell": "results/magi_hg/p0o_gradient_mode_audit_cells/ZM_2241_p0o_gradient_mode_audit_cell.json",
            "strict_z_source": "positions[arm]['strict_mode']['z']",
            "strict_z_sha": {
                "I0": "4b92faf054cf968e8cc12be865e36f116ae4bc0bdcd4f267b51ce2b4fe5cc6b2",
                "I2": "14c5af879ee6bc36bea1f1330a56de385ebfbc5230392993c72df5d9c87acc82",
            },
            "old_p0o_reference": {
                "I0": {"F_ref": -6798.432857134822,
                       "logdet_fisher_ref": 9108.94334614554,
                       "logjoint_ref": -3861.2930025022774,
                       "gz_inf": 3.907985046680551e-14,
                       "old_F_base": -6798.432856933413,
                       "old_logdet_fisher": 9108.943345742722,
                       "old_mode_gz_inf": 5.262726833876741e-06,
                       "old_mode_sha256": "3c23dd0a3b777d4d97ebbf5514341c7214aa624fbcb1ee39a620dda275d42e0f"},
                "I2": {"F_ref": -6327.148186427395,
                       "logdet_fisher_ref": -6997.0595023692995,
                       "logjoint_ref": -11443.009756052268,
                       "gz_inf": 1.27675647831893e-15,
                       "old_F_base": -6327.148186431244,
                       "old_logdet_fisher": -6997.059502361598,
                       "old_mode_gz_inf": 1.2674826438408004e-08,
                       "old_mode_sha256": "3dc56525707170f14830f82274cf2029a0fda708759ffc12cce5f9b9cd65e1dd"},
            },
            "yfit_raw_sha256": "08aca694423773e3aaa5aa28fe04a97e15aacea83b05eb572a76aec42d204843",
            "eps": 1e-5,
            "seed_prefix": "nrc_bridge_v1_b1_dir_v1",
            "direction_blocks": ["A", "Q", "V0", "mu0", "C", "b"],
            "direction_labels": ["A", "Q", "V0", "mu0", "C", "b", "full"],
            "direction_rng": "numpy.random.default_rng(N.seed_for(prefix, arm, label)); normalize to L2 unit",
            "attribute_order": ["A", "Q", "V0", "C", "b", "mu0"],
            "feasibility": "perturbed Q and V0 must be symmetric positive definite; no silent floor/jitter/clip",
            "mode_solver": "no-jitter exact/Fisher block Newton from strict z",
            "ad_implicit_abs_tol": 1e-8,
            "gates": ["B1-PROTO", "B1-AD", "B1-DIR", "B1-OLD"],
        },
        "b2": {
            "animals": list(B.ANIMALS),
            "arms": ["S2", "S3"],
            "model": "E1",
            "dt": 0.25,
            "k": 4,
            "n_obs": 12,
            "probes": list(B.PROBES),
            "pool": list(B.POOL),
            "origins": list(B.ORIGINS),
            "s3_train_origins": list(B.S3_TRAIN_ORIGINS),
            "s3_train_horizon": B.S3_TRAIN_HORIZON,
            "horizon": B.HORIZON,
            "fit_bins": B.FIT_BINS,
            "total_bins": B.TOTAL_BINS,
            "nll_archive_tol": B.ARCHIVE_TOL,
            "decoder_repro_tol": B.DECODER_REPRO_TOL,
            "s3_s_grid": list(B.S3_S_GRID),
            "s3_tie_tol": B.S3_TIE_TOL,
            "s3_select_gh_order": 1024,
            "filter_n_steps": 668,
            "forecast_formula": (
                "P_pred=0.5*(P_prev+P_prev.T); m_pred=A@m_pred; "
                "P_pred=A@P_pred@A.T+Q; P_pred=0.5*(P_pred+P_pred.T); "
                "eta=a+W@m_pred; v=einsum('ij,jk,ik->i',W,P_pred,W); v_eval=max(v,0)"
            ),
            "selection": {
                "logpmf": "argmax |lp_order1024 - lp_order512|; tie smallest flattened ((oi*8+hi)*12+ui)",
                "tail": "per grid point max over 5 thresholds |tail1024-tail512|, then global argmax; tie smallest flattened then smallest threshold index",
                "thresholds": list(B.TAIL_THRESHOLDS),
                "archived_terminal_field": "gh[arm]['terminal_refine'] (read-only comparison)",
            },
            "methods": {
                "gh_orders": list(B.GH_ORDERS),
                "gh_nodes": "scipy.special.roots_hermitenorm; weights /sqrt(2*pi); logsumexp for log-PMF; scipy.stats.poisson.logsf(k-1,lam) for tail",
                "mp_dps": B.MP_DPS,
                "mp_quad_points": [-15, -10, -6, -3, -1, 0, 1, 3, 6, 10, 15],
                "nll_reference": "mp.gammainc(k,0,lam,regularized=True) for upper tail",
                "global_quad_breakpoints": [-40, -30, -20, -15, -10, -6, -3, -1, 0,
                                            1, 3, 6, 10, 15, 20, 30, 40],
                "quad_epsabs": 1e-13,
                "quad_epsrel": 1e-12,
                "quad_limit": 200,
                "mode_quad_scan": {"range": [-40, 40], "n": 6001,
                                   "method": "bounded minimize_scalar",
                                   "xatol": 1e-12, "width": 15},
            },
            "tolerances": {
                "ref_logpmf_abs": 1e-8,
                "ref_tail_rel": 1e-7,
                "ref_tail_abs": 1e-8,
                "gh1024_logpmf_abs": B.GH_LP_TOL,
                "gh1024_tail_abs": B.GH_TAIL_TOL,
                "moment_scaled": B.MOMENT_TOL,
            },
            "units": {"tail_in_unit_interval": True, "tail_monotone_nonincreasing": True},
            "gates": ["B2-PROTO", "B2-DATA", "B2-REF", "B2-GH", "B2-MOMENT",
                      "B2-UNIT", "B2-FINITE"],
        },
        "b3": {
            "animal": "ZM_2241",
            "model": "E1",
            "k": 4,
            "n_obs": 12,
            "T": 440,
            "dt": 0.25,
            "arms": ["I0", "I2"],
            "p0i_cell": "results/magi_hg/p0i_laplace_direct_cells/ZM_2241_p0i_laplace_direct_cell.json",
            "p0o_cell": "results/magi_hg/p0o_gradient_mode_audit_cells/ZM_2241_p0o_gradient_mode_audit_cell.json",
            "configs": list(B.B3_CONFIGS),
            "config_axes": {
                label: {"mode_solver": label[0], "laplace_correction": label[2]}
                for label in B.B3_CONFIGS
            },
            "axis_order": "first letter mode solver, second letter Laplace correction; F= Fisher, E=Exact",
            "raw_param": {
                "c0": {"I0": 142.41093369799606, "I2": 2.0},
                "c0_rule": "c0 = norm(archived C)",
                "cap": 0.999,
                "floor": 1e-6,
                "raw_bounds": [-40.0, 40.0],
                "diag_bounds": [-20.0, 10.0],
                "old_archive_note": "old P0-I/P0-O used c0=2.0, cap=0.995; this protocol changes them explicitly",
                "encode_fields": ["gauge_t", "encoded_norm_C", "A_sigma",
                                  "A_representable", "bounds_clipped", "all_in_bounds"],
            },
            "objective": "F(theta)=logjoint(zhat,theta)-0.5*logdet(H_corr(zhat,theta))+0.5*T*k*log(2*pi)",
            "mode_solvers": {
                "E": {"method": "block exact Hessian Newton, Armijo logjoint acceptance, no jitter",
                      "max_iter": 80, "tol": 1e-12, "max_backtrack": 30},
                "F": {"method": "Fisher block Hessian preconditioned direction, exact logjoint gradient, gradient-norm line search gn2<gnorm*(1-1e-4*st), no jitter/no exact polish",
                      "max_iter": 200, "tol": 1e-9, "max_backtrack": 30},
            },
            "lbfgsb": {
                "method": "scipy.optimize.minimize L-BFGS-B",
                "jac": True,
                "maxiter": 5,
                "maxfun": 20,
                "maxls": 10,
                "ftol": 0.0,
                "gtol": 0.0,
                "maxcor": 10,
                "objective_to_minimize": "target=-F",
                "gradient_chain": "packed->full symmetric (offdiag half)->RawParam.chain_grad",
                "fresh_mode_each_eval": True,
                "z_init": "strict_z from P0-O positions[arm]['strict_mode']['z']",
                "x0": "RawParam.encode(archived P0-I params)",
            },
            "nonpd_policy": {
                "reject_target": "1e12 + sum((x - x0)**2)",
                "reject_gradient": "zeros",
                "record_every_rejection": True,
                "rejection_stages": ["mode_solver", "mode_hessian_grad",
                                     "corr_indefinite", "corr_indefinite_grad"],
                "no_jitter": True,
                "no_clip_reinterpretation": True,
                "list_exact_nonpd_configs_separately": True,
            },
            "ad_block_implicit_tol": 1e-6,
            "gates": ["B3-PROTO", "B3-2x2", "B3-SOLVER", "B3-NPD", "B3-FINITE", "B3-AD"],
        },
        "b4": {
            "animals": list(B.ANIMALS),
            "arms": ["S2", "S3"],
            "model": "E1",
            "dt": 0.25,
            "k": 4,
            "n_obs": 12,
            "probes": list(B.PROBES),
            "pool": list(B.POOL),
            "origins": list(B.ORIGINS),
            "horizon": B.HORIZON,
            "fit_bins": B.FIT_BINS,
            "total_bins": B.TOTAL_BINS,
            "s3_train_origins": list(B.S3_TRAIN_ORIGINS),
            "s3_train_horizon": B.S3_TRAIN_HORIZON,
            "s3_s_grid": list(B.S3_S_GRID),
            "s3_tie_tol": B.S3_TIE_TOL,
            "decoder_repro_tol": B.DECODER_REPRO_TOL,
            "archive_nll_tol": B.ARCHIVE_TOL,
            "nll_floor": B.NLL_FLOOR,
            "marginal_nll": {"gh_order": 512, "nll": "-log(max(pmf,1e-300))",
                             "reports": ["overall", "h4", "h8", "by_probe"]},
            "pit": {
                "seed_prefix": B.B4_SEED_PREFIX,
                "seed_rule": "int(sha256('magi_hg.nrc_bridge.v1.b4|' + '|'.join(parts)).hexdigest()[:12],16) % 2**31",
                "grid_k": 200,
                "overflow_bin": 200,
                "definition": "PIT=F(y-1)+u*p(y) on k=0..199 plus overflow bin >=200",
                "uniformity": ["mean", "var", "KS", "20-bin empirical frequencies vs nominal"],
                "caveat": "PIT uniformity cannot substitute for joint-distribution or temporal verification",
            },
            "residual_moments": {
                "mu": "exp(clip(lm + 0.5*v, -745, 700))",
                "var": "mu + mu*mu*max(expm1(v),0)",
                "r": "(y-mu)/sqrt(var)",
                "stats": ["mean", "var", "skew=E[r^3]", "E[r^4]"],
                "by_probe": True,
                "quintile_bins_by_mu": 5,
                "pooled_variance": "var(y) vs mean_var + var(mu, ddof=1)",
                "fano": True,
            },
            "joint": {
                "H_values": [B.JOINT_H_ARCHIVE, B.JOINT_H_PRIMARY],
                "empirical_vector": "sum_{h=0}^{H-1} Y[origin+h, PROBES]",
                "draws": B.S_JOINT_DRAWS,
                "energy_draws": B.S_ENERGY_DRAWS,
                "eta_clip": B.JOINT_ETA_CLIP,
                "coexceed_thresholds": list(B.COEXCEED_THRESHOLDS),
                "seed_rule": "default_rng(b4_seed('joint', animal, arm, H))",
                "simulation": (
                    "m0=ms[origin-1]; P0=0.5*(Ps[origin-1]+Ps[origin-1].T); "
                    "L0=safe_cholesky(P0); LQ=safe_cholesky(Q_calc); "
                    "delta0~N(0,P0); delta_t=delta_{t-1}@A.T+eps@LQ.T; "
                    "S2 eta_eff=eta_pred_t+delta_t@W.T; "
                    "S3 eta_eff=eta_pred_t-0.5*(s-1)*v_eval_t+sqrt(s)*(delta_t@W.T); "
                    "lam=DT*exp(clip(eta_eff,-30,30)); Y_draw~Poisson(lam); record clip triggers"
                ),
                "metrics": ["cov_rel_frob", "corr_rel_frob", "trace_ratio",
                            "offdiag_abs_mean_pred", "offdiag_abs_mean_emp",
                            "coexceed_pred", "coexceed_emp", "coexceed_abs_diff",
                            "energy_score"],
                "pred_cov": "average over origins of np.cov(cum, rowvar=False, ddof=0)",
                "emp_cov": "np.cov(emp_vectors_H, rowvar=False, ddof=0)",
            },
            "temporal": {
                "horizon_pairs": "all (h1,h2) in 0..H-1",
                "lags": [1, 2, 3, 4, 5, 6, 7],
                "predicted_temporal_cov": "average over origins of simulated trajectory covariance",
                "empirical_temporal_cov": "sample covariance of observed trajectories across origins",
                "metrics": ["temporal_cov_rel_frob", "temporal_corr_rel_frob",
                            "mean_abs_lag_corr_error_lag1_to_7",
                            "resid_lag1_autocorr_emp", "resid_lag1_autocorr_pred",
                            "resid_lag1_autocorr_abs_diff"],
            },
            "gates": ["B4-PROTO", "B4-MARGINAL", "B4-PIT", "B4-RESID",
                      "B4-JOINT", "B4-TEMPORAL", "B4-FINITE"],
        },
        "gates": {
            "B1": ["B1-PROTO", "B1-AD", "B1-DIR", "B1-OLD"],
            "B2": ["B2-PROTO", "B2-DATA", "B2-REF", "B2-GH", "B2-MOMENT",
                   "B2-UNIT", "B2-FINITE"],
            "B3": ["B3-PROTO", "B3-2x2", "B3-SOLVER", "B3-NPD", "B3-FINITE", "B3-AD"],
            "B4": ["B4-PROTO", "B4-MARGINAL", "B4-PIT", "B4-RESID",
                   "B4-JOINT", "B4-TEMPORAL", "B4-FINITE"],
            "phase3A_3B_3C_d2_started": False,
        },
    }
    if not B.all_finite(protocol):
        raise RuntimeError("protocol finite check failed")
    B.require_top_level(protocol)
    B.write_json(B.PROTOCOL_PATH, protocol)
    sha = B.sha_file(B.PROTOCOL_PATH)
    print(json.dumps({
        "protocol": B.PROTOCOL_PATH,
        "sha256": sha,
        "design_sha256": design_sha,
        "frozen_checks": B.checks_summary(checks),
        "readonly_sources": len(READONLY_SOURCES),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
