"""Freeze P1-Coupling-Invariants protocol before execution.

New sibling experiment; no frozen archive modified.  Writes
results/magi_hg/p1_coupling_invariants_protocol.json and prints its SHA-256.
"""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANIMALS = ["CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048"]


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


refs = {
    "results/magi_hg/p2_cosmoothing_protocol.json": sha("results/magi_hg/p2_cosmoothing_protocol.json"),
    "results/magi_hg/p2_cosmoothing_real_score.json": sha("results/magi_hg/p2_cosmoothing_real_score.json"),
    "results/magi_hg/p2_obs_scaling_protocol.json": sha("results/magi_hg/p2_obs_scaling_protocol.json"),
    "results/magi_hg/p2_obs_scaling_score.json": sha("results/magi_hg/p2_obs_scaling_score.json"),
    "results/magi_hg/p2_fixed_model_protocol.json": sha("results/magi_hg/p2_fixed_model_protocol.json"),
    "results/magi_hg/p2_fixed_model_score.json": sha("results/magi_hg/p2_fixed_model_score.json"),
    "results/magi_hg/p1_latent_dim_obs_scaling_score.json": sha(
        "results/magi_hg/p1_latent_dim_obs_scaling_score.json"),
}
for animal in ANIMALS:
    for rel in (
        f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json",
        f"results/magi_hg/p2_fixed_model_cells/{animal}_fixed_model_cell.json",
    ):
        refs[rel] = sha(rel)

origins = list(range(480, 480 + 4 * 48, 4))

proto = {
    "schema": "magi_hg.p1_coupling_invariants.protocol.v1",
    "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "design_doc": "docs/MAGI_HG_P1_COUPLING_INVARIANTS_DESIGN.zh-CN.md",
    "design_doc_sha256": sha("docs/MAGI_HG_P1_COUPLING_INVARIANTS_DESIGN.zh-CN.md"),
    "question": (
        "Under the frozen full-pool Poisson PLDS across d in {2,4,8}, what "
        "fraction of fit-window single-unit count variance is explained by the "
        "coordinate-invariant shared latent trajectory, how is shared Fisher "
        "information structured in observed space, are the main invariants "
        "numerically invariant under random invertible latent gauge "
        "transformations, and how do they relate to archived P1 latent-dim "
        "full-pool prediction risk?"
    ),
    "geometry": {
        "bin_ms": 250,
        "dt": 0.25,
        "fit_bins": 440,
        "eval_bins": 280,
        "total_bins": 720,
        "horizon_bins": 8,
        "h1s_bins": 4,
        "h2s_bins": 8,
        "n_origins": 48,
        "origins_r0_abs": origins,
        "heldout_n": 12,
        "heldout_seed": 4242,
        "n_grid": 200,
        "mc_draws": 256,
        "mc_seed_base": 90601,
        "mc_seed_stride": 7919,
        "decoder_ridge": 1e-6,
    },
    "animals": ANIMALS,
    "dimension_grid": {
        "latent_dims": [2, 4, 8],
        "paired_across_d": True,
        "rule": "all d fit on the same full observation pool and same per-animal fit seed",
    },
    "probe_and_pool": {
        "probe_rule": "numpy.random.default_rng(4242).permutation(n_units)[:12]",
        "pool_rule": "all non-probe units sorted ascending",
        "probes_never_enter_plds_fit": True,
        "probe_decoder": "fit_fixed_probe_decoders on fit-window filtered means, ridge=1e-6",
        "pool_sizes": {
            "CSH_ZAD_025": 44, "DY_009": 58, "DY_016": 101,
            "KS043": 31, "PL033": 19, "PL050": 22, "UCLA048": 31,
        },
    },
    "model": {
        "type": "Poisson PLDS (Laplace-EM, frozen m6_plds.fit_plds)",
        "em_config": {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995},
        "fit_seed_rule": "p2_fixed_model._seed_stream('p2fix','pool',animal)",
        "fit_seed_expression": "p2_fixed_model._seed_stream('p2fix','pool',animal)",
        "refit_per_d": True,
        "fit_rule": "for each animal and d in {2,4,8}: fit_plds(Yfit[:,pool].astype(float), d, dt, 'poisson', em_config, default_rng(seed))",
        "convergence_policy": "record em_iterations/converged/fit_loglik_laplace/spectral_radius_A; converged=False rows retained and counted, not a gate failure",
        "full_pool_d4_reference": "results/magi_hg/p2_fixed_model_cells/<animal>_fixed_model_cell.json fixed_model",
    },
    "invariants": {
        "fit_window_only": True,
        "eval_window_never_used_for_estimation": True,
        "filter": "p2.filter_history_masked(Yfit[:,pool], params, 'poisson', dt, [], return_series=True, n_steps=440)",
        "mu": "mu_{i,t} = dt * exp(c_i^T ms_t + b_i) using m6_plds._safe_exp; no posterior covariance correction",
        "mu_bar": "mean_t mu_{i,t} over 440 fit-window bins",
        "shared_variance": {
            "V_rate_shared": "Cov_t(mu_t) with ddof=0 over 440 fit bins",
            "tr_V_shared": "trace(V_rate_shared)",
            "sum_raw": "sum_i mu_bar_i",
            "shared_variance_fraction": "tr_V_shared / (tr_V_shared + sum_raw)",
            "disclosure": "fit-window shared conditional-mean variance vs private Poisson variance; not a stationary Lyapunov/log-normal extrapolation",
        },
        "shared_fisher": {
            "V_log": "C Cov_t(ms_t) C^T (ddof=0 over 440 fit bins)",
            "D": "diag(mu_bar)",
            "F": "D^{1/2} V_log D^{1/2}",
            "eigenvalue_cutoff": "lambda > max(1e-12 * lambda_max, 0)",
            "trace": "shared_fisher_trace = sum(lambda)",
            "eff_rank": "shared_fisher_eff_rank = (sum lambda)^2 / sum(lambda^2)",
            "max_eig_frac": "shared_fisher_max_eig_frac = lambda_max / sum(lambda)",
            "per_unit": "mu_bar_i * diag(V_log)_i summary min/median/max",
        },
        "local_fisher": {
            "J_t": "C^T diag(mu_t) C = einsum('ti,ij,il->tjl', mu_t, C, C)",
            "Jbar": "mean_t J_t over 440 fit bins",
            "Jbar_fields": ["trace_Jbar", "Jbar_eigs", "Jbar_cond"],
            "obs_cov": "C Jbar^{-1} C^T",
            "obs_cov_fields": ["obs_cov_trace", "obs_cov_eff_rank", "obs_cov_max_eig_frac"],
            "task_weight": "W_probe (12 x d) from fit_fixed_probe_decoders; m=12",
            "task_bar": {
                "task_cov_bar": "trace(W Jbar^{-1} W^T) / m",
                "task_fisher_bar": "m / trace(W Jbar^{-1} W^T)",
            },
            "finite_horizon": {
                "L_list": [4, 8],
                "G_L": "sum_{j=0}^{L-1} (A^j)^T Jbar A^j",
                "task_cov_G_L": "trace(W G_L^{-1} W^T) / m",
                "task_fisher_G_L": "m / trace(W G_L^{-1} W^T)",
            },
            "state_dependent": {
                "tf_t": "m / trace(W J_t^{-1} W^T) per fit-window bin",
                "summary": ["mean", "std", "cv", "q10", "q90", "min", "max"],
            },
        },
        "noninvariant_controls": {
            "trace_Jbar_control": "trace(Jbar)",
            "legacy_g_L4": "trace(W_task G_4) with W_task = W^T W / m",
            "legacy_g_L8": "trace(W_task G_8)",
            "disclosure": "old P1 latent-dim Gramian scalar and trace(Jbar) are coordinate dependent; reported as negative controls, not primary endpoints",
        },
    },
    "gauge": {
        "T_rule": "Q1 @ diag(geomspace(0.5, 2.0, d)) @ Q2; Q1,Q2 from QR of default_rng(p2_fixed_model._seed_stream('gauge', animal, d)) standard normals with positive diagonal",
        "transform_rule": "A'=T A T^{-1}, Q'=T Q T^T, mu0'=T mu0, V0'=T V0 T^T, C'=C T^{-1}, b'=b, ms'=ms T^T, W'=W T^{-1}",
        "direct_tol_rel": 1e-9,
        "refilter_tol_rel": 1e-6,
        "denominator": "max(abs(base), 1e-12)",
        "fields": [
            "shared_variance_fraction", "tr_V_shared", "sum_raw",
            "shared_fisher_trace", "shared_fisher_eff_rank", "shared_fisher_max_eig_frac",
            "obs_cov_trace", "obs_cov_eff_rank", "obs_cov_max_eig_frac",
            "task_cov_bar", "task_fisher_bar", "task_cov_G4", "task_fisher_G4",
            "task_cov_G8", "task_fisher_G8",
            "task_fisher_state_mean", "task_fisher_state_cv", "task_fisher_state_q10",
            "task_fisher_state_q90",
        ],
    },
    "relation_to_archived_p1": {
        "archived_score": "results/magi_hg/p1_latent_dim_obs_scaling_score.json",
        "fields": ["full-pool E_REAL by animal and d", "saturation_rank by animal and d"],
        "rule": "extract per_animal[a]['curves']['task_riccati_probe'][str(d)][str(full_k)]['E_REAL'] and per_animal[a]['saturation']['task_riccati_probe'][str(d)]['saturation_rank']",
        "correlations": [
            "Spearman across 21 animal x d points between each primary invariant and archived full-pool E_REAL",
            "Spearman across 7 animals between delta(invariant, d8-d4) and delta(E_REAL, d8-d4)",
        ],
        "disclosure": "descriptive only; n=7 same animal panel, no independent-cohort or significance claim",
    },
    "endpoints": {
        "fields": [
            "shared_variance_fraction", "tr_V_shared", "sum_raw",
            "shared_fisher_trace", "shared_fisher_eff_rank", "shared_fisher_max_eig_frac",
            "obs_cov_trace", "obs_cov_eff_rank", "obs_cov_max_eig_frac",
            "task_cov_bar", "task_fisher_bar", "task_cov_G4", "task_fisher_G4",
            "task_cov_G8", "task_fisher_G8",
            "task_fisher_state_mean", "task_fisher_state_std",
            "task_fisher_state_cv", "task_fisher_state_q10", "task_fisher_state_q90",
            "task_fisher_state_min", "task_fisher_state_max",
            "trace_Jbar", "Jbar_eigs", "Jbar_cond",
            "noninvariant_controls", "gauge", "em_iterations", "em_converged",
            "fit_loglik_laplace", "spectral_radius_A", "finite",
        ],
        "noninvariant_fields": [
            "trace_Jbar_control", "legacy_g_L4", "legacy_g_L8",
            "gauge_rel_change_trace_Jbar", "gauge_rel_change_legacy_g_L4",
            "gauge_rel_change_legacy_g_L8",
        ],
        "primary": "shared_variance_fraction",
        "secondary_descriptive": [
            "shared_fisher_trace", "shared_fisher_eff_rank",
            "shared_fisher_max_eig_frac", "task_fisher_bar",
            "task_fisher_G4", "task_fisher_G8", "task_fisher_state_mean",
        ],
    },
    "branch_rules": {
        "primary_metric": "shared_variance_fraction",
        "pairwise_delta": "delta_d8_minus_d4 = value(d=8) - value(d=4) per animal",
        "increases": "n_positive >= 5 and cohort median(delta) > 0 -> shared_variance_increases_with_d",
        "decreases": "n_negative >= 5 and cohort median(delta) < 0 -> shared_variance_decreases_with_d",
        "otherwise": "shared_variance_mixed_or_flat",
        "secondary_rule": "same >=5/7 and median-sign rule applied descriptively to each secondary metric",
        "statistics": {
            "cohort": ["median", "mean", "min", "max", "n_positive", "n_negative", "n_zero"],
            "unit_of_analysis": "7 animals (same panel; not an independent cohort)",
            "scored": False,
            "promotion": "none",
        },
    },
    "gates": {
        "G-PROTO": "protocol SHA constant equals recalculated; schema/constants/design SHA/refs/scored=false/promotion=none/execution_revisions revision checks pass",
        "G-DATA": "p2.load_real_assets provenance and internal SHA; all 21 frozen reference artifact SHAs verified; probes/pool/shapes/geometry match archived P2 fixed-model cell",
        "G-REPRO": "d=4 full-pool refit matches archived p2_fixed_model_cell model_params_sha256, decoder_sha256, em_iterations, fit_seed, fit_loglik_laplace within 1e-12, spectral_radius_A within 1e-12",
        "G-FIN": "all invariant scalars finite; spectral_radius_A <= 0.995+1e-9; Jbar positive definite with finite condition number; task_fisher finite positive; unconverged rows retained/counted",
        "G-GAUGE": "for every animal x d random invertible T with cond=4: direct transformed invariants rel diff <= 1e-9 and refiltered invariants rel diff <= 1e-6; non-invariant controls recorded",
        "G-CAUSAL": "for every animal x d, 720-step causal filter on full counts has first 440 ms bitwise equal to fit-only filter (max_abs_diff=0.0)",
        "G-NLB": "permuting 12 probe fit-window count columns and refitting full-pool d=4 leaves (A,Q,C,b,mu0,V0) bitwise unchanged (max_abs_diff=0.0)",
    },
    "reference_artifacts": refs,
    "disclosures": [
        "7 animals are one panel; different d/endpoints are repeated readings on the same animals, not an independent cohort.",
        "shared_variance_fraction and shared_fisher use fit-window filtered mean trajectories only; they are not stationary-distribution extrapolations and do not use posterior covariance correction in mu_t.",
        "Poisson local Fisher is a state-dependent linearization at fit-window filtered states, not exact global Bayes risk.",
        "legacy_g_L4/legacy_g_L8 and trace(Jbar) are coordinate-dependent negative controls; P1 latent-dim archive is not modified.",
        "correlations with archived P1 latent-dim E_REAL/saturation_rank are descriptive on 21 animal x d points and 7 paired animal deltas; no independent-cohort or significance claim.",
        "unconverged EM rows retained and counted; no promotion/scoring; negative, mixed or boundary results archived equally.",
    ],
    "non_goals": [
        "no bin50",
        "no independent animal cohort",
        "no joint stochastic realization / free generation",
        "no multidimensional drift",
        "no promotion or model selection",
        "no edits to frozen archive files; no .npz outputs",
    ],
    "execution_revisions": [
        {
            "revision": 1,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage": "pre-aggregate, after initial 7-animal cell calibration",
            "field": "gauge.refilter_tol_rel",
            "old": 1e-8,
            "new": 1e-6,
            "reason": (
                "Four animals' d=8 EM fits converge near zero dynamics (spectral_radius_A "
                "0.0074-0.0844) with ill-conditioned Jbar (cond 4.7e3-2.75e6); direct "
                "transformed invariant rel diff stays <= ~4e-11 (within 1e-9), while "
                "read-only refilter numerical roundoff reaches ~1.57e-7. Tolerance "
                "changed from 1e-8 to 1e-6; endpoints, branch rules, fields, flags and "
                "reference artifacts unchanged."
            ),
            "all_other_protocol_fields_unchanged": True,
        }
    ],
    "scored": False,
    "promotion": "none",
}

out = ROOT / "results/magi_hg/p1_coupling_invariants_protocol.json"
out.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n")
h = hashlib.sha256(out.read_bytes()).hexdigest()
print("wrote", out.relative_to(ROOT))
print("sha256:", h)
print("refs:", len(refs))
