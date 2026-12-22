"""Freeze P1-Latent-Dim x Observation-Scaling protocol before execution.

New sibling experiment; no frozen archive modified.  Writes
results/magi_hg/p1_latent_dim_obs_scaling_protocol.json and prints its SHA-256.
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
}
for animal in ANIMALS:
    for rel in (
        f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json",
        f"results/magi_hg/p2_fixed_model_cells/{animal}_fixed_model_cell.json",
    ):
        refs[rel] = sha(rel)

origins = list(range(480, 480 + 4 * 48, 4))

proto = {
    "schema": "magi_hg.p1_latent_dim_obs_scaling.protocol.v1",
    "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "design_doc": "docs/MAGI_HG_P1_LATENT_DIM_OBS_SCALING_DESIGN.zh-CN.md",
    "design_doc_sha256": sha("docs/MAGI_HG_P1_LATENT_DIM_OBS_SCALING_DESIGN.zh-CN.md"),
    "question": (
        "When the PLDS latent dimension d and the observed-unit budget k are "
        "varied on a paired 2-D grid d x k (d in {2,4,8}), does the observation "
        "saturation location shift systematically to the right for d=8 vs d=4, "
        "and do task-weighted finite-horizon Gramian / state-dependent Poisson "
        "local Fisher information and effective rank explain the empirical "
        "saturation location?"
    ),
    "geometry": {
        "bin_ms": 250,
        "dt": 0.25,
        "fit_bins": 440,
        "eval_bins": 280,
        "total_bins": 720,
        "lags": 4,
        "horizon_bins": 8,
        "endpoint_primary": "1s",
        "endpoint_secondary": "2s",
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
        "rule": "all d fit on the same archived subset and fit_seed for each (strategy,rep,k)",
    },
    "k_grid": {
        "excluded_k": [4],
        "exclusion_reason": "fit_plds requires d <= k; k=4 excluded for d=8 compatibility",
        "base": [8, 16],
        "extra_32_min_pool": 32,
        "include_full_pool": True,
        "rule": "sorted(unique({8,16} + [32 if pool>=32] + [full_pool]))",
        "pool_sizes": {
            "CSH_ZAD_025": 44, "DY_009": 58, "DY_016": 101,
            "KS043": 31, "PL033": 19, "PL050": 22, "UCLA048": 31,
        },
    },
    "probe_and_pool": {
        "probe_rule": "numpy.random.default_rng(4242).permutation(n_units)[:12]",
        "pool_rule": "all non-probe units sorted ascending",
        "probes_never_enter_plds_fit": True,
        "probe_decoder": "fit_poisson_ridge on fit-window filtered means, ridge=1e-6, intercept=True, offset=log(dt); evaluation-time adapter",
    },
    "subsets_and_strategies": {
        "paired_with_archived": "results/magi_hg/p2_obs_scaling_cells/*_obs_scaling_cell.json",
        "strategies": ["random_nested", "task_riccati_probe", "loading_norm_desc"],
        "random_reps": 5,
        "strategy_reps": {"random_nested": [0, 1, 2, 3, 4], "task_riccati_probe": [0], "loading_norm_desc": [0]},
        "subset_rule": "exact archived P2 obs-scaling row subset for same (animal,strategy,rep,k)",
        "fit_seed_rule": "exact archived P2 obs-scaling row fit_seed for same (animal,strategy,rep,k); same seed across d",
        "fit_window_rule": "fit counts[:, subset] (440 bins); probes excluded",
    },
    "model": {
        "type": "Poisson PLDS (Laplace-EM, frozen m6_plds.fit_plds)",
        "em_config": {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995},
        "init": "fit_plds default jitter with rng_init=default_rng(fit_seed)",
        "refit_per_row": True,
        "fit_rule": "for each (d,strategy,rep,k): fit_plds(Yfit[:,subset].astype(float), d, dt, 'poisson', em_config, default_rng(fit_seed))",
        "convergence_policy": "record em_iterations/converged/fit_loglik_laplace/spectral_radius_A; converged=False rows retained and counted, not a gate failure",
        "calibration_replay": {
            "em_config": {"max_iterations": 50, "rel_tol": 1e-5, "spectral_cap": 0.995},
            "rows_per_animal": [
                {"strategy": "task_riccati_probe", "rep": 0, "k": 16, "d": 4},
                {"strategy": "random_nested", "rep": 0, "k": 16, "d": 4},
            ],
            "compare": ["risk1_per_probe", "E_REAL", "E_BAYES_H"],
            "tol": 1e-12,
            "note": "reproduces archived P2 obs-scaling rows under archived 50-iteration config; main grid uses 150-iteration config",
        },
    },
    "gramian_and_fisher": {
        "formula": "G_L = sum_{j=0}^{L-1} (A^j)^T J_S A^j",
        "observable_matrix": "H = C_S (observed-subset rows of fitted C)",
        "fisher_definition": "J_S(z_t) = sum_{i in S} mu_{i,t} c_i c_i^T = C_S^T diag(mu_t) C_S, mu_{i,t}=dt*exp(c_i^T z_t+b_i) using fit-window causal filtered means z_t and frozen m6_plds._safe_exp",
        "state_average": "Jbar_S = (1/Tfit) sum_{t=0}^{Tfit-1} J_S(z_t), fit window 440 bins only",
        "state_dependence": {
            "task_scalar": "j_t = tr(W_task J_S(z_t))",
            "metrics": ["mean", "std", "cv=std/max(abs(mean),1e-12)", "q10", "q90", "relative_frobenius_variation=mean_t ||J_t-Jbar||_F/max(||Jbar||_F,1e-12)"],
            "disclosure": "local Fisher/Hessian linearization at filtered states; state-dependent; not global exact Bayes risk",
        },
        "task_weight": "W_task = W_probe^T W_probe / m, m=12; W_probe is fit-window probe decoder weights",
        "L_list": [4, 8],
        "task_scalar": "g_L = tr(W_task G_L) = tr(W_probe G_L W_probe^T / m) = tr(M_task)",
        "effective_ranks": {
            "task_eff_rank": "(tr M_task)^2 / tr(M_task^2)",
            "gram_eff_rank": "(tr G_L)^2 / tr(G_L^2)",
        },
        "gaussian_proxy": {
            "J_gauss": "C_S^T diag(max(ybar_fit_i,1e-6)) C_S using fit-window observed mean counts",
            "G_gauss_L": "sum_j (A^j)^T J_gauss A^j",
            "ratio": "gauss_fisher_ratio = g_L / max(g_L_gauss, 1e-300)",
            "disclosure": "fixed-precision Gaussian proxy using observed mean counts analogous to P2 effective_noise; diagnostic only",
        },
        "archive_matrices": True,
        "fit_window_only": True,
        "eval_window_never_used": True,
    },
    "endpoints": {
        "per_row": [
            "E_REAL", "E_REAL_2s", "E_BAYES_H", "E_BAYES_H_2s", "E_MISMATCH_H",
            "risk1_per_probe", "ent1_per_probe", "risk2_per_probe", "ent2_per_probe",
            "gramian", "em_iterations", "em_converged", "fit_loglik_laplace",
            "spectral_radius_A", "finite",
        ],
        "E_REAL": "12-probe mean 1s (first 4 bins) predictive NLL, nats/bin",
        "E_REAL_2s": "same nll averaged over all 8 horizon bins, nats/bin",
        "E_BAYES_H": "12-probe mean 1s model predictive pmf entropy, nats/bin",
        "E_MISMATCH_H": "E_REAL - E_BAYES_H (descriptive, not KL/Bayes-risk mismatch)",
        "gramian_fields": ["g_L4", "g_L8", "g_gauss_L4", "g_gauss_L8", "gauss_fisher_ratio4", "task_eff_rank4", "gram_eff_rank4", "trace_J", "mean_mu_sum", "local_fisher_cv", "local_fisher_rel_frob", "G_L4", "G_L8"],
        "secondary_dimension_endpoints": [
            "delta_E_d8_minus_d4_by_k", "delta_E_d8_minus_d2_by_k", "delta_E_d4_minus_d2_by_k",
            "interaction_8_16 = (E_REAL(d8,8)-E_REAL(d8,16)) - (E_REAL(d4,8)-E_REAL(d4,16))",
            "interaction_16_32 where applicable",
            "delta_g_L4_d8_minus_d4_by_k", "gramian_risk_gain_spearman",
        ],
    },
    "saturation_rule": {
        "curve": "for each animal/strategy/d: mean over reps first per probe, then mean over 12 probes",
        "transitions_ladder": "if 32 in k_grid: [(8,16),(16,32)] + [(32,full)] if full>32; else [(8,16)] + [(16,full)] if full>16",
        "relative_improvement": "rel=(r_from-r_to)/max(r_from,1e-12) per probe",
        "n_boot": 2000,
        "boot_seed_rule": "sha256('boot|animal|strategy|d|from|to')[:12] % 2**31",
        "saturated_criterion": "mean(rel)<0.01 and bootstrap 95% CI upper < 0.02",
        "worsening_counts_as_saturation": "mean(rel)<0 also terminates ladder as saturation-related",
        "onset_k_rule": "from of first saturated/worsening transition; None if none",
        "saturation_rank_rule": "index of first saturated/worsening transition; len(transitions) if none (right-censored)",
        "k_star": "argmin E_REAL over k grid",
        "u_shape": "risk rises after min k and end value > min value",
    },
    "branch_rules": {
        "primary_strategy": "task_riccati_probe",
        "primary_shift": "shift_rank(animal)=saturation_rank(d=8)-saturation_rank(d=4); positive = d=8 saturation moves right",
        "dimension_shift_right": "n_positive>=5 and cohort median shift_rank>0",
        "dimension_shift_left": "n_negative>=5 and cohort median shift_rank<0",
        "otherwise": "saturation_location_unchanged_or_mixed",
        "secondary_strategies_descriptive": ["random_nested", "loading_norm_desc"],
        "statistics": {
            "cohort": ["median", "mean", "min", "max", "n_positive", "n_negative", "n_zero"],
            "wilcoxon": "exact one-sided greater and exact two-sided, zero differences removed; p2._wilcoxon_one_sided_greater discipline",
            "unit_of_analysis": "7 animals (same panel; not an independent cohort)",
            "scored": False,
            "promotion": "none",
        },
    },
    "gates": {
        "G-PROTO": "protocol SHA constant equals recalculated; cell/score/validation embed protocol SHA",
        "G-DATA": "p2.load_real_assets internal SHA; all frozen reference artifacts SHA verified; heldout/origins/geometry match",
        "G-PAIR": "every row subset equals archived P2 obs-scaling cell same (animal,strategy,rep,k) subset bitwise; probes/pool/k_grid match",
        "G-REPRO": "archived-config replay rows (2 per animal) match archived P2 risk1_per_probe/E_REAL/E_BAYES_H within 1e-12",
        "G-FIN": "all NLL/entropy/Gramian/params finite; spectral_radius_A<=0.995+1e-9; converged_false counts recorded",
        "G-GRAM": "row Gramians symmetric, PSD relative tol 1e-8, G_L8-G_L4 PSD, tr(W_task G_L)=tr(M_task); record max residual",
        "G-CAUSAL": "frozen sampled rows task d in {2,4,8} k=16, random rep0 d=4 k=16, loading d=4 k=16: erasing counts from origin onward leaves filtered mean/cov bitwise unchanged (max_abs_diff=0.0)",
        "G-NLB": "permuting probe fit-window counts then refitting task k=16 d=4 with 150-iter config leaves (A,Q,C,b,mu0,V0) bitwise unchanged (max_abs_diff=0.0)",
    },
    "reference_artifacts": refs,
    "disclosures": [
        "7 animals are one panel; different d/k/strategy/endpoints are repeated readings on the same animals, not an independent cohort.",
        "main grid uses 150-iteration EM config (F-CAP) vs archived P2 obs-scaling 50-iteration config; G-REPRO separately replays archived 50-iteration rows to verify pipeline equivalence.",
        "probe decoder is an evaluation-time adapter fitted on fit-window filtered means; probes never enter PLDS fitting (G-NLB).",
        "d=8,k=8 is a square setting (latent dimension equals observed unit count); retained and disclosed.",
        "Poisson local Fisher is state-dependent linearization at fit-window filtered states, not exact global Bayes risk; state variability is reported separately and a fixed Gaussian proxy is compared.",
        "unconverged EM rows retained and counted; no promotion/scoring; negative or unchanged results archived equally.",
    ],
    "non_goals": [
        "no bin50",
        "no independent animal cohort",
        "no joint stochastic realization / free generation",
        "no multidimensional drift",
        "no promotion or model selection",
        "no edits to frozen archive files; no .npz outputs",
    ],
    "execution_revisions": [],
    "scored": False,
    "promotion": "none",
}

out = ROOT / "results/magi_hg/p1_latent_dim_obs_scaling_protocol.json"
out.write_text(json.dumps(proto, indent=1, sort_keys=True) + "\n")
h = hashlib.sha256(out.read_bytes()).hexdigest()
print("wrote", out.relative_to(ROOT))
print("sha256:", h)
print("refs:", len(refs))
