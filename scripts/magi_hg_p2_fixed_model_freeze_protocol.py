"""Freeze P2-Fixed-Model protocol before execution (new experiment; no frozen
archive modified).  Writes results/magi_hg/p2_fixed_model_protocol.json and
prints its SHA-256."""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


ANIMALS = ["CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048"]
refs = {
    "results/magi_hg/p2_obs_scaling_protocol.json": sha("results/magi_hg/p2_obs_scaling_protocol.json"),
    "results/magi_hg/p2_obs_scaling_score.json": sha("results/magi_hg/p2_obs_scaling_score.json"),
}
for animal in ANIMALS:
    rel = f"results/magi_hg/p2_obs_scaling_cells/{animal}_obs_scaling_cell.json"
    refs[rel] = sha(rel)

proto = {
    "schema": "magi_hg.p2_fixed_model.protocol.v1",
    "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "design_doc": "docs/MAGI_HG_P2_FIXED_MODEL_DESIGN.zh-CN.md",
    "design_doc_sha256": sha("docs/MAGI_HG_P2_FIXED_MODEL_DESIGN.zh-CN.md"),
    "question": (
        "Under a single fixed full-observation-pool PLDS (k=4 Poisson EM) and "
        "a single fixed probe decoder, does observation-subset scaling in mouse "
        "spike counts show early saturation without U-shape, and how does it "
        "compare with archived subset-refit P2-Observation Scaling curves?"
    ),
    "geometry": {
        "bin_ms": 250, "dt": 0.25, "lags": 4, "horizon_bins": 8,
        "fit_bins": 440, "eval_bins": 280, "n_origins": 48, "endpoint": "1s",
        "latent_k": 4, "n_probes": 12, "probe_seed": 4242,
        "n_grid": 200, "mc_draws": 256,
        "mc_seed_base": 90601, "mc_seed_stride": 7919,
    },
    "animals": ANIMALS,
    "probe_and_pool_rule": (
        "heldout probes identical to P2 co-smoothing / P2 observation scaling "
        "(numpy default_rng(4242).permutation(n_units)[:12]); observation pool "
        "= all non-probe units; pool sizes PL033 19, PL050 22, KS043 31, "
        "UCLA048 31, CSH_ZAD_025 44, DY_009 58, DY_016 101"
    ),
    "fixed_model": {
        "rule": (
            "per animal, one PLDS k=4 Poisson EM fit on fit-window 440 bins "
            "using ALL pool units only (probes NEVER enter fitting); fixed "
            "across all subsets, strategies, reps and k"
        ),
        "em_config": {"max_iterations": 150, "rel_tol": 1e-5,
                      "spectral_cap": 0.995},
        "fit_seed_stream": "sha256('p2fix|pool|animal')[:12] % 2**31",
        "record": ["em_iterations", "converged", "fit_loglik_laplace",
                   "spectral_radius_A", "model_params_sha256",
                   "decoder_sha256"],
        "fixed_probe_decoder": (
            "Poisson ridge (ridge=1e-6, intercept, offset=log dt) of probe "
            "counts on fit-window (440 bins) posterior-mean latents from the "
            "fixed full-pool model; fit once per animal and never refit per "
            "subset; evaluation-time adapter disclosure D1"
        ),
    },
    "k_grid": {
        "rule": (
            "same as P2 observation scaling: {4,8,16} all animals; +24 if "
            "pool>=24; +32 if pool>=32; full-pool reference always included"
        ),
    },
    "selection_strategies": {
        "random_nested": {
            "reps": 5,
            "seeds": "sha256('rand|animal|rep')[:12] % 2**31 (bitwise same as P2 archived)",
            "pairing": "subsets bitwise paired with archived P2 observation-scaling random_nested",
        },
        "task_riccati_probe": {
            "reps": 1,
            "definition": (
                "greedy forward selection on the FIXED full-pool model: "
                "gain(u)=(P c_u)^T W_task (P c_u)/(r_u + c_u P c_u^T), "
                "W_task=sum_{h=1..4}(A^h)^T(W_dec^T W_dec/m)(A^h), "
                "r_u=1/max(cbar_u,1e-6) from fit window, steady-state DARE "
                "recomputed after each addition"
            ),
            "disclosure": "ranker differs from archived P2 ranker (fixed model, single coordinate frame); strategy-level compare only",
        },
        "loading_norm_desc": {
            "reps": 1,
            "definition": "descending ||C_u|| order from the fixed full-pool model (not archived full-panel loadings; sensitivity arm)",
        },
    },
    "endpoints": {
        "E_REAL": (
            "probe-12 1s-endpoint predictive NLL (first 4 of 8 bins) using "
            "only subset S observed in the fixed-model filter and fixed "
            "probe decoder; MC predictive pmf discipline identical to P2 "
            "(n_grid=200 tail >=200, 256 draws, seed 90601+oi*7919)"
        ),
        "E_BAYES_H": "mean predictive entropy (nats/bin) of the fixed-model fixed-decoder predictive pmf",
        "E_ENTROPY_GAP": "E_REAL - E_BAYES_H (empirical CE minus model predictive entropy; NOT strict KL/Bayes-risk mismatch)",
        "E_BAYES_RICCATI_literal": (
            "diagnostic only: trace(W_task_fixed @ P_ss(S)) in rate^2 using "
            "fixed A,Q, observed subset C rows, and r_u=1/max(cbar_u,1e-6); "
            "not used in any decomposition identity"
        ),
        "saturation": (
            "per doubling (4->8, 8->16, 16->32) mean relative probe risk "
            "improvement < 1% AND 95% probe bootstrap CI upper < 2% => "
            "saturated; earliest saturated transition 'from' = saturation_onset_k; "
            "2000 bootstrap resamples seeded by sha256('boot|animal|strategy|from|to')"
        ),
        "u_shape": "risk increases after the k-grid minimum and end risk is above the minimum",
        "riccati_vs_random": (
            "relative improvement and win count of task_riccati_probe over "
            "random_nested rep-mean at each shared k"
        ),
        "fixed_vs_refit": (
            "per (animal,strategy,k): E_REAL_fixed - E_REAL_refit from archived "
            "p2_obs_scaling_score.json; random_nested exactly subset-paired, "
            "task/loading strategy-level only; per animal median over shared k; "
            "cohort median per k and count fixed-better animals"
        ),
        "primary_branch_rules": {
            "metric_strategy": "task_riccati_probe",
            "fixed_model_early_saturation": ">=5/7 animals saturation_onset_k <= 8",
            "fixed_model_no_ushape": "<=1/7 animals u_shape true",
            "fixed_model_profile": (
                "early_saturation_no_ushape if both; "
                "early_saturation_with_ushape if early_saturation true and no_ushape false; "
                "delayed_or_mixed if early_saturation false"
            ),
            "fixed_beats_refit_majority": (
                ">=5/7 animals per-animal median over shared k of "
                "(E_REAL_fixed - E_REAL_refit) < 0"
            ),
            "note": "descriptive research readout only; scored=false, promotion=none",
        },
    },
    "gates": {
        "G-PROTO": "protocol SHA recomputed at every cell/aggregate/validate",
        "G-DATA": "load_real_assets internal SHA verification; frozen reference_artifacts SHAs rechecked before cell execution",
        "G-FIXED": "fixed PLDS params and fixed decoder bitwise invariant across all subset scorings (SHA before/after)",
        "G-PAIR": "random_nested subsets bitwise equal to archived P2 observation-scaling subsets for every (rep,k)",
        "G-FIN": "all NLL and entropy finite; predictive pmf row sums equal 1 within 1e-9",
        "G-NEST": "per (strategy,rep) subsets strictly nested across k",
        "G-CAUSAL": "erasing counts at/after sampled origins leaves fixed-model filtered state at origin bitwise invariant",
        "G-NLB": "permuting probe fit-window counts and refitting full-pool fixed model leaves PLDS params bitwise invariant",
    },
    "reference_artifacts": refs,
    "non_goals": [
        "no bin50", "no latent dimension scan", "no refitting per subset",
        "no cross-animal pooling", "no simulation calibration",
        "no promotion/model selection", "no .npz archive",
    ],
    "execution_revisions": [],
    "scored": False,
    "promotion": "none",
}

txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT / "results/magi_hg/p2_fixed_model_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
