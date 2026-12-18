"""Freeze P2-Observation Scaling (mouse spike-count) protocol before execution."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

proto = {
    "schema": "magi_hg.p2_obs_scaling.protocol.v1",
    "frozen_at_utc": "2026-12-17T00:00:00+00:00",
    "design_doc": "docs/MAGI_HG_P2_OBSERVATION_SCALING_DESIGN.zh-CN.md",
    "question": "Do observation saturation/mismatch effects found in zebrafish calcium SSM replicate in mouse spike-count PLDS, and is saturation mismatch-driven or subpopulation-completion-driven?",
    "geometry": {
        "bin_ms": 250, "dt": 0.25, "lags": 4, "horizon_bins": 8,
        "fit_bins": 440, "eval_bins": 280, "n_origins": 48, "endpoint": "1s",
        "latent_k": 4,
    },
    "animals": ["CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048"],
    "probe_sets": "identical to P2 co-smoothing heldout_indices per animal (seed 4242 permutation first 12); frozen bitwise",
    "observation_pool": "all non-probe units per animal; pool sizes: PL033 19, PL050 22, KS043 31, UCLA048 31, CSH 44, DY_009 58, DY_016 101",
    "k_grid": {
        "rule": "k in {4, 8, 16} for all animals; +24 where pool>=24 (5 animals except PL033/PL050); +32 where pool>=32 (CSH/DY_009/DY_016); full-pool reference always included",
    },
    "nlb_strict_refit": {
        "rule": "for each (animal, strategy, rep, k) subset S: refit PLDS (k=4, EM) on fit-window counts of units in S ONLY; probe units NEVER enter fitting; no reuse of full-panel parameters",
        "fit_discipline": "same fit_plds machinery and convergence settings as archived fits where applicable; record em_iterations/converged/fit_loglik per fit",
    },
    "selection_strategies": {
        "random_nested": {"reps": 5, "seeds": "deterministic seed stream recorded per (animal, rep)"},
        "task_riccati_probe": {
            "reps": 1,
            "definition": "greedy forward selection: at each step add the pool unit maximizing expected probe predictive-information gain under the CURRENT subset refit model; operationalization: Poisson observation information of candidate row weighted by filtered-state posterior covariance projected onto probe emissions; first-step ranking computed from a pool-only fit recorded as ranker artifact; ranker bias disclosed in sensitivity",
        },
        "loading_norm_desc": {"reps": 1, "definition": "sensitivity arm: descending full-panel loading norm order; tests P2-Audit subpopulation prediction; marked sensitivity not primary"},
    },
    "endpoints": {
        "E_REAL": "probe-12 1s-endpoint predictive NLL with masked causal filtering using only the k observed units (identical masked-filter machinery as P2 C3); per (animal, strategy, k), random reps averaged",
        "E_BAYES": "model-internal posterior expected risk proxy: steady-state filtered covariance trace projected onto probe emissions weighted by Poisson information (Riccati proxy, zebrafish R_Bayes analog)",
        "E_MISMATCH": "E_REAL - E_BAYES decomposition identity; numerical closure error recorded as invariant",
        "saturation": "per-doubling mean relative improvement < 1% AND 95% bootstrap CI upper < 2% triggers operational saturation C*; U-shape detection: risk increases after minimum",
        "mechanism_discrimination": {
            "subpopulation_completion": "saturation onset coincides with completion of strongly-coupled subpopulation coverage (pool units ranked by full-panel loading norm tercile): coverage-of-strong-set vs k curve reported; if C* occurs at strong-set exhaustion -> subpopulation_completion",
            "mismatch_driven": "if mismatch increment dominates before strong-set exhausted -> zebrafish-type mismatch_driven",
            "both": "report decomposition contributions",
        },
        "riccati_vs_random": "relative improvement of task_riccati_probe over random_nested mean at each shared k; win-count per animal",
    },
    "gates": {
        "G-DATA": "panel/params SHA reverify before use",
        "G-CAUSAL": "post-origin perturbation bitwise invariance per scored cell",
        "G-FIN": "all NLL finite",
        "G-NLB": "probe leakage test: permuting probe-unit fit-window counts must leave all fitted parameters bitwise unchanged (proves probes never enter fitting)",
        "G-NEST": "nestedness: strategy subset sequences strictly nested by construction; verified and recorded",
    },
    "non_goals": ["no bin50", "no robust-inference variants", "no cross-animal pooling", "no latent dimension scan"],
    "execution_revisions": [],
    "scored": False, "promotion": "none",
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT/"results/magi_hg/p2_obs_scaling_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
