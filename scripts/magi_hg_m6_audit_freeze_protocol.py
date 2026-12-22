"""Freeze the M6 specificity-audit protocol v1 (pure simulation, k=1)."""
import hashlib
import json
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_audit_v1_protocol.json"

proto = {
    "schema": "magi_hg.m6_audit.specificity.protocol.v1",
    "frozen_at_utc": "__NOW__",
    "name": "M6 Specificity Audit (inference-induced vs model-class-intrinsic phantom)",
    "nature": "pure simulation; no real-data contact; scored=false; promotion=none",
    "lineage": {
        "design_doc": "docs/MAGI_HG_M6_SPECIFICITY_AUDIT_DESIGN.zh-CN.md",
        "motivation": "M6-2/M6-3 terminated: phantom nonlinear predictive advantage on LINEAR truth "
                      "panels; indirect evidence pointed at Laplace-filter systematic residuals being "
                      "harvested by the fitted D. This audit directly tests whether the phantom "
                      "survives exact Bayesian (grid) reference inference.",
        "readonly_reuse": ["experiments/magi_hg_round/m6_pem.py (filter_history_nl, fit_pem_nl, predictive_count_pmf_nl)",
                            "experiments/magi_hg_round/m6_pem_fast.py (numba PEM objective)",
                            "experiments/magi_hg_round/m6_plds.py (fit_plds, _filter_history, predictive_count_pmf)",
                            "experiments/magi_hg_round/m6_nlplds.py (simulate_counts_nl, exact frozen-equation simulator)",
                            "experiments/magi_hg_round/m6_3_pem.py (gate_scoring geometry replica only)"],
        "new_machines": ["experiments/magi_hg_round/m6_audit_grid.py (exact grid reference inference, smoke-verified)",
                          "experiments/magi_hg_round/m6_audit_run.py (audit runner)"]
    },
    "question": ("Is the M6-2/M6-3 phantom nonlinear advantage inference-induced (Laplace approximation "
                 "harvesting its own systematic residuals) or model-class-intrinsic (exact Bayesian "
                 "inference of the nonlinear model class still beats the linear model on linear truth)?"),
    "falsifiable_proposition": ("On linear truth panels, the NL-Laplace phantom advantage vanishes "
                                "(shrinks >= 80% or loses sign) under grid exact reference inference. "
                                "If it holds: phantom is inference-induced, the bottleneck is the "
                                "inference machine not the model class. If it fails: model-class "
                                "intrinsic pathology, PEM route impossible under ANY inference method."),
    "scale": {
        "k": 1,
        "rationale": "exact Bayesian reference at k=1 is implementable on a grid; no exact reference "
                     "exists at k=4 (SMC only asymptotically exact with its own noise). k=1 is an "
                     "intentionally scaled audit; gate G0 requires the Laplace phantom to reproduce "
                     "at k=1 on linear truth, otherwise the audit is incommensurate-scale and terminates.",
        "transition": "z' = a z + d tanh(z) + eps, eps ~ N(0, Q); D degenerates to scalar d"
    },
    "panel": {
        "T": 2600, "fit_split": 2200, "n_units": 20, "dt": 0.05,
        "n_origins": 9, "origin_spacing_bins": 40, "horizon_bins": 20,
        "scoring_geometry": "replica of m6_3_pem.gate_scoring strict-causal protocol: memoized causal "
                            "filter pass over fit+eval[:max_r0]; per-origin posterior state at "
                            "state_idx = fit_split + r0 - 1; open-loop rollout of horizon bins; per-bin "
                            "predictive count NLL summed over units x origins x horizon; mean NLL per "
                            "unit per bin; tail cap at n_grid_max=200 with v3 semantics "
                            "(final bin = P(N >= cap), gammainc upper tail)"
    },
    "truth_family": {
        "a": "uniform in [0.80, 0.93], spectrally capped (scalar: clip to <= 0.93 already implied)",
        "d_true": {"linear": 0.0, "nonlinear": "|d| uniform in [0.15, 0.30], random sign"},
        "Q": 0.06,
        "C": "0.5 * N(0,1) per unit (n=20)",
        "b": "-1.3 + 0.3 * N(0,1) per unit",
        "mu0": 0.0, "V0": 0.1,
        "regime_rejection": "resample until 3.0 <= max|z| <= 6.0 AND max count >= 10 "
                            "(mirrors m6_3_pem.simulate_regime_checked, scalar version); "
                            "panels outside the nonlinear zone or too sparse carry no power by construction"
    },
    "seeds": [101, 202, 303, 404, 505],
    "ridges": [1.0, 10.0, 100.0],
    "fit_discipline": {
        "linear_base": "m6_3_pem.fit_linear_base replicated at k=1: fit_plds(Yfit, k=1, dt, 'poisson', "
                       "cfg={max_iterations: 50, rel_tol: 1e-5}, rng_init=default_rng(20261216)); "
                       "converged linear params freeze A,Q,C,b,mu0,V0 for all matched-PEM fits",
        "pem_laplace": "m6_pem.fit_pem_nl(base, Yfit, dt, ridge) as-is (numba objective inside L-BFGS-B, "
                       "exact numpy re-evaluation of final value); scalar d",
        "pem_grid": "L-BFGS-B on m6_audit_grid.pem_predll_grid scalar d with identical ridge term; "
                    "maxiter 200, ftol 1e-9, gtol 1e-5",
        "oracle": "parameters fixed at truth (linear truth: d=0; nonlinear truth: d=d_true)"
    },
    "inference_machines": {
        "laplace": "m6_pem.filter_history_nl causal Laplace filter; k=1-compatible as-is; "
                   "bitwise-identical to the linear filter at d=0 by construction",
        "grid": "m6_audit_grid exact Bayesian filtering on z in [-6, 6], M=241 uniform grid; "
                "transition matrix rows normalized; emission Poisson per unit"
    },
    "integration_machines": {
        "primary_grid_exact": "BOTH inference arms are scored with the exact grid rollout "
                              "(m6_audit_grid.predictive_count_pmf_exact: transition-matrix power "
                              "iteration + grid-mixture count pmf, NO Monte Carlo). Differences "
                              "between arms are then attributable purely to inference (filter/fit), "
                              "not integration. The Laplace arm's filter posterior (mean, variance) "
                              "is moment-matched onto the grid at each origin: "
                              "w ∝ N(z; m, max(var, 1e-6)) dz, normalized.",
        "secondary_mc_reference": "Laplace + MC unscented rollout (m6_pem.predictive_count_pmf_nl) and "
                                  "linear MC rollout (m6_plds.predictive_count_pmf) replicating the "
                                  "M6-3 production configuration as a secondary reference arm; "
                                  "mc_draws=256, seedbase 90601, origin stride 7919"
    },
    "cells": {
        "structure": "seeds(5) x truth(linear, nonlinear) x tier(oracle, matched-PEM) x "
                     "inference(laplace, grid); PEM cells additionally x ridges(3)",
        "scored_models": "each cell scores both the NL model (d as fitted/oracle) and the LIN model "
                         "(d=0, same base params); delta = NLL(NL) - NLL(LIN)"
    },
    "endpoints": {
        "E1_primary_phantom": "linear-truth panels: delta per seed/inference/tier; phantom = delta < 0. "
                              "Primary comparison: matched-PEM tier, grid vs laplace inference, "
                              "primary grid-exact integration. Verdict inference-induced if "
                              "median_delta_pem_grid >= -2e-4 OR |median phantom| shrinks by >= 80% "
                              "vs laplace arm; model-class-intrinsic if grid phantom magnitude "
                              "comparable to laplace phantom",
        "E2_power": "nonlinear-truth panels: same delta; tests whether exact inference also erases the "
                    "TRUE advantage (blindness cost) or selectively removes the phantom",
        "E3_operator_error": "weighted MSE of (f_hat - f_true) under the TRUE stationary measure of z "
                             "(grid eigenvector of true transition matrix); gauge: scalar sign aligned "
                             "to positive correlation with truth; stationary-variance standardized",
        "E4_oracle_noise_floor": "oracle tier: per-seed NLL(laplace) - NLL(grid) at correct parameters; "
                                 "pure filter-bias measure independent of fitting"
    },
    "gates": {
        "G0_comparability": {"rule": "laplace phantom reproduces at k=1 on linear truth: "
                                     "median delta_pem_laplace (matched-PEM, ridge=10, grid-exact "
                                     "integration) < -2e-3 nats/bin in at least 3 of 5 seeds",
                              "on_failure": "audit scale incommensurate with the original phenomenon; "
                                            "terminate and report as incommensurate-scale negative"},
        "G1_machine_sanity": {"rule": "grid exact inference is not worse than laplace oracle by more "
                                      "than +1e-4 nats/bin on linear-truth oracle cells "
                                      "(E4 median <= +1e-4)",
                               "on_failure": "grid machine implementation error suspected; halt for "
                                             "machine debugging before any scientific interpretation"},
        "G2_grid_density": {"rule": "sensitivity substudy at M=481 on seed 101 linear truth matched-PEM "
                                    "ridge=10: grid-machine delta shift vs M=241 must be < 1e-4",
                             "on_failure": "grid discretization confounds the phantom comparison; "
                                           "report as machine limitation"}
    },
    "decision_rule": {
        "order": "G0 first (laplace phantom reproduction at k=1) before any other cell interpretation; "
                 "G1/G2 machine gates before endpoint interpretation",
        "inference_induced": "E1 verdict as defined in endpoints.E1_primary_phantom AND E2 shows true "
                             "advantage survives under exact inference (selective phantom removal)",
        "model_class_intrinsic": "grid phantom persists at comparable magnitude",
        "blindness_cost": "phantom removed but true advantage also removed: inference exactness is "
                          "non-specific, the PEM route is uninformative either way",
        "negative_archival": "all outcomes archived equally; scored=false; promotion=none regardless"
    },
    "execution_revisions": []
}


def main():
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("PROTOCOL_AUDIT_V1_SHA256 =", sha)


if __name__ == "__main__":
    main()
