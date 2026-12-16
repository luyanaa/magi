"""Freeze the M6 specificity-audit protocol v2 (pilot-calibrated truth-family amendment)."""
import hashlib
import json
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_audit_v2_protocol.json"

proto = {
    "schema": "magi_hg.m6_audit.specificity.protocol.v2",
    "frozen_at_utc": "__NOW__",
    "name": "M6 Specificity Audit v2 (pilot-calibrated truth-family amendment)",
    "nature": "pure simulation; no real-data contact; scored=false; promotion=none",
    "supersedes": "results/magi_hg/m6_audit_v1_protocol.json (v1, never scored: infeasible truth family)",
    "amendment": {
        "reason": "v1's truth family (a in [0.80,0.93], Q=0.06, C-scale 0.5) is infeasible at k=1: "
                  "stationary zstd ~ 0.5 makes the frozen regime window zmax in [3,6] a >= 5.8-sigma "
                  "event — machine-development probing measured acceptance rate 0/20 and the rejection "
                  "loop never terminates. The k=4 archive's excitation statistics (zmax 3.2-5.4, "
                  "ymax 12-53) are dimensional: the max over 4 latent components and the quadrature-sum "
                  "excitation of 4 loading directions cannot be reproduced by a scalar chain at those "
                  "parameter scales. v1 was never scored; no endpoint was ever computed.",
        "correction": "truth family recalibrated by a machine-development pilot (seeds 11/22/33/44 x "
                      "families F0-F7, artifacts in artifacts/magi_hg/m6_audit/pilot/, machine-development "
                      "only, never part of any chain): dimensionless excitation matching scales C from "
                      "0.5 to 1.0 (the k=4 family's excitation is a quadrature sum over components), "
                      "a raised to [0.93,0.97] restoring cohort-like latent persistence, Q raised to "
                      "0.15 restoring stationary variance. F7 reproduces the target operating point: "
                      "zmax median 4.23 (archived k=4: 3.2-5.4), ymax median ~80 with wide spread "
                      "(archived: 12-53), and — decision-relevant — the Laplace phantom REPRODUCES on "
                      "linear truth (median -1.2e-3 nats/bin over pilot seeds, -4.1e-3 on the most "
                      "informative panel) while the grid arm erases it (+0.5e-3). F6 (a in [0.80,0.93]) "
                      "shows no phantom and was rejected.",
        "rejection_revision": "uniform for both truth panels: zmax in [3,6] AND ymax in [8,150]. "
                              "The lower ymax bound drops zero-information panels; the new upper ymax "
                              "bound drops explosive-rate panels (Poisson rate saturating the grid; "
                              "150 = 3x the archived k=4 maximum of 53) that misrepresent the audit "
                              "operating point.",
        "g0_recalibration": "G0 threshold recalibrated to the measured k=1 phantom scale: laplace "
                            "median delta over the 5 frozen seeds must be < -5e-4 nats/bin AND at "
                            "least 3 of 5 seeds individually < -2e-4 (v1 required median < -2e-3 in "
                            "3/5 seeds — calibrated on k=4 magnitudes, not reproducible at k=1).",
        "eval_contact_statement": "the audit is pure simulation; the pilot touched no scored endpoint "
                                  "of any chain; the selection rule (family with k=4-like excitation "
                                  "statistics AND phantom reproduction) was fixed before examining "
                                  "pilot endpoint magnitudes beyond the binary reproduction question"
    },
    "question": ("Is the M6-2/M6-3 phantom nonlinear advantage inference-induced (Laplace approximation "
                 "harvesting its own systematic residuals) or model-class-intrinsic (exact Bayesian "
                 "inference of the nonlinear model class still beats the linear model on linear truth)?"),
    "falsifiable_proposition": ("On linear truth panels, the NL-Laplace phantom advantage vanishes "
                                "(shrinks >= 80% or loses sign) under grid exact reference inference."),
    "scale": {
        "k": 1,
        "rationale": "exact Bayesian reference at k=1 is implementable on a grid; no exact reference "
                     "exists at k=4. k=1 is an intentionally scaled audit; gate G0 requires the Laplace "
                     "phantom to reproduce at k=1 on linear truth.",
        "transition": "z' = a z + d tanh(z) + eps, eps ~ N(0, Q); D degenerates to scalar d"
    },
    "panel": {
        "T": 2600, "fit_split": 2200, "n_units": 20, "dt": 0.05,
        "n_origins": 9, "origin_spacing_bins": 40, "horizon_bins": 20,
        "scoring_geometry": "replica of m6_3_pem.gate_scoring strict-causal protocol: memoized causal "
                            "filter pass over fit+eval[:max_r0]; per-origin posterior state at "
                            "state_idx = fit_split + r0 - 1; open-loop rollout of horizon bins; per-bin "
                            "predictive count NLL summed over units x origins x horizon; mean NLL per "
                            "unit per bin; tail cap at n_grid_max=200 with v3 semantics"
    },
    "truth_family": {
        "a": "uniform in [0.93, 0.97]",
        "d_true": {"linear": 0.0, "nonlinear": "|d| uniform in [0.15, 0.30], random sign"},
        "Q": 0.15,
        "C": "1.0 * N(0,1) per unit (n=20)",
        "b": "-1.3 + 0.3 * N(0,1) per unit",
        "mu0": 0.0, "V0": 0.1,
        "regime_rejection": "resample until zmax in [3,6] AND ymax in [8,150], uniform across truth panels"
    },
    "seeds": [101, 202, 303, 404, 505],
    "ridges": [1.0, 10.0, 100.0],
    "fit_discipline": {
        "linear_base": "fit_plds(Yfit, k=1, dt, 'poisson', cfg={max_iterations: 50, rel_tol: 1e-5}, "
                       "rng_init=default_rng(20261216)); converged linear params freeze A,Q,C,b,mu0,V0",
        "pem_laplace": "m6_pem.fit_pem_nl(base, Yfit, dt, ridge) as-is",
        "pem_grid": "L-BFGS-B on m6_audit_grid.pem_predll_grid scalar d with identical ridge term",
        "oracle": "parameters fixed at truth (linear truth: d=0; nonlinear truth: d=d_true)"
    },
    "inference_machines": {
        "laplace": "m6_pem.filter_history_nl causal Laplace filter as-is",
        "grid": "m6_audit_grid exact Bayesian filtering on z in [-6, 6], M=241 uniform grid"
    },
    "integration_machines": {
        "primary_grid_exact": "BOTH inference arms scored with exact grid rollout; the Laplace arm's "
                              "filter posterior (mean, variance) is moment-matched onto the grid at "
                              "each origin: w ∝ N(z; m, max(var,1e-6)) dz, normalized",
        "secondary_mc_reference": "Laplace/MC unscented rollout replicating the M6-3 production "
                                  "configuration; mc_draws=256, seedbase 90601, origin stride 7919"
    },
    "cells": {
        "structure": "seeds(5) x truth(linear, nonlinear) x tier(oracle, matched-PEM) x "
                     "inference(laplace, grid); PEM cells additionally x ridges(3)",
        "scored_models": "each cell scores both the NL model (d as fitted/oracle) and the LIN model "
                         "(d=0, same base params); delta = NLL(NL) - NLL(LIN)"
    },
    "endpoints": {
        "E1_primary_phantom": "linear-truth panels: delta per seed/inference/tier; phantom = delta < 0. "
                              "Verdict inference-induced if median_delta_pem_grid >= -2e-4 OR "
                              "|median phantom| shrinks by >= 80% vs laplace arm",
        "E2_power": "nonlinear-truth panels: same delta; tests whether exact inference also erases the "
                    "TRUE advantage",
        "E3_operator_error": "weighted MSE of (f_hat - f_true) under the TRUE stationary measure of z; "
                             "gauge: scalar sign aligned to positive correlation with truth; "
                             "stationary-variance standardized",
        "E4_oracle_noise_floor": "oracle tier: per-seed NLL(laplace) - NLL(grid) at correct parameters"
    },
    "gates": {
        "G0_comparability": {"rule": "laplace phantom reproduces at k=1 on linear truth: median "
                                     "delta_pem_laplace (ridge=10, grid-exact integration) over the 5 "
                                     "frozen seeds < -5e-4 nats/bin AND at least 3 of 5 seeds "
                                     "individually < -2e-4",
                              "on_failure": "audit scale incommensurate with the original phenomenon; "
                                            "terminate and report as incommensurate-scale negative"},
        "G1_machine_sanity": {"rule": "grid exact inference is not worse than laplace oracle by more "
                                      "than +1e-4 nats/bin on linear-truth oracle cells "
                                      "(E4 median <= +1e-4)",
                               "on_failure": "grid machine implementation error suspected; halt"},
        "G2_grid_density": {"rule": "M=481 substudy on seed 101 linear truth matched-PEM ridge=10: "
                                    "grid-machine delta shift vs M=241 must be < 1e-4",
                             "on_failure": "grid discretization confounds; report as machine limitation"}
    },
    "decision_rule": {
        "order": "G0 first before any other cell interpretation; G1/G2 before endpoint interpretation",
        "inference_induced": "E1 phantom vanishes under exact inference AND E2 true advantage survives",
        "model_class_intrinsic": "grid phantom persists at comparable magnitude",
        "blindness_cost": "phantom removed but true advantage also removed",
        "negative_archival": "all outcomes archived equally; scored=false; promotion=none regardless"
    },
    "execution_revisions": []
}


def main():
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("PROTOCOL_AUDIT_V2_SHA256 =", sha)


if __name__ == "__main__":
    main()
