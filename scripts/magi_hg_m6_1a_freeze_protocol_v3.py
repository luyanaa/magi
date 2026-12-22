"""Freeze the M6-1A protocol v3 (audit revision: corrected H5N + A2 signs).

Frozen BEFORE any v3 fit/score/gate execution.  The runner and gate module
pin the resulting SHA-256 and refuse to execute against any other bytes.
"""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_1a_horizon_v3_protocol.json"

proto = {
    "schema": "magi_hg.m6_1a.horizon.protocol.v3",
    "frozen_at_utc": "__NOW__",
    "name": "M6-1A Predictive Information Horizon (v3: audit revision)",
    "supersedes": [
        "results/magi_hg/m6_1a_horizon_v1_protocol.json (never scored)",
        "results/magi_hg/m6_1a_horizon_v2_protocol.json (v2 chain archived; all v2 real-data results demoted to exploratory)",
    ],
    "audit_revision": {
        "defect_1_J4_sign": (
            "v2 report treated J4 = R(H5)-R(H3) > 0 as 'history provides incremental predictive "
            "information beyond latent'.  Risks are NLL (lower is better), so R(H5)-R(H3) > 0 means "
            "adding history made prediction WORSE.  v2 measured 50ms +0.0209 (7/7 worse), 250ms +0.1246 "
            "(7/7 worse).  The positive-history-increment claim is WITHDRAWN.  Additionally v2 H5 was an "
            "exact mean-only Poisson predictor while H3 integrates latent uncertainty by MC, so H5 vs H3 "
            "was not a strict nesting; v3 replaces H5 by the nested H5N observation law below."
        ),
        "defect_2_H5_training_alignment": (
            "v2 fit_h5_direct used rows t=0..T-h-1 with target y[t+h] and latent offset A^h m_t where "
            "m_t = filter posterior having already consumed y[t] (the h=0 target itself is inside the "
            "predictor information set); v2 scoring used m_{origin-1} with A^h (one propagation step short "
            "of H3's A^{h+1}).  v3 H5N trains by propagating h+1 steps from the pre-origin posterior m_{t-1} "
            "(process noise Q accumulated at every step) and scores with A^{b+1} m_{origin-1}, matching H3 "
            "exactly; first rows t < lags are excluded (full causal L-lag history window; no zero-padded "
            "feature rows and no prior-initialized latent rows)."
        ),
        "defect_3_A2_sign_inversion": (
            "v2 gate A2 evaluated cheap-arm advantage = -(H3 - cheap) <= ceiling, i.e. it PASSED when "
            "cheap arms BEAT H3, inverting the intended attribution direction.  Corrected interpretation "
            "of the archived cells: PLDS-truth H3-H1=-0.00494 and H3-H4=-0.00456 (H3 better -> PASS); "
            "GLM-truth H3-H4=-0.02281 (misspecified latent beats true history by 0.023 nats/bin -> FAIL). "
            "Overall A2 still FAILS, for the opposite and scientifically real reason: PLDS shows predictive "
            "advantage even on GLM truth with no shared latent (phantom/misspecification evidence).")
    },
    "arms": {
        "H0_fixed_rate": "homogeneous Poisson per-unit mean fit-window rate; exact",
        "H1_causal_ewma": {
            "definition": "per-unit causal EWMA count state s_i(t) = alpha*y_i(t) + (1-alpha)*s_i(t-1) in "
                          "counts-per-bin units, initialized at fit-window mean; predicted count at lag h: "
                          "mu(t+h) = mubar + (s(t) - mubar)*(1-alpha)^(h+1); exact Poisson pmf, no MC",
            "halflife_selection": "frozen grid {100,250,500,1000,2000} ms per unit by max one-step-ahead "
                                  "predictive Poisson log-likelihood on the FIT split only; archived"
        },
        "H2_static_latent": "SL_P arm of M6-1, recomputed bitwise-identically",
        "H3_frozen_plds": "frozen PLDS, online filtering, MC Gaussian-mixture rollout integration "
                          "(mc_draws=256, per-origin seeds 90601+oi*7919); bin b uses A^{b+1} m_{origin-1} "
                          "with covariance propagated b+1 steps accumulating Q",
        "H4_direct_multistep_glm": {
            "definition": "per lag h in 0..H-1, per unit i: ridge-Poisson regression of y_i(t+h) on "
                          "x_i(t) = log1p of own counts at lags 1..L (L=20 at 50ms, 4 at 250ms), intercept "
                          "free, ridge penalty 1.0 on coefficients; fit rows t with t+h inside the fit "
                          "window; prediction at an origin: mu = dt*exp(a[h,i] + w[h,i] . x_origin), "
                          "x_origin built from counts strictly before the origin; exact Poisson pmf, no MC",
            "note": "UNCHANGED from v2 (bit-comparable with v2 H4); no generative rollout anywhere"
        },
        "H5N_nested_latent_plus_history": {
            "observation_law": "N_{i,t+h} | z_{t+h} ~ Poisson(dt * exp(c_i . z_{t+h} + b_i + beta_{i,h} . x_t))",
            "nesting": "at beta=0 this predictive probability law reduces EXACTLY to H3's: same frozen "
                       "PLDS params, same online filter posterior m_{origin-1}, same (A,Q) propagation "
                       "b+1 steps with Q accumulated, same MC Gaussian mixture with same draws/seeds. "
                       "Machine-checked B0: beta forced to 0 -> H5N pmf bitwise equals H3 pmf.",
            "fitting": "beta_{i,h} by ridge-Poisson regression (penalty 1.0, no intercept) on the exact "
                       "expected-complete-data log-likelihood under the Gaussian predictive latent law: "
                       "offset_{r,i} = C_i . zhat_r + 0.5 C_i' Sigma_r C_i + b_i + log(dt), where "
                       "(zhat_r, Sigma_r) are the h+1-step open-loop predictive moments propagated from "
                       "the pre-origin filter posterior m_{t-1} (Q accumulated every step). Fit rows: "
                       "origins t >= lags with target t+h < T_fit (full L-lag history window; excludes "
                       "zero-padded early rows and prior-initialized latent states).",
            "scoring": "MC latent mixture exactly mirroring m6_plds.predictive_count_pmf propagation and "
                       "draw construction; each draw linear predictor shifted by beta_{i,h} . x_origin "
                       "(x_origin built from counts strictly before the origin); per-origin seed stream "
                       "identical to H3 (common random numbers -> tight pairing).",
            "legacy_H5": "DROPPED from v3 scoring to avoid confusion (v2 H5 was misaligned mean-only "
                         "exact-Poisson arm); v2 archived outputs stay untouched as exploratory."
        }
    },
    "endpoints": {
        "primary": [
            {"id": "J1_H3_minus_H1", "delta": "H3_minus_H1", "sign": "negative-support",
             "meaning": "R(H3)-R(H1); negative = PLDS latent has lower NLL (better) than causal EWMA at 1s"},
            {"id": "J2_H3_minus_H4", "delta": "H3_minus_H4", "sign": "negative-support",
             "meaning": "R(H3)-R(H4); negative = PLDS latent has lower NLL than per-unit direct count history at 1s"},
            {"id": "J3_H4_minus_H1", "delta": "H4_minus_H1", "sign": "free"}
        ],
        "secondary": [
            {"id": "J4N_H5N_minus_H3", "delta": "H5N_minus_H3", "sign": "free",
             "meaning": "R(H5N)-R(H3); negative = adding history features on top of the latent "
                        "predictive distribution IMPROVES NLL (history carries incremental information "
                        "beyond latent); positive = adding history WORSENS NLL (no incremental value / "
                        "overfit); = 0 at nested beta=0."},
            {"id": "J5N_H5N_minus_H4", "delta": "H5N_minus_H4", "sign": "descriptive"},
            {"id": "J6_per_lag", "delta": "per-lag marginal risk differences H3-H1, H3-H4, H5N-H3 over lags",
             "sign": "descriptive"},
            {"id": "J7_resolution", "delta": "all endpoints at bin250", "sign": "descriptive"}
        ],
        "scoring_unit": "per-unit marginal NLL mean over origins x units x horizon bins; 1s primary, 2s reported"
    },
    "lineage": {
        "panels": "bitwise reuse: fit [0,110)s + eval [110,180)s panels; 50ms artifacts/magi_hg/"
                  "{m6_count_lds_v2 (carried), m6_1_decomposition_v1 (extension)}; 250ms the sens/bin250 "
                  "re-binnings; artifacts provided under artifacts/magi_hg/m6_1a_v3/ and "
                  "results/magi_hg/m6_1a_horizon_v3_*.json",
        "PLDS_fits": "frozen P-arm fits bitwise reused and SHA-verified; never refit; identical to v2",
        "scoring_constants": {"origins_s": "range(120,168)", "mc_seed_base": 90601, "mc_draws": 256,
                              "n_grid_max": 200, "seed_stride": 7919},
        "frozen_comparability": "1s endpoints reuse identical origins/seeds/integration as M6-1 — "
                                "P/SL_P/H0 arm NLL must reproduce archived values bit-exactly (acceptance A1)."
    },
    "resolutions": {
        "bin50": {"bin_ms": 50, "latent_k": 4, "horizon_max_s": 2.0, "horizon_bins": 40, "history_lags": 20},
        "bin250": {"bin_ms": 250, "latent_k": 4, "horizon_max_s": 2.0, "horizon_bins": 8, "history_lags": 4}
    },
    "gates": {
        "A1_bitwise_reuse": "H3/H2/H0 per-origin 1s NLL reproduce archived M6-1 decomposition_v1 values "
                            "bit-exactly (max abs diff == 0.0), all 7 animals at 50ms.",
        "B0_beta0_bitwise_reduction": "with beta forced to zero, H5N predictive pmf is bitwise equal to "
                                      "H3's m6_plds.predictive_count_pmf for the same origin state, seed "
                                      "and MC draws; verified on one panel (CSH_ZAD_025 bin50) and "
                                      "archived in results/magi_hg/m6_1a_horizon_v3_acceptance.json.",
        "A2_simulation_attribution": {
            "design": "two synthetic truth panels per seed (3 seeds 101/202/303), k=4, n=20, "
                      "T_fit=2200 bins at 50ms; identical simulation seeds/truths as v2 (re-run fresh "
                      "under v3 machinery, cross-checked against re-aggregation of the six archived v2 "
                      "cells).  Risks are NLL (lower is better); ceiling = 2e-4 nats/bin noise tolerance.",
            "plds_truth_criterion": "PASS iff median over seeds of (H3-H1) <= +CEILING AND median over "
                                    "seeds of (H3-H4) <= +CEILING.  In words: on PLDS truth (shared "
                                    "latent is true), the true-family latent arm H3 must NOT be WORSE "
                                    "than either cheap arm H1/H4 beyond the tolerance (negative diff = "
                                    "H3 better; small positive diff up to +ceiling tolerated as noise).",
            "glm_truth_criterion": "PASS iff median over seeds of (H3-H4) >= -CEILING.  In words: on GLM "
                                   "truth (no shared latent; H4 is correctly specified), the "
                                   "misspecified latent arm H3 must NOT BEAT the true history arm H4 "
                                   "beyond the tolerance (negative diff = H3 better; failing means "
                                   "H3-H4 < -2e-4, i.e. phantom latent advantage).",
            "overall": "gate_pass = plds_pass AND glm_pass; archived honestly whether pass or FAIL; "
                       "no criterion is forced or re-signed after execution."
        }
    },
    "mc_discipline": {
        "paired_seeds": "H3 and H5N share the per-origin seed stream base 90601+oi*7919 and identical "
                        "MC draw construction -> common random numbers, paired differences; "
                        "H0/H1/H4 consume no MC randomness.",
        "mc_noise_floor": "H3 carries the v3 noise floor (~1.2e-5 per bin across seed bases); "
                          "H5N is paired to H3 by common random numbers so its difference cancels most "
                          "MC noise; exact-integration arms are noiseless."
    },
    "decision_rule": {
        "primary_adjudication": "one-sided exact Wilcoxon signed-rank on per-animal mean delta at 1s/50ms "
                                "(per_unit marginal NLL); negative-support iff p_negative <= 0.05 AND "
                                ">= 6/7 animals negative; mirror reported; negative results archived equally",
        "promotion": "no promotion regardless of outcome (scored=false)"
    },
    "cohort": ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"],
    "outputs": {
        "runner": "experiments/magi_hg_round/m6_1a_horizon_v3.py",
        "machinery": "experiments/magi_hg_round/m6_1a_machinery_v3.py",
        "gate_a2": "experiments/magi_hg_round/m6_1a_gate_a2_v3.py",
        "artifacts_dir": "artifacts/magi_hg/m6_1a_v3",
        "results": [
            "results/magi_hg/m6_1a_horizon_v3_acceptance.json",
            "results/magi_hg/m6_1a_horizon_v3_fit_bin50.json",
            "results/magi_hg/m6_1a_horizon_v3_fit_bin250.json",
            "results/magi_hg/m6_1a_horizon_v3_gates.json",
            "results/magi_hg/m6_1a_horizon_v3_analysis.json",
            "results/magi_hg/m6_1a_horizon_v3_gate_a2.json"
        ],
        "report": "docs/MAGI_HG_M6_1A_AUDIT_REVISION.zh-CN.md"
    },
    "execution_revisions": []
}


def main():
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("PROTOCOL_V3_SHA256 =", sha)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
