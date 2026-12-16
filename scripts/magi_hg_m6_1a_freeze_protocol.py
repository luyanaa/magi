"""Freeze the M6-1A predictive-information-horizon protocol."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_1a_horizon_v1_protocol.json"

proto = {
    "schema": "magi_hg.m6_1a.horizon.protocol.v1",
    "frozen_at_utc": "__NOW__",
    "name": "M6-1A Predictive Information Horizon",
    "question": ("After controlling for cheap local explanations (causal rate adaptation, per-unit count "
                 "history), does the shared latent state still carry independent predictive information, "
                 "and how is predictive value distributed across prediction lags and time resolutions? "
                 "Extends M6-1 decomposition with comparator arms and multi-horizon scoring."),
    "lineage": {
        "panels": "bitwise reuse: fit [0,110)s + eval [110,180)s half-open binning panels of the 7 cohort animals; "
                  "50ms from artifacts/magi_hg/{m6_count_lds_v2 (carried 4), m6_1_decomposition_v1 (extension 3)}; "
                  "250ms from the sensitivity re-binning artifacts/magi_hg/{m6_count_lds_v2_sens/bin250, m6_1_decomposition_v1_sens/bin250}. "
                  "PLDS P/NB fits bitwise reused and SHA-verified against results/magi_hg/m6_1_decomposition_v1_fit.json "
                  "and the sensitivity artifacts; never refit.",
        "scoring_constants": {"origins_s": "range(120,168)", "fit_end_s": 110, "embargo_end_s": 110,
                              "mc_seed_base": 90601, "mc_draws": 256, "n_grid_max": 200,
                              "seed_stride": 7919},
        "frozen_comparability": "1 s primary endpoints reuse identical origins/seeds/integration as M6-1 — "
                                "P arm NLL must reproduce archived values bit-exactly (acceptance A1)."
    },
    "resolutions": {
        "bin50": {"bin_ms": 50, "latent_k": 4, "horizons_s": [1.0, 2.0],
                  "per_lag_curve_max_s": 2.0, "history_lags": 20},
        "bin250": {"bin_ms": 250, "latent_k": 4, "horizons_s": [1.0, 2.0],
                   "per_lag_curve_max_s": 2.0, "history_lags": 4}
    },
    "arms": {
        "H0_fixed_rate": "homogeneous Poisson per-unit mean fit-window rate; archived, reused bitwise",
        "H1_causal_ewma": {
            "definition": "per-unit causal EWMA rate state s_i(t) = alpha * y_i(t) + (1-alpha) * s_i(t-1), "
                          "s initialized at the fit-window mean rate in count units; predicted rate at lag h: "
                          "mu_i(t+h) = mubar_i + (s_i(t) - mubar_i) * (1-alpha)^h, mubar = fit-window mean; "
                          "Poisson observation, exact (no MC integration)",
            "halflife_selection": "frozen grid {100, 250, 500, 1000, 2000} ms; per unit, per resolution, "
                                  "selected by maximum one-step-ahead predictive Poisson log-likelihood on "
                                  "the FIT split only; selection archived per animal; never tuned on eval",
            "origin_state": "s at origin uses counts up to and including bin (origin-1), "
                            "mirroring the PLDS state_idx = fit_bins + r0 - 1 indexing exactly"
        },
        "H2_static_latent": "SL_P arm of M6-1, archived, reused bitwise (50ms); rescored bitwise-identically for 250ms",
        "H3_frozen_plds": "P arm (frozen PLDS, online filtering, MC Gaussian-mixture integration) — "
                          "archived for 1 s horizon; extended bitwise-compatibly to 2 s horizon and per-lag curves",
        "H4_history_glm": {
            "definition": "per-unit independent Poisson GLM log mu_i(t) = a_i + sum_l w[i,l] * log1p(y_i(t-l)), "
                          "lags 1..L (L=20 at 50ms, 4 at 250ms — 1 s of causal count history in both cases); "
                          "fit per unit by ridge-Poisson regression (penalty 1.0 on coefficients, none on intercept) "
                          "on the fit split only via Newton/IRLS",
            "prediction": "MC count-feedback rollout: at each origin, history initialized from observed eval counts "
                          "up to bin origin-1; per bin and MC draw, counts drawn from the GLM rate, fed back into "
                          "the history feature vector; N_GRID_MAX-capped marginal pmf per bin; "
                          "mc_draws=256, seeds paired with PLDS scoring (mc_seed_base + oi*7919)",
            "note": "no latent state; this is the maximal cheap local-history comparator"
        },
        "H5_plds_plus_history": {
            "definition": "frozen PLDS observation model extended with per-unit count-history offsets: "
                          "eta_i(t) = C_i z(t) + b_i + sum_l w[i,l] * log1p(y_i(t-l)); "
                          "w fit AFTER freezing PLDS params by per-unit ridge-Poisson regression on the fit split "
                          "of residual rate after removing the latent contribution exp(C_i m_t), i.e. regressing "
                          "on offset log(dt) + C_i m_t; disclosed approximation, not joint MLE",
            "filtering": "the causal filter consumes the time-varying offset h_t = W x_t exactly: "
                         "observation mean uses b + h_t at each filtering step",
            "prediction": "joint latent+count MC rollout: latent propagated by (A,Q), counts drawn per unit "
                          "and fed back into history features within the same draw; mc_draws=256, seeds paired",
            "role": "complementarity endpoint only (H5-H3, H5-H4); never used for primary adjudication"
        }
    },
    "endpoints": {
        "primary": [
            {"id": "J1_latent_vs_ewma", "delta": "H3_minus_H1", "sign": "negative-support",
             "meaning": "independent value of the shared latent state over causal rate adaptation at 1 s"},
            {"id": "J2_latent_vs_glm", "delta": "H3_minus_H4", "sign": "negative-support",
             "meaning": "independent value of the shared latent state over per-unit count history at 1 s"},
            {"id": "J3_glm_vs_ewma", "delta": "H4_minus_H1", "sign": "free",
             "meaning": "relative strength of the two cheap explanations"}
        ],
        "secondary": [
            {"id": "J4_complementarity", "delta": "H5_minus_H3", "sign": "free",
             "meaning": "increment of adding unit history to PLDS; positive = latent already absorbs it"},
            {"id": "J5_history_value", "delta": "H3_minus_FH_P", "sign": "negative-support",
             "meaning": "replication of M6-1 E2 at 1 s on identical numbers (consistency check)"},
            {"id": "J6_horizon_profile", "delta": "per-lag marginal risk differences H3-H1 and H3-H4 "
             "over lags 1..40 bins (50ms) / 1..8 (250ms)", "sign": "descriptive",
             "meaning": "where in the future the latent advantage (if any) lives"},
            {"id": "J7_windowed_counts", "delta": "NLL of fixed 500 ms physical-width windowed-count "
             "distribution at 50ms vs 250ms binning (descriptive)", "sign": "descriptive"}
        ],
        "scoring_unit": "per-unit marginal NLL mean over origins x units x horizon bins (carried from v3/M6-1)"
    },
    "mc_discipline": {
        "paired_seeds": "all MC arms at one origin share seed stream base mc_seed_base + oi*7919; "
                        "exact-integration arms (H0, H1 Poisson) consume no MC randomness",
        "mc_noise_floor": "same-arm rescoring across seed bases differs by ~1.2e-5 per bin (measured in M6-3 pilot); "
                          "comparisons within MC arms carry this floor",
        "mixed_integration_warning": "exact vs MC integration arms compared only at magnitudes > 1e-3 "
                                     "unless MC noise floor is explicitly deconvolved — declared limitation"
    },
    "gates": {
        "A1_bitwise_reuse": "H3 (=P) and H2 (=SL_P) arm NLL at 1 s horizon reproduce the archived M6-1 values "
                            "bit-exactly (diff == 0.0) for all 7 animals at 50ms before any new scoring",
        "A2_simulation_attribution": {
            "design": "two synthetic panels matched to real latent scales (k=4, n=20, T=2600 fit 2200): "
                      "(a) PLDS-truth (D=0 linear latent, Poisson counts) — H4/H1 must NOT beat H3 by more "
                      "than +2e-4 median over 3 seeds (phantom-excess ceiling); "
                      "(b) GLM-truth (rates driven by own-count history only, no shared latent) — H3 must NOT "
                      "beat H4 by more than +2e-4 median (misspecification ceiling); "
                      "failure of either terminates scoring with a machine-validity report, no cohort contact "
                      "beyond acceptance",
            "note": "tests the attribution power of the arm ladder in both directions before real data"
        },
        "A3_filter_consistency": "H5 filtering with zero history weights reduces bit-exactly to the PLDS filter "
                                 "(verified on one animal before scoring)"
    },
    "decision_rule": {
        "primary_adjudication": "one-sided exact Wilcoxon signed-rank test on per-animal mean delta at 1 s/50ms; "
                                "negative-support iff p_negative <= 0.05 AND at least 6/7 animals negative; "
                                "mirror one-sided always reported; n=7 exact distribution: "
                                "W+ rank-sum thresholds p=0.0078 (W+=0), 0.0156 (1), 0.0234 (2), 0.0391 (3) — "
                                "share clause is nearly redundant (W+=3 achievable at 5/7), documented in the M6-1 erratum",
        "resolution_secondary": "250ms endpoints reported identically but do not gate promotion",
        "promotion": "no promotion regardless of outcome (scored=false); this is a measurement experiment"
    },
    "cohort": ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"],
    "execution_revisions": []
}


def main():
    import datetime
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("PROTOCOL_SHA256 =", sha)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
