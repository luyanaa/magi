"""Freeze the M6-1A protocol v2 (direct multistep amendment)."""
import hashlib
import json
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_1a_horizon_v2_protocol.json"

proto = {
    "schema": "magi_hg.m6_1a.horizon.protocol.v2",
    "frozen_at_utc": "__NOW__",
    "name": "M6-1A Predictive Information Horizon (v2: direct-multistep amendment)",
    "supersedes": "results/magi_hg/m6_1a_horizon_v1_protocol.json (v1, never scored: pilot machine development only)",
    "amendment": {
        "reason": "v1 defined H4/H5 prediction as iterated MC count-feedback rollouts of the one-step "
                  "conditional GLM.  Machine-development pilot on ONE animal (DY_016, bin50, never part "
                  "of any chain) demonstrated structural generative instability: 89% of units have "
                  "positive-sum history coefficients (median gain +1.48); simulated rates explode to "
                  "~1e8 counts/bin within 20 lags.  Iterated conditional rollout of count GLMs is not a "
                  "valid scoring machine — the failure is in the rollout machine, not the arm concept. "
                  "All v1 pilot outputs are discarded as machine-development artifacts.",
        "correction": "H4/H5 prediction changed to DIRECT MULTISTEP prediction: per prediction lag h, a "
                      "separate ridge-Poisson regression of y(t+h) on causal history features x(t) — "
                      "no rollout, no MC integration, exact Poisson scoring.  This is the standard ML "
                      "answer to iterated-rollout instability and a STRICTLY STRONGER cheap comparator "
                      "(the conservative direction for the latent-value question).",
        "consequence": "H5 no longer needs count-feedback filtering; its origin state is the plain PLDS "
                       "filter state shared with H3, and J4 = H5-H3 reads the exact increment of adding "
                       "history features to latent prediction.  Gate A3 (zero-offset filter equivalence) "
                       "is obsolete and removed; filter_history_offsets and rollout machinery are deleted.",
        "eval_contact_statement": "the only eval contact before this amendment was the single-animal "
                                  "machine-development pilot; no cohort endpoint was ever computed or "
                                  "interpreted; the amendment direction is orthogonal to the scientific "
                                  "question (it strengthens the comparators, never the latent arm)"
    },
    "question": ("After controlling for cheap local explanations (causal rate adaptation, per-unit count "
                 "history), does the shared latent state still carry independent predictive information, "
                 "and how is predictive value distributed across prediction lags and time resolutions?"),
    "lineage": {
        "panels": "bitwise reuse: fit [0,110)s + eval [110,180)s panels; 50ms artifacts/magi_hg/"
                  "{m6_count_lds_v2 (carried), m6_1_decomposition_v1 (extension)}; 250ms the sens/bin250 re-binnings. "
                  "PLDS P-arm fits bitwise reused and SHA-verified; never refit.",
        "scoring_constants": {"origins_s": "range(120,168)", "mc_seed_base": 90601, "mc_draws": 256,
                              "n_grid_max": 200, "seed_stride": 7919},
        "frozen_comparability": "1 s endpoints reuse identical origins/seeds/integration as M6-1 — "
                                "P/SL_P/H0 arm NLL must reproduce archived values bit-exactly (acceptance A1)."
    },
    "resolutions": {
        "bin50": {"bin_ms": 50, "latent_k": 4, "horizon_max_s": 2.0, "horizon_bins": 40, "history_lags": 20},
        "bin250": {"bin_ms": 250, "latent_k": 4, "horizon_max_s": 2.0, "horizon_bins": 8, "history_lags": 4}
    },
    "arms": {
        "H0_fixed_rate": "homogeneous Poisson per-unit mean fit-window rate; exact",
        "H1_causal_ewma": {
            "definition": "per-unit causal EWMA count state s_i(t) = alpha*y_i(t) + (1-alpha)*s_i(t-1) in "
                          "counts-per-bin units, initialized at fit-window mean; predicted count at lag h: "
                          "mu(t+h) = mubar + (s(t) - mubar)*(1-alpha)^h; exact Poisson pmf, no MC",
            "halflife_selection": "frozen grid {100,250,500,1000,2000} ms per unit by max one-step-ahead "
                                  "predictive Poisson log-likelihood on the FIT split only; archived"
        },
        "H2_static_latent": "SL_P arm of M6-1, recomputed bitwise-identically",
        "H3_frozen_plds": "frozen PLDS, online filtering, MC Gaussian-mixture rollout integration "
                          "(mc_draws=256, per-origin seeds 90601+oi*7919) — the only MC arm",
        "H4_direct_multistep_glm": {
            "definition": "per lag h in 1..H, per unit i: ridge-Poisson regression of y_i(t+h) on "
                          "x_i(t) = log1p of own counts at lags 1..L (L=20 at 50ms, 4 at 250ms), "
                          "intercept free, ridge penalty 1.0 on coefficients; fit rows t with t+h inside "
                          "the fit window; prediction at an origin: mu = dt*exp(a[h,i] + w[h,i] . x_origin), "
                          "x_origin built from counts strictly before the origin; exact Poisson pmf, no MC",
            "note": "no generative rollout anywhere; per-lag regressions are independent conditional models"
        },
        "H5_direct_multistep_latent_plus_history": {
            "definition": "per lag h, per unit: ridge-Poisson regression of y_i(t+h) on x_i(t) with FIXED "
                          "offset C_i . (A^h m_t) + b_i + log(dt), no intercept (frozen at PLDS b_i); m_t is "
                          "the plain PLDS filter posterior mean at time t over the fit window; A^h the exact "
                          "open-loop mean propagation.  At scoring: mu = dt*exp(C_i . (A^h m_origin) + b_i + "
                          "w[h,i] . x_origin) with m_origin the shared PLDS filter state (identical to H3)",
            "limitations": "latent VARIANCE propagation is absent (mean-only): predictions are overconfident "
                           "at long horizons relative to H3's mixture integration; declared secondary arm, "
                           "never used for primary adjudication; the same overconfidence affects H4/H1 "
                           "(exact-Poisson arms) symmetrically and is quantified by gate A2"
        }
    },
    "endpoints": {
        "primary": [
            {"id": "J1_latent_vs_ewma", "delta": "H3_minus_H1", "sign": "negative-support",
             "meaning": "independent value of shared latent state over causal rate adaptation at 1 s"},
            {"id": "J2_latent_vs_history", "delta": "H3_minus_H4", "sign": "negative-support",
             "meaning": "independent value of shared latent over per-unit direct count history at 1 s"},
            {"id": "J3_history_vs_ewma", "delta": "H4_minus_H1", "sign": "free"}
        ],
        "secondary": [
            {"id": "J4_complementarity", "delta": "H5_minus_H3", "sign": "free",
             "meaning": "increment of history features on top of the latent prediction"},
            {"id": "J5_horizon_profile", "delta": "per-lag risk differences H3-H1, H3-H4 over lags",
             "sign": "descriptive"},
            {"id": "J6_resolution", "delta": "all endpoints at 250ms", "sign": "descriptive"}
        ],
        "scoring_unit": "per-unit marginal NLL mean over origins x units x horizon bins"
    },
    "mc_discipline": {
        "paired_seeds": "H3 per-origin seeds identical to M6-1; H0/H1/H4/H5 consume no MC randomness",
        "mc_noise_floor": "H3 carries the v3 noise floor (~1.2e-5 per bin across seed bases); "
                          "exact-integration arms are noiseless — mixed-integration comparisons below "
                          "~1e-3 nats/bin must be interpreted against gate A2's measured bias, declared limitation"
    },
    "gates": {
        "A1_bitwise_reuse": "H3/H2/H0 per-origin 1s NLL reproduce archived M6-1 values bit-exactly, "
                            "all 7 animals at 50ms, verified per animal immediately after its scoring",
        "A2_simulation_attribution": {
            "design": "two synthetic truth panels per seed (3 seeds), k=4, n=20, T_fit=2200 bins at 50ms: "
                      "(a) PLDS-truth (linear latent, Poisson): H4-H3 and H1-H3 must not exceed +2e-4 median "
                      "NLL advantage — phantom-excess ceiling for cheap arms beating true latent; "
                      "(b) GLM-truth (per-unit history-driven rates, no shared latent): H3-H4 must not "
                      "exceed +2e-4 — misspecification ceiling for latent beating true history; "
                      "measured per endpoint AND per lag; failure terminates with machine-validity report",
            "note": "quantifies both directions of attribution bias of the arm ladder before interpretation"
        }
    },
    "decision_rule": {
        "primary_adjudication": "one-sided exact Wilcoxon signed-rank on per-animal mean delta at 1s/50ms; "
                                "negative-support iff p <= 0.05 AND >= 6/7 animals negative; mirror reported",
        "promotion": "no promotion regardless of outcome (scored=false)"
    },
    "cohort": ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"],
    "execution_revisions": []
}


def main():
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("PROTOCOL_V2_SHA256 =", sha)


if __name__ == "__main__":
    main()
