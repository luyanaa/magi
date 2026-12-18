"""Freeze the M7 input-driven dynamics protocol v1 (M7-0 executable phase).

Pre-freeze facts used: behavior-sidecar metadata only (trial tables, wheel
timestamps, sync anchors, footers of already-pinned assets).  Zero spike
events opened.  The deterministic window-anchor retry rule below was checked
for non-vacuity on those metadata: every cohort animal has at least one
passing candidate; nothing about the rule was tuned to any neural or scoring
quantity.
"""
import hashlib
import json
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m7_v1_protocol.json"

proto = {
    "schema": "magi_hg.m7.protocol.v1",
    "frozen_at_utc": "__NOW__",
    "name": "M7 Input-driven Dynamics (input-conditioned predictive information)",
    "design_doc": "docs/MAGI_HG_M7_INPUT_DRIVEN_DESIGN.zh-CN.md",
    "scored": False,
    "promotion": "none",
    "status": "frozen_pre_execution",
    "question": (
        "After conditioning on causally available exogenous inputs U (wheel kinematics and task-event "
        "timing/state), how much predictive information about the 1 s count future remains in neural "
        "history F, and does input enter the latent transition additively or through input-dependent "
        "dynamics?  Operationally the primary endpoint is the per-animal mean NLL difference "
        "E_hist_given_U = R(I3) - R(I1), the empirical realization of I(Y_{t+h}; F_t | U_t) under the "
        "frozen arm ladder; negative values support incremental predictive information of neural "
        "history beyond inputs.  NLL differences are predictive-information estimates under frozen "
        "model classes, not model-free mutual information and not interventional causal effects; "
        "per-unit marginal scoring cannot measure cross-unit joint dependence."
    ),
    "cohort": ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"],
    "lineage": {
        "cohort_source": "results/magi_hg/m6_1_decomposition_v1_screen.json cohort; per-animal asset keys, "
                         "ETags, footer SHA-256/metadata_bytes/upper_bytes, qualified_units, AP/bpod clock "
                         "receipts carried forward bitwise from the m6_count_lds_v2 admission/custodian and "
                         "m6_1 screen ledgers; nothing is re-negotiated.",
        "not_reused": "M6-0/M6-1 [0,180)s count artifacts and fit bytes: the window is re-anchored per animal; "
                      "all count/feature artifacts are newly extracted and newly sealed.",
    },
    "window": {
        "scheme": "B trial-aligned, frozen before execution",
        "anchor_rule": (
            "t0 = intervals_0 (exact float64) of the first complete trial with intervals_0 >= 60.0 s; "
            "complete = finite in all of intervals_0/intervals_1/stimOn_times/feedback_times/choice with "
            "intervals_0 <= stimOn_times <= feedback_times <= intervals_1 and intervals_0 < intervals_1. "
            "RETRY RULE: if any admission gate below fails for the candidate window, advance deterministically "
            "to the next complete trial start in ascending session order and re-test, up to 40 candidates per "
            "animal; if none passes the animal is excluded with cause recorded (shortfall cohort rule, no "
            "post-signal replacement)."
        ),
        "shape": {
            "window_s_half_open": "[t0, t0+180)",
            "fit_span_s": "[t0, t0+110) = bins [0,2200) window-relative",
            "embargo_s_half_open": "[t0+110, t0+120)",
            "eval_span_s": "[t0+110, t0+180) = bins [2200,3600) window-relative",
            "eval_origins_window_relative_s": "range(120,168) = t0+120 .. t0+167 (48 origins)",
            "horizon_s": 1.0,
            "bin_ms": 50,
            "bins_per_s": 20,
            "n_grid_max": 200,
            "note": "bins are exact half-open 50 ms on the window-relative axis; bin b covers "
                    "[t0 + b*0.05, t0 + (b+1)*0.05) session seconds.  Origins fall on exact bin edges."
        },
        "admission_gates": {
            "clock": "bpod/AP gates inherited bitwise from m0_ibl_v1_protocol clock_gate as already "
                     "verified in the M6 chain; re-verified bitwise at screen and custodian (no re-fit)",
            "ap_anchor_coverage": "knots[0] <= t0 + 0.025 (half-bin lower slack) and t0+180 <= knots[-1] "
                                  "on the AP anchor span, same ANCHOR_SLACK_S=0.025 discipline as the M6 chain",
            "task_coverage_pass": True,
            "wheel_coverage_pass": True,
            "min_complete_trials_per_window": 20,
            "wheel_max_gap_s_max": 5.0,
            "max_projected_bytes_per_target": 67108864,
        },
    },
    "input_channels": {
        "definition_epoch": "u(t) is defined at bin-start instants s = t0 + b*0.05 for feature construction, "
                            "and at origins O for rollout; strict causality: only inputs with availability "
                            "tau < s (resp. tau < O) may enter",
        "channels": [
            {"name": "wheel_pos", "kind": "continuous_asof",
             "definition": "x(t) = wheel position of the last recorded sample with timestamp < t "
                           "(searchsorted side='left' - 1); guaranteed to exist at every bin edge inside "
                           "the window because admission requires wheel_t[0] < t0",
             "availability": "sample timestamps"},
            {"name": "wheel_disp", "kind": "derived_per_bin",
             "definition": "D(s) = x(s + 0.05) - x(s), the signed displacement across bin starting at s; "
                           "for FEATURE USE at bin b the causal quantity is D of the bin ENDING at s "
                           "(i.e. x(s) - x(s - 0.05)); fewer than one new sample inside yields the exact "
                           "recorded as-of difference (no interpolation ever)",
             "availability": "underlying samples"},
            {"name": "stim_events", "kind": "event_times",
             "definition": "stimOn_times of complete trials, availability = event timestamp",
             "availability": "event timestamps"},
            {"name": "feedback_events", "kind": "event_times",
             "definition": "feedback_times of complete trials, availability = event timestamp",
             "availability": "event timestamps"},
            {"name": "goCue_events", "kind": "event_times",
             "definition": "goCue_times of complete trials, availability = event timestamp",
             "availability": "event timestamps"},
            {"name": "trialstart_events", "kind": "event_times",
             "definition": "intervals_0 of complete trials, availability = event timestamp",
             "availability": "event timestamps"},
            {"name": "signed_contrast", "kind": "trial_property_state",
             "definition": "c_signed(t) = (contrastRight - contrastLeft) of the most recent complete trial "
                           "with stimOn_times < t AND finite contrast entries, else 0; availability = the stimOn timestamp (the identity "
                           "is a stimulus design variable of a presented trial, causal from presentation)",
             "availability": "stimOn timestamps of the bearing trial"},
        ],
        "excluded": {
            "choice": "post-response behavioral outcome; never an input (design doc section 2)",
            "response_times": "behavioral outcome timing; excluded in this phase",
            "feedbackType": "behavioral outcome value; excluded in this phase",
            "firstMovement_times": "behavioral outcome timing; excluded in this phase",
            "licks/pupil/body": "no established ingestion or clock audit in the repo; excluded from M7 entirely",
            "rewardVolume/probabilityLeft": "static task constants in this task design; carry no temporal information",
        },
    },
    "features": {
        "u_vector_i3": {
            "description": "the compact input vector u_t entering the I3/I4 transition at bin starting at s; "
                           "7 channels, all strictly causal",
            "channels": [
                "u1 wheel_speed_signed = (x(s) - x(s-0.05)) / 0.05",
                "u2 wheel_speed_abs = |u1|",
                "u3 stim_recency_inverse phi(delta_stim(s))",
                "u4 feedback_recency_inverse phi(delta_fb(s))",
                "u5 signed_contrast_state c_signed(s)",
                "u6 in_trial_indicator = 1 if delta_stim(s) < 2.0 else 0",
                "u7 trialstart_recency_inverse phi(delta_trialstart(s))",
            ],
            "recency_transform": "phi(delta) = 1/(delta + 0.5), delta = min(s - tau_last, 180.0) with "
                                 "tau_last = most recent event strictly before s, or 180.0 if none",
        },
        "glm_features_i1": {
            "description": "the encoder feature vector f(t) for arm I1; the u-vector plus cumulative "
                           "wheel-history windows and the goCue recency; 13 columns",
            "columns": [
                "u1..u7 as above",
                "f8 wheel_signed_disp_0.25s = x(s) - x(s-0.25)",
                "f9 wheel_abs_disp_0.25s",
                "f10 wheel_signed_disp_1s = x(s) - x(s-1.0)",
                "f11 wheel_abs_disp_1s",
                "f12 wheel_signed_disp_2s = x(s) - x(s-2.0)",
                "f13 phi(delta_goCue(s))",
            ],
        },
        "standardization": "for I1 only: columns z-scored with mean/std computed on fit-window bin rows "
                           "[0,2200) only; frozen parameters recorded in the fit ledger; the raw-channel "
                           "definitions are never altered",
        "rollout_rule": (
            "HORIZON INPUT CONVENTION (identical for every input-using arm, frozen): for prediction of bin "
            "starting at s >= origin O: (a) event-recency channels advance deterministically by time "
            "(their last causally known event time is fixed; delta grows as s advances); (b) the "
            "in_trial indicator recomputes deterministically from the advancing delta_stim under the same "
            "rule; (c) wheel channels, signed-contrast state, and all non-time-advancing channels are "
            "held frozen at their values at O; (d) no future event, future wheel sample, or future trial "
            "property is ever used.  Implementations must therefore be able to re-evaluate the recency "
            "channels at arbitrary s >= O from the frozen last-event times."
        ),
        "storage": "feature artifacts store per-bin channel values for fit and eval spans plus the "
                   "per-channel last-event times and frozen origin states needed for rollout evaluation "
                   "(see artifact_spec)",
    },
    "arms": {
        "I0": "homogeneous Poisson per unit, rate = fit-window counts mean / dt; constant count pmf; exact",
        "I1": "per-unit ridge-penalized Poisson GLM on the 13 glm_features; penalized deviance fit by "
              "Newton/IRLS in float64; penalty selected per unit by 5 expanding chronological folds inside "
              "the fit window over the frozen grid {0.01,0.1,1,10,100,1000}: folds are exactly "
              "(train rows [0,T), validation rows [T,T+200)) for T in {1000,1200,1400,1600,1800}; "
              "selection criterion = mean validation Poisson NLL per bin; ties broken toward the larger "
              "penalty; the fold machinery never touches eval rows; exact Poisson pmf on the count lattice",
        "I2": "Poisson count LDS k=4 without input (z' = A z + w), Laplace-EM identical to the M6 machine "
              "(m6_plds.fit_plds: 2 inits, max 50 iterations, rel_tol 1e-5, spectral cap 0.995), refit on "
              "the new in-task fit window; MC predictive count pmf, 256 draws, seed base 90601, per-origin "
              "seed 90601 + oi*7919",
        "I3": "input-driven count LDS z' = A z + B u_t + w with the frozen 7-channel u vector; extended "
              "Laplace-EM (E-step transition mean includes B u_t; M-step joint regression on [z_t; u_t] "
              "with the same ridge/floor/cap discipline); simulation recovery gate BEFORE real fits "
              "(see gates.M7_1); same filtering/prediction machine as I2 with causally legal inputs",
        "I4": "input-dependent transition z' = (A0 + sum_m u_{m,t} A_m) z_t + B u_t + w restricted to "
              "m in {wheel_speed_signed, signed_contrast} (2 pre-declared channels); no z-nonlinearities; "
              "power AND specificity simulation gates before any real-data scoring (design doc section 6)",
    },
    "endpoints": {
        "primary": {"name": "E_hist_given_U", "definition": "R(I3) - R(I1)",
                    "direction": "negative supports incremental predictive information of neural history "
                                 "beyond inputs", "phase": "M7-1"},
        "secondary": [
            {"name": "E_input", "definition": "R(I1) - R(I0)", "phase": "M7-0"},
            {"name": "E_hist", "definition": "R(I2) - R(I0)", "phase": "M7-1"},
            {"name": "E_input_given_F", "definition": "R(I3) - R(I2)", "phase": "M7-1"},
            {"name": "E_AofU", "definition": "R(I4) - R(I3)", "phase": "M7-2"},
        ],
        "telescoping": "R(I3)-R(I0) = E_input + E_hist_given_U = E_hist + E_input_given_F and "
                       "R(I4)-R(I0) = (R(I3)-R(I0)) + E_AofU must hold exactly on the same paired observations",
        "scoring_unit": "per-unit marginal negative log predictive likelihood on the non-negative integer "
                        "lattice 0..200 with tail mass merged into the final bin; rows normalized within "
                        "1e-9; animal statistic = mean over paired (origin, unit, horizon-bin); animal "
                        "is the statistical unit; exact one-sided Wilcoxon signed-rank across the cohort "
                        "with the sign-consistency share rule inherited from M6-1 (n=7 minimum p = 0.0078)",
    },
    "isolation": {
        "custodial_architecture": "identical discipline to the M6 chain: the custodian is the only stage "
                                  "touching raw IBL bytes; screen is metadata-only with event_rows_opened=0; "
                                  "fit artifacts sealed before any fit; eval artifacts sealed at emission and "
                                  "opened only at scoring after every fit artifact is written; SHA-256 of "
                                  "every artifact registered in the custodian ledger",
        "artifact_split": "fit counts bins [0,2200); eval counts bins [2200,3600) including the embargo "
                          "because causal filtering may consume embargo bins as history; input feature "
                          "artifacts split identically; rollout sidecars (last-event times) are causally "
                          "frozen quantities and ship with BOTH artifacts bitwise-identically",
        "hyperparameter_discipline": "all selection (GLM penalty, and later latent-model choices) inside "
                                     "fit-window expanding folds only; no eval contact",
    },
    "transport": {
        "cache_dir_name": "ibl-m7-v1",
        "rule": "anonymous read-only official bucket; per-candidate byte-range projection of the row "
                "groups covering [t0, t0+180); sidecars re-opened from the pinned cache with SHA/ETag "
                "verification; one transient pre-response retry inherited; no post-response fallback",
        "max_footer_bytes": 8388608,
        "max_projected_bytes_per_target": 67108864,
        "max_sort_logical_object_bytes": 536870912,
        "screen_max_http_gets": 200,
        "screen_max_total_bytes": 268435456,
        "socket_timeout_s": 22,
    },
    "leakage_protocol": {
        "causality_audit": "every channel's availability registered in input_channels; feature "
                           "construction unit-tested for strict tau < s semantics",
        "future_truncation_test": "zeroing/removing every input and neural datum after time O* must leave "
                                  "features at all bin starts <= O* and all rollout quantities at origins "
                                  "<= O* bitwise unchanged (bitwise for indices/times; exact-zero tolerance "
                                  "1e-12 for float recomputation)",
        "placebo_input_test": {
            "design": "circular time shift of input streams: the wheel stream within the causal domain "
                      "[t0-2.05, t0+180) and every trial-event time within [t0, t0+180), one shared uniform "
                      "random offset per realization (5 realizations, frozen seeds 771000+r, offset "
                      "uniform in (0,180)); events wrap modulo the span and the signed-contrast property "
                      "travels with its stim event; the complete I1 pipeline is re-run including fold "
                      "penalty reselection; E_input rescored per animal",
            "pass_criterion": "shuffled E_input >= -0.001 nats/bin (animal mean) for every realization and "
                              "every animal; a repeatable negative benefit beyond this threshold is leakage "
                              "or implementation failure: halt, no scientific reading",
        },
    },
    "acceptance_tests": {
        "A1_conservation": "per-unit bin sums of the count artifacts equal exactly the number of clipped "
                           "spike events per unit in the corresponding span",
        "A2_fit_purity": "no count of bin >= 2200 enters any fit artifact or fit-stage quantity",
        "A3_feature_causality": "constructed feature rows depend only on inputs with tau < bin start, "
                                "verified by the future-truncation test and by targeted unit tests of the "
                                "as-of searchsorted semantics",
        "A4_clock": "the bpod affine fit recomputed on the full-session trial table is bitwise equal to the "
        "carried-forward admission receipt; the AP map gate recomputed on the clipped in-task window "
        "passes all frozen thresholds with ap_checks == 2048; knot coverage of the window verified; "
        "wheel coverage and max-gap re-verified at custodian",
        "A5_pmf_normalization": "every scored predictive row sums to 1 within 1e-9 on the lattice",
        "A6_placebo": "leakage_protocol.placebo_input_test passes before E_input is reported",
    },
    "gates": {
        "M7_0_exit": "all acceptance tests pass; window admission table complete for the cohort or "
                     "shortfall declared; artifacts sealed both sides; I0/I1 reproducible; E_input "
                     "reported per animal with exact one-sided Wilcoxon as descriptive baseline",
        "M7_1_entry": "M7-0 exit passed",
        "M7_1_simulation_recovery": "synthetic PLDS+B recovery gate before real fits, thresholds frozen "
                                    "here: >=3 of k=4 latent dims recovered with subspace abs corr >= 0.8 "
                                    "and B-matrix element recovery correlation >= 0.7 on the frozen "
                                    "synthetic suite; failure terminates M7-1 without real-data scoring",
        "M7_2_entry": "M7-1 complete AND (E_hist_given_U significant under the decision rule OR "
                      "E_input_given_F directionally supported)",
        "M7_2_power_and_specificity": "input-dependent-truth recoverable and detectable (power) AND "
                                      "pure-additive truth yields E_AofU within frozen noise threshold "
                                      "(specificity); specificity failure terminates M7-2 with no "
                                      "real-data scoring, per the M6-2/M6-3 precedent",
    },
    "multiplicity": {
        "primary_endpoint_only": "E_hist_given_U is the single primary endpoint; all other endpoints are "
                                 "secondary/descriptive and never re-ordered by results",
        "nb_mirror": "optional NB observation mirror reported as sensitivity only",
        "negative_results": "negative/failed/indeterminate outcomes archived equally; no 'near-significant' rhetoric",
    },
    "execution_revisions": [],
}


def main():
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("M7_V1_PROTOCOL_SHA256 =", sha)


if __name__ == "__main__":
    main()
