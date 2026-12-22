"""Freeze the M7-Input-Forecast protocol (U0-U3 input strategy separation).

Design doc: docs/MAGI_HG_M7_INPUT_FORECAST_DESIGN.zh-CN.md
Frozen before implementation and before any strategy rolling or scoring execution.
"""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m7_forecast_protocol.json"


def sha(path):
    p = ROOT / path
    return hashlib.sha256(p.read_bytes()).hexdigest()


FROZEN_FILES = [
    "experiments/magi_hg_round/m7_input_driven.py",
    "experiments/magi_hg_round/m7_input_driven_v2.py",
    "results/magi_hg/m7_v1_protocol.json",
    "results/magi_hg/m7_v2_protocol.json",
    "results/magi_hg/m7_v1_custodian.json",
    "results/magi_hg/m7_v2_custodian.json",
    "results/magi_hg/m7_v2_fit.json",
    "results/magi_hg/m7_v2_score.json",
    "results/magi_hg/m7_v2_validation.json",
]

proto = {
    "schema": "magi_hg.m7.protocol.forecast.v1",
    "frozen_at_utc": "__NOW__",
    "name": "M7-Input-Forecast: input prediction strategy separation (U0-U3)",
    "design_doc": "docs/MAGI_HG_M7_INPUT_FORECAST_DESIGN.zh-CN.md",
    "status": "frozen_pre_execution",
    "scored": False,
    "promotion": "none",
    "question": (
        "Under the frozen v2 I1 GLM panel and frozen evaluation geometry, separate four input "
        "strategies U0 (frozen at origin), U1 (causal AR(1)+median-chain predictor), "
        "U2 (known script stimulus + predicted behavior), U3 (oracle true future as-of rows). "
        "Primary diagnostic: how much of the full neural prediction error is lost to input "
        "prediction error, F_loss = (R(U1)-R(U3))/(R(U0)-R(U3)); attribution ladder "
        "U1-U0, U2-U1, U3-U2. Descriptive only; scored=false, promotion=none."
    ),
    "cohort": ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"],
    "lineage": {
        "frozen_files_sha256": {p: sha(p) for p in FROZEN_FILES},
        "roles": {
            "v1_module": "frozen U0 rollout_rows, build_features, poisson_nll, scoring geometry (read-only import)",
            "v2_module": "frozen corrected contrast streams, seam-free placebo shift/build, fit_glm_panel (read-only import)",
            "v2_inputs": "artifacts/magi_hg/m7_v2/{subject}_{fit,eval}_inputs.npz + {subject}_i1_fit.json (SHA verified)",
            "v1_counts": "artifacts/magi_hg/m7_v1/{subject}_{fit,eval}_counts.npy (input-independent, bitwise reused; v2 has no eval_counts)",
        },
        "v1_counts_precheck": "v1 custodian SHA ledger verified before use; v2 custodian repeats the v1 count SHAs bitwise",
        "no_refit": (
            "The v2 I1 panel is fixed and reused bitwise for all real-data U0/U1/U2/U3 scores; "
            "no refit. Only the G-PLA placebo arm refits its shifted-input panel exactly as the "
            "v2 accepted placebo procedure does."
        ),
    },
    "geometry": {
        "DT": 0.05,
        "BIN_MS": 50,
        "FIT_BINS": 2200,
        "TOT_BINS": 3600,
        "HORIZON_BINS": 20,
        "ORIGIN0_BIN": 2400,
        "N_ORIGINS": 48,
        "ORIGIN_STRIDE": 20,
        "N_GRID": 200,
        "FEATURE_CAP_S": 180.0,
        "IN_TRIAL_WINDOW_S": 2.0,
        "fit_window_s_half_open": "[t0, t0+110) = bins [0,2200)",
        "embargo_s_half_open": "[t0+110, t0+120)",
        "eval_span_s_half_open": "[t0+110, t0+180) = bins [2200,3600)",
        "origin_bins": "2400 + 20*oi, oi=0..47 (relative eval row 200 + 20*oi)",
        "horizon_bins": "h=0..19 at tau_h = origin_time_s + h*DT (tau_0 = origin_time_s)",
        "scored_obs_per_animal_strategy": "48 origins x 20 horizon bins x n_units",
    },
    "channels": {
        "F_CHANNELS": [
            "wheel_speed_signed", "wheel_speed_abs", "stim_recency", "fb_recency",
            "signed_contrast", "in_trial", "trialstart_recency", "wheel_signed_025",
            "wheel_abs_025", "wheel_signed_1s", "wheel_abs_1s", "wheel_signed_2s",
            "goCue_recency",
        ],
        "wheel_cols": [0, 1, 7, 8, 9, 10, 11],
        "event_cols": [2, 3, 4, 5, 6, 12],
        "recency_keys_order": ["stimOn_times", "feedback_times", "goCue_times", "intervals_0"],
        "phi": "phi(delta)=1/(delta+0.5); delta capped at 180s; no-event delta=180s",
        "in_trial": "[stim_recency_delta < 2.0]",
        "asof_semantics": (
            "last event strictly before tau, matching frozen build_features/rollout_rows "
            "searchsorted(events, tau, side='left')-1; origin last_event_times are strictly before origin_time"
        ),
    },
    "strategies": {
        "U0": {
            "label": "frozen_input_baseline",
            "wheel": "origin frozen speed cols 0,1; wheel history cols 7-11 frozen at origin row F_eval[obin_rel]",
            "events": "origin last_event_times only; final recency/in_trial deterministic time advance; signed_contrast frozen constant",
            "implementation": "unified strategy_rollout with frozen trajectory; must equal v1 rollout_rows bitwise (G-U0)",
        },
        "U1": {
            "label": "causal_predicted_input",
            "wheel": "AR(1) decayed-speed position prediction, causal splice at origin",
            "stim": "predicted stimulus stream (median chain), new-trial contrast fixed 0.0",
            "behavior": "predicted goCue/feedback/trialstart median chain",
            "contrast_ongoing": "real origin frozen contrast carried until first predicted future stim, then 0.0",
        },
        "U2": {
            "label": "known_script_stimulus_plus_predicted_behavior",
            "wheel": "same AR(1) as U1",
            "stim": "true future stimOn times and contrast from v2 corrected stream",
            "behavior": "same median chain as U1 anchored at real stimOn: ongoing trial real stimOn if in_trial, plus every real future stimOn in horizon",
            "contrast": "real origin contrast then real future stim contrasts",
        },
        "U3": {
            "label": "oracle_true_future",
            "trajectory": "v2 archived eval_inputs F rows sliced [obin_rel:obin_rel+HORIZON_BINS] directly (all 13 channels real as-of)",
            "note": "upper-bound diagnostic only; not deployable",
        },
    },
    "predictors": {
        "U1_ar1": {
            "speed_series": "v2 fit_inputs F[:,0] (2200 50ms-bin speeds on fit window)",
            "ols": "phi = dot(v[0:2199], v[1:2200]) / dot(v[0:2199], v[0:2199]); intercept 0",
            "origin_speed": "v0 = origin frozen_wheel_speed_signed from v1 rollout_metadata",
            "position_path": (
                "x_hat(t_0)=x_asof(t_0); for h>=1: x_hat(t_h)=x_hat(t_h-1)+DT*(phi^h * v0), "
                "where t_h=origin_time+h*DT; predicted speed over [t_h-1,t_h] is v_h=phi^h v0"
            ),
            "feature_recompute": (
                "causal splice in position domain: x_q(t)=x_asof_true(t) for t<=origin_time, "
                "x_hat(t) for t>origin_time; speed at tau_h=(x_q(tau_h)-x_q(tau_h-DT))/DT; "
                "signed/abs displacement widths 0.25,1.0,2.0 = x_q(tau_h)-x_q(tau_h-w) and |.|"
            ),
            "h0": "at tau_0=origin_time all query endpoints <=origin -> real past positions (true origin row wheel values)",
        },
        "U1_event_chain": {
            "fit_window_medians": (
                "m_sg=median(goCueOn - stimOn), m_gf=median(feedback - goCue), "
                "m_ts=median(stimOn - intervals_0), m_ft=median(next valid trial intervals_0 - feedback); "
                "all medians np.median over valid complete trials sorted stable by intervals_0 with "
                "both pair endpoints inside [t0, t0+110); m_ft pairs consecutive valid complete trials"
            ),
            "ongoing_criterion": "origin_time - origin last stimOn (if finite) < 2.0s (frozen in_trial definition)",
            "ongoing_completion": (
                "if ongoing: anchor=origin last real stimOn; predict go=anchor+m_sg, "
                "fb=go+m_gf, ts=fb+m_ft; if not ongoing: anchor=origin last real intervals_0"
            ),
            "new_trial_cycles": (
                "repeat up to 3 predicted trials: stim=anchor+m_ts, go=stim+m_sg, fb=go+m_gf, "
                "ts_next=fb+m_ft, anchor=ts_next; all predicted new stimuli carry contrast 0.0; "
                "predicted event streams keep only events with time > origin_time (events <= origin "
                "do not enter future streams, but the chain still propagates deterministically)"
            ),
            "max_predicted_trials": 3,
        },
        "U2_event_chain": {
            "stimulus_stream": "real stimOn times with contrast in [origin_time, origin_time+HORIZON_BINS*DT); origin frozen contrast covers last real stim < origin_time",
            "behavior_anchors": (
                "if origin in_trial: real last stimOn anchor; plus every real future stimOn in horizon; "
                "for each anchor s predict go=s+m_sg, fb=go+m_gf, ts=fb+m_ft using same fit-window medians; "
                "keep only predicted behavior events with time > origin_time; no predicted new stimuli"
            ),
            "wheel": "same AR(1) trajectory as U1",
        },
        "U3": "direct archived true-as-of rows; no predictor statistics",
        "U0": "no predictor; frozen baseline",
    },
    "statistics": {
        "R_s": "mean per-bin NLL(I1) under strategy s rollout, paired (origin,unit,horizon-bin), standardize with v2 panel mean/std, exact frozen poisson_nll",
        "R_I0": "mean per-bin NLL under I0 per-unit fit-window mean count rate (panel i0_mean_counts_per_bin)",
        "E_input_s": "R(s) - R(I0)",
        "endpoints": {
            "B_oracle": "E_input(U3)",
            "B_causal": "E_input(U1)",
            "F_loss": "(R(U1)-R(U3)) / (R(U0)-R(U3))",
            "ladder": {
                "causal_forecast_gain": "R(U1)-R(U0) = E_input(U1)-E_input(U0)",
                "known_script_stimulus_value": "R(U2)-R(U1) = E_input(U2)-E_input(U1)",
                "behavior_realization_value": "R(U3)-R(U2) = E_input(U3)-E_input(U2)",
            },
            "sign": "lower NLL is better; negative R(s)-R(I0) supports input predictive value; negative R(a)-R(b) favors strategy a",
        },
        "F_loss_rules": {
            "denominator_abs_min": 1e-6,
            "near_zero": "if abs(R(U0)-R(U3)) < 1e-6 nats/bin: per-animal status=undefined_near_zero_denominator, F_loss=null; excluded from cohort summary, no imputation",
            "aggregation": "per-animal F_loss always reported; cohort summary over defined animals only with n_defined and excluded subjects named",
        },
        "wilcoxon": {
            "n": 7,
            "pairs": [["U1", "U0"], ["U3", "U0"], ["U2", "U1"], ["U3", "U2"]],
            "test": "scipy.stats.wilcoxon paired exact: two-sided and one-sided less/greater on diffs R(first)-R(second)",
        },
    },
    "placebo": {
        "seeds": [771000, 771001, 771002, 771003, 771004],
        "shift_rule": "for each seed: rng=np.random.default_rng(seed); shift_bins=int(rng.integers(400,3200)); shift=shift_bins*DT (20<=shift<160 s, integer bins); same v2 draws",
        "construction": (
            "v2.circular_shift_events + v2.build_placebo_features on full 3600-bin true F (fit+eval) "
            "with shared circular shift; refit I1 panel on Fp[:FIT_BINS] with v1 fit_counts; "
            "construct U3-oracle rollout as Fp[FIT_BINS:] horizon row slices; score with that placebo panel "
            "and v1 eval_counts; E_input_placebo = R_placebo(U3)-R_placebo(I0)"
        ),
        "threshold": -0.001,
        "gate": "all 5 seeds x 7 animals (35 implementations) E_input_placebo >= -0.001",
        "rationale": "oracle arm is the only arm reading true future; if its shifted-input placebo yields no gain, the rolling/scoring machine is not harvesting spurious input-count correlation; U1/U2 are causally restricted",
    },
    "gates": {
        "G-U0": {
            "criterion": "7 animals x 48 origins x 20 bins x 13 channels max abs diff(strategy_rollout U0, v1 rollout_rows) == 0.0",
            "termination": "fail -> stop and fix before real scoring",
        },
        "G-C": {
            "criterion": (
                "code audit + numerical unit tests over all 7 animals x 48 origins: "
                "(a) U1 trajectories bitwise unchanged after truncating all future real arrays or shuffling all future real inputs; "
                "(b) U2 trajectories bitwise unchanged after truncating/shuffling all future real behavior (goCue/feedback/trialstart) "
                "and wheel arrays while holding the design-authorized real future stimulus script (stimOn times/contrast, design 2.2) fixed. "
                "Spec conflict noted: design 5's literal U1/U2 invariance under shuffling all future real inputs conflicts with design 2.2's "
                "U2 reading of true future stimOn/contrast; resolution follows design 2.2 for the U2 strategy definition and tests U2's "
                "predicted behavior channels for full independence from future behavior/wheel arrays."
            ),
            "termination": "fail -> stop and fix before real scoring",
        },
        "G-A7r": {
            "criterion": "v1 counts SHA verified against v1 custodian; v2 eval_inputs/fit_inputs/eval_counts/fit_counts/i1_fit SHA verified against v2 custodian + v2 fit ledger; live v2 reconstruction matches archived F bitwise",
            "termination": "fail -> stop",
        },
        "G-PLA": {
            "criterion": "5/5 placebo seeds x 7 animals E_input_placebo(U3) >= -0.001",
            "termination": "fail -> oracle arm untrusted, stop full chain, archive negative",
        },
        "G-SIM": {
            "criterion": "directionality, NOT gating: simulated counts from median-unit GLM truth; U3 better than U0; noise degradation monotone",
            "termination": "none (report only)",
        },
    },
    "simulation": {
        "gating": False,
        "animal_source": "CSH_ZAD_025",
        "truth_parameter_rule": (
            "median-count unit of CSH_ZAD_025 v2 fit panel: stable argsort of total fit-window counts, "
            "median sorted rank len(n_units)//2=41 of 83 (corresponding unit id 33, count 161); its "
            "14-element beta used as true GLM coefficients, replicated across n_units=83 synthetic units "
            "(elementwise median beta across all units is near-zero and would make 'input genuinely "
            "informative' vacuous)"
        ),
        "truth_generation": (
            "F_full=concat(v2 fit_inputs F (2200), v2 eval_inputs F (1400)) shape (3600,13); "
            "Z=(F_full-mu)/sd with CSH panel standardization; mu=glm_rates(Z,beta_median_unit); "
            "counts_full~Poisson(mu), rng=np.random.default_rng(20261217), shape (3600,83); "
            "synthetic eval_counts=counts_full[2200:], synthetic i0_mean=counts_full[:2200].mean(0), "
            "synthetic units beta=beta_median_unit"
        ),
        "checks": {
            "u3_vs_u0": "R(U3) < R(U0) and E_input(U3) < E_input(U0)",
            "noise_grid_sigma_std": [0.0, 0.5, 1.0, 2.0],
            "noise_rule": "add sigma * sd_z * N(0,1) to CSH oracle eval rows (1400,13) with rng default_rng(20261218+level_index); score oracle slices; R(sigma) nondecreasing",
            "gating": False,
        },
    },
    "edge_case_rules": {
        "asof_strict": "recency/contrast last event strictly before tau (matching frozen build_features/rollout_rows); design's '<=' wording resolved to strict frozen semantics",
        "U0_exact": "U0 special case freezes wheel speed/history and contrast from origin row and advances only recency/in_trial from origin last_event_times; design parenthetical that linear position extrapolation makes multi-width displacements constant is mathematically imprecise, so frozen v2 channel-freeze semantics is implemented as required by the bitwise G-U0 gate",
        "predicted_event_filter": "predicted U1 events with time <= origin_time are dropped from future streams but the chain anchor still propagates; U2 real future stimuli enter starting at origin_time",
        "fit_window_stats_strict": "all predictor statistics use only fit-window data [t0,t0+110); no eval-span leakage",
        "fit_window_medians_pairs": "complete trials sorted stable by intervals_0; both endpoints of each interval pair in [t0,t0+110); m_ft pairs consecutive valid complete trials",
        "no_spec_tuning": "no specification change after results; all discrepancies and edge-case resolutions documented in report appendix",
    },
    "outputs": {
        "protocol": "results/magi_hg/m7_forecast_protocol.json",
        "runner": "experiments/magi_hg_round/m7_input_forecast.py",
        "artifacts": "artifacts/magi_hg/m7_forecast/",
        "score": "results/magi_hg/m7_forecast_score.json",
        "validation": "results/magi_hg/m7_forecast_validation.json",
        "report": "docs/MAGI_HG_M7_INPUT_FORECAST_RESULTS.zh-CN.md",
    },
}


def main():
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha256 = hashlib.sha256(blob.encode()).hexdigest()
    OUT.write_text(blob)
    print("M7_FORECAST_PROTOCOL_SHA256 =", sha256)


if __name__ == "__main__":
    main()
