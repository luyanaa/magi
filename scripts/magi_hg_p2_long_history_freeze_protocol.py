"""Freeze P2-Long-History protocol before execution.

New sibling experiment; no frozen archive modified.  Writes
results/magi_hg/p2_long_history_protocol.json and prints its SHA-256.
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
    "results/magi_hg/wave1_protocol.json": sha("results/magi_hg/wave1_protocol.json"),
}
for animal in ANIMALS:
    rel_p2 = f"results/magi_hg/p2_cosmoothing_real_cells/{animal}_bin250_cell.json"
    rel_w1 = f"results/magi_hg/wave1_cross_history_cells/{animal}_cross_history_cell.json"
    refs[rel_p2] = sha(rel_p2)
    refs[rel_w1] = sha(rel_w1)

proto = {
    "schema": "magi_hg.p2_long_history.protocol.v1",
    "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "design_doc": "docs/MAGI_HG_P2_LONG_HISTORY_DESIGN.zh-CN.md",
    "design_doc_sha256": sha("docs/MAGI_HG_P2_LONG_HISTORY_DESIGN.zh-CN.md"),
    "question": (
        "Can the C3 masked-PLDS advantage on the frozen 7-animal bin250 P2 "
        "co-smoothing surface be explained by longer/multiscale univariate "
        "self-history or by a deterministic recursive low-rank factor "
        "baseline, or does C3 retain a predictive margin against the entire "
        "pre-frozen baseline family envelope?"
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
        "h1s_bins": 4,
        "h2s_bins": 8,
        "n_origins": 48,
        "origins_r0_abs": "480,484,...,668 (same as archived P2 bin250 cells)",
        "heldout_n": 12,
        "heldout_seed": 4242,
        "n_grid": 200,
        "mc_draws": 256,
        "mc_seed_base": 90601,
        "mc_seed_stride": 7919,
        "mc_note": "reference C3 archived risks only; all new arms are deterministic exact/ridge NLL",
    },
    "animals": ANIMALS,
    "arms": {
        "L1_EWMA_long": {
            "family": "multiscale_univariate_history",
            "half_life_grid_ms": [100.0, 250.0, 500.0, 1000.0, 2000.0,
                                 4000.0, 8000.0, 16000.0, 32000.0],
            "legacy_grid_ms": [100.0, 250.0, 500.0, 1000.0, 2000.0],
            "selection": (
                "per-unit one-step predictive log-likelihood on fit window "
                "440 bins, same formula/tie rule as mach.ewma_select_halflife; "
                "mubar=Yfit.mean(axis=0); alpha=1-0.5**(1/hl_bins), "
                "hl_bins=(hl_ms/1000)/dt; strict > update over ascending grid"
            ),
            "scoring": (
                "hist_full causal EWMA states mach.ewma_states(hist_full, "
                "alpha, mubar); origin r0 uses S[r0-1]; exact capped Poisson "
                "NLL via frozen p2._ewma_predict_nll_safe, N_GRID=200"
            ),
        },
        "L2_H4L16": {
            "family": "multiscale_univariate_history",
            "lags": 16,
            "ridge": 1.0,
            "definition": (
                "per-heldout-unit direct multistep Poisson ridge on own lag "
                "log1p features lags=16 bins (4 s), target t+h, fit rows "
                "t=0..T-h-1 with zero padding exactly as frozen H4/C2; "
                "offset=log dt; fit_intercept=True; score via frozen "
                "mach.direct_multistep_nll on Xown_16[r0]"
            ),
        },
        "L3_H4L32": {
            "family": "multiscale_univariate_history",
            "lags": 32,
            "ridge": 1.0,
            "definition": "same as L2_H4L16 with lags=32 bins (8 s)",
        },
        "L4_MSGLM": {
            "family": "multiscale_univariate_history",
            "lags": 4,
            "ewma_halflives_s": [0.5, 2.0, 8.0, 32.0],
            "feature_dim": 8,
            "features": (
                "[Xown_4(panel)[t,j,:] | log((S_h(t-1,j)+0.5)/(mubar_j+0.5)) "
                "for h in (0.5,2,8,32)s]; S_h causal EWMA with fixed halflife "
                "h, initial state mubar; origin t=0 uses S_h(-1)=mubar => "
                "anomaly 0"
            ),
            "ridge": 1.0,
            "definition": (
                "per-heldout-unit direct multistep Poisson ridge on 8 features; "
                "fit features computed on Yfit only; fit rows t=0..T-h-1, "
                "offset=log dt, fit_intercept=True; score with hist_full "
                "features at origin r0 and frozen mach.direct_multistep_nll"
            ),
        },
        "R1_RLF_AR1": {
            "family": "recursive_low_rank_factor",
            "rank": 4,
            "var_lags": 1,
            "var_ridge": 1e-6,
            "decoder_ridge_grid": [1.0, 10.0, 100.0],
            "min_origin": 1,
            "definition": (
                "fit-window rank-4 PCA on centered log1p counts "
                "(wave1.fit_pca_basis); exact LOO factor series for heldout j "
                "(wave1.loo_remove); Gaussian VAR(1) with unpenalized "
                "intercept and ridge=1e-6 on fit-window LOO factors, rows "
                "target s=1..T-1; deterministic recursion h+1 steps from "
                "F_{t-1} to forecast F_{t+h}; decoder features "
                "[Xown_4[t,j] | Fhat_{t+h}], direct multistep Poisson ridge, "
                "inner-CV ridge selection over (1,10,100) with halves split "
                "contiguously (same as Wave1 C5/C6), fit rows t=1..T-h-1, "
                "offset=log dt; score on hist_full using LOO factors"
            ),
        },
        "R2_RLF_AR4": {
            "family": "recursive_low_rank_factor",
            "rank": 4,
            "var_lags": 4,
            "var_ridge": 1e-6,
            "decoder_ridge_grid": [1.0, 10.0, 100.0],
            "min_origin": 4,
            "definition": (
                "same as R1_RLF_AR1 with VAR(4) on LOO factors, fit rows "
                "target s=4..T-1; recursion h+1 steps from "
                "[F_{t-1},F_{t-2},F_{t-3},F_{t-4}]; decoder fit rows "
                "t=4..T-h-1"
            ),
            "disclosure": (
                "PCA basis is estimated on fit-window counts of all units "
                "(same discipline as Wave1 C5/C6); LOO removes heldout linear "
                "factor contribution; deterministic mean recursion without "
                "process-noise uncertainty or MC predictive pmf"
            ),
        },
    },
    "arm_order": ["L1_EWMA_long", "L2_H4L16", "L3_H4L32", "L4_MSGLM",
                  "R1_RLF_AR1", "R2_RLF_AR4"],
    "reference_arms": ["C0", "C1", "C2", "C3", "C4", "C5", "C6"],
    "reference_field_map": {
        "p2": "results/magi_hg/p2_cosmoothing_real_cells/{animal}_bin250_cell.json: arms.{C0..C4}.risk_1s_per_heldout_unit / risk_2s_per_heldout_unit",
        "wave1": "results/magi_hg/wave1_cross_history_cells/{animal}_cross_history_cell.json: readout.risk1_C5_per_unit, readout.risk1_C6_per_unit, readout.risk1_C3_ref_per_unit",
        "primary_ref": "C3 risk_1s_per_heldout_unit from p2 bin250 cell; crosschecked bitwise with wave1 risk1_C3_ref_per_unit",
    },
    "endpoints": {
        "risk1": "per heldout unit mean predictive NLL over 48 origins and first 4 horizon bins (nats/bin)",
        "risk2": "per heldout unit mean predictive NLL over 48 origins and 8 horizon bins (nats/bin)",
        "E_arm": "per animal mean over 12 heldout units of (risk1_arm(u) - risk1_C3(u)); positive = arm worse than C3, negative = arm better",
        "E_env": "per animal mean over 12 heldout units of (min over 6 pre-frozen new arms risk1_A(u) - risk1_C3(u)); oracle per-unit envelope diagnostic, not deployable",
        "secondary": {
            "E_arm_vs_C2": "mean_u(risk1_arm - risk1_C2)",
            "E_arm_vs_C1": "mean_u(risk1_arm - risk1_C1)",
            "E_arm_vs_C5": "mean_u(risk1_arm - risk1_C5)",
            "E_arm_vs_C6": "mean_u(risk1_arm - risk1_C6)",
            "E_arm_vs_C3_2s": "mean_u(risk2_arm - risk2_C3)",
            "E_env_vs_C3_2s": "mean_u(min_A risk2_A(u) - risk2_C3(u))",
        },
        "cohort_stats": "median, mean, n_positive (E>0), n_negative (E<0), min, max, exact one-sided Wilcoxon signed-rank p (greater) over 7 animals",
        "ceiling_nats_bin": 0.0002,
        "primary_branch_rules": {
            "latent_survives_long_history": "median_a E_env(a) >= +2e-4 AND >=5/7 animals E_env(a)>0",
            "long_history_family_outperforms_c3": "median_a E_env(a) <= -2e-4 AND >=5/7 animals E_env(a)<0",
            "mixed_or_inconclusive": "otherwise",
            "note": "descriptive research readout only; scored=false, promotion=none",
        },
        "arm_descriptive_labels": {
            "outperforms_c3": "cohort median E_arm <= -2e-4 AND >=5/7 animals E_arm<0",
            "closes_c3_gap": "cohort median E_arm <= +2e-4",
            "c3_better_by_margin": "cohort median E_arm >= +2e-4 AND >=5/7 animals E_arm>0",
            "mixed": "otherwise",
        },
    },
    "gates": {
        "G-PROTO": "protocol SHA recomputed at every cell/aggregate/validate; schema/animals/geometry/scored=false/promotion=none/execution_revisions=[] verified",
        "G-DATA": "p2.load_real_assets internal SHA verification; all reference_artifacts SHAs rechecked; p2/wave1 cell heldout and origins bitwise equal",
        "G-REF": "reference C0..C6 risk arrays shape 12/finite; p2 C3 risk1 equals wave1 risk1_C3_ref_per_unit with max abs diff 0.0",
        "G-REPRO": "L1 legacy-grid selection and scoring reproduce archived P2 C1 alpha/halflife/risk1 (max abs diff <=1e-12); lags=4 H4 re-fit/scoring reproduces archived P2 C2 risk1 (max abs diff <=1e-12)",
        "G-FIN": "all 6 new-arm NLL and fitted coefficients finite; Newton non-convergence counts recorded",
        "G-CAUSAL": "for each new arm at sampled origins indices [0,24,47], replacing counts at/after r0 by (y*5+13)%997 leaves NLL against original targets bitwise invariant (max abs diff == 0.0)",
    },
    "reference_artifacts": refs,
    "outputs": {
        "cell_pattern": "results/magi_hg/p2_long_history_cells/{animal}_long_history_cell.json",
        "score": "results/magi_hg/p2_long_history_score.json",
        "validation": "results/magi_hg/p2_long_history_validation.json",
        "results_doc": "docs/MAGI_HG_P2_LONG_HISTORY_RESULTS.zh-CN.md",
    },
    "non_goals": [
        "no bin50",
        "no latent dimension scan",
        "no H5N or nested PLDS+history arm",
        "no simulation calibration",
        "no cross-animal pooling",
        "no promotion or model selection",
        "no .npz archive",
        "no modification of frozen files or rerun of frozen protocol builders",
    ],
    "disclosures": [
        "same 7 animals, different endpoints; not an independent cohort replication",
        "archived P2/Wave1 reference values are read-only; no re-run of frozen EM/MC",
        "E_env is a per-heldout-unit oracle minimum over the 6 new arms and is optimistic",
        "L1 max half-life 32 s vs 110 s fit window (~3.4 half-lives); L3 max lag 8 s",
        "RLF arms are deterministic mean VAR recursions with direct Poisson decoding, not stochastic latent filters; negative result does not exclude other stochastic low-rank factor models",
    ],
    "execution_revisions": [],
    "scored": False,
    "promotion": "none",
}

txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT / "results/magi_hg/p2_long_history_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
