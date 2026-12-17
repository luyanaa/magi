"""Freeze P2 co-smoothing protocol before execution."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

proto = {
    "schema": "magi_hg.p2_cosmoothing.protocol.v1",
    "frozen_at_utc": "2026-12-17T00:00:00+00:00",
    "design_doc": "docs/MAGI_HG_P2_COSMOOTHING_DESIGN.zh-CN.md",
    "question": "Is the 250ms slow structure cross-unit shared (true latent) or a collection of unit-independent slow drifts?",
    "geometry": {
        "primary": {"bin_ms": 250, "dt": 0.25, "lags": 4, "horizon_bins": 8, "horizon_max_s": 2.0, "latent_k": 4},
        "auxiliary": {"bin_ms": 50, "dt": 0.05, "lags": 20, "horizon_bins": 40, "note": "auxiliary if compute permits"},
        "n_origins": 48,
        "eval_window": "same seconds coverage as m6_1a v3 per resolution",
    },
    "animals": ["CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048"],
    "heldout": {
        "n_units_per_animal": 12,
        "selection": "fixed seed 4242 rng permutation of unit indices per animal; first 12 (or all if fewer); frozen per-animal index lists recorded in outputs",
        "scheme": "single full-panel PLDS fit per animal + masked filtering for held-out unit j: during causal filtering, unit j observations are marginalized (predicted by their model mean), all other units observed; NO per-holdout refit; approximation calibrated by the simulation gate which uses the identical approximation",
        "smoothing_forbidden": "causal filter only; RTS smoothing forbidden",
    },
    "real_data_arms": {
        "C0": "fit-window mean rate forward-filled",
        "C1": "unit-self causal EWMA of counts (halflife selected per unit on fit window, machinery_v3)",
        "C2": "unit-self direct multistep regression (fit_direct_multistep, machinery_v3)",
        "C3": "held-out latent: causal filter state from other N-1 units, rollout A^k propagation from origin, predictive Poisson pmf via unit j observation params (C row, b); MC integration same discipline as H3 in v3",
        "C4": "full-data latent (non-held-out) reference upper bound",
    },
    "endpoints": {
        "E_CO_primary": "per animal 250ms 1s-endpoint risk differences; primary transfer readout = Cbest_self - C3 where Cbest_self = min(C1, C2) per held-out unit per animal",
        "positive_transfer": "cohort median (Cbest_self - C3) >= +2e-4 nats/bin AND >= 5/7 animals positive AND one-sided exact Wilcoxon p <= 0.05",
        "zero_transfer": "cohort median within +/-2e-4",
        "mixed": "otherwise; report magnitude",
        "E_RES50": "same readout at 50ms auxiliary geometry",
        "E_LEAK": "causality gate: perturbing post-origin counts leaves all arm outputs bitwise unchanged; held-out unit counts perturbation must not change other units' predictions",
    },
    "simulation_gate": {
        "n_seeds": [101, 202, 303],
        "geometry": "bin250 primary: dt 0.25, T_FIT 440, T_EVAL 280, n_units 20, latent_k 4",
        "truths": {
            "S_PLDS": {
                "generator": "simulate_plds (m6_count_lds_v3), identical to bin250 A2 usage",
                "pass_criterion": "median_seeds(Cbest_self - C3) >= +2e-4 (positive transfer detectable)",
            },
            "S_INDDRIFT": {
                "generator": "unit-independent drift truth: per-unit piecewise-constant log-rate baseline, 1s segments, gaussian increments std 0.02 (M8-Drift empirical sigma_b mode), PLUS per-unit sparse history kernels from the corrected _glm_truth lineage; NO shared latent",
                "pass_criterion": "median_seeds(Cbest_self - C3) <= +2e-4 (no phantom cross-unit transfer beyond self arms)",
            },
            "S_GLM": {
                "generator": "corrected per-unit history GLM (m6_1a_bin250_a2.simulate_glm_panel lineage)",
                "pass_criterion": "median_seeds(Cbest_self - C3) <= +2e-4",
            },
        },
        "interpretation": {
            "s_plds_pass_and_negative_pass": "instrument discriminates; real-data E_CO admissible",
            "negative_fail": "instrument misreads unit-independent drift as cross-unit transfer; positive real-data readout inadmissible; archived as-is",
            "s_plds_fail": "instrument insensitive; negative real-data readout inadmissible",
        },
    },
    "data_reuse": {
        "plds_fits": "reuse archived per-animal bin250 PLDS params at artifacts/magi_hg/m6_1a/bin250/<animal>_m61a_fitmeta.json -> plds_fit_path bitwise; re-verify SHA against fitmeta",
        "counts_panels": "same data lineage as m6_1a v3 bin250 (identical binning/unit sets); SHA-recorded at runtime",
        "glm_ewma_fits": "reuse artifacts/magi_hg/m6_1a/bin250/<animal>_m61a_fits.npz (glm_W/glm_a/ewma_*) bitwise where semantics match; re-fit forbidden unless archived fit missing",
    },
    "gates": {
        "G-DATA": "artifact SHAs re-verified before use",
        "G-CAUSAL": "as E_LEAK",
        "G-FIN": "all NLL finite",
        "G-MASK": "masked filtering correctness: unit j log-likelihood contribution must be exactly zero gradient influence on filter state; unit test with synthetic parameters",
    },
    "non_goals": ["no RTS smoothing", "no cross-animal pooling", "no latent dimension scan", "no per-holdout PLDS refit"],
    "execution_revisions": [],
    "scored": False, "promotion": "none",
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT/"results/magi_hg/p2_cosmoothing_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
