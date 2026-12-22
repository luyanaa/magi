"""Freeze M8-Drift protocol before execution."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
m8proto = json.loads((ROOT/"results/magi_hg/m8_scaling_protocol.json").read_text())

proto = {
    "schema": "magi_hg.m8_drift.protocol.v1",
    "frozen_at_utc": "2026-12-17T00:00:00+00:00",
    "design_doc": "docs/MAGI_HG_M8_DRIFT_DESIGN.zh-CN.md",
    "parent_protocol": {
        "path": "results/magi_hg/m8_scaling_protocol.json",
        "sha256": "c6df6545e42c390fb3f864b469668180fa6fd73bdf381c7186391bea2a50af10",
    },
    "data_manifest_sha256": hashlib.sha256((ROOT/"artifacts/magi_hg/m8/manifest.json").read_bytes()).hexdigest(),
    "adjudication": {
        "drift_arms": ["D-RW", "D-EWMA-10", "D-EWMA-60"],
        "oracle_arm": False,
        "lambda_grid": [0.1, 1.0, 10.0, 100.0, 1000.0],
        "criterion": "tiered",
    },
    "constants": {
        "dt_s": 0.05, "eval_bins": 3600, "horizon_bins": 20, "origin0_bin": 2400,
        "n_origins": 48, "origin_stride": 20, "n_grid": 200,
        "fold_rule": m8proto["constants"]["fold_rule"],
        "channels": 13,
    },
    "grid": {
        "animals": m8proto["animals"],
        "t_lattice_s": [110, 220, 440, 880, 1760],
        "n_label": "all",
        "cells": "7 animals x 5 T x 1 N = 35 fit cells; per cell 3 arms scored",
    },
    "arms": {
        "D0": {
            "description": "frozen-intercept control refit under lambda grid without 0.01 (NOT bitwise M8 reuse; arm comparisons within-grid only)",
            "baseline_drift": "none",
        },
        "D-RW": {
            "description": "random-walk baseline intercept per unit: b0_j(t) gaussian RW prior with noise sigma_b, piecewise-constant per-bin adaptation during fit; forward-fill of final causal state across horizon (no extrapolation)",
            "sigma_b_grid": [0.02, 0.05, 0.1, 0.2],
            "sigma_b_selection": "per-cell 5-fold expanding CV inside fit window, same fold geometry as lambda selection; joint (lambda, sigma_b) grid search, tie-break by larger sigma_b then larger lambda",
            "scoring": "horizon rows use last fit-window intercept state, forward-filled constant",
        },
        "D-EWMA-10": {
            "description": "exponential-forgetting recount of baseline offset at fit-window end, half-life 10s; forward-fill constant across horizon",
            "halflife_s": 10.0,
        },
        "D-EWMA-60": {
            "description": "same with half-life 60s",
            "halflife_s": 60.0,
        },
    },
    "scoring": {
        "primary_strategy": "U1",
        "controls": ["U0", "U3"],
        "pstats": "reuse M8 per-cell pstats artifacts bitwise (no re-estimation)",
        "machine": "score_strategy_set semantics bitwise; rate vector mu(t)=exp(beta0+b_drift(t)+x beta); D0 has b_drift=0",
    },
    "endpoints": {
        "E_T_DRIFT": "per-arm per-animal raw eval NLL slope vs log2(T), U1 primary",
        "primary_criterion": "slope negative in >= 6/7 animals AND median raw NLL(T=1760) strictly below median raw NLL(T=110) under the same arm",
        "secondary_criterion": "arm slope significantly below same-grid D0 cohort slopes (one-sided exact Wilcoxon p<=0.05 on per-animal slope differences D0 minus arm; positive = arm better)",
        "E_ARM": "D-RW vs D-EWMA-x raw NLL at T=1760, descriptive",
        "E_SELECT": "per-cell selected sigma_b/lambda distribution",
        "E_FITCOST": "in-fit CV NLL change of drift fit vs D0",
    },
    "gates": {
        "G-DATA": "M8 artifact SHAs re-verified bitwise before use",
        "G-CAUSAL": "perturbing counts/inputs after origin leaves drift-arm scoring outputs bitwise unchanged",
        "G-FIN": "all NLL finite; count of cells with any rate >1e3 recorded",
        "G-FOLD": "per-cell fold boundaries recorded; identical-formula recompute matches M8 folds for same T",
    },
    "non_goals": ["no oracle arm", "no time-varying dynamics weights", "no cross-unit baseline", "no N lattice"],
    "execution_revisions": [],
    "scored": False, "promotion": "none",
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT/"results/magi_hg/m8_drift_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
