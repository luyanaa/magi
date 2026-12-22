"""Freeze M8 data-scaling protocol (phase B) before any fitting/scoring execution.

All decisions pre-registered: geometry, lattice, fold ratio rule, scoring strategy,
dropout sensitivity layer, load-shed outcome (measured, none), endpoints, gates.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
geom = json.loads((ROOT/"results/magi_hg/m8_geometry_recon.json").read_text())
timing = json.loads((ROOT/"results/magi_hg/m8_timing.json").read_text())
subsets = json.loads(Path("/tmp/m8_unit_subsets.json").read_text())

# frozen dropout fractions measured phase A (coverage span fit+eval, fraction of time inside gaps > 2s)
DROPOUT = {"CSH_ZAD_025": 0.27423, "DY_009": 0.28292, "DY_016": 0.06188,
           "KS043": 0.09681, "PL033": 0.00651, "PL050": 0.02264, "UCLA048": 0.03374}

animals = {}
rows = geom["animals"] if isinstance(geom["animals"], list) else list(geom["animals"].values())
for r in rows:
    s = r["subject"]
    animals[s] = {
        "n_units": r["n_units"],
        "fit_end_anchor_s": r["fit_end_anchor_s"],
        "eval_window": {"start_s": round(r["fit_end_anchor_s"] + 60.0, 6), "length_s": 180.0},
        "gap_s": 60.0,
        "dropout_fraction": DROPOUT[s],
        "unit_subsets": subsets[s]["subsets"],
        "unit_order_seed": 888001,
    }

proto = {
    "schema": "magi_hg.m8_data_scaling.protocol.v1",
    "frozen_at_utc": "2026-12-17T00:00:00+00:00",
    "design_doc": "docs/MAGI_HG_M8_DATA_SCALING_DESIGN.zh-CN.md",
    "geometry_recon_sha256": hashlib.sha256((ROOT/"results/magi_hg/m8_geometry_recon.json").read_bytes()).hexdigest(),
    "timing_sha256": hashlib.sha256((ROOT/"results/magi_hg/m8_timing.json").read_bytes()).hexdigest(),
    "manifest_sha256": hashlib.sha256((ROOT/"artifacts/magi_hg/m8/manifest.json").read_bytes()).hexdigest(),
    "constants": {
        "dt_s": 0.05, "eval_bins": 3600, "eval_length_s": 180.0,
        "horizon_bins": 20, "origin0_bin": 2400, "n_origins": 48, "origin_stride": 20,
        "n_grid": 200,
        "lambda_grid": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
        "fold_rule": {
            "semantics": "expanding 5-fold CV, ratio-preserving rescale of v1 FOLDS [(0,1000,1200)..(0,1800,2000)] on FIT_BINS=2200",
            "train_end_fracs": [0.4545, 0.5455, 0.6364, 0.7273, 0.8182],
            "validation_len_frac": 0.0909,
            "rounding": "train_end = round(frac*T_bins); val_end = min(train_end + round(0.0909*T_bins), T_bins)",
            "note": "v1 fractions 1000/2200=0.454545.. rounded to 4dp as written; recompute per-cell, record actual bin indices per cell",
        },
        "channels": 13, "u_channels": 7,
    },
    "t_lattice_s": [110, 220, 440, 880, 1760],
    "n_lattice": ["8", "16", "32", "all"],
    "plds_arm": {
        "k_lattice": [2, 4], "t_lattice_s": [440, 1760], "n": "32",
        "machine": "experiments/magi_hg_round/m6_plds.py::fit_plds (input-free I2, Poisson arm)",
        "scoring": "same eval window, same origins/horizons, laplace predictive rollout per m7_1 chain convention",
    },
    "scoring": {
        "primary": "U1 causal input forecast (predictor stats re-estimated per-cell fit window only)",
        "controls": ["U0 frozen", "U3 oracle"],
        "machine": "experiments/magi_hg_round/m7_input_forecast.py strategy_rollout/score machines reused bit-exact",
        "u1_gate": "G-U1r: perturbing data outside fit window leaves predictor outputs bitwise unchanged",
    },
    "dropout_sensitivity": {
        "fractions_frozen": DROPOUT,
        "threshold": 0.035,
        "sensitivity_cohort": ["PL033", "PL050", "UCLA048"],
        "rule": "recompute key endpoints (GLM T-slope, N-slope, GLM-vs-PLDS slope contrast) on sensitivity cohort; sign-and-median-direction agreement = PASS else INCONSISTENT, reported as-is",
    },
    "load_shed": {
        "glm_extrapolated_cpu_h": timing.get("glm", {}).get("extrapolated_cpu_hours", 0.0127),
        "plds_extrapolated_cpu_h": timing.get("plds", {}).get("extrapolated_cpu_hours", 1.092),
        "triggered": False, "decision": "none",
    },
    "endpoints": {
        "E_T": "per-animal slope of mean eval NLL vs log2(T) for GLM (N=all) and PLDS (N=32)",
        "E_N": "per-animal slope of mean eval NLL vs log2(N) at T=1760 (GLM) / T=440,1760 (PLDS)",
        "E_TXN": "interaction: does T-slope depend on N (2x2 corner cells)",
        "E_GLM_PLDS": "slope contrast GLM vs PLDS on shared (T,N) cells",
        "E_TRIAL": "observational decomposition: window length vs independent-trial-count correlation with NLL, per-animal partial Spearman, no causal claim",
    },
    "gates": {
        "G-NEST": "unit subset nesting verified per cell",
        "G-U1r": "U1 causality bitwise invariance",
        "G-EVAL": "eval counts/inputs bitwise identical across all (T,N) cells within animal",
        "G-FIN": "all NLL finite, no NaN",
    },
    "animals": animals,
    "execution_revisions": [],
    "scored": False, "promotion": "none",
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT/"results/magi_hg/m8_scaling_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
print("written", out)
