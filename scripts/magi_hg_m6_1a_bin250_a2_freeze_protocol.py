"""Freeze M6-1A bin250 A2 gate protocol before execution."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

proto = {
    "schema": "magi_hg.m6_1a.bin250_a2.protocol.v1",
    "frozen_at_utc": "2026-12-17T00:00:00+00:00",
    "design_doc": "docs/MAGI_HG_M6_1A_BIN250_A2_DESIGN.zh-CN.md",
    "parent_protocol": {
        "path": "results/magi_hg/m6_1a_horizon_v3_protocol.json",
        "sha256": "17729a89e50fea64da3525f46687ae2b88ad95d7e01fcb0dce6fee6f332071ed",
    },
    "geometry": {
        "bin_ms": 250, "dt": 0.25,
        "t_fit_bins": 440, "t_eval_bins": 280,
        "equivalence": "T_FIT 2200x50ms=110s -> 440x250ms=110s; T_EVAL 1400x50ms=70s -> 280x250ms=70s; same-seconds not same-bins",
        "history_lags": 4, "horizon_bins": 8, "horizon_max_s": 2.0, "latent_k": 4,
    },
    "grid": {
        "plds_truth_seeds": [101, 202, 303],
        "glm_truth_seeds": [101, 202, 303],
        "n_units": 20, "latent_k": 4,
        "generators": "simulate_plds and _glm_truth/simulate_glm_panel from m6_1a_gate_a2_v3 lineage, machinery_v3",
    },
    "criteria": {
        "ceiling_nats_per_bin": 2e-4,
        "plds_truth": "PASS iff median_seeds(H3-H1) <= +ceiling AND median_seeds(H3-H4) <= +ceiling",
        "glm_truth": "PASS iff median_seeds(H3-H4) >= -ceiling",
        "sign_convention": "risks are NLL, lower better; negative H3-H4 means H3 better",
    },
    "verdict_logic": {
        "plds_pass_and_glm_pass": "J2=-0.1081 at 250ms admissible as cross-unit slow-latent evidence",
        "plds_pass_and_glm_fail": "same-family phantom as 50ms; -0.1081 inadmissible; latent-value verdict negative/undecided, co-smoothing upgrade required",
        "plds_fail": "instrument unfit at 250ms geometry itself; archived as-is",
    },
    "crosscheck": "re-aggregate six archived v3 bin50 cells as exact machine-invariance control",
    "arms_scored": ["H0", "H1", "H2", "H3", "H4", "H5N"],
    "execution_revisions": [],
    "scored": False, "promotion": "none",
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT/"results/magi_hg/m6_1a_bin250_a2_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
