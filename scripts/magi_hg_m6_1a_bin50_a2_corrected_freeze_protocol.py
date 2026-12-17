"""Freeze M6-1A bin50 A2 corrected GLM-truth gate protocol before execution.

Correction scope: re-run ONLY the 3 archived GLM-truth cells (seeds 101/202/303)
with the corrected bin250-lineage ``simulate_glm_panel`` (lag-axis shift).  The
frozen v3 bin50 PLDS-truth cells are not re-run (the PLDS generator path is not
affected by the GLM simulator bug); bin250 is not re-run; real data is not
re-run.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


proto = {
    "schema": "magi_hg.m6_1a.bin50_a2_corrected.protocol.v1",
    "frozen_at_utc": "2026-12-17T03:00:00+00:00",
    "purpose": (
        "Corrected rerun of the archived frozen v3 bin50 GLM-truth simulation cells "
        "after discovery that frozen v3 simulate_glm_panel shifted Xhist along the unit "
        "axis via np.vstack on an (N_UNITS, LAGS) array (benign-looking only because "
        "N_UNITS == LAGS == 20). Generator replaced by the bin250 sibling implementation "
        "shifted along the lag axis; all scoring machinery reused verbatim from frozen v3."
    ),
    "parent_protocol": {
        "path": "results/magi_hg/m6_1a_horizon_v3_protocol.json",
        "sha256": sha("results/magi_hg/m6_1a_horizon_v3_protocol.json"),
    },
    "comparison_artifacts": {
        "archived_v3_bin50_gate": {
            "path": "results/magi_hg/m6_1a_horizon_v3_gate_a2.json",
            "sha256": sha("results/magi_hg/m6_1a_horizon_v3_gate_a2.json"),
        },
        "bin250_gate": {
            "path": "results/magi_hg/m6_1a_bin250_a2_gate.json",
            "sha256": sha("results/magi_hg/m6_1a_bin250_a2_gate.json"),
        },
    },
    "geometry": {
        "bin_ms": 50, "dt": 0.05,
        "t_fit_bins": 2200, "t_eval_bins": 1400,
        "history_lags": 20, "horizon_bins": 40, "horizon_max_s": 2.0,
        "latent_k": 4, "n_units": 20,
        "n_origins": 24, "origin_spacing_bins": 40, "origin_spacing_s": 2.0,
        "one_second_endpoint_bins": 20,
        "mc_draws": 256, "n_grid": 200,
        "note": "all fields identical to frozen v3 bin50 geometry (no reparameterization)",
    },
    "grid": {
        "glm_truth_seeds": [101, 202, 303],
        "plds_truth_seeds": [],
        "plds_truth_rerun": False,
        "bin250_rerun": False,
        "real_data_rerun": False,
        "n_units": 20, "latent_k": 4,
        "generators": (
            "_glm_truth imported verbatim from frozen m6_1a_gate_a2_v3 (LAGS=20, DT=0.05); "
            "simulate_glm_panel imported verbatim from m6_1a_bin250_a2 (corrected lag-axis "
            "shift; only geometry args T/dt and truth passed in; N_UNITS=20 identical)."
        ),
        "scoring_machinery": (
            "gate_score_panel_v3 and _verdicts_from_cells called directly from frozen "
            "m6_1a_gate_a2_v3; EWMA/direct-multistep/H5N from frozen m6_1a_machinery_v3; "
            "PLDS filter/MC predictive PMF from frozen m6_plds/m6_count_lds_v3; zero "
            "reparameterization outside the generator."
        ),
    },
    "criteria": {
        "ceiling_nats_per_bin": 2e-4,
        "glm_truth": "PASS iff median_seeds(H3-H4) >= -ceiling",
        "sign_convention": "risks are NLL, lower better; negative H3-H4 means H3 better",
        "criteria_verbatim_from": "frozen m6_1a_gate_a2_v3._verdicts_from_cells",
    },
    "execution_scope": (
        "Only the 3 GLM-truth cells (seeds 101/202/303) are re-run and scored. "
        "PLDS-truth archived v3 cells are out of scope (generator unaffected by bug) "
        "and are not re-run; bin250 is not re-run; parent SHA verification required "
        "before execution."
    ),
    "scored": False, "promotion": "none",
    "execution_revisions": [],
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT / "results/magi_hg/m6_1a_bin50_a2_corrected_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
print("path:", out)
