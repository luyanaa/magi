"""Freeze Wave-1 three-chain protocol (P2-Audit / Matched-Resolution / P2-Cross-history) before execution."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

proto = {
    "schema": "magi_hg.wave1.protocol.v1",
    "frozen_at_utc": "2026-12-17T00:00:00+00:00",
    "design_doc": "docs/MAGI_HG_WAVE1_THREE_CHAINS_DESIGN.zh-CN.md",
    "chain_A_p2_audit": {
        "question": "Is per-unit cross-unit transfer gain concentrated in a strongly-coupled subpopulation or driven by outlier units?",
        "mode": "analysis-only; no new fitting; reads existing p2_cosmoothing_real_cells JSONs + archived PLDS loadings + fit-window counts",
        "endpoints": {
            "A1": "per-unit gain vector g_j = min(C1_j,C2_j) - C3_j per animal (12 dims), full distribution reported",
            "A2": "Spearman(||C_j||_2, g_j) per animal; loading energy-ratio variant as secondary",
            "A3": "Spearman(mean_rate_j, g_j) per animal",
            "A4": "tercile split by ||C_j||: strong/mid/weak group gain mean+median; cohort Wilcoxon on strong-vs-weak group difference",
            "A5": "full per-unit table for CSH_ZAD_025/KS043/UCLA048 sign-flip attribution",
        },
        "interpretation_prefrozen": {
            "coupled_subpopulation": "A4 strong-tercile gain significantly positive AND weak-tercile ~0 -> latent picture self-consistent",
            "noise_driven": "strong-tercile also null -> gains noise/outlier driven, evidence grade lowered",
        },
    },
    "chain_B_matched_resolution": {
        "question": "Does the 50ms PLDS fit already contain the 250ms shared information?",
        "mode": "zero refit; reuse archived bin50 and bin250 PLDS params bitwise",
        "arms": {
            "B_aggregate": "bin50 causal filter to each 250ms bin boundary (exactly 5 x 50ms steps), MC forward rollout in 50ms steps using (A,Q), per-50ms predictive counts summed into composite 250ms Poisson pmf; MC discipline identical to v3 predictive_count_pmf (256 draws, 200 grid/tailbin, same seed stream pattern); full-data variant primary, held-out variant secondary",
            "references": "bin250 native C3/C4/C0/C1/C2 reused bitwise from p2_cosmoothing_real_cells; NOT re-run",
        },
        "endpoint": "E_MR = risk(bin250 native C4) - risk(B_aggregate) per animal, and risk(C0) - risk(B_aggregate); mean+median dual readout",
        "interpretation_prefrozen": {
            "information_equivalent": "E_MR within +/-2e-4 -> 50ms model internally contains the 250ms shared information",
            "bin250_native_better": "E_MR >= +2e-4 -> 250ms fit captures structure the 50ms fit misses (or aggregation loss; distinguish via sim calibration)",
            "no_coarse_info": "B_aggregate not better than C0 -> 50ms latent carries no coarse-scale information",
        },
        "sim_calibration": "same B_aggregate construction on P2 S_PLDS panels (reuse archived panels if persisted, else regenerate with identical seeds); aggregation loss floor quantified there",
    },
    "chain_C_cross_history": {
        "question": "Is the positive transfer dynamic-latent, static-instantaneous-covariation, or directed cross-history?",
        "new_arms": {
            "C5_static_factor": "rank-4 factor analysis/PCA instantaneous covariation model on fit-window counts; held-out unit j prediction uses ONLY same-time other-unit counts mapped through static loadings; no latent dynamics (A=0 degenerate co-smoothing)",
            "C6_cross_lowrank_glm": "unit j rate = f(own history, lags=4) + rank-4 weighted cross-unit lagged counts (cross loadings rank r=4, lag=4 matching geometry, ridge lambda grid {1,10,100} selected by fit-window inner CV); directed cross-history without shared latent",
        },
        "endpoint": "per-animal risk differences C3 vs C5 vs C6, primary mean + sensitivity median readouts identical to P2",
        "interpretation_prefrozen": {
            "dynamic_matters": "C3 significantly better than C5 -> temporal dynamics of shared structure carry substantial information",
            "latent_not_crossdrive": "C3 significantly better than C6 -> information is latent-shared not directed cross-drive",
            "crossdrive_sufficient": "C6 ~= C3 -> cross-history suffices, latent unnecessary abstraction",
            "static_sufficient": "C5 ~= C3 -> static covariation suffices, dynamics redundant",
        },
        "sim_calibration": "C5/C6 scored on existing P2 sim panels (S_PLDS, S_INDDRIFT, 3 seeds each, zero re-simulation) with same masked-filter machinery; prefrozen expectation: S_PLDS C3 wins; S_INDDRIFT no phantom C5/C6 win",
        "significance_threshold": "+2e-4 nats/bin mean difference (same as P2 transfer margin)",
    },
    "common": {
        "animals": ["CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048"],
        "geometry": "bin250 primary identical to p2_cosmoothing (dt 0.25, lags 4, horizon_bins 8, 48 origins); bin50 artifacts only as inputs to chain B",
        "gates": ["G-DATA sha reverify", "G-CAUSAL perturbation bitwise invariance", "G-FIN finite NLL", "G-CROSSCHECK new-arm reference arms bitwise match archived p2 values"],
        "non_goals": ["no refit of PLDS", "no RTS smoothing", "no protocol edits post-execution-start"],
        "scored": False, "promotion": "none",
    },
    "execution_revisions": [],
}
txt = json.dumps(proto, indent=1, sort_keys=True) + "\n"
out = ROOT/"results/magi_hg/wave1_protocol.json"
out.write_text(txt)
print("sha256:", hashlib.sha256(txt.encode()).hexdigest())
