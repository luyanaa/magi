"""Integrity checks for the Z-P0-C2 significance artifact (derived from run2 archive)."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results" / "magi_hg" / "z_p0_c2_significance_v1.json"
SRC = ROOT / "results" / "magi_hg" / "z_p0_c2_mismatch_selection_v1_results.json"


def _load():
    return json.loads(ART.read_text())


def test_artifact_schema_and_provenance():
    import hashlib

    d = _load()
    assert d["schema"] == "magi_hg_z_p0_c2_significance/v1"
    assert d["source_results_sha256"] == hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert d["n_fish"] == 22
    # no degenerate full-set rows (k=38 evaluation is order-independent)
    assert all(t["k"] != 38 for t in d["contrasts"])
    for t in d["contrasts"]:
        assert 0.0 <= t["p_sign"] <= 1.0
        assert math.isnan(t["p_wilcoxon"]) or 0.0 <= t["p_wilcoxon"] <= 1.0
        assert 0.0 <= t["p_wilcoxon_holm"] <= 1.0
        assert t["p_wilcoxon_holm"] + 1e-12 >= t["p_wilcoxon"] or math.isnan(t["p_wilcoxon"])
        assert 0 <= t["wins"] <= t["n"]


def test_headline_contrasts_present_and_consistent():
    d = _load()
    by_label = {t["label"]: t for t in d["contrasts"]}
    # reversal pair must exist with opposite signs
    neg = by_label["mis_full_lam1_vs_std k24 online"]
    pos = by_label["mis_full_lam1_vs_std sens k24 online"]
    assert neg["mean_diff"] < 0.0 and pos["mean_diff"] > 0.0
    assert abs(neg["mean_diff"] - (-0.0441)) < 5e-3
    assert abs(pos["mean_diff"] - 0.0450) < 5e-3
    # joint vs std at primary budget is an exact tie (issue: not uniformly better)
    tie = by_label["joint_vs_std k24 online"]
    assert abs(tie["mean_diff"]) < 0.01
    # joint vs fixed_random sensory k32 survives Holm correction
    strong = by_label["joint_vs_fixedrandom sens k32 online"]
    assert strong["p_wilcoxon_holm"] < 0.05


def test_joint_order_reorders_substantially():
    d = _load()
    stats = d["order_stats"]
    # joint_est_sync shares the greedy discrete layer: it must NOT closely match frozen order
    assert stats["joint_vs_frozen_std_jaccard24_mean"] < 0.9
    assert stats["joint_vs_frozen_std_jaccard24_min"] < 0.8
