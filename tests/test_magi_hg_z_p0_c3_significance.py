"""Integrity checks for the Z-P0-C3 significance artifact (derived from the frozen results archive)."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results" / "magi_hg" / "z_p0_c3_significance_v1.json"
SRC = ROOT / "results" / "magi_hg" / "z_p0_c3_unified_prob_v1_results.json"


def _load():
    return json.loads(ART.read_text())


def test_artifact_schema_and_provenance():
    d = _load()
    assert d["schema"] == "magi_hg_z_p0_c3_significance/v1"
    assert d["source_results_sha256"] == hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert d["n_fish"] == 22
    # no degenerate online rows at k=38
    assert not any(t["k"] == 38 and t["metric"] in ("online_r_real", "gap30_r_real") for t in d["contrasts"])
    for t in d["contrasts"]:
        assert 0.0 <= t["p_sign"] <= 1.0
        assert math.isnan(t["p_wilcoxon"]) or 0.0 <= t["p_wilcoxon"] <= 1.0
        assert math.isnan(t["p_wilcoxon_holm"]) or 0.0 <= t["p_wilcoxon_holm"] <= 1.0
        if not (math.isnan(t["p_wilcoxon"]) or math.isnan(t["p_wilcoxon_holm"])):
            assert t["p_wilcoxon_holm"] + 1e-12 >= t["p_wilcoxon"]
        assert 0 <= t["wins"] <= t["n"] == 22
        assert t["direction"] in ("lower", "higher")


def test_pre_registered_contrast_families_present():
    d = _load()
    labels = {t["label"].split(" k")[0] for t in d["contrasts"]}
    for fam in ("H1_joint_vs_gauss_a3", "H3_joint_vs_t5_raw_r", "H4_vb_vs_rbpf", "H5_t5_vs_t1_s3", "H0mech_calib_delta"):
        assert fam in labels, fam
    # H1 must include the primary-budget online and the k=24/k=38 guardrail rows on the main slice
    h1 = [t for t in d["contrasts"] if t["cand"] == "C3-3" and t["ref"] == "C3-1" and t["slice"] == "primary_b180_m16"]
    assert any(t["metric"] == "online_r_real" and t["k"] == 24 for t in h1)
    assert any(t["metric"] == "spon_joint_nll" and t["k"] == 24 for t in h1)
    assert any(t["metric"] == "spon_joint_nll" and t["k"] == 38 for t in h1)
    assert any(t["metric"] == "spon_cov95" and t["k"] == 38 for t in h1)
    # coverage rows count wins in the correct direction field
    cov = [t for t in h1 if t["metric"].startswith("spon_cov")]
    assert cov and all(t["direction"] == "higher" for t in cov)
