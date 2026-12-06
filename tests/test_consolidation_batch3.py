from pathlib import Path
import sys

import numpy as np
import pytest

ROUND_DIR = Path(__file__).resolve().parents[1] / "experiments" / "decoder_realization_round"
sys.path.insert(0, str(ROUND_DIR))
from batch3_scoring import energy_path, score_w46
from batch3_statistics import d6_decision, paired, summarize
from decoder.chart import CausalPCAChart


def test_path_energy_distinguishes_equal_marginals_with_wrong_temporal_dependence():
    target = np.ones((2, 1))
    matched = np.array([[-1, -1], [1, 1]], dtype=float)[..., None]
    mismatched = np.array([[-1, 1], [1, -1]], dtype=float)[..., None]
    assert energy_path(matched, target) < energy_path(mismatched, target)


def test_w46_scores_align_endpoints_and_within_origin_frames():
    y = np.random.default_rng(5).normal(size=(62, 4))
    chart = CausalPCAChart(dim=3).fit(y[:16])
    origins = np.array([16, 19, 22, 25, 28, 31, 34, 37])
    paths = np.stack([y[u + 1:u + 13] for u in origins])
    scores = score_w46(np.repeat(paths[None], 4, axis=0), y, origins, 2, chart, diagnostics=True)
    assert scores["mse"] == pytest.approx(0)
    assert scores["acf_mse"] == pytest.approx(0)
    assert scores["corr_mse"] == pytest.approx(0)
    assert scores["std_ratio"] == pytest.approx(1)
    assert scores["joint_9d_cov90"] == 1


def _scores(ref, candidate):
    def fr(es):
        return {"es_path": es, "finite": True, "std_ratio": 1.0, "vdr": 1.0}
    return {"Markov": fr(ref), "Filtered": fr(ref), "Trace": fr(candidate), "TDEPCA": fr(ref), "LagY": fr(ref)}


def test_bootstrap_counts_animals_not_records_folds_or_seeds_and_gate_needs_both_endpoints():
    rows = [{"record_key": rec, "cohort": "Toyoshima", "tier": "external", "track": "standard", "cluster_id": animal,
             "source_block": animal, "seed": seed, "fold": 2,
             "scores": {"w46": _scores(2.0, 0.5), "free_180": _scores(2.0, 3.0), "stability_180": _scores(2.0, 3.0)}}
            for rec, animal in (("A1", "A"), ("A2", "A"), ("B", "B")) for seed in (101, 102, 103)]
    spec = {"bootstrap_draws": 80, "bootstrap_seed": 1, "d6-pre": {"arms": list(_scores(2, 3)),
            "history_arms": ["Trace", "TDEPCA", "LagY"], "vdr_bounds": [0.5, 2], "std_ratio_bounds": [0.5, 1.8]}}
    stat = paired(rows, "w46", "es_path", "Markov", "Trace", spec)
    assert stat["n_units"] == 2
    no_go = d6_decision(summarize(rows, spec, "d6-pre"), spec)
    assert no_go["decision"] == "NO_GO"
    assert no_go["checks"]["Trace"]["w46_lower_gt_zero"]
    for row in rows:
        row["scores"]["free_180"]["Trace"]["es_path"] = 1.0
    go = d6_decision(summarize(rows, spec, "d6-pre"), spec)
    assert go["decision"] == "GO"
    assert go["admitted_arms"] == ["Trace"]
