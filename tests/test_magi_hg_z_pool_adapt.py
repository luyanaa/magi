"""Synthetic verification for Z-Pool Adapt (strong shrinkage + purged CV)."""
import numpy as np

from experiments.magi_hg_round import z_pool_adapt
from experiments.magi_hg_round import z_pool_adapt_model as model
from experiments.magi_hg_round import z_pool_scaling_model as zps


def test_purged_cv_folds_cover_all_budgets_and_horizons_without_overlap():
    for b in (60, 120, 180):
        for h in (5, 10, 15):
            folds = model.purged_cv_folds(b - h, h, n_folds=4)
            assert len(folds) == 4
            for tr, va in folds:
                assert len(tr) >= 11
                assert len(va) >= 5
                assert int(tr[-1]) + h <= int(va[0])


def test_selftest_and_zero_future_leakage_across_all_budgets():
    out = z_pool_adapt.selftest()
    assert out["synthetic"]["all_pass"] is True

    proto = z_pool_adapt.read_protocol()
    rng = np.random.default_rng(77)
    n_reg = len(proto["panel"]["region_ids"])
    anchors, held = zps.split_indices(
        {"region_ids": proto["panel"]["region_ids"], "names": [f"r{i}" for i in range(n_reg)]},
        {"panel": {**proto["panel"], "region_names_sha256": model.zps.sha256(
            model.zps.json.dumps([f"r{i}" for i in range(n_reg)], separators=(",", ":")).encode()
        ).hexdigest()}},
    )
    ctx = rng.normal(size=(780, n_reg))
    prb = rng.normal(size=(780, n_reg))
    v_a = zps.standardize(type("R", (), {"context_target": ctx, "probe_target": prb})(), "f1", 60)
    ctx_b, prb_b = ctx.copy(), prb.copy()
    ctx_b[120:420] += 50.0
    prb_b[120:420] -= 40.0
    v_b = zps.standardize(type("R", (), {"context_target": ctx_b, "probe_target": prb_b})(), "f1", 60)

    b_pop = rng.normal(scale=0.1, size=(len(anchors), len(held)))
    cands = [v if isinstance(v, str) else float(v) for v in proto["model"]["cv"]["candidates"]]
    for b in (60, 120):
        blk_a = zps.pair_block(v_a, [0, b], 15, anchors, held)
        blk_b = zps.pair_block(v_b, [0, b], 15, anchors, held)
        sh_a, ch_a, _ = model.select_cv("hier", blk_a[0], blk_a[1], b_pop, 15, cands, 4)
        sh_b, ch_b, _ = model.select_cv("hier", blk_b[0], blk_b[1], b_pop, 15, cands, 4)
        sl_a, cl_a, _ = model.select_cv("local", blk_a[0], blk_a[1], b_pop, 15, cands, 4)
        sl_b, cl_b, _ = model.select_cv("local", blk_b[0], blk_b[1], b_pop, 15, cands, 4)
        assert sh_a == sh_b and np.array_equal(ch_a, ch_b)
        assert sl_a == sl_b and np.array_equal(cl_a, cl_b)
        xa, ya, _ = zps.center_pairs(v_a, [0, b], 15, anchors, held)
        xb, yb, _ = zps.center_pairs(v_b, [0, b], 15, anchors, held)
        assert np.array_equal(xa, xb) and np.array_equal(ya, yb)
