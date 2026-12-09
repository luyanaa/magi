"""Targeted PG2-D checks: information sets, synthetic component isolation, Q matching, parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.zebrafish_v2_round import pg2_d_diagnostics as pg2d
from experiments.zebrafish_v2_round import pg2_slow_fast_generation as pg2

STAT = {**pg2._load_protocol()["scoring"], "spatial_probe_prefix": 2, "psd_probe_prefix": 2}


def _tiny_model(rho=(0.8, 0.5), readout=None, probe_sd=0.1):
    rho = np.asarray(rho, dtype=float)
    d = len(rho)
    readout = (np.arange(d * 5, dtype=float).reshape(d, 5) / 10.0 + 0.2
               if readout is None else np.asarray(readout, dtype=float))
    return pg2.Generator(rho, np.zeros((0, 0)), np.eye(0), readout, np.full(readout.shape[1], probe_sd))


def _tiny_full(model):
    d = len(model.readout)
    return pg2d.FullFit(model, np.zeros((1, d)), np.zeros((4, d)), np.zeros(d), np.ones(d), None)


def _truth_for(external, origin, frames, model):
    path = external[origin + 1:origin + 1 + frames] @ model.readout
    return pg2d._reference(path, STAT)


def test_protocol_and_frozen_hash_locks():
    proto = pg2d._load_protocol()
    assert proto["schema"] == "magi_hg.pg2_d.protocol.v1"
    assert "No diagnostic is promoted" in proto["evidence_gates"]["promotion"]
    assert pg2d._sha256(pg2d.PG2_RESULTS) == pg2d.PG2_RESULTS_SHA256
    assert pg2d._sha256(pg2d.PG2_RUNNER) == pg2d.PG2_RUNNER_SHA256


def test_obs_oracle_ignores_truth_and_future_after_window():
    model = _tiny_model()
    full = _tiny_full(model)
    external = np.random.default_rng(4).standard_normal((30, 2))
    origins = np.array([5, 12])
    truths = [_truth_for(external, int(o), 5, model) for o in origins]
    clean = pg2d._d1_oracle(full, model, external, origins, truths, 0, 2, STAT, 3, 5)
    poisoned = external.copy()
    poisoned[18:] += 1e5
    changed = pg2d._d1_oracle(full, model, poisoned, origins, truths, 0, 2, STAT, 3, 5)
    for left, right in zip(clean["conditional"]["windows"], changed["conditional"]["windows"], strict=True):
        for key in left:
            assert left[key] == pytest.approx(right[key], abs=1e-12)


def test_causal_initial_uses_only_past_and_backcast_uses_only_five_frames():
    model = _tiny_model()
    full = _tiny_full(model)
    raw = np.random.default_rng(5).standard_normal((40, 2))
    anchor = np.zeros((40, 2))
    clean = pg2d._causal_start(full, raw, anchor, 10, pg2d.DIAGONAL, 4, 0.5, 2.0)
    poisoned = raw.copy()
    poisoned[11:] += 1e5
    changed = pg2d._causal_start(full, poisoned, anchor, 10, pg2d.DIAGONAL, 4, 0.5, 2.0)
    np.testing.assert_array_equal(clean, changed)

    A = pg2d._full_A(model)
    external = np.random.default_rng(6).standard_normal((30, 2))
    base = pg2d._backcast_start(full, external, 8, A, 1e-3)
    later = external.copy()
    later[13:] += 1e5
    poisoned = pg2d._backcast_start(full, later, 8, A, 1e-3)
    np.testing.assert_array_equal(base, poisoned)


def test_reset_ignores_context_after_its_target_and_is_one_step_in_zero_q_limit():
    readout = np.arange(5, dtype=float).reshape(1, 5) / 10.0 + 0.2
    model = pg2.Generator(np.array([1.0]), np.zeros((0, 0)), np.eye(0), readout, np.zeros(5))
    context = np.random.default_rng(7).standard_normal((20, 1))
    clean = pg2d._rollout_reset(model, context, 5, 4, 3, np.random.default_rng(8))
    poisoned = context.copy()
    poisoned[9:] += 1e5
    changed = pg2d._rollout_reset(model, poisoned, 5, 4, 3, np.random.default_rng(8))
    np.testing.assert_array_equal(clean, changed)
    expected = np.stack([context[5 + t - 1] @ readout for t in range(1, 5)])
    np.testing.assert_allclose(clean, np.broadcast_to(expected, clean.shape), atol=1e-14)


def test_known_ar1_innovation_pool_matches_q_and_zero_perturbation():
    rng = np.random.default_rng(9)
    T, d = 3000, 2
    A = np.diag([0.6, 0.8])
    L = np.diag([0.5, 0.3])
    innovations = rng.standard_normal((T - 1, d)) @ L.T
    z = np.zeros((T, d))
    for t in range(1, T):
        z[t] = A @ z[t - 1] + innovations[t - 1]
    pool, quality = pg2d._innovation_pool(z[1:] - z[:-1] @ A.T, L)
    assert quality["pool_max_abs_cov_defect"] <= 1e-10
    assert quality["pool_max_abs_mean"] <= 1e-12
    np.testing.assert_allclose(pool.T @ pool / len(pool), L @ L.T, atol=1e-10)
    for regime in ("gaussian", "joint_row_shuffled", "joint_row_sequential"):
        sample = pg2d._sample_innovations(regime, pool, L, 4, 5, np.random.default_rng(10))
        assert sample.shape == (4, 5, d)

    zero_model = pg2.Generator(np.array([0.7]), np.zeros((0, 0)), np.eye(0), np.eye(1), np.zeros(1))
    zero = np.zeros((1, 1))
    zero_pool, zero_quality = pg2d._innovation_pool(np.zeros((8, 1)), zero)
    assert zero_quality["pool_max_abs_cov_defect"] == 0.0
    for regime in ("gaussian", "joint_row_shuffled", "joint_row_sequential"):
        sample = pg2d._sample_innovations(regime, zero_pool, zero, 3, 4, np.random.default_rng(11))
        np.testing.assert_array_equal(sample, 0.0)


def test_mean_and_innovation_rollouts_use_the_same_latent_to_probe_contraction():
    model = _tiny_model()
    initial = np.array([2.0, -1.0])
    mean = pg2d._mean_rollout(model, initial, 4)
    zeros = np.zeros((3, 4, 2))
    measurement = np.zeros((3, 4, 5))
    rolled = pg2d._innovation_rollout(model, initial, zeros, measurement)
    assert rolled.shape == (3, 4, 5)
    np.testing.assert_allclose(rolled, np.broadcast_to(mean, rolled.shape), atol=1e-14)


def test_fit_arms_returns_the_internal_fitted_starts():
    rng = np.random.default_rng(12)
    T, dmax, probes, origins = 90, 8, 16, 2
    prepared = {
        "raw_fit": rng.standard_normal((T, dmax)),
        "anchored_fit": rng.standard_normal((T, dmax)),
        "orig_scores": rng.standard_normal((origins, dmax)),
        "anchored_starts": rng.standard_normal((origins, dmax)),
        "probe_fit": rng.standard_normal((T, probes)),
    }
    design = pg2._load_protocol()["design"]
    arms = pg2d._fit_arms(prepared, dmax, 2, 0.5, [0.0009765625, 4.0], design)
    for arm in pg2d.ARMS:
        full, starts, _ = arms[arm]
        np.testing.assert_array_equal(starts, full.initials)


def test_execution_lock_matches_current_sources():
    lock = json.loads(pg2d.EXECUTION_LOCK.read_text(encoding="utf-8"))
    assert lock["protocol_sha256"] == pg2d.PROTOCOL_SHA256
    assert lock["runner_sha256"] == pg2d._sha256(Path(pg2d.__file__).resolve())
    assert lock["tests_sha256"] == pg2d._sha256(Path(__file__).resolve())


@pytest.mark.skipif(not pg2d.OUTPUT.exists(), reason="archived PG2-D result not present")
def test_archived_result_parity_recompute_q_and_no_promotion():
    report = json.loads(pg2d.OUTPUT.read_text(encoding="utf-8"))
    frozen = json.loads(pg2d.PG2_RESULTS.read_text(encoding="utf-8"))
    assert report["parity"]["pass"] is True
    for fid, entry in report["fish"].items():
        for budget, rows in entry["budgets"].items():
            for arm, row in rows["baseline"].items():
                for regime in ("conditional", "stationary"):
                    ours = row[regime]
                    recomputed = {key: float(np.mean([window[key] for window in ours["windows"]]))
                                  for key in ours["windows"][0]}
                    for key, value in recomputed.items():
                        assert value == pytest.approx(ours["mean"][key], abs=1e-12)
                    theirs = frozen["fish"][fid]["budgets"][budget][arm][regime]
                    for left, right in zip(ours["windows"], theirs["windows"], strict=True):
                        for key in left:
                            assert left[key] == pytest.approx(right[key], abs=1e-9)
                slots = row["slot_accounting"]
                assert slots["total"] == int(budget)
                assert slots["slow"] + slots["fast"] + slots["residual"] == slots["total"]
                assert slots["added_slots"] == 0
            d4 = rows["diagnostics"]["d4_innovation_shape"]
            for arm, payload in d4.items():
                assert payload["q_matching"]["pool_max_abs_cov_defect"] <= 1e-10
            for arm, payload in rows["diagnostics"]["d3_prior_reset"].items():
                assert payload["decomposition"]["max_identity_defect"] <= 1e-12
            assert rows["diagnostics"]["d1_obs_oracle"]["white_colored_max_abs_difference"] <= 1e-12
    assert report["acceptance"]["promotion"] is False
    assert report["acceptance"]["added_stochastic_slots"] == 0
    assert report["acceptance"]["original_pg2_acceptance"] == frozen["acceptance"]
