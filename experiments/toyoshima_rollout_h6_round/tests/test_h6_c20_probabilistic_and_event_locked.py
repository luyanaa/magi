from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c20_probabilistic_and_event_locked_card as c20


def test_c20_proper_scoring_and_calibration_on_known_gaussian() -> None:
    rng = np.random.default_rng(2001)
    n, d = 1200, 9
    a = rng.normal(scale=0.35, size=(d, d))
    sigma_true = a @ a.T + 0.5 * np.eye(d)
    L_true = np.linalg.cholesky(sigma_true)
    mu = np.zeros((n, d), dtype=np.float64)
    y = rng.standard_normal((n, d)) @ L_true.T
    cids = np.repeat(np.arange(4, dtype=np.int64), n // 4)

    true_score = c20.score_probabilistic_w46(
        pred_9d=mu, tgt_9d=y, chol_sigma0=L_true, scale_u=np.ones(n),
        cids=cids, cycle_range=(0, 4), seed_key="true", draws_per_block=128,
    )
    bad_score = c20.score_probabilistic_w46(
        pred_9d=mu, tgt_9d=y, chol_sigma0=L_true, scale_u=np.full(n, 0.2),
        cids=cids, cycle_range=(0, 4), seed_key="bad", draws_per_block=128,
    )
    # True calibrated Gaussian must strictly beat under-dispersed scale on both NLL and Energy Score, and match 90% coverage.
    assert true_score["cycle_equal"]["nll_9d"] < bad_score["cycle_equal"]["nll_9d"] - 1.0
    assert true_score["cycle_equal"]["es_9d"] < bad_score["cycle_equal"]["es_9d"] - 0.1
    assert abs(true_score["cycle_equal"]["cov90"] - 0.90) < 0.025
    assert abs(true_score["cycle_equal"]["cov50"] - 0.50) < 0.03


def test_c20_online_scale_is_strictly_causal_and_tracks_volatility_jump() -> None:
    H = 4
    cf = 40
    stream_o = np.arange(80, 320, dtype=np.int64)
    eval_o = np.asarray([160, 220, 300], dtype=np.int64)
    rng = np.random.default_rng(2002)
    e_st = rng.normal(scale=1.0, size=(stream_o.size, 9))
    # Volatility regime jumps 3x after stream origin 120 (matured by 120+24=144 < 220)
    e_st[stream_o >= 120] *= 3.0
    L0 = np.eye(9, dtype=np.float64)

    s_base = c20.compute_causal_online_scale_stream(
        stream_origins=stream_o, e_stream_9d=e_st, chol_sigma0=L0,
        eval_origins=eval_o, cycle_frames=cf, H_step=H,
    )
    assert s_base[1] > 2.0  # tracks the 3x volatility jump (9x variance) cleanly!
    assert s_base[2] > s_base[0]

    # Perturbing residuals whose maturity v + 6H > cutoff (220) cannot alter s_u at u <= 220.
    e_future = e_st.copy()
    e_future[stream_o + 6 * H > 220] *= 10.0
    s_future = c20.compute_causal_online_scale_stream(
        stream_origins=stream_o, e_stream_9d=e_future, chol_sigma0=L0,
        eval_origins=eval_o, cycle_frames=cf, H_step=H,
    )
    np.testing.assert_array_equal(s_base[:2], s_future[:2])

    # Extending eval_origins cannot alter earlier scales.
    s_ext = c20.compute_causal_online_scale_stream(
        stream_origins=stream_o, e_stream_9d=e_st, chol_sigma0=L0,
        eval_origins=np.asarray([160, 220, 300, 340], dtype=np.int64), cycle_frames=cf, H_step=H,
    )
    np.testing.assert_array_equal(s_base, s_ext[:3])
