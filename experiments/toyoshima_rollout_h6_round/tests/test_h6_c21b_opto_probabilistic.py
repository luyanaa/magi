from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c20_probabilistic_and_event_locked_card as c20
import h6_c21b_opto_probabilistic_card as c21b


def test_c21b_probabilistic_subset_rewards_accurate_evoked_mean_on_onset_and_full() -> None:
    rng = np.random.default_rng(2151)
    n, d = 600, 9
    cids = np.repeat(np.arange(10, 16, dtype=np.int64), n // 6)
    onset = np.zeros(n, dtype=bool)
    onset[::5] = True

    # True signal = spontaneous Gaussian noise + directional evoked shift on onset origins
    noise = rng.normal(0.0, 0.5, size=(n, d))
    evoked = np.zeros((n, d), dtype=np.float64)
    evoked[onset] = rng.normal(0.0, 1.5, size=(int(np.count_nonzero(onset)), d))
    tgt = noise + evoked

    # Arm A: NoDriver (misses evoked); Arm B: TargetAware (recovers 90% of evoked)
    pred_no = np.zeros_like(tgt)
    pred_iso = 0.9 * evoked

    _, _, L_no = c20.fit_base_cov_and_temp(e_fit=tgt[:200] - pred_no[:200], e_cal=tgt[200:300] - pred_no[200:300], cal_cids=np.zeros(100, dtype=np.int64), cal_cycles=(0, 1))
    _, _, L_iso = c20.fit_base_cov_and_temp(e_fit=tgt[:200] - pred_iso[:200], e_cal=tgt[200:300] - pred_iso[200:300], cal_cids=np.zeros(100, dtype=np.int64), cal_cycles=(0, 1))

    ones = np.ones(n - 300, dtype=np.float64)
    res_no = c21b.score_probabilistic_subset(
        pred_9d=pred_no[300:], tgt_9d=tgt[300:], chol_sigma0=L_no, scale_u=ones,
        cids=cids[300:], cycle_range=(13, 16), onset_mask=onset[300:], seed_key="test_c21b", draws_per_block=64,
    )
    res_iso = c21b.score_probabilistic_subset(
        pred_9d=pred_iso[300:], tgt_9d=tgt[300:], chol_sigma0=L_iso, scale_u=ones,
        cids=cids[300:], cycle_range=(13, 16), onset_mask=onset[300:], seed_key="test_c21b", draws_per_block=64,
    )

    assert res_iso["cycle_equal"]["nll_9d"] < res_no["cycle_equal"]["nll_9d"] - 0.5
    assert res_iso["cycle_equal"]["es_9d"] < res_no["cycle_equal"]["es_9d"] - 0.1
    assert res_iso["cycle_equal"]["width90"] < res_no["cycle_equal"]["width90"]
    assert res_iso["onset_kept_target"]["nll_9d"] < res_no["onset_kept_target"]["nll_9d"] - 2.0
    assert res_iso["onset_kept_target"]["es_9d"] < res_no["onset_kept_target"]["es_9d"] - 0.5
    assert abs(res_iso["onset_kept_target"]["cov90"] - 0.90) < 0.08
