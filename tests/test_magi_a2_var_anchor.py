"""The matched VAR forecasts add the lagged anchor once and never see the suffix."""
from pathlib import Path
import sys

import numpy as np

ROUND = Path(__file__).resolve().parents[1] / "experiments" / "decoder_realization_round"
sys.path.insert(0, str(ROUND))

from a2_var_anchor import _fit_var_pair, _roll_var_pair
from decoder import AdaptiveOrthogonalAnchor, CausalPCAChart


def test_var_anchor_origin_offset_and_suffix_independence():
    rng = np.random.default_rng(169)
    t = np.arange(320)
    drift = np.column_stack([np.sin(t / k) for k in (3, 5, 7, 23, 43, 61)])
    y = drift @ rng.normal(size=(6, 8)) + 0.05 * rng.standard_normal((320, 8))
    chart = CausalPCAChart(dim=3).fit(y[:160])
    standardized = chart.standardize(y)
    yf, yc = standardized[:160], standardized[160:240]
    H, u, draws, seed = 5, 250, 4, 104
    anchor = AdaptiveOrthogonalAnchor().fit(chart, yf, yc, dt=0.5, step_frames=H, seed=seed)
    pair = _fit_var_pair(yf, yc, chart, anchor, H, seed)
    origins = np.array([u])
    raw, anchored = _roll_var_pair(pair, standardized, origins, draws, seed)

    perp = chart.orthogonal_projection_std
    _, previous = anchor.anchor.predict_sequence(perp(standardized[:u]))
    _, post = anchor.anchor.predict_sequence(perp(standardized[:u + 1]))
    x0 = pair.baseline.project_x(standardized[u])
    xp = pair.baseline.project_x(standardized[u - H])
    e0 = pair.baseline.initial_e(x0, standardized[u]) - perp(previous)
    ref = pair.anchored.rollout_simulate(
        np.tile(x0, (draws, 1)), np.tile(xp, (draws, 1)), np.tile(e0, (draws, 1)),
        6, rng=np.random.default_rng(seed),
    )
    assert np.linalg.norm(perp(post)) > 0.01
    np.testing.assert_allclose(anchored[:, 0, 0], ref[:, 0] + perp(post), atol=1e-12)
    assert not np.allclose(raw, anchored)
    contaminated = standardized.copy()
    contaminated[u + 1:] += 1e5
    for expected, actual in zip((raw, anchored), _roll_var_pair(pair, contaminated, origins, draws, seed)):
        np.testing.assert_array_equal(expected, actual)
