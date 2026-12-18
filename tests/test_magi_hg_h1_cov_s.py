"""Synthetic-only tests of identification and temporal boundaries."""
import numpy as np
import pytest

from experiments.magi_hg_round import h1_cov_s as study


def test_source_swap_reverses_only_the_library_arms():
    rng = np.random.default_rng(188)
    z = rng.normal(size=(27, 100))
    a, b = [tuple(rng.normal(size=(832, 100)) for _ in range(2)) for _ in range(2)]
    mu, _, left = study._forecasts(z, a, b)
    mu2, _, right = study._forecasts(z, b, a)
    np.testing.assert_array_equal(mu, mu2)
    for arm in ('local', 'shrink'):
        np.testing.assert_array_equal(left[arm], right[arm])
    for prefix in ('', 'corr_', 'scale_'):
        np.testing.assert_array_equal(left[prefix + 'own'], right[prefix + 'swap'])
        assert not np.allclose(left[prefix + 'own'], left[prefix + 'swap'])
    for arm in ('corr_own', 'corr_swap', 'shrink'):
        np.testing.assert_array_equal(left[arm].diagonal(), left['local'].diagonal())
    with pytest.raises(ValueError, match='unmatched'):
        study._forecasts(z, a, (b[0][1:], b[1][1:]))


def test_scale_only_differences_disappear_when_margins_are_matched():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(100, 12))
    cov = x @ x.T + np.eye(100)
    ratio = np.linspace(.2, 5., 100)
    rescaled = cov * np.outer(ratio, ratio)
    np.testing.assert_allclose(study._project(rescaled, cov), cov, atol=1e-12)
    np.testing.assert_allclose(study._project(cov, rescaled), rescaled, atol=1e-12)


def test_generic_library_quality_is_not_person_matching():
    a, b = study.SUBJECTS
    differences = {key: -0.5 if key[0] == a else 0.5 for key in study.GRID}
    screen = study._screen(differences)
    assert screen['balanced_mean'] == 0 and not screen['support']
    assert not study._screen(dict.fromkeys(study.GRID, 0.0))['support']
    assert study._screen(dict.fromkeys(study.GRID, -0.1))['support']
    differences.pop((b, 'ses-func09'))
    with pytest.raises(ValueError, match='incomplete'):
        study._screen(differences)


def test_calendar_bound_includes_reversed_last_two_targets_and_empty_suffix():
    diffs = dict.fromkeys(study.GRID, 0.)
    diffs['sub-MSC02', 'ses-func09'] = 7.
    diffs['sub-MSC02', 'ses-func10'] = -7.
    # Only the alternate ordering can leave 09 as the sole eligible MSC02 day.
    assert study._order_bounds(diffs)['conditional_mean_range'] == [-1., 1.]
    for k in study.GRID:
        diffs[k] = float(k[0] == 'sub-MSC01')
    assert study._order_bounds(diffs)['conditional_mean_range'] == [0., 1.]


def test_an_advantage_without_improving_on_today_is_not_useful():
    scores = {k: {'joint_nll': v} for k, v in dict(own=1., swap=2., local=.9, shrink=.8,
                corr_own=1., corr_swap=1., scale_own=.8, scale_swap=1.).items()}
    days = [dict(subject=s, target=t, scores=scores) for s, t in study.GRID]
    summary = study.summarize(days)
    assert summary['offline_source_advantage'] and not summary['useful_increment']
    assert summary['prospective_specificity'] is None
    with pytest.raises(ValueError, match='duplicate'):
        study.summarize(days[:-1] + days[:1])
