"""No human signals: archived scores and deterministic synthetic paths only."""
import numpy as np
import pytest

from experiments.magi_hg_round import h0_l_r2c_savings as savings
from experiments.magi_hg_round import h1_multivariate as h1


def test_threshold_is_not_m2_or_an_automatic_ten_minutes():
    rows = savings.audit()['days']
    first, censored = rows[:2]
    assert first['first']['t_star_tr']['M2'] == 27
    assert first['sustained']['t_star_tr']['M2'] == 136
    assert first['first']['vs_M2']['M4_K4'] == {'status': 'tie', 'delta_tr': 0}
    assert censored['r_d'] == censored['reference_272']['M1P'] < censored['reference_272']['M2']
    assert censored['first']['vs_M2']['M4_K4'] == {'status': 'both_censored'}
    assert rows[2]['first']['vs_M2']['M4_K4']['delta_tr'] == 109
    assert rows[3]['first']['vs_M2']['M4_K4']['delta_tr_lt'] == -218
    assert rows[4]['first']['vs_M2']['M4_K4']['delta_tr'] == -27
    assert rows[7]['first']['vs_M2']['M4_K4']['delta_tr'] == 245


def test_joint_log_density_matches_dense_gaussian_not_independent_marginals():
    rng = np.random.default_rng(83)
    q = np.array([[1., -.3], [-.3, 2.]])
    d = np.array([.4, .8])
    truth, mean = rng.normal(size=(2, 4, 2))
    draws = rng.normal(size=(2, 128, 4, 2))
    score, gap = h1.path_scores(truth, mean, d, q, draws)
    transform = np.linalg.inv(np.eye(8) - np.kron(np.eye(4, k=-1), np.diag(d)))
    dense = transform @ np.kron(np.eye(4), q) @ transform.T
    e = (truth - mean).ravel()
    expected = (np.log(2 * np.pi) + (np.linalg.slogdet(dense)[1] + e @ np.linalg.solve(dense, e)) / 8) / 2
    assert score['joint_nll'] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(gap, e.reshape(4, 2).T @ e.reshape(4, 2) / 4 -
                               sum(dense[i:i+2, i:i+2] for i in range(0, 8, 2)) / 4)


def test_history_changes_distribution_not_mean_and_requires_equal_minutes():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(27, 100))
    pairs = tuple(rng.normal(size=(832, 100)) for _ in range(2))
    other = (pairs[0], pairs[1] * 2)
    mu, d, q = h1.covariance_forecasts(z, pairs, other)
    mu2, _, swapped = h1.covariance_forecasts(z, other)
    np.testing.assert_array_equal(mu, mu2)
    np.testing.assert_allclose(q['C3'], (q['C1'] + q['C2']) / 2)
    np.testing.assert_array_equal(q['C4'], swapped['C3'])
    np.testing.assert_array_equal(q['C0'].diagonal(), q['C1'].diagonal())
    assert 'C4' not in swapped and not np.allclose(q['C3'], q['C4'])
    assert all(np.linalg.eigvalsh(a)[0] > 0 for a in q.values())
    with pytest.raises(ValueError, match='budget'):
        h1.covariance_forecasts(z, pairs, (pairs[0][1:], pairs[1][1:]))


def test_day_isolation_and_ambiguous_revisits():
    rng = np.random.default_rng(101)
    day = rng.normal(size=(814, 100))
    subject = 'sub-MSC02'
    target = subject, 'ses-func10'
    prior = {(subject, f'ses-func0{i}'): rng.normal(size=day.shape) for i in (5, 6, 7, 8, 9)}
    scores = h1.evaluate_day(day, prior, target)
    assert set(scores) == {'C0', 'C1', 'C2', 'C3'}
    assert all(np.isfinite(v) for arm in scores.values() for v in arm.values())
    prior[subject, 'ses-func09'][:] = np.nan
    day[773:] = np.nan
    assert scores == h1.evaluate_day(day, prior, target)
    day[321] = np.nan
    with pytest.raises(ValueError, match='truth'):
        h1.evaluate_day(day, prior, target)
    del prior[subject, 'ses-func08']
    with pytest.raises(ValueError, match='common-prior'):
        h1.evaluate_day(day, prior, target)


def test_low_rank_history_recovers_cross_region_transfer():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(832, 10))
    y = np.zeros_like(x)
    y[:, 1] = .8 * x[:, 0]
    z = np.eye(10)[[0, 2, 4, 6, 8, 3, 5, 7, 9, 1, 0]]
    truth = np.zeros((4, 10))
    truth[0, 1] = .8
    result = h1.dynamics_scores(z, truth, (x, y))
    assert result['frozen_r2'] < result['diagonal']
    assert result['adapted_r2'] < result['local_r2']


def test_repeated_windows_do_not_vote_and_missing_days_cannot_pass():
    data = {(s, f'ses-func{n:02d}'): {'C1': {'joint_nll': 1.}, 'C3': {'joint_nll': .9}}
            for s in h1.PLAN['subjects'] for n in range(5, 11)}
    assert h1.primary_summary(data)['support']
    for n in (5, 6, 7):
        data['sub-MSC02', f'ses-func{n:02d}']['C3']['joint_nll'] = 1.3
    assert not h1.primary_summary(data)['support']
    del data['sub-MSC02', 'ses-func05']
    with pytest.raises(ValueError, match='incomplete'):
        h1.primary_summary(data)


def test_beating_overfit_local_coupling_alone_is_not_transfer():
    data = {(s, f'ses-func{n:02d}'): {'adapted_r2': .9, 'local_r2': 1.,
                                     'diagonal': .95, 'shrink_only_r2': .88}
            for s in h1.PLAN['subjects'] for n in range(5, 11)}
    summary = h1.primary_summary(data, dynamics=True)
    assert summary['comparisons']['local_r2']['support']
    assert not summary['support']
