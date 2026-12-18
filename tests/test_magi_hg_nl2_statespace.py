"""NL2 preflight: exact linear-Gaussian machinery against brute-force identities.

Synthetic only.  No empirical file access: every test builds its own systems.
"""
import numpy as np
import pytest

from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl1_models import fit_linear
from experiments.magi_hg_round.nl2_statespace import (
    kalman_filter, rts_smoother, em_moments, stationary_mean_cov, build_m1,
    em_fit_m1, em_fit_augmented, augmented_system, m0_frame_nll, m0h_frame_nll, fit_m0h)
from experiments.magi_hg_round import nl2_analysis as ana

FLOOR = 1e-6


def make_m1_world(seed, d=4, rho=None):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d)) * 0.3
    A *= 0.85 / np.linalg.norm(A, 2)
    b = rng.standard_normal(d) * 0.05
    W = rng.standard_normal((d, d))
    Q = W @ W.T * 0.15 + np.eye(d) * 0.05
    R = np.eye(d) * 0.4
    return rng, {'A': A, 'b': b, 'Q': Q, 'R': R}


def simulate_m1(params, n, rng):
    A, b, Q, R = params['A'], params['b'], params['Q'], params['R']
    d = A.shape[0]
    mean0, cov0 = stationary_mean_cov(A, b, Q)
    s = np.empty((n, d))
    s[0] = rng.multivariate_normal(mean0, cov0)
    eta = rng.multivariate_normal(np.zeros(d), Q, size=n)
    for t in range(n - 1):
        s[t + 1] = A @ s[t] + b + eta[t + 1]
    return s + rng.multivariate_normal(np.zeros(d), R, size=n)


def simulate_m2(params, n, rng):
    return ana.simulate_m2(params, n, 0, rng)


def simulate_m3(params, n, rng):
    x = ana.simulate_m2(params, n, 0, rng)
    d = params['A'].shape[0]
    return x + rng.multivariate_normal(np.zeros(d), params['R'], size=len(x))


def brute_force_moments(x, params, n2):
    """Exact joint-Gaussian posterior moments of s_t given x_0..x_{n2-1} for an m1 system."""
    A, b, Q, R = params['A'], params['b'], params['Q'], params['R']
    d = A.shape[0]
    mean0, cov0 = stationary_mean_cov(A, b, Q)
    means = np.empty((n2, d))
    means[0] = mean0
    covs = [cov0.copy()]
    for t in range(1, n2):
        means[t] = A @ means[t - 1] + b
        covs.append(A @ covs[t - 1] @ A.T + Q)

    def cov_st(tau, t):
        C = covs[t]
        M = np.eye(d)
        for _ in range(tau):
            M = A @ M
        return M @ C

    Cx = np.zeros((n2 * d, n2 * d))
    for i in range(n2):
        for j in range(n2):
            block = cov_st(i - j, j) if i >= j else cov_st(j - i, i).T
            if i == j:
                block = block + R
            Cx[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
    mu = np.concatenate(list(means))
    xf = x.ravel()
    resid = xf - mu
    sign, logdet = np.linalg.slogdet(Cx)
    ll = -0.5 * (len(xf) * np.log(2 * np.pi) + logdet + float(resid @ np.linalg.solve(Cx, resid)))
    Cxinv = np.linalg.inv(Cx)

    post_mean, post_cov, post_cross = [], [], []
    for t in range(n2):
        row = np.zeros((d, n2 * d))
        for j in range(n2):
            row[:, j * d:(j + 1) * d] = cov_st(t - j, j) if t >= j else cov_st(j - t, t).T
        post_mean.append(means[t] + row @ Cxinv @ resid)
        post_cov.append(covs[t] - row @ Cxinv @ row.T)
    for t in range(n2 - 1):
        # joint conditioning of (s_{t+1}, s_t)
        idx = [t + 1, t]
        Cxs = np.zeros((2 * d, n2 * d))
        Cpri = np.zeros((2 * d, 2 * d))
        mus = []
        for a, ta in enumerate(idx):
            row = np.zeros((d, n2 * d))
            for j in range(n2):
                row[:, j * d:(j + 1) * d] = cov_st(ta - j, j) if ta >= j else cov_st(j - ta, ta).T
            Cxs[a * d:(a + 1) * d] = row
            mus.append(means[ta])
        for a, ta in enumerate(idx):
            for bq, tb in enumerate(idx):
                Cpri[a * d:(a + 1) * d, bq * d:(bq + 1) * d] = cov_st(ta - tb, tb) if ta >= tb else cov_st(tb - ta, ta).T
        CJ = Cpri - Cxs @ Cxinv @ Cxs.T
        post_cross.append(CJ[:d, d:])
    return ll, np.array(post_mean), np.array(post_cov), np.array(post_cross)


def test_kalman_loglik_matches_bruteforce():
    rng, params = make_m1_world(0, d=3)
    x = simulate_m1(params, 40, rng)
    model = build_m1(params, FLOOR)
    filt = kalman_filter(x, model)
    ll_bf, *_ = brute_force_moments(x, params, len(x))
    assert abs(filt.loglik - ll_bf) < 1e-6


def test_smoother_moments_match_bruteforce():
    rng, params = make_m1_world(1, d=3)
    x = simulate_m1(params, 8, rng)
    model = build_m1(params, FLOOR)
    filt = kalman_filter(x, model)
    sm, sc, cross = rts_smoother(model, filt)
    _, m_bf, c_bf, x_bf = brute_force_moments(x, params, len(x))
    assert np.abs(sm - m_bf).max() < 1e-8
    assert np.abs(sc - c_bf).max() < 1e-8
    assert np.abs(cross - x_bf).max() < 1e-8


def test_frame_nll_is_causal_predictive():
    rng, params = make_m1_world(2, d=3)
    x = simulate_m1(params, 30, rng)
    filt = kalman_filter(x, build_m1(params, FLOOR))
    # brute-force predictive density of x_{t+1} given x_0..x_t for a few t
    for t in (0, 5, 12, 28):
        ll_bf, m_bf, c_bf, _ = brute_force_moments(x[:t + 1], params, t + 1)
        # posterior of s_t -> predictive of s_{t+1} -> of x_{t+1}
        m_next = params['A'] @ m_bf[t] + params['b']
        c_next = params['A'] @ c_bf[t] @ params['A'].T + params['Q'] + params['R']
        resid = x[t + 1] - m_next
        sign, logdet = np.linalg.slogdet(c_next)
        nll = 0.5 * (len(resid) * np.log(2 * np.pi) + logdet + float(resid @ np.linalg.solve(c_next, resid)))
        assert abs(nll - filt.frame_nll[t]) < 1e-8, f'frame_nll[{t}] mismatch'


@pytest.mark.parametrize('world,arm', [('m1', 'm1'), ('m2', 'm2'), ('m3', 'm3')])
def test_em_monotone_every_iteration(world, arm):
    rng = np.random.default_rng(5)
    d = 4
    _, base = make_m1_world(6, d)
    if world == 'm1':
        params = base
        x = simulate_m1(params, 400, rng)
    else:
        Ws = rng.standard_normal((d, d))
        params = {'A': base['A'], 'b': base['b'], 'rho': 0.6,
                  'Qs': Ws @ Ws.T * 0.1 + np.eye(d) * 0.03, 'Qw': base['Q']}
        if world == 'm3':
            params['R'] = base['R']
            x = simulate_m3(params, 400, rng)
        else:
            x = simulate_m2(params, 400, rng)
    m0 = fit_linear(x, 0.001, FLOOR)
    if arm == 'm1':
        init = {'A': m0['A'], 'b': m0['b'], 'Q': 0.5 * m0['Q'], 'R': np.diag(0.5 * np.diag(m0['Q']))}
        res = em_fit_m1(x, init, max_iter=150, tol=1e-8, floor=FLOOR)
    else:
        init = {'A': m0['A'], 'b': m0['b'], 'rho': 0.5, 'Qs': 0.5 * m0['Q'], 'Qw': 0.5 * m0['Q']}
        if arm == 'm3':
            init['R'] = np.diag(0.1 * np.diag(m0['Q']))
        res = em_fit_augmented(x, init, with_R=(arm == 'm3'), max_iter=150, tol=1e-8, floor=FLOOR)
    diffs = np.diff(res.loglik_trace)
    assert len(diffs) > 3, 'EM must iterate more than a handful of times'
    assert (diffs >= -1e-10 * np.maximum(1.0, np.abs(res.loglik_trace[:-1]))).all(), 'EM must never decrease'
    assert res.monotone


def test_m1_parameter_recovery_real_scale():
    rng, true = make_m1_world(7, d=8)
    x = simulate_m1(true, 3780, rng)
    best, meta = ana.fit_m1_protocol(x, {'ridge_relative': 0.001, 'initial_noise_fractions': (0.2, 0.5, 0.8),
                                         'max_iterations': 200, 'relative_loglik_tolerance': 1e-8}, FLOOR)
    assert np.allclose(np.mean(np.diag(best['R']) / np.diag(true['R'])), 1.0, atol=0.25)
    assert np.allclose(np.mean(np.diag(best['Q']) / np.diag(true['Q'])), 1.0, atol=0.25)


def test_m2_parameter_recovery_real_scale():
    rng = np.random.default_rng(8)
    d = 8
    _, base = make_m1_world(9, d)
    Ws = rng.standard_normal((d, d))
    true = {'A': base['A'], 'b': base['b'], 'rho': 0.6,
            'Qs': Ws @ Ws.T * 0.1 + np.eye(d) * 0.03, 'Qw': base['Q']}
    x = simulate_m2(true, 3780, rng)
    proto_em = {'ridge_relative': 0.001, 'initial_noise_fractions': (0.2, 0.5, 0.8),
                'max_iterations': 200, 'relative_loglik_tolerance': 1e-8, 'initial_rho': 0.5}
    best, meta = ana.fit_m2_protocol(x, proto_em, FLOOR)
    assert abs(best['rho'] - 0.6) < 0.2
    assert np.allclose(np.mean(np.diag(best['Qw']) / np.diag(true['Qw'])), 1.0, atol=0.4)


def test_m0_world_noise_at_floor_or_boundary():
    rng = np.random.default_rng(10)
    _, base = make_m1_world(11, 8)
    params = {'A': base['A'], 'b': base['b'], 'Q': base['Q']}
    x = ana.simulate_m0(params, 3780, 256, rng)
    proto_em = {'ridge_relative': 0.001, 'initial_noise_fractions': (0.2, 0.5, 0.8),
                'max_iterations': 200, 'relative_loglik_tolerance': 1e-8}
    best, meta = ana.fit_m1_protocol(x, proto_em, FLOOR)
    ratio = np.diag(best['R']) / np.diag(base['Q'])
    # white measurement noise in an m0 world must collapse toward the floor or a boundary
    assert ratio.mean() < 0.35, f'phantom measurement noise ratio {ratio.mean():.3f}'


def _strong_rotation(seed, d, radius):
    """Orthogonal rotation scaled to `radius`: stationary, strongly autocorrelated."""
    rngw = np.random.default_rng(seed)
    A = rngw.standard_normal((d, d)) * 0.25
    U, _, Vt = np.linalg.svd(A)
    return (U @ Vt) * radius, rngw


def test_margins_correct_sign_in_true_worlds():
    """m1-vs-m0 and m2-vs-m0 margins at real fit/score lengths, correct sign per world.

    Identifiability regime (same discipline as NL1): weakly autocorrelated worlds
    structurally shrink the noise-decomposition margins below the decision
    threshold — even the ORACLE margin in a radius-0.38 m1 world was measured at
    +0.002.  The worlds below use strongly autocorrelated dynamics (radius 0.82
    rotations, rho 0.92 colored noise) where oracle margins of +0.03..+0.16 were
    measured, so the sign test exercises discrimination rather than noise.
    """
    d = 8
    proto_em = {'ridge_relative': 0.001, 'initial_noise_fractions': (0.2, 0.5, 0.8),
                'max_iterations': 200, 'relative_loglik_tolerance': 1e-8, 'initial_rho': 0.5}
    origins = np.arange(120, 2519)   # mirrors the shifted score frame set at real length
    # m1 world: radius-0.82 rotation, white measurement noise dominant over process noise
    A1, rw = _strong_rotation(100, d, 0.82)
    W = rw.standard_normal((d, d))
    true1 = {'A': A1, 'b': np.zeros(d), 'Q': W @ W.T * 0.06 + np.eye(d) * 0.04, 'R': np.eye(d) * 1.0}
    rng = np.random.default_rng(7)
    x_fit = simulate_m1(true1, 3780, rng)
    x_score = simulate_m1(true1, 2520, rng)
    m0 = fit_linear(x_fit, 0.001, FLOOR)
    p1, _ = ana.fit_m1_protocol(x_fit, proto_em, FLOOR)
    rows = ana.replicate_margins(m0, p1, {'A': m0['A'], 'b': m0['b'], 'rho': 0.0, 'Qs': m0['Q'], 'Qw': m0['Q'] * 1e-3},
                                 x_score, origins, FLOOR)
    assert rows['m1_over_m0'] >= 0.005, f"m1-world margin {rows['m1_over_m0']}"
    # m2 world: radius-0.5 rotation plus strongly colored additive noise (rho 0.92)
    A2, rw2 = _strong_rotation(101, d, 0.5)
    Ws = rw2.standard_normal((d, d))
    Ww = rw2.standard_normal((d, d))
    true2 = {'A': A2, 'b': np.zeros(d), 'rho': 0.92,
             'Qs': Ws @ Ws.T * 0.02 + np.eye(d) * 0.01,
             'Qw': Ww @ Ww.T * 0.3 + np.eye(d) * 0.1}
    rng2 = np.random.default_rng(8)
    x_fit2 = simulate_m2(true2, 3780, rng2)
    x_score2 = simulate_m2(true2, 2520, rng2)
    m0b = fit_linear(x_fit2, 0.001, FLOOR)
    p1b, _ = ana.fit_m1_protocol(x_fit2, proto_em, FLOOR)
    p2b, _ = ana.fit_m2_protocol(x_fit2, proto_em, FLOOR)
    rows2 = ana.replicate_margins(m0b, p1b, p2b, x_score2, origins, FLOOR)
    assert rows2['m2_over_m0'] >= 0.005, f"m2-world margin {rows2['m2_over_m0']}"
    # m0 world: same rotation dynamics, no extra noise channel at all
    A0, rw0 = _strong_rotation(102, d, 0.82)
    W0 = rw0.standard_normal((d, d))
    params0 = {'A': A0, 'b': np.zeros(d), 'Q': W0 @ W0.T * 0.06 + np.eye(d) * 0.04}
    rng0 = np.random.default_rng(9)
    x_fit0 = ana.simulate_m0(params0, 3780, 256, rng0)
    x_score0 = ana.simulate_m0(params0, 2520, 256, rng0)
    m0c = fit_linear(x_fit0, 0.001, FLOOR)
    p1c, _ = ana.fit_m1_protocol(x_fit0, proto_em, FLOOR)
    p2c, _ = ana.fit_m2_protocol(x_fit0, proto_em, FLOOR)
    rows0 = ana.replicate_margins(m0c, p1c, p2c, x_score0, origins, FLOOR)
    assert rows0['m1_over_m0'] < 0.005 and rows0['m2_over_m0'] < 0.005, f'm0-world margins {rows0}'


def test_bitwise_causality_under_truncation_and_poisoning():
    rng, params = make_m1_world(14, 8)
    x = simulate_m1(params, 600, rng)
    m0 = fit_linear(x, 0.001, FLOOR)
    m0h = fit_m0h(x, 0.001, FLOOR)
    fit = ana.ArmFit(m0, m0h, params,
                     {'A': params['A'], 'b': params['b'], 'rho': 0.5, 'Qs': params['Q'] * 0.5, 'Qw': params['Q'] * 0.5},
                     {'A': params['A'], 'b': params['b'], 'rho': 0.5, 'Qs': params['Q'] * 0.5, 'Qw': params['Q'] * 0.5, 'R': params['R']},
                     {})
    full = ana.phase_frame_nll(fit, x, FLOOR)
    for cut in (256, 512):
        trunc = ana.phase_frame_nll(fit, x[:cut], FLOOR)
        for arm in ana.ARMS:
            series_full, series_cut = full[arm], trunc[arm]
            valid = min(len(series_cut), cut - 3)  # strictly before the cut
            assert np.array_equal(series_full[:valid], series_cut[:valid]), f'{arm} truncation cut={cut}'
    # finite future poisoning: the pipeline completes and every value strictly
    # before the poisoned frame must be bitwise invariant
    xp = x.copy()
    xp[400:] = 1e5
    poisoned = ana.phase_frame_nll(fit, xp, FLOOR)
    for arm in ana.ARMS:
        assert np.array_equal(full[arm][:398], poisoned[arm][:398]), f'{arm} finite poisoning'
    # NaN poisoning: either fail-closed (compliant) or bitwise invariant pre-poison
    xn = x.copy()
    xn[400:] = np.nan
    try:
        poisoned_nan = ana.phase_frame_nll(fit, xn, FLOOR)
    except (DiagnosticError, np.linalg.LinAlgError):
        poisoned_nan = None
    if poisoned_nan is not None:
        for arm in ana.ARMS:
            assert np.array_equal(full[arm][:398], poisoned_nan[arm][:398]), f'{arm} NaN poisoning'


def test_m0h_frame_alignment():
    rng = np.random.default_rng(15)
    x = rng.standard_normal((50, 3)).cumsum(0) * 0.1
    m0h = fit_m0h(x, 0.001, FLOOR)
    series = m0h_frame_nll(x, m0h)
    # entry k scores the prediction of x[k+2] from x[k+1], x[k]
    err = x[3] - m0h['A1'] @ x[2] - m0h['A2'] @ x[1] - m0h['b']
    from scipy.stats import multivariate_normal
    expect = -multivariate_normal.logpdf(err, mean=np.zeros(3), cov=m0h['Q'])
    assert abs(series[1] - expect) < 1e-8
    m0 = fit_linear(x, 0.001, FLOOR)
    s0 = m0_frame_nll(x, m0)
    err0 = x[1] - m0['A'] @ x[0] - m0['b']
    expect0 = -multivariate_normal.logpdf(err0, mean=np.zeros(3), cov=m0['Q'])
    assert abs(s0[0] - expect0) < 1e-8


def test_evaluate_margins_common_frame_alignment():
    rng = np.random.default_rng(16)
    x = rng.standard_normal((300, 4)).cumsum(0) * 0.1
    m0 = fit_linear(x, 0.001, FLOOR)
    m0h = fit_m0h(x, 0.001, FLOOR)
    nll = {'m0': m0_frame_nll(x, m0), 'm0h': m0h_frame_nll(x, m0h),
           'm1': m0_frame_nll(x, m0).copy(), 'm2': m0_frame_nll(x, m0).copy(), 'm3': m0_frame_nll(x, m0).copy()}
    fit = ana.ArmFit(m0, m0h, {}, {}, {}, {})
    origins = np.arange(120, 299)
    out = ana.evaluate_margins(fit, nll, origins, 4)
    # m0h entry at scored origin t is series[t-1]; m0 entry is series[t]
    assert np.array_equal(out['per_frame']['m0'], nll['m0'][origins])
    assert np.array_equal(out['per_frame']['m0h'], nll['m0h'][origins - 1])
    assert out['frame_count'] == len(origins)


def test_seed_determinism_and_replicate_independence():
    rng_a = np.random.default_rng(np.random.SeedSequence([20261209, 0, 1, 3]))
    rng_b = np.random.default_rng(np.random.SeedSequence([20261209, 0, 1, 3]))
    rng_c = np.random.default_rng(np.random.SeedSequence([20261209, 0, 1, 4]))
    params = {'A': np.eye(3) * 0.9, 'b': np.zeros(3), 'Q': np.eye(3) * 0.1}
    xa = ana.simulate_m0(params, 100, 10, rng_a)
    xb = ana.simulate_m0(params, 100, 10, rng_b)
    xc = ana.simulate_m0(params, 100, 10, rng_c)
    assert np.array_equal(xa, xb), 'same seed must be bitwise identical'
    assert not np.array_equal(xa, xc), 'different replicate index must differ'
    idx_a = ana.circular_block_indices(300, 64, np.random.default_rng(np.random.SeedSequence([20261209, 0, 100])))
    idx_b = ana.circular_block_indices(300, 64, np.random.default_rng(np.random.SeedSequence([20261209, 0, 100])))
    assert np.array_equal(idx_a, idx_b), 'bootstrap indices must be seed-deterministic'
