"""NL3 preflight: exactness of the NL3 state-space generation machinery.

Synthetic only: every system is built here with fixed seeds (d=3 latent dims,
4000-20000 Monte-Carlo draws, 5000-frame OU worlds).  Nothing touches empirical
files.  The tests pin the sealed NL3 protocol's execution_preflight coverage:
posterior-predictive exactness, multi-step covariance recursion, radius-exact
rescale, sp recovery/NLL, innovation calibration, multi-step NLL, deterministic
stationary rollouts and bitwise causality.
"""
import numpy as np
import pytest

from experiments.magi_hg_round import nl3_statespace as n3
from experiments.magi_hg_round.nl2_analysis import acf
from experiments.magi_hg_round.nl2_statespace import (
    LGSSM, build_m1, kalman_filter, stationary_mean_cov)

FLOOR = 1e-6


def make_m1_lgssm(seed=0, d=3):
    """Stable m1-style LGSSM (H=I) with a non-diagonal process covariance."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d)) * 0.25
    A *= 0.85 / np.linalg.norm(A, 2)
    b = rng.standard_normal(d) * 0.03
    W = rng.standard_normal((d, d))
    Q = W @ W.T * 0.1 + np.eye(d) * 0.05
    R = np.diag(rng.uniform(0.15, 0.40, d))
    return {'A': A, 'b': b, 'Q': Q, 'R': R}, rng


def simulate_lgssm(model, n, rng):
    """Draw a trajectory from the LGSSM starting at its stationary distribution."""
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    m = F.shape[0]
    d = RR.shape[0]
    u = np.empty((n, m))
    u[0] = rng.multivariate_normal(model.mean0, model.cov0)
    for t in range(n - 1):
        u[t + 1] = F @ u[t] + c + rng.multivariate_normal(np.zeros(m), QQ)
    return u + rng.multivariate_normal(np.zeros(d), RR, size=n)


def posterior_pair(rng, d=3):
    """Well-conditioned posterior mean/covariance pair for the rollout origin."""
    mean = rng.standard_normal(d) * 0.2
    W = rng.standard_normal((d, d))
    cov = W @ W.T * 0.05 + np.eye(d) * 0.02
    return mean, (cov + cov.T) / 2.0


def mc_tolerances(moments, draws, sigma):
    """Six-sigma Monte-Carlo tolerances for a sample mean and covariance."""
    mean_tol = sigma * np.sqrt(np.diag(moments) / draws)
    cov_se = np.sqrt((np.outer(np.diag(moments), np.diag(moments)) + moments ** 2) / draws)
    return mean_tol, sigma * cov_se


@pytest.mark.parametrize('seed', [0, 1])
def test_conditional_rollout_matches_exact_propagated_moments(seed):
    params, _ = make_m1_lgssm(seed)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(100 + seed)
    mean0, cov0 = posterior_pair(rng)
    frames, draws = 3, 4000
    paths = n3.conditional_rollout_state_space(mean0, cov0, model, frames, draws,
                                               np.random.default_rng(200 + seed))
    assert paths.shape == (draws, frames, 3)
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    mu = F @ mean0 + c
    P = F @ cov0 @ F.T + QQ
    for t in range(frames):
        if t > 0:
            mu = F @ mu + c
            P = F @ P @ F.T + QQ
        x_mean = H @ mu
        x_cov = H @ P @ H.T + RR
        sample = paths[:, t, :]
        mean_tol, cov_tol = mc_tolerances(x_cov, draws, 6.0)
        assert np.all(np.abs(sample.mean(axis=0) - x_mean) <= mean_tol), f'mean frame {t}'
        sample_cov = np.cov(sample, rowvar=False)
        assert np.all(np.abs(sample_cov - x_cov) <= cov_tol), f'covariance frame {t}'


def test_conditional_rollout_rng_consumption_is_per_draw_outer():
    params, _ = make_m1_lgssm(2)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(300)
    mean0, cov0 = posterior_pair(rng)
    frames, draws = 2, 4
    m = model.F.shape[0]
    d = model.RR.shape[0]
    paths = n3.conditional_rollout_state_space(mean0, cov0, model, frames, draws,
                                               np.random.default_rng(np.random.SeedSequence([7, 3])))
    # exact replay: one state draw, then per frame (process, measurement) inside a draw loop
    rng_replay = np.random.default_rng(np.random.SeedSequence([7, 3]))
    replay = np.empty_like(paths)
    for k in range(draws):
        u = rng_replay.multivariate_normal(mean0, cov0)
        for t in range(frames):
            u = model.F @ u + model.c + rng_replay.multivariate_normal(np.zeros(m), model.QQ)
            x = model.H @ u
            x = x + rng_replay.multivariate_normal(np.zeros(d), model.RR)
            replay[k, t] = x
    assert np.array_equal(paths, replay), 'rng must be consumed draw-outer, frame-inner'
    # a frame-outer consumption order produces a different ensemble
    rng_alt = np.random.default_rng(np.random.SeedSequence([7, 3]))
    alt = np.empty_like(paths)
    for k in range(draws):
        u = rng_alt.multivariate_normal(mean0, cov0)
        for t in range(frames):
            nu = rng_alt.multivariate_normal(np.zeros(d), model.RR)
            eps = rng_alt.multivariate_normal(np.zeros(m), model.QQ)
            u = model.F @ u + model.c + eps
            alt[k, t] = model.H @ u + nu
    assert not np.array_equal(paths, alt)


@pytest.mark.parametrize('seed', [2, 3])
def test_multistep_state_space_moments_match_long_simulation(seed):
    params, _ = make_m1_lgssm(seed)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(400 + seed)
    mean0, cov0 = posterior_pair(rng)
    horizons = (1, 2, 3, 5)
    draws = 20000
    exact = {h: n3.multistep_state_space(mean0, cov0, model, h) for h in horizons}
    m = model.F.shape[0]
    d = model.RR.shape[0]
    u = rng.multivariate_normal(mean0, cov0, size=draws)
    x = np.empty((draws, max(horizons), d))
    for t in range(max(horizons)):
        u = u @ model.F.T + model.c + rng.multivariate_normal(np.zeros(m), model.QQ, size=draws)
        x[:, t, :] = u @ model.H.T + rng.multivariate_normal(np.zeros(d), model.RR, size=draws)
    for h in horizons:
        mu, P = exact[h]
        sample = x[:, h - 1, :]
        mean_tol, cov_tol = mc_tolerances(P, draws, 6.0)
        assert np.all(np.abs(sample.mean(axis=0) - mu) <= mean_tol), f'mean horizon {h}'
        assert np.all(np.abs(np.cov(sample, rowvar=False) - P) <= cov_tol), f'cov horizon {h}'


def test_radius_rescale_m0_is_exact():
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    A = 1.05 * rot
    radius = float(np.abs(np.linalg.eigvals(A)).max())
    assert radius > n3.RADIUS_CAP
    scaled, reported, capped = n3.rescale_radius_m0(A, n3.RADIUS_CAP)
    assert capped and reported == pytest.approx(radius, rel=0, abs=1e-15)
    new_radius = float(np.abs(np.linalg.eigvals(scaled)).max())
    assert abs(new_radius - n3.RADIUS_CAP) <= 1e-12
    c = n3.RADIUS_CAP / radius
    before = np.sort_complex(np.linalg.eigvals(A))
    after = np.sort_complex(np.linalg.eigvals(scaled))
    assert np.abs(after - c * before).max() <= 1e-10
    # inside the cap the matrix is returned unchanged and flagged
    small = 0.5 * rot
    kept, r_small, capped_small = n3.rescale_radius_m0(small, n3.RADIUS_CAP)
    assert not capped_small
    assert np.array_equal(kept, small)
    assert r_small == pytest.approx(0.5, rel=0, abs=1e-12)


def test_radius_rescale_companion_eigenvalues_scale_exactly():
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    A1 = 1.03 * rot
    A2 = 0.05 * np.eye(3)
    companion = n3.companion_matrix(A1, A2)
    radius = float(np.abs(np.linalg.eigvals(companion)).max())
    assert radius > n3.RADIUS_CAP
    A1s, A2s, reported, capped = n3.rescale_radius_companion(A1, A2, n3.RADIUS_CAP)
    assert capped and reported == pytest.approx(radius, rel=0, abs=1e-15)
    before = np.sort_complex(np.linalg.eigvals(companion))
    after = np.sort_complex(np.linalg.eigvals(n3.companion_matrix(A1s, A2s)))
    c = n3.RADIUS_CAP / radius
    assert np.abs(after - c * before).max() <= 1e-10
    new_radius = float(np.abs(np.linalg.eigvals(n3.companion_matrix(A1s, A2s))).max())
    assert abs(new_radius - n3.RADIUS_CAP) <= 1e-12
    # the scaling law itself: A1 -> c A1, A2 -> c^2 A2
    assert np.array_equal(A1s, c * A1)
    assert np.array_equal(A2s, (c * c) * A2)
    # inside the cap the pair is returned unchanged
    kept1, kept2, _, capped_small = n3.rescale_radius_companion(0.5 * rot, 0.02 * np.eye(3), n3.RADIUS_CAP)
    assert not capped_small
    assert np.array_equal(kept1, 0.5 * rot)
    assert np.array_equal(kept2, 0.02 * np.eye(3))


@pytest.mark.parametrize('seed,phi,mu,sigma2', [
    (0, 0.85, np.array([1.0, -0.5, 2.0]), np.array([0.5, 0.2, 0.8])),
    (1, 0.30, np.array([0.0, 1.0, -2.0]), np.array([1.0, 0.5, 0.3])),
])
def test_sp_fit_recovers_ou_world(seed, phi, mu, sigma2):
    truth = {'mu': mu, 'phi': np.full(3, phi), 'sigma2': sigma2}
    x = n3.simulate_sp(truth, 5000, 0, np.random.default_rng(500 + seed))
    fit = n3.fit_sp(x, FLOOR)
    assert np.abs(fit['mu'] - mu).max() < 0.25
    assert np.abs(fit['phi'] - phi).max() < 0.05
    assert np.abs(fit['sigma2'] / sigma2 - 1.0).max() < 0.08


def test_sp_frame_nll_matches_direct_gaussian():
    rng = np.random.default_rng(600)
    x = rng.standard_normal((200, 3)).cumsum(axis=0) * 0.05
    sp = {'mu': np.array([0.1, -0.2, 0.3]), 'phi': np.array([0.6, 0.4, 0.8]),
          'sigma2': np.array([0.2, 0.3, 0.15])}
    nll = n3.sp_frame_nll(x, sp)
    manual = np.empty(len(x) - 1)
    half = 0.5 * 3 * np.log(2.0 * np.pi) + 0.5 * float(np.log(sp['sigma2']).sum())
    for t in range(len(x) - 1):
        e = x[t + 1] - sp['mu'] - sp['phi'] * (x[t] - sp['mu'])
        manual[t] = half + 0.5 * float(np.sum(e * e / sp['sigma2']))
    assert np.abs(nll - manual).max() < 1e-12


def test_innovation_moments_calibration_and_alignment():
    params, _ = make_m1_lgssm(4)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(700)
    x = simulate_lgssm(model, 3000, rng)
    moments = n3.innovation_moments(x, model)
    assert moments['innovation'].shape == (len(x) - 1, 3)
    assert abs(float(moments['nis'].mean()) - 3.0) < 0.2, 'NIS must be chi2_3 in mean under the true model'
    wh = moments['whitened']
    lag1 = acf(wh, 1)[0]
    assert np.abs(lag1).max() < 0.1, 'whitened innovations must be serially uncorrelated'
    # whitening consistency: nis == ||S^{-1/2} r||^2
    assert np.abs(moments['nis'] - np.einsum('ij,ij->i', wh, wh)).max() < 1e-10
    # innovation[t] = x[t+1] - H(F filt_mean[t] + c), recomputed bitwise
    filt = moments['filter']
    for t in (0, 1, 2, 1500, 2998):
        direct = x[t + 1] - model.H @ (model.F @ filt.filt_mean[t] + model.c)
        assert np.array_equal(moments['innovation'][t], direct), f'innovation frame {t}'


def test_multistep_nll_matches_direct_gaussian():
    params, _ = make_m1_lgssm(5)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(800)
    x = simulate_lgssm(model, 40, rng)
    ell = np.random.default_rng(801).standard_normal(3)
    m0 = n3.fit_m0_nl3(x, 1e-3, FLOOR)
    for h in (1, 3, 6):
        mu, P = n3.multistep_m0(x[10], m0, h)
        target = ell
        got = n3.multistep_nll(target, mu, P)
        e = target - mu
        L = np.linalg.cholesky(P)
        y = np.linalg.solve(L, e)
        direct = 0.5 * 3 * np.log(2.0 * np.pi) + float(np.log(np.diag(L)).sum()) + 0.5 * float(y @ y)
        assert abs(got - direct) < 1e-9, f'horizon {h}'


def test_stationary_rollout_deterministic_start_and_reproducibility():
    params, _ = make_m1_lgssm(6)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(900)
    x = simulate_lgssm(model, 400, rng)
    m0 = n3.fit_m0_nl3(x, 1e-3, FLOOR)
    m0h = n3.fit_m0h_nl3(x, 1e-3, FLOOR)
    sp = n3.fit_sp(x, FLOOR)
    frames, burn = 20, 0
    mean_m0, _ = stationary_mean_cov(m0['A'], m0['b'], m0['Q'])
    d = 3
    comp_c = np.concatenate((m0h['b'], np.zeros(d)))
    comp_Q = np.zeros((2 * d, 2 * d))
    comp_Q[:d, :d] = m0h['Q']
    mean_comp, _ = stationary_mean_cov(n3.companion_matrix(m0h['A1'], m0h['A2']), comp_c, comp_Q)
    # burn=0 keeps the full path: frame 0 is the deterministic stationary mean
    out_m0 = n3.stationary_rollout_m0(m0, frames, burn, np.random.default_rng(1))
    assert np.array_equal(out_m0[0], mean_m0)
    out_m0h = n3.stationary_rollout_m0h(m0h, frames, burn, np.random.default_rng(1))
    assert np.array_equal(out_m0h[0], mean_comp[:d])
    out_sp = n3.stationary_rollout_sp(sp, frames, burn, np.random.default_rng(1))
    assert np.array_equal(out_sp[0], sp['mu'])
    zero_R = LGSSM(model.F, model.c, model.QQ, model.H, np.zeros((d, d)), model.mean0, model.cov0)
    out_ss = n3.stationary_rollout_state_space(zero_R, frames, burn, np.random.default_rng(1))
    assert np.array_equal(out_ss[0], model.mean0)
    # same seed bitwise, different seed different, all finite with burn-in
    for maker in (lambda r: n3.stationary_rollout_m0(m0, 15, 5, r),
                  lambda r: n3.stationary_rollout_m0h(m0h, 15, 5, r),
                  lambda r: n3.stationary_rollout_sp(sp, 15, 5, r),
                  lambda r: n3.stationary_rollout_state_space(model, 15, 5, r)):
        a = maker(np.random.default_rng(np.random.SeedSequence([11, 4])))
        b = maker(np.random.default_rng(np.random.SeedSequence([11, 4])))
        c = maker(np.random.default_rng(np.random.SeedSequence([11, 5])))
        assert np.array_equal(a, b)
        assert not np.array_equal(a, c)
        assert np.isfinite(a).all()


def test_filter_prefix_causality_feeds_conditional_rollout():
    params, _ = make_m1_lgssm(7)
    model = build_m1(params, FLOOR)
    rng = np.random.default_rng(1000)
    x = simulate_lgssm(model, 200, rng)
    full = kalman_filter(x, model)
    cuts = (64, 128)
    for cut in cuts:
        trunc = kalman_filter(x[:cut], model)
        assert np.array_equal(full.filt_mean[:cut], trunc.filt_mean)
        assert np.array_equal(full.filt_cov[:cut], trunc.filt_cov)
        assert np.array_equal(full.pred_mean[:cut], trunc.pred_mean)
        assert np.array_equal(full.pred_cov[:cut], trunc.pred_cov)
        assert np.array_equal(full.frame_nll[:cut - 1], trunc.frame_nll)
    origin, frames, draws = 60, 5, 4
    r_full = np.random.default_rng(np.random.SeedSequence([31, 2]))
    r_cut = np.random.default_rng(np.random.SeedSequence([31, 2]))
    p_full = n3.conditional_rollout_state_space(full.filt_mean[origin], full.filt_cov[origin], model,
                                                frames, draws, r_full)
    trunc64 = kalman_filter(x[:64], model)
    p_cut = n3.conditional_rollout_state_space(trunc64.filt_mean[origin], trunc64.filt_cov[origin], model,
                                               frames, draws, r_cut)
    assert np.array_equal(p_full, p_cut), 'rollout must be a pure function of the prefix filter posterior'
