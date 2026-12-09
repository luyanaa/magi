"""NL3 preflight: generation/assimilation/decode machinery against brute force.

Synthetic only (fixed seeds): a 3-dimensional chart latent with 5 probe
channels, a small m1 LGSSM, and hand-built black-window scenarios.  Pins the
sealed execution_preflight coverage for the probe observation operator, exact
partial assimilation, black-window coasting/recovery, the freeze/decode chain,
margin signs and seed reproduction.
"""
import types

import numpy as np
import pytest

from experiments.magi_hg_round import nl3_generation as gen
from experiments.magi_hg_round import nl3_statespace as n3
from experiments.magi_hg_round.nl0_residual_diagnostics import _Affine
from experiments.magi_hg_round.nl1_chart import decode_rollout, fit_chart
from experiments.magi_hg_round.nl2_statespace import (
    augmented_system, build_m1, kalman_filter)
from experiments.magi_hg_round.nl3_analysis import ARMS, evaluate_margins

FLOOR = 1e-6
BASE_SEED = 20261210


def make_chart(seed=0, n=400, latent_dim=3, n_probes=5, context_dim=5):
    """Fit-only chart on synthetic data, with a fixed readout/observation noise."""
    rng = np.random.default_rng(seed)
    protocol = {'chart': {'latent_dimension': latent_dim, 'scale_floor': 1e-6,
                          'pca_resolution_relative': 1e-12, 'ridge_relative': 1e-3}}
    context = rng.standard_normal((n, context_dim))
    probes = rng.standard_normal((n, n_probes))
    chart = fit_chart(context, probes, protocol)
    return chart, chart.latent(context)


def make_m1_world(seed=0, d=3):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d)) * 0.25
    A *= 0.85 / np.linalg.norm(A, 2)
    b = rng.standard_normal(d) * 0.03
    W = rng.standard_normal((d, d))
    Q = W @ W.T * 0.1 + np.eye(d) * 0.05
    R = np.diag(rng.uniform(0.15, 0.40, d))
    return {'A': A, 'b': b, 'Q': Q, 'R': R}, rng


def simulate_lgssm(model, n, rng):
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    m = F.shape[0]
    d = RR.shape[0]
    u = np.empty((n, m))
    u[0] = rng.multivariate_normal(model.mean0, model.cov0)
    for t in range(n - 1):
        u[t + 1] = F @ u[t] + c + rng.multivariate_normal(np.zeros(m), QQ)
    return u + rng.multivariate_normal(np.zeros(d), RR, size=n)


def test_probe_observation_operator_algebra():
    rng = np.random.default_rng(1)
    d, p = 3, 5
    readout = _Affine(center=rng.standard_normal(d) * 0.3,
                      scale=rng.uniform(0.5, 2.0, d),
                      intercept=rng.standard_normal(p) * 0.4,
                      weight=rng.standard_normal((d, p)) * 0.5)
    chart = types.SimpleNamespace(readout=readout)
    M, beta = gen.probe_observation_operator(chart)
    assert M.shape == (d, p) and beta.shape == (p,)
    x = rng.standard_normal((17, d)) * 1.5
    direct = readout(x)
    composed = beta + x @ M
    assert np.abs(direct - composed).max() <= 1e-12
    assert np.isfinite(M).all() and np.isfinite(beta).all()


def brute_force_probe_prediction(model, x, probe, M, beta, obs_var, even, t, W):
    """Dense-joint-Gaussian conditioning of u_{t+W} on all context and probe frames.

    Conditioning set: context observations x_0..x_{t+W-1} and even probe channels
    at frames t..t+W-1.  Returns beta + (H E[u_{t+W}]) M, the predictive probe
    mean the sequential assimilation must reproduce.
    """
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    m = F.shape[0]
    d = RR.shape[0]
    T = t + W
    mu = np.empty((T + 1, m))
    cov = np.empty((T + 1, m, m))
    mu[0], cov[0] = model.mean0, model.cov0
    for r in range(1, T + 1):
        mu[r] = F @ mu[r - 1] + c
        cov[r] = F @ cov[r - 1] @ F.T + QQ
        cov[r] = (cov[r] + cov[r].T) / 2.0

    def cross_uu(s, r):
        if s >= r:
            return np.linalg.matrix_power(F, s - r) @ cov[r]
        return cross_uu(r, s).T

    context_frames = np.arange(T)
    k = len(even)
    n = m + T * d + W * k
    mean = np.zeros(n)
    joint = np.zeros((n, n))
    mean[:m] = mu[T]
    joint[:m, :m] = cov[T]
    for i, s in enumerate(context_frames):
        sl = slice(m + i * d, m + (i + 1) * d)
        mean[sl] = mu[s]
        block = cross_uu(T, s) @ H.T
        joint[:m, sl] = block
        joint[sl, :m] = block.T
        for j, r in enumerate(context_frames):
            sl2 = slice(m + j * d, m + (j + 1) * d)
            block = H @ cross_uu(s, r) @ H.T + (RR if s == r else 0.0)
            joint[sl, sl2] = block
    off = m + T * d
    for i, s in enumerate(range(t, t + W)):
        sl = slice(off + i * k, off + (i + 1) * k)
        mean[sl] = beta[even] + (H @ mu[s]) @ M[:, even]
        block = cross_uu(T, s) @ H.T @ M[:, even]
        joint[:m, sl] = block
        joint[sl, :m] = block.T
        for j, r in enumerate(context_frames):
            sl2 = slice(m + j * d, m + (j + 1) * d)
            block = (H @ cross_uu(r, s) @ H.T) @ M[:, even]
            joint[sl2, sl] = block
            joint[sl, sl2] = block.T
        for j, r in enumerate(range(t, t + W)):
            sl2 = slice(off + j * k, off + (j + 1) * k)
            block = M[:, even].T @ (H @ cross_uu(s, r) @ H.T) @ M[:, even]
            if s == r:
                block = block + np.diag(obs_var[even])
            joint[sl, sl2] = block
    observed = np.concatenate((x[context_frames].ravel(), probe[t:T][:, even].ravel()))
    joint_oo = joint[m:, m:]
    latent_cond = mean[:m] + joint[:m, m:] @ np.linalg.solve(joint_oo, observed - mean[m:])
    return beta + (H @ latent_cond) @ M


def test_assimilate_window_matches_dense_joint_conditioning():
    params, rng = make_m1_world(2)
    model = build_m1(params, FLOOR)
    x = simulate_lgssm(model, 40, rng)
    filt = kalman_filter(x, model)
    n_probes = 5
    even = np.arange(0, n_probes, 2)
    rng_m = np.random.default_rng(3)
    M = rng_m.standard_normal((3, n_probes)) * 0.3
    beta = rng_m.standard_normal(n_probes) * 0.2
    obs_var = rng_m.uniform(0.1, 0.4, n_probes)
    probe = beta + x @ M + np.sqrt(obs_var) * rng_m.standard_normal((len(x), n_probes))
    t, W = 5, 3
    pred, nis = gen.assimilate_window(None, 'm1', {'m1': filt}, {'m1': model}, x, probe,
                                      M, beta, obs_var, even, t, W, FLOOR)
    expected = brute_force_probe_prediction(model, x, probe, M, beta, obs_var, even, t, W)
    assert np.abs(pred - expected).max() < 1e-8
    assert np.isfinite(nis) and nis >= 0.0
    # the probe channel must actually enter: a context-only prediction differs
    context_only = brute_force_probe_prediction(model, x, probe, M, beta, obs_var,
                                                np.array([], dtype=int), t, W)
    assert np.abs(context_only - pred).max() > 1e-3


def test_black_window_coasting_matches_exact_propagation():
    params, rng = make_m1_world(4)
    model = build_m1(params, FLOOR)
    x = simulate_lgssm(model, 80, rng)
    filt = kalman_filter(x, model)
    t0, L, recovery_frames = 20, 5, 6
    out = gen.black_window_state_space(filt, model, x, t0, L, recovery_frames)
    mu_x, _ = n3.multistep_state_space(filt.filt_mean[t0], filt.filt_cov[t0], model, L)
    expected = float(np.linalg.norm(mu_x - x[t0 + L]) / np.sqrt(3))
    assert abs(out['sync_loss'] - expected) < 1e-12
    lo = max(0, t0 - 15)
    baseline = float(np.mean([np.linalg.norm(filt.filt_mean[tau] - x[tau]) / np.sqrt(3)
                              for tau in range(lo, t0 + 1)]))
    assert abs(out['baseline_error'] - baseline) < 1e-12
    assert len(out['post_error']) == recovery_frames
    # independent sequential recursion over the open-loop covariance: the
    # resumed measurement updates must use the coasted (not the filtered) P
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    mu = np.array(filt.filt_mean[t0])
    P = np.array(filt.filt_cov[t0])
    for _ in range(L):
        mu = F @ mu + c
        P = F @ P @ F.T + QQ
        P = (P + P.T) / 2.0
    # one more time update beyond the coasted state at t0+L: the first resumed
    # measurement at t0+L+1 must be scored against the correct one-step prior
    mu = F @ mu + c
    P = F @ P @ F.T + QQ
    P = (P + P.T) / 2.0
    post = []
    for k in range(recovery_frames):
        frame = t0 + L + 1 + k
        if frame >= len(x):
            break
        S = H @ P @ H.T + RR
        K = P @ H.T @ np.linalg.inv(S)
        mu = mu + K @ (x[frame] - H @ mu)
        IKH = np.eye(3) - K @ H
        P = IKH @ P @ IKH.T + K @ RR @ K.T
        P = (P + P.T) / 2.0
        post.append(float(np.linalg.norm(H @ mu - x[frame]) / np.sqrt(3)))
        mu = F @ mu + c
        P = F @ P @ F.T + QQ
        P = (P + P.T) / 2.0
    assert np.abs(out['post_error'] - np.array(post)).max() < 1e-10


def _black_window_stub(frames=40):
    filt = types.SimpleNamespace(filt_mean=np.ones((frames, 1)),
                                 filt_cov=np.zeros((frames, 1, 1)))
    model = types.SimpleNamespace(F=np.zeros((1, 1)), c=np.zeros(1), QQ=np.zeros((1, 1)),
                                  H=np.ones((1, 1)), RR=np.ones((1, 1)))
    return filt, model


def test_black_window_recovery_epsilon_rule():
    frames, t0, L, recovery_frames = 40, 20, 3, 6
    filt, model = _black_window_stub(frames)
    # baseline error is exactly 1 (stub mean 1, truth 0); threshold = 1.5
    latent = np.zeros((frames, 1))
    latent[t0 + L] = 0.3
    latent[t0 + L + 1:t0 + L + 4, 0] = [2.0, 2.0, 0.5]
    out = gen.black_window_state_space(filt, model, latent, t0, L, recovery_frames)
    assert out['recovery_time'] == 3
    assert np.array_equal(out['post_error'][:3], np.array([2.0, 2.0, 0.5]))
    assert np.isfinite(out['sync_loss'])
    # never crossing the threshold: recovery saturates at the window length
    latent2 = np.zeros((frames, 1))
    latent2[t0 + L + 1:t0 + L + 1 + recovery_frames, 0] = 2.0
    out2 = gen.black_window_state_space(filt, model, latent2, t0, L, recovery_frames)
    assert out2['recovery_time'] == recovery_frames
    assert np.all(out2['post_error'] > 1.5 * out2['baseline_error'])
    # a frame that meets the threshold later shifts the recovery index
    latent3 = latent2.copy()
    latent3[t0 + L + 1 + 4, 0] = 0.2
    out3 = gen.black_window_state_space(filt, model, latent3, t0, L, recovery_frames)
    assert out3['recovery_time'] == 5


def synthetic_fits(chart, latent_fit):
    """Six-arm fit bundle with hand-set state-space params (no EM needed)."""
    A = 0.9 * np.array([[0.96, -0.10, 0.05], [0.10, 0.94, -0.08], [-0.05, 0.08, 0.95]])
    b = np.array([0.02, -0.01, 0.015])
    fit = types.SimpleNamespace()
    fit.m0 = n3.fit_m0_nl3(latent_fit, 1e-3, FLOOR)
    fit.m0h = n3.fit_m0h_nl3(latent_fit, 1e-3, FLOOR)
    fit.sp = n3.fit_sp(latent_fit, FLOOR)
    fit.m1 = {'A': A, 'b': b, 'Q': 0.04 * np.eye(3), 'R': 0.25 * np.eye(3)}
    fit.m2 = {'A': A, 'b': b, 'rho': 0.4, 'Qs': 0.04 * np.eye(3),
              'Qw': 0.03 * np.eye(3), 'R': 0.25 * np.eye(3)}
    fit.m3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in fit.m2.items()}
    return fit


def synthetic_score(seed=5, n=120):
    """AR(1) latent score phase in chart units."""
    rng = np.random.default_rng(seed)
    A = 0.9 * np.array([[0.96, -0.10, 0.05], [0.10, 0.94, -0.08], [-0.05, 0.08, 0.95]])
    b = np.array([0.02, -0.01, 0.015])
    x = np.empty((n, 3))
    x[0] = rng.standard_normal(3)
    for t in range(n - 1):
        x[t + 1] = A @ x[t] + b + 0.2 * rng.standard_normal(3)
    return x


def conditional_proto():
    return {'base_seed': BASE_SEED,
            'information': {'score_frames': [1000, 1300]},
            'evaluation': {'conditional_generation': {'frames': 12, 'draws': 3}},
            'estimation': {'em': {'eigenvalue_floor': FLOOR}}}


def test_freeze_conditional_decode_chain_determinism():
    chart, latent_fit = make_chart(seed=0)
    fit = synthetic_fits(chart, latent_fit)
    latent_score = synthetic_score()
    models = {'m1': build_m1(fit.m1, FLOOR),
              'm2': augmented_system(fit.m2, FLOOR),
              'm3': augmented_system(fit.m3, FLOOR)}
    filts = {arm: kalman_filter(latent_score, models[arm]) for arm in models}
    proto = conditional_proto()
    origins = np.array([1005, 1060])
    first = gen.freeze_conditional(fit, chart, filts, latent_score, origins, proto, 0)
    second = gen.freeze_conditional(fit, chart, filts, latent_score, origins, proto, 0)
    assert set(first) == set(ARMS)
    for arm in ARMS:
        assert len(first[arm]) == len(origins)
        for row_a, row_b in zip(first[arm], second[arm]):
            assert row_a['paths'].shape == (3, 12, 5)
            assert np.isfinite(row_a['paths']).all()
            assert np.array_equal(row_a['paths'], row_b['paths']), f'{arm} decode determinism'
        assert not np.array_equal(first[arm][0]['paths'], first[arm][1]['paths']), f'{arm} origins must differ'
    # the decoded chain is exactly rollout -> readout -> shared observation noise
    rng_manual = gen.rollout_rng(BASE_SEED, 0, ARMS.index('m1'), 0, int(origins[0]))
    latent_paths = gen.conditional_latent_paths(fit, 'm1', filts, latent_score,
                                                int(origins[0]) - 1000, 12, 3, FLOOR, rng_manual)
    manual = decode_rollout(chart, latent_paths, rng_manual)
    assert np.array_equal(manual, first['m1'][0]['paths'])
    # observation noise contributes: readout alone is not the frozen path
    assert not np.array_equal(chart.readout(latent_paths.reshape(-1, 3)).reshape(3, 12, 5),
                              first['m1'][0]['paths'])


def test_evaluate_margins_sign_convention():
    n = 30
    series = {arm: np.full(n, 2.0) for arm in ARMS}
    series['m1'] = np.zeros(n)
    origins = np.arange(5, 25)
    out = evaluate_margins(series, origins, d=8)
    # negative nll is better: positive margin means the first arm wins
    assert out['margins']['m1_over_m0'] == pytest.approx(2.0 / 8)
    assert out['margins']['m0_over_m1'] == pytest.approx(-2.0 / 8)
    assert out['margins']['m1_over_m2'] == pytest.approx(2.0 / 8)
    assert out['frame_count'] == len(origins)
    assert out['mean_nll_per_dim']['m1'] == 0.0
    # m0h entry at scored origin t is the series value at t-1
    shifted = {arm: np.arange(n, dtype=float) for arm in ARMS}
    out_shift = evaluate_margins(shifted, origins, d=1)
    assert out_shift['margins']['m0_over_m0h'] == pytest.approx(-1.0)
    assert np.array_equal(out_shift['per_frame']['m0h'], shifted['m0h'][origins - 1])


def test_rollout_seed_reproduction():
    a = gen.rollout_rng(BASE_SEED, 0, 2, 1, 0)
    b = gen.rollout_rng(BASE_SEED, 0, 2, 1, 0)
    draw_a = a.standard_normal((10, 3))
    draw_b = b.standard_normal((10, 3))
    assert np.array_equal(draw_a, draw_b)
    for args in ((BASE_SEED, 0, 2, 2, 0),      # rollout kind
                 (BASE_SEED, 0, 3, 1, 0),      # arm index
                 (BASE_SEED, 1, 2, 1, 0),      # fish index
                 (BASE_SEED, 0, 2, 1, 7)):     # origin
        other = gen.rollout_rng(*args)
        assert not np.array_equal(draw_a, other.standard_normal((10, 3))), args
