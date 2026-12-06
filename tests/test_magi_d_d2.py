"""Unit tests for MAGI-D D2 orthogonal anchor and coupled residual."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from brain_moe_pinn.decoder import (
    CausalOrthogonalAnchor,
    CausalPCAChart,
    CoupledFactorResidual,
    EventHeteroscedasticScale,
    FactorStateSpaceDistribution,
    OrthogonalCoupledDecoder,
    OrthogonalStatefulDecoder,
    fit_stationary_factor_cov,
)


def _dense_factor_cov(B, Phi, Q, D, T):
    R = Phi.shape[0]
    Sigma = fit_stationary_factor_cov(Phi, Q)
    blocks = np.zeros((T, T, B.shape[0], B.shape[0]), dtype=np.float64)
    powers = [np.eye(R)]
    for k in range(1, T):
        powers.append(powers[-1] @ Phi)
    for t in range(T):
        for s in range(T):
            if t >= s:
                cov_f = powers[t - s] @ Sigma
            else:
                cov_f = Sigma @ powers[s - t].T
            blocks[t, s] = B @ cov_f @ B.T
        blocks[t, t] += np.diag(D)
    return blocks.transpose(0, 2, 1, 3).reshape(T * B.shape[0], T * B.shape[0])


def test_factor_kalman_matches_dense_gaussian():
    rng = np.random.default_rng(11)
    C, R, T = 3, 2, 9
    Phi = np.array([[0.55, 0.10], [-0.05, 0.35]])
    Q = np.array([[0.08, 0.01], [0.01, 0.05]])
    B = rng.standard_normal((C, R))
    d = np.array([0.3, 0.4, 0.2])
    Sigma = fit_stationary_factor_cov(Phi, Q)
    dist = FactorStateSpaceDistribution(
        mean=np.zeros((T, C)),
        diag_std=d,
        B=B,
        Phi=Phi,
        Q=Q,
        f0_cov=Sigma,
    )
    e = rng.standard_normal((T, C))
    ll = dist.log_prob_sequence(e)
    dense = _dense_factor_cov(B, Phi, Q, d * d, T)
    ref = multivariate_normal(mean=np.zeros(T * C), cov=dense, allow_singular=True).logpdf(e.reshape(-1))
    # Our likelihood is per-frame conditional; the sum must equal the dense joint.
    assert np.isclose(float(np.sum(ll)), float(ref), rtol=1e-7, atol=1e-7)


def test_factor_sampling_shapes_and_covariance():
    rng = np.random.default_rng(3)
    C, R, T = 4, 2, 6
    Phi = np.diag([0.5, 0.3])
    Q = np.diag([0.1, 0.05])
    B = rng.standard_normal((C, R))
    d = np.array([0.2, 0.3, 0.1, 0.25])
    Sigma = fit_stationary_factor_cov(Phi, Q)
    dist = FactorStateSpaceDistribution(
        mean=np.zeros((T, C)), diag_std=d, B=B, Phi=Phi, Q=Q, f0_cov=Sigma
    )
    samples = dist.sample_sequence(np.zeros((T, C)), rng=rng, num_samples=4000)
    assert samples.shape == (4000, T, C)
    assert np.isfinite(samples).all()
    emp0 = np.cov(samples[:, 0, :].T)
    ref0 = B @ Sigma @ B.T + np.diag(d * d)
    assert np.allclose(emp0, ref0, atol=0.15)


def test_orthogonal_anchor_strict_causality():
    rng = np.random.default_rng(5)
    C = 8
    y = rng.standard_normal((300, C))
    y[100:] += np.linspace(0, 3, C)[None, :]
    chart = CausalPCAChart(dim=3).fit(y[:150])
    y_std = chart.standardize(y)
    anchor = CausalOrthogonalAnchor(tau_grid=(2.0, 5.0, 10.0), kappa_grid=(1.0, 1.5)).fit(
        chart, y_std[:150], y_std[150:220], dt=0.5
    )
    from brain_moe_pinn.decoder import orthogonal_residual_std

    z = orthogonal_residual_std(chart, y_std)
    o1, _ = anchor.transform_sequence(z)
    z_mut = z.copy()
    z_mut[200:] += 50.0
    o2, _ = anchor.transform_sequence(z_mut)
    # The filter at t only uses z_t and earlier; frames < 200 must be identical.
    assert np.allclose(o1[:200], o2[:200], atol=0.0)
    assert np.isfinite(o1).all()


def test_event_scale_improves_joint_coverage_without_test_leakage():
    rng = np.random.default_rng(17)
    n, d = 600, 9
    sigma0 = np.eye(d) * 0.5
    base = rng.multivariate_normal(np.zeros(d), sigma0, size=n)
    q = rng.gamma(shape=2.0, scale=1.0, size=n)
    active = (rng.random(n) < 0.25).astype(np.float64)
    true_scale = np.clip(np.exp(0.2 + 0.6 * np.log1p(q) + 0.5 * active), 0.5, 4.0)
    errors = base * np.sqrt(true_scale)[:, None]
    scale = EventHeteroscedasticScale().fit(q[:300], active[:300], errors[:300], sigma0)
    scales = scale.scale(q[300:], active[300:])
    static = EventHeteroscedasticScale.scores(errors[300:], sigma0, np.ones(n - 300))
    fitted = EventHeteroscedasticScale.scores(errors[300:], sigma0, scales)
    assert fitted["joint90"] >= static["joint90"] - 0.02
    assert np.isfinite(fitted["nll"])
    assert fitted["mean_scale"] > 0.0


def _synthetic_world(seed=21, T=420, C=12, d=3):
    rng = np.random.default_rng(seed)
    dt = 0.5
    s = np.zeros((T, d))
    o = np.zeros((T, d))
    for t in range(1, T):
        o[t] = 0.995 * o[t - 1] + 0.015 * rng.standard_normal(d)
        s[t] = 0.65 * s[t - 1] + 0.35 * rng.standard_normal(d)
    W = rng.standard_normal((3 * d + 1, C)) * 0.5
    s_prev = np.vstack([s[:1], s[:-1]])
    F = np.concatenate([s, s_prev, o, np.ones((T, 1))], axis=1)
    drive = F @ W
    tau = np.linspace(0.7, 2.2, C)
    decay = np.exp(-dt / tau)
    r = np.zeros((T, C))
    r[0] = drive[0]
    for t in range(1, T):
        r[t] = decay * r[t - 1] + (1.0 - decay) * drive[t]
    y = r + 0.15 * rng.standard_normal((T, C))
    return y, s, o


def test_d2_decoders_fit_and_predict():
    y, s, o = _synthetic_world()
    T, C = y.shape
    fit_end, cal_end = 220, 330
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    from brain_moe_pinn.decoder import CausalHuberDecomposer

    huber = CausalHuberDecomposer().fit(x[:fit_end], cycle_frames=20)
    s_fast, o_slow = huber.transform(x)
    for cls in (OrthogonalStatefulDecoder, OrthogonalCoupledDecoder):
        dec = cls(rank_grid=(2, 4), temp_grid=(0.75, 1.0))
        dec.fit(
            chart,
            y_std[:fit_end], x[:fit_end], s_fast[:fit_end], o_slow[:fit_end],
            y_std[fit_end:cal_end], x[fit_end:cal_end], s_fast[fit_end:cal_end], o_slow[fit_end:cal_end],
            dt=0.5,
        )
        mean, _ = dec.predict_mean_sequence(
            chart, y_std[cal_end:], x[cal_end:], s_fast[cal_end:], o_slow[cal_end:],
            dt=0.5, s_prev_init=s_fast[cal_end - 1],
        )
        assert mean.shape == (T - cal_end, C)
        assert np.isfinite(mean).all()
        dist = dec.distribution(mean)
        ll = dist.log_prob_sequence(y_std[cal_end:], mean_seq=mean)
        assert np.isfinite(ll).all()
        assert np.mean(ll) < 0.0


def test_slow_variance_ratio_by_tau_varies_with_tau():
    rng = np.random.default_rng(7)
    T, C = 250, 6
    y = np.cumsum(0.1 * rng.standard_normal((T, C)), axis=0) + rng.standard_normal((T, C))
    chart = CausalPCAChart(dim=2).fit(y[:120])
    y_std = chart.standardize(y)
    anchor = CausalOrthogonalAnchor(tau_grid=(2.0, 20.0, 80.0), kappa_grid=(1.5,)).fit(
        chart, y_std[:120], y_std[120:180], dt=0.5
    )
    from brain_moe_pinn.decoder import orthogonal_residual_std

    z = orthogonal_residual_std(chart, y_std[180:])
    ratios = anchor.slow_variance_ratio_by_tau(z)
    vals = [ratios["tau_2"], ratios["tau_20"], ratios["tau_80"]]
    assert vals[0] > vals[1] > vals[2]


def test_factor_kalman_with_ar1_matches_dense_gaussian():
    rng = np.random.default_rng(13)
    C, R, T = 3, 2, 8
    Phi = np.array([[0.50, 0.08], [-0.04, 0.30]])
    Q = np.array([[0.09, 0.01], [0.01, 0.06]])
    B = rng.standard_normal((C, R))
    d = np.array([0.3, 0.35, 0.25])
    phi = np.array([0.85, 0.40, 0.70])
    stat_scale = np.sqrt(1.0 - phi * phi)
    Sigma = fit_stationary_factor_cov(Phi, Q)
    dist = FactorStateSpaceDistribution(
        mean=np.zeros((T, C)),
        diag_std=d,
        B=B,
        Phi=Phi,
        Q=Q,
        f0_cov=Sigma,
        ar1_phi=phi,
    )
    # Build linear map M such that e = M u where u ~ N(0, dense_u).
    M = np.zeros((T * C, T * C), dtype=np.float64)
    for t in range(T):
        for s in range(t + 1):
            weight = np.diag((phi ** (t - s)) / (stat_scale if s == 0 else 1.0))
            M[t * C : (t + 1) * C, s * C : (s + 1) * C] = weight
    dense_u = _dense_factor_cov(B, Phi, Q, d * d, T)
    dense_e = M @ dense_u @ M.T
    e = rng.standard_normal((T, C))
    ll = dist.log_prob_sequence(e)
    ref = multivariate_normal(mean=np.zeros(T * C), cov=dense_e, allow_singular=True).logpdf(e.reshape(-1))
    assert np.isclose(float(np.sum(ll)), float(ref), rtol=1e-6, atol=1e-6)

    samples = dist.sample_sequence(np.zeros((T, C)), rng=np.random.default_rng(19), num_samples=4000)
    assert samples.shape == (4000, T, C)
    assert np.isfinite(samples).all()


def test_event_scale_marginal90_uses_observation_basis():
    from brain_moe_pinn.decoder.c22_event_calibration import Z_90

    sigma0 = np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float64)
    errors = np.array([[1.0, -1.0], [2.0, 2.0], [0.5, 0.5]], dtype=np.float64)
    scales = np.array([1.0, 1.5, 0.5], dtype=np.float64)
    out = EventHeteroscedasticScale.scores(errors, sigma0, scales)
    expected = float(np.mean(np.abs(errors) / np.sqrt(scales[:, None] * np.diag(sigma0)[None, :]) <= Z_90))
    assert np.isclose(out["marginal90"], expected, atol=1e-12)
