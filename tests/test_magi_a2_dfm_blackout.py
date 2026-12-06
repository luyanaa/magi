"""Focused contract tests for the A2 matched-DFM blackout benchmark.

These tests use synthetic data only (no Dev-41 / Virgin-93 reads) and are intentionally
cheap: they verify the innovation-form DFM Kalman filter against a full-state KF
reference, including missing frames, and they check the D8.1 phase/schedule contract.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
for _p in (REPO_ROOT, ROUND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import DynamicFactorModelBaseline  # noqa: E402
import a2_dfm_blackout as a2  # noqa: E402


def _synthetic_dfm_series(T: int = 180, C: int = 6, k: int = 2, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    L, _ = np.linalg.qr(rng.normal(size=(C, k)))
    A = np.diag(np.linspace(0.88, 0.72, k))
    b = rng.normal(scale=0.05, size=k)
    Lf = rng.normal(scale=0.08, size=(k, k))
    phi = rng.uniform(0.35, 0.85, size=C)
    sig = rng.uniform(0.05, 0.14, size=C)
    mu = rng.normal(scale=0.1, size=C)

    f = np.zeros((T, k), dtype=np.float64)
    e = np.zeros((T, C), dtype=np.float64)
    f[0] = rng.normal(scale=0.3, size=k)
    e[0] = rng.normal(scale=0.1, size=C)
    for t in range(1, T):
        f[t] = A @ f[t - 1] + b + rng.normal(size=k) @ Lf.T
        e[t] = phi * e[t - 1] + rng.normal(size=C) * sig
    return mu[None, :] + f @ L.T + e


def _full_state_kf_moments(
    dfm: DynamicFactorModelBaseline,
    y: np.ndarray,
    observe: np.ndarray,
    init_state,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reference full-state KF over [f; e] with the exact DFM observation model."""
    L = np.asarray(dfm.C_load_, dtype=np.float64)
    A = np.asarray(dfm.A_f_, dtype=np.float64)
    b = np.asarray(dfm.b_f_, dtype=np.float64)
    phi = np.asarray(dfm.phi_e_, dtype=np.float64)
    scale = float(dfm.temp_)
    Qf = np.asarray(dfm.L_f_, dtype=np.float64) @ np.asarray(dfm.L_f_, dtype=np.float64).T * scale**2
    qe = (np.asarray(dfm.sig_e_, dtype=np.float64) * scale) ** 2
    mu = np.asarray(dfm.mu_, dtype=np.float64)

    k, C = L.shape[1], L.shape[0]
    F = np.zeros((k + C, k + C), dtype=np.float64)
    F[:k, :k] = A
    F[k:, k:] = np.diag(phi)
    c = np.concatenate([b, np.zeros(C, dtype=np.float64)])
    Q = np.zeros((k + C, k + C), dtype=np.float64)
    Q[:k, :k] = Qf
    Q[k:, k:] = np.diag(qe)
    H = np.concatenate([L, np.eye(C)], axis=1)

    z = np.concatenate([init_state.m_f, init_state.m_e])
    P_fe = init_state.X @ init_state.Y.T
    P_ee = init_state.U @ init_state.U.T + np.diag(init_state.d)
    Pz = np.block([[init_state.P_ff, P_fe], [P_fe.T, P_ee]])

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(1, y.shape[0]):
        z = F @ z + c
        Pz = F @ Pz @ F.T + Q
        Pz = 0.5 * (Pz + Pz.T)
        my = mu + H @ z
        var = np.maximum(np.diag(H @ Pz @ H.T), 1e-12)
        out.append((my, var))
        if bool(observe[t]):
            S = 0.5 * (H @ Pz @ H.T + (H @ Pz @ H.T).T) + 1e-10 * np.eye(C)
            K = Pz @ H.T @ np.linalg.inv(S)
            z = z + K @ (y[t] - mu - H @ z)
            IKH = np.eye(k + C) - K @ H
            Pz = IKH @ Pz @ IKH.T
            Pz = 0.5 * (Pz + Pz.T)
    return out


def test_innovation_kf_matches_full_state_kf_with_missing_frames():
    y = _synthetic_dfm_series(T=180, C=6, k=2, seed=123)
    fit_end, cal_end = 100, 140
    dfm = DynamicFactorModelBaseline(rank=2).fit(
        y[:fit_end], y[fit_end:cal_end], step_frames=5, seed=7
    )
    kf = a2._DFMInnovationKF(dfm)
    state = kf.initial_state(y[0])

    observe = np.ones(y.shape[0], dtype=bool)
    observe[20:35] = False
    observe[60:63] = False

    ours: list[tuple[np.ndarray, np.ndarray]] = []
    cur = state
    for t in range(1, y.shape[0]):
        cur = kf.propagate(cur)
        my, var = kf.predictive_moments(cur, np.zeros(kf.C, dtype=np.float64))
        ours.append((my, var))
        if observe[t]:
            cur, _ = kf.update(cur, y[t])

    ref = _full_state_kf_moments(dfm, y, observe, state)
    assert len(ours) == len(ref)
    for (my_a, var_a), (my_b, var_b) in zip(ours, ref):
        assert np.allclose(my_a, my_b, atol=1e-6, rtol=1e-5)
        assert np.allclose(var_a, var_b, atol=1e-6, rtol=1e-5)


def test_dfm_covariance_grows_in_blackout_and_contracts_on_update():
    y = _synthetic_dfm_series(T=150, C=5, k=2, seed=321)
    dfm = DynamicFactorModelBaseline(rank=2).fit(y[:80], y[80:120], step_frames=5, seed=9)
    kf = a2._DFMInnovationKF(dfm)
    state = kf.initial_state(y[0])
    p0 = float(np.trace(state.P_ff))

    cur = state
    for _ in range(20):
        cur = kf.propagate(cur)
    p_blackout = float(np.trace(cur.P_ff))
    assert p_blackout > p0
    assert a2._state_finite(cur)

    post, info = kf.update(cur, y[21])
    p_post = float(np.trace(post.P_ff))
    assert p_post < p_blackout
    assert 0.0 < info["contraction_macro"] < 1.0
    assert np.isfinite(info["nis"])


def test_missing_state_samples_match_analytic_y_variance():
    y = _synthetic_dfm_series(T=150, C=6, k=2, seed=832)
    model = DynamicFactorModelBaseline(rank=2).fit(y[:80], y[80:120], step_frames=5, seed=9)
    kf = a2._DFMInnovationKF(model)
    prior = kf.initial_state(y[0], init_var=0.4)
    for _ in range(4):
        prior = kf.propagate(prior)
    f, e = kf.sample_initial(prior, 32000, np.random.default_rng(20))
    y_mc = kf.mu + f @ kf.L.T + e
    mean, var = kf.predictive_moments(prior, np.zeros(kf.C))
    np.testing.assert_allclose(y_mc.mean(axis=0), mean, atol=0.014)
    np.testing.assert_allclose(y_mc.var(axis=0), var, rtol=0.035)


def test_d8_1_schedule_phase_and_seconds_contract():
    mask, info = a2.d81._schedule_masks(40, "blackout_60s")
    assert mask.size == 30
    assert np.all(mask[:6])
    assert np.all(~mask[6:18])
    assert np.all(mask[18:])
    assert info["full_60s_eligible"] is True

    phases = a2._phase_indices(mask)
    assert phases["blackout"] == list(range(6, 18))
    assert phases["first_recovery"] == 18
    assert phases["resync1"] == 19
    assert phases["resync3"] == [19, 20, 21]
    assert phases["steady"] == list(range(19, 30))
