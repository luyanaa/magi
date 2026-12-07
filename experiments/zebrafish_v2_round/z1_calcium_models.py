"""Training-only modal moment fits for the real Z1.4 optical comparison."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.linalg import expm

TAU_GRID_S = (0.5, 1.0, 2.0, 4.0, 8.0)
MOMENT_LAGS = (0, 1, 2, 3, 5, 8, 12, 20)
DECAY_GRID_S = np.unique(np.r_[np.geomspace(0.25, 64, 49), TAU_GRID_S])


@dataclass(frozen=True)
class Model:
    name: str
    transition: np.ndarray
    innovation: np.ndarray
    stationary: np.ndarray
    emission_slice: slice
    shared_tau_s: float | None
    fitted_decay_s: list[list[float]]
    moment_rmse: float


def _moments(z_train: list[np.ndarray], projected_r: np.ndarray) -> np.ndarray:
    # Fixed training chart center; never create a lagged pair across conditions.
    out = []
    for lag in MOMENT_LAGS:
        sum_prod = sum(np.einsum("td,td->d", z[:len(z) - lag], z[lag:]) for z in z_train)
        out.append(sum_prod / sum(len(z) - lag for z in z_train))
    m = np.stack(out)
    m[0] -= projected_r  # diagonal white observation error contributes only at lag zero
    return m


def _correlation(t: np.ndarray, a: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    if b is None:
        return np.exp(-a[:, None] * t)
    # Autocorrelation of a first-order OU passed through a first-order filter;
    # also the autocorrelation of a directly observed CAR(2) with these poles.
    slow, gap = np.minimum(a, b)[:, None], np.abs(a - b)[:, None]
    delay = np.broadcast_to(t, (len(a), len(t))).copy()
    np.divide(-np.expm1(-gap * t), gap, out=delay, where=gap > 0)
    return np.exp(-slow * t) * (1.0 + slow * delay)


def _fit_grid(m: np.ndarray, t: np.ndarray, a: np.ndarray, b: np.ndarray | None):
    shape = _correlation(t, a, b)
    norm = np.sum(shape * shape, axis=1, keepdims=True)
    inner = shape @ m
    amp = np.maximum(inner / norm, 1e-6)
    sse = np.sum(m * m, axis=0) - 2 * amp * inner + amp * amp * norm
    axis = np.arange(m.shape[1])
    winner = np.argmin(sse, axis=0)
    fit = shape[winner].T * amp[winner, axis]
    return a[winner], b[winner] if b is not None else None, amp[winner, axis], float(np.sqrt(np.mean((fit - m) ** 2)))


def _packed(modes: np.ndarray) -> np.ndarray:
    # Each mode is 2x2. Stack by component, so observed coordinates are a slice.
    return np.block([[np.diag(modes[:, i, j]) for j in range(2)] for i in range(2)])



def _discrete(name: str, a: np.ndarray, b: np.ndarray | None, amplitude: np.ndarray,
              dt_s: float, tau_s: float | None, error: float) -> Model:
    d = len(a)
    emit = slice(0, d)
    if b is None:
        A = np.diag(np.exp(-a * dt_s))
        Q = np.diag(amplitude * -np.expm1(-2 * a * dt_s))
        P0 = np.diag(amplitude)
    else:
        F = np.zeros((d, 2, 2))
        stationary, diffusion = np.zeros_like(F), np.zeros_like(F)
        if tau_s is None:
            # Direct, same-size [position, velocity] alternative.
            F[:, 0, 1] = 1.0
            F[:, 1, 0], F[:, 1, 1] = -a * b, -(a + b)
            stationary[:, 0, 0], stationary[:, 1, 1] = amplitude, a * b * amplitude
            diffusion[:, 1, 1] = 2 * (a + b) * a * b * amplitude
        else:
            # Preserve both neural and optical states. P_zc=P_cc=P_zz*b/(a+b).
            F[:, 0, 0], F[:, 1, 0], F[:, 1, 1] = -a, b, -b
            stationary[:] = amplitude[:, None, None]
            stationary[:, 0, 0] *= 1 + a / b
            diffusion[:, 0, 0] = 2 * a * stationary[:, 0, 0]
            emit = slice(d, 2 * d)
        np.testing.assert_allclose(F @ stationary + stationary @ F.swapaxes(-1, -2),
                                   -diffusion, atol=1e-10, rtol=1e-10)
        steps = expm(F * dt_s)
        # Exact integral via stationarity. Avoid the unstable inverse-flow
        # block of Van Loan at the fast, close poles in the fitted chart.
        noise = stationary - steps @ stationary @ steps.swapaxes(-1, -2)
        A, Q, P0 = _packed(steps), _packed(0.5 * (noise + noise.swapaxes(-1, -2))), _packed(stationary)
    return Model(name, A, Q, P0, emit, tau_s,
                 [(1 / rates).tolist() for rates in (a, b) if rates is not None], error)


def _fit_ou(moments: np.ndarray, t: np.ndarray, rate: np.ndarray, dt_s: float) -> Model:
    a, _, amp, err = _fit_grid(moments, t, rate, None)
    return _discrete("direct_ou", a, None, amp, dt_s, None, err)


def fit_direct_ou(z_train: list[np.ndarray], projected_r: np.ndarray, dt_s: float) -> Model:
    """Fit only the direct OU arm, with the Z1.4 training rule unchanged."""
    return _fit_ou(_moments(z_train, projected_r), dt_s * np.asarray(MOMENT_LAGS), 1 / DECAY_GRID_S, dt_s)


def fit_models(z_train: list[np.ndarray], projected_r: np.ndarray, dt_s: float) -> list[Model]:
    """All candidates fit the same within-condition train autocovariances."""
    moments = _moments(z_train, projected_r)
    t = dt_s * np.asarray(MOMENT_LAGS)
    rate = 1 / DECAY_GRID_S
    i, j = np.triu_indices(len(rate))
    candidates = [("direct_two_pole", rate[i], rate[j], None)]
    candidates += [("explicit_calcium", rate, np.full_like(rate, 1 / tau), tau) for tau in TAU_GRID_S]
    models = [_fit_ou(moments, t, rate, dt_s)]
    for name, a, b, tau in candidates:
        a_fit, b_fit, amp, err = _fit_grid(moments, t, a, b)
        models.append(_discrete(name, a_fit, b_fit, amp, dt_s, tau, err))
    return models
