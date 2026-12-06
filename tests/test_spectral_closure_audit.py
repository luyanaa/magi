"""Hermetic, NumPy-only tests (does not require MAGI training imports)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / 'diagnostics' / 'spectral_closure_audit.py'
spec = importlib.util.spec_from_file_location('spectral_closure_audit', MODULE)
module = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def _ou(seed, n=4000, rho=0.94):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 2))
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal(size=2) * [0.2, 0.35]
    return x


def _vol(seed, n=6000):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    h = np.zeros(n)
    for t in range(1, n):
        h[t] = .985 * h[t - 1] + .10 * rng.normal()
        x[t] = .90 * x[t - 1] + np.exp(.85 * h[t - 1]) * .20 * rng.normal()
    return x[:, None]


def test_ou_multilag_and_heldout():
    result = module.audit_occurrences(_ou(11), _ou(12),
                module.ClosureAuditConfig(dt_s=.1, history=3, bootstrap_draws=40))
    assert result['components'] == 2
    assert abs(result['lags']['2']['variance_trace_ratio'] - 1) < .25
    assert result['lags']['4']['semigroup_operator_relative_error'] < .13
    assert abs(result['history_variance_probe']['gain_nats_per_transition']) < .15

def test_semigroup_operator_uses_heldout_lag_fit():
    result = module.audit_occurrences(
        _ou(101, n=4000, rho=0.1),
        _ou(102, n=4000, rho=0.97),
        module.ClosureAuditConfig(
            dt_s=.1, history=3, bootstrap_draws=0),
    )

    assert result['lags']['2']['semigroup_operator_relative_error'] > 0.8


def test_hidden_volatility_has_remaining_history():
    result = module.audit_occurrences(_vol(22), _vol(23),
                module.ClosureAuditConfig(dt_s=.1, history=5, ridge=10., bootstrap_draws=40))
    assert result['history_variance_probe']['gain_nats_per_transition'] > 0.01


def test_invalid_inputs():
    cfg = module.ClosureAuditConfig(dt_s=.2)
    with pytest.raises(ValueError):
        module.audit_occurrences(np.zeros((10, 2)), np.zeros((10, 2)), cfg)
    with pytest.raises(ValueError):
        module.audit_occurrences(np.zeros((100, 2)), np.zeros((100, 3)), cfg)
    with pytest.raises(ValueError):
        module.ClosureAuditConfig(dt_s=0)
    with pytest.raises(ValueError):
        module.ClosureAuditConfig(dt_s=.1, lags=(2,4))


def test_covariance_composition():
    k = np.array([[.9]])
    q = np.array([[2.0]])
    assert module._cov_compose(k,q,3)[0,0] == pytest.approx(2*(1+.9**2+.9**4))
