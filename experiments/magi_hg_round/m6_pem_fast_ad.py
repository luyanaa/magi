"""Numba-accelerated alpha-free PEM objective complement (k=1).

Reuses the frozen `m6_pem_fast.filter_predll_nb` kernel unchanged, passing
A = [[a_total]] and D = [[d]] explicitly (f(z) = a_total*z + d*tanh(z)).
Numerically mirrors `m6_pem.filter_history_nl`; used only inside the optimizer
loop, the converged optimum is re-evaluated on the exact numpy reference path.
"""
import numpy as np

try:
    from .m6_pem_fast import filter_predll_nb, HAVE_NUMBA
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False
    filter_predll_nb = None


def pem_predll_fast_ad(a_total, d, base, Y, dt, shape=(1, 1)):
    """Summed causal predictive loglik at (a_total, d) via frozen numba kernel."""
    if filter_predll_nb is None:
        raise RuntimeError("numba kernel unavailable in m6_pem_fast")
    A = np.ascontiguousarray(np.array([[float(a_total)]], dtype=np.float64))
    D = np.ascontiguousarray(np.array([[float(d)]], dtype=np.float64).reshape(shape))
    return float(filter_predll_nb(Y, A, D, base['Q'], base['C'], base['b'],
                                  base['mu0'], base['V0'], dt, 1e-9, 25,
                                  1.0, 2.0, 1.0))
