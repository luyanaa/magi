"""Numba-accelerated PEM objective evaluation for M6-3.

Numerically mirrors the numpy filter in m6_pem.filter_history_nl (nonzero-D
path) within float64 roundoff-level deviations; NOT bit-exact and never used
for scoring or archived states — only for the PEM optimization objective,
where the converged optimum is insensitive to last-bit noise. The D=0
comparison of record always uses the bit-exact numpy paths.
"""
import numpy as np

try:
    import numba
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

if HAVE_NUMBA:
    from numba import njit

    @njit(cache=True, fastmath=False)
    def _sym_floor_nb(P, eps):
        k = P.shape[0]
        out = np.empty_like(P)
        for i in range(k):
            for j in range(k):
                v = 0.5 * (P[i, j] + P[j, i])
                if i == j and v < eps:
                    v = eps
                out[i, j] = v
        return out

    @njit(cache=True, fastmath=False)
    def ukf_predict_nb(m, P, A, D, Q, alpha, beta, kappa):
        k = m.shape[0]
        lam = alpha * alpha * (k + kappa) - k
        c = k + lam
        npts = 2 * k + 1
        wm = np.full(npts, 1.0 / (2.0 * c))
        wc = wm.copy()
        wm[0] = lam / c
        wc[0] = lam / c + (1.0 - alpha * alpha + beta)
        Ps = _sym_floor_nb(P, 1e-12)
        try:
            L = np.linalg.cholesky(c * Ps)
        except Exception:
            Ps = _sym_floor_nb(P, 1e-9)
            L = np.linalg.cholesky(c * Ps)
        pts = np.empty((npts, k))
        pts[0] = m
        for i in range(k):
            for d in range(k):
                pts[1 + i, d] = m[d] + L[d, i]
                pts[1 + k + i, d] = m[d] - L[d, i]
        fpts = pts @ A.T + np.tanh(pts) @ D.T
        mp = np.zeros(k)
        for s in range(npts):
            for d in range(k):
                mp[d] += wm[s] * fpts[s, d]
        Pp = Q.copy()
        for s in range(npts):
            for i in range(k):
                di = fpts[s, i] - mp[i]
                for j in range(k):
                    Pp[i, j] += wc[s] * di * (fpts[s, j] - mp[j])
        return mp, _sym_floor_nb(Pp, 1e-12)

    @njit(cache=True, fastmath=False)
    def filter_predll_nb(Y, A, D, Q, C, b, mu0, V0, dt, tol, max_newton,
                         alpha, beta, kappa):
        """Sum of Laplace-approximated log p(y_t | y_<t) over the panel."""
        T = Y.shape[0]
        k = A.shape[0]
        m = mu0.copy()
        P = V0.copy()
        total = 0.0
        eye = np.eye(k)
        for t in range(T):
            y = Y[t]
            P_pre = _sym_floor_nb(P, 1e-12)
            Pinv = np.linalg.solve(P_pre, eye)
            sign, logdetP = np.linalg.slogdet(P_pre)
            z = m.copy()
            for _it in range(max_newton):
                eta = C @ z + b
                mu = dt * np.exp(np.clip(eta, -30.0, 30.0))
                rob = y - mu
                grad = C.T @ rob - Pinv @ (z - m)
                Dh = Pinv + (C.T * mu[None, :]) @ C
                delta = np.linalg.solve(Dh, grad)
                mx = 0.0
                for i in range(k):
                    if abs(delta[i]) > mx:
                        mx = abs(delta[i])
                if mx < tol:
                    z = z + delta
                    break
                # line search
                f0 = 0.0
                zz = z.copy()
                eta0 = np.clip(C @ zz + b, -30.0, 30.0)
                mu0v = dt * np.exp(eta0)
                for ii in range(y.shape[0]):
                    f0 += y[ii] * (eta0[ii] + np.log(dt)) - mu0v[ii]
                    # gammaln(y+1) constant in z, omit (cancels in line search)
                dv = zz - m
                f0 -= 0.5 * (dv @ Pinv @ dv)
                step = 1.0
                gd = 0.0
                for i in range(k):
                    gd += grad[i] * delta[i]
                for _ls in range(25):
                    zt = z + step * delta
                    eta1 = np.clip(C @ zt + b, -30.0, 30.0)
                    mu1v = dt * np.exp(eta1)
                    ft = 0.0
                    for ii in range(y.shape[0]):
                        ft += y[ii] * (eta1[ii] + np.log(dt)) - mu1v[ii]
                    dv1 = zt - m
                    ft -= 0.5 * (dv1 @ Pinv @ dv1)
                    if ft >= f0 + 1e-4 * step * gd or ft >= f0:
                        z = zt
                        break
                    step *= 0.5
                mx2 = 0.0
                for i in range(k):
                    if abs(step * delta[i]) > mx2:
                        mx2 = abs(step * delta[i])
                if mx2 < tol:
                    break
            eta = C @ z + b
            eta_c = np.clip(eta, -30.0, 30.0)
            mu = dt * np.exp(eta_c)
            Dh = Pinv + (C.T * mu[None, :]) @ C
            P_filt = _sym_floor_nb(np.linalg.solve(Dh, eye), 1e-12)
            m_filt = z.copy()
            # predictive loglik with gammaln constants (needed for objective value)
            lly = 0.0
            for ii in range(y.shape[0]):
                yi = y[ii]
                lly += yi * (eta_c[ii] + np.log(dt)) - mu[ii]
                # log factorial via lgamma
                lly -= _lgamma_nb(yi + 1.0)
            dvec = z - m
            sign2, logdetD = np.linalg.slogdet(Dh)
            total += lly - 0.5 * (dvec @ Pinv @ dvec) - 0.5 * logdetP - 0.5 * logdetD
            if t < T - 1:
                m, P = ukf_predict_nb(m_filt, P_filt, A, D, Q, alpha, beta, kappa)
        return total

    @njit(cache=True, fastmath=False)
    def _lgamma_nb(x):
        # Lanczos approximation, matches scipy gammaln to ~1e-13 for positive x
        cof = np.array([0.99999999999980993, 676.5203681218851, -1259.1392167224028,
                        771.32342877765313, -176.61502916214059, 12.507343278686905,
                        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7])
        xx = x - 1.0
        t = xx + 7.5
        ser = cof[0]
        for j in range(1, 9):
            ser += cof[j] / (xx + j)
        return (xx + 0.5) * np.log(t) - t + np.log(np.sqrt(2.0 * np.pi) * ser)


def pem_predll_fast(Dvec, base, Y, dt, shape):
    """Evaluate the summed causal predictive loglik at D (numba path)."""
    D = Dvec.reshape(shape)
    return float(filter_predll_nb(Y, base['A'], D, base['Q'], base['C'], base['b'],
                                  base['mu0'], base['V0'], dt, 1e-9, 25, 1.0, 2.0, 1.0))
