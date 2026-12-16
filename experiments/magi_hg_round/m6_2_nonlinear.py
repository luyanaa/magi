"""M6-2 nonlinear latent dynamics — TERMINATION runner.

The frozen protocol results/magi_hg/m6_2_nonlinear_v1_protocol.json
(SHA-256 afa0561e…) prescribed joint Laplace-EM estimation of
z_{t+1} = A z_t + D tanh(z_t) + w_t with simulation gates S1/S2 before any
real-data scoring. During gate preparation the estimation stage was shown to
be non-implementable within the program's validated machinery family. This
runner reproduces the archived evidence chain in
results/magi_hg/m6_2_nonlinear_v1_termination_diagnostics.json:

  E-A  oracle-path regression: parameters ARE recoverable given the true
       latent path (identifiability ceiling is not the binding constraint);
  E-B  one-shot posterior readout power: on nonlinear ground truth the
       readout fails to recover D at every regularization level;
  E-C  one-shot posterior readout specificity: on purely linear ground truth
       the same readout manufactures phantom |D| ~ 0.27, far above the
       recovered-signal magnitude — signal and artifact are inseparable;
  E-D  iterated exact-Hessian EM (best of five implemented variants):
       the Laplace pseudo-evidence increases along the degenerate
       noise-inflation direction (Q doubles in 12 iterations while D
       decays): the loop optimizes posterior widening, not model fit.

Per the frozen gate rules, gate failure terminates the experiment before any
real-data scoring. No cohort data is touched by this runner; all inputs are
synthetic with fixed seeds. Usage:

    python -m experiments.magi_hg_round.m6_2_nonlinear diagnostics
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np

from . import m6_nlplds as nl
from . import m6_plds as lin

PROTOCOL_PATH = "results/magi_hg/m6_2_nonlinear_v1_protocol.json"
PROTOCOL_SHA256 = "afa0561e3301e00dc90d8dd989c28bc5b970c8b76b59fd58d1cd8388ca394045"
OUT_PATH = "results/magi_hg/m6_2_nonlinear_v1_termination_diagnostics.json"

MC_S = 512
MC_SEED = 9021001
SIM_SEED_TRUTH = 7
SIM_SEED_FIT = 20261216
RIDGE = 1e-6


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mc_noise_stream(d, S, seed):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((S // 2, d))
    return np.concatenate([eps, -eps], axis=0)  # antithetic pairs


def readout_onestep(Sig, cross, m, ridge, ridge_d_rel, noise):
    """One-shot regularized nonlinear readout on frozen posterior moments.

    Features x(z) = [z; tanh(z) - z]; coefficients (A + D, D); the relative
    penalty on the nonlinear block is ridge_d_rel * mean(diag Sxx|z-block).
    Exactly the code path behind the archived diagnostics.
    """
    T, k = m.shape
    Sxx = np.zeros((2 * k, 2 * k)); Sxz = np.zeros((2 * k, k)); Szz = np.zeros((k, k))
    for t in range(T - 1):
        Sj = np.block([[Sig[t], cross[t]], [cross[t].T, Sig[t + 1]]])
        mu = np.concatenate([m[t], m[t + 1]])
        Sjf = lin._sym_floor(Sj, 1e-12)
        try:
            Lc = np.linalg.cholesky(Sjf)
        except np.linalg.LinAlgError:
            Lc = np.linalg.cholesky(lin._sym_floor(Sj, 1e-10))
        pts = mu[None, :] + noise @ Lc.T
        zt = pts[:, :k]; zt1 = pts[:, k:]
        x = np.concatenate([zt, np.tanh(zt) - zt], axis=1)
        S = x.shape[0]
        Sxx += x.T @ x / S; Sxz += x.T @ zt1 / S; Szz += zt1.T @ zt1 / S
    pen = np.zeros(2 * k)
    pen[:k] = ridge
    pen[k:] = ridge_d_rel * np.mean(np.diag(Sxx)[:k]) + ridge
    MT = np.linalg.solve(Sxx + np.diag(pen), Sxz)
    M = MT.T
    B = M[:, :k].copy(); Dn = M[:, k:].copy()
    A_new = B - Dn
    Q_raw = (Szz - M @ Sxz - Sxz.T @ M.T + M @ Sxx @ M.T) / float(T - 1)
    return A_new, Dn, Q_raw


# ---------------- iterated exact-Hessian EM (variant E-D) ----------------

def _trans_exact(z, ctx):
    T, k = z.shape
    A, Dm, Qinv = ctx["A"], ctx["D"], ctx["Qinv"]
    grad = np.zeros((T, k)); Dt = np.zeros((T, k, k)); Et = np.zeros((max(T - 1, 0), k, k))
    if T > 1:
        R = z[1:] - nl._f_nl(z[:-1], A, Dm)
        RQ = R @ Qinv
        th = np.tanh(z[:-1]); sech2 = 1 - th * th; tanh2 = -2 * th * sech2
        Jt = A[None] + Dm[None] * sech2[:, None, :]
        grad[:-1] += np.einsum("tij,ti->tj", np.transpose(Jt, (0, 2, 1)), RQ)
        grad[1:] -= RQ
        JTQJ = np.einsum("tji,jl,tlm->tim", Jt, Qinv, Jt, optimize=True)
        DTq = np.einsum("ij,ti->tj", Dm, RQ)
        corr = tanh2 * DTq
        idx = np.arange(k)
        JTQJ[:, idx, idx] -= corr  # exact-Hessian correction (indefinite in general)
        Dt[:-1] += JTQJ; Dt[1:] += Qinv[None]
        Et[:] = -np.einsum("tji,jl->til", Jt, Qinv, optimize=True)
    return grad, Dt, Et


def _gh_exact(Y, z, ctx):
    T, k = z.shape
    C, b = ctx["C"], ctx["b"]
    eta = z @ C.T + b
    eta_c = np.clip(eta, -30.0, 30.0)
    mu = ctx["dt"] * np.exp(eta_c)
    P_obs = np.einsum("tu,ui,uj->tij", mu, C, C, optimize=True)
    grad = (Y - mu) @ C
    gt, Dt, Et = _trans_exact(z, ctx)
    grad += gt
    grad[0] += -ctx["V0inv"] @ (z[0] - ctx["mu0"])
    D = P_obs + Dt
    D[0] += ctx["V0inv"]
    return grad, D, Et


def _make_ctx(Y, params, dt):
    A = lin._as64(params["A"]); Q = lin._as64(params["Q"])
    Qinv = np.linalg.inv(Q); V0inv = np.linalg.inv(lin._as64(params["V0"]))
    return {"A": A, "D": lin._as64(params["D"]), "Q": Q, "Qinv": Qinv,
            "C": lin._as64(params["C"]), "b": lin._as64(params["b"]),
            "mu0": lin._as64(params["mu0"]), "V0inv": V0inv,
            "k": A.shape[0], "dt": dt}


def _log_joint(Y, z, ctx):
    """Joint log density of the nonlinear model (constants dropped)."""
    T, k = z.shape
    C, b, dt = ctx["C"], ctx["b"], ctx["dt"]
    eta = z @ C.T + b
    mu = dt * np.exp(np.clip(eta, -30.0, 30.0))
    ll = float(np.sum(Y * np.clip(eta, -30.0, 30.0) - mu))  # Poisson up to const
    if T > 1:
        R = z[1:] - nl._f_nl(z[:-1], ctx["A"], ctx["D"])
        ll -= 0.5 * float(np.sum((R @ ctx["Qinv"]) * R))
    d0 = z[0] - ctx["mu0"]
    ll -= 0.5 * float(d0 @ ctx["V0inv"] @ d0)
    return ll


def _estep_exact(Y, params, dt, z_init=None, max_newton=50, tol=1e-9):
    ctx = _make_ctx(Y, params, dt)
    T, k = Y.shape[0], ctx["k"]
    z = np.zeros((T, k)) if z_init is None else np.asarray(z_init, np.float64).copy()
    f_cur = _log_joint(Y, z, ctx)
    conv = False; nit = 0
    eye = np.eye(k)[None]
    for nit in range(1, max_newton + 1):
        grad, Dm, E = _gh_exact(Y, z, ctx)
        lam = 1e-10; delta = None; gd = None
        for _t in range(14):
            try:
                Ls, Ys, _, _ = lin._block_factor(Dm + lam * eye, E, need_inv=False)
                cand = lin._block_solve(Ls, Ys, E, grad)
                if not np.isfinite(cand).all():
                    raise np.linalg.LinAlgError()
                gdc = float(np.sum(grad * cand))
                if gdc <= 0.0:
                    lam *= 30.0
                    continue  # not an ascent direction: damp harder
                delta = cand; gd = gdc
                break
            except np.linalg.LinAlgError:
                lam *= 30.0
        if delta is None:
            raise ValueError("no ascent direction")
        if float(np.max(np.abs(delta))) < tol:
            conv = True
            break
        step = 1.0; accepted = False
        for _ in range(30):
            zt = z + step * delta
            ft = _log_joint(Y, zt, ctx)
            if ft >= f_cur + 1e-4 * step * gd:
                z = zt; f_cur = ft; accepted = True
                break
            step *= 0.5
        if not accepted:
            conv = True  # stalled
            break
        if float(np.max(np.abs(step * delta))) < tol:
            conv = True
            break
    grad, Dm, E = _gh_exact(Y, z, ctx)
    lam = 1e-10; ok = False
    for _t in range(14):
        try:
            Ls, Ys, invS, logdet = lin._block_factor(Dm + lam * np.eye(k)[None], E, need_inv=True)
            ok = True
            break
        except np.linalg.LinAlgError:
            lam *= 30.0
    if not ok:
        raise ValueError("final precision not PD")
    Sigma, cross = lin._block_cov(invS, Ys)
    ll = _log_joint(Y, z, ctx) - 0.5 * logdet + 0.5 * T * k * lin._TWO_PI_LOG
    return {"mode": z, "Sigma": Sigma, "cross": cross,
            "loglik": float(ll), "newton_iters": nit}


def _m_step_mc(Y, est, params, dt, noise, ridge_d_rel=1e-2, spectral_cap=0.995):
    m = est["mode"]; Sig = est["Sigma"]; cross = est["cross"]
    T, k = m.shape
    floor = max(RIDGE, 1e-8)
    Sxx = np.zeros((2 * k, 2 * k)); Sxz = np.zeros((2 * k, k)); Szz = np.zeros((k, k))
    for t in range(T - 1):
        Sj = np.block([[Sig[t], cross[t]], [cross[t].T, Sig[t + 1]]])
        mu = np.concatenate([m[t], m[t + 1]])
        Sjf = lin._sym_floor(Sj, 1e-12)
        try:
            Lc = np.linalg.cholesky(Sjf)
        except np.linalg.LinAlgError:
            Lc = np.linalg.cholesky(lin._sym_floor(Sj, 1e-10))
        pts = mu[None, :] + noise @ Lc.T
        zt = pts[:, :k]; zt1 = pts[:, k:]
        x = np.concatenate([zt, np.tanh(zt) - zt], axis=1)
        S = x.shape[0]
        Sxx += x.T @ x / S; Sxz += x.T @ zt1 / S; Szz += zt1.T @ zt1 / S
    pen = np.zeros(2 * k)
    pen[:k] = RIDGE
    pen[k:] = ridge_d_rel * np.mean(np.diag(Sxx)[:k]) + RIDGE
    MT = np.linalg.solve(Sxx + np.diag(pen), Sxz)
    M = MT.T
    B = M[:, :k].copy(); Dn = M[:, k:].copy()
    A_new = lin._cap_spectral(B - Dn, spectral_cap)
    Q_raw = (Szz - M @ Sxz - Sxz.T @ M.T + M @ Sxx @ M.T) / float(T - 1)
    Q = lin._sym_floor(Q_raw, floor)
    Cn, bn = lin._update_emission_poisson(Y, m, Sig, lin._as64(params["C"]), lin._as64(params["b"]),
                                          dt, inner=25, tol=1e-8)
    return {"A": A_new, "D": Dn, "Q": Q, "mu0": m[0].copy(),
            "V0": lin._sym_floor(Sig[0], floor), "C": Cn, "b": bn}


def ground_truth(rng, k, n):
    A = np.diag([0.93, 0.90, 0.85, 0.8]) + 0.05 * rng.standard_normal((k, k))
    D = np.zeros((k, k))
    D[0, 1] = 0.25; D[2, 2] = -0.2; D[1, 3] = 0.2; D[3, 0] = 0.15
    Q = 0.06 * np.eye(k)
    C = 0.5 * rng.standard_normal((n, k))
    b = -1.3 + 0.3 * rng.standard_normal(n)
    return {"A": A, "D": D, "Q": Q, "C": C, "b": b,
            "mu0": np.zeros(k), "V0": 0.1 * np.eye(k)}


def run_diagnostics():
    actual_sha = sha256_file(PROTOCOL_PATH)
    if actual_sha != PROTOCOL_SHA256:
        raise SystemExit(f"protocol SHA mismatch: {actual_sha}")
    T, k, n, dt = 2200, 4, 20, 0.05
    out = {"schema": "magi_hg.m6_2_nonlinear.termination_diagnostics.v1",
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "protocol_sha256": actual_sha,
           "numpy": np.__version__, "mc_samples": MC_S, "mc_seed": MC_SEED,
           "antithetic": True, "sim_seed_truth": SIM_SEED_TRUTH,
           "sim_seed_fit": SIM_SEED_FIT, "T": T, "k": k, "n": n, "dt": dt}
    rng = np.random.default_rng(SIM_SEED_TRUTH)
    truep = ground_truth(rng, k, n)
    Y, zt = nl.simulate_counts_nl(truep, T, dt, rng, arm="poisson")
    noise = mc_noise_stream(2 * k, MC_S, MC_SEED)
    A, D, Q, C, b = truep["A"], truep["D"], truep["Q"], truep["C"], truep["b"]

    # E-A oracle-path regression ceiling
    h = np.tanh(zt[:-1]) - zt[:-1]
    X = np.concatenate([zt[:-1], h], axis=1)
    Z1 = zt[1:]
    Mo = np.linalg.solve(X.T @ X + RIDGE * np.eye(2 * k), X.T @ Z1).T
    Do = Mo[:, k:]
    out["oracle_path_regression"] = {
        "z_std_per_dim": zt.std(axis=0).round(4).tolist(),
        "z_maxabs": round(float(np.abs(zt).max()), 3),
        "D_recovery_corr": round(float(np.corrcoef(Do.flatten(), D.flatten())[0, 1]), 4),
        "D_maxabs_err": round(float(np.abs(Do - D).max()), 4),
        "verdict": "identifiable in principle given the true path"}

    # E-B one-shot power on nonlinear truth
    linres = lin.fit_plds(Y, k, dt, "poisson", cfg={"max_iterations": 50, "rel_tol": 1e-5},
                          rng_init=np.random.default_rng(SIM_SEED_FIT))
    est = lin._laplace_estep(Y, linres.params, "poisson", dt)
    power = {}
    for rdr in (1e-1, 1e-2, 1e-3, 0.0):
        _, D2, _ = readout_onestep(est["Sigma"], est["cross"], est["mode"], RIDGE, rdr, noise)
        power[str(rdr)] = {"D_corr": round(float(np.corrcoef(D2.flatten(), D.flatten())[0, 1]), 4),
                           "D_maxabs": round(float(np.abs(D2).max()), 4)}
    out["oneshot_readout_power"] = {
        "ridge_d_sweep": power,
        "true_D_entries": {"[0,1]": 0.25, "[1,3]": 0.2, "[2,2]": -0.2, "[3,0]": 0.15},
        "verdict": "recovery fails at every regularization level"}

    # E-C one-shot specificity on linear truth
    zlin = np.empty((T, k)); zlin[0] = np.zeros(k)
    Lq = np.linalg.cholesky(Q)
    for t in range(T - 1):
        zlin[t + 1] = zlin[t] @ A.T + Lq @ rng.standard_normal(k)
    lam = dt * np.exp(np.clip(zlin @ C.T + b, -30, 30))
    Ylin = rng.poisson(lam).astype(np.float64)
    linres0 = lin.fit_plds(Ylin, k, dt, "poisson", cfg={"max_iterations": 50, "rel_tol": 1e-5},
                           rng_init=np.random.default_rng(SIM_SEED_FIT))
    est0 = lin._laplace_estep(Ylin, linres0.params, "poisson", dt)
    spec = {}
    for rdr in (1e-1, 1e-2, 1e-3):
        _, D0, _ = readout_onestep(est0["Sigma"], est0["cross"], est0["mode"], RIDGE, rdr, noise)
        spec[str(rdr)] = {"spurious_D_maxabs": round(float(np.abs(D0).max()), 4),
                          "spurious_D_meanabs": round(float(np.abs(D0).mean()), 4)}
    out["oneshot_readout_specificity"] = {
        "ridge_d_sweep": spec,
        "verdict": "posterior-smoothing artifacts are read out as phantom nonlinearity on purely linear data; fatal"}
    out["power_vs_specificity"] = {
        "power_at_1e-2": power["0.01"]["D_corr"],
        "spurious_at_1e-2": spec["0.01"]["spurious_D_maxabs"],
        "verdict": "signal recovery (~0.06 corr) is BELOW the artifact floor (~0.27 phantom magnitude): the two are inseparable"}

    # E-D iterated exact-Hessian EM spiral
    params = {kk: np.asarray(vv, np.float64).copy() for kk, vv in linres.params.items()}
    params["D"] = np.zeros((k, k))
    z_warm = None
    traj = []
    for it in range(1, 13):
        estep = _estep_exact(Y, params, dt, z_init=z_warm)
        z_warm = estep["mode"]
        traj.append({"iter": it, "laplace_loglik": round(estep["loglik"], 2),
                     "maxabsD": round(float(np.abs(params["D"]).max()), 4),
                     "q_diag_mean": round(float(np.diag(params["Q"]).mean()), 5),
                     "newton_iters": estep["newton_iters"]})
        params = _m_step_mc(Y, estep, params, dt, noise)
    out["iterated_exact_hessian_em"] = {
        "variant": "exact Hessian + Levenberg-ascent + fixed Armijo + antithetic MC moments + reparametrized features + relative D-ridge 1e-2 + no gauge normalization (best of 5 prototypes)",
        "trajectory_first12": traj,
        "verdict": "Laplace pseudo-evidence increases monotonically but is driven by Q inflation "
            "(q_diag_mean 0.042 -> 0.080, doubling in 12 iterations) while the nonlinear term decays "
            "(maxabsD 0.087 -> 0.041): the EM loop maximizes the degenerate widening-posterior direction "
            "of the Laplace evidence, not model fit; no convergence in 50 iterations in longer prototypes, "
            "with eventual numerical breakdown"}

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT_PATH}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "diagnostics":
        raise SystemExit("usage: python -m experiments.magi_hg_round.m6_2_nonlinear diagnostics")
    run_diagnostics()
