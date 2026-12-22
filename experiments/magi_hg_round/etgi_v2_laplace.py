#!/usr/bin/env python3
"""ETGI v2 single smooth exp_linear probability law and Laplace helpers.

All v2 likelihood, Laplace-fit/gradient, generator and predictive evaluations
use :func:`smooth_exp_linear_eval` with ``EXP_LINEAR_SMOOTH_WIDTH=0.05``.
The exact v1 ``C.link_eval`` exp_linear definition is used only in explicitly
named historical-audit helpers (``exact_exp_linear_obs_terms``).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v1_laplace as L
from experiments.magi_hg_round import etgi_v2_common as V

V2_LINK_SMOOTH_WIDTH = float(V.EXP_LINEAR_SMOOTH_WIDTH)


def smooth_exp_linear_eval(x, tau, width=V2_LINK_SMOOTH_WIDTH):
    """Return (g, logg, l1, l2, l3) for the v2 C-infinity exp_linear link."""
    x = np.asarray(x, dtype=np.float64)
    w = float(width)
    d = x - float(tau)
    z = d / w
    u = w * C.softplus(z)
    up = C.sigmoid(z)
    upp = up * (1.0 - up) / w
    uppp = up * (1.0 - up) * (1.0 - 2.0 * up) / (w * w)
    inv1 = 1.0 / (1.0 + u)
    f1 = u * inv1
    f2 = inv1 * inv1
    logg = float(tau) + d - u + np.log1p(u)
    l1 = 1.0 - up * f1
    l2 = -(upp * f1 + (up * up) * f2)
    l3 = -(uppp * f1 + 3.0 * up * upp * f2 - 2.0 * (up ** 3) * f2 * inv1)
    g = np.exp(logg)
    return g, logg, l1, l2, l3


def smooth_link_nodes(loc, v, tau, order=128, dt=C.DT, width=V2_LINK_SMOOTH_WIDTH):
    """Lambda nodes, mean and second moment for the v2 smooth exp_linear law."""
    z, w, _ = C.gh_nodes(int(order))
    loc = np.asarray(loc, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if np.any(v < -1e-12):
        raise ValueError("negative latent variance in smooth_link_nodes")
    vv = np.maximum(v, 0.0)
    arg = loc[..., None] + np.sqrt(vv)[..., None] * z
    g, _, _, _, _ = smooth_exp_linear_eval(arg, tau, width)
    lam = float(dt) * g
    m1 = np.sum(lam * w, axis=-1)
    m2 = np.sum(lam * lam * w, axis=-1)
    return {"mean": m1, "second": m2, "var": m2 - m1 * m1,
            "lam_nodes": lam, "gh_weights": w, "gh_order": int(order)}


def smooth_link_moments_1d(loc, v, tau, order=128, dt=C.DT,
                           width=V2_LINK_SMOOTH_WIDTH):
    return smooth_link_nodes(loc, v, tau, order=order, dt=dt, width=width)


def smooth_pair_expectation_tau(loc_i, v_i, loc_j, v_j, cov_ij, tau,
                                order=32, dt=C.DT, width=V2_LINK_SMOOTH_WIDTH):
    """2D GH E[lambda_i lambda_j] for smooth exp_linear on paired Gaussian inputs.

    Inputs broadcast over leading cell dims.  Degenerate zero variances use the
    deterministic product m1_i*m1_j after verifying the covariance is zero.
    """
    loc_i = np.asarray(loc_i, dtype=np.float64)
    loc_j = np.asarray(loc_j, dtype=np.float64)
    v_i = np.maximum(np.asarray(v_i, dtype=np.float64), 0.0)
    v_j = np.maximum(np.asarray(v_j, dtype=np.float64), 0.0)
    cov_ij = np.asarray(cov_ij, dtype=np.float64)
    loc_i, loc_j, v_i, v_j, cov_ij = np.broadcast_arrays(loc_i, loc_j, v_i, v_j, cov_ij)
    z, w, _ = C.gh_nodes(int(order))
    sd_i = np.sqrt(v_i)
    sd_j = np.sqrt(v_j)
    denom = sd_i * sd_j
    rho = np.where(denom > 0.0, cov_ij / np.maximum(denom, 1e-300), 0.0)
    rho_clip = np.maximum(np.abs(rho) - 1.0, 0.0)
    max_excess = float(np.max(rho_clip)) if rho_clip.size else 0.0
    rho_use = np.clip(rho, -1.0, 1.0)
    arg_i = loc_i[..., None] + sd_i[..., None] * z
    gi, _, _, _, _ = smooth_exp_linear_eval(arg_i, tau, width)
    li = float(dt) * gi
    X = z[:, None] * np.ones((1, z.size), dtype=np.float64)
    Z = np.ones((z.size, 1), dtype=np.float64) * z[None, :]
    s = np.sqrt(np.maximum(1.0 - rho_use * rho_use, 0.0))
    prop = rho_use[..., None, None] * X + s[..., None, None] * Z
    arg_j = loc_j[..., None, None] + sd_j[..., None, None] * prop
    gj, _, _, _, _ = smooth_exp_linear_eval(arg_j, tau, width)
    lj = float(dt) * gj
    e_pair = np.einsum("...q,...qr,q,r->...", li, lj, w, w, optimize=True)
    m1_i = np.einsum("...q,q->...", li, w, optimize=True)
    arg_j1 = loc_j[..., None] + sd_j[..., None] * z
    gj1, _, _, _, _ = smooth_exp_linear_eval(arg_j1, tau, width)
    m1_j = np.einsum("...q,q->...", float(dt) * gj1, w, optimize=True)
    deg = denom <= 0.0
    if np.any(deg):
        # Covariance must vanish when a paired latent variance is zero.
        bad_deg = deg & (np.abs(cov_ij) > 1e-12 * np.maximum(1.0, np.abs(cov_ij)))
        if np.any(bad_deg):
            raise ValueError("nonzero covariance paired with zero latent variance")
        e_pair = np.where(deg, m1_i * m1_j, e_pair)
    return {"expectation": e_pair, "m1_i": m1_i, "m1_j": m1_j,
            "rho_clip_count": int(np.sum(rho_clip > 1e-12)),
            "max_abs_rho_excess": max_excess,
            "gh_order": int(order)}


class V2LaplaceProblem(L.LaplaceProblem):
    """Laplace problem whose exp_linear paths use only the v2 smooth link."""

    def _obs_terms(self, p, z):
        T, m, d = self.T, self.m, self.d
        Y = self.Y
        Cm, bm = p["C"], p["b"]
        eta = z @ Cm.T + bm[None, :]
        if not np.isfinite(eta).all():
            raise ValueError("non-finite eta in observation terms")
        if self.link == "exp" and float(np.max(eta)) > 200.0:
            raise ValueError("exp link eta exceeds numerical domain")
        if self.link == "exp_linear":
            g_eval, logg, l1, l2, l3 = smooth_exp_linear_eval(
                eta, float(p.get("tau", 0.0)))
            lam = self.dt * g_eval
        else:
            lam, logg, l1, l2 = C.link_eval(
                eta, self.link, p.get("gain", 1.0), p.get("tau", 0.0))
            lam = self.dt * lam
            l3 = None
        if not (np.isfinite(lam).all() and np.isfinite(l1).all() and np.isfinite(l2).all()):
            raise ValueError("non-finite link evaluation")
        if float(np.max(lam)) > 1.0e90:
            raise ValueError("observation rate exceeds numerical domain")
        lam_safe = np.maximum(lam, 1e-300)
        if self.family == "poisson":
            ll = Y * np.log(lam_safe) - lam - C.gammaln(Y + 1.0)
            score_eta = (Y - lam) * l1
            hess_eta = -lam * (l1 * l1) + (Y - lam) * l2
            score_loglam = Y - lam
            extra_r = None
        elif self.family == "nb":
            rr = np.asarray(p["r"], dtype=np.float64)
            rr2 = rr[None, :]
            if np.any(rr <= 0.0):
                raise ValueError("non-positive r")
            Lm = lam_safe
            q = rr2 + Lm
            invq = 1.0 / q
            rq = Lm * invq
            Ym = Y - Lm
            ll = C.nb_logpmf(Y, Lm, rr2)
            score_eta = rr2 * Ym * invq * l1
            BL2 = -Y + (rr2 + Y) * (rq * rq)
            AL = rr2 * Ym * invq
            hess_eta = BL2 * (l1 * l1) + AL * (l1 * l1 + l2)
            score_loglam = rr2 * Ym * invq
            Yi = np.rint(Y)
            if np.all(Y == Yi):
                dig_ratio = np.zeros_like(Lm, dtype=np.float64)
                ymax = int(np.max(Yi)) if Yi.size else 0
                for k in range(ymax):
                    dig_ratio += np.where(Yi > k, 1.0 / (rr2 + k), 0.0)
            else:
                dig_ratio = C.digamma(Y + rr2) - C.digamma(rr2)
            extra_r = (dig_ratio - np.log1p(Lm / rr2) + (Lm - Y) * invq)
        else:
            raise ValueError(f"unknown family {self.family}")
        if l3 is None:
            l3 = L._link_l3(eta, self.link, p.get("gain", 1.0), p.get("tau", 0.0))
        K = l1 * l1 + l2
        if self.family == "poisson":
            B2 = -Y
            C3L3 = 2.0 * Y
            AL = Y - lam
            w_deta = -(C3L3 * (l1 ** 3) + 3.0 * B2 * l1 * K
                       + AL * (l1 ** 3 + 3.0 * l1 * l2 + l3))
            w_dloggain = None
            w_dlogr = None
            if self.link == "gain_softplus":
                w_dloggain = lam * K
            w_dtau = None
            dscore_dloggain = None
            dscore_dtau = None
            dscore_dlogr = None
            if self.link == "exp_linear":
                gt = 1.0 - l1
                l1_t = -l2
                l2_t = -l3
                dlt = gt * l1 + l1_t
                K_tau = 2.0 * l1 * l1_t + l2_t
                d_hess_dtau = (C3L3 * gt * (l1 * l1)
                               + 2.0 * B2 * l1 * dlt
                               + B2 * gt * K + AL * (gt * K + K_tau))
                w_dtau = -d_hess_dtau
                dscore_dtau = B2 * gt * l1 + AL * dlt
            if self.link == "gain_softplus":
                dscore_dloggain = -lam * l1
        elif self.family == "nb":
            rr_cell = rr2
            BL2 = -Y + (rr_cell + Y) * (rq * rq)
            AL = rr_cell * (Y - Lm) * invq
            C3L3 = 2.0 * Y - 2.0 * (rr_cell + Y) * (rq ** 3)
            w_deta = -(C3L3 * (l1 ** 3) + 3.0 * BL2 * l1 * K
                       + AL * (l1 ** 3 + 3.0 * l1 * l2 + l3))
            dw_dr = (-(Lm - rr_cell - 2.0 * Y) * (rq * rq) * invq * (l1 * l1)
                     - (Y - Lm) * rq * invq * K)
            w_dlogr = rr_cell * dw_dr
            w_dloggain = None
            dscore_dloggain = None
            dscore_dlogr = rr_cell * (Y - Lm) * rq * invq * l1
            if self.link == "gain_softplus":
                d_hess_dL = (rr_cell * (rr_cell + Y) * (invq * invq)
                             * (2.0 * rq * (l1 * l1) - K))
                w_dloggain = -lam * d_hess_dL
                dscore_dloggain = (-lam * rr_cell * (rr_cell + Y)
                                   * (invq * invq) * l1)
            w_dtau = None
            dscore_dtau = None
            if self.link == "exp_linear":
                gt = 1.0 - l1
                l1_t = -l2
                l2_t = -l3
                dlt = gt * l1 + l1_t
                K_tau = 2.0 * l1 * l1_t + l2_t
                d_hess_dtau = (C3L3 * gt * (l1 * l1)
                               + 2.0 * BL2 * l1 * dlt
                               + BL2 * gt * K + AL * (gt * K + K_tau))
                w_dtau = -d_hess_dtau
                dscore_dtau = BL2 * gt * l1 + AL * dlt
        else:
            raise ValueError(f"unknown family: {self.family}")
        return {
            "eta": eta, "lam": lam, "ll": ll, "score_eta": score_eta,
            "hess_eta": hess_eta, "score_loglam": score_loglam,
            "extra_r": extra_r, "l1": l1, "l2": l2, "l3": l3,
            "w": -hess_eta, "w_deta": w_deta,
            "w_dloggain": w_dloggain, "w_dtau": w_dtau,
            "w_dlogr": w_dlogr,
            "dscore_dloggain": dscore_dloggain,
            "dscore_dtau": dscore_dtau,
            "dscore_dlogr": dscore_dlogr,
        }


def v2_spec_default(Y, base, family, link, fit_flags, d=None, fix_C_norm=None,
                    c_norm_target=None, gauge_mode=None):
    return L.spec_default(Y, base, family, link, fit_flags, d=d,
                          fix_C_norm=fix_C_norm, c_norm_target=c_norm_target,
                          gauge_mode=gauge_mode)


def v2_problem(Y, base, family, link, fit_flags, **kwargs):
    spec = v2_spec_default(Y, base, family, link, fit_flags, **kwargs)
    return V2LaplaceProblem(Y, spec)


def _mode_finite_state(problem, p, z, ms):
    """Recompute final mode gradient/Hessian state for acceptance decisions."""
    obs = problem._obs_terms(p, z)
    obs["C_used"] = p["C"]
    gc = ms["gc"]
    grad, Hdiag, off = problem._z_grad_hess(z, obs, gc)
    max_grad = float(np.max(np.abs(grad))) if grad.size else 0.0
    finite = bool(np.isfinite(z).all() and np.isfinite(grad).all()
                  and np.isfinite(Hdiag).all() and np.isfinite(off).all()
                  and math.isfinite(max_grad))
    return {"max_grad": max_grad, "finite": finite, "hessian": {"Hdiag": Hdiag, "off": off}}


def eval_laplace_tight(problem, raw, grad_tol=V.MODE_TIGHT_GRAD_TOL,
                       step_tol=V.MODE_TIGHT_STEP_TOL,
                       max_iter=V.MODE_TIGHT_MAX_ITER, z_init=None, warm=False,
                       accept_max_grad=V.MODE_ACCEPT_MAX_GRAD,
                       require_converged=False, return_components=True):
    """Evaluate the Laplace objective and analytic gradient with explicit status.

    Never raises for mode/Cholesky/observation failures.  The returned record
    keeps ``ok`` distinct from generic error fields so callers can preserve
    rejected perturbation attempts verbatim.
    """
    out: dict[str, Any] = {
        "ok": False, "error": None, "error_type": None,
        "mode_converged": False, "mode_reason": None,
        "mode_accept": False, "mode_info": None,
        "z": None, "params": None, "ctx": None,
        "objective": None, "f_joint": None, "logdet_H": None,
        "constant": None, "grad_raw": None, "grad_blocks": None,
        "components_raw": None, "components_param": None,
        "partial_param": None, "ld_param": None, "imp_param": None,
        "hessian": None, "z_grad": None, "newton_decrement": None,
        "max_grad": None, "accepted_reason": None,
    }
    try:
        p, ctx = problem.decode_raw(raw)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "decode"
        return out
    out["params"] = p
    out["ctx"] = ctx
    try:
        ms = problem.mode_solve(p, z_init=z_init, warm=warm,
                                grad_tol=grad_tol, step_tol=step_tol,
                                max_iter=max_iter, return_hessian=True)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "mode_exception"
        return out
    info = dict(ms.get("info", {}))
    out["mode_info"] = info
    out["mode_converged"] = bool(info.get("converged", False))
    out["mode_reason"] = info.get("reason")
    z = np.asarray(ms.get("z"), dtype=np.float64)
    out["z"] = z
    try:
        st = _mode_finite_state(problem, p, z, ms)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "mode_state_exception"
        return out
    out["max_grad"] = st["max_grad"]
    mode_ok = bool(st["finite"])
    if require_converged:
        mode_ok = mode_ok and bool(info.get("converged", False))
    else:
        mode_ok = mode_ok and (bool(info.get("converged", False))
                               or st["max_grad"] <= float(accept_max_grad))
    out["mode_accept"] = mode_ok
    if not mode_ok:
        out["error_type"] = "mode_not_accepted"
        out["error"] = (f"mode converged={info.get('converged')} "
                        f"reason={info.get('reason')} max_grad={st['max_grad']}")
        return out
    out["accepted_reason"] = ("converged" if info.get("converged", False)
                              else f"max_grad<={accept_max_grad}")
    # Ensure hessian from the mode is available; recomputed state is consistent.
    ms_use = dict(ms)
    ms_use["hessian"] = st["hessian"]
    try:
        obs = problem._obs_terms(p, z)
        obs["C_used"] = p["C"]
        gc = ms["gc"]
        grad_z, Hdiag, off = problem._z_grad_hess(z, obs, gc)
        # Newton decrement in the block-tridiagonal Hessian metric.
        sol = problem._block_solve(Hdiag, off, grad_z)
        nd = float(math.sqrt(max(0.0, float(np.sum(grad_z * sol)))))
        f_joint = problem._joint_nll(z, obs, gc)
        lt = problem._laplace_terms(p, z, obs, gc, ms=ms_use)
        ndim = problem.T * problem.d
        obj = f_joint + 0.5 * lt["logdet_H"] - 0.5 * ndim * L.LOG2PI
        gp = problem._partial_grad(z, p, obs, gc, ctx)
        total = {}
        for name in problem.fit_order:
            total[name] = gp[name] + 0.5 * lt["ld_p"][name] + lt["g_imp"][name]
        grad_raw = problem._backprop_raw(total, p, ctx)
        comp_raw = {
            "partial": problem._backprop_raw(gp, p, ctx),
            "half_ld": problem._backprop_raw(
                {k: 0.5 * v for k, v in lt["ld_p"].items()}, p, ctx),
            "imp": problem._backprop_raw(lt["g_imp"], p, ctx),
        }
        if not (np.isfinite(obj) and np.isfinite(grad_raw).all()
                and np.isfinite(f_joint) and np.isfinite(lt["logdet_H"])
                and np.isfinite(nd)):
            raise FloatingPointError("nonfinite tight Laplace terms")
        blocks = {}
        for name in problem.fit_order:
            s, e = problem.slices[name]
            v = grad_raw[s:e]
            blocks[name] = {
                "slice": [int(s), int(e)],
                "max_abs": float(np.max(np.abs(v))) if v.size else 0.0,
                "argmax_raw": int(s + int(np.argmax(np.abs(v)))) if v.size else None,
                "l2_norm": float(np.linalg.norm(v)),
            }
        out.update({
            "ok": True, "error": None, "error_type": None,
            "objective": float(obj), "f_joint": float(f_joint),
            "logdet_H": float(lt["logdet_H"]),
            "constant": float(-0.5 * ndim * L.LOG2PI),
            "grad_raw": grad_raw,
            "grad_blocks": blocks,
            "components_raw": comp_raw,
            "components_param": {
                "partial": gp, "half_ld": {k: 0.5 * v for k, v in lt["ld_p"].items()},
                "imp": lt["g_imp"],
            },
            "partial_param": gp,
            "ld_param": lt["ld_p"],
            "imp_param": lt["g_imp"],
            "hessian": {"Hdiag": Hdiag, "off": off},
            "z_grad": grad_z,
            "newton_decrement": nd,
        })
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "laplace_exception"
    return out


def exact_exp_linear_obs_terms(problem, p, z):
    """Historical exact v1 exp_linear observation terms for audit only.

    Never used by v2 fit/gradient/generator/predictive paths.
    """
    if problem.link != "exp_linear":
        raise ValueError("exact audit helper requires exp_linear problem")
    Cm, bm = p["C"], p["b"]
    eta = z @ Cm.T + bm[None, :]
    if not np.isfinite(eta).all():
        raise ValueError("non-finite eta in exact audit")
    g, logg, l1, l2 = C.link_eval(eta, "exp_linear", 1.0, float(p.get("tau", 0.0)))
    lam = problem.dt * g
    if not (np.isfinite(lam).all() and np.isfinite(l1).all()
            and np.isfinite(l2).all()):
        raise ValueError("non-finite exact link evaluation")
    if float(np.max(lam)) > 1.0e90:
        raise ValueError("exact observation rate exceeds numerical domain")
    lam_safe = np.maximum(lam, 1e-300)
    Y = problem.Y
    if problem.family == "poisson":
        ll = C.poisson_logpmf(Y, lam_safe)
        score_eta = (Y - lam) * l1
        hess_eta = -lam * (l1 * l1) + (Y - lam) * l2
    elif problem.family == "nb":
        rr = np.asarray(p["r"], dtype=np.float64)
        rr2 = rr[None, :]
        if np.any(rr <= 0.0):
            raise ValueError("non-positive r in exact audit")
        Lm = lam_safe
        q = rr2 + Lm
        invq = 1.0 / q
        rq = Lm * invq
        Ym = Y - Lm
        ll = C.nb_logpmf(Y, Lm, rr2)
        score_eta = rr2 * Ym * invq * l1
        BL2 = -Y + (rr2 + Y) * (rq * rq)
        AL = rr2 * Ym * invq
        hess_eta = BL2 * (l1 * l1) + AL * (l1 * l1 + l2)
    else:
        raise ValueError(f"unknown family {problem.family}")
    if not (np.isfinite(ll).all() and np.isfinite(score_eta).all()
            and np.isfinite(hess_eta).all()):
        raise ValueError("non-finite exact obs terms")
    return {"eta": eta, "lam": lam, "ll": ll, "logg": logg,
            "l1": l1, "l2": l2, "score_eta": score_eta,
            "hess_eta": hess_eta, "w": -hess_eta}


def fixed_z_exact_audit(problem, p, z):
    """Fixed-z exact NLL and logdet at saved params/mode; failures explicit."""
    out = {
        "status": "ok", "error": None, "error_type": None,
        "fixed_z_nll_exact": None, "logdet_exact": None,
        "exact_objective": None, "hessian_finite": None,
        "cholesky_ok": False, "cholesky_error": None,
        "exact_eta_equals_tau_count": None,
        "exact_eta_within_width_count": None,
        "max_abs_dlogg": None, "max_abs_dl1": None, "max_abs_dl2": None,
        "max_abs_dg": None,
    }
    try:
        obs = exact_exp_linear_obs_terms(problem, p, z)
        obs["C_used"] = p["C"]
        gc = problem._gaussian_cache(p)
        out["fixed_z_nll_exact"] = float(problem._joint_nll(z, obs, gc))
        eta = obs["eta"]
        tau = float(p.get("tau", 0.0))
        ge, le, l1e, l2e = C.link_eval(eta, "exp_linear", 1.0, tau)
        gs, ls, l1s, l2s, l3s = smooth_exp_linear_eval(eta, tau)
        out["exact_eta_equals_tau_count"] = int(np.sum(eta == tau))
        out["exact_eta_within_width_count"] = int(
            np.sum(np.abs(eta - tau) <= V2_LINK_SMOOTH_WIDTH))
        out["max_abs_dlogg"] = float(np.max(np.abs(ls - le)))
        out["max_abs_dl1"] = float(np.max(np.abs(l1s - l1e)))
        out["max_abs_dl2"] = float(np.max(np.abs(l2s - l2e)))
        out["max_abs_dg"] = float(np.max(np.abs(gs - ge)))
    except Exception as exc:
        out["status"] = "obs_failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["error_type"] = "obs"
        return out
    try:
        grad_z, Hdiag, off = problem._z_grad_hess(z, obs, gc)
        out["hessian_finite"] = bool(np.isfinite(Hdiag).all()
                                     and np.isfinite(off).all()
                                     and np.isfinite(grad_z).all())
        # Block Cholesky without jitter; logdet from factor diagonal.
        _, fac = problem._block_solve(
            Hdiag, off, np.zeros((problem.T, problem.d), dtype=np.float64),
            need_factor=True)
        ld = 0.0
        for t in range(problem.T):
            c = fac["factors"][t][0]
            diag = np.diag(c)
            if np.any(diag <= 0.0):
                raise np.linalg.LinAlgError("non-positive Cholesky diagonal")
            ld += 2.0 * float(np.sum(np.log(diag)))
        if not math.isfinite(ld):
            raise FloatingPointError("non-finite exact logdet")
        out["cholesky_ok"] = True
        out["logdet_exact"] = float(ld)
        ndim = problem.T * problem.d
        out["exact_objective"] = float(out["fixed_z_nll_exact"] + 0.5 * ld
                                       - 0.5 * ndim * L.LOG2PI)
    except Exception as exc:
        out["cholesky_ok"] = False
        out["cholesky_error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, np.linalg.LinAlgError):
            out["status"] = "cholesky_failed"
            out["error_type"] = "cholesky"
        else:
            out["status"] = "exact_laplace_failed"
            out["error_type"] = "other"
        out["error"] = out["cholesky_error"]
    return out


def raw_native(obj):
    """Convert numpy structures to strict-finite JSON-native values."""
    if isinstance(obj, dict):
        return {str(k): raw_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [raw_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return raw_native(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return C.safe_float(obj)
    return obj


def _raw_cov_torch(rv, d, torch, dt):
    c = float(C.PARAM_CORR_CHOL_MAX)
    scales = []
    pos = 0
    for i in range(d):
        for j in range(i + 1):
            if i == j:
                scales.append(torch.exp(rv[pos]))
            pos += 1
    Lmat = torch.zeros((d, d), dtype=dt)
    pos = 0
    for i in range(d):
        for j in range(i + 1):
            if i == j:
                Lmat[i, j] = scales[i]
            else:
                Lmat[i, j] = scales[j] * c * torch.tanh(rv[pos])
            pos += 1
    M = Lmat @ Lmat.T
    return 0.5 * (M + M.T)


def torch_implicit_gradient_summary(problem, raw, z_star, v1_eval):
    """Independent torch float64 implicit-function gradient/Hessian validation."""
    out = {
        "available": False, "status": "not_run", "error": None,
        "torch_version": None, "dtype": "float64", "threads": 1,
        "f_torch": None, "f_v1": None, "f_abs_diff": None,
        "g_z_max": None, "Hdiag_max_abs_diff": None, "off_max_abs_diff": None,
        "logdet_torch": None, "logdet_v1": None, "logdet_rel_diff": None,
        "ell_z_max": None, "u_max": None,
        "g_torch": None, "g_v1": None, "grad_abs_diff_max": None,
        "grad_rel_diff_max": None, "grad_max_abs_v1": None,
        "grad_max_abs_torch": None,
        "g_theta_f": None, "g_theta_ld": None, "g_imp": None,
        "per_coordinate": None,
    }
    try:
        import torch
    except Exception as exc:
        out["status"] = "torch_unavailable"
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["available"] = True
    out["torch_version"] = str(torch.__version__)
    try:
        torch.set_num_threads(1)
        dt = torch.float64
        raw = np.asarray(raw, dtype=np.float64)
        z_np = np.asarray(z_star, dtype=np.float64)
        p_np, ctx = problem.decode_raw(raw)
        if problem.canonical_gauge:
            raise ValueError("torch validation requires gauge_mode='free'")
        if problem.fix_C_norm:
            raise ValueError("torch validation requires fix_C_norm=False")
        if problem.link != "exp_linear":
            raise ValueError("torch validation supports link='exp_linear' only")
        if problem.family not in ("nb", "poisson"):
            raise ValueError(f"unsupported family {problem.family}")
        T, m, d = problem.T, problem.m, problem.d
        raw_t = torch.tensor(raw, dtype=dt, requires_grad=True)

        def fixed_tensor(val):
            return torch.tensor(np.asarray(val, dtype=np.float64), dtype=dt)

        p_t = {}
        # Start from decoded constants for all fields, then replace free blocks.
        p_t["A"] = fixed_tensor(p_np["A"])
        p_t["Q"] = fixed_tensor(p_np["Q"])
        p_t["V0"] = fixed_tensor(p_np["V0"])
        p_t["mu0"] = fixed_tensor(p_np["mu0"])
        p_t["C"] = fixed_tensor(p_np["C"])
        p_t["b"] = fixed_tensor(p_np["b"])
        if problem.family == "nb":
            p_t["r"] = fixed_tensor(np.broadcast_to(
                np.asarray(p_np.get("r", problem.base.get("r", 2.0)),
                           dtype=np.float64), (m,)).copy())
        p_t["tau"] = fixed_tensor(float(p_np.get("tau", 0.0)))
        p_t["gain"] = fixed_tensor(float(p_np.get("gain", 1.0)))
        for name in problem.fit_order:
            s, e = problem.slices[name]
            rv = raw_t[s:e]
            if name == "A":
                p_t["A"] = rv.reshape((d, d))
            elif name in ("Q", "V0"):
                p_t[name] = _raw_cov_torch(rv, d, torch, dt)
            elif name == "mu0":
                p_t["mu0"] = rv
            elif name == "C":
                p_t["C"] = rv.reshape((m, d))
            elif name == "b":
                p_t["b"] = rv
            elif name == "r":
                p_t["r"] = torch.exp(rv)
            elif name == "gain":
                p_t["gain"] = torch.exp(rv[0])
            elif name == "tau":
                p_t["tau"] = rv[0]
            else:
                raise ValueError(f"unsupported free field {name}")

        Y = fixed_tensor(problem.Y)
        z = torch.tensor(z_np, dtype=dt, requires_grad=True)
        A = p_t["A"]
        Q = p_t["Q"]
        V0 = p_t["V0"]
        mu0 = p_t["mu0"]
        Ct = p_t["C"]
        bt = p_t["b"]
        tau = p_t["tau"]
        invQ = torch.linalg.inv(Q)
        invV0 = torch.linalg.inv(V0)
        logdetQ = torch.linalg.slogdet(Q)[1]
        logdetV0 = torch.linalg.slogdet(V0)[1]
        eta = z @ Ct.T + bt[None, :]
        if problem.link == "exp_linear":
            dd = eta - tau
            zz = dd / V2_LINK_SMOOTH_WIDTH
            u = V2_LINK_SMOOTH_WIDTH * (
                torch.clamp(zz, min=0.0)
                + torch.log1p(torch.exp(-torch.abs(zz))))
            logg = tau + dd - u + torch.log1p(u)
            lam = problem.dt * torch.exp(logg)
        else:
            raise ValueError("torch validation supports exp_linear only")
        if problem.family == "nb":
            rt = p_t["r"][None, :]
            const = (torch.lgamma(Y + rt) - torch.lgamma(rt)
                     - torch.lgamma(Y + 1.0) + rt * torch.log(rt))
            ll = const + Y * torch.log(lam) - (rt + Y) * torch.log(rt + lam)
        else:
            ll = Y * torch.log(lam) - lam - torch.lgamma(Y + 1.0)
        r0 = z[0] - mu0
        f = 0.5 * (r0 @ invV0 @ r0) + 0.5 * logdetV0
        if T > 1:
            R = z[1:] - z[:-1] @ A.T
            f = f + 0.5 * (R * (R @ invQ.T)).sum() + 0.5 * (T - 1) * logdetQ
        f = f + 0.5 * d * T * math.log(2.0 * math.pi) - ll.sum()
        llsum = ll.sum()
        score_eta = torch.autograd.grad(
            llsum, eta, create_graph=True, retain_graph=True)[0]
        hess_eta = torch.autograd.grad(
            score_eta.sum(), eta, create_graph=True, retain_graph=True)[0]
        w_obs = -hess_eta
        ATiA = A.T @ invQ @ A
        off_b = -invQ @ A
        Hblocks = []
        for t in range(T):
            Hp = invV0 if t == 0 else invQ
            if t < T - 1:
                Hp = Hp + ATiA
            Hobs = (Ct.T * w_obs[t][None, :]) @ Ct
            Hblocks.append(Hp + Hobs)
        Hdiag = torch.stack(Hblocks, dim=0)
        if T > 1:
            off = off_b.unsqueeze(0).expand(T - 1, d, d)
        else:
            off = torch.zeros((0, d, d), dtype=dt)
        H4 = torch.zeros((T, d, T, d), dtype=dt)
        idx = torch.arange(T)
        H4[idx, :, idx, :] = Hdiag
        if T > 1:
            H4[idx[1:], :, idx[:-1], :] = off
            H4[idx[:-1], :, idx[1:], :] = off.transpose(1, 2)
        Hmat = H4.reshape(T * d, T * d)
        Lt = torch.linalg.cholesky(Hmat)
        logdet = 2.0 * torch.log(torch.diagonal(Lt)).sum()
        g_z = torch.autograd.grad(f, z, create_graph=True, retain_graph=True)[0]
        g_theta_f = torch.autograd.grad(f, raw_t, retain_graph=True)[0]
        g_theta_ld = torch.autograd.grad(logdet, raw_t, retain_graph=True)[0]
        ell_z = torch.autograd.grad(logdet, z, retain_graph=True)[0]
        u_vec = 0.5 * torch.cholesky_solve(
            ell_z.detach().reshape(T * d, 1), Lt.detach()).reshape(T, d)
        s_adj = (u_vec.detach() * g_z).sum()
        g_imp = -torch.autograd.grad(s_adj, raw_t, retain_graph=False)[0]
        g_total = (g_theta_f + 0.5 * g_theta_ld + g_imp).detach().numpy()
        g1 = np.asarray(v1_eval["grad_raw"], dtype=np.float64)
        v1_H = v1_eval.get("hessian") or {}
        Hdiag_np = Hdiag.detach().numpy()
        off_np = off.detach().numpy()
        Hd_v1 = np.asarray(v1_H.get("Hdiag"), dtype=np.float64)
        off_v1 = np.asarray(v1_H.get("off"), dtype=np.float64)
        out.update({
            "status": "ok",
            "f_torch": float(f.detach().item()),
            "f_v1": float(v1_eval["f_joint"]),
            "f_abs_diff": float(abs(f.detach().item() - v1_eval["f_joint"])),
            "g_z_max": float(g_z.detach().abs().max().item()),
            "Hdiag_max_abs_diff": float(np.max(np.abs(Hdiag_np - Hd_v1))),
            "off_max_abs_diff": float(np.max(np.abs(off_np - off_v1))),
            "logdet_torch": float(logdet.detach().item()),
            "logdet_v1": float(v1_eval["logdet_H"]),
            "logdet_rel_diff": float(
                abs(logdet.detach().item() - v1_eval["logdet_H"])
                / max(1e-300, abs(v1_eval["logdet_H"]))),
            "ell_z_max": float(ell_z.detach().abs().max().item()),
            "u_max": float(u_vec.detach().abs().max().item()),
            "g_torch": g_total,
            "g_v1": g1,
            "grad_abs_diff_max": float(np.max(np.abs(g_total - g1))),
            "grad_rel_diff_max": float(
                np.max(np.abs(g_total - g1) / np.maximum(1e-300, np.abs(g1)))),
            "grad_max_abs_v1": float(np.max(np.abs(g1))),
            "grad_max_abs_torch": float(np.max(np.abs(g_total))),
            "g_theta_f": g_theta_f.detach().numpy(),
            "g_theta_ld": (0.5 * g_theta_ld).detach().numpy(),
            "g_imp": g_imp.detach().numpy(),
            "per_coordinate": [
                {"index": int(j), "g_v1": float(g1[j]),
                 "g_torch": float(g_total[j]),
                 "abs_diff": float(abs(g1[j] - g_total[j])),
                 "rel_diff": float(abs(g1[j] - g_total[j])
                                   / max(1e-300, abs(g_total[j]))),
                 "tol": float(V.TORCH_ATOL + V.TORCH_RTOL * abs(g_total[j])),
                 "ok": bool(abs(g1[j] - g_total[j])
                            <= V.TORCH_ATOL + V.TORCH_RTOL * abs(g_total[j]))}
                for j in range(g1.size)
            ],
        })
    except Exception as exc:
        out["status"] = "failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out
