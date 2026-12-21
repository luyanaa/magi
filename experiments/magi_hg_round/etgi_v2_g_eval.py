#!/usr/bin/env python3
"""ETGI v2 P0-COV: analytic full joint covariance validation for G.

This is a synthetic numerical audit using the frozen v2 smooth exp_linear
law.  It never runs a real-panel joint fit and never modifies v1 files.  Full
joint covariance includes same-time cross-probe and cross-time lambda
covariances plus conditional noise only on matching observation diagonals.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from experiments.magi_hg_round import etgi_v1_common as C
from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_laplace as L2

ROOT = V.ROOT
SCHEMA = V.SCHEMA_G
H = int(V.COV_H)
FAMILIES = ("nb", "poisson")

# Fixed synthetic parameters (no real data; identical for both families).
SYNTH_PARAMS = {
    "A": np.array([[0.6, 0.1], [0.0, 0.5]], dtype=np.float64),
    "Q": np.array([[0.05, 0.01], [0.01, 0.04]], dtype=np.float64),
    "C": np.array([[0.8, 0.2], [-0.3, 0.7], [0.4, -0.5]], dtype=np.float64),
    "b": np.array([0.1, -0.2, 0.3], dtype=np.float64),
    "r": np.array([1.5, 5.0, 50.0], dtype=np.float64),
    "tau": 0.4,
    "m_end": np.array([0.2, -0.1], dtype=np.float64),
    "P_end": np.array([[0.3, 0.02], [0.02, 0.2]], dtype=np.float64),
}


def jnative(obj):
    """JSON-safe native conversion; nonfinite floats become explicit None."""
    if isinstance(obj, dict):
        return {str(k): jnative(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jnative(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jnative(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    return obj


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


def _as_finite_array(x, name):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise FloatingPointError(f"non-finite {name}")
    return a


def _validate_params(params):
    p = {}
    shapes = {
        "A": (2, 2), "Q": (2, 2), "C": (3, 2), "b": (3,),
        "r": (3,), "m_end": (2,), "P_end": (2, 2),
    }
    for k, shape in shapes.items():
        if k not in params:
            raise ValueError(f"missing synthetic parameter {k}")
        arr = _as_finite_array(params[k], f"param {k}")
        if arr.shape != shape:
            raise ValueError(f"param {k} shape {arr.shape} != {shape}")
        p[k] = arr
    tau = float(params["tau"])
    if not math.isfinite(tau):
        raise ValueError("param tau nonfinite")
    p["tau"] = tau
    if np.any(p["r"] <= 0.0):
        raise ValueError("param r must be positive")
    for k in ("Q", "P_end"):
        np.linalg.cholesky(p[k])
    return p


def _moments_1d(loc, v, order, tau):
    """Independent 1D GH mean/second moment of lambda under smooth link."""
    loc = _as_finite_array(loc, "loc")
    v = _as_finite_array(v, "latent variance")
    if np.any(v < 0.0):
        raise ValueError("negative latent variance in 1D moments")
    z, w, _ = C.gh_nodes(int(order))
    arg = loc[..., None] + np.sqrt(v)[..., None] * z
    g, _, _, _, _ = L2.smooth_exp_linear_eval(arg, tau)
    lam = float(V.DT) * g
    if not np.isfinite(lam).all():
        raise FloatingPointError("non-finite lambda nodes in 1D moments")
    m1 = np.sum(lam * w, axis=-1)
    m2 = np.sum(lam * lam * w, axis=-1)
    if not (np.isfinite(m1).all() and np.isfinite(m2).all()):
        raise FloatingPointError("non-finite 1D moments")
    return m1, m2


def _gh_pair_moment(loc_i, v_i, loc_j, v_j, cov_ij, order, tau, chunk=64):
    """2D GH E[lambda_i lambda_j] for smooth exp_linear.

    rho is clipped to [-1, 1] only as the bivariate Gaussian integration
    covariance map; the maximum violation and clip counts are recorded.
    Input variances/covariance themselves are never clipped.
    """
    loc_i, v_i, loc_j, v_j, cov_ij = np.broadcast_arrays(
        np.asarray(loc_i, dtype=np.float64),
        np.asarray(v_i, dtype=np.float64),
        np.asarray(loc_j, dtype=np.float64),
        np.asarray(v_j, dtype=np.float64),
        np.asarray(cov_ij, dtype=np.float64),
    )
    for name, arr in (("loc_i", loc_i), ("loc_j", loc_j), ("v_i", v_i),
                      ("v_j", v_j), ("cov_ij", cov_ij)):
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"non-finite {name} in pair moment")
    if np.any(v_i < 0.0) or np.any(v_j < 0.0):
        raise ValueError("negative latent variance in pair moment")
    shape = loc_i.shape
    ab = loc_i.ravel()
    bb = loc_j.ravel()
    vb = v_i.ravel()
    wb = v_j.ravel()
    cb = cov_ij.ravel()
    sdi = np.sqrt(vb)
    sdj = np.sqrt(wb)
    denom = sdi * sdj
    rho = np.zeros_like(cb)
    np.divide(cb, denom, out=rho, where=denom > 0.0)
    deg = denom <= 0.0
    if np.any(deg) and np.any(np.abs(cb[deg]) > 0.0):
        raise ValueError("nonzero covariance paired with zero latent variance")
    abs_rho = np.abs(rho)
    abs_excess = abs_rho - 1.0
    max_abs_rho_excess = float(np.max(np.maximum(abs_excess, 0.0))) if abs_excess.size else 0.0
    n_abs_gt1 = int(np.sum(abs_rho > 1.0))
    n_clip_gt_tol = int(np.sum(abs_rho > 1.0 + 1e-12))
    max_abs_rho_raw = float(np.max(abs_rho)) if abs_rho.size else 0.0
    rho_use = np.clip(rho, -1.0, 1.0)
    z, w, _ = C.gh_nodes(int(order))
    out = np.empty(ab.size, dtype=np.float64)
    for s in range(0, ab.size, int(chunk)):
        e = min(ab.size, s + int(chunk))
        # lambda_i evaluated on X_q ~ N(0,1)
        x1 = ab[s:e, None] + sdi[s:e, None] * z[None, :]
        g1, _, _, _, _ = L2.smooth_exp_linear_eval(x1, tau)
        li = float(V.DT) * g1
        if not np.isfinite(li).all():
            raise FloatingPointError("non-finite lambda_i in pair moment")
        # Conditional X_j = rho X_q + sqrt(1-rho^2) Z_r.
        r = rho_use[s:e, None, None]
        scond = np.sqrt(np.maximum(1.0 - r * r, 0.0))
        x2 = (bb[s:e, None, None]
              + sdj[s:e, None, None]
              * (r * z[None, :, None] + scond * z[None, None, :]))
        g2, _, _, _, _ = L2.smooth_exp_linear_eval(x2, tau)
        lj = float(V.DT) * g2
        if not np.isfinite(lj).all():
            raise FloatingPointError("non-finite lambda_j in pair moment")
        inner = np.einsum("bqr,r->bq", lj, w)
        out[s:e] = np.einsum("bq,bq,q->b", li, inner, w)
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite pair expectation")
    return {
        "expectation": out.reshape(shape),
        "rho_clip_count_gt_tol": n_clip_gt_tol,
        "rho_abs_gt1_count": n_abs_gt1,
        "rho_max_abs_excess": max_abs_rho_excess,
        "rho_max_abs_raw": max_abs_rho_raw,
        "odd_denom_zero_cov_count": int(np.sum(deg)),
        "n_cells": int(ab.size),
        "order": int(order),
        "finite": True,
    }


def _propagate_state(params):
    A = params["A"]
    Q = params["Q"]
    mc = params["m_end"].copy()
    Pc = params["P_end"].copy()
    ms = []
    Ps = []
    state_sym_before = 0.0
    for _ in range(H):
        mc = A @ mc
        Pc = A @ Pc @ A.T + Q
        state_sym_before = max(state_sym_before, float(np.max(np.abs(Pc - Pc.T))))
        Pc = 0.5 * (Pc + Pc.T)
        if not (np.isfinite(mc).all() and np.isfinite(Pc).all()):
            raise FloatingPointError("non-finite forecast state mean/covariance")
        ms.append(mc.copy())
        Ps.append(Pc.copy())
    return np.asarray(ms), np.asarray(Ps), state_sym_before


def _assemble_analytic(params, family, order):
    """Assemble full joint covariance for Y at forecast times h=1..H.

    State trajectory starts from (m_end, P_end) at time 0 and applies
    m_h=A m_{h-1}, P_h=A P_{h-1} A^T + Q for h=1..H.  The same-time
    cross-probe lambda covariance and cross-time covariance use 2D GH; upper
    triangle pair moments are computed once and mirrored because covariance
    is symmetric by definition.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}")
    A, Q, Cm, b, r = (params[k] for k in ("A", "Q", "C", "b", "r"))
    tau = float(params["tau"])
    m = Cm.shape[0]
    m = int(m)
    if Cm.shape != (3, 2) or A.shape != (2, 2):
        raise ValueError("synthetic parameter dimension mismatch")
    ms, Ps, state_sym_before = _propagate_state(params)
    locs = np.asarray([Cm @ ms[h] + b for h in range(H)], dtype=np.float64)
    cov_eta = np.asarray([Cm @ Ps[h] @ Cm.T for h in range(H)], dtype=np.float64)
    locs = _as_finite_array(locs, "loc")
    cov_eta = _as_finite_array(cov_eta, "cov_eta")
    eta_var = np.asarray(np.diagonal(cov_eta, axis1=1, axis2=2), dtype=np.float64)
    if np.any(eta_var < 0.0):
        raise ValueError("negative eta variance in covariance assembly")
    m1, m2 = _moments_1d(locs, eta_var, order=order, tau=tau)
    m1 = np.asarray(m1, dtype=np.float64).reshape(H, m)
    m2 = np.asarray(m2, dtype=np.float64).reshape(H, m)
    if not (np.isfinite(m1).all() and np.isfinite(m2).all()):
        raise FloatingPointError("non-finite mean/second moments")

    cov_lambda = np.zeros((H * m, H * m), dtype=np.float64)
    clip_count = 0
    abs_gt1_count = 0
    max_abs_rho_excess = 0.0
    max_abs_rho_raw = 0.0
    n_pair_calls = 0
    n_pair_cells = 0

    def _acc(pm):
        nonlocal clip_count, abs_gt1_count, max_abs_rho_excess, max_abs_rho_raw
        nonlocal n_pair_calls, n_pair_cells
        clip_count += int(pm["rho_clip_count_gt_tol"])
        abs_gt1_count += int(pm["rho_abs_gt1_count"])
        max_abs_rho_excess = max(max_abs_rho_excess, float(pm["rho_max_abs_excess"]))
        max_abs_rho_raw = max(max_abs_rho_raw, float(pm["rho_max_abs_raw"]))
        n_pair_calls += 1
        n_pair_cells += int(pm["n_cells"])

    # Same-time full cross-probe covariance (upper triangle assembled once).
    for h in range(H):
        block = np.empty((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i, m):
                pm = _gh_pair_moment(
                    locs[h, i], eta_var[h, i], locs[h, j], eta_var[h, j],
                    cov_eta[h, i, j], order=order, tau=tau,
                )
                _acc(pm)
                val = float(pm["expectation"]) - float(m1[h, i] * m1[h, j])
                block[i, j] = val
                block[j, i] = val
        cov_lambda[h * m:(h + 1) * m, h * m:(h + 1) * m] = block

    # Cross-time blocks: Cov(z_h, z_k) for h<k is P_h (A^(k-h))^T.
    for h in range(H):
        for k in range(h + 1, H):
            Pcross = (np.linalg.matrix_power(A, int(k - h)) @ Ps[h]).T
            cov_eta_cross = Cm @ Pcross @ Cm.T
            if not np.isfinite(cov_eta_cross).all():
                raise FloatingPointError("non-finite cross-time eta covariance")
            pm = _gh_pair_moment(
                locs[h, :, None], eta_var[h, :, None],
                locs[k, None, :], eta_var[k, None, :],
                cov_eta_cross, order=order, tau=tau,
            )
            _acc(pm)
            block = np.asarray(pm["expectation"], dtype=np.float64) - np.outer(m1[h], m1[k])
            cov_lambda[h * m:(h + 1) * m, k * m:(k + 1) * m] = block
            cov_lambda[k * m:(k + 1) * m, h * m:(h + 1) * m] = block.T

    if not np.isfinite(cov_lambda).all():
        raise FloatingPointError("non-finite lambda covariance")

    # Conditional noise only on matching (h, i) diagonal.
    noise_diag = np.empty(H * m, dtype=np.float64)
    for h in range(H):
        for i in range(m):
            idx = h * m + i
            if family == "nb":
                val = m1[h, i] + m2[h, i] / r[i]
            else:
                val = m1[h, i]
            if not math.isfinite(float(val)):
                raise FloatingPointError("non-finite conditional noise variance")
            noise_diag[idx] = float(val)
    cov_full = cov_lambda.copy()
    cov_full[np.arange(H * m), np.arange(H * m)] += noise_diag

    cov_cum = cov_full.reshape(H, m, H, m).sum(axis=(0, 2))
    cov_lambda_cum = cov_lambda.reshape(H, m, H, m).sum(axis=(0, 2))

    for name, arr in (("mean", m1), ("second", m2), ("cov_lambda", cov_lambda),
                      ("cov_full", cov_full), ("cov_cum", cov_cum),
                      ("cov_lambda_cum", cov_lambda_cum), ("noise_diag", noise_diag)):
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"non-finite {name} in assembled covariance")

    return {
        "status": "ok",
        "family": family,
        "order": int(order),
        "m": int(m),
        "H": int(H),
        "mean": m1,
        "second": m2,
        "cov_lambda": cov_lambda,
        "cov_lambda_cum": cov_lambda_cum,
        "cov_full": cov_full,
        "cov_cum": cov_cum,
        "conditional_noise_diagonal": noise_diag,
        "state_means": ms,
        "state_covariances": Ps,
        "loc": locs,
        "cov_eta": cov_eta,
        "eta_variance": eta_var,
        "diagnostics": {
            "state_covariance_symmetry_max_abs_before_sym": float(state_sym_before),
            "eta_variance_min": float(np.min(eta_var)),
            "eta_variance_max": float(np.max(eta_var)),
            "negative_eta_variance_count": int(np.sum(eta_var < 0.0)),
            "pair_moment_calls": int(n_pair_calls),
            "pair_moment_cells": int(n_pair_cells),
            "rho_clip_count_gt_1e_12": int(clip_count),
            "rho_abs_gt1_count": int(abs_gt1_count),
            "rho_max_abs_excess": float(max_abs_rho_excess),
            "rho_max_abs_raw": float(max_abs_rho_raw),
            "rho_clip_policy": "rho clipped to [-1,1] only for Gaussian integration covariance map; counts/excess recorded",
            "covariance_symmetry_assembly": "upper-triangle pair moments computed once and mirrored; cross-time blocks mirrored by transpose",
        },
    }


def _matrix_checks(S, label):
    S = np.asarray(S, dtype=np.float64)
    finite = bool(np.isfinite(S).all())
    if not finite:
        return {
            "label": label, "finite": False,
            "symmetry": {"ok": False, "max_abs_diff": None, "scale": None,
                         "threshold": None, "finite": False},
            "psd": {"ok": False, "min_eig": None, "max_eig": None,
                    "threshold": None, "finite": False},
        }
    sym_diff = float(np.max(np.abs(S - S.T))) if S.size else 0.0
    scale = max(1.0, float(np.max(np.abs(S)))) if S.size else 1.0
    sym_threshold = float(V.COV_SYM_TOL) * scale
    sym_ok = bool(sym_diff <= sym_threshold)
    Ssym = 0.5 * (S + S.T)
    eigs = np.linalg.eigvalsh(Ssym)
    min_eig = float(eigs[0]) if eigs.size else 0.0
    max_eig = float(eigs[-1]) if eigs.size else 0.0
    psd_threshold = float(V.COV_PSD_TOL) * max(1.0, max_eig)
    psd_ok = bool(min_eig >= -psd_threshold)
    return {
        "label": label,
        "finite": finite,
        "symmetry": {
            "ok": sym_ok,
            "max_abs_diff": sym_diff,
            "scale": scale,
            "threshold": sym_threshold,
            "tol": float(V.COV_SYM_TOL),
            "finite": True,
        },
        "psd": {
            "ok": psd_ok,
            "min_eig": min_eig,
            "max_eig": max_eig,
            "threshold": psd_threshold,
            "tol": float(V.COV_PSD_TOL),
            "matrix_for_eigenvalues": "0.5*(S+S.T)",
            "finite": True,
        },
    }


def _noise_mask_checks(rec):
    fam = rec["family"]
    cov_full = rec["cov_full"]
    cov_lambda = rec["cov_lambda"]
    noise_diag = rec["conditional_noise_diagonal"]
    n = cov_full.shape[0]
    diff = cov_full - cov_lambda
    off_mask = ~np.eye(n, dtype=bool)
    scale = max(1.0, float(np.max(np.abs(cov_full)))) if cov_full.size else 1.0
    off_max = float(np.max(np.abs(diff[off_mask]))) if np.any(off_mask) else 0.0
    off_threshold = float(V.COV_NOISE_MASK_TOL) * scale
    off_ok = bool(np.isfinite(off_max) and off_max <= off_threshold)
    diag_diff = np.diag(diff)
    diag_vs_expected = np.abs(diag_diff - noise_diag)
    diag_max_abs = float(np.max(diag_vs_expected)) if diag_vs_expected.size else 0.0
    diag_scale = max(1.0, float(np.max(np.abs(noise_diag)))) if noise_diag.size else 1.0
    diag_threshold = float(V.COV_NOISE_MASK_TOL) * diag_scale
    diag_ok = bool(np.isfinite(diag_max_abs) and diag_max_abs <= diag_threshold)
    # Expected conditional noise formula recorded explicitly for the family.
    if fam == "nb":
        expected_noise = np.empty_like(noise_diag)
        for h in range(H):
            for i in range(3):
                idx = h * 3 + i
                expected_noise[idx] = rec["mean"][h, i] + rec["second"][h, i] / SYNTH_PARAMS["r"][i]
        formula = "nb: E[lambda]+E[lambda^2]/r_i"
    else:
        expected_noise = rec["mean"].ravel()
        formula = "poisson: E[lambda]"
    formula_max_abs = float(np.max(np.abs(noise_diag - expected_noise)))
    return {
        "ok": bool(off_ok and diag_ok),
        "offdiag": {
            "ok": off_ok,
            "max_abs_diff": off_max,
            "scale": scale,
            "threshold": off_threshold,
            "tol": float(V.COV_NOISE_MASK_TOL),
            "n_nonmatching_entries": int(np.sum(off_mask)),
            "all_zero_exact": bool(off_max == 0.0),
        },
        "diagonal_matches_noise": {
            "ok": diag_ok,
            "max_abs_diff": diag_max_abs,
            "scale": diag_scale,
            "threshold": diag_threshold,
            "tol": float(V.COV_NOISE_MASK_TOL),
            "n_matching_entries": int(n),
        },
        "noise_formula": formula,
        "noise_formula_max_abs_diff": formula_max_abs,
        "noise_diagonal_finite": bool(np.isfinite(noise_diag).all()),
    }


def _diagonal_mixture_checks(rec, params):
    fam = rec["family"]
    H_ = rec["H"]
    m = rec["m"]
    loc = rec["loc"]
    eta_var = rec["eta_variance"]
    z, w, _ = C.gh_nodes(int(V.COV_GH_ORDER))
    # Independent 1D mixture variance: Var(E[Y|z]) + E[Var(Y|z)].
    mix_var = np.empty((H_, m), dtype=np.float64)
    mix_mean = np.empty((H_, m), dtype=np.float64)
    for h in range(H_):
        arg = loc[h, :, None] + np.sqrt(eta_var[h, :, None]) * z[None, :]
        g, _, _, _, _ = L2.smooth_exp_linear_eval(arg, params["tau"])
        lam = float(V.DT) * g
        m1 = np.sum(lam * w[None, :], axis=1)
        m2 = np.sum(lam * lam * w[None, :], axis=1)
        var_lam = m2 - m1 * m1
        var_cond = m1 + (m2 / params["r"] if fam == "nb" else 0.0)
        mix_mean[h] = m1
        mix_var[h] = var_lam + var_cond
    analytic_diag = np.diag(rec["cov_full"]).reshape(H_, m)
    abs_diff = np.abs(analytic_diag - mix_var)
    rel_diff = abs_diff / np.maximum(np.abs(mix_var), 1e-300)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    max_rel = float(np.max(rel_diff)) if rel_diff.size else 0.0
    ok = bool(np.isfinite(max_abs) and np.isfinite(max_rel)
              and max_rel <= float(V.COV_DIAG_VAR_RTOL))
    return {
        "ok": ok,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "rtol": float(V.COV_DIAG_VAR_RTOL),
        "mixture_variance": mix_var,
        "analytic_diagonal": analytic_diag,
        "formula": "Var(E[Y|z])+E[Var(Y|z)]",
        "mixture_mean_max_abs_diff_vs_analytic_mean": float(np.max(np.abs(mix_mean - rec["mean"]))),
    }


def _gh_convergence_checks(rec32, rec96, params):
    c32 = rec32["cov_full"]
    c96 = rec96["cov_full"]
    cum32 = rec32["cov_cum"]
    cum96 = rec96["cov_cum"]
    m32 = rec32["mean"]
    m96 = rec96["mean"]
    full_rel = float(np.linalg.norm(c32 - c96, "fro") / max(np.linalg.norm(c96, "fro"), 1e-300))
    cum_rel = float(np.linalg.norm(cum32 - cum96, "fro") / max(np.linalg.norm(cum96, "fro"), 1e-300))
    mean_abs = float(np.max(np.abs(m32 - m96))) if m32.size else 0.0
    mean_rel = float(np.max(np.abs(m32 - m96) / np.maximum(np.abs(m96), 1e-300))) if m32.size else 0.0
    full_ok = bool(np.isfinite(full_rel) and full_rel <= float(V.COV_GH_REL_FROB_TOL))
    cum_ok = bool(np.isfinite(cum_rel) and cum_rel <= float(V.COV_GH_REL_FROB_TOL))
    mean_ok = bool(np.isfinite(mean_abs) and mean_abs <= float(V.COV_GH_MEAN_TOL))
    return {
        "ok": bool(full_ok and cum_ok and mean_ok),
        "order": int(V.COV_GH_ORDER),
        "reference_order": int(V.COV_GH_REF_ORDER),
        "full_rel_frob": full_rel,
        "full_threshold": float(V.COV_GH_REL_FROB_TOL),
        "full_ok": full_ok,
        "cum_rel_frob": cum_rel,
        "cum_threshold": float(V.COV_GH_REL_FROB_TOL),
        "cum_ok": cum_ok,
        "mean_max_abs_diff": mean_abs,
        "mean_max_rel_diff": mean_rel,
        "mean_threshold": float(V.COV_GH_MEAN_TOL),
        "mean_ok": mean_ok,
    }


def _mc_checks(rec32, params, family):
    N = int(V.COV_MC_N)
    seed = int(V.COV_MC_SEED)
    rng = np.random.default_rng(seed)
    A, Q, Cm, b, r = (params[k] for k in ("A", "Q", "C", "b", "r"))
    tau = float(params["tau"])
    d = A.shape[0]
    m = Cm.shape[0]
    L0 = np.linalg.cholesky(params["P_end"])
    LQ = np.linalg.cholesky(Q)
    z = params["m_end"] + rng.standard_normal((N, d)) @ L0.T
    Y = np.empty((N, H * m), dtype=np.float64)
    sample_sum = np.zeros((N, m), dtype=np.float64)
    nonfinite_y = 0
    for h in range(H):
        z = z @ A.T + rng.standard_normal((N, d)) @ LQ.T
        eta = z @ Cm.T + b
        g, _, _, _, _ = L2.smooth_exp_linear_eval(eta, tau)
        lam = float(V.DT) * g
        if not np.isfinite(lam).all() or np.any(lam < 0.0):
            raise FloatingPointError("non-finite or negative MC lambda")
        if family == "nb":
            shape = np.broadcast_to(r, (N, m))
            gam = rng.gamma(shape=shape, scale=lam / r)
            y = rng.poisson(gam)
        else:
            y = rng.poisson(lam)
        yf = np.asarray(y, dtype=np.float64)
        if not np.isfinite(yf).all():
            nonfinite_y += int(np.sum(~np.isfinite(yf)))
            raise FloatingPointError("non-finite MC observation")
        Y[:, h * m:(h + 1) * m] = yf
        sample_sum += yf
    sample_mean = np.mean(Y, axis=0)
    sample_cov = np.cov(Y, rowvar=False, ddof=0)
    sample_cum = np.cov(sample_sum, rowvar=False, ddof=0)
    analytic_mean = rec32["mean"].ravel()
    analytic_cov = rec32["cov_full"]
    analytic_cum = rec32["cov_cum"]
    full_rel = float(np.linalg.norm(sample_cov - analytic_cov, "fro")
                     / max(np.linalg.norm(analytic_cov, "fro"), 1e-300))
    cum_rel = float(np.linalg.norm(sample_cum - analytic_cum, "fro")
                    / max(np.linalg.norm(analytic_cum, "fro"), 1e-300))
    mean_abs_diff = np.abs(sample_mean - analytic_mean)
    mean_norm_max = float(np.max(mean_abs_diff / np.maximum(1.0, np.abs(analytic_mean))))
    mean_rel_max = float(np.max(mean_abs_diff / np.maximum(np.abs(analytic_mean), 1e-300)))
    mean_max_abs = float(np.max(mean_abs_diff))
    full_ok = bool(np.isfinite(full_rel) and full_rel <= float(V.COV_MC_FULL_REL_FROB_TOL))
    cum_ok = bool(np.isfinite(cum_rel) and cum_rel <= float(V.COV_MC_CUM_REL_FROB_TOL))
    mean_ok = bool(np.isfinite(mean_norm_max) and mean_norm_max <= float(V.COV_MC_MEAN_NORM_TOL))
    sample_eigs = np.linalg.eigvalsh(0.5 * (sample_cov + sample_cov.T))
    sample_cum_eigs = np.linalg.eigvalsh(0.5 * (sample_cum + sample_cum.T))
    all_finite = bool(np.isfinite(Y).all() and np.isfinite(sample_cov).all()
                      and np.isfinite(sample_cum).all() and np.isfinite(sample_mean).all())
    return {
        "ok": bool(full_ok and cum_ok and mean_ok and all_finite and nonfinite_y == 0),
        "seed": seed,
        "N": N,
        "ddof": 0,
        "dropped_samples": 0,
        "nonfinite_samples": int(nonfinite_y),
        "all_finite": all_finite,
        "n_samples": int(Y.shape[0]),
        "full_rel_frob": full_rel,
        "full_threshold": float(V.COV_MC_FULL_REL_FROB_TOL),
        "full_ok": full_ok,
        "cum_rel_frob": cum_rel,
        "cum_threshold": float(V.COV_MC_CUM_REL_FROB_TOL),
        "cum_ok": cum_ok,
        "mean_normalized_max": mean_norm_max,
        "mean_normalized_definition": "max_i |mc_mean_i - analytic_m1_i| / max(1, |analytic_m1_i|)",
        "mean_threshold": float(V.COV_MC_MEAN_NORM_TOL),
        "mean_ok": mean_ok,
        "mean_max_abs_diff": mean_max_abs,
        "mean_max_rel_diff": mean_rel_max,
        "sample_mean": sample_mean,
        "sample_cov": sample_cov,
        "sample_cum_cov": sample_cum,
        "sample_cov_min_eig": float(sample_eigs[0]) if sample_eigs.size else 0.0,
        "sample_cum_cov_min_eig": float(sample_cum_eigs[0]) if sample_cum_eigs.size else 0.0,
        "analytic_mean": analytic_mean,
        "analytic_cov": analytic_cov,
        "analytic_cum_cov": analytic_cum,
    }


def _family_record(params, family):
    r32 = _assemble_analytic(params, family, int(V.COV_GH_ORDER))
    r96 = _assemble_analytic(params, family, int(V.COV_GH_REF_ORDER))
    full_chk = _matrix_checks(r32["cov_full"], "cov_full")
    cum_chk = _matrix_checks(r32["cov_cum"], "cov_cum")
    noise_chk = _noise_mask_checks(r32)
    diag_chk = _diagonal_mixture_checks(r32, params)
    gh_chk = _gh_convergence_checks(r32, r96, params)
    mc_chk = _mc_checks(r32, params, family)
    checks = {
        "finite": bool(r32["status"] == "ok"
                       and full_chk["finite"] and cum_chk["finite"]
                       and all(a is not None and math.isfinite(float(a))
                               for a in (full_chk["symmetry"]["max_abs_diff"],
                                         full_chk["psd"]["min_eig"],
                                         cum_chk["symmetry"]["max_abs_diff"],
                                         cum_chk["psd"]["min_eig"]))),
        "cov_full_symmetry": full_chk["symmetry"],
        "cov_full_psd": full_chk["psd"],
        "cov_cum_symmetry": cum_chk["symmetry"],
        "cov_cum_psd": cum_chk["psd"],
        "noise_mask": noise_chk,
        "diagonal_mixture_variance": diag_chk,
        "gh_convergence": gh_chk,
        "mc": mc_chk,
    }
    gate = bool(
        checks["finite"]
        and full_chk["symmetry"]["ok"] and full_chk["psd"]["ok"]
        and cum_chk["symmetry"]["ok"] and cum_chk["psd"]["ok"]
        and noise_chk["ok"] and diag_chk["ok"] and gh_chk["ok"] and mc_chk["ok"]
    )
    return {
        "family": family,
        "status": "ok",
        "gate_pass": gate,
        "link": "exp_linear",
        "smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
        "true_link_tau": float(params["tau"]),
        "r_used": (params["r"].tolist() if family == "nb" else None),
        "order32": {
            "order": int(V.COV_GH_ORDER),
            "mean": r32["mean"],
            "second": r32["second"],
            "cov_lambda": r32["cov_lambda"],
            "cov_lambda_cum": r32["cov_lambda_cum"],
            "cov_full": r32["cov_full"],
            "cov_cum": r32["cov_cum"],
            "conditional_noise_diagonal": r32["conditional_noise_diagonal"],
            "state_means": r32["state_means"],
            "state_covariances": r32["state_covariances"],
            "loc": r32["loc"],
            "cov_eta": r32["cov_eta"],
            "eta_variance": r32["eta_variance"],
            "diagnostics": r32["diagnostics"],
        },
        "order96_reference": {
            "order": int(V.COV_GH_REF_ORDER),
            "mean": r96["mean"],
            "second": r96["second"],
            "cov_full": r96["cov_full"],
            "cov_cum": r96["cov_cum"],
            "cov_lambda": r96["cov_lambda"],
            "cov_lambda_cum": r96["cov_lambda_cum"],
            "conditional_noise_diagonal": r96["conditional_noise_diagonal"],
            "diagnostics": r96["diagnostics"],
        },
        "checks": checks,
        "all_finite": bool(checks["finite"] and mc_chk["all_finite"] and gh_chk["ok"]),
    }


def _v1_g_check():
    rel = "results/magi_hg/etgi_v1_g_eval.json"
    path = ROOT / rel
    proto = V.load_json(V.PROTOCOL_PATH)
    expected_sha = (proto.get("v1_frozen") or {}).get(rel)
    try:
        sha_before = V.sha_file(path)
        doc = V.load_json(path)
        gates = doc.get("gates")
        g_gate = doc.get("g_gate") if isinstance(doc.get("g_gate"), dict) else {}
        blocked_by_f_gate = bool(doc.get("blocked_by_f_gate") is True)
        g_gate_pass = bool(g_gate.get("pass") is True)
        gates_all_ok = bool(isinstance(gates, dict) and gates.get("all_ok") is True)
        promotion = doc.get("promotion")
        scored = doc.get("scored")
        still_blocked = bool(
            blocked_by_f_gate and (not g_gate_pass) and (not gates_all_ok)
            and promotion == "none" and scored is False
            and doc.get("real_panel_joint_fit_authorized") is False
            and doc.get("real_panel_joint_fit_executed") is False
        )
        sha_after = V.sha_file(path)
        unchanged = bool(sha_before == sha_after)
        sha_matches_frozen = bool(expected_sha is not None and sha_before == expected_sha)
        ok = bool(unchanged and sha_matches_frozen and still_blocked)
        return {
            "ok": ok,
            "path": rel,
            "schema": doc.get("schema"),
            "expected_frozen_sha256": expected_sha,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "unchanged_during_run": unchanged,
            "sha_matches_frozen": sha_matches_frozen,
            "blocked_by_f_gate": blocked_by_f_gate,
            "g_gate_pass": g_gate_pass,
            "gates": gates,
            "promotion": promotion,
            "scored": scored,
            "all_finite": doc.get("all_finite"),
            "still_blocked": still_blocked,
            "real_panel_joint_fit_authorized": doc.get("real_panel_joint_fit_authorized"),
            "real_panel_joint_fit_executed": doc.get("real_panel_joint_fit_executed"),
            "v1_modified": not unchanged,
            "note": "v1 G JSON is read-only in v2; v1 C2 failure remains frozen and v1 G remains blocked",
        }
    except Exception as exc:
        return {
            "ok": False,
            "path": rel,
            "error": f"{type(exc).__name__}: {exc}",
            "expected_frozen_sha256": expected_sha,
            "still_blocked": False,
            "v1_modified": None,
        }


def _params_json(params):
    return {k: (float(v) if k == "tau" else v) for k, v in params.items()}


def formal() -> dict:
    t0 = time.time()
    header = V.artifact_header(SCHEMA)
    params = _validate_params(SYNTH_PARAMS)
    families = {}
    for fam in FAMILIES:
        try:
            families[fam] = _family_record(params, fam)
        except Exception as exc:
            families[fam] = {
                "family": fam,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "gate_pass": False,
                "all_finite": False,
                "checks": {"finite": False},
            }
    v1g = _v1_g_check()
    nb_gate = bool(families["nb"].get("gate_pass") is True)
    poisson_gate = bool(families["poisson"].get("gate_pass") is True)
    cov_gate = bool(nb_gate and poisson_gate and v1g.get("ok") is True)
    all_family_finite = bool(
        families["nb"].get("all_finite") is True
        and families["poisson"].get("all_finite") is True
    )
    out = dict(header)
    out.update({
        "module": "experiments.magi_hg_round.etgi_v2_g_eval",
        "status_text": V.STATUS_TEXT,
        "gate_name": "P0-COV",
        "gate_order": ["P0-COV"],
        "gates": {
            "P0-COV": cov_gate,
            "P0-COV-NB": nb_gate,
            "P0-COV-POISSON": poisson_gate,
            "V1-G-PRESERVE": bool(v1g.get("ok") is True),
        },
        "cov_gate_pass": cov_gate,
        "nb_gate_pass": nb_gate,
        "poisson_gate_pass": poisson_gate,
        "synthetic_params": _params_json(params),
        "forecast": {
            "H": int(H),
            "time_convention": "forecast steps h=1..H from saved latent (m_end,P_end) at time 0",
            "state_transition": "m_h=A m_{h-1}; P_h=A P_{h-1} A^T+Q",
            "eta": "eta_{h,i}=(C z_h+b)_i; lambda=DT*g_smooth_exp_linear(eta;tau)",
            "full_cov_dim": int(H * params["C"].shape[0]),
            "cumulative_H": int(H),
            "components": "same-time cross-probe + cross-time lambda covariance + matching-diagonal conditional noise",
        },
        "families": families,
        "v1_g_preserved": v1g,
        "compliance": {
            "v1_unchanged": bool(v1g.get("unchanged_during_run") is True
                                 and v1g.get("sha_matches_frozen") is True),
            "no_v1_rewrite": True,
            "v1_g_still_blocked": bool(v1g.get("still_blocked") is True),
            "no_silent_sample_or_cov_clip": True,
            "rho_clip_explicit_integration_mapping": True,
            "no_mc_sample_drop": True,
            "no_p1_p2": True,
            "no_real_panel_joint_fit": True,
            "no_promotion": True,
            "scored": False,
        },
        "protocol_constants": {
            "cov_gh_order": int(V.COV_GH_ORDER),
            "cov_gh_ref_order": int(V.COV_GH_REF_ORDER),
            "cov_mc_n": int(V.COV_MC_N),
            "cov_mc_seed": int(V.COV_MC_SEED),
            "cov_h": int(V.COV_H),
            "cov_sym_tol": float(V.COV_SYM_TOL),
            "cov_psd_tol": float(V.COV_PSD_TOL),
            "cov_noise_mask_tol": float(V.COV_NOISE_MASK_TOL),
            "cov_diag_var_rtol": float(V.COV_DIAG_VAR_RTOL),
            "cov_gh_rel_frob_tol": float(V.COV_GH_REL_FROB_TOL),
            "cov_gh_mean_tol": float(V.COV_GH_MEAN_TOL),
            "cov_mc_full_rel_frob_tol": float(V.COV_MC_FULL_REL_FROB_TOL),
            "cov_mc_cum_rel_frob_tol": float(V.COV_MC_CUM_REL_FROB_TOL),
            "cov_mc_mean_norm_tol": float(V.COV_MC_MEAN_NORM_TOL),
            "exp_linear_smooth_width": float(V.EXP_LINEAR_SMOOTH_WIDTH),
        },
        "runtime_seconds": float(time.time() - t0),
        "all_finite": False,
    })
    out["frozen_checks"] = {
        "protocol_sha256": out["protocol_sha256"],
        "protocol_file_sha256": out["protocol_file_sha256"],
        "design_sha256": out["design_sha256"],
        "v1_g_expected_sha256": v1g.get("expected_frozen_sha256"),
        "v1_g_sha256_before": v1g.get("sha256_before"),
        "v1_g_sha256_after": v1g.get("sha256_after"),
        "v1_g_unchanged": bool(v1g.get("unchanged_during_run") is True),
        "v1_g_still_blocked": bool(v1g.get("still_blocked") is True),
        "v1_preserved": bool(v1g.get("ok") is True),
        "all_ok": bool(v1g.get("ok") is True),
    }
    out_native = jnative(out)
    out_native["all_finite"] = bool(
        all_family_finite and v1g.get("ok") is True
        and V.all_finite_obj(out_native)
    )
    if not V.all_finite_obj(out_native):
        raise RuntimeError("g_eval artifact contains nonfinite values")
    V.write_json(V.G_PATH, out_native)
    print(json.dumps({
        "path": str(V.G_PATH.relative_to(ROOT)),
        "cov_gate_pass": cov_gate,
        "nb_gate_pass": nb_gate,
        "poisson_gate_pass": poisson_gate,
        "v1_g_ok": bool(v1g.get("ok") is True),
        "v1_g_still_blocked": bool(v1g.get("still_blocked") is True),
        "nb_checks": {
            k: families["nb"].get("checks", {}).get(k, {}).get("ok")
            if isinstance(families["nb"].get("checks", {}).get(k), dict) else families["nb"].get("checks", {}).get(k)
            for k in ("finite", "cov_full_symmetry", "cov_full_psd", "cov_cum_symmetry",
                      "cov_cum_psd", "noise_mask", "diagonal_mixture_variance",
                      "gh_convergence", "mc")
        },
        "poisson_checks": {
            k: families["poisson"].get("checks", {}).get(k, {}).get("ok")
            if isinstance(families["poisson"].get("checks", {}).get(k), dict) else families["poisson"].get("checks", {}).get(k)
            for k in ("finite", "cov_full_symmetry", "cov_full_psd", "cov_cum_symmetry",
                      "cov_cum_psd", "noise_mask", "diagonal_mixture_variance",
                      "gh_convergence", "mc")
        },
        "runtime_seconds": out["runtime_seconds"],
        "all_finite": out_native["all_finite"],
    }, indent=1))
    return out_native


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["formal"])
    args = ap.parse_args()
    if args.mode == "formal":
        formal()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
