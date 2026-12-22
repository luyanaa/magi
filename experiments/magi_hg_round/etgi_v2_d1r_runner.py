#!/usr/bin/env python3
"""ETGI v2 D1-R Phase 1 runner: d=1 Exp-Poisson Recovery Mechanism Isolation.

Modes:
  smoke   - Full R0 oracle checks + 1-seed check across R1/R2/R3/R4/S1 (no overwrite of formal file).
  formal  - Full frozen Phase 1 run (R0 + 310 fits) writing results/magi_hg/etgi_v2_d1r_results.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_d1r_common as R
from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r_laplace as L1


# ---------------------------------------------------------------------------
# Initialization helpers (natural-scale 3-tier perturbations)
# ---------------------------------------------------------------------------

def make_init_raw(
    truth_params: dict[str, Any],
    prob_blocks: list[tuple[str, int, int]],
    bounds: np.ndarray,
    gauge: str,
    tier: str,
    seed_key: tuple[Any, ...],
) -> np.ndarray:
    """Create natural-scale initialization in raw space."""
    if tier == "truth":
        return L1.encode_params(truth_params, prob_blocks, bounds, gauge)
    rng = np.random.default_rng(R.d1r_seed("init", tier, *seed_key))
    p0 = {
        "A": float(truth_params["A"]),
        "Q": float(truth_params["Q"]),
        "mu0": float(truth_params["mu0"]),
        "V0": float(truth_params["V0"]),
        "C": np.asarray(truth_params["C"], dtype=np.float64).copy(),
        "b": np.asarray(truth_params["b"], dtype=np.float64).copy(),
    }
    M = p0["C"].shape[0]
    block_names = {b[0] for b in prob_blocks}
    if tier == "local":
        def eps():
            return float(np.clip(rng.standard_normal(), -2.0, 2.0))
        if "alpha" in block_names:
            p0["A"] = float(np.clip(p0["A"] + 0.08 * eps(), -0.95, 0.95))
        if "log_sigma_Q" in block_names:
            p0["Q"] = p0["Q"] * math.exp(2.0 * 0.10 * eps())
        if "mu0" in block_names:
            p0["mu0"] = p0["mu0"] + 0.15 * eps()
        if "log_sigma_V0" in block_names:
            p0["V0"] = p0["V0"] * math.exp(2.0 * 0.10 * eps())
        if "C_free" in block_names:
            for j in range(1, M):
                p0["C"][j] = p0["C"][j] * (1.0 + 0.10 * eps())
        elif "C_all" in block_names:
            for j in range(M):
                p0["C"][j] = p0["C"][j] * (1.0 + 0.10 * eps())
        if "b" in block_names:
            for j in range(M):
                p0["b"][j] = p0["b"][j] + 0.10 * eps()
    elif tier == "hard":
        def uni():
            return float(rng.uniform(-1.0, 1.0))
        if "alpha" in block_names:
            p0["A"] = float(np.clip(p0["A"] + 0.35 * uni(), -0.95, 0.95))
        if "log_sigma_Q" in block_names:
            p0["Q"] = p0["Q"] * math.exp(2.0 * 0.70 * uni())
        if "mu0" in block_names:
            p0["mu0"] = p0["mu0"] + 1.0 * uni()
        if "log_sigma_V0" in block_names:
            p0["V0"] = p0["V0"] * math.exp(2.0 * 0.70 * uni())
        if "C_free" in block_names:
            for j in range(1, M):
                p0["C"][j] = p0["C"][j] + 0.80 * uni()
        elif "C_all" in block_names:
            p0["C"][0] = max(0.05, p0["C"][0] * math.exp(0.60 * uni()))
            for j in range(1, M):
                p0["C"][j] = p0["C"][j] + 0.80 * uni()
        if "b" in block_names:
            for j in range(M):
                p0["b"][j] = p0["b"][j] + 0.80 * uni()
    else:
        raise ValueError(f"unknown init tier: {tier}")
    return L1.encode_params(p0, prob_blocks, bounds, gauge)


def _eval_init_diag(
    init_params: dict[str, Any],
    truth_unit: dict[str, Any],
    truth_nll: dict[str, Any],
    Y_test: np.ndarray,
    include_init: bool,
) -> dict[str, Any]:
    init_u = R.convert_params_to_unit_pinf(init_params)
    perr = R.param_rel_error(init_u, truth_unit, include_init=include_init)
    mrec = G1.moment_recovery_metrics(init_u, truth_unit)
    tnll = G1.eval_predictive_nlls(Y_test, init_u)
    cj_gap = None
    if tnll.get("ok") and truth_nll.get("ok"):
        cj_gap = float(tnll["causal_joint_nll"] - truth_nll["causal_joint_nll"])
    return {
        "param_err_unit": perr,
        "stat_mean_rel": (mrec["stationary"]["mean_rel"] if mrec.get("ok") else None),
        "stat_var_rel": (mrec["stationary"]["var_rel"] if mrec.get("ok") else None),
        "stat_cov_frob_rel": (mrec["stationary"]["cov_frob_rel"] if mrec.get("ok") else None),
        "causal_joint_nll_gap": cj_gap,
    }


def _path_delta_laplace(
    lap_prob: L1.ExpPoisson1DProblem,
    grid_prob: G1.ExpPoisson1DGridProblem,
    raw_start: np.ndarray,
    raw_end: np.ndarray,
    n_pts: int = 5,
) -> list[dict[str, Any]]:
    rows = []
    for alpha in np.linspace(0.0, 1.0, n_pts):
        x = (1.0 - float(alpha)) * raw_start + float(alpha) * raw_end
        try:
            ll_l = lap_prob.eval_loglik_only(x)
            ll_g = grid_prob.eval_loglik_only(x)
            rows.append({
                "t": float(alpha),
                "ll_laplace": float(ll_l),
                "ll_grid": float(ll_g),
                "delta_laplace": float(ll_l - ll_g),
                "ok": True,
            })
        except Exception as exc:
            rows.append({"t": float(alpha), "ok": False, "error": str(exc)[:150]})
    return rows


# ---------------------------------------------------------------------------
# R0: Numerical & Reference Oracle
# ---------------------------------------------------------------------------

def _mpmath_mode_ref(y: np.ndarray, A: float, Q: float, mu0: float, V0: float, C: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """50-digit mpmath exact Newton mode + logdet(H) reference for d=1 Exp-Poisson."""
    import mpmath as mp

    mp.mp.dps = R.R0_MPMATH_DPS
    T, M = y.shape
    dt_m = mp.mpf(str(R.DT))
    logdt_m = mp.log(dt_m)
    A_m = mp.mpf(repr(float(A)))
    Q_m = mp.mpf(repr(float(Q)))
    mu0_m = mp.mpf(repr(float(mu0)))
    V0_m = mp.mpf(repr(float(V0)))
    invQ = 1 / Q_m
    invV0 = 1 / V0_m
    log2pi = mp.log(2 * mp.pi)
    C_m = [mp.mpf(repr(float(v))) for v in C]
    b_m = [mp.mpf(repr(float(v))) for v in b]
    y_m = [[mp.mpf(int(y[t, j])) for j in range(M)] for t in range(T)]
    ylf_m = [[mp.loggamma(y_m[t][j] + 1) for j in range(M)] for t in range(T)]

    def eval_fgh(zv):
        g = [mp.mpf(0)] * T
        d = [mp.mpf(0)] * T
        s = [mp.mpf(0)] * max(T - 1, 0)
        r0 = zv[0] - mu0_m
        f = mp.mpf("0.5") * (log2pi + mp.log(V0_m) + r0 * r0 * invV0)
        g[0] += r0 * invV0
        d[0] += invV0
        if T > 1:
            f += mp.mpf("0.5") * (T - 1) * (log2pi + mp.log(Q_m))
            for t in range(T - 1):
                rt = zv[t + 1] - A_m * zv[t]
                f += mp.mpf("0.5") * rt * rt * invQ
                g[t + 1] += rt * invQ
                g[t] -= A_m * rt * invQ
                d[t] += A_m * A_m * invQ
                d[t + 1] += invQ
                s[t] = -A_m * invQ
        for t in range(T):
            zt = zv[t]
            for j in range(M):
                eta = C_m[j] * zt + b_m[j]
                lam = mp.exp(logdt_m + eta)
                f += lam - y_m[t][j] * (logdt_m + eta) + ylf_m[t][j]
                g[t] += C_m[j] * (lam - y_m[t][j])
                d[t] += C_m[j] * C_m[j] * lam
        return f, g, d, s

    def tri_chol_solve(d, s, rhs):
        Ld = [mp.mpf(0)] * T
        Ls = [mp.mpf(0)] * max(T - 1, 0)
        Ld[0] = mp.sqrt(d[0])
        for t in range(T - 1):
            Ls[t] = s[t] / Ld[t]
            Ld[t + 1] = mp.sqrt(d[t + 1] - Ls[t] * Ls[t])
        yy = [mp.mpf(0)] * T
        yy[0] = rhs[0] / Ld[0]
        for t in range(1, T):
            yy[t] = (rhs[t] - Ls[t - 1] * yy[t - 1]) / Ld[t]
        xx = [mp.mpf(0)] * T
        xx[T - 1] = yy[T - 1] / Ld[T - 1]
        for t in range(T - 2, -1, -1):
            xx[t] = (yy[t] - Ls[t] * xx[t + 1]) / Ld[t]
        ld = 2 * sum(mp.log(v) for v in Ld)
        return xx, ld

    z = [mu0_m] * T
    for t in range(1, T):
        z[t] = A_m * z[t - 1]
    for _ in range(40):
        f, g, d, s = eval_fgh(z)
        dz, ld = tri_chol_solve(d, s, [-gv for gv in g])
        step_inf = max(abs(v) for v in dz)
        if step_inf < mp.mpf("1e-40"):
            break
        alpha = mp.mpf(1)
        gT = sum(g[t] * dz[t] for t in range(T))
        while alpha > mp.mpf("1e-12"):
            zt = [z[t] + alpha * dz[t] for t in range(T)]
            ft, _, _, _ = eval_fgh(zt)
            if ft <= f + mp.mpf("1e-4") * alpha * gT:
                z = zt
                break
            alpha *= mp.mpf("0.5")
    f, g, d, s = eval_fgh(z)
    _, ld = tri_chol_solve(d, s, [mp.mpf(0)] * T)
    obj = f + mp.mpf("0.5") * ld - mp.mpf("0.5") * T * log2pi
    return {"z": z, "f": f, "logdet": ld, "obj": obj, "eval_f": lambda zv: eval_fgh([mp.mpf(repr(float(v))) for v in zv])[0]}


def _torch_laplace_grad_check(Y: np.ndarray, params: dict[str, Any], gauge: str, stationary_init: bool, raw: np.ndarray) -> dict[str, Any]:
    """Independent PyTorch float64 autograd verification of Laplace objective & gradient."""
    import torch

    torch.set_num_threads(1)
    N, T, M = Y.shape
    lap_prob = L1.ExpPoisson1DProblem(Y, params, gauge, stationary_init, R.make_fit_flags("free_init_dyn" if not stationary_init else "stationary_dyn"))
    obj_np, g_np, meta_np = lap_prob.eval_obj_grad(raw, warm=False)
    z_np = meta_np["z_modes"]

    x_t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    Y_t = torch.tensor(Y, dtype=torch.float64)
    Ylf_t = torch.lgamma(Y_t + 1.0)
    logdt = math.log(R.DT)
    log2pi = math.log(2.0 * math.pi)

    def unpack_torch(xv):
        A = torch.tensor(float(params["A"]), dtype=torch.float64)
        Q = torch.tensor(float(params["Q"]), dtype=torch.float64)
        mu0 = torch.tensor(float(params["mu0"]), dtype=torch.float64)
        V0 = torch.tensor(float(params["V0"]), dtype=torch.float64)
        C = torch.tensor(params["C"], dtype=torch.float64)
        b = torch.tensor(params["b"], dtype=torch.float64)
        for name, s, e in lap_prob.blocks:
            if name == "alpha":
                A = R.RHO_MAX * torch.tanh(xv[s])
            elif name == "log_sigma_Q":
                Q = torch.exp(2.0 * xv[s])
            elif name == "mu0":
                mu0 = xv[s]
            elif name == "log_sigma_V0":
                V0 = torch.exp(2.0 * xv[s])
            elif name == "C_free":
                C = torch.cat([torch.tensor([1.0], dtype=torch.float64), xv[s:e]])
            elif name == "C_all":
                C = xv[s:e]
            elif name == "b":
                b = xv[s:e]
        if gauge == "unit_pinf":
            Q = 1.0 - A * A
            if stationary_init:
                mu0 = torch.tensor(0.0, dtype=torch.float64)
                V0 = torch.tensor(1.0, dtype=torch.float64)
        elif stationary_init:
            mu0 = torch.tensor(0.0, dtype=torch.float64)
            V0 = Q / (1.0 - A * A)
        return A, Q, mu0, V0, C, b

    def joint_f(zn, xv):
        A, Q, mu0, V0, C, b = unpack_torch(xv)
        f = 0.5 * (log2pi + torch.log(V0) + (zn[0] - mu0) ** 2 / V0)
        if T > 1:
            r = zn[1:] - A * zn[:-1]
            f = f + 0.5 * (T - 1) * (log2pi + torch.log(Q)) + 0.5 * torch.sum(r * r) / Q
        eta = zn[:, None] * C[None, :] + b[None, :]
        lam = torch.exp(logdt + eta)
        f = f + torch.sum(lam - Y_t_n * (logdt + eta) + Ylf_t_n)
        return f

    # Implicit differentiation via autograd: J = sum_n [f(z*) + 0.5*logdet(H(z*)) - 0.5*T*log2pi]
    # Use dz*/dx = -H^{-1} d(grad_z f)/dx computed cleanly by dense autograd Hessian.
    obj_total = torch.tensor(0.0, dtype=torch.float64)
    g_total = torch.zeros_like(x_t)
    for n in range(N):
        Y_t_n = Y_t[n]
        Ylf_t_n = Ylf_t[n]
        zn = torch.tensor(z_np[n], dtype=torch.float64, requires_grad=True)
        fn = joint_f(zn, x_t)
        gz = torch.autograd.grad(fn, zn, create_graph=True)[0]
        H = torch.stack([torch.autograd.grad(gz[i], zn, create_graph=True, retain_graph=True)[0] for i in range(T)])
        L = torch.linalg.cholesky(H)
        ld = 2.0 * torch.sum(torch.log(torch.diag(L)))
        jn = fn + 0.5 * ld - 0.5 * T * log2pi
        obj_total = obj_total + jn.detach()
        # Explicit grad wrt x at fixed z
        gx_exp = torch.autograd.grad(jn, x_t, retain_graph=True)[0]
        # Implicit grad: (d(0.5*ld)/dz)^T (-H^{-1} d(gz)/dx)
        ell_z = torch.autograd.grad(0.5 * ld, zn, retain_graph=True)[0]
        w = torch.cholesky_solve(ell_z[:, None], L).squeeze(1).detach()
        gx_imp = -torch.autograd.grad(torch.sum(w * gz), x_t, retain_graph=True)[0]
        g_total = g_total + gx_exp.detach() + gx_imp.detach()

    g_torch = g_total.numpy()
    obj_diff = float(abs(float(obj_total.item()) - obj_np))
    abs_err = float(np.max(np.abs(g_torch - g_np)))
    rel_err = float(np.max(np.abs(g_torch - g_np) / np.maximum(np.abs(g_torch), 1.0)))
    ok = bool(obj_diff <= 1.0e-10 and abs_err <= R.R0_TORCH_GRAD_ATOL and rel_err <= R.R0_TORCH_GRAD_RTOL)
    return {
        "ok": ok,
        "obj_diff": obj_diff,
        "max_abs_grad_diff": abs_err,
        "max_rel_grad_diff": rel_err,
    }


def _fd_grad_check(eval_fn, raw: np.ndarray, g_ana: np.ndarray, eps: float, tol: float) -> dict[str, Any]:
    g_fd = np.empty_like(raw)
    for i in range(raw.size):
        ei = np.zeros_like(raw)
        ei[i] = eps
        fp = eval_fn(raw + ei)
        fm = eval_fn(raw - ei)
        g_fd[i] = (fp - fm) / (2.0 * eps)
    abs_d = np.abs(g_ana - g_fd)
    rel_d = abs_d / np.maximum(np.maximum(np.abs(g_ana), np.abs(g_fd)), 1.0)
    max_abs = float(np.max(abs_d))
    max_rel = float(np.max(rel_d))
    return {
        "ok": bool(max_rel <= tol and np.isfinite(g_fd).all()),
        "eps": float(eps),
        "tol": float(tol),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
    }


def run_r0() -> dict[str, Any]:
    """Run complete R0 numerical and reference oracle suite."""
    import mpmath as mp

    t0 = time.perf_counter()
    # 1. mpmath 50-digit mode cert validation (3 cases)
    mp_cases = []
    for label, anchor, gauge, Q_override in [
        ("hi_snr_unit", "hi_snr", "unit_pinf", None),
        ("d1_sparse_unit", "d1_sparse", "unit_pinf", None),
        ("stiff_q1e4_canon", "d1_sparse", "canonical_c0", 1.0e-4),
    ]:
        truth_u = R.build_anchor_truth(anchor, M=3, gauge="unit_pinf", stationary_init=True)
        _, Y = R.simulate_exp_poisson_1d(truth_u, N=1, T=40, seed_key=("r0_mp", label))
        p_case = R.build_anchor_truth(anchor, M=3, gauge=gauge, stationary_init=True)
        if Q_override is not None:
            p_case["Q"] = float(Q_override)
            p_case["V0"] = float(Q_override) / (1.0 - p_case["A"] ** 2)
        lp = L1.ExpPoisson1DProblem(Y, p_case, gauge, True, R.make_fit_flags("stationary_dyn"))
        raw = lp.encode(p_case)
        obj_f64, _, meta = lp.eval_obj_grad(raw, warm=False)
        mp_ref = _mpmath_mode_ref(Y[0], p_case["A"], p_case["Q"], p_case["mu0"], p_case["V0"], p_case["C"], p_case["b"])
        z_f64 = meta["z_modes"][0]
        z_err = max(float(abs(mp.mpf(repr(float(z_f64[t]))) - mp_ref["z"][t])) for t in range(len(z_f64)))
        obj_err = float(abs(mp.mpf(repr(float(obj_f64))) - mp_ref["obj"]))
        f_gap = float(mp_ref["eval_f"](z_f64) - mp_ref["f"])
        ok = bool(
            meta["cert_ok"]
            and z_err <= R.R0_MPMATH_MODE_TOL
            and obj_err <= R.R0_MPMATH_OBJ_TOL
            and f_gap <= max(10.0 * meta["max_newton_dec_err"], 1.0e-14)
        )
        mp_cases.append({
            "label": label,
            "ok": ok,
            "cert_ok": bool(meta["cert_ok"]),
            "mode_z_max_err": z_err,
            "obj_abs_err": obj_err,
            "true_f_gap_vs_mpmath": f_gap,
            "reported_nd_err": float(meta["max_newton_dec_err"]),
            "reported_step_inf": float(meta["max_step_inf"]),
            "reported_scaled_grad": float(meta["max_scaled_grad_inf"]),
            "reported_raw_grad": float(meta["max_grad_inf"]),
            "iters": int(meta["max_mode_iters"]),
        })

    # 2. PyTorch float64 autograd + FD for Laplace & Grid Fisher-identity gradients (3 configs)
    grad_checks = []
    for label, anchor, gauge, stationary_init, N_sim in [
        ("canonical_c0_stat", "hi_snr", "canonical_c0", True, 1),
        ("unit_pinf_stat", "hi_snr", "unit_pinf", True, 1),
        ("unit_pinf_r4_N5", "hi_snr", "unit_pinf", False, 5),
    ]:
        truth_u = R.build_anchor_truth(anchor, M=3, gauge="unit_pinf", stationary_init=stationary_init)
        _, Y = R.simulate_exp_poisson_1d(truth_u, N=N_sim, T=25, seed_key=("r0_grad", label))
        p_t = R.build_anchor_truth(anchor, M=3, gauge=gauge, stationary_init=stationary_init)
        ff = R.make_fit_flags("stationary_dyn" if stationary_init else "free_init_dyn")
        lp = L1.ExpPoisson1DProblem(Y, p_t, gauge, stationary_init, ff)
        # Test at slightly perturbed interior point so no gradient vanishes accidentally
        raw = make_init_raw(p_t, lp.blocks, lp.bounds, gauge, "local", ("r0_grad", label))
        torch_res = _torch_laplace_grad_check(Y, p_t, gauge, stationary_init, raw)
        _, g_lap, _ = lp.eval_obj_grad(raw, warm=False)
        lap_fd = _fd_grad_check(lambda x: lp.eval_obj_grad(x, warm=False)[0], raw, g_lap, 1.0e-6, R.R0_LAPLACE_FD_TOL)
        zmax = G1.default_zmax(gauge, p_t)
        gp = G1.ExpPoisson1DGridProblem(Y, p_t, gauge, stationary_init, ff, G1.make_grid(zmax, R.GRID_M_DEFAULT))
        _, g_grd, meta_g = gp.eval_obj_grad(raw)
        grd_fd = _fd_grad_check(lambda x: -gp.eval_loglik_only(x), raw, g_grd, 1.0e-6, R.R0_GRID_FD_TOL)
        grad_checks.append({
            "label": label,
            "ok": bool(torch_res["ok"] and lap_fd["ok"] and grd_fd["ok"]),
            "torch_laplace": torch_res,
            "laplace_fd": lap_fd,
            "grid_fisher_fd": grd_fd,
            "grid_boundary_mass": float(meta_g["max_boundary_mass"]),
        })

    # 3. Grid convergence (161, 251, 401), gauge invariance, baseline Delta_Laplace(theta*), MC moments
    grid_conv = []
    gauge_inv = []
    mc_checks = []
    for anchor in R.ANCHORS:
        truth_u = R.build_anchor_truth(anchor, M=3, gauge="unit_pinf", stationary_init=True)
        truth_c = R.build_anchor_truth(anchor, M=3, gauge="canonical_c0", stationary_init=True)
        _, Y = R.simulate_exp_poisson_1d(truth_u, N=1, T=R.BASE_T, seed_key=("r0_conv", anchor))
        ff = R.make_fit_flags("stationary_dyn")
        lls = {}
        bmasses = {}
        for mg in R.GRID_M_CONV:
            gp = G1.ExpPoisson1DGridProblem(Y, truth_u, "unit_pinf", True, ff, G1.make_grid(R.GRID_ZMAX_UNIT, mg))
            _, _, mg_meta = gp.eval_obj_grad(gp.encode(truth_u))
            lls[str(mg)] = float(mg_meta["log_marg_lik"])
            bmasses[str(mg)] = float(mg_meta["max_boundary_mass"])
        cell_diff_251_401 = abs(lls["251"] - lls["401"]) / float(R.BASE_T * R.BASE_M)
        cell_diff_161_401 = abs(lls["161"] - lls["401"]) / float(R.BASE_T * R.BASE_M)
        grid_conv.append({
            "anchor": anchor,
            "lls": lls,
            "max_boundary_mass": bmasses,
            "cell_diff_251_vs_401": float(cell_diff_251_401),
            "cell_diff_161_vs_401": float(cell_diff_161_401),
            "ok": bool(cell_diff_251_401 <= R.GRID_CONV_CELL_TOL and bmasses["251"] <= R.GRID_BOUNDARY_MASS_TOL),
        })

        # Gauge invariance check for BOTH Laplace and Grid at exact truth
        lp_u = L1.ExpPoisson1DProblem(Y, truth_u, "unit_pinf", True, ff)
        lp_c = L1.ExpPoisson1DProblem(Y, truth_c, "canonical_c0", True, ff)
        ll_lap_u = lp_u.eval_loglik_only(lp_u.encode(truth_u))
        ll_lap_c = lp_c.eval_loglik_only(lp_c.encode(truth_c))
        gp_c = G1.ExpPoisson1DGridProblem(Y, truth_c, "canonical_c0", True, ff, G1.make_grid(G1.default_zmax("canonical_c0", truth_c), R.GRID_M_DEFAULT))
        ll_grd_c = gp_c.eval_loglik_only(gp_c.encode(truth_c))
        ll_grd_u = lls["251"]
        lap_gi = abs(ll_lap_u - ll_lap_c)
        grd_gi = abs(ll_grd_u - ll_grd_c)
        gauge_inv.append({
            "anchor": anchor,
            "ll_lap_unit": float(ll_lap_u),
            "ll_lap_canon": float(ll_lap_c),
            "lap_gauge_diff": float(lap_gi),
            "ll_grid_unit": float(ll_grd_u),
            "ll_grid_canon": float(ll_grd_c),
            "grid_gauge_diff": float(grd_gi),
            "delta_laplace_truth": float(ll_lap_u - ll_grd_u),
            "ok": bool(lap_gi <= 1.0e-9 and grd_gi <= 1.0e-6),
        })

        # Exact closed-form moments & lag-1/2/4 check vs 200k MC stationary pairs
        mom = G1.exact_moments_and_lags(truth_u)
        rng = np.random.default_rng(R.d1r_seed("r0_mc", anchor))
        K_mc = R.R0_MC_DRAWS
        z_seq = np.empty((K_mc, 5), dtype=np.float64)
        z_seq[:, 0] = rng.standard_normal(K_mc)
        sd_q = math.sqrt(truth_u["Q"])
        for t in range(1, 5):
            z_seq[:, t] = truth_u["A"] * z_seq[:, t - 1] + rng.normal(0.0, sd_q, size=K_mc)
        lam0 = R.DT * np.exp(z_seq[:, 0:1] * truth_u["C"][None, :] + truth_u["b"][None, :])
        y0 = rng.poisson(lam0).astype(np.float64)
        mc_mu = np.mean(y0, axis=0)
        mc_cov0 = np.cov(y0, rowvar=False)
        mu_rel = float(np.max(np.abs(mc_mu - mom["stat_mean"]) / mom["stat_mean"]))
        c0_rel = float(np.linalg.norm(mc_cov0 - mom["stat_cov"]) / np.linalg.norm(mom["stat_cov"]))
        y0_c = y0 - y0.mean(axis=0)
        lam0_c = lam0 - lam0.mean(axis=0)
        lag_raw_errs = {}
        lag_zscores = {}
        lag_rb_errs = {}
        for k in R.LAGS:
            lamk = R.DT * np.exp(z_seq[:, k:k + 1] * truth_u["C"][None, :] + truth_u["b"][None, :])
            yk = rng.poisson(lamk).astype(np.float64)
            yk_c = yk - yk.mean(axis=0)
            lamk_c = lamk - lamk.mean(axis=0)
            exact_ck = mom["lag_covs"][str(k)]
            exact_norm = float(np.linalg.norm(exact_ck))
            mc_ck = (yk_c.T @ y0_c) / float(K_mc)
            prod = yk_c[:, :, None] * y0_c[:, None, :]
            se_ck = np.std(prod, axis=0, ddof=1) / math.sqrt(float(K_mc))
            z_ck = np.abs(mc_ck - exact_ck) / np.maximum(se_ck, 1.0e-15)
            rb_ck = (lamk_c.T @ lam0_c) / float(K_mc)
            lag_raw_errs[str(k)] = float(np.linalg.norm(mc_ck - exact_ck) / exact_norm)
            lag_zscores[str(k)] = float(np.max(z_ck))
            lag_rb_errs[str(k)] = float(np.linalg.norm(rb_ck - exact_ck) / exact_norm)
        mc_ok = bool(
            mu_rel <= R.R0_MC_REL_TOL
            and c0_rel <= R.R0_MC_REL_TOL
            and max(lag_zscores.values()) <= R.R0_MC_ZSCORE_TOL
            and max(lag_rb_errs.values()) <= R.R0_MC_REL_TOL
        )
        mc_checks.append({
            "anchor": anchor,
            "ok": mc_ok,
            "stat_mean_truth": [float(v) for v in mom["stat_mean"]],
            "latent_var_frac_truth": [float(v) for v in mom["latent_var_frac"]],
            "mu_rel_vs_mc": mu_rel,
            "cov0_frob_rel_vs_mc": c0_rel,
            "lag_raw_frob_rel_vs_mc": lag_raw_errs,
            "lag_zscore_vs_mc": lag_zscores,
            "lag_rb_frob_rel_vs_mc": lag_rb_errs,
        })

    all_ok = bool(
        all(c["ok"] for c in mp_cases)
        and all(c["ok"] for c in grad_checks)
        and all(c["ok"] for c in grid_conv)
        and all(c["ok"] for c in gauge_inv)
        and all(c["ok"] for c in mc_checks)
    )
    return {
        "ok": all_ok,
        "mpmath_mode_checks": mp_cases,
        "grad_checks": grad_checks,
        "grid_convergence": grid_conv,
        "gauge_invariance": gauge_inv,
        "mc_moment_checks": mc_checks,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Helpers for R1–R4 & S1 experiment execution
# ---------------------------------------------------------------------------

def _summarize_fit_record(
    rec_id: str,
    section: str,
    anchor: str,
    gauge: str,
    init_tier: str,
    engine: str,
    N: int,
    T: int,
    M: int,
    seed: int,
    stationary_init: bool,
    truth_params: dict[str, Any],
    truth_unit: dict[str, Any],
    truth_nll: dict[str, Any],
    Y_test: np.ndarray,
    fit_res: dict[str, Any],
    init_diag: dict[str, Any],
    ll_truth_engine: float | None,
    delta_lap_truth: float | None = None,
    path_delta: list[dict[str, Any]] | None = None,
    crlb: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fp = fit_res.get("params")
    include_init = not stationary_init
    if fp is not None:
        fp_u = R.convert_params_to_unit_pinf(fp)
        perr = R.param_rel_error(fp_u, truth_unit, include_init=include_init)
        mrec = G1.moment_recovery_metrics(fp_u, truth_unit)
        tnll = G1.eval_predictive_nlls(Y_test, fp_u)
        nll_gaps = {}
        if tnll.get("ok") and truth_nll.get("ok"):
            for k in ("causal_joint_nll", "causal_marginal_nll", "stationary_univariate_nll"):
                nll_gaps[f"{k}_gap"] = float(tnll[k] - truth_nll[k])
                nll_gaps[f"{k}_abs_gap"] = float(abs(tnll[k] - truth_nll[k]))
        rec_stat_all = bool(
            mrec.get("ok")
            and mrec["stat_pass_d1_tol"]
            and nll_gaps.get("causal_joint_nll_abs_gap") is not None
            and nll_gaps["causal_joint_nll_abs_gap"] <= R.REC_NLL_GAP_TOL
        )
        rec_init_all = bool(mrec.get("ok") and mrec["init_pass_d1_tol"])
        v0_collapsed = bool(fp_u["V0"] <= 1.05e-4)
        q_collapsed = bool(fp["Q"] <= 1.05e-4)
        fp_ser = {
            "A": float(fp["A"]),
            "Q": float(fp["Q"]),
            "mu0": float(fp["mu0"]),
            "V0": float(fp["V0"]),
            "C": [float(v) for v in fp["C"]],
            "b": [float(v) for v in fp["b"]],
        }
        fpu_ser = {
            "A": float(fp_u["A"]),
            "Q": float(fp_u["Q"]),
            "mu0": float(fp_u["mu0"]),
            "V0": float(fp_u["V0"]),
            "C": [float(v) for v in fp_u["C"]],
            "b": [float(v) for v in fp_u["b"]],
        }
    else:
        perr, mrec, tnll, nll_gaps = None, None, None, None
        rec_stat_all, rec_init_all = False, False
        v0_collapsed, q_collapsed = False, False
        fp_ser, fpu_ser = None, None

    ll_fin = fit_res.get("log_marg_lik_final")
    ll_gain = (float(ll_fin - ll_truth_engine) if (ll_fin is not None and ll_truth_engine is not None) else None)
    rec = {
        "record_id": rec_id,
        "section": section,
        "anchor": anchor,
        "gauge": gauge,
        "init_tier": init_tier,
        "engine": engine,
        "N": int(N),
        "T": int(T),
        "M": int(M),
        "seed": int(seed),
        "stationary_init": bool(stationary_init),
        "ok": bool(fit_res.get("ok")),
        "optimizer_success": bool(fit_res.get("optimizer_success")),
        "optimizer_status": int(fit_res.get("optimizer_status", -1)),
        "optimizer_message": fit_res.get("optimizer_message"),
        "optimizer_nit": int(fit_res.get("optimizer_nit", 0)),
        "optimizer_nfev": int(fit_res.get("optimizer_nfev", 0)),
        "n_eval_failures": int(fit_res.get("n_eval_failures", 0)),
        "projected_grad_inf": fit_res.get("projected_grad_inf"),
        "grad_inf": fit_res.get("grad_inf"),
        "log_marg_lik_init": fit_res.get("log_marg_lik_init"),
        "log_marg_lik_final": ll_fin,
        "log_marg_lik_truth_engine": ll_truth_engine,
        "ll_gain_over_truth": ll_gain,
        "delta_laplace_truth": delta_lap_truth,
        "path_delta_laplace": path_delta,
        "mode_cert": fit_res.get("mode_cert"),
        "max_boundary_mass": fit_res.get("max_boundary_mass"),
        "boundary_mass_ok": fit_res.get("boundary_mass_ok"),
        "grid_widened": fit_res.get("grid_widened"),
        "zmax_used": fit_res.get("zmax_used"),
        "M_grid_used": fit_res.get("M_grid_used"),
        "boundary_hits": fit_res.get("boundary_hits"),
        "q_collapsed_1e4": q_collapsed,
        "v0_collapsed_1e4": v0_collapsed,
        "fit_params_native": fp_ser,
        "fit_params_unit": fpu_ser,
        "param_err_unit": perr,
        "init_diag": init_diag,
        "moment_recovery": mrec,
        "test_nll": tnll,
        "test_nll_gaps": nll_gaps,
        "stat_recovery_pass": rec_stat_all,
        "init_recovery_pass": rec_init_all,
        "crlb": crlb,
        "runtime_seconds": float(fit_res.get("runtime_seconds", 0.0)),
        "final_error": fit_res.get("final_error"),
    }
    return R.sanitize_finite(rec)


def _run_pair(
    section: str,
    anchor: str,
    gauge: str,
    init_tier: str,
    N: int,
    T: int,
    M: int,
    seed: int,
    stationary_init: bool,
    fit_mode: str,
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    Y_test: np.ndarray,
    truth_nll: dict[str, Any],
    compute_path: bool = False,
    compute_crlb: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    truth_u = R.build_anchor_truth(anchor, M=M, gauge="unit_pinf", stationary_init=stationary_init)
    truth_p = R.build_anchor_truth(anchor, M=M, gauge=gauge, stationary_init=stationary_init)
    ff = R.make_fit_flags(fit_mode)
    zmax = G1.default_zmax(gauge, truth_p)
    lap_prob = L1.ExpPoisson1DProblem(Y_train, truth_p, gauge, stationary_init, ff)
    grd_prob = G1.ExpPoisson1DGridProblem(Y_train, truth_p, gauge, stationary_init, ff, G1.make_grid(zmax, R.GRID_M_DEFAULT))
    raw_truth = lap_prob.encode(truth_p)
    raw0 = make_init_raw(truth_p, lap_prob.blocks, lap_prob.bounds, gauge, init_tier, (section, anchor, gauge, N, T, M, seed))
    init_diag = _eval_init_diag(lap_prob.decode(raw0), truth_u, truth_nll, Y_test, include_init=not stationary_init)

    ll_lap_t = lap_prob.eval_loglik_only(raw_truth)
    ll_grd_t = grd_prob.eval_loglik_only(raw_truth)
    delta_t = float(ll_lap_t - ll_grd_t)
    crlb_res = G1.compute_crlb_grid(grd_prob, raw_truth) if compute_crlb else None

    lap_res = L1.fit_laplace_1d(lap_prob, raw0)
    grd_res = G1.fit_grid_mle_1d(Y_train, truth_p, gauge, stationary_init, ff, raw0, zmax=zmax, M_grid=R.GRID_M_DEFAULT)

    path_delta = None
    if compute_path and lap_res.get("ok") and lap_res.get("raw_final") is not None:
        path_delta = _path_delta_laplace(lap_prob, grd_prob, raw_truth, lap_res["raw_final"], n_pts=5)

    base_id = f"{section}|{anchor}|{gauge}|{init_tier}|N={N}|T={T}|M={M}|s={seed}"
    rec_lap = _summarize_fit_record(
        base_id + "|laplace", section, anchor, gauge, init_tier, "laplace",
        N, T, M, seed, stationary_init, truth_p, truth_u, truth_nll, Y_test,
        lap_res, init_diag, ll_lap_t, delta_lap_truth=delta_t, path_delta=path_delta, crlb=crlb_res,
    )
    rec_grd = _summarize_fit_record(
        base_id + "|grid", section, anchor, gauge, init_tier, "grid",
        N, T, M, seed, stationary_init, truth_p, truth_u, truth_nll, Y_test,
        grd_res, init_diag, ll_grd_t, delta_lap_truth=delta_t, path_delta=None, crlb=crlb_res,
    )
    return rec_lap, rec_grd


def run_all(mode: str) -> dict[str, Any]:
    t_start = time.perf_counter()
    pre = R.check_prerequisites()
    if not pre["ok"]:
        raise RuntimeError(f"Prerequisites failed: {pre['errors']}")
    pctx = R.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    seeds = R.SMOKE_SEEDS if mode == "smoke" else R.SEEDS
    print(f"[D1-R] mode={mode}, seeds={seeds}", flush=True)

    # R0 first
    r0 = run_r0()
    print(f"[D1-R] R0 ok={r0['ok']} ({r0['runtime_seconds']:.2f}s)", flush=True)
    if not r0["ok"]:
        print(json.dumps(r0, indent=2), flush=True)
        raise RuntimeError("R0 oracle suite failed; aborting before R1-S1")

    records: list[dict[str, Any]] = []
    counts = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "S1_T": 0, "S1_M": 0}
    test_cache: dict[tuple[str, int], tuple[np.ndarray, dict[str, Any]]] = {}

    def get_test(anchor: str, M: int, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
        key = (anchor, M, seed)
        if key not in test_cache:
            tu_s = R.build_anchor_truth(anchor, M=M, gauge="unit_pinf", stationary_init=True)
            _, Yt = R.simulate_exp_poisson_1d(tu_s, N=1, T=R.TEST_T, seed_key=("test", anchor, M, seed))
            tnll = G1.eval_predictive_nlls(Yt, tu_s)
            test_cache[key] = (Yt, tnll)
        return test_cache[key]

    # R1: Observed Latent Oracle (2 anchors x seeds)
    t_sec = time.perf_counter()
    for anchor in R.ANCHORS:
        tu = R.build_anchor_truth(anchor, M=R.BASE_M, gauge="unit_pinf", stationary_init=True)
        for sd in seeds:
            Z_tr, Y_tr = R.simulate_exp_poisson_1d(tu, N=1, T=R.BASE_T, seed_key=("data_stat", anchor, R.BASE_T, R.BASE_M, sd))
            Y_te, tnll_t = get_test(anchor, R.BASE_M, sd)
            gfit = L1.fit_observed_latent_glm(Z_tr, Y_tr, tu)
            fp_u = gfit["params"]
            perr = R.param_rel_error(fp_u, tu, include_init=False)
            mrec = G1.moment_recovery_metrics(fp_u, tu)
            tnll = G1.eval_predictive_nlls(Y_te, fp_u)
            nll_gaps = {
                f"{k}_gap": float(tnll[k] - tnll_t[k])
                for k in ("causal_joint_nll", "causal_marginal_nll", "stationary_univariate_nll")
            }
            for k in ("causal_joint_nll", "causal_marginal_nll", "stationary_univariate_nll"):
                nll_gaps[f"{k}_abs_gap"] = float(abs(tnll[k] - tnll_t[k]))
            rec = R.sanitize_finite({
                "record_id": f"R1|{anchor}|unit_pinf|oracle_z|N=1|T={R.BASE_T}|M={R.BASE_M}|s={sd}|glm_oracle",
                "section": "R1",
                "anchor": anchor,
                "gauge": "unit_pinf",
                "init_tier": "oracle_z",
                "engine": "glm_oracle",
                "N": 1,
                "T": R.BASE_T,
                "M": R.BASE_M,
                "seed": int(sd),
                "stationary_init": True,
                "ok": bool(gfit["ok"]),
                "optimizer_success": bool(gfit["ok"]),
                "projected_grad_inf": float(gfit["max_kkt"]),
                "log_marg_lik_final": float(gfit["log_lik_final"]),
                "fit_params_unit": {
                    "A": float(fp_u["A"]), "Q": float(fp_u["Q"]),
                    "mu0": float(fp_u["mu0"]), "V0": float(fp_u["V0"]),
                    "C": [float(v) for v in fp_u["C"]], "b": [float(v) for v in fp_u["b"]],
                },
                "param_err_unit": perr,
                "moment_recovery": mrec,
                "test_nll": tnll,
                "test_nll_gaps": nll_gaps,
                "stat_recovery_pass": bool(
                    mrec.get("ok") and mrec["stat_pass_d1_tol"]
                    and nll_gaps["causal_joint_nll_abs_gap"] <= R.REC_NLL_GAP_TOL
                ),
                "runtime_seconds": float(gfit["runtime_seconds"]),
            })
            records.append(rec)
            counts["R1"] += 1
    print(f"[D1-R] R1 done ({counts['R1']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # R2: Hidden latent, fixed dynamics (unit_pinf, inits: truth, local)
    t_sec = time.perf_counter()
    for anchor in R.ANCHORS:
        tu = R.build_anchor_truth(anchor, M=R.BASE_M, gauge="unit_pinf", stationary_init=True)
        for sd in seeds:
            Z_tr, Y_tr = R.simulate_exp_poisson_1d(tu, N=1, T=R.BASE_T, seed_key=("data_stat", anchor, R.BASE_T, R.BASE_M, sd))
            Y_te, tnll_t = get_test(anchor, R.BASE_M, sd)
            for tier in ("truth", "local"):
                rl, rg = _run_pair(
                    "R2", anchor, "unit_pinf", tier, 1, R.BASE_T, R.BASE_M, sd,
                    True, "emission_only", Z_tr, Y_tr, Y_te, tnll_t,
                    compute_path=(tier == "truth"), compute_crlb=False,
                )
                records.extend([rl, rg])
                counts["R2"] += 2
    print(f"[D1-R] R2 done ({counts['R2']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # R3: Stationary dynamics + gauge ablation (both gauges x 3 inits)
    t_sec = time.perf_counter()
    for anchor in R.ANCHORS:
        tu = R.build_anchor_truth(anchor, M=R.BASE_M, gauge="unit_pinf", stationary_init=True)
        for sd in seeds:
            Z_tr, Y_tr = R.simulate_exp_poisson_1d(tu, N=1, T=R.BASE_T, seed_key=("data_stat", anchor, R.BASE_T, R.BASE_M, sd))
            Y_te, tnll_t = get_test(anchor, R.BASE_M, sd)
            for gauge in R.GAUGES:
                for tier in ("truth", "local", "hard"):
                    rl, rg = _run_pair(
                        "R3", anchor, gauge, tier, 1, R.BASE_T, R.BASE_M, sd,
                        True, "stationary_dyn", Z_tr, Y_tr, Y_te, tnll_t,
                        compute_path=(tier == "local" and gauge == "unit_pinf"),
                        compute_crlb=(tier == "truth"),
                    )
                    records.extend([rl, rg])
                    counts["R3"] += 2
    print(f"[D1-R] R3 done ({counts['R3']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # R4: Multi-trajectory initial distribution recovery (N in 1, 10, 50)
    t_sec = time.perf_counter()
    r4_ns = (1, 10) if mode == "smoke" else R.R4_N_LIST
    for anchor in R.ANCHORS:
        tu_ns = R.build_anchor_truth(anchor, M=R.BASE_M, gauge="unit_pinf", stationary_init=False)
        for N_val in r4_ns:
            for sd in seeds:
                Z_tr, Y_tr = R.simulate_exp_poisson_1d(tu_ns, N=N_val, T=R.BASE_T, seed_key=("data_r4", anchor, N_val, sd))
                Y_te, tnll_t = get_test(anchor, R.BASE_M, sd)
                rl, rg = _run_pair(
                    "R4", anchor, "unit_pinf", "local", N_val, R.BASE_T, R.BASE_M, sd,
                    False, "free_init_dyn", Z_tr, Y_tr, Y_te, tnll_t,
                    compute_path=False, compute_crlb=(sd == seeds[0]),
                )
                records.extend([rl, rg])
                counts["R4"] += 2
    print(f"[D1-R] R4 done ({counts['R4']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # S1-T: Trajectory length scaling (T in 1000, 5000)
    t_sec = time.perf_counter()
    s1_ts = (1000,) if mode == "smoke" else R.S1_T_LIST
    for anchor in R.ANCHORS:
        tu = R.build_anchor_truth(anchor, M=R.BASE_M, gauge="unit_pinf", stationary_init=True)
        for T_val in s1_ts:
            for sd in seeds:
                Z_tr, Y_tr = R.simulate_exp_poisson_1d(tu, N=1, T=T_val, seed_key=("data_s1t", anchor, T_val, sd))
                Y_te, tnll_t = get_test(anchor, R.BASE_M, sd)
                rl, rg = _run_pair(
                    "S1_T", anchor, "unit_pinf", "local", 1, T_val, R.BASE_M, sd,
                    True, "stationary_dyn", Z_tr, Y_tr, Y_te, tnll_t,
                    compute_path=False, compute_crlb=(sd == seeds[0]),
                )
                records.extend([rl, rg])
                counts["S1_T"] += 2
    print(f"[D1-R] S1-T done ({counts['S1_T']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # S1-M: Observation dimension scaling (M in 8, 16)
    t_sec = time.perf_counter()
    s1_ms = (8,) if mode == "smoke" else R.S1_M_LIST
    for anchor in R.ANCHORS:
        for M_val in s1_ms:
            tu = R.build_anchor_truth(anchor, M=M_val, gauge="unit_pinf", stationary_init=True)
            for sd in seeds:
                Z_tr, Y_tr = R.simulate_exp_poisson_1d(tu, N=1, T=R.BASE_T, seed_key=("data_s1m", anchor, M_val, sd))
                Y_te, tnll_t = get_test(anchor, M_val, sd)
                rl, rg = _run_pair(
                    "S1_M", anchor, "unit_pinf", "local", 1, R.BASE_T, M_val, sd,
                    True, "stationary_dyn", Z_tr, Y_tr, Y_te, tnll_t,
                    compute_path=False, compute_crlb=(sd == seeds[0]),
                )
                records.extend([rl, rg])
                counts["S1_M"] += 2
    print(f"[D1-R] S1-M done ({counts['S1_M']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # Verify prerequisite SHAs unchanged
    pre_after = R.check_prerequisites()
    unique_ids = len({r["record_id"] for r in records})
    all_ok_records = all(r["ok"] for r in records)
    gates = {
        "v1_preserve_ok": bool(pre_after["checks"]["v1_preserve_ok"]),
        "p0_preserve_ok": bool(pre_after["checks"]["p0_preserve_ok"]),
        "d1_preserve_ok": bool(pre_after["checks"]["d1_preserve_ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "complete_all_records": bool(
            counts == R.EXPECTED_COUNTS
            and len(records) == R.EXPECTED_TOTAL_FITS
            and unique_ids == R.EXPECTED_TOTAL_FITS
        ) if mode == "formal" else bool(unique_ids == len(records)),
        "r0_oracle_ok": bool(r0["ok"]),
        "numeric_all_ok": bool(all_ok_records),
    }
    doc = R.artifact_header(R.SCHEMA_RESULT, pctx)
    doc.update({
        "mode": mode,
        "command": f"python -m experiments.magi_hg_round.etgi_v2_d1r_runner {mode}",
        "seeds": list(seeds),
        "r0": r0,
        "counts": counts,
        "n_records": len(records),
        "n_unique_records": unique_ids,
        "expected_counts": dict(R.EXPECTED_COUNTS),
        "expected_total_fits": R.EXPECTED_TOTAL_FITS,
        "gate_order": list(R.GATE_ORDER),
        "gates": gates,
        "results": records,
        "runtime_seconds": float(time.perf_counter() - t_start),
        "all_finite": True,
    })
    doc = R.sanitize_finite(doc)
    doc["all_finite"] = bool(R.all_finite_obj(doc))
    if mode == "formal":
        R.write_json(R.RESULT_PATH, doc)
        print(f"[D1-R] Wrote {R.OUTPUT_PATHS['result_path']} ({len(records)} fits, total {doc['runtime_seconds']:.2f}s)", flush=True)
    else:
        print(json.dumps({
            "smoke_ok": bool(r0["ok"] and all_ok_records),
            "counts": counts,
            "n_records": len(records),
            "n_ok": sum(r["ok"] for r in records),
            "n_opt_success": sum(r["optimizer_success"] for r in records),
            "runtime_seconds": round(doc["runtime_seconds"], 2),
            "all_finite": doc["all_finite"],
        }, indent=1), flush=True)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "formal"))
    args = parser.parse_args()
    run_all(args.mode)


if __name__ == "__main__":
    main()
