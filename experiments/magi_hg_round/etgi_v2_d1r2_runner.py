#!/usr/bin/env python3
"""ETGI v2 D1-R Phase 2 runner: P2-R0 + P2-A (130) + P2-B (120) + P2-C (50) + P2-D (180)."""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r2_1d as M1
from experiments.magi_hg_round import etgi_v2_d1r2_2d as M2
from experiments.magi_hg_round import etgi_v2_d1r2_common as R2
from experiments.magi_hg_round import etgi_v2_d1r2_r5 as R5


# ---------------------------------------------------------------------------
# P2-R0: Complete Oracle Verification Suite
# ---------------------------------------------------------------------------

def _torch_nb_lap1_check(Y: np.ndarray, raw: np.ndarray) -> dict[str, Any]:
    import torch
    torch.set_num_threads(1)
    N, T, M = Y.shape
    mod = M1.Model1DPhase2(Y, "nb", True)
    ev = mod.eval_laplace(raw, need_grad=True, need_lap2=False, warm=False)
    x_t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    Y_t = torch.tensor(Y, dtype=torch.float64)
    Ylf_t = torch.lgamma(Y_t + 1.0)
    log2pi = math.log(2.0 * math.pi)
    A = R2.RHO_MAX * torch.tanh(x_t[0])
    Q = 1.0 - A * A
    C = x_t[1:1 + M]; b = x_t[1 + M:1 + 2 * M]; r = torch.exp(x_t[1 + 2 * M:1 + 3 * M])
    obj_tot = torch.tensor(0.0, dtype=torch.float64)
    g_tot = torch.zeros_like(x_t)
    for n in range(N):
        zn = torch.tensor(ev["z_modes"][n], dtype=torch.float64, requires_grad=True)
        fn = 0.5 * (log2pi + zn[0] ** 2)
        if T > 1:
            rr = zn[1:] - A * zn[:-1]
            fn = fn + 0.5 * (T - 1) * (log2pi + torch.log(Q)) + 0.5 * torch.sum(rr * rr) / Q
        eta = zn[:, None] * C[None, :] + b[None, :]
        loglam = R2.LOGDT + eta
        diff = loglam - torch.log(r)[None, :]
        lp = -torch.nn.functional.softplus(-diff)
        lq = -torch.nn.functional.softplus(diff)
        yc = Ylf_t[n] + torch.lgamma(r)[None, :] - torch.lgamma(Y_t[n] + r[None, :])
        fn = fn + torch.sum(yc - r[None, :] * lq - Y_t[n] * lp)
        gz = torch.autograd.grad(fn, zn, create_graph=True)[0]
        H = torch.stack([torch.autograd.grad(gz[i], zn, create_graph=True, retain_graph=True)[0] for i in range(T)])
        L = torch.linalg.cholesky(H)
        ld = 2.0 * torch.sum(torch.log(torch.diag(L)))
        jn = fn + 0.5 * ld - 0.5 * T * log2pi
        obj_tot = obj_tot + jn.detach()
        gx_exp = torch.autograd.grad(jn, x_t, retain_graph=True)[0]
        ell_z = torch.autograd.grad(0.5 * ld, zn, retain_graph=True)[0]
        w = torch.cholesky_solve(ell_z[:, None], L).squeeze(1).detach()
        gx_imp = -torch.autograd.grad(torch.sum(w * gz), x_t, retain_graph=True)[0]
        g_tot = g_tot + gx_exp.detach() + gx_imp.detach()
    g_t = g_tot.numpy()
    odiff = float(abs((-float(obj_tot.item())) - ev["ll_lap1"]))
    rel = float(np.max(np.abs(g_t - ev["grad_raw"]) / np.maximum(np.abs(g_t), 1.0)))
    return {"ok": bool(odiff <= 1e-10 and rel <= R2.R0_TORCH_GRAD_RTOL), "obj_diff": odiff, "max_rel_grad_diff": rel}


def _torch_2d_lap1_check(Y: np.ndarray, raw: np.ndarray) -> dict[str, Any]:
    import torch
    torch.set_num_threads(1)
    N, T, M = Y.shape
    prob = M2.ExpPoisson2DProblem(Y)
    obj_np, g_np, meta = prob.eval_obj_grad(raw, warm=False)
    x_t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    Y_t = torch.tensor(Y, dtype=torch.float64)
    Ylf_t = torch.lgamma(Y_t + 1.0)
    log2pi = math.log(2.0 * math.pi)
    def rot(th):
        c, s = torch.cos(th), torch.sin(th)
        return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    U = rot(x_t[0]); V = rot(x_t[3])
    sig = torch.stack([R2.RHO_MAX * torch.tanh(x_t[1]), R2.RHO_MAX * torch.tanh(x_t[2])])
    A = U @ torch.diag(sig) @ V.T
    Lq = torch.stack([torch.stack([torch.exp(x_t[4]), torch.tensor(0.0, dtype=torch.float64)]),
                      torch.stack([x_t[5], torch.exp(x_t[6])])])
    Q = Lq @ Lq.T
    # Solve P - A P A^T = Q via 4x4 Kronecker in torch
    I4 = torch.eye(4, dtype=torch.float64)
    Pvec = torch.linalg.solve(I4 - torch.kron(A, A), Q.reshape(4))
    V0 = Pvec.reshape(2, 2)
    C_top = torch.eye(2, dtype=torch.float64)
    C_free = x_t[7:7 + 2 * (M - 2)].reshape(M - 2, 2)
    C = torch.cat([C_top, C_free], dim=0)
    b = x_t[7 + 2 * (M - 2):]
    invQ = torch.linalg.inv(Q); invV0 = torch.linalg.inv(V0)
    _, logQ = torch.linalg.slogdet(Q); _, logV0 = torch.linalg.slogdet(V0)

    obj_tot = torch.tensor(0.0, dtype=torch.float64)
    g_tot = torch.zeros_like(x_t)
    for n in range(N):
        zn = torch.tensor(meta["z_modes"][n], dtype=torch.float64, requires_grad=True)
        fn = 0.5 * (2.0 * log2pi + logV0 + zn[0] @ invV0 @ zn[0])
        if T > 1:
            rr = zn[1:] - zn[:-1] @ A.T
            fn = fn + 0.5 * (T - 1) * (2.0 * log2pi + logQ) + 0.5 * torch.sum(rr * (rr @ invQ))
        eta = zn @ C.T + b[None, :]
        lam = torch.exp(R2.LOGDT + eta)
        fn = fn + torch.sum(lam - Y_t[n] * (R2.LOGDT + eta) + Ylf_t[n])
        zf = zn.reshape(-1)
        gz = torch.autograd.grad(fn, zn, create_graph=True)[0].reshape(-1)
        H = torch.stack([torch.autograd.grad(gz[i], zn, create_graph=True, retain_graph=True)[0].reshape(-1) for i in range(2 * T)])
        L = torch.linalg.cholesky(H)
        ld = 2.0 * torch.sum(torch.log(torch.diag(L)))
        jn = fn + 0.5 * ld - float(T) * log2pi
        obj_tot = obj_tot + jn.detach()
        gx_exp = torch.autograd.grad(jn, x_t, retain_graph=True)[0]
        ell_z = torch.autograd.grad(0.5 * ld, zn, retain_graph=True)[0].reshape(-1)
        w = torch.cholesky_solve(ell_z[:, None], L).squeeze(1).detach()
        gx_imp = -torch.autograd.grad(torch.sum(w * gz), x_t, retain_graph=True)[0]
        g_tot = g_tot + gx_exp.detach() + gx_imp.detach()
    g_t = g_tot.numpy()
    odiff = float(abs(float(obj_tot.item()) - obj_np))
    rel = float(np.max(np.abs(g_t - g_np) / np.maximum(np.abs(g_t), 1.0)))
    return {"ok": bool(odiff <= 1e-10 and rel <= R2.R0_TORCH_GRAD_RTOL), "obj_diff": odiff, "max_rel_grad_diff": rel}


def _torch_r5_link_check() -> list[dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    out = []
    xs = np.array([-2.0, 0.0, 0.95, 1.0, 1.05, 2.5], dtype=np.float64)
    for lk in R2.R5_LINKS:
        gain = R2.R5_GAIN_TRUE if lk == "gain_softplus_nb" else 1.0
        tau = R2.R5_TAU_TRUE if lk == "exp_linear_nb" else 0.0
        g_np, lg_np, l1_np, l2_np = R2.link_eval_r5(xs, lk, gain=gain, tau=tau)
        xt = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
        if lk == "softplus_nb":
            lg = torch.log(torch.nn.functional.softplus(xt))
        elif lk == "gain_softplus_nb":
            lg = math.log(gain) + torch.log(torch.nn.functional.softplus(xt))
        else:
            w = R2.EXP_LINEAR_SMOOTH_WIDTH
            sp = w * torch.nn.functional.softplus((xt - tau) / w)
            lg = tau + (xt - tau) - sp + torch.log(1.0 + sp)
        d1 = torch.autograd.grad(lg.sum(), xt, create_graph=True)[0]
        d2 = torch.autograd.grad(d1.sum(), xt)[0]
        e_lg = float(np.max(np.abs(lg.detach().numpy() - lg_np)))
        e_l1 = float(np.max(np.abs(d1.detach().numpy() - l1_np)))
        e_l2 = float(np.max(np.abs(d2.detach().numpy() - l2_np)))
        out.append({"link": lk, "ok": bool(max(e_lg, e_l1, e_l2) <= 1e-10), "e_logg": e_lg, "e_l1": e_l1, "e_l2": e_l2})
    return out


def run_p2_r0() -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Exp-NB Laplace-1 PyTorch autograd + Grid Fisher FD + Grid conv + MC moments
    tu_nb = R2.build_1d_truth("hi_snr", M=3, family="nb")
    _, Y_nb = R2.simulate_1d_nb(tu_nb, N=1, T=25, seed_key=("r0_nb",))
    mod_nb = M1.Model1DPhase2(Y_nb, "nb", True)
    raw_nb = M1.make_local_init_1d(tu_nb, mod_nb.blocks, mod_nb.bounds, ("r0_nb",))
    nb_torch = _torch_nb_lap1_check(Y_nb, raw_nb)

    gp_nb = M1.Grid1DPhase2(Y_nb, "nb", True, G1.make_grid(R2.GRID_ZMAX_UNIT, R2.GRID_M_DEFAULT))
    _, g_nb_grd, _ = gp_nb.eval_obj_grad(raw_nb)
    g_nb_fd = M1._fd_grad_central(lambda x: gp_nb.eval_obj_grad(x)[0], raw_nb, gp_nb.bounds, 1.0e-6)
    nb_grd_rel = float(np.max(np.abs(g_nb_grd - g_nb_fd) / np.maximum(np.abs(g_nb_fd), 1.0)))
    nb_grd_fd_res = {"ok": bool(nb_grd_rel <= R2.R0_GRID_FD_TOL), "max_rel_diff": nb_grd_rel}

    # Grid conv on NB
    _, Y_nbc = R2.simulate_1d_nb(tu_nb, N=1, T=100, seed_key=("r0_nbc",))
    lls_nb = {}
    for mg in R2.GRID_M_CONV:
        gpc = M1.Grid1DPhase2(Y_nbc, "nb", True, G1.make_grid(R2.GRID_ZMAX_UNIT, mg))
        lls_nb[str(mg)] = float(-gpc.eval_obj_grad(M1.encode_1d(tu_nb, gpc.blocks, gpc.bounds))[0])
    nb_conv_diff = abs(lls_nb["251"] - lls_nb["401"]) / 300.0
    nb_conv_res = {"ok": bool(nb_conv_diff <= R2.GRID_CONV_CELL_TOL), "cell_diff_251_401": float(nb_conv_diff)}

    # MC moments NB
    mom_nb = M1.exact_moments_1d_nb(tu_nb)
    rng = np.random.default_rng(R2.d1r2_seed("r0_mc_nb"))
    K = R2.R0_MC_DRAWS
    z0 = rng.standard_normal(K)
    z1 = tu_nb["A"] * z0 + rng.normal(0.0, math.sqrt(tu_nb["Q"]), size=K)
    lam0 = R2.DT * np.exp(z0[:, None] * tu_nb["C"][None, :] + tu_nb["b"][None, :])
    lam1 = R2.DT * np.exp(z1[:, None] * tu_nb["C"][None, :] + tu_nb["b"][None, :])
    y0 = rng.poisson(rng.gamma(tu_nb["r"][None, :], lam0 / tu_nb["r"][None, :])).astype(np.float64)
    mu_rel = float(np.max(np.abs(y0.mean(axis=0) - mom_nb["stat_mean"]) / mom_nb["stat_mean"]))
    c0_rel = float(np.linalg.norm(np.cov(y0, rowvar=False) - mom_nb["stat_cov"]) / np.linalg.norm(mom_nb["stat_cov"]))
    rb1 = ((lam1 - lam1.mean(axis=0)).T @ (lam0 - lam0.mean(axis=0))) / float(K)
    rb1_rel = float(np.linalg.norm(rb1 - mom_nb["lag_covs"]["1"]) / np.linalg.norm(mom_nb["lag_covs"]["1"]))
    nb_mc_res = {"ok": bool(max(mu_rel, c0_rel, rb1_rel) <= R2.R0_MC_REL_TOL), "mu_rel": mu_rel, "cov0_rel": c0_rel, "lag1_rb_rel": rb1_rel}

    # 2. Laplace-2 O(T) vs dense O(T^2) on Exp-Poisson & Exp-NB
    lap2_checks = []
    for fam in ("poisson", "nb"):
        tu = R2.build_1d_truth("d1_sparse", M=3, family=fam)
        _, Yt = R2.simulate_1d_nb(tu, N=1, T=40, seed_key=("r0_lap2", fam)) if fam == "nb" else (None, R2.simulate_1d_nb(R2.build_1d_truth("d1_sparse", M=3, family="nb"), N=1, T=40, seed_key=("r0_lap2", fam))[1])
        m1 = M1.Model1DPhase2(Yt, fam, True)
        raw = M1.encode_1d(tu, m1.blocks, m1.bounds)
        ev = m1.eval_laplace(raw, need_grad=False, need_lap2=True, warm=False)
        dref = M1.laplace2_dense_ref(ev["z_modes"][0], Yt[0], tu["A"], tu["Q"], tu["mu0"], tu["V0"], tu["C"], tu["b"], fam, tu["r"])
        err_c2 = abs(ev["c2"] - dref["c2"])
        err_b32 = abs(ev["b32"] - dref["b32"])
        lap2_checks.append({
            "family": fam, "ok": bool(max(err_c2, err_b32) <= R2.R0_LAP2_DENSE_TOL),
            "c2_fast": float(ev["c2"]), "c2_dense": float(dref["c2"]), "err_c2": float(err_c2), "err_b32": float(err_b32),
        })

    # 3. d=2 Exp-Poisson PyTorch autograd + FD + MC moments + decoupled IS vs 2x 1D Grid
    tu2 = R2.build_2d_truth("hi_snr", M=3)
    _, Y2 = R2.simulate_2d_poisson(tu2, N=1, T=16, seed_key=("r0_2d",))
    p2 = M2.ExpPoisson2DProblem(Y2)
    raw2 = M2.make_local_init_2d(tu2, p2.blocks, p2.bounds, ("r0_2d",))
    d2_torch = _torch_2d_lap1_check(Y2, raw2)
    _, g2_ana, _ = p2.eval_obj_grad(raw2, warm=False)
    g2_fd = M1._fd_grad_central(lambda x: p2.eval_obj_grad(x, warm=False)[0], raw2, p2.bounds, 1.0e-6)
    d2_fd_rel = float(np.max(np.abs(g2_ana - g2_fd) / np.maximum(np.abs(g2_fd), 1.0)))
    d2_fd = {"ok": bool(d2_fd_rel <= R2.R0_LAPLACE_FD_TOL), "max_rel_diff": d2_fd_rel}

    # d=2 decoupled IS vs sum of two exact 1D grid likelihoods
    tu2_dec = {"A": np.diag([0.8, 0.7]), "Q": np.diag([0.36, 0.51]), "mu0": np.zeros(2), "V0": np.eye(2),
               "C": np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), "b": np.array([2.0, 1.6, 0.5])}
    _, Y2d = R2.simulate_2d_poisson(tu2_dec, N=1, T=30, seed_key=("r0_2d_dec",))
    p2d = M2.ExpPoisson2DProblem(Y2d)
    r2d = M2.encode_2d(tu2_dec, p2d.blocks, p2d.bounds)
    is2d = p2d.eval_laplace_is(r2d, ("r0_2d_dec",), K_is=2048)
    # exact 1D grid for neuron 0 & neuron 1 separately + neuron 2 constant Poisson
    ll_1d_sum = 0.0
    for dim_i, (a_i, q_i, b_i) in enumerate([(0.8, 0.36, 2.0), (0.7, 0.51, 1.6)]):
        gp_i = M1.Grid1DPhase2(Y2d[:, :, dim_i:dim_i + 1], "poisson", True, G1.make_grid(10.0, 251))
        raw_i = np.array([math.atanh(a_i / R2.RHO_MAX), 1.0, b_i])
        ll_1d_sum += -gp_i.eval_obj_grad(raw_i)[0]
    from scipy.special import gammaln
    lam2 = R2.DT * math.exp(0.5)
    ll_1d_sum += float(np.sum(Y2d[:, :, 2] * math.log(lam2) - lam2 - gammaln(Y2d[:, :, 2] + 1.0)))
    is_err = abs(is2d["ll_is"] - ll_1d_sum)
    d2_is_check = {"ok": bool(is_err <= 0.05 and is2d["ess_frac"] >= 0.15), "ll_is": is2d["ll_is"], "ll_exact_sum": float(ll_1d_sum), "abs_err": float(is_err), "ess_frac": is2d["ess_frac"]}

    # d=2 MC moments
    mom2 = M2.exact_moments_2d(tu2)
    rng2 = np.random.default_rng(R2.d1r2_seed("r0_mc_2d"))
    Lv = np.linalg.cholesky(tu2["V0"]); Lq = np.linalg.cholesky(tu2["Q"])
    Z0 = rng2.standard_normal((K, 2)) @ Lv.T
    Z1 = Z0 @ tu2["A"].T + rng2.standard_normal((K, 2)) @ Lq.T
    L0 = R2.DT * np.exp(Z0 @ tu2["C"].T + tu2["b"][None, :])
    L1 = R2.DT * np.exp(Z1 @ tu2["C"].T + tu2["b"][None, :])
    Y0m = rng2.poisson(L0).astype(np.float64)
    m2_mu = float(np.max(np.abs(Y0m.mean(axis=0) - mom2["stat_mean"]) / mom2["stat_mean"]))
    m2_c0 = float(np.linalg.norm(np.cov(Y0m, rowvar=False) - mom2["stat_cov"]) / np.linalg.norm(mom2["stat_cov"]))
    m2_rb1 = float(np.linalg.norm(((L1 - L1.mean(axis=0)).T @ (L0 - L0.mean(axis=0))) / K - mom2["lag_covs"]["1"]) / np.linalg.norm(mom2["lag_covs"]["1"]))
    d2_mc = {"ok": bool(max(m2_mu, m2_c0, m2_rb1) <= R2.R0_MC_REL_TOL), "mu_rel": m2_mu, "cov0_rel": m2_c0, "lag1_rb_rel": m2_rb1}

    # 4. R5 smooth links autograd + grid convergence
    r5_link_checks = _torch_r5_link_check()
    r5_grid_conv = []
    for lk in R2.R5_LINKS:
        tr = R2.build_r5_truth(lk, "hi_snr")
        _, Yr = R2.simulate_1d_nb(tr, N=1, T=80, seed_key=("r0_r5_conv", lk), link_name=lk)
        lls = {str(mg): R5.eval_grid_r5_ll(Yr[0], tr, G1.make_grid(R2.GRID_ZMAX_UNIT, mg))[0] for mg in R2.GRID_M_CONV}
        cd = abs(lls["251"] - lls["401"]) / 240.0
        r5_grid_conv.append({"link": lk, "ok": bool(cd <= R2.GRID_CONV_CELL_TOL), "cell_diff_251_401": float(cd)})

    all_ok = bool(
        nb_torch["ok"] and nb_grd_fd_res["ok"] and nb_conv_res["ok"] and nb_mc_res["ok"]
        and all(c["ok"] for c in lap2_checks)
        and d2_torch["ok"] and d2_fd["ok"] and d2_is_check["ok"] and d2_mc["ok"]
        and all(c["ok"] for c in r5_link_checks) and all(c["ok"] for c in r5_grid_conv)
    )
    return {
        "ok": all_ok,
        "nb_torch_lap1": nb_torch, "nb_grid_fisher_fd": nb_grd_fd_res,
        "nb_grid_conv": nb_conv_res, "nb_mc_moments": nb_mc_res,
        "laplace2_dense_checks": lap2_checks,
        "d2_torch_lap1": d2_torch, "d2_lap1_fd": d2_fd, "d2_decoupled_is": d2_is_check, "d2_mc_moments": d2_mc,
        "r5_link_autograd": r5_link_checks, "r5_grid_conv": r5_grid_conv,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def _ser_1d_p(p: dict[str, Any] | None) -> dict[str, Any] | None:
    if p is None:
        return None
    return {
        "A": float(p["A"]), "Q": float(p["Q"]), "mu0": float(p["mu0"]), "V0": float(p["V0"]),
        "C": [float(v) for v in p["C"]], "b": [float(v) for v in p["b"]],
        "r": ([float(v) for v in p["r"]] if p.get("r") is not None else None),
    }


def run_all(mode: str) -> dict[str, Any]:
    t_start = time.perf_counter()
    pre = R2.check_prerequisites()
    if not pre["ok"]:
        raise RuntimeError(f"Prerequisites failed: {pre['errors']}")
    pctx = R2.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    seeds = R2.SMOKE_SEEDS if mode == "smoke" else R2.SEEDS
    print(f"[D1-R2] mode={mode}, seeds={seeds}", flush=True)

    r0 = run_p2_r0()
    print(f"[D1-R2] P2-R0 ok={r0['ok']} ({r0['runtime_seconds']:.2f}s)", flush=True)
    if not r0["ok"]:
        print(json.dumps(r0, indent=2), flush=True)
        raise RuntimeError("P2-R0 oracle suite failed")

    records: list[dict[str, Any]] = []
    counts = {"P2_A": 0, "P2_B": 0, "P2_C": 0, "P2_D": 0}

    # ----- P2-A: Higher-order Laplace on d=1 Exp-Poisson -----
    t_sec = time.perf_counter()
    t_list_a = (200, 1000) if mode == "smoke" else (200, 1000, 5000)
    for anchor in R2.ANCHORS:
        tu = R2.build_1d_truth(anchor, M=3, family="poisson", stationary_init=True)
        for T_val in t_list_a:
            engines = ("lap1", "lap2", "grid", "lap_is") if T_val == 200 else ("lap1", "lap2", "grid")
            for sd in seeds:
                _, Y_tr = R2.simulate_1d_nb(R2.build_1d_truth(anchor, M=3, family="nb", stationary_init=True), N=1, T=T_val, seed_key=("dummy",)) if False else (None, None)
                from experiments.magi_hg_round import etgi_v2_d1r_common as P1
                _, Y_tr = P1.simulate_exp_poisson_1d(tu, N=1, T=T_val, seed_key=("p2a", anchor, T_val, sd))
                _, Y_te = P1.simulate_exp_poisson_1d(tu, N=1, T=R2.TEST_T, seed_key=("p2a_test", anchor, sd))
                t_nll = M1.eval_nll_1d(Y_te, tu, "poisson")
                blocks, bounds = M1.build_layout_1d(3, "poisson", fit_init=False)
                raw0 = M1.make_local_init_1d(tu, blocks, bounds, ("p2a", anchor, T_val, sd))
                for eng in engines:
                    fr = M1.fit_1d_engine(Y_tr, "poisson", True, eng, raw0, seed_key=("p2a", anchor, T_val, sd))
                    ms = M1.param_moment_summary_1d(fr["params"], tu, "poisson", False) if fr.get("params") else None
                    nll = M1.eval_nll_1d(Y_te, fr["params"], "poisson") if fr.get("params") else None
                    cj_gap = (float(abs(nll["causal_joint_nll"] - t_nll["causal_joint_nll"])) if (nll and nll["ok"]) else None)
                    records.append(R2.sanitize_finite({
                        "record_id": f"P2_A|{anchor}|N=1|T={T_val}|M=3|s={sd}|{eng}",
                        "section": "P2_A", "subset": "T_scaling", "anchor": anchor, "family": "poisson",
                        "N": 1, "T": T_val, "M": 3, "seed": int(sd), "engine": eng, "ok": bool(fr["ok"]),
                        "optimizer_success": bool(fr["optimizer_success"]),
                        "log_marg_lik_final": fr.get("log_marg_lik_final"),
                        "c2_at_final": fr.get("c2_at_final"), "ess_frac": fr.get("ess_frac"),
                        "max_boundary_mass": fr.get("max_boundary_mass"), "grid_widened": fr.get("grid_widened"),
                        "fit_params": _ser_1d_p(fr.get("params")),
                        "summary": ms, "causal_joint_nll_abs_gap": cj_gap,
                        "runtime_seconds": fr["runtime_seconds"],
                    }))
                    counts["P2_A"] += 1
        # R4 N=50 check with lap1/lap2/grid
        tu_ns = R2.build_1d_truth(anchor, M=3, family="poisson", stationary_init=False)
        N_r4 = 10 if mode == "smoke" else 50
        for sd in seeds:
            from experiments.magi_hg_round import etgi_v2_d1r_common as P1
            _, Y_tr = P1.simulate_exp_poisson_1d(tu_ns, N=N_r4, T=200, seed_key=("p2a_r4", anchor, N_r4, sd))
            _, Y_te = P1.simulate_exp_poisson_1d(tu, N=1, T=R2.TEST_T, seed_key=("p2a_test", anchor, sd))
            t_nll = M1.eval_nll_1d(Y_te, tu, "poisson")
            blocks, bounds = M1.build_layout_1d(3, "poisson", fit_init=True)
            raw0 = M1.make_local_init_1d(tu_ns, blocks, bounds, ("p2a_r4", anchor, N_r4, sd))
            for eng in ("lap1", "lap2", "grid"):
                fr = M1.fit_1d_engine(Y_tr, "poisson", False, eng, raw0, seed_key=("p2a_r4", anchor, N_r4, sd))
                ms = M1.param_moment_summary_1d(fr["params"], tu_ns, "poisson", True) if fr.get("params") else None
                nll = M1.eval_nll_1d(Y_te, fr["params"], "poisson") if fr.get("params") else None
                cj_gap = (float(abs(nll["causal_joint_nll"] - t_nll["causal_joint_nll"])) if (nll and nll["ok"]) else None)
                records.append(R2.sanitize_finite({
                    "record_id": f"P2_A|{anchor}|N={N_r4}|T=200|M=3|s={sd}|{eng}",
                    "section": "P2_A", "subset": "R4_N50", "anchor": anchor, "family": "poisson",
                    "N": N_r4, "T": 200, "M": 3, "seed": int(sd), "engine": eng, "ok": bool(fr["ok"]),
                    "optimizer_success": bool(fr["optimizer_success"]),
                    "log_marg_lik_final": fr.get("log_marg_lik_final"),
                    "c2_at_final": fr.get("c2_at_final"),
                    "max_boundary_mass": fr.get("max_boundary_mass"), "grid_widened": fr.get("grid_widened"),
                    "fit_params": _ser_1d_p(fr.get("params")),
                    "summary": ms, "causal_joint_nll_abs_gap": cj_gap,
                    "runtime_seconds": fr["runtime_seconds"],
                }))
                counts["P2_A"] += 1
    print(f"[D1-R2] P2-A done ({counts['P2_A']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # ----- P2-B: d=1 Exp-NB overdispersion coupling -----
    t_sec = time.perf_counter()
    nb_cfgs = [(3, 200), (8, 200)] if mode == "smoke" else [(3, 200), (3, 1000), (3, 5000), (8, 200)]
    for anchor in R2.ANCHORS:
        for M_val, T_val in nb_cfgs:
            tu = R2.build_1d_truth(anchor, M=M_val, family="nb", stationary_init=True)
            for sd in seeds:
                _, Y_tr = R2.simulate_1d_nb(tu, N=1, T=T_val, seed_key=("p2b", anchor, M_val, T_val, sd))
                _, Y_te = R2.simulate_1d_nb(tu, N=1, T=R2.TEST_T, seed_key=("p2b_test", anchor, M_val, sd))
                t_nll = M1.eval_nll_1d(Y_te, tu, "nb")
                blocks, bounds = M1.build_layout_1d(M_val, "nb", fit_init=False)
                raw0 = M1.make_local_init_1d(tu, blocks, bounds, ("p2b", anchor, M_val, T_val, sd))
                for eng in ("lap1", "lap2", "grid"):
                    fr = M1.fit_1d_engine(Y_tr, "nb", True, eng, raw0, seed_key=("p2b", anchor, M_val, T_val, sd))
                    ms = M1.param_moment_summary_1d(fr["params"], tu, "nb", False) if fr.get("params") else None
                    nll = M1.eval_nll_1d(Y_te, fr["params"], "nb") if fr.get("params") else None
                    cj_gap = (float(abs(nll["causal_joint_nll"] - t_nll["causal_joint_nll"])) if (nll and nll["ok"]) else None)
                    records.append(R2.sanitize_finite({
                        "record_id": f"P2_B|{anchor}|T={T_val}|M={M_val}|s={sd}|{eng}",
                        "section": "P2_B", "anchor": anchor, "family": "nb",
                        "N": 1, "T": T_val, "M": M_val, "seed": int(sd), "engine": eng, "ok": bool(fr["ok"]),
                        "optimizer_success": bool(fr["optimizer_success"]),
                        "log_marg_lik_final": fr.get("log_marg_lik_final"),
                        "c2_at_final": fr.get("c2_at_final"),
                        "max_boundary_mass": fr.get("max_boundary_mass"), "grid_widened": fr.get("grid_widened"),
                        "fit_params": _ser_1d_p(fr.get("params")),
                        "summary": ms, "causal_joint_nll_abs_gap": cj_gap,
                        "runtime_seconds": fr["runtime_seconds"],
                    }))
                    counts["P2_B"] += 1
    print(f"[D1-R2] P2-B done ({counts['P2_B']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # ----- P2-C: d=2 Exp-Poisson expansion -----
    t_sec = time.perf_counter()
    d2_cfgs = [(3, 200, "local"), (8, 200, "local")] if mode == "smoke" else [
        (3, 200, "truth"), (3, 200, "local"), (3, 1000, "local"), (8, 200, "local"), (8, 1000, "local")
    ]
    for anchor in R2.ANCHORS:
        for M_val, T_val, tier in d2_cfgs:
            tu2 = R2.build_2d_truth(anchor, M=M_val)
            m2_true = M2.exact_moments_2d(tu2)
            for sd in seeds:
                _, Y_tr = R2.simulate_2d_poisson(tu2, N=1, T=T_val, seed_key=("p2c", anchor, M_val, T_val, sd))
                _, Y_te = R2.simulate_2d_poisson(tu2, N=1, T=R2.TEST_T, seed_key=("p2c_test", anchor, M_val, sd))
                nll_t = M2.eval_smc_causal_nll_2d(Y_te, tu2, ("p2c_smct", anchor, M_val, sd))
                blocks, bounds = M2.build_layout_2d(M_val)
                raw0 = (M2.encode_2d(tu2, blocks, bounds) if tier == "truth" else M2.make_local_init_2d(tu2, blocks, bounds, ("p2c", anchor, M_val, T_val, sd)))
                fr = M2.fit_2d_laplace(Y_tr, raw0, ("p2c_is", anchor, M_val, T_val, tier, sd))
                fp = fr["params"]
                m2_f = M2.exact_moments_2d(fp)
                nll_f = M2.eval_smc_causal_nll_2d(Y_te, fp, ("p2c_smct", anchor, M_val, sd))
                ev_t = np.sort(np.abs(np.linalg.eigvals(tu2["A"])))
                ev_f = np.sort(np.abs(np.linalg.eigvals(fp["A"])))
                records.append(R2.sanitize_finite({
                    "record_id": f"P2_C|{anchor}|T={T_val}|M={M_val}|{tier}|s={sd}|lap1_2d",
                    "section": "P2_C", "anchor": anchor, "family": "poisson", "d": 2,
                    "init_tier": tier, "N": 1, "T": T_val, "M": M_val, "seed": int(sd), "engine": "lap1_2d",
                    "ok": bool(fr["ok"]), "optimizer_success": bool(fr["optimizer_success"]),
                    "log_marg_lik_final": fr["log_marg_lik_final"],
                    "laplace_is": fr["laplace_is"], "mode_cert": fr["mode_cert"],
                    "A_frob_rel": float(np.linalg.norm(fp["A"] - tu2["A"]) / np.linalg.norm(tu2["A"])),
                    "Q_frob_rel": float(np.linalg.norm(fp["Q"] - tu2["Q"]) / np.linalg.norm(tu2["Q"])),
                    "eig_abs_err": float(np.max(np.abs(ev_f - ev_t))),
                    "C_frob_rel": float(np.linalg.norm(fp["C"] - tu2["C"]) / np.linalg.norm(tu2["C"])),
                    "stat_mean_rel": float(np.max(np.abs(m2_f["stat_mean"] - m2_true["stat_mean"]) / m2_true["stat_mean"])),
                    "stat_var_rel": float(np.max(np.abs(m2_f["stat_var"] - m2_true["stat_var"]) / m2_true["stat_var"])),
                    "stat_cov_rel": float(np.linalg.norm(m2_f["stat_cov"] - m2_true["stat_cov"]) / np.linalg.norm(m2_true["stat_cov"])),
                    "lag1_rel": float(np.linalg.norm(m2_f["lag_covs"]["1"] - m2_true["lag_covs"]["1"]) / np.linalg.norm(m2_true["lag_covs"]["1"])),
                    "smc_causal_nll_abs_gap": float(abs(nll_f - nll_t)),
                    "fit_rho_A": float(np.max(ev_f)), "fit_sv_max_A": float(np.linalg.norm(fp["A"], 2)),
                    "runtime_seconds": fr["runtime_seconds"],
                }))
                counts["P2_C"] += 1
    print(f"[D1-R2] P2-C done ({counts['P2_C']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # ----- P2-D / R5: d=1 non-log-concave NB feasibility audit -----
    t_sec = time.perf_counter()
    for lk in R2.R5_LINKS:
        for anchor in R2.ANCHORS:
            tr = R2.build_r5_truth(lk, anchor, M=3)
            blocks, bounds = R5.build_layout_r5(3, lk)
            for sd in seeds:
                _, Y_tr = R2.simulate_1d_nb(tr, N=1, T=200, seed_key=("p2d", lk, anchor, sd), link_name=lk)
                _, Y_te = R2.simulate_1d_nb(tr, N=1, T=R2.TEST_T, seed_key=("p2d_test", lk, anchor, sd), link_name=lk)
                nll_t = R5.eval_r5_truth_nll(Y_te, tr)
                for tier in ("local", "hard"):
                    raw0 = R5.make_init_r5(tr, blocks, bounds, tier, (lk, anchor, sd))
                    for eng in ("exact_hess_laplace", "fisher_mode_laplace", "exact_grid"):
                        fr = R5.fit_r5_engine(Y_tr, lk, eng, raw0)
                        fp = fr.get("params")
                        a_err = abs(float(fp["A"]) - float(tr["A"])) if fp is not None else None
                        nll_f = R5.eval_r5_truth_nll(Y_te, fp) if fp is not None else None
                        nll_gap = (float(abs(nll_f - nll_t)) if (nll_f is not None and nll_t is not None) else None)
                        records.append(R2.sanitize_finite({
                            "record_id": f"P2_D|{lk}|{anchor}|{tier}|s={sd}|{eng}",
                            "section": "P2_D", "link_name": lk, "anchor": anchor, "init_tier": tier,
                            "seed": int(sd), "engine": eng,
                            "ok": bool(fr["ok"]), "optimizer_success": bool(fr["optimizer_success"]),
                            "failure_reason": fr.get("failure_reason"),
                            "indefinite_at_mode": bool(fr["indefinite_at_mode"]),
                            "used_fisher_logdet": bool(fr["used_fisher_logdet"]),
                            "n_hess_indef_during_opt": int(fr["n_hess_indef_during_opt"]),
                            "first_indef_t": fr.get("first_indef_t"),
                            "log_marg_lik_final": fr.get("log_marg_lik_final"),
                            "A_abs": a_err, "causal_joint_nll_abs_gap": nll_gap,
                            "fit_A": (float(fp["A"]) if fp is not None else None),
                            "max_boundary_mass": fr.get("max_boundary_mass"),
                            "runtime_seconds": fr["runtime_seconds"],
                        }))
                        counts["P2_D"] += 1
    print(f"[D1-R2] P2-D done ({counts['P2_D']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    pre_after = R2.check_prerequisites()
    concave_recs = [r for r in records if r["section"] in ("P2_A", "P2_B", "P2_C")]
    unique_ids = len({r["record_id"] for r in records})
    gates = {
        "v1_preserve_ok": bool(pre_after["checks"]["v1_preserve_ok"]),
        "p0_preserve_ok": bool(pre_after["checks"]["p0_preserve_ok"]),
        "d1_preserve_ok": bool(pre_after["checks"]["d1_preserve_ok"]),
        "d1r1_preserve_ok": bool(pre_after["checks"]["d1r1_preserve_ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "complete_all_records": bool(counts == R2.EXPECTED_COUNTS and len(records) == R2.EXPECTED_TOTAL_FITS and unique_ids == R2.EXPECTED_TOTAL_FITS) if mode == "formal" else bool(unique_ids == len(records)),
        "r0_oracle_ok": bool(r0["ok"]),
        "concave_numeric_all_ok": bool(all(r["ok"] for r in concave_recs)),
    }
    doc = R2.artifact_header(R2.SCHEMA_RESULT, pctx)
    doc.update({
        "mode": mode, "seeds": list(seeds), "r0": r0, "counts": counts,
        "n_records": len(records), "n_unique_records": unique_ids,
        "expected_counts": dict(R2.EXPECTED_COUNTS),
        "gate_order": list(R2.GATE_ORDER), "gates": gates,
        "results": records, "runtime_seconds": float(time.perf_counter() - t_start),
        "all_finite": True,
    })
    doc = R2.sanitize_finite(doc)
    doc["all_finite"] = bool(R2.all_finite_obj(doc))
    if mode == "formal":
        R2.write_json(R2.RESULT_PATH, doc)
        print(f"[D1-R2] Wrote {R2.OUTPUT_PATHS['result_path']} ({len(records)} fits, total {doc['runtime_seconds']:.2f}s)", flush=True)
    else:
        print(json.dumps({
            "smoke_ok": bool(r0["ok"] and all(r["ok"] for r in concave_recs)),
            "counts": counts,
            "concave_ok": f"{sum(r['ok'] for r in concave_recs)}/{len(concave_recs)}",
            "r5_ok": f"{sum(r['ok'] for r in records if r['section']=='P2_D')}/{counts['P2_D']}",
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
