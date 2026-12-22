#!/usr/bin/env python3
"""ETGI v2 D1-R Phase 3 runner: P3-R0 + P3-A (100) + P3-B (60) + P3-C (180)."""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
from scipy.special import gammaln

from experiments.magi_hg_round import etgi_v2_d1r_grid as G1
from experiments.magi_hg_round import etgi_v2_d1r2_1d as M1
from experiments.magi_hg_round import etgi_v2_d1r2_r5 as R5
from experiments.magi_hg_round import etgi_v2_d1r3_2d_lap2 as D2
from experiments.magi_hg_round import etgi_v2_d1r3_common as R3
from experiments.magi_hg_round import etgi_v2_d1r3_r5_lm as R5L


def _torch_2d_nb_lap1_check(Y: np.ndarray, raw: np.ndarray) -> dict[str, Any]:
    import torch
    torch.set_num_threads(1)
    N, T, M = Y.shape
    mod = D2.Model2DPhase3(Y, "nb")
    ev = mod.eval_laplace(raw, need_grad=True, need_lap2=False, warm=False)
    x_t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    Y_t = torch.tensor(Y, dtype=torch.float64)
    Ylf_t = torch.lgamma(Y_t + 1.0)
    log2pi = math.log(2.0 * math.pi)
    def rot(th):
        c, s = torch.cos(th), torch.sin(th)
        return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    U = rot(x_t[0]); V = rot(x_t[3])
    sig = torch.stack([R3.RHO_MAX * torch.tanh(x_t[1]), R3.RHO_MAX * torch.tanh(x_t[2])])
    A = U @ torch.diag(sig) @ V.T
    Lq = torch.stack([torch.stack([torch.exp(x_t[4]), torch.tensor(0.0, dtype=torch.float64)]),
                      torch.stack([x_t[5], torch.exp(x_t[6])])])
    Q = Lq @ Lq.T
    Pvec = torch.linalg.solve(torch.eye(4, dtype=torch.float64) - torch.kron(A, A), Q.reshape(4))
    V0 = Pvec.reshape(2, 2)
    c_end = 7 + 2 * (M - 2)
    C = torch.cat([torch.eye(2, dtype=torch.float64), x_t[7:c_end].reshape(M - 2, 2)], dim=0)
    b = x_t[c_end:c_end + M]
    r = torch.exp(x_t[c_end + M:c_end + 2 * M])
    invQ = torch.linalg.inv(Q); invV0 = torch.linalg.inv(V0)
    _, logQ = torch.linalg.slogdet(Q); _, logV0 = torch.linalg.slogdet(V0)
    obj_tot = torch.tensor(0.0, dtype=torch.float64)
    g_tot = torch.zeros_like(x_t)
    for n in range(N):
        zn = torch.tensor(ev["z_modes"][n], dtype=torch.float64, requires_grad=True)
        fn = 0.5 * (2.0 * log2pi + logV0 + zn[0] @ invV0 @ zn[0])
        if T > 1:
            rr = zn[1:] - zn[:-1] @ A.T
            fn = fn + 0.5 * (T - 1) * (2.0 * log2pi + logQ) + 0.5 * torch.sum(rr * (rr @ invQ))
        loglam = R3.LOGDT + (zn @ C.T + b[None, :])
        diff = loglam - torch.log(r)[None, :]
        lp = -torch.nn.functional.softplus(-diff)
        lq = -torch.nn.functional.softplus(diff)
        yc = Ylf_t[n] + torch.lgamma(r)[None, :] - torch.lgamma(Y_t[n] + r[None, :])
        fn = fn + torch.sum(yc - r[None, :] * lq - Y_t[n] * lp)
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
    odiff = float(abs((-float(obj_tot.item())) - ev["ll_lap1"]))
    rel = float(np.max(np.abs(g_t - ev["grad_raw"]) / np.maximum(np.abs(g_t), 1.0)))
    return {"ok": bool(odiff <= 1e-10 and rel <= R3.R0_TORCH_GRAD_RTOL), "obj_diff": odiff, "max_rel_grad_diff": rel}


def run_p3_r0() -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Exact O(T) Sym^3(R^2) Laplace-2 vs dense O(T^2) reference (Poisson & NB)
    lap2_checks = []
    for fam in ("poisson", "nb"):
        tu = R3.build_2d_truth("d1_sparse", M=3) if fam == "poisson" else R3.build_2d_nb_truth("d1_sparse", M=3)
        _, Yt = R3.simulate_2d_poisson(tu, N=1, T=24, seed_key=("r0_d2_lap2", fam)) if fam == "poisson" else R3.simulate_2d_nb(tu, N=1, T=24, seed_key=("r0_d2_lap2", fam))
        mod = D2.Model2DPhase3(Yt, fam)
        raw = D2.encode_2d_gen(tu, mod.blocks, mod.bounds)
        ev = mod.eval_laplace(raw, need_grad=False, need_lap2=True, warm=False)
        dref = D2.laplace2_2d_dense_ref(ev["z_modes"][0], Yt[0], tu["A"], tu["Q"], tu["mu0"], tu["V0"], tu["C"], tu["b"], fam, tu.get("r"))
        err_c2 = abs(ev["c2"] - dref["c2"])
        err_b4 = abs(ev["b4"] - dref["b4"])
        err_b31 = abs(ev["b31"] - dref["b31"])
        err_b32 = abs(ev["b32"] - dref["b32"])
        lap2_checks.append({
            "family": fam, "ok": bool(max(err_c2, err_b4, err_b31, err_b32) <= R3.R0_LAP2_DENSE_TOL),
            "c2_fast": float(ev["c2"]), "c2_dense": float(dref["c2"]),
            "err_c2": float(err_c2), "err_b4": float(err_b4), "err_b31": float(err_b31), "err_b32": float(err_b32),
        })

    # 2. Decoupled 2D system: Laplace-1 vs Laplace-2 vs sum of two exact 1D Grid likelihoods
    dec_checks = []
    for anc, a0, a1, bs in (
        ("hi_snr", 0.8, 0.7, [2.0, 1.6, 0.5]),
        ("d1_sparse", 0.5, 0.4, [-0.2, -0.7, 0.2]),
    ):
        tu_d = {
            "A": np.diag([a0, a1]), "Q": np.diag([1.0 - a0 * a0, 1.0 - a1 * a1]),
            "mu0": np.zeros(2), "V0": np.eye(2),
            "C": np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
            "b": np.asarray(bs, dtype=np.float64),
        }
        _, Yd = R3.simulate_2d_poisson(tu_d, N=1, T=60, seed_key=("r0_d2_dec", anc))
        md = D2.Model2DPhase3(Yd, "poisson")
        evd = md.eval_laplace(D2.encode_2d_gen(tu_d, md.blocks, md.bounds), need_grad=False, need_lap2=True)
        ll_exact = 0.0
        for dim_i, ai in enumerate((a0, a1)):
            gpi = M1.Grid1DPhase2(Yd[:, :, dim_i:dim_i + 1], "poisson", True, G1.make_grid(10.0, 251))
            from experiments.magi_hg_round import etgi_v2_d1r_common as P1
            ri = np.array([P1.alpha_from_A(ai), 1.0, bs[dim_i]])
            ll_exact += -gpi.eval_obj_grad(ri)[0]
        lam2 = R3.DT * math.exp(bs[2])
        ll_exact += float(np.sum(Yd[:, :, 2] * math.log(lam2) - lam2 - gammaln(Yd[:, :, 2] + 1.0)))
        e1 = abs(evd["ll_lap1"] - ll_exact)
        e2 = abs(evd["ll_lap2"] - ll_exact)
        dec_checks.append({
            "anchor": anc, "ll_exact": float(ll_exact), "ll_lap1": float(evd["ll_lap1"]), "ll_lap2": float(evd["ll_lap2"]),
            "err_lap1": float(e1), "err_lap2": float(e2),
            "ok": bool(e2 < e1 and math.isfinite(e2)),
        })

    # 3. d=2 Exp-NB PyTorch float64 autograd + 200k MC closed-form moments
    tu_nb = R3.build_2d_nb_truth("hi_snr", M=3)
    _, Y_nb = R3.simulate_2d_nb(tu_nb, N=1, T=16, seed_key=("r0_d2_nb",))
    m_nb = D2.Model2DPhase3(Y_nb, "nb")
    raw_nb = D2.make_local_init_2d_gen(tu_nb, m_nb.blocks, m_nb.bounds, ("r0_d2_nb",))
    nb_torch = _torch_2d_nb_lap1_check(Y_nb, raw_nb)

    mom_nb = D2.exact_moments_2d_gen(tu_nb, "nb")
    rng = np.random.default_rng(R3.d1r3_seed("r0_mc_2d_nb"))
    K = R3.R0_MC_DRAWS
    Lv = np.linalg.cholesky(tu_nb["V0"]); Lq = np.linalg.cholesky(tu_nb["Q"])
    Z0 = rng.standard_normal((K, 2)) @ Lv.T
    Z1 = Z0 @ tu_nb["A"].T + rng.standard_normal((K, 2)) @ Lq.T
    L0 = R3.DT * np.exp(Z0 @ tu_nb["C"].T + tu_nb["b"][None, :])
    L1 = R3.DT * np.exp(Z1 @ tu_nb["C"].T + tu_nb["b"][None, :])
    Y0 = rng.poisson(rng.gamma(tu_nb["r"][None, :], L0 / tu_nb["r"][None, :])).astype(np.float64)
    mu_rel = float(np.max(np.abs(Y0.mean(axis=0) - mom_nb["stat_mean"]) / mom_nb["stat_mean"]))
    c0_rel = float(np.linalg.norm(np.cov(Y0, rowvar=False) - mom_nb["stat_cov"]) / np.linalg.norm(mom_nb["stat_cov"]))
    rb1 = ((L1 - L1.mean(axis=0)).T @ (L0 - L0.mean(axis=0))) / float(K)
    rb1_rel = float(np.linalg.norm(rb1 - mom_nb["lag_covs"]["1"]) / np.linalg.norm(mom_nb["lag_covs"]["1"]))
    nb_mc = {"ok": bool(max(mu_rel, c0_rel, rb1_rel) <= R3.R0_MC_REL_TOL), "mu_rel": mu_rel, "cov0_rel": c0_rel, "lag1_rb_rel": rb1_rel}

    # 4. R5 exact grid analytic gradient vs central FD + LM mode solver cert check
    r5_gfd = []
    r5_lm_chk = []
    z_grid = G1.make_grid(R3.GRID_ZMAX_UNIT, R3.GRID_M_DEFAULT)
    for lk in R3.R5_LINKS:
        tr = R3.build_r5_truth(lk, "hi_snr", M=3)
        _, Yr = R3.simulate_1d_nb(tr, N=1, T=40, seed_key=("r0_r5_gfd", lk), link_name=lk)
        blocks, bounds = R5.build_layout_r5(3, lk)
        raw_r = R5.make_init_r5(tr, blocks, bounds, "local", ("r0_r5_gfd", lk))
        _, g_ana, _ = R5L.eval_grid_r5_obj_grad(Yr[0], raw_r, blocks, lk, z_grid)
        g_fd = M1._fd_grad_central(lambda x: R5L.eval_grid_r5_obj_grad(Yr[0], x, blocks, lk, z_grid)[0], raw_r, bounds, 1.0e-6)
        rel = float(np.max(np.abs(g_ana - g_fd) / np.maximum(np.abs(g_fd), 1.0)))
        r5_gfd.append({"link": lk, "ok": bool(rel <= R3.R0_GRID_FD_TOL), "max_rel_diff": rel})

        p0 = R5.decode_r5(raw_r, blocks, lk)
        rv = np.ascontiguousarray(p0["r"]); lrv = np.log(rv)
        yc = np.ascontiguousarray(gammaln(Yr[0] + 1.0) + gammaln(rv)[None, :] - gammaln(Yr[0] + rv[None, :]))
        ok_lm, rc_lm, _, _, _, nde, scg, ndmp, nind, _ = R5L._solve_r5_mode_lm(
            np.zeros(40), Yr[0], yc, p0["A"], p0["Q"], np.ascontiguousarray(p0["C"]), np.ascontiguousarray(p0["b"]),
            rv, lrv, R5.LINK_CODE[lk], float(p0["gain"]), float(p0["tau"]), R3.EXP_LINEAR_SMOOTH_WIDTH, R3.LOGDT,
            R3.R5_LM_MAX_ITER, R3.MODE_NEWTON_DEC_ERR_TOL, R3.MODE_STEP_INF_TOL,
            R3.MODE_SCALED_GRAD_INF_TOL, R3.R5_LM_STATIONARY_SCG_TOL,
        )
        r5_lm_chk.append({"link": lk, "ok": bool(ok_lm and rc_lm == 0), "rc": int(rc_lm), "nde": float(nde), "scg": float(scg), "n_damped": int(ndmp), "n_indef": int(nind)})

    all_ok = bool(
        all(c["ok"] for c in lap2_checks)
        and all(c["ok"] for c in dec_checks)
        and nb_torch["ok"] and nb_mc["ok"]
        and all(c["ok"] for c in r5_gfd)
        and all(c["ok"] for c in r5_lm_chk)
    )
    return {
        "ok": all_ok,
        "d2_lap2_dense_checks": lap2_checks,
        "d2_decoupled_lap2_vs_grid": dec_checks,
        "d2_nb_torch_lap1": nb_torch,
        "d2_nb_mc_moments": nb_mc,
        "r5_grid_analytic_fd": r5_gfd,
        "r5_lm_cert_check": r5_lm_chk,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def _d2_record(section: str, family: str, anchor: str, M_val: int, T_val: int, tier: str, sd: int, eng: str,
               tu2: dict[str, Any], m2_true: dict[str, Any], nll_t: float, fr: dict[str, Any], Y_te: np.ndarray) -> dict[str, Any]:
    fp = fr["params"]
    m2_f = D2.exact_moments_2d_gen(fp, family)
    nll_f = D2.eval_smc_causal_nll_2d_gen(Y_te, fp, family, (section, anchor, M_val, sd))
    ev_t = np.sort(np.abs(np.linalg.eigvals(tu2["A"])))
    ev_f = np.sort(np.abs(np.linalg.eigvals(fp["A"])))
    rec = {
        "record_id": f"{section}|{anchor}|T={T_val}|M={M_val}|{tier}|s={sd}|{eng}",
        "section": section, "anchor": anchor, "family": family, "d": 2,
        "init_tier": tier, "N": 1, "T": T_val, "M": M_val, "seed": int(sd), "engine": eng,
        "ok": bool(fr["ok"]), "optimizer_success": bool(fr["optimizer_success"]),
        "log_marg_lik_final": float(fr["log_marg_lik_final"]),
        "c2_at_final": float(fr["c2_at_final"]),
        "b4": float(fr["b4"]), "b31": float(fr["b31"]), "b32": float(fr["b32"]),
        "mode_cert": fr["mode_cert"],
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
        "runtime_seconds": float(fr["runtime_seconds"]),
    }
    if family == "nb":
        rf = np.asarray(fp["r"], dtype=np.float64)
        rt = np.asarray(tu2["r"], dtype=np.float64)
        rec["log_r_mae"] = float(np.mean(np.abs(np.log(rf) - np.log(rt))))
        rec["n_r_at_hi"] = int(np.sum(rf >= 9.5e4))
        rec["fit_r"] = [float(v) for v in rf]
    return R3.sanitize_finite(rec)


def run_all(mode: str) -> dict[str, Any]:
    t_start = time.perf_counter()
    pre = R3.check_prerequisites()
    if not pre["ok"]:
        raise RuntimeError(f"Prerequisites failed: {pre['errors']}")
    pctx = R3.check_protocol()
    if not pctx["ok"]:
        raise RuntimeError(f"Protocol check failed: {pctx['errors']}")

    seeds = R3.SMOKE_SEEDS if mode == "smoke" else R3.SEEDS
    print(f"[D1-R3] mode={mode}, seeds={seeds}", flush=True)

    r0 = run_p3_r0()
    print(f"[D1-R3] P3-R0 ok={r0['ok']} ({r0['runtime_seconds']:.2f}s)", flush=True)
    if not r0["ok"]:
        print(json.dumps(r0, indent=2), flush=True)
        raise RuntimeError("P3-R0 oracle suite failed")

    records: list[dict[str, Any]] = []
    counts = {"P3_A": 0, "P3_B": 0, "P3_C": 0}

    # ----- P3-A: d=2 Exp-Poisson (lap1_2d vs lap2_2d) -----
    t_sec = time.perf_counter()
    cfgs_a = [(3, 200, "local"), (8, 1000, "local")] if mode == "smoke" else [
        (3, 200, "truth"), (3, 200, "local"), (3, 1000, "local"), (8, 200, "local"), (8, 1000, "local")
    ]
    for anchor in R3.ANCHORS:
        for M_val, T_val, tier in cfgs_a:
            tu2 = R3.build_2d_truth(anchor, M=M_val)
            m2_true = D2.exact_moments_2d_gen(tu2, "poisson")
            blocks, bounds = D2.build_layout_2d_gen(M_val, "poisson")
            for sd in seeds:
                _, Y_tr = R3.simulate_2d_poisson(tu2, N=1, T=T_val, seed_key=("p3a", anchor, M_val, T_val, sd))
                _, Y_te = R3.simulate_2d_poisson(tu2, N=1, T=R3.TEST_T, seed_key=("p3a_test", anchor, M_val, sd))
                nll_t = D2.eval_smc_causal_nll_2d_gen(Y_te, tu2, "poisson", ("P3_A", anchor, M_val, sd))
                raw0 = (D2.encode_2d_gen(tu2, blocks, bounds) if tier == "truth"
                        else D2.make_local_init_2d_gen(tu2, blocks, bounds, ("p3a", anchor, M_val, T_val, sd)))
                for eng in ("lap1_2d", "lap2_2d"):
                    fr = D2.fit_2d_engine(Y_tr, "poisson", eng, raw0)
                    records.append(_d2_record("P3_A", "poisson", anchor, M_val, T_val, tier, sd, eng, tu2, m2_true, nll_t, fr, Y_te))
                    counts["P3_A"] += 1
    print(f"[D1-R3] P3-A done ({counts['P3_A']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # ----- P3-B: d=2 Exp-NB (lap1_2d_nb vs lap2_2d_nb) -----
    t_sec = time.perf_counter()
    cfgs_b = [(3, 200, "local"), (8, 1000, "local")] if mode == "smoke" else [
        (3, 1000, "local"), (8, 200, "local"), (8, 1000, "local")
    ]
    for anchor in R3.ANCHORS:
        for M_val, T_val, tier in cfgs_b:
            tu2 = R3.build_2d_nb_truth(anchor, M=M_val)
            m2_true = D2.exact_moments_2d_gen(tu2, "nb")
            blocks, bounds = D2.build_layout_2d_gen(M_val, "nb")
            for sd in seeds:
                _, Y_tr = R3.simulate_2d_nb(tu2, N=1, T=T_val, seed_key=("p3b", anchor, M_val, T_val, sd))
                _, Y_te = R3.simulate_2d_nb(tu2, N=1, T=R3.TEST_T, seed_key=("p3b_test", anchor, M_val, sd))
                nll_t = D2.eval_smc_causal_nll_2d_gen(Y_te, tu2, "nb", ("P3_B", anchor, M_val, sd))
                raw0 = D2.make_local_init_2d_gen(tu2, blocks, bounds, ("p3b", anchor, M_val, T_val, sd))
                for eng in ("lap1_2d_nb", "lap2_2d_nb"):
                    fr = D2.fit_2d_engine(Y_tr, "nb", eng, raw0)
                    records.append(_d2_record("P3_B", "nb", anchor, M_val, T_val, tier, sd, eng, tu2, m2_true, nll_t, fr, Y_te))
                    counts["P3_B"] += 1
    print(f"[D1-R3] P3-B done ({counts['P3_B']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    # ----- P3-C: R5 non-log-concave NB (LM exact Newton + explicit Fisher + exact-grad Grid) -----
    t_sec = time.perf_counter()
    for lk in R3.R5_LINKS:
        for anchor in R3.ANCHORS:
            tr = R3.build_r5_truth(lk, anchor, M=3)
            blocks, bounds = R5.build_layout_r5(3, lk)
            for sd in seeds:
                _, Y_tr = R3.simulate_1d_nb(tr, N=1, T=200, seed_key=("p3c", lk, anchor, sd), link_name=lk)
                _, Y_te = R3.simulate_1d_nb(tr, N=1, T=R3.TEST_T, seed_key=("p3c_test", lk, anchor, sd), link_name=lk)
                nll_t = R5.eval_r5_truth_nll(Y_te, tr)
                for tier in ("local", "hard"):
                    raw0 = R5.make_init_r5(tr, blocks, bounds, tier, ("p3c", lk, anchor, sd))
                    for eng in ("lm_exact_hess_laplace", "lm_explicit_fisher_fallback", "exact_grid"):
                        fr = R5L.fit_r5_lm_engine(Y_tr, lk, eng, raw0)
                        fp = fr.get("params")
                        a_err = abs(float(fp["A"]) - float(tr["A"])) if fp is not None else None
                        nll_f = R5.eval_r5_truth_nll(Y_te, fp) if fp is not None else None
                        nll_gap = (float(abs(nll_f - nll_t)) if (nll_f is not None and nll_t is not None) else None)
                        records.append(R3.sanitize_finite({
                            "record_id": f"P3_C|{lk}|{anchor}|{tier}|s={sd}|{eng}",
                            "section": "P3_C", "link_name": lk, "anchor": anchor, "init_tier": tier,
                            "seed": int(sd), "engine": eng,
                            "ok": bool(fr["ok"]), "optimizer_success": bool(fr["optimizer_success"]),
                            "failure_code": str(fr["failure_code"]),
                            "indefinite_at_mode": bool(fr["indefinite_at_mode"]),
                            "used_fisher_logdet": bool(fr["used_fisher_logdet"]),
                            "n_lm_damped_steps": int(fr["n_lm_damped_steps"]),
                            "n_mode_indef_during_opt": int(fr["n_mode_indef_during_opt"]),
                            "first_indef_t": fr.get("first_indef_t"),
                            "log_marg_lik_final": fr.get("log_marg_lik_final"),
                            "A_abs": a_err, "causal_joint_nll_abs_gap": nll_gap,
                            "fit_A": (float(fp["A"]) if fp is not None else None),
                            "max_boundary_mass": fr.get("max_boundary_mass"),
                            "runtime_seconds": float(fr["runtime_seconds"]),
                        }))
                        counts["P3_C"] += 1
    print(f"[D1-R3] P3-C done ({counts['P3_C']} fits, {time.perf_counter()-t_sec:.2f}s)", flush=True)

    pre_after = R3.check_prerequisites()
    concave_recs = [r for r in records if r["section"] in ("P3_A", "P3_B")]
    unique_ids = len({r["record_id"] for r in records})
    gates = {
        "v1_preserve_ok": bool(pre_after["checks"]["v1_preserve_ok"]),
        "p0_preserve_ok": bool(pre_after["checks"]["p0_preserve_ok"]),
        "d1_preserve_ok": bool(pre_after["checks"]["d1_preserve_ok"]),
        "d1r1_preserve_ok": bool(pre_after["checks"]["d1r1_preserve_ok"]),
        "d1r2_preserve_ok": bool(pre_after["checks"]["d1r2_preserve_ok"]),
        "protocol_ok": bool(pctx["ok"]),
        "complete_all_records": bool(counts == R3.EXPECTED_COUNTS and len(records) == R3.EXPECTED_TOTAL_FITS and unique_ids == R3.EXPECTED_TOTAL_FITS) if mode == "formal" else bool(unique_ids == len(records)),
        "r0_oracle_ok": bool(r0["ok"]),
        "concave_numeric_all_ok": bool(all(r["ok"] for r in concave_recs)),
    }
    doc = R3.artifact_header(R3.SCHEMA_RESULT, pctx)
    doc.update({
        "mode": mode, "seeds": list(seeds), "r0": r0, "counts": counts,
        "n_records": len(records), "n_unique_records": unique_ids,
        "expected_counts": dict(R3.EXPECTED_COUNTS),
        "gate_order": list(R3.GATE_ORDER), "gates": gates,
        "results": records, "runtime_seconds": float(time.perf_counter() - t_start),
        "all_finite": True,
    })
    doc = R3.sanitize_finite(doc)
    doc["all_finite"] = bool(R3.all_finite_obj(doc))
    if mode == "formal":
        R3.write_json(R3.RESULT_PATH, doc)
        print(f"[D1-R3] Wrote {R3.OUTPUT_PATHS['result_path']} ({len(records)} fits, total {doc['runtime_seconds']:.2f}s)", flush=True)
    else:
        print(json.dumps({
            "smoke_ok": bool(r0["ok"] and all(r["ok"] for r in concave_recs)),
            "counts": counts,
            "concave_ok": f"{sum(r['ok'] for r in concave_recs)}/{len(concave_recs)}",
            "r5_ok": f"{sum(r['ok'] for r in records if r['section']=='P3_C')}/{counts['P3_C']}",
            "runtime_seconds": round(doc["runtime_seconds"], 2),
            "all_finite": doc["all_finite"],
        }, indent=1), flush=True)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "formal"))
    run_all(parser.parse_args().mode)


if __name__ == "__main__":
    main()
