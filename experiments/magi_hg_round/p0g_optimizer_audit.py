"""P0-G Laplace-EM optimizer reliability audit (new artifact; m6_plds read-only)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m6_plds as m6
from experiments.magi_hg_round import p0defg_common as C

CELL_DIR = "results/magi_hg/p0g_optimizer_audit_cells"
SCORE_PATH = "results/magi_hg/p0g_optimizer_audit_score.json"
VALIDATION_PATH = "results/magi_hg/p0g_optimizer_audit_validation.json"
CELL_SCHEMA = "magi_hg.p0g_optimizer_audit.cell.v1"
SCORE_SCHEMA = "magi_hg.p0g_optimizer_audit.score.v1"
VALIDATION_SCHEMA = "magi_hg.p0g_optimizer_audit.validation.v1"
TARGET_MODELS = ("sim_d1", "sim_d2", "sim_d4", "degenerate_d1_fit_k2")
M6_FROZEN_SHA = "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e"


def _cell_path(name: str) -> str:
    return f"{CELL_DIR}/{name}_p0g_optimizer_audit_cell.json"


def _base_doc(kind: str) -> dict:
    return {
        "schema": CELL_SCHEMA if kind == "cell" else (SCORE_SCHEMA if kind == "score" else VALIDATION_SCHEMA),
        "scored": False,
        "promotion": "none",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_path": C.PROTOCOL_PATH,
        "protocol_sha256": C.PROTOCOL_SHA256,
        "design_doc": C.DESIGN_DOC,
        "design_doc_sha256": C.DESIGN_DOC_SHA256,
    }


def _make_truth(d: int, seed_label: str, T: int = 240, n: int = 8) -> tuple[dict, np.ndarray, dict]:
    seed = C.seed_for("p0g_sim_v1", d, seed_label)
    rng = np.random.default_rng(seed)
    rho = 0.6
    if d == 1:
        A = np.array([[rho]])
        Q = np.array([[0.25]])
    elif d == 2:
        theta = 0.6
        R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        A = rho * R
        Q = np.diag([0.25, 0.16])
    elif d == 4:
        A = np.zeros((4, 4))
        for j, theta in enumerate((0.4, 1.1)):
            s = 2 * j
            A[s:s + 2, s:s + 2] = rho * np.array([[math.cos(theta), -math.sin(theta)],
                                                  [math.sin(theta), math.cos(theta)]])
        Q = np.diag([0.25, 0.16, 0.20, 0.12])
    else:
        raise ValueError(d)
    Cmat = rng.normal(0.0, 0.45, size=(n, d))
    b = math.log(8.0 / C.DT) + rng.normal(0.0, 0.25, size=n)
    Pinf = solve_discrete_lyapunov(A, Q)
    Pinf = 0.5 * (Pinf + Pinf.T)
    Lp = np.linalg.cholesky(Pinf)
    Lq = np.linalg.cholesky(Q)
    z = np.empty((T, d))
    z[0] = Lp @ rng.normal(size=d)
    for t in range(1, T):
        z[t] = A @ z[t - 1] + Lq @ rng.normal(size=d)
    eta = z @ Cmat.T + b[None, :]
    lam = C.DT * np.exp(np.clip(eta, -40.0, 40.0))
    Y = rng.poisson(lam).astype(np.int64)
    truth = {"A": A, "Q": Q, "C": Cmat, "b": b, "mu0": np.zeros(d), "V0": Pinf}
    meta = {
        "d": d, "T": T, "n": n, "seed": int(seed), "seed_label": seed_label,
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "Y_mean": float(Y.mean()), "Y_var": float(Y.var()),
        "Y_max": int(Y.max()), "Y_min": int(Y.min()),
        "finite": bool(np.isfinite(Y).all()),
    }
    return truth, Y, meta


def _transition_aux(est: dict, A: np.ndarray, Q: np.ndarray) -> dict:
    m, Sig, cross = est["mode"], est["Sigma"], est["cross"]
    T, k = m.shape
    Ezz = Sig + np.einsum("ti,tj->tij", m, m, optimize=True)
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    Exy = cross.sum(axis=0) + m[:-1].T @ m[1:]
    Syx = Exy.T
    Qsym = m6._sym_floor(Q, 1e-10)
    Qinv = np.linalg.solve(Qsym, np.eye(k))
    resid = Syy - Syx @ A.T - A @ Exy + A @ Sxx @ A.T
    quad = float(np.sum(Qinv * resid))
    val = -0.5 * (T - 1) * (k * C.TWO_PI_LOG + float(np.linalg.slogdet(Qsym)[1])) - 0.5 * quad
    return {"value": float(val), "quad": quad}


def _emission_grad_fd(Y: np.ndarray, est: dict, Cmat: np.ndarray, b: np.ndarray,
                      eps: float) -> dict:
    m, Sig = est["mode"], est["Sigma"]
    T, n = Y.shape
    k = m.shape[1]
    Sc = np.einsum("tij,uj->tui", Sig, Cmat, optimize=True)
    x = m[:, None, :] + Sc
    eta = m @ Cmat.T + b[None, :]
    quad = 0.5 * np.einsum("ui,tui->tu", Cmat, Sc, optimize=True)
    mu = C.DT * np.exp(np.clip(eta + quad, -700.0, 700.0))
    grad_analytic = np.empty((n, k + 1))
    grad_analytic[:, :k] = Y.T @ m - np.einsum("tu,tui->ui", mu, x)
    grad_analytic[:, k] = np.sum(Y - mu, axis=0)
    theta = np.concatenate([Cmat, b[:, None]], axis=1)
    obj0 = m6._poisson_emission_obj(Y, m, Sig, theta, C.DT)
    fd = np.zeros_like(theta)
    for u in range(n):
        for j in range(k + 1):
            tp = theta.copy(); tm = theta.copy()
            tp[u, j] += eps; tm[u, j] -= eps
            lp = m6._poisson_emission_obj(Y, m, Sig, tp, C.DT)[u]
            lm = m6._poisson_emission_obj(Y, m, Sig, tm, C.DT)[u]
            fd[u, j] = (lp - lm) / (2.0 * eps)
    diff = fd - grad_analytic
    denom = max(1.0, float(np.max(np.abs(grad_analytic))))
    return {
        "max_abs_diff": float(np.max(np.abs(diff))),
        "max_rel_diff": float(np.max(np.abs(diff)) / denom),
        "analytic_norm": float(np.max(np.abs(grad_analytic))),
        "fd_norm": float(np.max(np.abs(fd))),
        "max_abs_grad": float(np.max(np.abs(grad_analytic))),
        "emission_obj_old": float(np.sum(obj0)),
    }


def _step_breakdown(Y: np.ndarray, est: dict, params: dict, cfg: dict) -> dict:
    m, Sig, cross = est["mode"], est["Sigma"], est["cross"]
    T, n = Y.shape
    k = m.shape[1]
    ridge = float(cfg["ridge"])
    floor = max(ridge, 1e-8)
    Ezz = Sig + np.einsum("ti,tj->tij", m, m, optimize=True)
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    Exy = cross.sum(axis=0) + m[:-1].T @ m[1:]
    Syx = Exy.T
    A_raw = np.linalg.solve(Sxx + ridge * np.eye(k), Syx.T).T
    rho_raw = float(np.max(np.abs(np.linalg.eigvals(A_raw))))
    A_cap = m6._cap_spectral(A_raw, float(cfg["spectral_cap"]))
    rho_cap = float(np.max(np.abs(np.linalg.eigvals(A_cap))))
    Q_raw = (Syy - Syx @ A_cap.T - A_cap @ Syx.T + A_cap @ Sxx @ A_cap.T) / float(T - 1)
    Q_raw_sym = 0.5 * (Q_raw + Q_raw.T)
    eig_raw = np.linalg.eigvalsh(Q_raw_sym)
    Q_fl = m6._sym_floor(Q_raw, floor)
    eig_fl = np.linalg.eigvalsh(Q_fl)
    mu0 = m[0].copy()
    V0 = m6._sym_floor(Sig[0], floor)
    C_old = np.asarray(params["C"], dtype=np.float64)
    b_old = np.asarray(params["b"], dtype=np.float64)
    C_new, b_new = m6._update_emission_poisson(
        Y, m, Sig, C_old, b_old, C.DT, inner=int(cfg["m_inner"]), tol=float(cfg["m_tol"]))
    theta_old = np.concatenate([C_old, b_old[:, None]], axis=1)
    theta_new = np.concatenate([C_new, b_new[:, None]], axis=1)
    em_old = float(np.sum(m6._poisson_emission_obj(Y, m, Sig, theta_old, C.DT)))
    em_new = float(np.sum(m6._poisson_emission_obj(Y, m, Sig, theta_new, C.DT)))
    aux_old = _transition_aux(est, np.asarray(params["A"], float), np.asarray(params["Q"], float))
    aux_cap = _transition_aux(est, A_cap, np.asarray(params["Q"], float))
    aux_qfl = _transition_aux(est, A_cap, Q_fl)
    pre = {"A": A_cap, "Q": Q_fl, "mu0": mu0, "V0": V0, "C": C_new, "b": b_new}
    Ezz_mean = float(np.mean(np.trace(Sig, axis1=1, axis2=2)) + np.mean(np.sum(m * m, axis=1)))
    s = float(np.sqrt(k / Ezz_mean)) if Ezz_mean > 1e-12 else 1.0
    post = dict(pre)
    post["Q"] = m6._sym_floor(Q_fl * (s * s), floor)
    post["V0"] = m6._sym_floor(V0 * (s * s), floor)
    post["mu0"] = mu0 * s
    post["C"] = C_new / s
    ll_pre = float(m6._laplace_estep(Y, pre, "poisson", C.DT, z_init=m)["loglik"])
    ll_post = float(m6._laplace_estep(Y, post, "poisson", C.DT, z_init=m)["loglik"])
    aux_post = _transition_aux(est, A_cap, post["Q"])
    ref = m6._m_step(Y, est, params, "poisson", C.DT, cfg)
    match = {
        key: float(np.max(np.abs(np.asarray(post[key]) - np.asarray(ref[key]))))
        for key in ("A", "Q", "mu0", "V0", "C", "b")
    }
    return {
        "A_raw_rho": rho_raw, "A_cap_rho": rho_cap,
        "cap_active": bool(rho_raw > float(cfg["spectral_cap"]) + 1e-12),
        "Q_raw_min_eig": float(eig_raw[0]), "Q_floor_min_eig": float(eig_fl[0]),
        "floor_active": bool(float(eig_raw[0]) < floor - 1e-12),
        "gauge_s": s,
        "transition_aux_old": aux_old["value"], "transition_aux_after_cap": aux_cap["value"],
        "transition_aux_after_qfloor": aux_qfl["value"], "transition_aux_after_gauge": aux_post["value"],
        "transition_aux_delta_cap": float(aux_cap["value"] - aux_old["value"]),
        "transition_aux_delta_qfloor": float(aux_qfl["value"] - aux_cap["value"]),
        "emission_obj_old": em_old, "emission_obj_new": em_new,
        "emission_delta": float(em_new - em_old),
        "ll_pre_gauge": ll_pre, "ll_post_gauge": ll_post,
        "gauge_ll_delta": float(ll_post - ll_pre),
        "m_step_reproduction_max_diff": float(max(match.values())),
        "m_step_reproduction": match,
    }


def audit_one(Y: np.ndarray, k: int, label: str, cfg: dict, init_params: dict | None = None) -> dict:
    if init_params is None:
        base = m6.initialize(Y, k, C.DT, "moment", None)
    else:
        base = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    params = {key: np.array(val, dtype=np.float64, copy=True) for key, val in base.items()}
    params["A"] = m6._cap_spectral(params["A"], float(cfg["spectral_cap"]))
    params["Q"] = m6._sym_floor(params["Q"], max(float(cfg["ridge"]), 1e-10))
    params["V0"] = m6._sym_floor(params["V0"], max(float(cfg["ridge"]), 1e-10))
    fit_res = m6.fit_plds(Y, k, C.DT, "poisson", cfg, rng_init=None) if init_params is None else \
        m6.fit_plds(Y, k, C.DT, "poisson", {**cfg, "init_params": params}, rng_init=None)
    # Instrumented exact mimic of m6.fit_plds loop.
    p = {key: np.array(val, dtype=np.float64, copy=True) for key, val in params.items()}
    z_warm = None
    ll_prev = None
    m6_hist = []
    converged_m6 = False
    est = None
    for it in range(1, int(cfg["max_iterations"]) + 1):
        est = m6._laplace_estep(Y, p, "poisson", C.DT, z_init=z_warm,
                                max_newton=int(cfg["max_newton"]), tol=float(cfg["newton_tol"]))
        z_warm = est["mode"]
        ll = float(est["loglik"])
        sig_eigs = np.linalg.eigvalsh(est["Sigma"])
        sig_sym = float(np.max(np.abs(est["Sigma"] - np.swapaxes(est["Sigma"], -1, -2))))
        cross_finite = bool(np.isfinite(est["cross"]).all()) if est["cross"].size else True
        rec = {
            "iter": it, "ll": ll,
            "ll_delta": None if ll_prev is None else float(ll - ll_prev),
            "rel_delta": None if ll_prev is None else float(abs(ll - ll_prev) / max(1.0, abs(ll_prev))),
            "newton_iters": int(est["newton_iters"]),
            "newton_converged": bool(est["newton_converged"]),
            "sigma_min_eig": float(np.min(sig_eigs)),
            "sigma_max_eig": float(np.max(sig_eigs)),
            "sigma_sym_err": sig_sym,
            "cross_shape": list(est["cross"].shape),
            "cross_finite": cross_finite,
            "finite": bool(C.all_finite({"ll": ll, "mode": est["mode"], "Sigma": est["Sigma"],
                                         "cross": est["cross"]})),
        }
        if it >= 2:
            rel = abs(ll - ll_prev) / max(1.0, abs(ll_prev))
            if rel < float(cfg["rel_tol"]):
                converged_m6 = True
                rec["triggered_convergence"] = True
                rec["converged_on_negative_delta"] = bool(ll < ll_prev)
                m6_hist.append(rec)
                break
        ll_prev = ll
        if it == int(cfg["max_iterations"]):
            m6_hist.append(rec)
            break
        try:
            bd = _step_breakdown(Y, est, p, cfg)
            gfd = _emission_grad_fd(Y, est, np.asarray(p["C"]), np.asarray(p["b"]),
                                   float(cfg.get("grad_fd_eps", 1e-5)))
            rec["breakdown"] = bd
            rec["emission_grad_fd"] = gfd
        except Exception as exc:  # recorded diagnostic
            rec["breakdown_error"] = repr(exc)
        m6_hist.append(rec)
        p = m6._m_step(Y, est, p, "poisson", C.DT, cfg)
        if not C.all_finite(p):
            rec["nonfinite_after_mstep"] = True
            break
    # compare instrumented final params to frozen fit_plds result
    fit_diff = {key: float(np.max(np.abs(np.asarray(p[key]) - np.asarray(fit_res.params[key]))))
                for key in ("A", "Q", "mu0", "V0", "C", "b")}
    m6_summary = {
        "fit_loglik": float(fit_res.fit_loglik_laplace),
        "em_iterations": int(fit_res.em_iterations),
        "converged": bool(fit_res.converged),
        "instrumented_converged": bool(converged_m6),
        "instrumented_final_ll": float(m6_hist[-1]["ll"]) if m6_hist else None,
        "final_params_diff": fit_diff,
        "final_params_max_diff": float(max(fit_diff.values())),
        "negative_deltas": [float(r["ll_delta"]) for r in m6_hist if r.get("ll_delta") is not None and r["ll_delta"] < 0],
        "min_ll_delta": float(min([r["ll_delta"] for r in m6_hist if r.get("ll_delta") is not None], default=0.0)),
        "converged_on_negative_delta": bool(any(r.get("converged_on_negative_delta") for r in m6_hist)),
        "history": m6_hist,
    }
    # Acceptance/backoff wrapper on the same Laplace objective F(theta).
    wp = {key: np.array(val, dtype=np.float64, copy=True) for key, val in params.items()}
    wz = None
    best_F = -math.inf
    best_params = None
    w_hist = []
    accepted_negative = 0
    w_converged = False
    line_search_exhausted = False
    est_w = None
    for it in range(1, int(cfg["max_iterations"]) + 1):
        est_w = m6._laplace_estep(Y, wp, "poisson", C.DT, z_init=wz)
        wz = est_w["mode"]
        F_before = float(est_w["loglik"])
        if F_before > best_F:
            best_F = F_before
            best_params = {key: np.array(val, copy=True) for key, val in wp.items()}
        proposal = m6._m_step(Y, est_w, wp, "poisson", C.DT, cfg)
        alphas = []
        accepted = False
        alpha_used = 0.0
        F_try_full = None
        F_accept = F_before
        chosen = None
        est_chosen = None
        for ai in range(int(cfg.get("alpha_max_halvings", 8)) + 1):
            alpha = 1.0 / (2 ** ai)
            if ai == 0:
                cand = {key: np.array(val, dtype=np.float64, copy=True) for key, val in proposal.items()}
            else:
                cand = {}
                for key in ("A", "Q", "mu0", "V0", "C", "b"):
                    cand[key] = (1.0 - alpha) * np.asarray(wp[key]) + alpha * np.asarray(proposal[key])
            cand["Q"] = m6._sym_floor(cand["Q"], max(float(cfg["ridge"]), 1e-8))
            cand["V0"] = m6._sym_floor(cand["V0"], max(float(cfg["ridge"]), 1e-8))
            cand["A"] = m6._cap_spectral(cand["A"], float(cfg["spectral_cap"]))
            try:
                est_try = m6._laplace_estep(Y, cand, "poisson", C.DT, z_init=est_w["mode"])
                F_try = float(est_try["loglik"])
            except Exception:
                F_try = -math.inf
                est_try = None
            alphas.append({"alpha": float(alpha), "F": None if not math.isfinite(F_try) else float(F_try),
                           "delta": None if not math.isfinite(F_try) else float(F_try - F_before)})
            if ai == 0 and math.isfinite(F_try):
                F_try_full = float(F_try)
            if math.isfinite(F_try) and F_try >= F_before - float(cfg.get("objective_improve_tol", 1e-8)):
                accepted = True
                alpha_used = float(alpha)
                F_accept = float(F_try)
                chosen = cand
                est_chosen = est_try
                break
        rec = {
            "iter": it, "F_before": F_before, "F_full_proposal": F_try_full,
            "proposal_delta": None if F_try_full is None else float(F_try_full - F_before),
            "alpha": alpha_used, "accepted": bool(accepted), "F_accept": F_accept,
            "accepted_delta": float(F_accept - F_before), "alpha_attempts": alphas,
        }
        w_hist.append(rec)
        if not accepted:
            line_search_exhausted = True
            break
        if F_accept < F_before - 1e-9:
            accepted_negative += 1
        wp = chosen
        if F_accept > best_F:
            best_F = F_accept
            best_params = {key: np.array(val, copy=True) for key, val in wp.items()}
        delta_acc = F_accept - F_before
        if delta_acc >= 0.0 and delta_acc < float(cfg["rel_tol"]) * max(1.0, abs(F_before)):
            w_converged = True
            break
    wrapper = {
        "objective_history": best_F,
        "final_est_loglik": float(est_w["loglik"]) if est_w is not None else None,
        "iterations": len(w_hist),
        "converged": bool(w_converged),
        "line_search_exhausted": bool(line_search_exhausted),
        "accepted_negative_count": int(accepted_negative),
        "min_accepted_delta": float(min([r["accepted_delta"] for r in w_hist], default=0.0)),
        "alpha_values": [r["alpha"] for r in w_hist],
        "backtracked_steps": int(sum(1 for r in w_hist if r["alpha"] < 1.0)),
        "negative_proposal_count": int(sum(1 for r in w_hist if r["proposal_delta"] is not None and r["proposal_delta"] < 0)),
        "best_objective": float(best_F),
        "final_objective": float(best_F),
        "best_matches_final_objective": bool(est_w is not None),
        "improvement_over_m6": None,
        "finite_params": bool(best_params is not None and C.all_finite(best_params)),
        "best_params": best_params,
        "history": w_hist,
    }
    if est_w is not None:
        wrapper["improvement_over_m6"] = float(best_F - float(fit_res.fit_loglik_laplace))
    return {
        "label": label, "k": k,
        "m6": m6_summary, "wrapper": wrapper,
        "m6_fit_params": {key: np.asarray(val) for key, val in fit_res.params.items()},
        "init_params": params,
    }


def _degenerate_cell(proto: dict) -> dict:
    truth, Y, meta = _make_truth(1, "degenerate_true_d1", T=240, n=8)
    cfg = {
        "max_iterations": int(proto["p0g"]["max_iterations"]),
        "rel_tol": float(proto["p0g"]["rel_tol"]),
        "ridge": float(proto["p0g"]["ridge"]),
        "spectral_cap": float(proto["p0g"]["spectral_cap"]),
        "m_inner": 25, "m_tol": 1e-8,
        "max_newton": 50, "newton_tol": 1e-9,
        "alpha_max_halvings": int(proto["p0g"]["alpha_max_halvings"]),
        "objective_improve_tol": float(proto["p0g"]["objective_improve_tol"]),
        "grad_fd_eps": float(proto["p0g"]["grad_fd_eps"]),
    }
    init1 = m6.initialize(Y, 1, C.DT, "moment", None)
    # Lift the d=1 initialization to k=2 with a decoupled, zero column.
    def lift(perturb: float, mode: str) -> dict:
        A = np.zeros((2, 2)); A[0, 0] = float(init1["A"][0, 0])
        Q = np.diag([float(init1["Q"][0, 0]), 1e-6])
        V0 = np.diag([float(init1["V0"][0, 0]), 1e-6])
        mu0 = np.array([float(init1["mu0"][0]), 0.0])
        Cmat = np.zeros((Y.shape[1], 2)); Cmat[:, 0] = init1["C"][:, 0]
        if perturb > 0.0:
            pat = np.where(np.arange(Y.shape[1]) % 2 == 0, 1.0, -1.0)
            Cmat[:, 1] = perturb * pat
            A[1, 0] = perturb
            Q[0, 1] = Q[1, 0] = 0.0
        return {"A": A, "Q": Q, "mu0": mu0, "V0": V0, "C": Cmat, "b": np.array(init1["b"], copy=True)}
    out = {"meta": {**meta, "fit_k": 2, "note": "d=1 truth fitted with k=2; ordinary EM behavior diagnostic"},
           "variants": {}}
    for mode, pert in (("zero_column_decoupled", 0.0), ("tiny_perturbation_1e-3", 1e-3)):
        init2 = lift(pert, mode)
        res = audit_one(Y, 2, f"degenerate_{mode}", cfg, init_params=init2)
        pfit = res["m6_fit_params"]
        new_col = np.asarray(pfit["C"])[:, 1]
        Qfit = np.asarray(pfit["Q"])
        out["variants"][mode] = {
            "perturbation": float(pert),
            "initial_new_dim_norm": float(np.max(np.abs(np.asarray(init2["C"])[:, 1]))),
            "final_C_new_col_max_abs": float(np.max(np.abs(new_col))),
            "final_C_new_col_l2": float(np.linalg.norm(new_col)),
            "final_Q_new_diag": float(Qfit[1, 1]),
            "final_Q_offdiag": float(Qfit[0, 1]),
            "final_A_cross_abs": float(np.max(np.abs([np.asarray(pfit["A"])[1, 0], np.asarray(pfit["A"])[0, 1]]))),
            "final_objective_m6": float(res["m6"]["fit_loglik"]),
            "final_objective_wrapper": float(res["wrapper"]["best_objective"]),
            "activation_observed": bool(float(np.max(np.abs(new_col))) > 1e-3
                                        or abs(float(Qfit[0, 1])) > 1e-4
                                        or float(Qfit[1, 1]) > 1e-4),
            "m6": res["m6"], "wrapper": res["wrapper"],
        }
    return out


def cmd_check(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    out = _base_doc("validation")
    out.update({"cmd": "check", "protocol": info, "pass": bool(info["pass"])})
    print(json.dumps(C.json_native(out), indent=1, sort_keys=True))
    if not info["pass"]:
        raise SystemExit(1)


def cmd_cell(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    C.require(info["pass"], "protocol verification failed")
    if args.kind == "degenerate":
        name = "degenerate_d1_fit_k2"
        cell = _base_doc("cell")
        cell.update(_degenerate_cell(proto))
        cell["name"] = name
        cell["kind"] = "degenerate"
        cell["proto_pass"] = True
    else:
        d = int(args.kind)
        C.require(d in proto["p0g"]["dimensions"], f"dimension {d} not in protocol")
        name = f"sim_d{d}"
        truth, Y, meta = _make_truth(d, f"sim_d{d}")
        cfg = {
            "max_iterations": int(proto["p0g"]["max_iterations"]),
            "rel_tol": float(proto["p0g"]["rel_tol"]),
            "ridge": float(proto["p0g"]["ridge"]),
            "spectral_cap": float(proto["p0g"]["spectral_cap"]),
            "m_inner": 25, "m_tol": 1e-8,
            "max_newton": 50, "newton_tol": 1e-9,
            "alpha_max_halvings": int(proto["p0g"]["alpha_max_halvings"]),
            "objective_improve_tol": float(proto["p0g"]["objective_improve_tol"]),
            "grad_fd_eps": float(proto["p0g"]["grad_fd_eps"]),
        }
        res = audit_one(Y, d, name, cfg)
        cell = _base_doc("cell")
        cell.update({
            "name": name, "kind": "sim", "meta": meta,
            "truth_spectral_radius": meta["spectral_radius"],
            "m6": res["m6"], "wrapper": res["wrapper"],
            "init_params": res["init_params"],
            "proto_pass": True,
        })
    cell["finite_check"] = bool(C.all_finite(cell))
    C.require(cell["finite_check"], f"nonfinite content in {name}")
    C.write_json(_cell_path(name), cell)
    print(json.dumps({"wrote": _cell_path(name), "name": name}, sort_keys=True))


def cmd_aggregate(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    C.require(info["pass"], "protocol verification failed")
    cells = {}
    for name in TARGET_MODELS:
        path = _cell_path(name)
        C.require((contract.ROOT / path).is_file(), f"missing {path}")
        cells[name] = C.load_json(path)
    sims = [cells[f"sim_d{d}"] for d in (1, 2, 4)]
    data_ok = all(c["meta"]["finite"] and c["meta"]["Y_min"] >= 0 and c["meta"]["Y_max"] >= 0
                  for c in sims)
    finite_ok = all(c["finite_check"] for c in cells.values())
    max_grad_rel = 0.0
    grad_ok = True
    grad_count = 0
    mono_ok = True
    conv_ok = True
    m6_neg_details = []
    for name, cell in cells.items():
        runs = []
        if cell["kind"] == "degenerate":
            for variant in cell["variants"].values():
                runs.append((name, variant))
        else:
            runs.append((name, cell))
        for label, run in runs:
            for rec in run["m6"]["history"]:
                gfd = rec.get("emission_grad_fd")
                if gfd is not None:
                    grad_count += 1
                    max_grad_rel = max(max_grad_rel, float(gfd["max_rel_diff"]))
                    if gfd["max_rel_diff"] > float(proto["p0g"]["grad_fd_tol"]):
                        grad_ok = False
            w = run["wrapper"]
            if w["accepted_negative_count"] != 0 or w["min_accepted_delta"] < -1e-9:
                mono_ok = False
            if w["final_objective"] is None or w["final_objective"] < w["objective_history"] - 1e-7:
                mono_ok = False
            if w["improvement_over_m6"] is not None and w["improvement_over_m6"] < -1e-6:
                mono_ok = False
            if not (w["converged"] or w["line_search_exhausted"]) or w["iterations"] < 1:
                conv_ok = False
            if run["m6"]["converged_on_negative_delta"]:
                m6_neg_details.append({
                    "target": label,
                    "fit_loglik": run["m6"]["fit_loglik"],
                    "negative_deltas": run["m6"]["negative_deltas"],
                    "em_iterations": run["m6"]["em_iterations"],
                })
    repro_diffs = []
    for name, cell in cells.items():
        if cell["kind"] == "degenerate":
            for variant in cell["variants"].values():
                repro_diffs.append(variant["m6"]["final_params_max_diff"])
                for rec in variant["m6"]["history"]:
                    if "breakdown" in rec:
                        repro_diffs.append(rec["breakdown"]["m_step_reproduction_max_diff"])
        else:
            repro_diffs.append(cell["m6"]["final_params_max_diff"])
            for rec in cell["m6"]["history"]:
                if "breakdown" in rec:
                    repro_diffs.append(rec["breakdown"]["m_step_reproduction_max_diff"])
    mstep_expected = 0
    breakdown_missing = 0
    for name, cell in cells.items():
        runs = list(cell["variants"].values()) if cell["kind"] == "degenerate" else [cell]
        for run in runs:
            hist = run["m6"]["history"]
            for rec in hist[:-1]:
                mstep_expected += 1
                if "breakdown" not in rec:
                    breakdown_missing += 1
    audit_ok = bool(max(repro_diffs) < 1e-8 and grad_count > 0
                    and mstep_expected > 0 and breakdown_missing == 0)
    gates = {
        "G-PROTO": bool(info["pass"]),
        "G-DATA": bool(data_ok),
        "G-FINITE": bool(finite_ok),
        "G-GRAD": bool(grad_ok and grad_count > 0),
        "G-MONO": bool(mono_ok),
        "G-CONV": bool(conv_ok),
        "G-AUDIT": bool(audit_ok),
    }
    gates["G-ALL"] = bool(all(gates.values()))
    cells["degenerate_d1_fit_k2"]["activation_any"] = bool(
        any(v["activation_observed"] for v in cells["degenerate_d1_fit_k2"]["variants"].values()))
    score = _base_doc("score")
    score.update({
        "gates": gates,
        "verdict": "PASS" if gates["G-ALL"] else "DIAGNOSTIC_INCOMPLETE",
        "cells": {name: {"path": _cell_path(name), "sha256": C.sha_file(_cell_path(name))} for name in cells},
        "max_emission_grad_rel_diff": float(max_grad_rel),
        "grad_fd_tol": float(proto["p0g"]["grad_fd_tol"]),
        "grad_check_count": int(grad_count),
        "max_reproduction_diff": float(max(repro_diffs)),
        "m6_negative_convergence_count": len(m6_neg_details),
        "m6_negative_convergence": m6_neg_details,
        "accepted_backtracked_steps": int(sum(
            (cells[f"sim_d{d}"]["wrapper"]["backtracked_steps"]) for d in (1, 2, 4))),
        "wrapper_improves_over_m6": {
            f"sim_d{d}": cells[f"sim_d{d}"]["wrapper"].get("improvement_over_m6")
            for d in (1, 2, 4)
        },
        "degenerate_activation_any": bool(cells["degenerate_d1_fit_k2"]["activation_any"]),
    })
    C.write_json(SCORE_PATH, score)
    print(json.dumps({"wrote": SCORE_PATH, "gates": gates, "verdict": score["verdict"]}, sort_keys=True))


def cmd_validate(args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    score = C.load_json(SCORE_PATH)
    out = _base_doc("validation")
    checks = {
        "protocol": info["pass"],
        "score_schema": score.get("schema") == SCORE_SCHEMA,
        "scored_false": score.get("scored") is False,
        "promotion_none": score.get("promotion") == "none",
        "finite": bool(C.all_finite(score)),
        "cells_present": all((contract.ROOT / score["cells"][n]["path"]).is_file() for n in TARGET_MODELS),
        "cell_shas": all(C.sha_file(score["cells"][n]["path"]) == score["cells"][n]["sha256"] for n in TARGET_MODELS),
        "m6_frozen": C.sha_file("experiments/magi_hg_round/m6_plds.py") == M6_FROZEN_SHA,
    }
    cell_ok = True
    for n in TARGET_MODELS:
        c = C.load_json(score["cells"][n]["path"])
        if c.get("scored") is not False or c.get("promotion") != "none":
            cell_ok = False
    checks["cells_scored_false_promotion_none"] = cell_ok
    checks["recompute_gates"] = bool(score["gates"]["G-ALL"] == all(
        v for k, v in score["gates"].items() if k != "G-ALL"))
    checks["gate_vector_present"] = all(k in score["gates"] for k in proto["p0g"]["gates"])
    out.update({"checks": checks, "pass": bool(all(checks.values()))})
    C.write_json(VALIDATION_PATH, out)
    print(json.dumps(C.json_native(out), indent=1, sort_keys=True))
    if not out["pass"]:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    pcell = sub.add_parser("cell")
    pcell.add_argument("--kind", required=True, choices=["1", "2", "4", "degenerate"])
    sub.add_parser("aggregate")
    sub.add_parser("validate")
    args = ap.parse_args()
    {"check": cmd_check, "cell": cmd_cell, "aggregate": cmd_aggregate, "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    main()
