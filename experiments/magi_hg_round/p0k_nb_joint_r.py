"""P0-K (5.1): joint NB dispersion r_i estimation on synthetic panels (new files only)."""
from __future__ import annotations

import argparse
import datetime as dt
import math
import time

import numpy as np
from scipy.linalg import cholesky, solve_discrete_lyapunov
from scipy.optimize import minimize_scalar
from scipy.special import betainc, gammaincc

from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0e_emission_ablation as E
from experiments.magi_hg_round import m6_plds as m6
from experiments.magi_hg_round import p0klmnop_common as K

SCHEMA_CELL = "magi_hg.p0k.cell.v1"
SCHEMA_SCORE = "magi_hg.p0k.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0k.validation.v1"
CELL_DIR = "results/magi_hg/p0k_nb_joint_r_cells"
SCORE_PATH = "results/magi_hg/p0k_nb_joint_r_score.json"
VALIDATION_PATH = "results/magi_hg/p0k_nb_joint_r_validation.json"
CFG = {
    "max_iterations": 25,
    "rel_tol": 1e-8,
    "ridge": 1e-6,
    "spectral_cap": 0.995,
    "lmax": K.LMAX,
    "m_inner": 60,
    "m_tol": 1e-6,
    "e4_reg": 0.0,
    "alpha_max_halvings": 12,
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _cell_path(panel: str) -> str:
    return f"{CELL_DIR}/{panel}_p0k_nb_joint_r_cell.json"


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "P0-K exploratory synthetic NB joint-r audit; scored=false, promotion=none. "
            "Real 6-mouse joint drift fit remains HOLD: "
            "real_panel_joint_fit_authorized=false, real_panel_joint_fit_executed=false."
        ),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
    }


def _sym(A) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    return 0.5 * (A + A.T)


def _truth_and_data(proto: dict, panel: str) -> dict:
    p0k = proto["p0k"]
    k = int(p0k["latent_dim"])
    n = int(p0k["n_units"])
    Tt = int(p0k["T_train"])
    Te = int(p0k["T_eval"])
    r_true = np.asarray(p0k["r_true"], dtype=np.float64)
    theta = 0.35 if panel == "k_sim_a" else 1.05
    rho = 0.62
    A = rho * np.array([[math.cos(theta), -math.sin(theta)],
                        [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    Q = np.diag([0.22, 0.14])
    Pinf = _sym(solve_discrete_lyapunov(A, Q))
    Pinf = K.sym_floor(Pinf, 1e-12)
    mu0 = np.zeros(k)
    rngp = np.random.default_rng(K.seed_for(p0k["sim_seed_prefix"], panel, "params"))
    C0 = rngp.normal(size=(n, k))
    scales = np.array([0.65, 0.85, 1.05, 1.25, 0.75, 0.95, 1.15, 0.55], dtype=np.float64)
    Cmat = C0 / np.maximum(np.linalg.norm(C0, axis=1, keepdims=True), 1e-12) * scales[:, None]
    target_means = np.array([2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 5.0, 12.0], dtype=np.float64)
    rate = target_means / K.DT
    b = np.log(np.expm1(np.maximum(rate, 1e-6)))
    true = {"A": A, "Q": Q, "Pinf": Pinf, "mu0": mu0, "V0": Pinf.copy(),
            "C": Cmat, "b": b, "r": r_true.copy(), "theta": theta, "rho": rho}

    def simulate(seed, T):
        rng = np.random.default_rng(seed)
        Lp = cholesky(Pinf, lower=True)
        Lq = cholesky(Q, lower=True)
        z = np.empty((T, k))
        z[0] = Lp @ rng.standard_normal(k)
        for t in range(1, T):
            z[t] = A @ z[t - 1] + Lq @ rng.standard_normal(k)
        eta = z @ Cmat.T + b[None, :]
        g, _, _, _ = C.link_eval(eta, "softplus", K.LMAX)
        lam = K.DT * g
        out = np.zeros((T, n), dtype=np.int64)
        for u in range(n):
            rr = float(r_true[u])
            lu = lam[:, u]
            shape = rr
            scale = np.where(lu > 0.0, lu / rr, 1.0)
            gdraw = rng.gamma(shape=shape, scale=scale)
            ldraw = np.where(lu > 0.0, np.minimum(gdraw, 1e7), 0.0)
            out[:, u] = rng.poisson(ldraw)
        return out, z, lam

    Y_train, z_train, lam_train = simulate(K.seed_for(p0k["sim_seed_prefix"], panel, "train"), Tt)
    Y_eval, z_eval, lam_eval = simulate(K.seed_for(p0k["sim_seed_prefix"], panel, "eval"), Te)
    return {"true": true, "Y_train": Y_train, "Y_eval": Y_eval,
            "z_train": z_train, "z_eval": z_eval,
            "lam_train": lam_train, "lam_eval": lam_eval}


def _r_step_nb(Y: np.ndarray, est: dict, params: dict, r_bounds, order: int) -> dict:
    mode = np.asarray(est["mode"], dtype=np.float64)
    Sig = np.asarray(est["Sigma"], dtype=np.float64)
    Cmat = np.asarray(params["C"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    eta = mode @ Cmat.T + b[None, :]
    v = np.einsum("ui,tij,uj->tu", Cmat, Sig, Cmat, optimize=True)
    z, w = K.stable_gh_nodes(int(order))
    eta_node = eta[:, :, None] + np.sqrt(np.maximum(v, 0.0))[:, :, None] * z[None, None, :]
    g, _, _, _ = C.link_eval(eta_node, "softplus", K.LMAX)
    lam = K.DT * g
    logw = np.log(w)
    T, n = Y.shape
    lo, hi = math.log(float(r_bounds[0])), math.log(float(r_bounds[1]))
    out = np.empty(n)
    details = []
    for u in range(n):
        yu = Y[:, u].astype(np.float64)

        def neg(x: float) -> float:
            rr = math.exp(float(x))
            lp = K.nb_logpmf(yu[:, None], lam[:, u, :], np.full_like(lam[:, u, :], rr)) + logw[None, :]
            return -float(np.sum(np.logaddexp.reduce(lp, axis=1)))

        res = minimize_scalar(neg, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-8, "maxiter": 500})
        rv = float(np.clip(math.exp(float(res.x)), float(r_bounds[0]), float(r_bounds[1])))
        out[u] = rv
        details.append({"probe": int(K.PROBES[u]), "r": rv, "neg_ll": float(res.fun),
                        "success": bool(res.success), "nit": int(getattr(res, "nit", -1))})
    return {"r": out, "details": details}


def _e_step(Y, params, z_init=None):
    return C.laplace_estep_general(Y, params, "E3", K.DT, z_init=z_init,
                                   lmax=K.LMAX, max_newton=500, tol=1e-9)


def _fit_k0(Y: np.ndarray, init_params: dict, proto: dict) -> dict:
    p0k = proto["p0k"]
    cfg = dict(CFG)
    cfg["max_iterations"] = int(p0k["max_em_iter"])
    init_snapshot = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    init_match_diff = float(max(float(np.max(np.abs(np.asarray(init_snapshot[k]) - np.asarray(init_params[k]))))
                                for k in init_snapshot))
    est0 = _e_step(Y, init_snapshot)
    res = C.fit_general(Y, int(p0k["latent_dim"]), "E3", K.DT, cfg,
                        init_params=init_snapshot, rng=None)
    hist = res["history"]
    # Convergence fraction over accepted parameter updates only (not rejected trials).
    conv_flags = [bool(h.get("newton_converged", False)) for h in hist if h.get("accepted")]
    conv_frac = float(np.mean(conv_flags)) if conv_flags else 0.0
    all_h = []
    for h in hist:
        all_h.append({k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                      for k, v in h.items()})
    return {
        "arm": "K0_frozen",
        "params": res["params"],
        "objective": float(res["objective"]),
        "F_initial": float(est0["loglik"]),
        "F_final": float(res["objective"]),
        "iterations": int(res["iterations"]),
        "converged": bool(res["converged"]),
        "history": all_h,
        "e_step_newton_converged_fraction": conv_frac,
        "e_step_converged_count": int(sum(conv_flags)),
        "e_step_total_count": int(len(conv_flags)),
        "e_step_final_newton_converged": bool(hist[-1]["newton_converged"]) if hist else bool(est0["newton_converged"]),
        "init_est_newton_converged": bool(est0["newton_converged"]),
        "init_snapshot": init_snapshot,
        "init_match_diff": init_match_diff,
        "init_params_max_abs_diff": init_match_diff,
        "r_updated": False,
        "r_update_count": 0,
        "fit_returned_finite": bool(res.get("finite", False)),
        "r_step_details": [],
    }


def _fit_k1(Y: np.ndarray, init_params: dict, proto: dict) -> dict:
    p0k = proto["p0k"]
    max_it = int(p0k["max_em_iter"])
    rb = p0k["r_bounds"]
    rel_tol = float(CFG["rel_tol"])
    init_snapshot = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init_params.items()}
    init_match_diff = float(max(float(np.max(np.abs(np.asarray(init_snapshot[k]) - np.asarray(init_params[k]))))
                                for k in init_snapshot))
    params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in init_snapshot.items()}
    est = _e_step(Y, params)
    init_est_converged = bool(est["newton_converged"])
    conv_flags = []
    F_initial = float(est["loglik"])
    F_cur = F_initial
    best_F = F_cur
    best_params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
    history = []
    r_update_count = 0
    parameter_update_count = 0
    r_changed = False
    converged = False
    z_warm = est["mode"]
    for it in range(1, max_it + 1):
        est = _e_step(Y, params, z_init=z_warm)
        est_conv = bool(est["newton_converged"])
        z_warm = est["mode"]
        F_cur = float(est["loglik"])
        proposal = C.mstep_general(Y, est, params, "E3", K.DT, CFG)
        proposal = {k: np.array(v, dtype=np.float64, copy=True) for k, v in proposal.items()}
        # Recompute the posterior under the latent M-step proposal (old r) so
        # that the r step uses (C, b) and (mode, Sigma) in the same latent
        # gauge/parameterization (mstep_general applies an exact gauge scaling).
        est_prop = _e_step(Y, proposal, z_init=est["mode"])
        proposal_est_converged = bool(est_prop["newton_converged"])
        rs = _r_step_nb(Y, est_prop, proposal, rb, int(p0k["r_gh_order"]))
        proposal["r"] = rs["r"]
        r_prop = np.asarray(proposal["r"], dtype=np.float64)
        r_before = np.asarray(params["r"], dtype=np.float64)
        r_proposal_changed = bool(float(np.max(np.abs(r_prop - r_before))) > 1e-12)
        # Backtracking acceptance keeps monotone Laplace objective.
        accepted = False
        alpha_used = 0.0
        F_try_full = None
        F_accept = F_cur
        new_params = params
        est_acc = est
        accepted_conv = None
        for ai in range(13):
            alpha = 1.0 / (2 ** ai)
            if ai == 0:
                cand = proposal
            else:
                cand = C.interpolate_params(params, proposal, alpha)
            cand["A"] = m6._cap_spectral(cand["A"], float(CFG["spectral_cap"]))
            cand["Q"] = K.sym_floor(cand["Q"], max(float(CFG["ridge"]), 1e-8))
            cand["V0"] = K.sym_floor(cand["V0"], max(float(CFG["ridge"]), 1e-8))
            cand["r"] = np.clip(np.asarray(cand["r"], dtype=np.float64), float(rb[0]), float(rb[1]))
            try:
                est_try = _e_step(Y, cand, z_init=est["mode"])
                F_try = float(est_try["loglik"])
            except Exception:
                F_try = -math.inf
                est_try = None
                accepted_conv = False
            if ai == 0:
                F_try_full = F_try
            if math.isfinite(F_try) and F_try >= F_cur:
                accepted = True
                alpha_used = alpha
                new_params = cand
                est_acc = est_try
                F_accept = F_try
                accepted_conv = bool(est_try["newton_converged"])
                break
        rec = {
            "iter": int(it),
            "F_before": float(F_cur),
            "F_full_proposal": float(F_try_full) if F_try_full is not None and math.isfinite(F_try_full) else None,
            "proposal_delta": float(F_try_full - F_cur) if F_try_full is not None and math.isfinite(F_try_full) else None,
            "alpha": float(alpha_used),
            "accepted": bool(accepted),
            "F_accept": float(F_accept),
            "accepted_delta": float(F_accept - F_cur),
            "newton_converged": est_conv,
            "newton_iters": int(est.get("newton_iters", 0)),
            "proposal_est_newton_converged": proposal_est_converged,
            "proposal_est_newton_iters": int(est_prop.get("newton_iters", 0)),
            "candidate_newton_converged": bool(accepted_conv) if accepted else None,
            "r_proposal": [float(v) for v in r_prop],
            "r_after": [float(v) for v in np.asarray(new_params["r"], dtype=np.float64)],
            "r_proposal_changed": bool(r_proposal_changed),
            "r_step_success": bool(all(d["success"] for d in rs["details"])),
            "r_step_details": rs["details"],
        }
        history.append(rec)
        if not accepted:
            break
        parameter_update_count += 1
        conv_flags.append(est_conv)
        r_after = np.asarray(new_params["r"], dtype=np.float64)
        if float(np.max(np.abs(r_after - r_before))) > 1e-12:
            r_update_count += 1
            r_changed = True
        params = new_params
        est = est_acc
        z_warm = est["mode"]
        if F_accept > best_F:
            best_F = F_accept
            best_params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
        if (F_accept - F_cur) < rel_tol * max(1.0, abs(F_cur)) and F_accept >= F_cur:
            converged = True
            break
    conv_frac = float(np.mean(conv_flags)) if conv_flags else 0.0
    r_final = np.asarray(best_params["r"], dtype=np.float64)
    return {
        "arm": "K1_joint",
        "params": best_params,
        "objective": float(best_F),
        "F_initial": float(F_initial),
        "F_final": float(best_F),
        "iterations": int(len(history)),
        "converged": bool(converged),
        "history": history,
        "e_step_newton_converged_fraction": conv_frac,
        "e_step_converged_count": int(sum(conv_flags)),
        "e_step_total_count": int(len(conv_flags)),
        "e_step_final_newton_converged": bool(conv_flags[-1]) if conv_flags else bool(init_est_converged),
        "init_est_newton_converged": bool(init_est_converged),
        "init_snapshot": init_snapshot,
        "init_match_diff": init_match_diff,
        "init_params_max_abs_diff": init_match_diff,
        "parameter_update_count": int(parameter_update_count),
        "r_updated": bool(r_changed),
        "r_update_count": int(r_update_count),
        "r_in_bounds": bool(np.all(r_final >= float(rb[0])) and np.all(r_final <= float(rb[1]))),
        "fit_returned_finite": bool(K.all_finite({k: np.asarray(v) for k, v in best_params.items()})),
        "r_step_details": [d for h in history for d in h["r_step_details"]][:64],
    }


def _closure_cov(params: dict, lags, h: int) -> np.ndarray:
    A = np.asarray(params["A"], dtype=np.float64)
    Q = K.sym_floor(params["Q"], 1e-12)
    Pinf = _sym(solve_discrete_lyapunov(A, Q))
    Cmat = np.asarray(params["C"], dtype=np.float64)
    Ah = np.linalg.matrix_power(A, int(h))
    return Cmat @ Ah @ Pinf @ Cmat.T


def _rel_frob(X: np.ndarray, Y: np.ndarray) -> float:
    return float(np.linalg.norm(X - Y, ord="fro") / max(np.linalg.norm(Y, ord="fro"), 1e-12))


def _pit_stats(eta_pred, v_pred, obs, r_vec, order=64):
    z, w = K.stable_gh_nodes(int(order))
    vl = np.broadcast_to(np.asarray(v_pred, dtype=np.float64), np.asarray(eta_pred).shape)
    eta = np.asarray(eta_pred, dtype=np.float64)[..., None] + np.sqrt(np.maximum(vl, 0.0))[..., None] * z
    g, _, _, _ = C.link_eval(eta, "softplus", K.LMAX)
    lam = K.DT * g
    yy = np.asarray(obs, dtype=np.float64)[..., None]
    logpmf = K.nb_logpmf(yy, lam, np.asarray(r_vec, dtype=np.float64).reshape((1,) * (eta.ndim - 2) + (len(r_vec), 1)))
    pmf = np.exp(logpmf)
    p_nb = lam / (lam + np.asarray(r_vec, dtype=np.float64).reshape((1,) * (eta.ndim - 2) + (len(r_vec), 1)))
    # P(Y <= y-1): 0 for y=0, else betainc(r, y, p).
    cdf_prev = np.where(yy > 0.0, betainc(np.asarray(r_vec, dtype=np.float64).reshape((1,) * (eta.ndim - 2) + (len(r_vec), 1)),
                                           yy, p_nb), 0.0)
    pit_nodes = np.clip(cdf_prev + 0.5 * pmf, 0.0, 1.0)
    pit = np.sum(w[None, None, None, :] * pit_nodes, axis=-1)
    flat = np.sort(pit.reshape(-1))
    n = flat.size
    if n == 0:
        return {"pit_mean": None, "pit_var": None, "pit_ks": None}
    ks = float(max(np.max(np.arange(1, n + 1) / n - flat), np.max(flat - np.arange(0, n) / n)))
    return {"pit_mean": float(np.mean(flat)), "pit_var": float(np.var(flat)),
            "pit_ks": ks, "pit_min": float(flat[0]), "pit_max": float(flat[-1])}


def _eval_params(Y_eval: np.ndarray, params: dict, proto: dict) -> dict:
    p0k = proto["p0k"]
    origins = [int(x) for x in p0k["eval_origins"]]
    H = int(p0k["eval_horizon"])
    ms, Ps, finfo = E._filter_laplace_general(
        Y_eval, params, "E3", K.DT, n_steps=max(origins), lmax=K.LMAX,
        max_newton=25, tol=1e-8)
    eta_pred, v_pred = E._forecast_general(ms, Ps, params, "E3", origins=origins, horizon=H)
    obs_future = np.stack([Y_eval[int(r0):int(r0) + H, :] for r0 in origins], axis=0)
    pred = K.mixture_predictive_stable(
        eta_pred, v_pred, obs_future, "E3", order=int(p0k["predictive_gh_order"]),
        dt=K.DT, lmax=K.LMAX, r_vec=params["r"])
    nll = float(np.mean(pred["nll"]))
    mae = float(np.mean(np.abs(pred["mean"] - obs_future)))
    rel_mean = float(mae / max(float(np.mean(obs_future)), 1e-12))
    emp_var = np.var(obs_future, axis=0, ddof=1)
    var_err = float(np.mean(np.abs(np.mean(pred["var"], axis=0) - emp_var)))
    var_rel = float(np.mean(np.abs(np.mean(pred["var"], axis=0) - emp_var) / np.maximum(emp_var, 1e-12)))
    pit = _pit_stats(eta_pred, v_pred, obs_future, params["r"], order=int(p0k["predictive_gh_order"]))
    return {
        "nll": nll,
        "cond_mean_mae": mae,
        "cond_mean_rel_err": rel_mean,
        "cond_var_abs_err": var_err,
        "cond_var_rel_err": var_rel,
        "pit": pit,
        "filter_finite": bool(finfo.get("finite", False)),
        "filter_newton_converged_fraction": float(finfo.get("newton_converged_fraction", 0.0)),
        "filter_max_newton_iters": int(finfo.get("max_newton_iters", 0)),
        "origins": origins,
        "horizon": H,
    }


def _arm_metrics(arm_res: dict, data: dict, proto: dict) -> dict:
    truth = data["true"]
    p = arm_res["params"]
    r_true = np.asarray(truth["r"], dtype=np.float64)
    r_hat = np.asarray(p["r"], dtype=np.float64)
    log_ratio = np.log(np.maximum(r_hat, 1e-300) / r_true)
    K0_true = truth["C"] @ truth["Pinf"] @ truth["C"].T
    K0_hat = _closure_cov(p, [], 0)
    lags = [1, 2, 4, 8]
    lag_err = {}
    for h in lags:
        Kh_true = _closure_cov(truth, [], h)
        Kh_hat = _closure_cov(p, lags, h)
        lag_err[str(h)] = _rel_frob(Kh_hat, Kh_true)
    ev = _eval_params(data["Y_eval"], p, proto)
    return {
        "r_hat": [float(x) for x in r_hat],
        "r_true": [float(x) for x in r_true],
        "r_ratio": [float(x) for x in (r_hat / r_true)],
        "r_mean_abs_log_err": float(np.mean(np.abs(log_ratio))),
        "r_max_abs_log_err": float(np.max(np.abs(log_ratio))),
        "cov0_obs_frobenius_rel_err": _rel_frob(K0_hat, K0_true),
        "lag_cov_frobenius_rel_err": lag_err,
        "lag_cov_mean_frobenius_rel_err": float(np.mean(list(lag_err.values()))),
        "eval_nll": float(ev["nll"]),
        "eval": ev,
        "F_final": float(arm_res["F_final"]),
        "F_initial": float(arm_res["F_initial"]),
        "iterations": int(arm_res["iterations"]),
        "converged": bool(arm_res["converged"]),
        "e_step_newton_converged_fraction": float(arm_res["e_step_newton_converged_fraction"]),
        "e_step_final_newton_converged": bool(arm_res["e_step_final_newton_converged"]),
        "r_updated": bool(arm_res["r_updated"]),
        "r_in_bounds": bool(arm_res.get("r_in_bounds", True)),
        "init_params_max_abs_diff": float(arm_res["init_params_max_abs_diff"]),
        "fit_returned_finite": bool(arm_res.get("fit_returned_finite", True)),
        "solver_history_finite": bool(K.all_finite([h for h in arm_res["history"]])),
    }


def _build_cell(proto: dict, panel: str) -> dict:
    t0 = time.time()
    proto_info = K.sha_check_protocol(proto)
    data = _truth_and_data(proto, panel)
    p0k = proto["p0k"]
    k = int(p0k["latent_dim"])
    init = C.init_general(data["Y_train"], k, "E3", K.DT, K.LMAX,
                          rng=np.random.default_rng(K.seed_for(p0k["init_seed_prefix"], panel)))
    init_copy = {key: np.array(val, dtype=np.float64, copy=True) for key, val in init.items()}
    k0 = _fit_k0(data["Y_train"], init_copy, proto)
    k1 = _fit_k1(data["Y_train"], init_copy, proto)
    init_arm_diff = float(max(
        float(np.max(np.abs(np.asarray(k0["init_snapshot"][q], dtype=np.float64)
                             - np.asarray(k1["init_snapshot"][q], dtype=np.float64))))
        for q in init_copy)) if set(k0["init_snapshot"]) == set(k1["init_snapshot"]) else math.inf
    init_cell_diff = float(max(
        float(np.max(np.abs(np.asarray(init_copy[q], dtype=np.float64)
                             - np.asarray(k0["init_snapshot"][q], dtype=np.float64))))
        for q in init_copy))
    k0_m = _arm_metrics(k0, data, proto)
    k1_m = _arm_metrics(k1, data, proto)

    Ytr = data["Y_train"]
    Yev = data["Y_eval"]
    true = data["true"]
    Pinf = np.asarray(true["Pinf"], dtype=np.float64)
    pinf_eig = np.linalg.eigvalsh(_sym(Pinf))
    data_checks = {
        "Y_train_shape": [int(x) for x in Ytr.shape],
        "Y_eval_shape": [int(x) for x in Yev.shape],
        "Y_train_int_nonneg": bool(np.issubdtype(Ytr.dtype, np.integer) and np.all(Ytr >= 0)),
        "Y_eval_int_nonneg": bool(np.issubdtype(Yev.dtype, np.integer) and np.all(Yev >= 0)),
        "Y_train_finite": bool(np.all(np.isfinite(Ytr))),
        "Y_eval_finite": bool(np.all(np.isfinite(Yev))),
        "truth_finite": bool(K.all_finite({q: v for q, v in true.items() if isinstance(v, (np.ndarray, float, int))})),
        "Pinf_min_eig": float(pinf_eig[0]),
        "Pinf_positive_definite": bool(pinf_eig[0] > 0.0),
        "real_panel_joint_fit_executed": False,
        "real_panel_joint_fit_authorized": False,
        "Y_train_sha256": K.array_sha_float64(Ytr),
        "Y_eval_sha256": K.array_sha_float64(Yev),
    }
    data_ok = bool(
        data_checks["Y_train_shape"] == [int(p0k["T_train"]), int(p0k["n_units"])]
        and data_checks["Y_eval_shape"] == [int(p0k["T_eval"]), int(p0k["n_units"])]
        and data_checks["Y_train_int_nonneg"] and data_checks["Y_eval_int_nonneg"]
        and data_checks["Y_train_finite"] and data_checks["Y_eval_finite"]
        and data_checks["truth_finite"] and data_checks["Pinf_positive_definite"]
    )

    def _solver_ok(arm_res, arm_m):
        fin = (math.isfinite(arm_m["F_final"]) and math.isfinite(arm_m["F_initial"])
               and arm_m["F_final"] >= arm_m["F_initial"] - 1e-6
               and arm_m["solver_history_finite"]
               and arm_res.get("fit_returned_finite", True))
        return bool(arm_m["e_step_newton_converged_fraction"] >= 0.95 and fin)

    k0_solver = _solver_ok(k0, k0_m)
    k1_solver = bool(_solver_ok(k1, k1_m) and k1["r_in_bounds"] and k1["r_updated"])
    init_diff = float(max(float(np.max(np.abs(np.asarray(init_copy[q]) - np.asarray(k0["params"][q]))))
                          for q in init_copy if q != "r"))
    # Check K0 r stayed exactly at initial r (frozen behavior).
    k0_r_diff = float(np.max(np.abs(np.asarray(k0["params"]["r"]) - np.asarray(init_copy["r"]))))
    init_equal = bool(init_arm_diff == 0.0 and init_cell_diff == 0.0
                      and k0["init_match_diff"] == 0.0 and k1["init_match_diff"] == 0.0
                      and k0_r_diff == 0.0)
    solver_ok = bool(k0_solver and k1_solver and init_equal)
    r_reduction = float(1.0 - k1_m["r_mean_abs_log_err"] / max(k0_m["r_mean_abs_log_err"], 1e-300))
    gain_checks = {
        "r_error_rel_reduction": r_reduction,
        "r_error_rel_reduction_ok": bool(k1_m["r_mean_abs_log_err"] <= 0.90 * k0_m["r_mean_abs_log_err"]),
        "cov0_delta": float(k1_m["cov0_obs_frobenius_rel_err"] - k0_m["cov0_obs_frobenius_rel_err"]),
        "cov0_ok": bool(k1_m["cov0_obs_frobenius_rel_err"] <= k0_m["cov0_obs_frobenius_rel_err"] + 0.02),
        "lag_cov_delta": float(k1_m["lag_cov_mean_frobenius_rel_err"] - k0_m["lag_cov_mean_frobenius_rel_err"]),
        "lag_cov_ok": bool(k1_m["lag_cov_mean_frobenius_rel_err"] <= k0_m["lag_cov_mean_frobenius_rel_err"] + 0.02),
        "eval_nll_delta": float(k1_m["eval_nll"] - k0_m["eval_nll"]),
        "eval_nll_ok": bool(k1_m["eval_nll"] <= k0_m["eval_nll"] + 0.02),
    }
    gain_ok = bool(gain_checks["r_error_rel_reduction_ok"] and gain_checks["cov0_ok"]
                   and gain_checks["lag_cov_ok"] and gain_checks["eval_nll_ok"])
    gates = {
        "K-PROTO": bool(proto_info["ok"]),
        "K-DATA": bool(data_ok),
        "K-SOLVER": bool(solver_ok),
        "K-FINITE": bool(all_finite_flag({"k0_m": k0_m, "k1_m": k1_m, "gain": gain_checks,
                                          "data": data_checks, "init": init_copy,
                                          "solver_k0": k0["F_final"], "solver_k1": k1["F_final"]})),
        "K-JOINT-GAIN": bool(gain_ok),
    }
    doc = _base_doc(SCHEMA_CELL)
    doc.update({
        "panel": panel,
        "model": "E3",
        "latent_dim": k,
        "n_units": int(p0k["n_units"]),
        "init_max_abs_diff_between_arms": init_arm_diff,
        "init_max_abs_diff_from_cell_init": init_cell_diff,
        "k0_r_max_abs_diff_from_init": k0_r_diff,
        "init_equal": init_equal,
        "protocol_info": proto_info,
        "data_checks": data_checks,
        "data_ok": data_ok,
        "truth": {
            "r": [float(x) for x in true["r"]],
            "A": true["A"].tolist(),
            "Q": true["Q"].tolist(),
            "Pinf": Pinf.tolist(),
            "C": true["C"].tolist(),
            "b": [float(x) for x in true["b"]],
            "mu0": [float(x) for x in true["mu0"]],
            "theta": float(true["theta"]),
            "rho": float(true["rho"]),
        },
        "init_params": {q: np.asarray(v, dtype=np.float64).tolist() for q, v in init_copy.items()},
        "arms": {
            "K0_frozen": {"metrics": k0_m, "k0_frozen_r_stayed": bool(k0_r_diff == 0.0)},
            "K1_joint": {"metrics": k1_m, "r_updated": bool(k1["r_updated"]),
                         "r_update_count": int(k1["r_update_count"]),
                         "r_in_bounds": bool(k1["r_in_bounds"])},
        },
        "solver": {
            "k0": {q: k0[q] for q in ("F_initial", "F_final", "iterations", "converged",
                                      "e_step_newton_converged_fraction", "e_step_converged_count",
                                      "e_step_total_count", "e_step_final_newton_converged",
                                      "r_updated", "r_update_count", "fit_returned_finite")},
            "k1": {q: k1[q] for q in ("F_initial", "F_final", "iterations", "converged",
                                      "e_step_newton_converged_fraction", "e_step_converged_count",
                                      "e_step_total_count", "e_step_final_newton_converged",
                                      "r_updated", "r_update_count", "r_in_bounds", "fit_returned_finite")},
            "k0_history": k0["history"],
            "k1_history": k1["history"],
        },
        "joint_gain": gain_checks,
        "gates": gates,
        "checks": {
            "protocol_ok": bool(proto_info["ok"]),
            "data_ok": data_ok,
            "k0_solver_ok": k0_solver,
            "k1_solver_ok": k1_solver,
            "init_equal": init_equal,
            "joint_gain_ok": gain_ok,
        },
        "verdict": "PASS" if all(gates.values()) and all_finite_flag(doc) else "FAIL",
        "seconds": float(time.time() - t0),
    })
    doc["all_finite"] = bool(K.all_finite(doc))
    doc["gates"]["K-FINITE"] = bool(doc["all_finite"])
    doc["verdict"] = "PASS" if (all(doc["gates"].values()) and doc["all_finite"]) else "FAIL"
    return doc


def all_finite_flag(doc: dict) -> bool:
    return bool(K.all_finite(doc))


def _validate_cell_doc(doc: dict, proto: dict) -> tuple[bool, dict]:
    p0k = proto["p0k"]
    th = p0k["gate_thresholds"]
    checks = {}
    checks["schema"] = doc.get("schema") == SCHEMA_CELL
    checks["scored_false"] = doc.get("scored") is False
    checks["promotion_none"] = doc.get("promotion") == "none"
    checks["hold_fields"] = (doc.get("real_panel_joint_fit_authorized") is False
                             and doc.get("real_panel_joint_fit_executed") is False)
    checks["panel_in_protocol"] = doc.get("panel") in p0k["panels"]
    checks["all_finite"] = doc.get("all_finite") is True and bool(K.all_finite(doc))
    arms = doc.get("arms", {})
    k0 = arms.get("K0_frozen", {}).get("metrics", {})
    k1 = arms.get("K1_joint", {}).get("metrics", {})
    data_ok = bool(doc.get("data_ok"))
    protocol_ok = bool(doc.get("protocol_info", {}).get("ok", False))
    solver_inner = doc.get("checks", {})
    k0_solver = bool(k0.get("e_step_newton_converged_fraction", 0.0) >= th["e_step_converged_fraction_min"]
                     and k0.get("F_final", -math.inf) >= k0.get("F_initial", math.inf) + th["F_final_minus_initial_min"]
                     and k0.get("solver_history_finite") is True
                     and k0.get("fit_returned_finite") is True)
    k1_solver = bool(k1.get("e_step_newton_converged_fraction", 0.0) >= th["e_step_converged_fraction_min"]
                     and k1.get("F_final", -math.inf) >= k1.get("F_initial", math.inf) + th["F_final_minus_initial_min"]
                     and k1.get("solver_history_finite") is True
                     and k1.get("fit_returned_finite") is True
                     and k1.get("r_updated") is True and k1.get("r_in_bounds") is True)
    init_equal = bool(doc.get("init_equal") is True)
    solver_ok = bool(k0_solver and k1_solver and init_equal)
    gain = doc.get("joint_gain", {})
    r0 = float(k0.get("r_mean_abs_log_err", math.inf))
    r1 = float(k1.get("r_mean_abs_log_err", math.inf))
    gain_ok = bool(
        r1 <= 0.90 * r0
        and float(k1.get("cov0_obs_frobenius_rel_err", math.inf)) <= float(k0.get("cov0_obs_frobenius_rel_err", math.inf)) + th["cov0_frobenius_allow_increase"]
        and float(k1.get("lag_cov_mean_frobenius_rel_err", math.inf)) <= float(k0.get("lag_cov_mean_frobenius_rel_err", math.inf)) + th["lag_cov_mean_frobenius_allow_increase"]
        and float(k1.get("eval_nll", math.inf)) <= float(k0.get("eval_nll", math.inf)) + th["eval_nll_allow_increase"]
    )
    gates = {
        "K-PROTO": protocol_ok,
        "K-DATA": data_ok,
        "K-SOLVER": solver_ok,
        "K-FINITE": bool(doc.get("all_finite") is True),
        "K-JOINT-GAIN": gain_ok,
    }
    checks["gates_match"] = bool(doc.get("gates") == gates)
    checks["verdict_matches"] = bool(doc.get("verdict") == ("PASS" if all(gates.values()) else "FAIL"))
    checks["joint_gain_consistent"] = bool(
        bool(gain.get("r_error_rel_reduction_ok")) == (r1 <= 0.90 * r0)
        and bool(gain.get("cov0_ok")) == (float(k1.get("cov0_obs_frobenius_rel_err", math.inf)) <= float(k0.get("cov0_obs_frobenius_rel_err", math.inf)) + th["cov0_frobenius_allow_increase"])
        and bool(gain.get("lag_cov_ok")) == (float(k1.get("lag_cov_mean_frobenius_rel_err", math.inf)) <= float(k0.get("lag_cov_mean_frobenius_rel_err", math.inf)) + th["lag_cov_mean_frobenius_allow_increase"])
        and bool(gain.get("eval_nll_ok")) == (float(k1.get("eval_nll", math.inf)) <= float(k0.get("eval_nll", math.inf)) + th["eval_nll_allow_increase"])
    )
    ok = all(bool(v) for v in checks.values())
    return ok, {"checks": {k: bool(v) for k, v in checks.items()}, "recomputed_gates": gates}


def cmd_check(args) -> None:
    proto = K.require_protocol()
    out = {"protocol": K.sha_check_protocol(proto),
           "panels": proto["p0k"]["panels"],
           "counts_cache": K.COUNTS_CACHE}
    print(__import__("json").dumps(K.json_native(out), indent=1, sort_keys=True))


def cmd_cell(args) -> None:
    proto = K.require_protocol()
    doc = _build_cell(proto, args.key)
    K.write_json(_cell_path(args.key), doc)
    print(__import__("json").dumps({"path": _cell_path(args.key), "panel": args.key,
                                    "verdict": doc["verdict"], "gates": doc["gates"]}, indent=1, sort_keys=True))


def cmd_cells(args) -> None:
    proto = K.require_protocol()
    for panel in proto["p0k"]["panels"]:
        doc = _build_cell(proto, panel)
        K.write_json(_cell_path(panel), doc)
        print(panel, doc["verdict"], doc["gates"])


def _cell_paths(proto):
    return [_cell_path(p) for p in proto["p0k"]["panels"]]


def cmd_aggregate(args) -> None:
    proto = K.require_protocol()
    cells = []
    cell_sha = {}
    for path in _cell_paths(proto):
        cells.append(K.load_json(path))
        cell_sha[path] = K.sha_file(path)
    gates_list = {}
    for g in proto["p0k"]["gates"]:
        gates_list[g] = bool(all(bool(c.get("gates", {}).get(g, False)) for c in cells))
    gates = {
        "K-PROTO": bool(K.sha_check_protocol(proto)["ok"]),
        "K-DATA": bool(all(c.get("gates", {}).get("K-DATA") for c in cells)),
        "K-SOLVER": bool(all(c.get("gates", {}).get("K-SOLVER") for c in cells)),
        "K-FINITE": bool(all(c.get("all_finite") is True for c in cells)),
        "K-JOINT-GAIN": bool(all(c.get("joint_gain", {}).get("r_error_rel_reduction_ok") for c in cells)
                             and all(c.get("gates", {}).get("K-JOINT-GAIN") for c in cells)),
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"
    score = _base_doc(SCHEMA_SCORE)
    score.update({
        "protocol_path": K.PROTOCOL_PATH,
        "protocol_sha256": K.sha_file(K.PROTOCOL_PATH),
        "design_doc": K.DESIGN_DOC,
        "design_sha256": K.sha_file(K.DESIGN_DOC),
        "protocol_checks": K.sha_check_protocol(proto),
        "panels": proto["p0k"]["panels"],
        "cell_paths": _cell_paths(proto),
        "cell_sha256": cell_sha,
        "gates": gates,
        "gate_details": gates_list,
        "verdict": verdict,
        "summary": {p: {"verdict": c.get("verdict"), "gates": c.get("gates"),
                        "joint_gain": c.get("joint_gain"),
                        "k0": c.get("arms", {}).get("K0_frozen", {}).get("metrics", {}),
                        "k1": c.get("arms", {}).get("K1_joint", {}).get("metrics", {})}
                    for p, c in zip(proto["p0k"]["panels"], cells)},
        "thresholds": proto["p0k"]["gate_thresholds"],
    })
    score["all_finite"] = bool(K.all_finite(score))
    K.write_json(SCORE_PATH, score)
    print(__import__("json").dumps({"score": SCORE_PATH, "verdict": verdict, "gates": gates,
                                    "all_finite": score["all_finite"]}, indent=1))


def cmd_validate(args) -> None:
    proto = K.require_protocol()
    score = K.load_json(SCORE_PATH)
    proto_info = K.sha_check_protocol(proto)
    checks = {}
    checks["score_schema"] = score.get("schema") == SCHEMA_SCORE
    checks["score_scored_false"] = score.get("scored") is False
    checks["score_promotion_none"] = score.get("promotion") == "none"
    checks["score_hold_fields"] = (score.get("real_panel_joint_fit_authorized") is False
                                   and score.get("real_panel_joint_fit_executed") is False)
    checks["score_all_finite"] = score.get("all_finite") is True and bool(K.all_finite(score))
    checks["protocol_sha"] = score.get("protocol_sha256") == K.sha_file(K.PROTOCOL_PATH)
    checks["design_sha"] = score.get("design_sha256") == K.sha_file(K.DESIGN_DOC)
    checks["protocol_ok"] = bool(proto_info["ok"])
    cell_paths = _cell_paths(proto)
    checks["cell_paths"] = score.get("cell_paths") == cell_paths
    sha_ok = True
    cell_valid = []
    cells = []
    for path in cell_paths:
        try:
            csha = K.sha_file(path)
            cell = K.load_json(path)
        except Exception:
            sha_ok = False
            cell_valid.append({"path": path, "ok": False})
            continue
        cells.append(cell)
        if score.get("cell_sha256", {}).get(path) != csha:
            sha_ok = False
        okc, det = _validate_cell_doc(cell, proto)
        cell_valid.append({"path": path, "sha256": csha, "ok": bool(okc), **det})
    checks["cell_sha"] = sha_ok
    checks["cells_valid"] = all(v.get("ok", False) for v in cell_valid)
    # Recompute aggregate gates from cells.
    recomputed_gates = {
        "K-PROTO": bool(proto_info["ok"]),
        "K-DATA": bool(all(c.get("gates", {}).get("K-DATA") for c in cells)),
        "K-SOLVER": bool(all(c.get("gates", {}).get("K-SOLVER") for c in cells)),
        "K-FINITE": bool(all(c.get("all_finite") is True for c in cells)),
        "K-JOINT-GAIN": bool(all(c.get("gates", {}).get("K-JOINT-GAIN") for c in cells)),
    }
    checks["gates_match"] = bool(score.get("gates") == recomputed_gates)
    checks["verdict_match"] = bool(score.get("verdict") == ("PASS" if all(recomputed_gates.values()) else "FAIL"))
    checks["cell_checks_match"] = bool(all(c.get("scored") is False and c.get("promotion") == "none" for c in cells))
    all_checks_pass = bool(all(checks.values()))
    val = _base_doc(SCHEMA_VALIDATION)
    val.update({
        "all_checks_pass": all_checks_pass,
        "checks": {k: bool(v) for k, v in checks.items()},
        "score_path": SCORE_PATH,
        "score_sha256": K.sha_file(SCORE_PATH),
        "protocol_sha256": K.sha_file(K.PROTOCOL_PATH),
        "design_sha256": K.sha_file(K.DESIGN_DOC),
        "cell_validation": cell_valid,
        "recomputed_gates": recomputed_gates,
        "score_verdict": score.get("verdict"),
    })
    val["all_finite"] = bool(K.all_finite(val))
    K.write_json(VALIDATION_PATH, val)
    print(__import__("json").dumps({"validation": VALIDATION_PATH, "all_checks_pass": all_checks_pass,
                                    "checks": val["checks"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cell", "cells", "aggregate", "validate"])
    ap.add_argument("--key", default=None)
    ap.add_argument("--animal", default=None)
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "cell":
        key = args.key or args.animal
        if key is None:
            raise SystemExit("cell requires --key")
        args.key = key
        cmd_cell(args)
    elif args.cmd == "cells":
        cmd_cells(args)
    elif args.cmd == "aggregate":
        cmd_aggregate(args)
    elif args.cmd == "validate":
        cmd_validate(args)


if __name__ == "__main__":
    main()
