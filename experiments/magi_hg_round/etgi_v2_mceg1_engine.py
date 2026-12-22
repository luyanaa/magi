"""Gauge-invariant analytical moment constraints M0-M5 & smooth AL engine (etgi_v2_mceg1).

Builds read-only atop frozen Phase 4 ModelNDLap2Grad (O(T d^4) Laplace-2 exact gradients +
zero-cancellation boxed NB log r gradient + Poisson-referenced stabilized NB log-PMF).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import expit

from experiments.magi_hg_round import etgi_v2_ext1_common as E1C
from experiments.magi_hg_round import etgi_v2_mceg1_common as CM
from experiments.magi_hg_round import etgi_v2_real4_engine as E4

LOG2PI = math.log(2.0 * math.pi)
LOG_50K = math.log(float(CM.MC_FREEGEN_DRAWS))


def _log_expm1_pos(w: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe log(exp(w) - 1) for w > 0 without RuntimeWarnings."""
    wa = np.maximum(np.asarray(w, dtype=np.float64), 1.0e-300)
    out = np.empty_like(wa)
    hi = wa > 30.0
    if np.any(hi):
        wh = wa[hi]
        out[hi] = wh + np.log1p(-np.exp(-np.minimum(wh, 700.0)))
    lo = ~hi
    if np.any(lo):
        wl = wa[lo]
        out[lo] = np.log(np.maximum(np.expm1(wl), 1.0e-300))
    return out


def compute_r_infeasible_count(log_r: np.ndarray, log_mu: np.ndarray, log_fmax_m1: np.ndarray) -> int:
    s = np.logaddexp(0.0, -np.asarray(log_r, dtype=np.float64))
    rhs = np.logaddexp(0.0, np.asarray(log_fmax_m1, dtype=np.float64) - np.asarray(log_mu, dtype=np.float64))
    return int(np.sum(s > rhs))


def moment_metrics_general_gauge(
    A: np.ndarray,
    Q: np.ndarray,
    C: np.ndarray,
    b: np.ndarray,
    r: np.ndarray,
    dt: float,
    P_inf: np.ndarray | None = None,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """GL(d)-invariant analytical stationary moments for Exp-NB SSM."""
    Aa = np.asarray(A, dtype=np.float64)
    Qa = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    Ca = np.asarray(C, dtype=np.float64)
    ba = np.asarray(b, dtype=np.float64)
    ra = np.asarray(r, dtype=np.float64)
    if P_inf is None:
        Pinf = solve_discrete_lyapunov(Aa, Qa)
        Pinf = 0.5 * (Pinf + Pinf.T)
    else:
        Pinf = 0.5 * (np.asarray(P_inf, dtype=np.float64) + np.asarray(P_inf, dtype=np.float64).T)
    K_mat = Ca @ Pinf @ Ca.T
    K_diag = np.maximum(np.diag(K_mat), 0.0)
    log_mu = math.log(float(dt)) + ba + 0.5 * K_diag
    log_r = np.log(np.maximum(ra, 1.0e-300))
    s = np.logaddexp(0.0, -log_r)
    w = s + K_diag
    q = _log_expm1_pos(w)
    log_V = np.logaddexp(log_mu, 2.0 * log_mu + q)
    log_fano = log_V - log_mu
    u4 = 4.0 * K_diag
    log_rse = np.where(u4 > 1.0e-12, 0.5 * (_log_expm1_pos(u4) - LOG_50K), -350.0)
    max_log_rse = float(np.max(log_rse))
    max_rse_50k = float(math.exp(max_log_rse)) if max_log_rse <= 650.0 else None
    max_log10_rse_50k = float(max_log_rse / math.log(10.0))
    out: dict[str, Any] = {
        "P_inf": Pinf,
        "K_mat": K_mat,
        "K_diag": K_diag,
        "log_mu": log_mu,
        "log_V": log_V,
        "log_fano": log_fano,
        "log_rse_50k": log_rse,
        "max_K_jj": float(np.max(K_diag)),
        "max_log_V": float(np.max(log_V)),
        "max_log_fano": float(np.max(log_fano)),
        "max_rse_50k": max_rse_50k,
        "max_log10_rse_50k": max_log10_rse_50k,
    }
    if budget is not None:
        log_fmax_m1 = np.asarray(budget["log_fmax_m1"], dtype=np.float64)
        a_f = log_fmax_m1 - log_mu
        g_fano = K_diag + s - np.logaddexp(0.0, a_f)
        out["g_fano"] = g_fano
        out["g_K"] = K_diag - CM.K_FIXED
        out["g_mu_hi"] = log_mu - np.asarray(budget["log_mu_hi"], dtype=np.float64)
        out["g_mu_lo"] = np.asarray(budget["log_mu_lo"], dtype=np.float64) - log_mu
        out["r_infeasible_count"] = compute_r_infeasible_count(log_r, log_mu, log_fmax_m1)
    return out


def eval_mceg_constraints_and_pen(
    arm: str,
    C: np.ndarray,
    b: np.ndarray,
    log_r: np.ndarray,
    dt: float,
    budget: dict[str, Any],
    al_lam: np.ndarray | None = None,
    al_rho: float = CM.AL_RHO_INIT,
) -> dict[str, Any]:
    """Exact analytical MCEG soft penalties (unscaled), constraints, and AL term (scaled)."""
    M, d = C.shape
    K_mat = C @ C.T
    K_diag = np.maximum(np.diag(K_mat), 0.0)
    log_mu = math.log(float(dt)) + b + 0.5 * K_diag
    s = np.logaddexp(0.0, -log_r)
    w = s + K_diag
    q = _log_expm1_pos(w)
    log_V = np.logaddexp(log_mu, 2.0 * log_mu + q)
    expit_neg_lr = expit(-log_r)

    pen_unscaled = 0.0
    g_pen_C = np.zeros((M, d), dtype=np.float64)
    g_pen_b = np.zeros(M, dtype=np.float64)
    g_pen_lr = np.zeros(M, dtype=np.float64)

    # Soft log-variance penalty (unscaled nat objective) for M3 / M5
    lam_V = CM.LAM_V_M3 if arm == "M3_Var_Soft" else (CM.LAM_V_M5 if arm == "M5_MultiObj" else 0.0)
    if lam_V > 0.0:
        err_v = log_V - budget["log_V_fit"]
        pen_unscaled += 0.5 * lam_V * float(np.sum(err_v * err_v))
        dp_dlogV = lam_V * err_v
        lmq = log_mu + q
        p2 = expit(lmq)
        dlogV_dlogmu = 1.0 + p2
        dlogV_dw = np.exp(np.minimum(log_mu + w - np.logaddexp(0.0, lmq), 500.0))
        g_pen_b += dp_dlogV * dlogV_dlogmu
        dpen_dK = dp_dlogV * (0.5 * dlogV_dlogmu + dlogV_dw)
        g_pen_C += 2.0 * dpen_dK[:, None] * C
        g_pen_lr += dp_dlogV * dlogV_dw * (-expit_neg_lr)

    # Soft off-diagonal stationary covariance Frobenius penalty (unscaled) for M5
    if arm == "M5_MultiObj":
        if (
            float(np.max(log_mu + K_diag)) > CM.M5_OFFDIAG_MAX_LOG_MU_PLUS_K
            or float(np.max(2.0 * log_mu + K_diag)) > CM.M5_OFFDIAG_MAX_2LOG_MU_PLUS_K
        ):
            return {"ok": False, "reason": "m5_offdiag_overflow_guard"}
        mu = np.exp(log_mu)
        mu_mu = np.outer(mu, mu)
        exp_K = np.exp(K_mat)
        Sig = mu_mu * np.expm1(K_mat)
        diff = Sig - budget["ft_cov"]
        np.fill_diagonal(diff, 0.0)
        scale_off = CM.LAM_OFF_M5 / float(budget["ft_cov_frob_sq"])
        pen_unscaled += 0.5 * scale_off * float(np.sum(diff * diff))
        E = scale_off * diff
        g_lmu = 2.0 * np.sum(E * Sig, axis=1)
        G_K = E * (mu_mu * exp_K)
        np.fill_diagonal(G_K, 0.5 * g_lmu)
        g_pen_C += 2.0 * (G_K @ C)
        g_pen_b += g_lmu

    # Constraints g(theta) <= 0
    if arm == "M1_K_Hard":
        c_vals = K_diag - CM.K_FIXED
    elif arm in ("M2_Fano_Hard", "M5_MultiObj"):
        a_f = budget["log_fmax_m1"] - log_mu
        c_vals = K_diag + s - np.logaddexp(0.0, a_f)
    elif arm == "M4_MeanFano_Hard":
        a_f = budget["log_fmax_m1"] - log_mu
        g_fano = K_diag + s - np.logaddexp(0.0, a_f)
        g_hi = log_mu - budget["log_mu_hi"]
        g_lo = budget["log_mu_lo"] - log_mu
        c_vals = np.concatenate([g_fano, g_hi, g_lo])
    else:
        c_vals = np.zeros(0, dtype=np.float64)

    al_val = 0.0
    g_al_C = np.zeros((M, d), dtype=np.float64)
    g_al_b = np.zeros(M, dtype=np.float64)
    g_al_lr = np.zeros(M, dtype=np.float64)
    if c_vals.size > 0:
        lam_v = np.zeros(c_vals.size, dtype=np.float64) if al_lam is None else np.asarray(al_lam, dtype=np.float64)
        t_vec = lam_v + float(al_rho) * c_vals
        pos = np.maximum(0.0, t_vec)
        al_val = (0.5 / float(al_rho)) * float(np.sum(pos * pos - lam_v * lam_v))
        if arm == "M1_K_Hard":
            g_al_C += 2.0 * pos[:, None] * C
        elif arm in ("M2_Fano_Hard", "M5_MultiObj"):
            sig_a = expit(budget["log_fmax_m1"] - log_mu)
            g_al_b += pos * sig_a
            dg_dK = 1.0 + 0.5 * sig_a
            g_al_C += 2.0 * (pos * dg_dK)[:, None] * C
            g_al_lr += pos * (-expit_neg_lr)
        elif arm == "M4_MeanFano_Hard":
            p_f = pos[:M]
            p_h = pos[M:2 * M]
            p_l = pos[2 * M:3 * M]
            sig_a = expit(budget["log_fmax_m1"] - log_mu)
            g_al_b += p_f * sig_a + p_h - p_l
            dg_dK = p_f * (1.0 + 0.5 * sig_a) + 0.5 * (p_h - p_l)
            g_al_C += 2.0 * dg_dK[:, None] * C
            g_al_lr += p_f * (-expit_neg_lr)

    return {
        "ok": True,
        "pen_unscaled": float(pen_unscaled),
        "g_pen_C": g_pen_C,
        "g_pen_b": g_pen_b,
        "g_pen_lr": g_pen_lr,
        "c_vals": c_vals,
        "al_val": float(al_val),
        "g_al_C": g_al_C,
        "g_al_b": g_al_b,
        "g_al_lr": g_al_lr,
        "max_violation": (float(np.max(np.maximum(0.0, c_vals))) if c_vals.size > 0 else 0.0),
        "r_infeasible_count": compute_r_infeasible_count(log_r, log_mu, budget["log_fmax_m1"]),
    }


def _pack_mceg_grad(blocks, n_raw: int, g_C: np.ndarray, g_b: np.ndarray, g_lr: np.ndarray) -> np.ndarray:
    g = np.zeros(n_raw, dtype=np.float64)
    for name, st, en in blocks:
        if name == "C":
            g[st:en] = g_C.reshape(-1)
        elif name == "b":
            g[st:en] = g_b
        elif name == "log_r":
            g[st:en] = g_lr
    return g


def eval_mceg_obj_grad(
    mod: E4.ModelNDLap2Grad,
    raw: np.ndarray,
    arm: str,
    budget: dict[str, Any],
    al_lam: np.ndarray | None = None,
    al_rho: float = CM.AL_RHO_INIT,
    warm: bool = False,
) -> dict[str, Any]:
    ev = mod.eval_obj_grad(raw, order=2, warm=warm, reg_cfg=CM.REG_G5_BASE)
    p = ev["params"]
    C = np.asarray(p["C"], dtype=np.float64)
    b = np.asarray(p["b"], dtype=np.float64)
    log_r = np.log(np.maximum(np.asarray(p["r"], dtype=np.float64), 1.0e-300))
    mc = eval_mceg_constraints_and_pen(arm, C, b, log_r, mod.dt, budget, al_lam=al_lam, al_rho=al_rho)
    if not mc["ok"]:
        raise RuntimeError(mc["reason"])
    scale = float(mod.T * mod.M)
    obj_unscaled = float(ev["obj_unscaled"]) + float(mc["pen_unscaled"])
    g_pen_raw = _pack_mceg_grad(mod.blocks, raw.size, mc["g_pen_C"], mc["g_pen_b"], mc["g_pen_lr"])
    g_al_raw = _pack_mceg_grad(mod.blocks, raw.size, mc["g_al_C"], mc["g_al_b"], mc["g_al_lr"])
    grad_unscaled = ev["grad_raw"] + g_pen_raw
    obj_scaled_al = obj_unscaled / scale + float(mc["al_val"])
    grad_scaled_al = grad_unscaled / scale + g_al_raw
    return {
        "ev": ev,
        "mc": mc,
        "obj_unscaled": obj_unscaled,
        "grad_unscaled": grad_unscaled,
        "obj_scaled_al": float(obj_scaled_al),
        "grad_scaled_al": np.ascontiguousarray(grad_scaled_al, dtype=np.float64),
    }


def _n_constraints(arm: str, M: int) -> int:
    if arm in ("M1_K_Hard", "M2_Fano_Hard", "M5_MultiObj"):
        return M
    if arm == "M4_MeanFano_Hard":
        return 3 * M
    return 0


def fit_nd_mceg(
    Y: np.ndarray,
    d: int,
    dt: float,
    arm: str,
    x0: np.ndarray,
    budget: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mod = E4.ModelNDLap2Grad(Y, d, "nb", dt)
    M = mod.M
    x_cur = np.clip(np.asarray(x0, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])

    p0 = mod.decode(x_cur)
    mm0 = moment_metrics_general_gauge(
        p0["A"], p0["Q"], p0["C"], p0["b"], p0["r"], dt, P_inf=np.eye(d), budget=budget
    )
    n_r_inf_init = int(mm0["r_infeasible_count"])

    n_c = _n_constraints(arm, M)
    lam = np.zeros(n_c, dtype=np.float64)
    rho = float(CM.AL_RHO_INIT)
    al_lam_used = lam.copy()
    al_rho_used = rho
    outer_iters = 0
    total_nit = 0
    last_res = None

    try:
        ev0 = eval_mceg_obj_grad(mod, x_cur, arm, budget, al_lam=lam, al_rho=rho, warm=True)
        g0_norm = float(np.linalg.norm(ev0["grad_scaled_al"]))
    except Exception:
        g0_norm = math.inf

    if n_c == 0:
        def _fg_uncon(x: np.ndarray):
            try:
                out = eval_mceg_obj_grad(mod, x, arm, budget, al_lam=None, al_rho=rho, warm=True)
                return float(out["obj_scaled_al"]), out["grad_scaled_al"]
            except Exception:
                return float("nan"), np.full(x.shape, float("nan"), dtype=np.float64)

        last_res = minimize(
            _fg_uncon, x_cur, method="L-BFGS-B", jac=True, bounds=mod.bounds,
            options={"maxiter": CM.OPT_MAXITER, "maxcor": CM.OPT_MAXCOR, "ftol": CM.OPT_FTOL, "gtol": CM.OPT_GTOL},
        )
        x_cur = np.clip(np.asarray(last_res.x, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
        total_nit = int(last_res.nit)
    else:
        for outer in range(CM.AL_MAX_OUTER):
            outer_iters = outer + 1
            al_lam_used = lam.copy()
            al_rho_used = float(rho)

            def _fg_al(x: np.ndarray, _lam=al_lam_used, _rho=al_rho_used):
                try:
                    out = eval_mceg_obj_grad(mod, x, arm, budget, al_lam=_lam, al_rho=_rho, warm=True)
                    return float(out["obj_scaled_al"]), out["grad_scaled_al"]
                except Exception:
                    return float("nan"), np.full(x.shape, float("nan"), dtype=np.float64)

            last_res = minimize(
                _fg_al, x_cur, method="L-BFGS-B", jac=True, bounds=mod.bounds,
                options={"maxiter": CM.AL_INNER_MAXITER, "maxcor": CM.OPT_MAXCOR, "ftol": CM.OPT_FTOL, "gtol": CM.OPT_GTOL},
            )
            x_cur = np.clip(np.asarray(last_res.x, dtype=np.float64), mod.bounds[:, 0], mod.bounds[:, 1])
            total_nit += int(last_res.nit)

            out_k = eval_mceg_obj_grad(mod, x_cur, arm, budget, al_lam=al_lam_used, al_rho=al_rho_used, warm=True)
            c_vals = out_k["mc"]["c_vals"]
            max_viol = float(out_k["mc"]["max_violation"])
            if max_viol <= CM.AL_VIOL_TOL:
                break
            if outer < CM.AL_MAX_OUTER - 1:
                lam = np.maximum(0.0, lam + rho * c_vals)
                rho = min(rho * CM.AL_RHO_MULT, CM.AL_RHO_MAX)

    rt = time.perf_counter() - t0
    xf = x_cur
    try:
        out_f = eval_mceg_obj_grad(mod, xf, arm, budget, al_lam=al_lam_used, al_rho=al_rho_used, warm=False)
        evf = out_f["ev"]
        mcf = out_f["mc"]
        cert_ok = bool(evf["mode_cert"]["ok"] and evf["mode_cert"]["spd"])
        ll = float(evf["ll"])
        anom = bool(ll > E1C.R4.POSITIVE_COUNT_LL_TOL)
        p = evf["params"]
        C = np.asarray(p["C"], dtype=np.float64)
        eigvals = np.maximum(np.linalg.eigvalsh(C.T @ C), 0.0)
        tr = float(np.sum(eigvals))
        tr2 = float(np.sum(eigvals * eigvals))
        eff_rank = float((tr * tr) / tr2) if tr2 > 1.0e-30 else 0.0
        pg = E4._proj_grad_inf(xf, out_f["grad_scaled_al"], mod.bounds)
        svs = sorted([abs(float(v)) for v in p["s"]], reverse=True)
        mmf = moment_metrics_general_gauge(
            p["A"], p["Q"], p["C"], p["b"], p["r"], dt, P_inf=np.eye(d), budget=budget
        )
        return {
            "ok": bool(cert_ok and math.isfinite(ll) and not anom),
            "cert_ok": cert_ok,
            "positive_count_ll_anomaly": anom,
            "optimizer_success": bool(last_res.success) if last_res is not None else False,
            "optimizer_nit": int(total_nit),
            "optimizer_message": str(last_res.message) if last_res is not None else "no_res",
            "al_outer_iters": int(outer_iters),
            "al_lam": [float(v) for v in al_lam_used],
            "al_rho": float(al_rho_used),
            "al_max_violation": float(mcf["max_violation"]),
            "n_r_infeasible_at_init": int(n_r_inf_init),
            "n_r_infeasible_final": int(mmf["r_infeasible_count"]),
            "max_K_jj": float(mmf["max_K_jj"]),
            "max_rse_50k": mmf["max_rse_50k"],
            "max_log10_rse_50k": float(mmf["max_log10_rse_50k"]),
            "g0_scaled_norm": float(g0_norm),
            "projected_grad_inf": float(pg),
            "log_marg_lik_final": ll,
            "ll_lap1_at_final": float(evf["ll_lap1"]),
            "c2_at_final": float(evf["c2"]),
            "penalty_g5_final": float(evf["penalty"]),
            "penalty_mceg_final": float(mcf["pen_unscaled"]),
            "penalty_final": float(evf["penalty"]) + float(mcf["pen_unscaled"]),
            "obj_unscaled_final": float(out_f["obj_unscaled"]),
            "obj_scaled_al_final": float(out_f["obj_scaled_al"]),
            "eff_rank_pr": float(eff_rank),
            "s_abs_sorted": svs,
            "mode_cert": evf["mode_cert"],
            "runtime_seconds": float(rt),
            "raw_final": [float(v) for v in xf],
            "params": {
                "d": int(d),
                "K": 0,
                "family": "nb",
                "A": p["A"].tolist(),
                "Q": p["Q"].tolist(),
                "V0": p["V0"].tolist(),
                "C": p["C"].tolist(),
                "b": p["b"].tolist(),
                "r": p["r"].tolist(),
                "s": p["s"].tolist(),
                "u": p["u"].tolist(),
                "k": p["k"].tolist(),
            },
        }
    except Exception as exc:
        return {
            "ok": False, "cert_ok": False, "positive_count_ll_anomaly": False,
            "optimizer_success": False, "optimizer_nit": int(total_nit),
            "optimizer_message": f"final_eval_failed:{exc}",
            "al_outer_iters": int(outer_iters),
            "al_lam": [float(v) for v in al_lam_used],
            "al_rho": float(al_rho_used),
            "al_max_violation": math.inf,
            "n_r_infeasible_at_init": int(n_r_inf_init),
            "n_r_infeasible_final": -1,
            "g0_scaled_norm": float(g0_norm),
            "projected_grad_inf": math.inf,
            "log_marg_lik_final": None,
            "runtime_seconds": float(rt),
        }


# ---------------------------------------------------------------------------
# Independent PyTorch float64 dense autograd verifier for full MCEG objective
# ---------------------------------------------------------------------------

def _torch_log_expm1_pos(w: torch.Tensor) -> torch.Tensor:
    wc_hi = torch.clamp(w, min=1.0e-300, max=700.0)
    b_hi = wc_hi + torch.log1p(-torch.exp(-wc_hi))
    wc_lo = torch.clamp(w, min=1.0e-300, max=30.0)
    b_lo = torch.log(torch.clamp(torch.expm1(wc_lo), min=1.0e-300))
    return torch.where(w > 30.0, b_hi, b_lo)


def torch_mceg_add_grad_nd(
    d: int,
    M: int,
    raw: np.ndarray,
    dt: float,
    arm: str,
    budget: dict[str, Any],
    al_lam: np.ndarray | None,
    al_rho: float,
    scale: float,
) -> np.ndarray:
    """Exact PyTorch float64 gradient of REG_G5_BASE/scale + MCEG_soft/scale + AL."""
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    s_dyn = E1C.R4.RHO_MAX * torch.tanh(xt[:d])
    pos = d + d * (d - 1) // 2
    C = xt[pos:pos + M * d].reshape(M, d); pos += M * d
    b = xt[pos:pos + M]; pos += M
    log_r = xt[pos:pos + M]

    # REG_G5_BASE (unscaled)
    reg = CM.REG_G5_BASE
    pen = 0.5 * reg["lam_C"] * torch.sum(C * C)
    pen = pen + 0.5 * reg["lam_s"] * torch.sum((s_dyn * s_dyn) / torch.clamp(1.0 - s_dyn * s_dyn, min=1.0e-15))
    lr_bar = torch.mean(log_r)
    pen = pen + 0.5 * reg["lam_r"] * torch.sum((log_r - lr_bar) ** 2)
    pen = pen + 0.5 * reg["lam_r0"] * ((lr_bar - E1C.R4.LOG_R_PRIOR_MEAN) ** 2)

    K_mat = C @ C.T
    K_diag = torch.diagonal(K_mat)
    log_mu = math.log(float(dt)) + b + 0.5 * K_diag
    s_nb = torch.logaddexp(torch.zeros_like(log_r), -log_r)
    q = _torch_log_expm1_pos(s_nb + K_diag)
    log_V = torch.logaddexp(log_mu, 2.0 * log_mu + q)

    lam_V = CM.LAM_V_M3 if arm == "M3_Var_Soft" else (CM.LAM_V_M5 if arm == "M5_MultiObj" else 0.0)
    if lam_V > 0.0:
        lvf = torch.tensor(budget["log_V_fit"], dtype=torch.float64)
        pen = pen + 0.5 * lam_V * torch.sum((log_V - lvf) ** 2)
    if arm == "M5_MultiObj":
        ftc = torch.tensor(budget["ft_cov"], dtype=torch.float64)
        mu = torch.exp(log_mu)
        Sig = torch.outer(mu, mu) * torch.expm1(K_mat)
        diff = Sig - ftc
        diff_off = diff - torch.diag(torch.diagonal(diff))
        pen = pen + (0.5 * CM.LAM_OFF_M5 / float(budget["ft_cov_frob_sq"])) * torch.sum(diff_off * diff_off)

    obj = pen / float(scale)
    if arm in ("M1_K_Hard", "M2_Fano_Hard", "M4_MeanFano_Hard", "M5_MultiObj"):
        lfm1 = torch.tensor(budget["log_fmax_m1"], dtype=torch.float64)
        if arm == "M1_K_Hard":
            c_vals = K_diag - CM.K_FIXED
        elif arm in ("M2_Fano_Hard", "M5_MultiObj"):
            c_vals = K_diag + s_nb - torch.logaddexp(torch.zeros_like(log_mu), lfm1 - log_mu)
        else:
            g_f = K_diag + s_nb - torch.logaddexp(torch.zeros_like(log_mu), lfm1 - log_mu)
            lhi = torch.tensor(budget["log_mu_hi"], dtype=torch.float64)
            llo = torch.tensor(budget["log_mu_lo"], dtype=torch.float64)
            c_vals = torch.cat([g_f, log_mu - lhi, llo - log_mu])
        lt = torch.zeros_like(c_vals) if al_lam is None else torch.tensor(al_lam, dtype=torch.float64)
        pos_al = torch.clamp(lt + float(al_rho) * c_vals, min=0.0)
        obj = obj + (0.5 / float(al_rho)) * torch.sum(pos_al * pos_al - lt * lt)
    g = torch.autograd.grad(obj, xt)[0]
    return g.detach().numpy()


def torch_dense_mceg_grad_nd(
    Y: np.ndarray,
    d: int,
    raw: np.ndarray,
    dt: float,
    z_mode: np.ndarray,
    arm: str,
    budget: dict[str, Any],
    al_lam: np.ndarray | None,
    al_rho: float,
) -> np.ndarray:
    T, M = Y.shape
    scale = float(T * M)
    g_nll = E4.torch_dense_lap2_grad_nd(Y, d, raw, "nb", dt, z_mode, order=2)
    g_add = torch_mceg_add_grad_nd(d, M, raw, dt, arm, budget, al_lam, al_rho, scale)
    return g_nll / scale + g_add


# ---------------------------------------------------------------------------
# MCEG_ORACLE_ENGINE: GL(4) gauge invariance, M1-M5 FD/AD, r=0.05 infeas grad
# ---------------------------------------------------------------------------

def run_mceg_oracle_engine(ext_man: dict[str, Any]) -> dict[str, Any]:
    pd = E1C.load_ext_mouse_panel_M("CSH_ZAD_029", 8, ext_man)
    Y_full = pd["Y_fit_T110"]
    budget = CM.compute_training_moment_budget(Y_full, "ext6", "CSH_ZAD_029", 8)
    Ys = Y_full[:16]
    M = 8

    # 1. GL(4) gauge invariance check on all moment metrics & M1-M5 constraint/penalty values
    rng_g = np.random.default_rng(CM.mceg1_seed("oracle_gl4"))
    d_g = 4
    R_o, _ = np.linalg.qr(rng_g.standard_normal((d_g, d_g)))
    A0 = 0.72 * R_o
    Q0 = np.eye(d_g) - A0 @ A0.T
    Q0 = 0.5 * (Q0 + Q0.T)
    C0 = rng_g.standard_normal((M, d_g)) * 0.45
    b0 = rng_g.uniform(-0.3, 0.5, size=M)
    r0 = np.geomspace(0.4, 20.0, M)
    # Non-orthogonal invertible matrix T_gl in GL(4)
    T_gl = np.eye(d_g) + 0.35 * rng_g.standard_normal((d_g, d_g))
    T_inv = np.linalg.inv(T_gl)
    A1 = T_gl @ A0 @ T_inv
    Q1 = T_gl @ Q0 @ T_gl.T
    C1 = C0 @ T_inv
    mm0 = moment_metrics_general_gauge(A0, Q0, C0, b0, r0, CM.DT_250MS, P_inf=None, budget=budget)
    mm1 = moment_metrics_general_gauge(A1, Q1, C1, b0, r0, CM.DT_250MS, P_inf=None, budget=budget)
    gauge_errs = {
        "K_mat": float(np.max(np.abs(mm0["K_mat"] - mm1["K_mat"]))),
        "log_mu": float(np.max(np.abs(mm0["log_mu"] - mm1["log_mu"]))),
        "log_V": float(np.max(np.abs(mm0["log_V"] - mm1["log_V"]))),
        "log_fano": float(np.max(np.abs(mm0["log_fano"] - mm1["log_fano"]))),
        "g_fano": float(np.max(np.abs(mm0["g_fano"] - mm1["g_fano"]))),
        "g_K": float(np.max(np.abs(mm0["g_K"] - mm1["g_K"]))),
        "g_mu_hi": float(np.max(np.abs(mm0["g_mu_hi"] - mm1["g_mu_hi"]))),
        "g_mu_lo": float(np.max(np.abs(mm0["g_mu_lo"] - mm1["g_mu_lo"]))),
        "log_rse_50k": float(np.max(np.abs(mm0["log_rse_50k"] - mm1["log_rse_50k"]))),
    }
    gauge_max_err = max(gauge_errs.values())
    gauge_ok = bool(gauge_max_err <= CM.ORACLE_GAUGE_TOL)

    # 2. M1-M5 analytical gradient vs central FD (<= 1e-7) and dense PyTorch AD (<= 1e-10)
    d_o = 2
    mod = E4.ModelNDLap2Grad(Ys, d_o, "nb", CM.DT_250MS)
    rng_a = np.random.default_rng(CM.mceg1_seed("oracle_arms"))
    u = rng_a.uniform(-0.4, 0.4, size=d_o)
    kv = rng_a.uniform(-0.3, 0.3, size=1)
    # Intentionally large loading on j=3 so constraints & penalties are strictly active
    C = rng_a.standard_normal((M, d_o)) * 0.4
    C[3] = np.array([1.25, -1.10])  # K_33 ~ 2.77 > K_FIXED=2.0 and violates fano
    b = np.log(np.maximum(budget["mu_fit"] / CM.DT_250MS, 0.1)) - 0.25 * np.sum(C * C, axis=1)
    b[0] += 0.9  # activate g_mu_hi
    b[1] -= 0.9  # activate g_mu_lo
    lr = np.array([math.log(v) for v in np.geomspace(0.4, 1.0e4, M)])
    raw_o = np.concatenate([u, kv, C.reshape(-1), b, lr])

    arm_checks: dict[str, Any] = {}
    arms_ok = True
    h_fd = 1.0e-6
    for arm in CM.ARMS:
        n_c = _n_constraints(arm, M)
        al_lam = np.linspace(0.1, 0.8, n_c) if n_c > 0 else None
        al_rho = 25.0
        ev = eval_mceg_obj_grad(mod, raw_o, arm, budget, al_lam=al_lam, al_rho=al_rho, warm=False)
        gt = torch_dense_mceg_grad_nd(Ys, d_o, raw_o, CM.DT_250MS, ev["ev"]["z_mode"], arm, budget, al_lam, al_rho)
        err_torch = E4._rel_err(ev["grad_scaled_al"], gt)
        g_fd = np.zeros_like(raw_o)
        for i in range(raw_o.size):
            xp = raw_o.copy(); xp[i] += h_fd
            xm = raw_o.copy(); xm[i] -= h_fd
            fp = eval_mceg_obj_grad(mod, xp, arm, budget, al_lam=al_lam, al_rho=al_rho, warm=False)["obj_scaled_al"]
            fm = eval_mceg_obj_grad(mod, xm, arm, budget, al_lam=al_lam, al_rho=al_rho, warm=False)["obj_scaled_al"]
            g_fd[i] = (fp - fm) / (2.0 * h_fd)
        err_fd = E4._rel_err(ev["grad_scaled_al"], g_fd)
        ok_i = bool(err_torch <= CM.ORACLE_TORCH_REL_TOL and err_fd <= CM.ORACLE_MCEG_FD_TOL)
        arms_ok = arms_ok and ok_i
        arm_checks[arm] = {
            "n_constraints": int(n_c),
            "max_violation_at_probe": float(ev["mc"]["max_violation"]),
            "rel_err_vs_torch": float(err_torch),
            "rel_err_vs_fd": float(err_fd),
            "ok": ok_i,
        }

    # 3. Explicit infeasible-r gradient direction check (r=0.05 on CSH_ZAD_029 M8)
    C_zero = np.zeros((M, d_o), dtype=np.float64)
    b_fit = np.log(np.maximum(budget["mu_fit"] / CM.DT_250MS, 1.0e-3))
    lr_inf = np.full(M, math.log(0.05), dtype=np.float64)
    mc_inf = eval_mceg_constraints_and_pen(
        "M2_Fano_Hard", C_zero, b_fit, lr_inf, CM.DT_250MS, budget,
        al_lam=np.zeros(M, dtype=np.float64), al_rho=CM.AL_RHO_INIT,
    )
    inf_ok = bool(
        mc_inf["r_infeasible_count"] > 0
        and np.all(mc_inf["c_vals"] > 0.0)
        and np.all(mc_inf["g_al_lr"] < 0.0)
    )

    return {
        "all_ok": bool(gauge_ok and arms_ok and inf_ok),
        "gl4_gauge_invariance": {"max_abs_err": gauge_max_err, "by_metric": gauge_errs, "ok": gauge_ok},
        "arm_grad_checks": arm_checks,
        "arms_grad_ok": arms_ok,
        "infeasible_r_005_check": {
            "r_infeasible_count": int(mc_inf["r_infeasible_count"]),
            "min_g_fano": float(np.min(mc_inf["c_vals"])),
            "max_dAL_dlogr": float(np.max(mc_inf["g_al_lr"])),
            "min_dAL_dlogr": float(np.min(mc_inf["g_al_lr"])),
            "ok": inf_ok,
        },
    }
