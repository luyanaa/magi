"""MAGI v2 (D8.7b): Weighted Riccati Trace & Cost-Aware Sensor Selection.

For task design use ``select_task_riccati_greedy``: evaluate weighted filtered
covariance along a fixed, possibly intermittent, timeline. The original
terminal-score and DARE selector is retained for the D8.7b pilot.

Key features:
  * ``finite_horizon_posterior_cov``: Information-form Kalman covariance recursion
    on finite horizons, including unit-root slow modes (not monotone in time).
  * ``steady_state_riccati_cov``: Information-form DARE with explicit convergence
    detection on slow modes and finite-horizon fallback in the pilot selector.
  * ``select_channels_riccati_greedy``: Vectorized Sherman-Morrison marginal trace
    scoring scaling cleanly to C = 71,721 whole-brain zebrafish neurons in O(C m^2).
"""
from __future__ import annotations

import time
from typing import Any, Optional
import numpy as np

from .belief_state import MAGIDDigitalTwin
from .population_covariance import _sym_spd


def _spd_inv(mat: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    m = _sym_spd(mat, min_eig=reg)
    return np.linalg.solve(m, np.eye(m.shape[0], dtype=np.float64))


def finite_horizon_posterior_cov(
    F: np.ndarray,
    Q: np.ndarray,
    H_S: np.ndarray,
    R_S_diag: np.ndarray,
    P0: Optional[np.ndarray] = None,
    horizon: int = 12,
    reg_min_eig: float = 1e-8,
) -> np.ndarray:
    """Compute filtered posterior covariance P_{T|T} via information-form recursion."""
    F_arr = np.asarray(F, dtype=np.float64)
    Q_arr = _sym_spd(np.asarray(Q, dtype=np.float64), min_eig=reg_min_eig)
    m = int(F_arr.shape[0])
    P = _sym_spd(Q_arr if P0 is None else np.asarray(P0, dtype=np.float64), min_eig=reg_min_eig)

    H_arr = np.asarray(H_S, dtype=np.float64)
    if H_arr.size > 0:
        r_inv = 1.0 / np.maximum(np.asarray(R_S_diag, dtype=np.float64), 1e-8)
        J_obs = (H_arr.T * r_inv[None, :]) @ H_arr
        J_obs = 0.5 * (J_obs + J_obs.T)
    else:
        J_obs = np.zeros((m, m), dtype=np.float64)

    for _ in range(max(int(horizon), 1)):
        P_prior = _sym_spd(F_arr @ P @ F_arr.T + Q_arr, min_eig=reg_min_eig)
        if H_arr.size > 0:
            Info = _spd_inv(P_prior, reg=reg_min_eig) + J_obs
            P = _spd_inv(Info, reg=reg_min_eig)
        else:
            P = P_prior
    return _sym_spd(P, min_eig=reg_min_eig)


def steady_state_riccati_cov(
    F: np.ndarray,
    Q: np.ndarray,
    H_S: np.ndarray,
    R_S_diag: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-7,
    reg_min_eig: float = 1e-8,
) -> tuple[np.ndarray, bool, int]:
    """Iterate information-form DARE from P0 = Q; detects slow/unit-root non-convergence."""
    F_arr = np.asarray(F, dtype=np.float64)
    Q_arr = _sym_spd(np.asarray(Q, dtype=np.float64), min_eig=reg_min_eig)
    m = int(F_arr.shape[0])
    P = Q_arr.copy()

    H_arr = np.asarray(H_S, dtype=np.float64)
    if H_arr.size > 0:
        r_inv = 1.0 / np.maximum(np.asarray(R_S_diag, dtype=np.float64), 1e-8)
        J_obs = (H_arr.T * r_inv[None, :]) @ H_arr
        J_obs = 0.5 * (J_obs + J_obs.T)
    else:
        J_obs = np.zeros((m, m), dtype=np.float64)

    converged = False
    n_iters = 0
    for it in range(1, max(int(max_iter), 1) + 1):
        n_iters = it
        P_prior = _sym_spd(F_arr @ P @ F_arr.T + Q_arr, min_eig=reg_min_eig)
        if H_arr.size > 0:
            Info = _spd_inv(P_prior, reg=reg_min_eig) + J_obs
            P_next = _spd_inv(Info, reg=reg_min_eig)
        else:
            P_next = P_prior
        denom = max(float(np.linalg.norm(P_next, ord="fro")), 1e-12)
        rel = float(np.linalg.norm(P_next - P, ord="fro")) / denom
        P = P_next
        if not np.isfinite(P).all() or float(np.trace(P)) > 1e10:
            return P, False, n_iters
        if rel < float(tol):
            converged = True
            break
    return _sym_spd(P, min_eig=reg_min_eig), converged, n_iters


def extract_twin_riccati_matrices(
    twin: MAGIDDigitalTwin,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (F_macro, Q_macro, H_all, r_diag, W_macro_x) from a MAGIDDigitalTwin."""
    F = np.asarray(twin.F_macro, dtype=np.float64)
    Q = _sym_spd(np.asarray(twin.Q_macro, dtype=np.float64), min_eig=1e-7)
    H_all = np.asarray(twin._r_map_m0[-1] + twin._r_map_m1[-1] @ F, dtype=np.float64)
    r_diag = np.maximum(
        np.asarray(twin.eps_var_tot + twin.nu_var + twin.d_zeta ** 2, dtype=np.float64),
        1e-5,
    )
    m = int(F.shape[0])
    d = int(twin.d)
    W = np.zeros((m, m), dtype=np.float64)
    W[:d, :d] = np.eye(d, dtype=np.float64)
    return F, Q, H_all, r_diag, W


def select_channels_riccati_greedy(
    F: np.ndarray,
    Q: np.ndarray,
    H_all: np.ndarray,
    r_diag: np.ndarray,
    n_select: int,
    *,
    W: Optional[np.ndarray] = None,
    cost_vec: Optional[np.ndarray] = None,
    lam_cost: float = 0.0,
    horizon: int = 12,
    mode: str = "finite_horizon",
    use_fast_sherman_morrison: bool = False,
    refresh_every: int = 1,
    steady_max_iter: int = 80,
) -> tuple[np.ndarray, dict[str, Any]]:
    """D8.7b pilot: greedy single-update gains with periodic Riccati refreshes.

    Parameters
    ----------
    mode : {'finite_horizon', 'steady_state'}
        'finite_horizon' evaluates P_{horizon|horizon}(S), stable even for rho(F) >= 1.
        'steady_state' evaluates DARE and falls back to finite_horizon when DARE stalls.
    use_fast_sherman_morrison : bool
        When True, computes initial open-loop prior P and maintains pure rank-1
        Sherman-Morrison downdates across greedy iterations (scales to C=71,721 in ms).
        When False, periodically refreshes P from dynamic Riccati recursion using accumulated J_obs.
    """
    t0 = time.perf_counter()
    F_arr = np.asarray(F, dtype=np.float64)
    Q_arr = _sym_spd(np.asarray(Q, dtype=np.float64), min_eig=1e-7)
    H_mat = np.asarray(H_all, dtype=np.float64)
    r_arr = np.maximum(np.asarray(r_diag, dtype=np.float64), 1e-8)
    C, m = H_mat.shape
    k = max(min(int(n_select), C), 1)
    W_mat = np.eye(m, dtype=np.float64) if W is None else np.asarray(W, dtype=np.float64)
    W_mat = 0.5 * (W_mat + W_mat.T)
    costs = np.ones(C, dtype=np.float64) if cost_vec is None else np.asarray(cost_vec, dtype=np.float64)
    lam_c = float(lam_cost)

    mask = np.zeros(C, dtype=bool)
    if k >= C:
        mask[:] = True
        empty_H = np.empty((0, m), dtype=np.float64)
        if mode == "steady_state":
            P_f, conv, _ = steady_state_riccati_cov(F_arr, Q_arr, H_mat, r_arr, max_iter=steady_max_iter)
            if not conv:
                P_f = finite_horizon_posterior_cov(F_arr, Q_arr, H_mat, r_arr, horizon=horizon)
        else:
            conv = True
            P_f = finite_horizon_posterior_cov(F_arr, Q_arr, H_mat, r_arr, horizon=horizon)
        return mask, {
            "mode": mode,
            "dare_converged": bool(conv),
            "n_selected": C,
            "final_weighted_trace": float(np.trace(W_mat @ P_f)),
            "total_cost": float(np.sum(costs)),
            "elapsed_s": float(time.perf_counter() - t0),
        }

    # Initial open-loop posterior covariance (capped on unstable systems via finite horizon)
    empty_H = np.empty((0, m), dtype=np.float64)
    empty_r = np.empty(0, dtype=np.float64)
    if mode == "steady_state" and not use_fast_sherman_morrison:
        P_cur, conv_init, _ = steady_state_riccati_cov(F_arr, Q_arr, empty_H, empty_r, max_iter=steady_max_iter)
        if not conv_init:
            P_cur = finite_horizon_posterior_cov(F_arr, Q_arr, empty_H, empty_r, horizon=horizon)
    else:
        conv_init = True
        P_cur = finite_horizon_posterior_cov(F_arr, Q_arr, empty_H, empty_r, horizon=min(max(int(horizon), 1), 6))

    selected_idx: list[int] = []
    dare_converged_all = bool(conv_init)
    ref_step = max(int(refresh_every), 1)

    for step in range(k):
        PH = H_mat @ P_cur                       # (C, m)
        den = r_arr + np.sum(PH * H_mat, axis=1) # (C,) = r_i + h_i^T P h_i
        WPH = PH @ W_mat                         # (C, m)
        num = np.sum(WPH * PH, axis=1)           # (C,) = (P h_i)^T W (P h_i)
        gains = (num / np.maximum(den, 1e-12)) - lam_c * costs
        gains[mask] = float("-inf")
        best_i = int(np.argmax(gains))

        # When cost penalty makes every marginal gain <= 0 (after picking >=1 channel), stop if lam > 0 and desirable?
        # Keep exact cardinality <= k: only stop early if caller wants budgeted subset? Here always pick best positive
        # unless lam_c > 0 strictly dominates trace reduction (i.e., best marginal net gain < 0 and >=1 already selected).
        if lam_c > 0.0 and len(selected_idx) >= 1 and float(gains[best_i]) <= 0.0:
            break

        mask[best_i] = True
        selected_idx.append(best_i)

        if step + 1 >= k:
            break

        if use_fast_sherman_morrison or ((step + 1) % ref_step != 0):
            ph_b = PH[best_i]
            P_cur = _sym_spd(P_cur - np.outer(ph_b, ph_b) / max(float(den[best_i]), 1e-12), min_eig=1e-9)
        else:
            H_sub = H_mat[selected_idx]
            r_sub = r_arr[selected_idx]
            if mode == "steady_state":
                P_s, conv_s, _ = steady_state_riccati_cov(F_arr, Q_arr, H_sub, r_sub, max_iter=steady_max_iter)
                dare_converged_all = dare_converged_all and bool(conv_s)
                P_cur = P_s if conv_s else finite_horizon_posterior_cov(F_arr, Q_arr, H_sub, r_sub, horizon=horizon)
            else:
                P_cur = finite_horizon_posterior_cov(F_arr, Q_arr, H_sub, r_sub, horizon=horizon)

    H_fin = H_mat[selected_idx]
    r_fin = r_arr[selected_idx]
    if mode == "steady_state" and not use_fast_sherman_morrison:
        P_fin, conv_f, _ = steady_state_riccati_cov(F_arr, Q_arr, H_fin, r_fin, max_iter=steady_max_iter)
        dare_converged_all = dare_converged_all and bool(conv_f)
        if not conv_f:
            P_fin = finite_horizon_posterior_cov(F_arr, Q_arr, H_fin, r_fin, horizon=horizon)
    else:
        P_fin = P_cur if use_fast_sherman_morrison else finite_horizon_posterior_cov(F_arr, Q_arr, H_fin, r_fin, horizon=horizon)

    return mask, {
        "mode": mode,
        "dare_converged": bool(dare_converged_all),
        "n_selected": int(np.sum(mask)),
        "final_weighted_trace": float(np.trace(W_mat @ P_fin)),
        "total_cost": float(np.sum(costs[mask])),
        "elapsed_s": float(time.perf_counter() - t0),
    }


def select_task_riccati_greedy(
    F: np.ndarray,
    Q: np.ndarray,
    H: np.ndarray,
    r_diag: np.ndarray,
    budget: int,
    *,
    step_weights: np.ndarray,
    P0: np.ndarray,
    W: np.ndarray | None = None,
    available: np.ndarray | None = None,
    cost: np.ndarray | None = None,
    lam: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Greedily minimize sum_t w[t] tr(W P[t|t]) + lam * cost(S).

    Each marginal gain uses the entire task's covariance recursion from the
    same positive-definite P0, not a one-step rank-one surrogate. F and Q may
    vary per step; available[t, i] describes the observation schedule known
    at design time. Q is PSD and R = diag(r_diag) is strictly positive. Only
    latent-sized matrices are inverted. This is a small/medium candidate-set
    reference, not an exact combinatorial optimum or the 71k screening path.
    """
    H = np.asarray(H, dtype=np.float64)
    C, d = H.shape
    weights = np.asarray(step_weights, dtype=np.float64)
    if weights.ndim != 1 or not np.all(np.isfinite(weights) & (weights >= 0)) or not np.any(weights > 0):
        raise ValueError("step_weights must be a nonempty, nonnegative timeline with positive mass")
    r = np.asarray(r_diag, dtype=np.float64)
    if r.shape != (C,) or not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("one finite positive noise variance per channel is required")
    if not 0 <= budget <= C:
        raise ValueError("budget must be between zero and the number of channels")
    costs = np.ones(C) if cost is None else np.asarray(cost, dtype=np.float64)
    if costs.shape != (C,) or not np.all(np.isfinite(costs) & (costs >= 0)) or not np.isfinite(lam) or lam < 0:
        raise ValueError("cost and lam must be finite and nonnegative")
    T = weights.size
    Fs = np.broadcast_to(np.asarray(F, dtype=np.float64), (T, d, d))
    Qs = np.broadcast_to(np.asarray(Q, dtype=np.float64), (T, d, d))
    timeline = np.ones((T, C), dtype=bool) if available is None else np.asarray(available, dtype=bool)
    if timeline.shape != (T, C):
        raise ValueError("available must have shape (steps, channels)")
    identity = np.eye(d)
    W = identity if W is None else np.asarray(W, dtype=np.float64)
    initial = np.asarray(P0, dtype=np.float64)
    if initial.shape != (d, d) or W.shape != (d, d):
        raise ValueError("P0 and W must be state-sized square matrices")
    whitened = H / np.sqrt(r[:, None])
    info = np.zeros((T, d, d))

    def risk(row: np.ndarray | None = None, seen: np.ndarray | None = None) -> float:
        P = initial
        total = 0.0
        for t in range(T):
            P = Fs[t] @ P @ Fs[t].T + Qs[t]
            # The positive-definite prior is factored, not inverted.
            L = np.linalg.cholesky(0.5 * (P + P.T))
            J = identity + L.T @ info[t] @ L
            if seen is not None and seen[t]:
                a = L.T @ row
                J += np.outer(a, a)
            P = L @ np.linalg.solve(J, L.T)
            total += weights[t] * np.sum(W * P)
        return float(total)

    selected = np.zeros(C, dtype=bool)
    current = risk()
    for _ in range(budget):
        best, best_gain, best_risk = -1, 0.0, current
        for i in np.flatnonzero(~selected):
            candidate = risk(whitened[i], timeline[:, i])
            gain = current - candidate - lam * costs[i]
            if gain > best_gain:
                best, best_gain, best_risk = i, gain, candidate
        if best < 0:
            break
        selected[best] = True
        info[timeline[:, best]] += np.outer(whitened[best], whitened[best])
        current = best_risk
    total_cost = float(costs[selected].sum())
    return selected, {"task_risk": current, "total_cost": total_cost,
                      "objective": current + lam * total_cost}
