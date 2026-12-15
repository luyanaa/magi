"""Wave-4 Z-P0-C5 model: stable active sensing on the frozen C2 B1 backbone (zero-refit).

All arms evaluate the frozen serialized parameter store (``z_p0_c2_param_store_v1``)
through the frozen C2 stage-b metric machinery:

* A0: frozen std_riccati ``task_order`` replay on k_grid = [16, 24, 32, 38].
* A1: frozen policy bank {std_riccati, joint_est_sync, rotating_static} with
  prefix validation (k=24 one-step predictive MSE on obs_anc_spon[20:60)) and
  conservative fallback to std_riccati when relative improvement < 0.005.
* A2: joint_est_sync order recomputed with the frozen C2 greedy machinery.
* B0/B1/B2: T-Utilize continuous observation weighting on the full 38 channels,
  ``R_eff = diag(diag(r_a3) / w)``; B0 w=1, B1 w=1/(1+omega/omega_med),
  B2 w=1/(1+omega/omega_med)^2.  The frozen store's 38-channel median of
  ``om_diag_pos`` is 0 on every fish/slice (>=20 channels have zero clipped
  mismatch excess); the literal ratio would be 0/0 or +inf.  To uphold the
  no-nonfinite invariant, when the 38-channel median is zero we fall back to the
  median of the positive ``om_diag_pos`` entries (1.0 if all are zero).  The
  literal 38-channel median is preserved in the archive metadata.
* C1: bootstrap-consensus order from B=50 perturbed greedy mis_full_lam1 reruns
  (shared perturbation stream, seed [20261401, f_idx, slice_idx]).
* C2: consensus vs std_riccati through the same prefix validation / fallback.

All policy weights, orders and selection frequencies are derived solely from the
store arrays, the [0, 60) prefix observation window, and frozen CRN seeds.  The
evaluation uses the exact C2 ``_evaluate_schedule_metrics``, ``run_scheduled_kalman``,
``greedy_mismatch_nested_order`` and ``greedy_joint_est_sync_order`` machinery.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import z_param_store as zstore
from . import z_pool_scaling_model as zps
from .z_p0_c2_mismatch_selection_model import (
    _evaluate_schedule_metrics,
    greedy_joint_est_sync_order,
    greedy_mismatch_nested_order,
    run_scheduled_kalman,
    store_to_bundle,
)

SLICE_KEYS = ("primary_b180_m16", "sensitivity_b120_m16")
BACKBONE = "B1_a3_prefix_diag_r"
ARM_ORDER = ("C5-A0", "C5-A1", "C5-A2", "C5-B0", "C5-B1", "C5-B2", "C5-C1", "C5-C2")

STABILITY_DESIGN_NOTE = (
    "Per prereg section 3, stability is reported only for recomputable policies: "
    "stab_jaccard is the mean pairwise @k=24 Jaccard over all C(50,2)=1225 "
    "bootstrap order pairs of the single-shot greedy mis_full_lam1 rerun. "
    "Consensus construction stability is leave-one-out bootstrap: for each b, "
    "consensus built from the other 49 bootstrap orders vs the full-50 consensus, "
    "Jaccard@24, averaged over b. stab_firstdiff is the median first differing "
    "position of each bootstrap order vs the unperturbed single greedy rerun "
    "order_base (38 if identical). joint_est_sync does not consume omega, so its "
    "stability under the shared omega perturbation is mechanically 1 by "
    "construction; frozen std_riccati and static rotating orders are mechanical "
    "anchors. Per contract these were NOT computed."
)

WEIGHTING_DESIGN_NOTE = (
    "B arms use om_diag_pos from the frozen store and R_eff = diag(diag(r_a3)/w). "
    "The literal 38-channel median of om_diag_pos is 0.0 on all 44 fish/slice "
    "records (at least 20 of 38 channels have zero clipped mismatch excess), so "
    "the literal ratio om_j/om_med is 0/0 for zero channels and +inf for positive "
    "channels. For finite weights (invariant: zero nonfinite values), when the "
    "38-channel median is zero we use the median of positive om_diag_pos entries "
    "as om_med (and 1.0 if all entries are zero). The literal 38-channel median "
    "is recorded as om_med_literal_38ch and om_med_source."
)


# ---------------------------------------------------------------------------
# 0. Finite / recursive comparison helpers
# ---------------------------------------------------------------------------


def assert_all_finite(obj: Any, path: str = "root") -> None:
    """Recursively assert that every numeric leaf is finite (JSON-safe)."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert_all_finite(value, f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            assert_all_finite(value, f"{path}[{idx}]")
        return
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("f", "c") and not bool(np.all(np.isfinite(obj))):
            raise ValueError(f"Non-finite array at {path}")
        return
    if isinstance(obj, (bool, np.bool_, str, type(None))):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite value at {path}: {obj!r}")
        return
    raise TypeError(f"Unsupported value type at {path}: {type(obj).__name__}")


def recursive_compare(
    a: Any,
    b: Any,
    path: str = "root",
    skip_keys: tuple[str, ...] = (),
) -> dict:
    """Recursively compare two result payloads (numpy-aware, exact on floats)."""
    max_abs_err = 0.0
    mismatches: list[dict] = []

    def _record(kind: str, p: str, x: Any, y: Any, err: float | None = None) -> None:
        nonlocal max_abs_err
        entry: dict[str, Any] = {"path": p, "kind": kind}
        if err is not None:
            max_abs_err = max(max_abs_err, float(err))
            entry["abs_err"] = float(err)
        if len(mismatches) < 50:
            entry["a"] = repr(x)[:200]
            entry["b"] = repr(y)[:200]
            mismatches.append(entry)

    def _rec(x: Any, y: Any, p: str) -> None:
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                _record("keys", p, sorted(x), sorted(y))
            for key in sorted(set(x) & set(y)):
                if key in skip_keys:
                    continue
                _rec(x[key], y[key], f"{p}.{key}")
            return
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            xa, ya = np.asarray(x), np.asarray(y)
            if xa.shape != ya.shape or xa.dtype != ya.dtype:
                _record("array_meta", p, f"{xa.shape}/{xa.dtype}", f"{ya.shape}/{ya.dtype}")
                return
            if xa.dtype.kind in ("f", "c"):
                if xa.size:
                    diff = np.abs(xa.astype(np.float64) - ya.astype(np.float64))
                    err = float(np.max(diff)) if np.all(np.isfinite(diff)) else float("nan")
                    if not bool(np.array_equal(xa, ya)):
                        _record("array_values", p, xa, ya, err)
                return
            if not bool(np.array_equal(xa, ya)):
                _record("array_values", p, xa, ya)
            return
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                _record("length", p, len(x), len(y))
            for idx in range(min(len(x), len(y))):
                _rec(x[idx], y[idx], f"{p}[{idx}]")
            return
        if isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
            if bool(x) != bool(y):
                _record("bool", p, x, y)
            return
        if isinstance(x, (int, np.integer)) and isinstance(y, (int, np.integer)):
            if int(x) != int(y):
                _record("int", p, x, y, abs(float(int(x) - int(y))))
            return
        if isinstance(x, (int, float, np.integer, np.floating)) and isinstance(
            y, (int, float, np.integer, np.floating)
        ):
            xf, yf = float(x), float(y)
            if math.isnan(xf) or math.isnan(yf):
                if not (math.isnan(xf) and math.isnan(yf)):
                    _record("float_nan", p, x, y)
                return
            err = abs(xf - yf)
            if err != 0.0:
                _record("float", p, x, y, err)
            return
        if x != y:
            _record("value", p, x, y)

    _rec(a, b, path)
    return {
        "max_abs_err": float(max_abs_err),
        "n_mismatches": int(len(mismatches)),
        "mismatches": mismatches,
        "bit_exact": bool(max_abs_err == 0.0 and len(mismatches) == 0),
    }


# ---------------------------------------------------------------------------
# 1. Causal prefix-only derivation of orders / weights / validation
# ---------------------------------------------------------------------------


def _prefix_prediction_mse(
    obs_anc_spon: np.ndarray,
    sub_idx: list[int],
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    c0_cov: np.ndarray,
    validation_window: tuple[int, int],
) -> float:
    """One-step-ahead predictive observation MSE on the prefix validation window.

    Filter runs on obs_anc_spon[0:60) observing only ``sub_idx`` (constant
    schedule), initialised with zero mean and covariance ``c0_cov``.  For each
    t in [20, 60), the one-step predictive observation mean is
    ``C_sub @ (A @ m_{t-1})`` compared against obs_anc_spon[t, sub_idx].
    """
    stop = int(validation_window[1])
    win0 = int(validation_window[0])
    win1 = stop
    obs = np.asarray(obs_anc_spon[:stop], dtype=np.float64)
    sub = [int(j) for j in sub_idx]
    d = int(a_m.shape[0])
    sched = [sub] * int(obs.shape[0])
    f_out = run_scheduled_kalman(
        obs, a_m, q_m, c_all_anc, r_mat_full, sched,
        m_init=np.zeros(d, dtype=np.float64),
        p_init=np.asarray(c0_cov, dtype=np.float64).copy(),
    )
    m_hist = f_out["m"]
    m_prev = m_hist[win0 - 1 : win1 - 1]
    c_sub = c_all_anc[sub]
    pred = (m_prev @ a_m.T) @ c_sub.T
    truth = obs[win0:win1][:, sub]
    return float(np.mean(np.square(pred - truth)))


def _select_validation(
    candidate_names: list[str],
    mses: dict[str, float],
    delta_rel: float,
) -> dict:
    """Argmin prefix MSE with conservative relative-improvement fallback to std_riccati."""
    best_name = min(candidate_names, key=lambda nm: (float(mses[nm]), candidate_names.index(nm)))
    best_mse = float(mses[best_name])
    mse_std = float(mses["std_riccati"])
    if mse_std > 0.0:
        rel_imp = (mse_std - best_mse) / mse_std
    else:
        rel_imp = 0.0
    fallback = bool(rel_imp < float(delta_rel))
    chosen = "std_riccati" if fallback else best_name
    return {
        "mses": {nm: float(mses[nm]) for nm in candidate_names},
        "best_candidate": str(best_name),
        "best_mse": float(best_mse),
        "mse_std_riccati": float(mse_std),
        "rel_improvement": float(rel_imp),
        "fallback_delta_rel": float(delta_rel),
        "fallback_triggered": bool(fallback),
        "chosen": str(chosen),
    }


def derive_policy_inputs(
    fitted: dict,
    derived: dict,
    protocol: dict,
    f_idx: int,
    skey: str,
    obs_anc_spon_override: np.ndarray | None = None,
) -> dict:
    """Compute all causal (store + prefix) policy orders, weights and validation.

    This function is deliberately pure with respect to the observation window:
    only ``obs_anc_spon[:validation_stop]`` is ever read (via the override when
    supplied), never t >= 60.  All other inputs are frozen store arrays.
    """
    fs = fitted["fitted_slices"][skey]
    dv = derived[skey]
    bd = dv[BACKBONE]
    n_anc = int(fitted["n_anc"])
    c5 = protocol["c5"]
    sel = protocol["model"]["selection"]

    a_c2 = fs["a_c2"]
    q_c2_opt = fs["q_c2_opt"]
    c_all_anc = fs["c_all_anc"]
    r_full = fs["r_a3"]
    w_task = dv["w_task"]
    c0_cov = bd["c0_cov"]
    om_diag_pos = np.asarray(bd["om_diag_pos"], dtype=np.float64)
    om_psd = np.asarray(bd["om_psd"], dtype=np.float64)

    dare_max = int(sel["dare_max_iter"])
    dare_tol = float(sel["dare_tol"])
    alpha_js = float(c5.get("joint_est_sync_alpha", sel["joint_est_sync_alpha"]))
    val_win = (int(c5["validation_window_s"][0]), int(c5["validation_window_s"][1]))
    val_k = int(c5["validation_k"])
    k_pi = int(c5["consensus_pi_k"])
    delta_rel = float(c5["fallback_delta_rel"])
    B = int(c5["bootstrap_B"])

    task_order = [int(v) for v in fs["task_order"]]

    # rotating_static: frozen initial-phase static order, seed [20261301+1000, f_idx, 1, 24]
    rng_rot = np.random.default_rng(
        [int(c5["random_seed_0"]) + 1000, int(f_idx), 1, val_k]
    )
    first = rng_rot.choice(n_anc, size=val_k, replace=False)
    first_list = [int(v) for v in first]
    first_set = set(first_list)
    rotating_order = first_list + [j for j in range(n_anc) if j not in first_set]

    # joint_est_sync: recomputed deterministically via frozen C2 greedy machinery
    joint_order = [
        int(v)
        for v in greedy_joint_est_sync_order(
            a_c2, q_c2_opt, c_all_anc, r_full, w_task, c0_cov,
            alpha=alpha_js, dare_max_iter=dare_max, dare_tol=dare_tol,
        )
    ]

    # bootstrap consensus: B=50 perturbed mis_full_lam1 greedy reruns
    slice_idx = SLICE_KEYS.index(skey)
    rng_b = np.random.default_rng([int(c5["bootstrap_seed_base"]), int(f_idx), int(slice_idx)])
    u = rng_b.uniform(-0.01, 0.01, size=(B, n_anc))
    orders_b: list[list[int]] = []
    for b in range(B):
        om_pert = om_diag_pos * (1.0 + u[b])
        om_psd_b = om_psd.copy()
        np.fill_diagonal(om_psd_b, np.diag(om_psd) + (om_pert - om_diag_pos))
        res_b = greedy_mismatch_nested_order(
            a_c2, q_c2_opt, c_all_anc, r_full, w_task,
            omega_psd=om_psd_b, mode="mis_full", lambda_m=1.0, lambda_f=0.0,
            dare_max_iter=dare_max, dare_tol=dare_tol,
        )
        orders_b.append([int(v) for v in res_b["order"]])

    res_base = greedy_mismatch_nested_order(
        a_c2, q_c2_opt, c_all_anc, r_full, w_task,
        omega_psd=om_psd, mode="mis_full", lambda_m=1.0, lambda_f=0.0,
        dare_max_iter=dare_max, dare_tol=dare_tol,
    )
    order_base = [int(v) for v in res_base["order"]]

    counts = np.zeros(n_anc, dtype=np.int64)
    for ob in orders_b:
        for j in ob[:k_pi]:
            counts[int(j)] += 1
    pi = counts.astype(np.float64) / float(B)
    consensus_order = sorted(range(n_anc), key=lambda j: (-float(pi[j]), j))

    # Decision-layer stability (recomputable policies only; see design note)
    sets_k = [set(ob[:k_pi]) for ob in orders_b]
    pair_j = []
    for i in range(B):
        for j in range(i + 1, B):
            inter = len(sets_k[i] & sets_k[j])
            union = len(sets_k[i] | sets_k[j])
            pair_j.append(float(inter) / float(union) if union > 0 else 1.0)
    stab_jaccard = float(np.mean(pair_j)) if pair_j else 1.0

    cons_set = set(consensus_order[:k_pi])
    loo_j = []
    for b in range(B):
        cnt_loo = counts.copy()
        for j in orders_b[b][:k_pi]:
            cnt_loo[int(j)] -= 1
        order_loo = sorted(range(n_anc), key=lambda j: (-int(cnt_loo[j]), j))
        s_loo = set(order_loo[:k_pi])
        inter = len(s_loo & cons_set)
        union = len(s_loo | cons_set)
        loo_j.append(float(inter) / float(union) if union > 0 else 1.0)
    stab_consensus_loo = float(np.mean(loo_j)) if loo_j else 1.0

    firstdiff_values = []
    for ob in orders_b:
        fd = n_anc
        for pos in range(n_anc):
            if ob[pos] != order_base[pos]:
                fd = pos
                break
        firstdiff_values.append(int(fd))
    stab_firstdiff_median = float(np.median(firstdiff_values)) if firstdiff_values else float(n_anc)

    stability = {
        "k": int(k_pi),
        "n_bootstrap": int(B),
        "n_pairs": int(len(pair_j)),
        "stab_jaccard": float(stab_jaccard),
        "stab_jaccard_mis_full_lam1": float(stab_jaccard),
        "stab_jaccard_consensus_loo": float(stab_consensus_loo),
        "stab_firstdiff_median": float(stab_firstdiff_median),
        "stab_firstdiff_values": firstdiff_values,
        "not_computed": ["joint_est_sync", "std_riccati", "rotating_static"],
        "design_note": STABILITY_DESIGN_NOTE,
    }

    # T-Utilize continuous weights from causal prefix om_diag_pos
    om_med_literal = float(np.median(om_diag_pos))
    pos = om_diag_pos[om_diag_pos > 0.0]
    if om_med_literal > 0.0:
        om_med = om_med_literal
        om_med_source = "38_channel_median"
    elif pos.size > 0:
        om_med = float(np.median(pos))
        om_med_source = "positive_channel_median_fallback_zero_38ch_median"
    else:
        om_med = 1.0
        om_med_source = "unit_fallback_all_zero_om"
    ratio = om_diag_pos / om_med
    w_b0 = np.ones(n_anc, dtype=np.float64)
    w_b1 = 1.0 / (1.0 + ratio)
    w_b2 = 1.0 / (1.0 + ratio) ** 2

    weights = {
        "om_diag_pos": [float(x) for x in om_diag_pos],
        "om_med": float(om_med),
        "om_med_literal_38ch": float(om_med_literal),
        "om_med_source": str(om_med_source),
        "w_B0": [float(x) for x in w_b0],
        "w_B1": [float(x) for x in w_b1],
        "w_B2": [float(x) for x in w_b2],
        "weighting_note": WEIGHTING_DESIGN_NOTE,
    }
    k_eff = {
        "B0": float(np.sum(w_b0)),
        "B1": float(np.sum(w_b1)),
        "B2": float(np.sum(w_b2)),
    }

    # Prefix validation: only obs[:validation_stop] is ever touched.
    obs_source = fs["obs_anc_spon"] if obs_anc_spon_override is None else obs_anc_spon_override
    obs_prefix = np.asarray(obs_source[: int(val_win[1])], dtype=np.float64)
    candidate_orders = {
        "std_riccati": task_order,
        "joint_est_sync": joint_order,
        "rotating_static": rotating_order,
        "consensus": consensus_order,
    }
    mses: dict[str, float] = {}
    mse_cache: dict[tuple[int, ...], float] = {}
    for cand_name, order in candidate_orders.items():
        sub_key = tuple(int(v) for v in order[:val_k])
        if sub_key not in mse_cache:
            mse_cache[sub_key] = _prefix_prediction_mse(
                obs_prefix, list(sub_key), a_c2, q_c2_opt, c_all_anc,
                r_full, c0_cov, val_win,
            )
        mses[cand_name] = float(mse_cache[sub_key])

    val_a1 = _select_validation(
        ["std_riccati", "joint_est_sync", "rotating_static"], mses, delta_rel
    )
    val_c2 = _select_validation(
        ["consensus", "std_riccati"], mses, delta_rel
    )

    return {
        "orders": {
            "std_riccati": task_order,
            "rotating_static": rotating_order,
            "joint_est_sync": joint_order,
            "consensus": consensus_order,
            "order_base_mis_full_lam1": order_base,
            "consensus_bootstrap": orders_b,
        },
        "pi": [float(x) for x in pi],
        "stability": stability,
        "weights": weights,
        "k_eff": k_eff,
        "validation": {"A1": val_a1, "C2": val_c2},
        "r_a3_is_diagonal": bool(np.array_equal(r_full, np.diag(np.diag(r_full)))),
    }


# ---------------------------------------------------------------------------
# 2. Per-fish evaluation (all arms x both slices)
# ---------------------------------------------------------------------------


def eval_fish(bundle: dict, protocol: dict, f_idx: int) -> dict:
    """Evaluate all C5 arms on one fish for both slices (frozen store inputs)."""
    t0 = time.time()
    arrays = bundle["arrays"]
    meta = bundle["meta"]
    fitted, derived = store_to_bundle(arrays, meta)
    name = str(meta["name"])

    st_held = arrays["data__fish__st_held"]
    n_anc = int(arrays["scalar__fish__n_anc"])
    n_held = int(arrays["scalar__fish__n_held"])
    _ = n_held

    clock = protocol["clock"]
    c5 = protocol["c5"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    s1 = int(spon_iv[1])
    t_total = s1 + 1
    g1 = int(gap_iv[1])
    e1 = int(eval_iv[1])
    ev_len = e1 - g1
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])

    k_grid = [int(k) for k in c5["k_grid"]]
    guard_ks = set(int(k) for k in c5["guardrail_k_grid"])
    drop_p = float(c5["dropout_p"])
    drop_seeds = [int(s) for s in c5["dropout_seeds"]]
    drop_masks = [
        np.random.default_rng([sd, int(f_idx)]).random((t_total, n_anc)) < drop_p
        for sd in drop_seeds
    ]

    fish_slices: dict[str, dict] = {}
    for skey in SLICE_KEYS:
        t_slice = time.time()
        fs = fitted["fitted_slices"][skey]
        dv = derived[skey]

        t_derive = time.time()
        pinfo = derive_policy_inputs(fitted, derived, protocol, f_idx, skey)
        derive_s = time.time() - t_derive

        mu_h = fs["mu_h"]
        obs_anc_spon = fs["obs_anc_spon"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        c_all_anc = fs["c_all_anc"]
        c_held_aug = fs["c_held_aug"]
        r_d1 = float(fs["r_d1"])
        r_full = fs["r_a3"]
        guard_precomp = (
            dv["c_stack"],
            dv["sig_qr"],
            zps.origins(spon_iv, s1, ph, stride),
        )

        t_eval = time.time()
        cache: dict[tuple, dict] = {}

        def _eval_static_schedule(sub: list[int], k: int) -> dict:
            sub_l = [int(x) for x in sub]
            key = (tuple(sub_l), int(k))
            if key in cache:
                return dict(cache[key])
            ev = _evaluate_schedule_metrics(
                [sub_l] * t_total,
                [sub_l] * ev_len,
                st_held,
                mu_h,
                obs_anc_spon,
                a_c2,
                q_c2_opt,
                c_all_anc,
                r_full,
                c_held_aug,
                r_d1,
                spon_iv,
                gap_iv,
                eval_iv,
                ph,
                stride,
                drop_masks,
                eval_guardrails=(int(k) in guard_ks),
                eval_dropout=True,
                guard_precomp=guard_precomp,
            )
            cache[key] = ev
            return dict(ev)

        sub_all = [int(j) for j in range(n_anc)]
        ev_full38 = _eval_static_schedule(sub_all, n_anc)

        def _eval_order_grid(order: list[int]) -> dict:
            out: dict[str, dict] = {}
            for k in k_grid:
                kk = int(k)
                if kk >= n_anc:
                    out[str(kk)] = dict(ev_full38)
                else:
                    out[str(kk)] = _eval_static_schedule(order[:kk], kk)
            return out

        def _eval_b_arm(w_vec: list[float]) -> dict:
            w_arr = np.asarray(w_vec, dtype=np.float64)
            r_eff = np.diag(np.diag(r_full) / w_arr)
            ev = _evaluate_schedule_metrics(
                [sub_all] * t_total,
                [sub_all] * ev_len,
                st_held,
                mu_h,
                obs_anc_spon,
                a_c2,
                q_c2_opt,
                c_all_anc,
                r_eff,
                c_held_aug,
                r_d1,
                spon_iv,
                gap_iv,
                eval_iv,
                ph,
                stride,
                drop_masks,
                eval_guardrails=True,
                eval_dropout=True,
                guard_precomp=guard_precomp,
            )
            return {"38": ev}

        orders = pinfo["orders"]
        order_by_candidate = {
            "std_riccati": orders["std_riccati"],
            "joint_est_sync": orders["joint_est_sync"],
            "rotating_static": orders["rotating_static"],
            "consensus": orders["consensus"],
        }
        chosen_a1 = pinfo["validation"]["A1"]["chosen"]
        chosen_c2 = pinfo["validation"]["C2"]["chosen"]

        arms = {
            "C5-A0": _eval_order_grid(order_by_candidate["std_riccati"]),
            "C5-A1": _eval_order_grid(order_by_candidate[chosen_a1]),
            "C5-A2": _eval_order_grid(order_by_candidate["joint_est_sync"]),
            "C5-B0": _eval_b_arm(pinfo["weights"]["w_B0"]),
            "C5-B1": _eval_b_arm(pinfo["weights"]["w_B1"]),
            "C5-B2": _eval_b_arm(pinfo["weights"]["w_B2"]),
            "C5-C1": _eval_order_grid(order_by_candidate["consensus"]),
            "C5-C2": _eval_order_grid(order_by_candidate[chosen_c2]),
        }
        eval_s = time.time() - t_eval
        total_s = time.time() - t_slice

        fish_slices[skey] = {
            "arms": arms,
            "stability": pinfo["stability"],
            "validation": pinfo["validation"],
            "k_eff": pinfo["k_eff"],
            "orders": pinfo["orders"],
            "pi": pinfo["pi"],
            "weights": pinfo["weights"],
            "r_a3_is_diagonal": bool(pinfo["r_a3_is_diagonal"]),
            "timing": {
                "derive_s": float(derive_s),
                "evaluation_s": float(eval_s),
                "total_s": float(total_s),
            },
        }

    row = {
        "f_idx": int(f_idx),
        "name": str(name),
        "elapsed_s": float(time.time() - t0),
        "slices": fish_slices,
    }
    assert_all_finite(row)
    return row


# ---------------------------------------------------------------------------
# 3. C2 cross-wave descriptive comparison
# ---------------------------------------------------------------------------


def compare_c5_a0_to_c2(
    rows: dict[str, dict],
    c2_results: dict,
    k_grid: list[int],
) -> dict:
    """Descriptive cross-wave delta of C5-A0 vs C2 archive B1/std_riccati rows."""
    c2_rows = c2_results["analysis"]["rows"]
    k_grid_int = [int(k) for k in k_grid]
    deltas: dict[str, list[float]] = {}
    for row in rows.values():
        name = str(row["name"])
        if name not in c2_rows:
            continue
        for skey in SLICE_KEYS:
            if skey not in row["slices"]:
                continue
            c5_a0 = row["slices"][skey]["arms"]["C5-A0"]
            try:
                ref = c2_rows[name]["slices"][skey][BACKBONE]["policies"]["std_riccati"]
            except KeyError:
                continue
            for k in k_grid_int:
                ks = str(k)
                if ks not in c5_a0 or ks not in ref:
                    continue
                for mk, v5 in c5_a0[ks].items():
                    if mk not in ref[ks]:
                        continue
                    d = abs(float(v5) - float(ref[ks][mk]))
                    deltas.setdefault(str(mk), []).append(float(d))

    stats: dict[str, dict] = {}
    for mk, vals in sorted(deltas.items()):
        arr = np.asarray(vals, dtype=np.float64)
        stats[mk] = {
            "max_abs_delta": float(np.max(arr)),
            "mean_abs_delta": float(np.mean(arr)),
            "median_abs_delta": float(np.median(arr)),
            "n_compared": int(arr.size),
        }
    max_abs_delta = {mk: float(st["max_abs_delta"]) for mk, st in stats.items()}
    overall = float(max(max_abs_delta.values())) if max_abs_delta else 0.0
    return {
        "descriptive_only": True,
        "reference": f"C2 archive {BACKBONE}/policies/std_riccati",
        "k_grid": k_grid_int,
        "max_abs_delta": max_abs_delta,
        "stats": stats,
        "overall_max_abs_delta": overall,
    }


# ---------------------------------------------------------------------------
# 4. Causality unit test and H0 double-evaluation comparison
# ---------------------------------------------------------------------------


def causality_test(protocol: dict, store_dir: Path, f_idx: int = 0) -> dict:
    """Perturb obs_anc_spon[t>=60] and assert all derived policy inputs are identical."""
    store_dir = Path(store_dir)
    bundle = zstore.load_fish_bundle(store_dir, int(f_idx), verify=True)
    fitted, derived = store_to_bundle(bundle["arrays"], bundle["meta"])
    stop = int(protocol["c5"]["validation_window_s"][1])
    slice_reports: dict[str, dict] = {}
    worst_err = 0.0
    all_exact = True
    for skey in SLICE_KEYS:
        fs = fitted["fitted_slices"][skey]
        obs = np.array(fs["obs_anc_spon"], dtype=np.float64, copy=True)
        obs_pert = obs.copy()
        obs_pert[stop:] = obs_pert[stop:] * 3.0
        d0 = derive_policy_inputs(fitted, derived, protocol, int(f_idx), skey, obs_anc_spon_override=obs)
        d1 = derive_policy_inputs(fitted, derived, protocol, int(f_idx), skey, obs_anc_spon_override=obs_pert)
        cmp_res = recursive_compare(d0, d1)
        slice_reports[skey] = {
            "max_abs_err": float(cmp_res["max_abs_err"]),
            "n_mismatches": int(cmp_res["n_mismatches"]),
            "bit_exact": bool(cmp_res["bit_exact"]),
        }
        worst_err = max(worst_err, float(cmp_res["max_abs_err"]))
        if not cmp_res["bit_exact"]:
            all_exact = False
    return {
        "fish_index": int(f_idx),
        "fish": str(bundle["meta"]["name"]),
        "perturbation": f"obs_anc_spon[t>={stop}] *= 3.0",
        "slices": slice_reports,
        "max_abs_err": float(worst_err),
        "passed": bool(all_exact and worst_err == 0.0),
    }


def compare_h0_analysis(
    protocol: dict,
    store_dir: Path,
    max_fish: int = 2,
    c2_results: dict | None = None,
) -> dict:
    """Sequential in-process double evaluation H0 check + causality + cross-wave report."""
    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)]
    k_grid = [int(k) for k in protocol["c5"]["k_grid"]]

    per_fish: dict[str, dict] = {}
    rows_first: dict[str, dict] = {}
    per_arm_global = {arm: 0.0 for arm in ARM_ORDER}
    global_max_err = 0.0
    total_mismatches = 0

    for f_idx, name in enumerate(fish):
        bundle1 = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        t0 = time.time()
        row1 = eval_fish(bundle1, protocol, f_idx)
        t1 = time.time()
        del bundle1
        bundle2 = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        t2 = time.time()
        row2 = eval_fish(bundle2, protocol, f_idx)
        t3 = time.time()
        del bundle2
        rows_first[name] = row1

        cmp_row = recursive_compare(row1, row2, skip_keys=("timing", "elapsed_s"))
        arm_errs = {arm: 0.0 for arm in ARM_ORDER}
        arm_mismatch = 0
        for skey in SLICE_KEYS:
            for arm in ARM_ORDER:
                c_arm = recursive_compare(
                    row1["slices"][skey]["arms"][arm],
                    row2["slices"][skey]["arms"][arm],
                )
                arm_errs[arm] = max(float(arm_errs[arm]), float(c_arm["max_abs_err"]))
                arm_mismatch += int(c_arm["n_mismatches"])
                per_arm_global[arm] = max(per_arm_global[arm], float(c_arm["max_abs_err"]))
        fish_err = float(cmp_row["max_abs_err"])
        fish_mism = int(cmp_row["n_mismatches"]) + int(arm_mismatch)
        global_max_err = max(global_max_err, fish_err)
        total_mismatches += fish_mism
        per_fish[name] = {
            "f_idx": int(f_idx),
            "max_abs_err": fish_err,
            "max_abs_err_by_arm": arm_errs,
            "n_mismatches": int(fish_mism),
            "bit_exact": bool(fish_err == 0.0 and fish_mism == 0),
            "runtime_first_s": float(t1 - t0),
            "runtime_second_s": float(t3 - t2),
            "runtime_total_s": float((t1 - t0) + (t3 - t2)),
        }

    double_eval = {
        "fish": per_fish,
        "max_abs_err": float(global_max_err),
        "max_abs_err_by_arm": {arm: float(per_arm_global[arm]) for arm in ARM_ORDER},
        "n_mismatches": int(total_mismatches),
        "bit_exact": bool(global_max_err == 0.0 and total_mismatches == 0),
        "skip_keys": ["timing", "elapsed_s"],
    }

    causality = causality_test(protocol, store_dir, f_idx=0) if fish else {
        "passed": False, "max_abs_err": float("nan"), "slices": {}, "fish_index": None, "fish": None,
    }

    cross_wave = (
        compare_c5_a0_to_c2(rows_first, c2_results, k_grid)
        if c2_results is not None
        else None
    )

    invariants = {
        "n_fish": len(fish),
        "double_eval_bit_exact": bool(double_eval["bit_exact"]),
        "double_eval_max_abs_err": float(global_max_err),
        "causality_passed": bool(causality["passed"]),
        "causality_max_abs_err": float(causality["max_abs_err"]),
        "cross_wave_descriptive_only": True,
        "passed": bool(double_eval["bit_exact"] and causality["passed"]),
    }
    report = {
        "fish": list(fish),
        "double_eval": double_eval,
        "causality": causality,
        "cross_wave_c5_a0_vs_c2_std_riccati": cross_wave,
        "runtime_per_fish": {
            name: {
                "runtime_first_s": per_fish[name]["runtime_first_s"],
                "runtime_second_s": per_fish[name]["runtime_second_s"],
                "runtime_total_s": per_fish[name]["runtime_total_s"],
            }
            for name in fish
        },
        "invariants": invariants,
    }
    assert_all_finite(report)
    return report


# ---------------------------------------------------------------------------
# 5. Multi-fish run analysis (sequential or process pool)
# ---------------------------------------------------------------------------


def _eval_fish_worker(payload: tuple[int, dict, str]) -> dict:
    f_idx, protocol, store_dir_str = payload
    bundle = zstore.load_fish_bundle(Path(store_dir_str), int(f_idx), verify=True)
    return eval_fish(bundle, protocol, int(f_idx))


def run_analysis(
    protocol: dict,
    store_dir: Path,
    max_fish: int | None = None,
    workers: int = 1,
    c2_results: dict | None = None,
) -> dict:
    """Zero-refit C5 analysis across fish (sequential or process pool)."""
    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else list(fish_all)
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be >= 1")

    rows: dict[str, dict] = {}
    if workers == 1 or len(fish) <= 1:
        for f_idx, _name in enumerate(fish):
            bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
            out = eval_fish(bundle, protocol, f_idx)
            rows[out["name"]] = out
            print(f"[Z-P0-C5] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
            del bundle
    else:
        payloads = [(f_idx, protocol, str(store_dir)) for f_idx in range(len(fish))]
        collected: dict[str, dict] = {}
        with ProcessPoolExecutor(max_workers=min(workers, len(fish))) as pool:
            futures = {pool.submit(_eval_fish_worker, pl): pl[0] for pl in payloads}
            for fut in as_completed(futures):
                out = fut.result()
                collected[out["name"]] = out
                print(f"[Z-P0-C5] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
        for name in fish:
            rows[name] = collected[name]

    assert_all_finite(rows)
    k_grid = [int(k) for k in protocol["c5"]["k_grid"]]
    cross = (
        compare_c5_a0_to_c2(rows, c2_results, k_grid)
        if c2_results is not None
        else None
    )
    r_a3_diag_all = bool(
        all(
            bool(row["slices"][skey].get("r_a3_is_diagonal", False))
            for row in rows.values()
            for skey in SLICE_KEYS
        )
    )
    invariants = {
        "scored_fish": len(rows),
        "complete": bool(len(rows) == len(fish_all)),
        "all_finite": True,
        "n_arms": len(ARM_ORDER),
        "k_grid": k_grid,
        "r_a3_diagonal_all_scored": r_a3_diag_all,
        "scored": False,
        "promotion": "none",
    }
    metadata = {
        "stability_design_note": STABILITY_DESIGN_NOTE,
        "weighting_note": WEIGHTING_DESIGN_NOTE,
        "backbone": BACKBONE,
    }
    return {
        "invariants": invariants,
        "metadata": metadata,
        "descriptive_c2_comparison": cross,
        "rows": rows,
    }
