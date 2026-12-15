"""Vectorized execution plumbing for Wave-4 Z-P0-D1 decision-complexity scaling.

Semantics are frozen in ``results/magi_hg/z_p0_d1_scaling_v1_protocol.json``.
This module re-implements the exact covariance/Riccati recursion and the
linear-Gaussian validation simulation with batched member chunks and
member-independent pre-simulated true trajectories.  The reference device
math lives untouched in :mod:`z_p0_d1_scaling_model`.

Key exact optimisations (no approximation):
* The frozen observation matrices are unit row selectors, so ``C_S P`` and
  ``C_held P C_held'`` are row/column gathers of ``P`` rather than dense
  matrix products.
* True trajectories ``x_t`` (x0 + process noise) are member-independent and
  are pre-generated once per (fish, slice, rep) using the frozen per-rep
  seed.  Sensor noise is drawn once per (fish, slice, rep, t) over all 38
  channels and shared across members by physical channel index (the same
  world / same sensor); policies differ by which channels they observe.
* Covariance propagation, exact J_n, and the replicate filter are fused in
  one time loop over chunks of members; gains are never stored for all T.
* Covariance/gain recursion is batched over members with BLAS-friendly
  contiguous row-major layouts.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import time

import numpy as np

from . import z_param_store as zstore
from .z_p0_c2_mismatch_selection_model import store_to_bundle

SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
WINDOWS_N = (20, 30, 60, 120, 180, 420)
BANK_SIZES = (1, 16, 256, 1024, 4096)
BANK_MAX = 4096
N_REP = 100
SUBSET_K = 24
N_CHANNELS = 38
SEED_BANK_BASE = 20261501
SEED_SIM_BASE = 20261502
BACKBONE = "B1_a3_prefix_diag_r"
CHUNK_SIZE = 32


def _selector_columns(C: np.ndarray, name: str) -> np.ndarray:
    """Return state-column indices for a unit-selector observation matrix."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError(f"{name}: expected 2-D selector matrix, got shape {C.shape}")
    nz = np.abs(C) > 1e-12
    if not np.all(nz.sum(axis=1) == 1):
        raise ValueError(f"{name}: observation rows are not unit selectors")
    cols = np.argmax(np.abs(C), axis=1).astype(np.intp)
    vals = C[np.arange(C.shape[0]), cols]
    if not np.allclose(vals, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"{name}: selector entries are not +1")
    return cols


def build_slice_model(fitted: dict, derived: dict, skey: str) -> dict:
    """Extract the frozen linear-Gaussian generative model for one slice."""
    fs = fitted["fitted_slices"][skey]
    dv = derived[skey][BACKBONE]
    a = np.asarray(fs["a_c2"], dtype=np.float64)
    q = np.asarray(fs["q_c2_opt"], dtype=np.float64)
    c_anc = np.asarray(fs["c_all_anc"], dtype=np.float64)
    c_held = np.asarray(fs["c_held_aug"], dtype=np.float64)
    r_diag = np.diag(np.asarray(fs["r_a3"], dtype=np.float64))
    p0 = np.asarray(dv["c0_cov"], dtype=np.float64)
    r_d1 = float(fs["r_d1"])
    cidx = _selector_columns(c_anc, "c_all_anc")
    hidx = _selector_columns(c_held, "c_held_aug")
    return {
        "a": np.ascontiguousarray(a),
        "q": np.ascontiguousarray(q),
        "p0": np.ascontiguousarray(p0),
        "r_diag": np.ascontiguousarray(r_diag, dtype=np.float64),
        "r_d1": r_d1,
        "cidx": cidx,
        "hidx": hidx,
    }


def precompute_true_paths(model: dict, f_idx: int, slice_idx: int,
                          n_rep: int = N_REP, n_steps: int = max(WINDOWS_N)):
    """Pre-simulate shared true state paths and full-channel sensor noise.

    Per replicate the frozen seed ``default_rng([20261502, f_idx, slice_idx, rep])``
    draws, in order: the x0 vector, the process-noise sequence w (for the whole
    trajectory), then the full 38-channel sensor-noise array ``v_full[t]``.
    The trajectory (x0 + process noise) is shared across all policy-bank
    members (same physical world).  Sensor noise is a physical channel
    property: ``v_full[t, c]`` is shared across members and each member reads
    the 24 channel indices in its subset.  This is the CRN construction
    specified for the D1 device; it is statistically equivalent in marginal
    law to independent per-policy noise, but retains the channel-level sharing
    required by the one-world policy-bank interpretation.
    """
    a = model["a"]
    q = model["q"]
    p0 = model["p0"]
    d = a.shape[0]
    if n_steps != max(WINDOWS_N):
        raise ValueError("precompute_true_paths expects n_steps == max(WINDOWS_N)")
    la = np.linalg.cholesky(p0 + 1e-12 * np.eye(d))
    lq = np.linalg.cholesky(q + 1e-12 * np.eye(d))
    x_path = np.empty((n_steps, n_rep, d), dtype=np.float64)
    v_full = np.empty((n_steps, n_rep, N_CHANNELS), dtype=np.float64)
    for rep in range(n_rep):
        rng = np.random.default_rng([SEED_SIM_BASE, int(f_idx), int(slice_idx), int(rep)])
        x0_raw = rng.standard_normal(d)
        w_raw = rng.standard_normal((n_steps, d))
        v_full[:, rep, :] = rng.standard_normal((n_steps, N_CHANNELS))
        x = (x0_raw @ la.T).reshape(1, d)
        for t in range(n_steps):
            x_path[t, rep] = x[0]
            if t + 1 < n_steps:
                x = x @ a.T + (w_raw[t] @ lq.T).reshape(1, d)
    x_held = np.ascontiguousarray(x_path[:, :, model["hidx"]])
    return x_path, v_full, x_held


def _run_chunk(model: dict, subs_chunk: np.ndarray, x_path: np.ndarray,
               v_full: np.ndarray, x_held: np.ndarray):
    """Batched covariance recursion + exact J + replicate filter for one chunk."""
    a = model["a"]
    q = model["q"]
    p0 = model["p0"]
    r_diag = model["r_diag"]
    r_d1 = model["r_d1"]
    cidx = model["cidx"]
    hidx = model["hidx"]

    B = int(subs_chunk.shape[0])
    K = SUBSET_K
    n_steps = x_path.shape[0]
    n_rep = x_path.shape[1]
    d = a.shape[0]
    nh = int(len(hidx))
    nw = len(WINDOWS_N)
    window_steps = set(int(n) for n in WINDOWS_N)

    cols = cidx[subs_chunk]                     # (B, K) observed state columns
    rs = r_diag[subs_chunk]                     # (B, K) observation variances
    sqrt_rs = np.sqrt(rs)

    P = np.broadcast_to(p0, (B, d, d)).copy()
    m = np.zeros((B, n_rep, d), dtype=np.float64)
    cum = np.zeros((B, n_rep), dtype=np.float64)
    cum_true = np.zeros(B, dtype=np.float64)

    j_true = np.empty((B, nw), dtype=np.float64)
    j_hat = np.empty((B, n_rep, nw), dtype=np.float64)

    Prows = np.empty((B, K, d), dtype=np.float64)
    S = np.empty((B, K, K), dtype=np.float64)
    mobs = np.empty((B, n_rep, K), dtype=np.float64)
    xobs = np.empty((B, n_rep, K), dtype=np.float64)
    vobs = np.empty((B, n_rep, K), dtype=np.float64)
    yy = np.empty((B, n_rep, K), dtype=np.float64)
    innov = np.empty((B, n_rep, K), dtype=np.float64)
    diag_idx = np.arange(K)
    nh_r_d1 = nh * r_d1
    aT = a.T
    q_b = q[None, :, :]
    a_b = a[None, :, :]
    aT_b = aT[None, :, :]

    wi = 0
    for t in range(n_steps):
        # --- exact true risk: held-out trace before assimilation ---
        tr = P[:, hidx, hidx].sum(axis=1)
        cum_true += tr + nh_r_d1

        # --- validation estimator: held-out one-step errors before update ---
        err = x_held[t][None, :, :] - m[:, :, hidx]       # (B, R, nh)
        errsq = np.mean(err * err, axis=2) + r_d1          # (B, R)
        cum += errsq

        if t + 1 in window_steps:
            j_true[:, wi] = cum_true / ((t + 1) * nh)
            j_hat[:, :, wi] = cum / (t + 1)
            wi += 1

        # --- Riccati covariance step (unit-selector observations) ---
        for b in range(B):
            Prows[b] = P[b][cols[b], :]
        for b in range(B):
            S[b] = Prows[b][:, cols[b]]
        S[:, diag_idx, diag_idx] += rs
        inv_s = np.linalg.inv(S)
        kg = np.swapaxes(Prows, 1, 2) @ inv_s             # (B, d, K)
        p_post = P - kg @ Prows
        p_post = 0.5 * (p_post + np.swapaxes(p_post, 1, 2))
        P = a_b @ p_post @ aT_b + q_b
        P = 0.5 * (P + np.swapaxes(P, 1, 2))

        # --- validation filter update using fixed gains kg ---
        xt = x_path[t]                                    # (R, d)
        vf = v_full[t]                                    # (R, 38)
        for b in range(B):
            xobs[b] = xt[:, cols[b]]
            mobs[b] = m[b][:, cols[b]]
            vobs[b] = vf[:, subs_chunk[b]]
        yy[:] = xobs + vobs * sqrt_rs[:, None, :]
        innov[:] = yy - mobs
        m = m + innov @ np.swapaxes(kg, 1, 2)
        m = m @ aT

    return j_true, j_hat


def _bank_members(f_idx: int, slice_idx: int, members: int) -> np.ndarray:
    rng = np.random.default_rng([SEED_BANK_BASE, int(f_idx), int(slice_idx)])
    subs = np.empty((int(members), SUBSET_K), dtype=np.intp)
    for i in range(int(members)):
        subs[i] = rng.choice(N_CHANNELS, SUBSET_K, replace=False)
    return subs


def evaluate_slice(model: dict, f_idx: int, slice_idx: int,
                   members: int = BANK_MAX, chunk_size: int = CHUNK_SIZE,
                   timing: dict | None = None) -> dict:
    """Evaluate one fish x slice over a nested bank prefix of ``members``."""
    members = int(members)
    if members < 1 or members > BANK_MAX:
        raise ValueError(f"members must be in [1, {BANK_MAX}], got {members}")
    bank_sizes = tuple(int(bs) for bs in BANK_SIZES if bs <= members)
    if not bank_sizes or bank_sizes[0] != 1:
        raise ValueError("bank sizes must start with the mechanical anchor 1")

    t_pre = time.perf_counter()
    x_path, v_full, x_held = precompute_true_paths(model, f_idx, slice_idx)
    subs = _bank_members(f_idx, slice_idx, members)
    if timing is not None:
        timing["precompute_s"] = float(time.perf_counter() - t_pre)

    nw = len(WINDOWS_N)
    j_true_all = np.empty((members, nw), dtype=np.float64)
    j_hat_all = np.empty((members, N_REP, nw), dtype=np.float64)

    t_chunks = time.perf_counter()
    for start in range(0, members, chunk_size):
        stop = min(start + chunk_size, members)
        jt, jh = _run_chunk(model, subs[start:stop], x_path, v_full, x_held)
        j_true_all[start:stop] = jt
        j_hat_all[start:stop] = jh
    if timing is not None:
        timing["members_s"] = float(time.perf_counter() - t_chunks)

    # Non-finite values are zero-tolerance.
    if not (np.isfinite(j_true_all).all() and np.isfinite(j_hat_all).all()):
        raise RuntimeError("non-finite J or J-hat encountered")

    R = N_REP
    nb = len(bank_sizes)
    excess = np.empty((R, nw, nb), dtype=np.float64)
    j_hat_selected = np.empty((R, nw, nb), dtype=np.float64)
    min_j = np.empty((nw, nb), dtype=np.float64)
    argmin_member = np.empty((R, nw, nb), dtype=np.int64)

    for bi, bs in enumerate(bank_sizes):
        jt_bank = j_true_all[:bs]                 # (bs, nw)
        jh_bank = j_hat_all[:bs]                  # (bs, R, nw)
        arg = np.argmin(jh_bank, axis=0)          # (R, nw)
        argmin_member[:, :, bi] = arg
        for ni in range(nw):
            vals = jt_bank[:, ni]
            sel = vals[arg[:, ni]]
            mn = float(vals.min())
            j_hat_selected[:, ni, bi] = sel
            min_j[ni, bi] = mn
            excess[:, ni, bi] = sel - mn

    # Device self-checks (frozen protocol, abort on failure).
    bank1_zero = bool(np.all(excess[:, :, 0] == 0.0))
    mean_hat_n420 = float(np.mean(j_hat_all[0, :, -1]))
    exact_n420 = float(j_true_all[0, -1])
    mc_bias_signed = mean_hat_n420 - exact_n420
    mc_bias_abs = abs(mc_bias_signed)
    mc_rep_std_n420 = float(np.std(j_hat_all[0, :, -1]))
    mc_converge = bool(mc_bias_abs < 0.02)
    passed = bool(bank1_zero and mc_converge)
    selfcheck = {
        "bank1_zero": bank1_zero,
        "mc_converge_bias": float(mc_bias_signed),
        "mc_converge_abs_bias": float(mc_bias_abs),
        "mc_rep_std_n420": mc_rep_std_n420,
        "pass": passed,
    }
    if not passed:
        raise RuntimeError(
            f"device self-check failed (f_idx={f_idx}, slice={SLICES[slice_idx]}): "
            f"bank1_zero={bank1_zero}, mc_converge_bias={mc_bias_signed!r}"
        )

    layout = {
        "J_true": "J_true[member][n_idx] (members x 6), deterministic exact J_n",
        "excess": "excess[rep][n_idx][bank_idx] (100 x 6 x n_banks), J_n(Shat)-min_bank J_n",
        "J_hat_selected": "J_hat_selected[rep][n_idx][bank_idx] (100 x 6 x n_banks), J_n(Shat)",
        "within_bank_min_J": "within_bank_min_J[n_idx][bank_idx] (6 x n_banks), deterministic min_bank J_n",
        "argmin_member": "argmin_member[rep][n_idx][bank_idx] (100 x 6 x n_banks), 0-based member index in nested prefix bank (global bank index == prefix index)",
        "windows_n": "n_idx -> " + str(list(WINDOWS_N)),
        "bank_sizes": "bank_idx -> " + str(list(bank_sizes)),
    }
    members_meta = {
        "n_members": members,
        "bank_sizes": list(bank_sizes),
        "windows_n": list(WINDOWS_N),
        "n_rep": N_REP,
        "subset_k": SUBSET_K,
        "n_channels": N_CHANNELS,
        "seed_bank": [SEED_BANK_BASE, int(f_idx), int(slice_idx)],
        "seed_sim_base": SEED_SIM_BASE,
        "bank_rule": "nested prefix; member i is i-th sequential rng.choice(38,24,replace=False)",
        "timing": dict(timing) if timing is not None else {},
    }

    return {
        "device_selfcheck": selfcheck,
        "members_meta": members_meta,
        "layout": layout,
        "J_true": j_true_all.tolist(),
        "excess": excess.tolist(),
        "J_hat_selected": j_hat_selected.tolist(),
        "within_bank_min_J": min_j.tolist(),
        "argmin_member": argmin_member.tolist(),
    }


def evaluate_fish(f_idx: int, store_dir, members: int = BANK_MAX,
                  fish_name: str | None = None) -> dict:
    """Evaluate both slices for one fish; return JSON-ready row + flags."""
    t0 = time.perf_counter()
    bundle = zstore.load_fish_bundle(store_dir, int(f_idx), verify=True)
    fitted, derived = store_to_bundle(bundle["arrays"], bundle["meta"])
    name = str(fish_name) if fish_name is not None else str(bundle["meta"]["name"])
    slices_out = {}
    all_pass = True
    for slice_idx, skey in enumerate(SLICES):
        t_slice = time.perf_counter()
        timing: dict = {}
        model = build_slice_model(fitted, derived, skey)
        result = evaluate_slice(
            model, f_idx, slice_idx, members=members, timing=timing,
        )
        timing["slice_total_s"] = float(time.perf_counter() - t_slice)
        result["members_meta"]["timing"] = timing
        slices_out[skey] = result
        all_pass = all_pass and bool(result["device_selfcheck"]["pass"])
    row = {
        "f_idx": int(f_idx),
        "name": name,
        "elapsed_s": float(time.perf_counter() - t0),
        "slices": slices_out,
    }
    return {
        "row": row,
        "all_finite": True,
        "device_selfcheck_all_pass": bool(all_pass),
    }
