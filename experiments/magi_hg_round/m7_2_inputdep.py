"""M7-2 input-dependent transition runner (I4 arm).

Actions:
  accept    correctness acceptance C1-C4 (synthetic only; pre-freeze, rerunnable)
  pilot     pre-freeze regime/threshold calibration on synthetic data
            (M6-3-style honest archive; may run multiple times BEFORE freeze)
  simgate   frozen power+specificity dual simulation gate — MUST pass before
            any real-data I4 fit.  Runs exactly once per frozen protocol SHA.
  fit       I4 Laplace-EM fits on sealed M7-0 fit artifacts (gated)
  score     paired scoring of I3/I4 at frozen origins; endpoint E_AofU
  report    exact Wilcoxon + decision ledger

Frozen protocol: results/magi_hg/m7_2_protocol.json (SHA-256 pinned below).
Never edits frozen modules; imports pure functions only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m6_plds  # noqa: E402
from experiments.magi_hg_round.m7_1_plds_input import (  # noqa: E402
    fit_plds_input, _filter_history_input, predictive_pmf_input)
from experiments.magi_hg_round.m7_2_plds_inputdep import (  # noqa: E402
    fit_plds_inputdep, _filter_history_inputdep, predictive_pmf_inputdep,
    simulate_inputdep_plds, interaction_mats, support_spectral_max)
from experiments.magi_hg_round import m7_input_driven as m70  # noqa: E402
from experiments.magi_hg_round.m7_1_conditional import (  # noqa: E402
    ar1_inputs, zscore_u, FIT_BINS, TOT_BINS, HORIZON_BINS, ORIGIN0_BIN,
    N_ORIGINS, ORIGIN_STRIDE, N_GRID_MAX, MC_DRAWS, MC_SEED_BASE, K, DT, ART,
    SIM_RECOMPUTE_CHANNELS, sha256_file, require, make_sim_rollout_fn)

PROTOCOL = {"path": "results/magi_hg/m7_2_protocol.json",
            "sha256": "09800520a38b37b0b5337ef6f0ef8a61840cabf605f7429f534e89a68e84f290"}

# interaction channels: indices into the frozen 7-channel U vector
# 1 = wheel_speed_abs (movement-magnitude state), 5 = in_trial (task-engagement state)
J_CHANNELS = [1, 5]

PILOT_OUT = ROOT / "results/magi_hg/m7_2_pilot.json"
ACCEPT_OUT = ROOT / "results/magi_hg/m7_2_acceptance.json"
GATE_OUT = ROOT / "results/magi_hg/m7_2_simgate.json"
FIT_OUT = ROOT / "results/magi_hg/m7_2_fit.json"
SCORE_OUT = ROOT / "results/magi_hg/m7_2_score.json"
REPORT_OUT = ROOT / "results/magi_hg/m7_2_report.json"

M71_PROTOCOL = {"path": "results/magi_hg/m7_1_protocol.json",
                "sha256": "03d3dc00b5a3969fa390caf024eb8147fb43a6840a4cf552c77873c5927c59d7"}


def load_protocol() -> dict:
    blob = (ROOT / PROTOCOL["path"]).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == PROTOCOL["sha256"], "M7-2 protocol SHA mismatch")
    return json.loads(blob)


def emcfg(proto: dict) -> dict:
    e = proto["estimation"]
    return {"max_iterations": e["em_max_iterations"], "rel_tol": e["em_rel_tol"],
            "ridge": e["ridge"], "spectral_cap": e["spectral_cap"],
            "m_inner": e["m_inner"], "m_tol": e["m_tol"],
            "max_newton": e["max_newton"], "newton_tol": e["newton_tol"]}


def emcfg_m71() -> dict:
    proto = json.loads((ROOT / M71_PROTOCOL["path"]).read_text())
    return emcfg(proto)


# ------------------------------------------------------------------ truth construction

def make_truth(seed: int, k: int, n: int, interaction: bool, J=list(J_CHANNELS)):
    """Synthetic truth for the M7-2 gate, M7-1-calibrated additive part plus
    input-dependent interaction matrices on channels J.

    Construction (documented in the protocol):
      A0: eye(k)*0.95 + noise*0.03 scaled to spectral radius 0.80
          (headroom: positive interaction modulation stays stable; realized
          worst-case spectral radius verified < 1 across seeds)
      B:  M7-1 frozen 1:1 stationary-variance calibration on the ADDITIVE part
      Am: zero (additive truth) or norm-0.06 random directions per channel
          (realized worst-case spectral radius over the fit support 0.91-0.99
          across 10 probe seeds; pilot archive documents the magnitudes)
    """
    from scipy.linalg import solve_discrete_lyapunov
    rng = np.random.default_rng(seed)
    A0 = np.eye(k) * 0.95 + rng.standard_normal((k, k)) * 0.03
    ev = np.linalg.eigvals(A0)
    A0 *= 0.80 / max(1e-9, float(np.abs(ev).max()))
    Q = np.eye(k) * 0.02
    C = rng.standard_normal((n, k)) * 0.35
    rates = np.exp(rng.uniform(np.log(0.5), np.log(30.0), n))
    b = np.log(rates)
    B_raw = rng.standard_normal((k, 7)) * 0.15
    _sn = solve_discrete_lyapunov(A0, Q)
    _si = solve_discrete_lyapunov(A0, B_raw @ B_raw.T)
    B = B_raw * float(np.sqrt(np.trace(_sn) / np.trace(_si)))
    nJ = len(J)
    Am = np.zeros((nJ, k, k))
    if interaction:
        for jj in range(nJ):
            M = rng.standard_normal((k, k))
            M /= max(1e-12, float(np.linalg.norm(M, 2)))
            Am[jj] = M * 0.06     # spectral-norm 0.06 per unit z-scored input
    return {"A": A0, "Am": Am, "J": np.asarray(J, dtype=int), "B": B, "Q": Q,
            "C": C, "b": b, "mu0": np.zeros(k), "V0": np.eye(k) * 0.05}


def sim_inputs(T: int, seed: int):
    """AR(1) inputs standardized on the fit window, exactly as M7-1."""
    U_raw = ar1_inputs(T, 7, 0.9, np.random.default_rng(seed + 10))
    mu_u = U_raw[:FIT_BINS].mean(axis=0)
    sd_u = U_raw[:FIT_BINS].std(axis=0)
    return (U_raw - mu_u) / sd_u


# ------------------------------------------------------------------ paired I3/I4 scoring core (shared by sim and real)

def score_pair_i34(counts: np.ndarray, U_z: np.ndarray, params_i3: dict, params_i4: dict,
                   rollout_fn, n_grid=N_GRID_MAX):
    """Paired R(I3), R(I4) on the frozen geometry.  rollout_fn(oi) -> (HORIZON_BINS, 7).

    EXACTLY mirrors score_i23 of M7-1 including the per-unit-per-bin
    normalization; the I4 path uses the time-varying filter/predictive machines.
    """
    fit_counts = counts[:FIT_BINS].astype(np.float64)
    eval_counts = counts[FIT_BINS:]
    n_units = counts.shape[1]
    max_r0 = max(ORIGIN0_BIN + oi * ORIGIN_STRIDE for oi in range(N_ORIGINS)) - FIT_BINS
    hist_full = np.vstack([fit_counts, eval_counts[:max_r0].astype(np.float64)])
    Uh_full = U_z[:FIT_BINS + max_r0]
    _m3, _P3, sm3, sP3 = _filter_history_input(
        hist_full, Uh_full, params_i3, DT, return_series=True)
    _m4, _P4, sm4, sP4 = _filter_history_inputdep(
        hist_full, Uh_full, params_i4, DT, return_series=True)
    nll3 = np.zeros(n_units)
    nll4 = np.zeros(n_units)
    nll3_hist = np.zeros((N_ORIGINS, n_units))
    nll4_hist = np.zeros((N_ORIGINS, n_units))
    nobs = 0
    cap_hits = 0
    for oi in range(N_ORIGINS):
        obin_abs = ORIGIN0_BIN + oi * ORIGIN_STRIDE
        r0 = obin_abs - FIT_BINS
        state_idx = obin_abs - 1
        seed = MC_SEED_BASE + oi * 7919 + 0
        u_first = U_z[obin_abs - 1]
        u_roll = rollout_fn(oi)
        pmf3 = predictive_pmf_input(
            sm3[state_idx], sP3[state_idx], u_first, u_roll,
            {**params_i3, "dt": DT}, HORIZON_BINS, n_grid, seed, MC_DRAWS)
        pmf4 = predictive_pmf_inputdep(
            sm4[state_idx], sP4[state_idx], u_first, u_roll,
            {**params_i4, "dt": DT}, HORIZON_BINS, n_grid, seed, MC_DRAWS)
        idx = np.arange(n_units)
        for b in range(HORIZON_BINS):
            obs = eval_counts[r0 + b]
            cap_hits += int((obs >= n_grid).sum())
            capped = np.minimum(obs, n_grid)
            v3 = -np.log(np.maximum(pmf3[b][idx, capped], 1e-300))
            v4 = -np.log(np.maximum(pmf4[b][idx, capped], 1e-300))
            nll3 += v3
            nll4 += v4
            nll3_hist[oi] += v3
            nll4_hist[oi] += v4
            nobs += 1
    denom = nobs * n_units
    return {"R_I3": float(nll3.sum() / denom), "R_I4": float(nll4.sum() / denom),
            "E_AofU": float((nll4.sum() - nll3.sum()) / denom),
            "nll3_per_origin": (nll3_hist / (HORIZON_BINS * n_units)).tolist(),
            "nll4_per_origin": (nll4_hist / (HORIZON_BINS * n_units)).tolist(),
            "cap_hits": cap_hits, "n_scored_bins": int(nobs)}


def fit_i3_i4_sim(Yfit: np.ndarray, Ufit: np.ndarray, k: int, cfg: dict, jb: int, n_inits: int = 2):
    """Frozen-initialization-rule fits of I3 and I4 on the same sim fit window;
    select higher fit-window Laplace loglik (identical rule to real data)."""
    fits3, fits4 = [], []
    for init_idx in range(int(n_inits)):
        rng_i = np.random.default_rng(jb + init_idx) if init_idx else None
        fits3.append(fit_plds_input(Yfit, Ufit, k, DT, cfg, rng_i))
        fits4.append(fit_plds_inputdep(Yfit, Ufit, k, DT, J_CHANNELS, cfg,
                                       np.random.default_rng(jb + init_idx) if init_idx else None))
    res3 = max(fits3, key=lambda r: r["fit_loglik_laplace"])
    res4 = max(fits4, key=lambda r: r["fit_loglik_laplace"])
    return res3, res4


def aligned_am_error(res4: dict, truth: dict, z_true_fit: np.ndarray, k: int) -> list:
    """Per-interaction-channel relative Frobenius error of fitted A_m after
    least-squares gauge alignment of fitted z_mean to true z.

    Row-convention: z_true[t] ~ z_fit[t] @ W^T with W = lstsq(Zf, Zt);
    dynamics row-matrix transforms as A_true ~ W^T A_fit (W^T)^{-1}.
    """
    ms = res4["z_mean"]
    Zt = z_true_fit - z_true_fit.mean(axis=0)
    Zf = ms - ms.mean(axis=0)
    W = np.linalg.lstsq(Zf, Zt, rcond=None)[0]     # k x k
    M = W.T
    Minv = np.linalg.inv(M)
    errs = []
    for jj in range(len(J_CHANNELS)):
        A_true = truth["Am"][jj]
        A_fit_aligned = M @ res4["params"]["Am"][jj] @ Minv
        denom = max(1e-12, float(np.linalg.norm(A_true)))
        errs.append(float(np.linalg.norm(A_fit_aligned - A_true) / denom))
    return errs


def run_one_sim_cell(seed: int, interaction: bool, cfg: dict, jb: int, k=4, n=60):
    """One gate cell: simulate truth, fit I3+I4, score E_AofU, recovery metrics."""
    truth = make_truth(seed, k, n, interaction)
    U_z = sim_inputs(TOT_BINS, seed)
    Y, z_true = simulate_inputdep_plds(truth, U_z, TOT_BINS, DT, seed + 1)
    Yfit = Y[:FIT_BINS].astype(np.float64)
    Ufit = U_z[:FIT_BINS]
    res3, res4 = fit_i3_i4_sim(Yfit, Ufit, k, cfg, jb)
    # latent recovery of the I4 fit (subspace check)
    ms = res4["z_mean"]
    Zt = z_true[:FIT_BINS] - z_true[:FIT_BINS].mean(axis=0)
    Zf = ms - ms.mean(axis=0)
    W = np.linalg.lstsq(Zf, Zt, rcond=None)[0]
    proj = Zf @ W
    corr = np.zeros(k)
    for d in range(k):
        a, bb = proj[:, d], Zt[:, d]
        if a.std() > 1e-12 and bb.std() > 1e-12:
            corr[d] = abs(np.corrcoef(a, bb)[0, 1])
    am_err = aligned_am_error(res4, truth, z_true[:FIT_BINS], k)
    # scoring with the realistic-split rollout (keyed by origin index, like real scoring)
    absfn = make_sim_rollout_fn(U_z)
    rollout_fn = lambda oi: absfn(ORIGIN0_BIN + oi * ORIGIN_STRIDE)
    sp = score_pair_i34(Y, U_z, res3["params"], res4["params"], rollout_fn)
    # oracle-ceiling reference: score the TRUE generative parameters through the same
    # scoring machine (true I4 vs the true additive projection as the I3 arm).
    # This is reference evidence for the gate interpretation, never a criterion.
    oracle = None
    if interaction:
        p3_oracle = {kk: truth[kk] for kk in ("A", "B", "Q", "C", "b", "mu0", "V0")}
        spo = score_pair_i34(Y, U_z, p3_oracle, truth, rollout_fn)
        oracle = {"E_AofU_oracle_ceiling": spo["E_AofU"]}
    # stability over fit support
    worst = support_spectral_max(res4["params"]["A"], res4["params"]["Am"],
                                 res4["params"]["J"], Ufit)
    out_cell = {"seed": int(seed), "interaction": bool(interaction),
            "E_AofU": sp["E_AofU"], "R_I3": sp["R_I3"], "R_I4": sp["R_I4"],
            "subspace_abs_corr": [float(x) for x in corr],
            "am_rel_fro_err": am_err,
            "am_fit_maxabs": float(np.abs(res4["params"]["Am"]).max()),
            "support_worst_spectral": worst,
            "i4_fit": {"loglik": float(res4["fit_loglik_laplace"]),
                       "em_iterations": res4["em_iterations"],
                       "converged": bool(res4["converged"]),
                       "shrink_events": sum(1 for e in res4["mstep_stability_log"]
                                            if e["am_shrink_factor"] < 0.999)},
            "i3_fit": {"loglik": float(res3["fit_loglik_laplace"]),
                       "em_iterations": res3["em_iterations"],
                       "converged": bool(res3["converged"])}}
    if oracle is not None:
        out_cell.update(oracle)
    return out_cell


# ------------------------------------------------------------------ acceptance

def action_accept() -> dict:
    """C1-C4 correctness acceptance on small synthetic problems (rerunnable)."""
    rng = np.random.default_rng(1234)
    k, n, m_u, T = 4, 12, 7, 120
    J = list(J_CHANNELS)
    out = {"schema": "magi_hg.m7_2.acceptance.v1",
           "generated_at_utc": datetime.now(timezone.utc).isoformat()}

    # --- C1: Am=0 reduces to the I3 recursion EXACTLY at the E-step level,
    # and empty-J EM equals I3 EM bitwise.
    A0 = np.eye(k) * 0.9 + rng.standard_normal((k, k)) * 0.02
    A0 *= 0.9 / np.abs(np.linalg.eigvals(A0)).max()
    Am = rng.standard_normal((len(J), k, k)) * 0.05
    B = rng.standard_normal((k, m_u)) * 0.1
    Q = np.eye(k) * 0.02
    C = rng.standard_normal((n, k)) * 0.35
    b = np.log(np.exp(rng.uniform(np.log(0.5), np.log(30.0), n)))
    truth = {"A": A0, "Am": np.zeros_like(Am), "J": np.array(J), "B": B, "Q": Q,
             "C": C, "b": b, "mu0": np.zeros(k), "V0": np.eye(k) * 0.05}
    U = rng.standard_normal((T, m_u)) * 0.8
    Y, zt = simulate_inputdep_plds(truth, U, T, DT, 42)
    Yf = Y.astype(np.float64)
    cfg_small = {"max_iterations": 6, "rel_tol": 1e-7, "ridge": 1e-6, "spectral_cap": 0.995,
                 "m_inner": 25, "m_tol": 1e-8, "max_newton": 50, "newton_tol": 1e-9}
    r_empty = fit_plds_inputdep(Yf, U, k, DT, [], cfg_small, None)
    r_i3 = fit_plds_input(Yf, U, k, DT, cfg_small, None)
    keys = ("A", "B", "Q", "C", "b")
    param_maxdiff = max(float(np.abs(r_empty["params"][kk] - r_i3["params"][kk]).max()) for kk in keys)
    ll_diff = abs(r_empty["fit_loglik_laplace"] - r_i3["fit_loglik_laplace"])
    out["C1_emptyJ_param_maxdiff"] = float(param_maxdiff)
    out["C1_emptyJ_loglik_absdiff"] = float(ll_diff)
    out["C1_pass"] = bool(param_maxdiff < 1e-12 and ll_diff < 1e-9)

    # --- C2: finite-difference gradient and negative-Hessian action with nonzero Am
    truth_nl = dict(truth)
    truth_nl["Am"] = Am
    ctx = __import__("experiments.magi_hg_round.m7_2_plds_inputdep", fromlist=["x"])._make_ctx_inputdep(
        Yf, U, truth_nl, DT)
    i4mod = sys.modules["experiments.magi_hg_round.m7_2_plds_inputdep"]
    z0 = rng.standard_normal((T, k)) * 0.2
    gA, DA, EA = i4mod._grad_hess_inputdep(Yf, z0, ctx)
    eps = 1e-6
    gerrs = []
    for (t, q) in [(0, 0), (3, 2), (T // 2, 1), (T - 1, 3)]:
        dz = np.zeros_like(z0)
        dz[t, q] = eps
        fd = (i4mod._log_joint_inputdep(Yf, z0 + dz, ctx)
              - i4mod._log_joint_inputdep(Yf, z0 - dz, ctx)) / (2 * eps)
        gerrs.append(abs(fd - gA[t, q]))
    Hz = np.einsum('tij,tj->ti', DA, z0)
    Hz[:-1] += np.einsum('tij,tj->ti', EA, z0[1:])
    Hz[1:] += np.einsum('tij,tj->ti', EA.transpose(0, 2, 1), z0[:-1])
    scale = max(1e-9, np.abs(z0).max())
    d = z0 / scale * eps
    gm_, _, _ = i4mod._grad_hess_inputdep(Yf, z0 - d, ctx)
    gp_, _, _ = i4mod._grad_hess_inputdep(Yf, z0 + d, ctx)
    fdH = (gm_ - gp_) / (2 * eps)
    herr = float(np.abs(fdH - Hz / scale).max() / max(1e-9, np.abs(Hz / scale).max()))
    out["C2_grad_fd_maxerr"] = float(max(gerrs))
    out["C2_hess_action_relerr"] = herr
    out["C2_pass"] = bool(max(gerrs) < 1e-5 and herr < 1e-5)

    # --- C3: oracle M-step recovers Theta at the direct-lstsq noise floor.
    # Regression algebra is verified with enforcement disabled (spectral_cap=10); the
    # enforcement mechanism itself is verified separately at C5.
    cfg_oracle = dict(cfg_small)
    cfg_oracle["spectral_cap"] = 10.0
    est = {"mode": zt, "Sigma": np.zeros((T, k, k)), "cross": np.zeros((T - 1, k, k))}
    outp = i4mod._m_step_inputdep(Yf, U, est, dict(truth_nl), DT, cfg_oracle)
    outp.pop("_mstep_diag", None)
    # direct lstsq reference
    Xl = []
    for t in range(T - 1):
        row = list(zt[t])
        for jj in range(len(J)):
            row += list(U[t, J[jj]] * zt[t])
        row += list(U[t])
        Xl.append(row)
    Xl = np.array(Xl)
    Th = np.linalg.solve(Xl.T @ Xl + 1e-6 * np.eye(Xl.shape[1]), Xl.T @ zt[1:]).T
    a0_diff = float(np.abs(outp["A"] - Th[:, :k]).max())
    am_diff = max(float(np.abs(outp["Am"][jj] - Th[:, k + jj * k:k + (jj + 1) * k]).max())
                  for jj in range(len(J)))
    out["C3_mstep_vs_oracle_lstsq_A0_maxdiff"] = a0_diff
    out["C3_mstep_vs_oracle_lstsq_Am_maxdiff"] = am_diff
    out["C3_oracle_A0_abserr_vs_truth"] = float(np.abs(Th[:, :k] - truth_nl["A"]).max())
    out["C3_pass"] = bool(a0_diff < 1e-8 and am_diff < 1e-8)

    # --- C4: strict input-causality indexing of A_t: perturbing input row s
    # changes filtered states first at bin s+1, never earlier.
    truth4 = dict(truth_nl)
    res4 = fit_plds_inputdep(Yf, U, k, DT, J, cfg_small, None)
    Uh = U.copy()
    _m, _P, sm1, sP1 = _filter_history_inputdep(Yf, Uh, res4["params"], DT, return_series=True)
    s_pert = 30
    Up = Uh.copy()
    Up[s_pert] += 3.0
    _m, _P, sm2, sP2 = _filter_history_inputdep(Yf, Up, res4["params"], DT, return_series=True)
    pre_same = bool(np.array_equal(sm1[:s_pert + 1], sm2[:s_pert + 1])
                    and np.array_equal(sP1[:s_pert + 1], sP2[:s_pert + 1]))
    post_diff = bool(not np.array_equal(sm1[s_pert + 2:], sm2[s_pert + 2:]))
    out["C4_pre_bitwise"] = pre_same
    out["C4_post_differs"] = post_diff
    out["C4_pass"] = bool(pre_same and post_diff)

    # --- C5: support-stability enforcement actually caps worst-case spectral radius
    A_unstable_test = A0.copy()
    Am_bad = np.zeros_like(Am)
    Am_bad[0] = np.eye(k) * 5.0
    Am_bad[1] = -np.eye(k) * 3.0
    A0e, Ame, s_shrink, w_before, w_after = i4mod.enforce_support_stability(
        A_unstable_test, Am_bad, np.array(J), U, 0.995)
    out["C5_shrink_factor"] = float(s_shrink)
    out["C5_worst_before"] = float(w_before)
    out["C5_worst_after"] = float(w_after)
    out["C5_pass"] = bool(w_before > 1.0 and w_after <= 0.995 + 1e-12 and 0.0 < s_shrink < 1.0)

    out["acceptance_pass"] = all(out[f"C{i}_pass"] for i in (1, 2, 3, 4, 5))
    ACCEPT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("acceptance:", {kk: out[kk] for kk in sorted(out) if kk.endswith("_pass")})
    return out


# ------------------------------------------------------------------ pilot / cell workers

def action_cell(seed: int, interaction: bool, out_path: str) -> dict:
    """Worker entry: run one simulation cell and write its ledger (parallelizable)."""
    cfg = emcfg_m71()
    jb = 20261216
    r = run_one_sim_cell(seed, interaction, cfg, jb)
    r["schema"] = "magi_hg.m7_2.cell.v1"
    Path(out_path).write_text(json.dumps(r, indent=1, sort_keys=True) + "\n")
    print(f"cell seed={seed} interaction={interaction}: E_AofU={r['E_AofU']:+.5f} "
          f"am_err={r['am_rel_fro_err']} corr_min={min(r['subspace_abs_corr']):.3f}", flush=True)
    return r


def action_pilot(seeds_power=(55700, 55701), seeds_spec=(55702, 55703, 55704, 55705)) -> dict:
    """Aggregate pre-freeze calibration cells into the pilot ledger.

    Cells must have been produced beforehand by parallel `cell` workers; this
    action only aggregates and archives.  Pure synthetic, fixed seeds, no
    cohort contact; frozen thresholds are chosen FROM this evidence (M6-3
    precedent) before the protocol SHA is pinned.
    """
    cells = {}
    for seed in seeds_power:
        cells[f"power_{seed}"] = json.loads((ROOT / f"results/magi_hg/m72_cell_power_{seed}.json").read_text())
    for seed in seeds_spec:
        cells[f"spec_{seed}"] = json.loads((ROOT / f"results/magi_hg/m72_cell_spec_{seed}.json").read_text())
    out = {"schema": "magi_hg.m7_2.pilot.v1",
           "generated_at_utc": datetime.now(timezone.utc).isoformat(),
           "note": "pre-freeze calibration; thresholds chosen from this evidence before freeze",
           "cells": cells}
    for key, r in cells.items():
        print(f"pilot {key}: E_AofU={r['E_AofU']:+.5f} "
              f"corr={min(r['subspace_abs_corr']):.3f} am_err={r['am_rel_fro_err']} "
              f"worst_sr={r['support_worst_spectral']:.3f}", flush=True)
    PILOT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


# ------------------------------------------------------------------ frozen gate

def action_simgate() -> dict:
    proto = load_protocol()
    g = proto["dual_simulation_gate"]
    cells = {}
    for seed in g["power_seeds"]:
        cells[f"power_{seed}"] = json.loads((ROOT / f"results/magi_hg/m72_cell_power_{seed}.json").read_text())
    for seed in g["specificity_seeds"]:
        cells[f"spec_{seed}"] = json.loads((ROOT / f"results/magi_hg/m72_cell_spec_{seed}.json").read_text())
    cr = g["criteria"]
    # power: interaction truth — median benefit over power seeds, worst recovery, stability
    pw_cells = [cells[f"power_{s}"] for s in g["power_seeds"]]
    pw = pw_cells[0]
    power_es = [c["E_AofU"] for c in pw_cells]
    power_benefit_median = float(np.median(power_es))
    power_benefit_pass = bool(power_benefit_median <= float(cr["power_benefit"]["power_benefit_max_e"]))
    power_recovery_worst = float(max(max(c["am_rel_fro_err"]) for c in pw_cells))
    power_recovery_pass = bool(power_recovery_worst <= float(cr["power_recovery"]["power_am_rel_fro_max"]))
    latent_pass = bool(sum(c >= float(cr["latent_recovery"]["min_subspace_abs_corr"]) for c in pw["subspace_abs_corr"])
                       >= int(cr["latent_recovery"]["min_recovered_dims"]))
    support_pass = all(c["support_worst_spectral"] < 1.0 for c in cells.values())
    # specificity: additive truth — phantom bounded
    spec_es = [cells[f"spec_{s}"]["E_AofU"] for s in g["specificity_seeds"]]
    spec_median = float(np.median(spec_es))
    spec_worst = float(min(spec_es))
    spec_pass = bool(spec_median >= float(cr["specificity"]["specificity_median_min_e"])
                     and spec_worst >= float(cr["specificity"]["specificity_worst_min_e"]))
    # determinism: one repeated fit bitwise
    cfg = emcfg(proto)
    jb = int(proto["estimation"]["jitter_seed_base"])
    seed0 = g["power_seeds"][0]
    truth = make_truth(seed0, 4, 60, True)
    U_z = sim_inputs(TOT_BINS, seed0)
    Y, _z = simulate_inputdep_plds(truth, U_z, TOT_BINS, DT, seed0 + 1)
    Yfit = Y[:FIT_BINS].astype(np.float64)
    Ufit = U_z[:FIT_BINS]
    ra = fit_plds_inputdep(Yfit, Ufit, 4, DT, J_CHANNELS, cfg, np.random.default_rng(jb + 1))
    rb = fit_plds_inputdep(Yfit, Ufit, 4, DT, J_CHANNELS, cfg, np.random.default_rng(jb + 1))
    det_pass = all(np.array_equal(ra["params"][kk], rb["params"][kk]) for kk in ("A", "Am", "B", "Q", "C", "b")) \
        and ra["fit_loglik_laplace"] == rb["fit_loglik_laplace"]
    # pmf normalization
    pmf = predictive_pmf_inputdep(ra["z_mean"][-1], ra["z_var"][-1], U_z[FIT_BINS - 1],
                                  make_sim_rollout_fn(U_z)(FIT_BINS),
                                  {**ra["params"], "dt": DT}, 1, N_GRID_MAX, seed0 + 3, 32)
    pmf = np.asarray(pmf)
    pmf_pass = bool(np.allclose(pmf[0].sum(axis=1), 1.0, atol=1e-9))

    checks = {"power_benefit": power_benefit_pass, "power_recovery": power_recovery_pass,
              "latent_recovery": latent_pass, "support_stability": support_pass,
              "specificity": spec_pass, "determinism": det_pass, "pmf_normalization": pmf_pass}
    out = {"schema": "magi_hg.m7_2.simgate.v1", "protocol_sha256": PROTOCOL["sha256"],
           "generated_at_utc": datetime.now(timezone.utc).isoformat(),
           "checks": checks, "gate_pass": all(checks.values()),
           "power_E_AofU": power_es, "power_benefit_median": power_benefit_median,
           "power_recovery_worst": power_recovery_worst,
           "oracle_ceiling_E_AofU": {f"power_{s}": cells[f"power_{s}"].get("E_AofU_oracle_ceiling") for s in g["power_seeds"]},
           "power_cell": pw, "specificity_E_AofU": spec_es,
           "specificity_median": spec_median, "specificity_worst": spec_worst,
           "cells": cells}
    GATE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("simgate: gate_pass =", out["gate_pass"], checks, flush=True)
    print(f"  power median E_AofU {power_benefit_median:+.5f} recovery_worst {power_recovery_worst:.3f} | "
          f"spec median {spec_median:+.5f} worst {spec_worst:+.5f}", flush=True)
    return out


# ------------------------------------------------------------------ real-data fits (gated; not run this round)

def fit_one_animal(subject: str, proto: dict) -> dict:
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    animal = next(a for a in cust["animals"] if a["subject"] == subject)
    fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"]).astype(np.float64)
    F, _U, _meta = m70.load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
    panel = json.loads((ART / f"{subject}_i1_fit.json").read_text())
    mu_z = np.array(panel["standardize_mean"])
    sd_z = np.array(panel["standardize_std"])
    U_z = zscore_u(F, mu_z, sd_z)
    require(U_z.shape == (FIT_BINS, 7), "fit input rows wrong")
    cfg = emcfg(proto)
    jb = int(proto["estimation"]["jitter_seed_base"])
    fits4 = []
    for init_idx in range(int(proto["estimation"]["n_inits"])):
        fits4.append(fit_plds_inputdep(fit_counts, U_z, K, DT, J_CHANNELS, cfg,
                                       np.random.default_rng(jb + init_idx) if init_idx else None))
    res4 = max(fits4, key=lambda r: r["fit_loglik_laplace"])
    p = ART / f"{subject}_m72_i4_fit.npz"
    save = {kk: np.asarray(vv) for kk, vv in res4["params"].items() if kk != "J"}
    save["J"] = np.asarray(res4["params"]["J"])
    save["fit_loglik_laplace"] = np.float64(res4["fit_loglik_laplace"])
    save["em_iterations"] = np.int64(res4["em_iterations"])
    save["converged"] = np.bool_(res4["converged"])
    np.savez(p, **save)
    worst = support_spectral_max(res4["params"]["A"], res4["params"]["Am"],
                                 res4["params"]["J"], U_z)
    return {"i4": {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p),
                   "loglik": float(res4["fit_loglik_laplace"]),
                   "em_iterations": int(res4["em_iterations"]),
                   "converged": bool(res4["converged"]),
                   "support_worst_spectral": float(worst),
                   "spectral_radius_A0": float(np.abs(np.linalg.eigvals(res4["params"]["A"])).max()),
                   "shrink_events": sum(1 for e in res4["mstep_stability_log"]
                                        if e["am_shrink_factor"] < 0.999)}}


def action_fit(subject: str | None = None) -> dict:
    proto = load_protocol()
    require(GATE_OUT.is_file(), "simulation gate has not run")
    gate = json.loads(GATE_OUT.read_text())
    require(gate["gate_pass"] and gate["protocol_sha256"] == PROTOCOL["sha256"],
            "dual simulation gate not passed — real-data fits are forbidden")
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    subjects = [a["subject"] for a in cust["animals"] if a.get("custodian_pass")]
    if subject:
        subjects = [s for s in subjects if s == subject]
        s = subjects[0]
        dest = ROOT / f"results/magi_hg/m7_2_fit_{s}.json"
        if dest.is_file():
            print(f"fit {s}: ledger exists, skipping")
            return json.loads(dest.read_text())
        arms = fit_one_animal(s, proto)
        row = {"schema": "magi_hg.m7_2.fit_row.v1", "protocol_sha256": PROTOCOL["sha256"],
               "simgate_sha256": sha256_file(GATE_OUT),
               "fit_at_utc": datetime.now(timezone.utc).isoformat(), "subject": s, "arms": arms}
        dest.write_text(json.dumps(row, indent=1, sort_keys=True) + "\n")
        print(f"fit {s}: i4 ll={arms['i4']['loglik']:.1f} rhoA0={arms['i4']['spectral_radius_A0']:.4f} "
              f"worst={arms['i4']['support_worst_spectral']:.4f}", flush=True)
        return row
    rows, missing = [], []
    for s in subjects:
        dest = ROOT / f"results/magi_hg/m7_2_fit_{s}.json"
        if dest.is_file():
            row = json.loads(dest.read_text())
            require(row["protocol_sha256"] == PROTOCOL["sha256"], f"{s} fit protocol drift")
            rows.append({"subject": s, "arms": row["arms"]})
        else:
            missing.append(s)
    require(not missing, f"missing per-subject fit ledgers: {missing}")
    out = {"schema": "magi_hg.m7_2.fit.v1", "protocol_sha256": PROTOCOL["sha256"],
           "simgate_sha256": sha256_file(GATE_OUT),
           "fit_at_utc": datetime.now(timezone.utc).isoformat(), "animals": rows}
    FIT_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("fit ledger aggregated:", len(rows), "animals")
    return out


def load_m72_params(subject: str) -> dict:
    z = np.load(ART / f"{subject}_m72_i4_fit.npz")
    return {kk: z[kk] for kk in z.files if kk in ("A", "Am", "J", "B", "Q", "C", "b", "mu0", "V0")}


def load_m71_params(subject: str, arm: str) -> dict:
    z = np.load(ART / f"{subject}_m71_{arm}_fit.npz")
    return {kk: z[kk] for kk in z.files if kk in ("A", "B", "Q", "C", "b", "mu0", "V0")}


def action_score() -> dict:
    proto = load_protocol()
    require(FIT_OUT.is_file(), "fit ledger missing")
    fitdoc = json.loads(FIT_OUT.read_text())
    require(fitdoc["protocol_sha256"] == PROTOCOL["sha256"], "fit ledger protocol drift")
    cust = json.loads((ROOT / "results/magi_hg/m7_v1_custodian.json").read_text())
    fit_subjects = {a["subject"] for a in fitdoc["animals"]}
    rows = []
    for animal in cust["animals"]:
        if not animal.get("custodian_pass"):
            continue
        subject = animal["subject"]
        if subject not in fit_subjects:
            continue
        fit_counts = np.load(ROOT / animal["artifacts"]["fit_counts"]["path"])
        eval_counts = np.load(ROOT / animal["artifacts"]["eval_counts"]["path"])
        counts = np.vstack([fit_counts, eval_counts])
        F_fit, _U1, _m1 = m70.load_inputs(ROOT / animal["artifacts"]["fit_inputs"]["path"])
        F_eval, _U2, meta = m70.load_inputs(ROOT / animal["artifacts"]["eval_inputs"]["path"])
        panel = json.loads((ART / f"{subject}_i1_fit.json").read_text())
        mu_z = np.array(panel["standardize_mean"])
        sd_z = np.array(panel["standardize_std"])
        F_full = np.vstack([F_fit, F_eval])
        require(F_full.shape[0] == TOT_BINS, "concatenated feature rows wrong")
        U_z = zscore_u(F_full, mu_z, sd_z)
        fitrec = next(a for a in fitdoc["animals"] if a["subject"] == subject)
        p = ROOT / fitrec["arms"]["i4"]["path"]
        require(sha256_file(p) == fitrec["arms"]["i4"]["sha256"], f"{subject}/i4 fit SHA mismatch")
        params_i4 = load_m72_params(subject)
        params_i3 = load_m71_params(subject, "i3")
        F_eval_m = F_full[FIT_BINS:]
        origin_meta = meta["origins"]
        require(len(origin_meta) == N_ORIGINS, "origin count mismatch")

        def rollout_fn(oi):
            obin_rel = origin_meta[oi]["origin_bin"] - FIT_BINS
            fro = m70.rollout_rows(origin_meta[oi], F_eval_m[obin_rel], HORIZON_BINS)
            Zro = (fro - mu_z) / sd_z
            return Zro[:, :7]

        sp = score_pair_i34(counts, U_z, params_i3, params_i4, rollout_fn)
        rows.append({"subject": subject, "R_I3": sp["R_I3"], "R_I4": sp["R_I4"],
                     "E_AofU": sp["E_AofU"], "cap_hits": sp["cap_hits"],
                     "n_scored_bins": sp["n_scored_bins"],
                     "support_worst_spectral": fitrec["arms"]["i4"]["support_worst_spectral"]})
        print(f"score {subject}: E_AofU={sp['E_AofU']:+.5f}", flush=True)
    import scipy.stats as sst
    deltas = [r["E_AofU"] for r in rows]
    out = {"schema": "magi_hg.m7_2.score.v1", "protocol_sha256": PROTOCOL["sha256"],
           "scored_at_utc": datetime.now(timezone.utc).isoformat(), "animals": rows,
           "endpoint": {"name": "E_AofU = R(I4) - R(I3)",
                        "per_animal": {r["subject"]: r["E_AofU"] for r in rows},
                        "mean": float(np.mean(deltas)),
                        "negative_count": sum(1 for x in deltas if x < 0),
                        "wilcoxon_exact_negative_p": float(
                            sst.wilcoxon(deltas, alternative="less", method="exact").pvalue)},
           "scored": False, "promotion": "none"}
    SCORE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("score: E_AofU mean", round(out["endpoint"]["mean"], 5),
          "neg", out["endpoint"]["negative_count"], "/", len(rows),
          "p =", round(out["endpoint"]["wilcoxon_exact_negative_p"], 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["accept", "cell", "pilot", "simgate", "fit", "score"])
    ap.add_argument("--subject", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--interaction", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.action == "accept":
        action_accept()
    elif args.action == "cell":
        require(args.seed is not None and args.out is not None, "cell needs --seed and --out")
        action_cell(args.seed, bool(args.interaction), args.out)
    elif args.action == "pilot":
        action_pilot()
    elif args.action == "simgate":
        action_simgate()
    elif args.action == "fit":
        action_fit(args.subject)
    elif args.action == "score":
        action_score()


if __name__ == "__main__":
    main()
