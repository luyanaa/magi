"""Control Card C7: clean (inner-only) redesign of the dt=1 aligned generator, unified calibration estimators, and Ito/FP self-consistency audit.

Pre-registered design: C7_DESIGN.zh-CN.md. C7 never modifies C0-C6 results or operator archives.
Stage `inner`: select the semigroup-alignment family strictly on inner.val (no outer-test metric is read).
Stage `test`: score the selected design once on the outer test, and run the E2 (calibration estimators) and E3 (Ito/FP consistency) diagnostics.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c5_ito_consistent_state_card as h6_c5
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_late_path_replication_card as h6_late

DEFAULT_INNER_SCAN = ROUND_DIR / "c7_inner_design_scan.json"
DEFAULT_C7_RESULTS = ROUND_DIR / "c7_clean_redesign_results.json"
C7_MODELS_DIR = ROUND_DIR / "c7_models"

H = h6_core.H
FAMILIES: tuple[tuple[str, bool, bool], ...] = (
    ("sto_frozen", True, True),
    ("sto_free", True, False),
    ("det_frozen", False, True),
    ("det_free", False, False),
)
N_GRID = (0, 30, 60)
INNER_DRAWS = 8
MACRO_DRAWS = 128   # per block -> K = 256
FINE_DRAWS = 64     # per block -> K = 128
ESTIMATORS = ("fixed", "ps", "lw")
JITTER = 1e-5
TIE_TOL = 1e-9


# --------------------------------------------------------------------------------------
# dt=1 aligned generator with explicit (stochastic, freeze_rbf) switches
# --------------------------------------------------------------------------------------
def _reestimate_noise_model(
    out_mdl: dict[str, Any],
    *,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    cal_cycles: Sequence[int],
    first_frame: float,
    half_period: float,
    min_origin: int,
    lam_diff: float,
) -> dict[str, Any]:
    new_rbf = out_mdl["rbf_model"]
    t_fit, _, w_fit = h6_c5._balanced_frame_indices_and_weights(edges, fit_cycles, min_frame=min_origin, max_frame_offset=1)
    t_cal, cids_cal, _ = h6_c5._balanced_frame_indices_and_weights(edges, cal_cycles, min_frame=min_origin, max_frame_offset=1)
    v_all = np.zeros_like(s_arr)
    v_all[5:] = (s_arr[5:] - s_arr[:-5]) / 5.0
    z_f = np.column_stack((s_arr[t_fit], v_all[t_fit], h6_c5.fine_driver_features(u_nom, t_fit, first_frame, half_period)))
    mu_f = (
        out_mdl["b_lin_rate"][None, :] + z_f[:, :3] @ out_mdl["A_lin_rate"].T + z_f[:, 3:6] @ out_mdl["B_vel_rate"].T
        + z_f[:, 6:] @ out_mdl["G_drv_rate"].T + h6_c4.eval_bounded_rbf_np(new_rbf, z_f)
    )
    e_f = (s_arr[t_fit + 1] - s_arr[t_fit]) - mu_f
    q_rate_fit = h6_core.b1_core._require_spd((e_f.T @ (w_fit[:, None] * e_f)) + 1e-6 * np.eye(3), "c7_aligned_dt1_qf")
    diff_model = h6_c4.fit_bounded_heteroskedastic_diff(z_f, w_fit, e_f, q_rate_fit, float(lam_diff), new_rbf, state_dim=3)

    z_c = np.column_stack((s_arr[t_cal], v_all[t_cal], h6_c5.fine_driver_features(u_nom, t_cal, first_frame, half_period)))
    mu_c = (
        out_mdl["b_lin_rate"][None, :] + z_c[:, :3] @ out_mdl["A_lin_rate"].T + z_c[:, 3:6] @ out_mdl["B_vel_rate"].T
        + z_c[:, 6:] @ out_mdl["G_drv_rate"].T + h6_c4.eval_bounded_rbf_np(new_rbf, z_c)
    )
    res_c = (s_arr[t_cal + 1] - s_arr[t_cal]) - mu_c
    m_c = h6_c4.eval_diff_mult_np(diff_model, z_c, new_rbf)
    chol_q = np.linalg.cholesky(q_rate_fit)
    wh_c = np.linalg.solve(chol_q, res_c.T).T
    quad_c = np.einsum("ij,ij->i", wh_c, wh_c) / m_c
    ldet_c = 2.0 * float(np.sum(np.log(np.diag(chol_q)))) + 3.0 * np.log(m_c)
    best_t: tuple[float, float, float] | None = None
    for temp in h6_late.TEMPERATURE_GRID:
        nll_t = 0.5 * (3.0 * math.log(2.0 * math.pi) + ldet_c + 3.0 * math.log(float(temp)) + quad_c / float(temp))
        sc = float(h6_core.b1_pipeline._cycle_equal_mean(nll_t, cids_cal, cal_cycles))
        cnd = (sc, abs(math.log(float(temp))), float(temp))
        if best_t is None or cnd < best_t:
            best_t = cnd
    assert best_t is not None
    out_mdl["diff_model"] = diff_model
    out_mdl["q_rate_fit"] = q_rate_fit
    out_mdl["t_1step"] = float(best_t[2])
    out_mdl["q_rate_1step"] = h6_core.b1_core._require_spd(float(best_t[2]) * q_rate_fit, "c7_aligned_dt1_q1s")
    return out_mdl


def fit_dt1_variant(
    *,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    cal_cycles: Sequence[int],
    first_frame: float,
    half_period: float,
    min_origin: int,
    lam_nl: float,
    lam_diff: float,
    n_align_steps: int,
    stochastic: bool,
    freeze_rbf: bool,
    seed: int = 2026,
) -> dict[str, Any]:
    """dt=1 rate generator aligned to the 29-step semigroup target.

    stochastic=True : 2 antithetic pairs of process noise per origin (Fokker-Planck ensemble mean + 0.02 * ensemble variance at t+29).
    stochastic=False: single noiseless path (deterministic ODE alignment).
    freeze_rbf=True : only (A, B, G, b) move; False: the RBF weights also move with an L2 penalty 5e-3.
    """
    mdl = h6_c5.fit_fine_step_rate_sde(
        s_arr=s_arr, u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, cal_cycles=cal_cycles,
        first_frame=first_frame, half_period=half_period, min_origin=min_origin,
        dt_train=1, lam_nl=float(lam_nl), lam_diff=float(lam_diff), lam_lin=h6_c5.FINE_LIN_RIDGE,
    )
    if int(n_align_steps) <= 0:
        return {**mdl, "n_align_steps": 0}

    orig_fit1, _, w_fit1 = h6_c2.enumerate_guarded_origins(edges, fit_cycles, future_offset=2 * H, min_origin=min_origin)
    max_fit_t = int(np.max(orig_fit1)) + H + 1
    edrv_all = torch.as_tensor(
        h6_c5.fine_driver_features(u_nom, np.arange(0, max_fit_t + 1, dtype=np.int64), first_frame, half_period), dtype=torch.float32
    )
    rbf = mdl["rbf_model"]
    t_zm = torch.as_tensor(rbf["z_mean"], dtype=torch.float32)
    t_zs = torch.as_tensor(rbf["z_scale"], dtype=torch.float32)
    t_ct = torch.as_tensor(rbf["centers"], dtype=torch.float32)
    t_ct_T = t_ct.T.contiguous()
    t_ct_sq = (t_ct * t_ct).sum(-1).unsqueeze(0)
    ell2 = float(rbf["ell"]) ** 2
    t_pm = torch.as_tensor(rbf["phi_mean"], dtype=torch.float32)
    t_cl = torch.as_tensor(rbf["clip_scale"], dtype=torch.float32)
    has_nl = bool(float(rbf["lam_nl"]) != math.inf and np.any(rbf["w_nl"] != 0.0))

    t_A = torch.nn.Parameter(torch.as_tensor(mdl["A_lin_rate"], dtype=torch.float32))
    t_B = torch.nn.Parameter(torch.as_tensor(mdl["B_vel_rate"], dtype=torch.float32))
    t_G = torch.nn.Parameter(torch.as_tensor(mdl["G_drv_rate"], dtype=torch.float32))
    t_b = torch.nn.Parameter(torch.as_tensor(mdl["b_lin_rate"], dtype=torch.float32))
    params = [t_A, t_B, t_G, t_b]
    move_rbf = bool(has_nl and not freeze_rbf)
    if move_rbf:
        t_wnl: Any = torch.nn.Parameter(torch.as_tensor(rbf["w_nl"], dtype=torch.float32))
        params.append(t_wnl)
    else:
        t_wnl = torch.as_tensor(rbf["w_nl"], dtype=torch.float32)

    s_init = torch.as_tensor(np.stack([s_arr[orig_fit1 - lag] for lag in range(6)], axis=1), dtype=torch.float32)
    orig_t = torch.as_tensor(orig_fit1, dtype=torch.long)
    w_t = torch.as_tensor(w_fit1, dtype=torch.float32)
    tgt15 = torch.as_tensor(s_arr[orig_fit1 + 15], dtype=torch.float32)
    tgt29 = torch.as_tensor(s_arr[orig_fit1 + H], dtype=torch.float32)

    A0, B0, G0 = t_A.detach().clone(), t_B.detach().clone(), t_G.detach().clone()
    n_orig = int(s_init.shape[0])
    n_fp = 4 if stochastic else 1
    if stochastic:
        chol_q = torch.as_tensor(np.linalg.cholesky(mdl["q_rate_1step"]), dtype=torch.float32)
        rng_t = torch.Generator().manual_seed(int(seed))
        half_eps = torch.randn((n_orig, 2, H, 3), generator=rng_t, dtype=torch.float32)
        eps_fp = torch.cat((half_eps, -half_eps), dim=1) @ chol_q.T
    else:
        eps_fp = torch.zeros((n_orig, 1, H, 3), dtype=torch.float32)
    opt = torch.optim.Adam(params, lr=5e-4)

    for _ in range(int(n_align_steps)):
        opt.zero_grad()
        buf = [s_init[:, lag : lag + 1, :].expand(n_orig, n_fp, 3).reshape(n_orig * n_fp, 3) for lag in range(6)]
        loss = torch.tensor(0.0, dtype=torch.float32)
        for sf in range(H):
            cur = buf[0]
            vel = (buf[0] - buf[5]) / 5.0
            drv = edrv_all[orig_t + sf].unsqueeze(1).expand(n_orig, n_fp, 10).reshape(n_orig * n_fp, 10)
            drift = cur @ t_A.T + vel @ t_B.T + drv @ t_G.T + t_b
            if has_nl:
                zs = (torch.cat((cur, vel, drv), dim=-1) - t_zm) / t_zs
                d2 = torch.clamp((zs * zs).sum(-1, keepdim=True) + t_ct_sq - 2.0 * (zs @ t_ct_T), min=0.0)
                psi = torch.exp(-0.5 * d2 / ell2) - t_pm
                drift = drift + t_cl * torch.tanh((psi @ t_wnl) / t_cl)
            nxt = cur + drift + eps_fp[:, :, sf, :].reshape(n_orig * n_fp, 3)
            buf = [nxt] + buf[:5]
            if sf == 14:
                pm15 = nxt.reshape(n_orig, n_fp, 3).mean(dim=1)
                loss = loss + 0.35 * (w_t[:, None] * (pm15 - tgt15) ** 2).sum()
            elif sf == 28:
                p29 = nxt.reshape(n_orig, n_fp, 3)
                pm29 = p29.mean(dim=1)
                loss = loss + 1.00 * ((w_t[:, None] * (pm29 - tgt29) ** 2).sum() + 0.02 * (w_t[:, None] * p29.var(dim=1, unbiased=False)).sum())
        reg = 1e-2 * ((t_A - A0) ** 2).sum() + 1e-2 * ((t_B - B0) ** 2).sum() + 1e-2 * ((t_G - G0) ** 2).sum()
        if move_rbf:
            reg = reg + 5e-3 * (t_wnl ** 2).sum()
        (loss + reg).backward()
        opt.step()

    with torch.no_grad():
        new_rbf = dict(rbf)
        if move_rbf:
            new_rbf["w_nl"] = t_wnl.cpu().numpy().astype(np.float64)
        out_mdl = dict(mdl)
        out_mdl["A_lin_rate"] = t_A.cpu().numpy().astype(np.float64)
        out_mdl["B_vel_rate"] = t_B.cpu().numpy().astype(np.float64)
        out_mdl["G_drv_rate"] = t_G.cpu().numpy().astype(np.float64)
        out_mdl["b_lin_rate"] = t_b.cpu().numpy().astype(np.float64)
        out_mdl["rbf_model"] = new_rbf
        out_mdl["n_align_steps"] = int(n_align_steps)
    return _reestimate_noise_model(
        out_mdl, s_arr=s_arr, u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, cal_cycles=cal_cycles,
        first_frame=first_frame, half_period=half_period, min_origin=min_origin, lam_diff=float(lam_diff),
    )


def _fold_spec(b1_proto: Mapping[str, Any], fold: int) -> Mapping[str, Any]:
    return [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]


# --------------------------------------------------------------------------------------
# E1: inner-only design scan
# --------------------------------------------------------------------------------------
def scan_inner_task(*, rec: Mapping[str, Any], b1_proto: Mapping[str, Any], fold: int) -> dict[str, Any]:
    """Score every (family, n_align_steps) on inner.val only; returns a table plus the inner lam_nl choice."""
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + H
    fs = _fold_spec(b1_proto, fold)
    in_fit_rng = list(fs["inner"]["fit_cycles"])
    in_cal_rng = list(fs["inner"]["calibration_cycles"])
    in_val_rng = list(fs["inner"]["validation_cycles"])

    in_sl = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_sl])
    x_in = chart_in.transform(y)
    s_in = h6_c5.compute_causal_huber_decomposition(x_in, in_sl, cycle_frames)["s"]
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    tgt_s_val = np.concatenate([s_in[iv6 + j * H] for j in (4, 5, 6)], axis=1)

    # inner lam_nl rule (identical to C6): deterministic ODE MSE of the unaligned dt=1 Ridge generator
    lam_nl = math.inf
    best_mse = 1e18
    for nl_cand in (0.02, 0.1, math.inf):
        m_chk = h6_c5.fit_fine_step_rate_sde(
            s_arr=s_in, u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, cal_cycles=in_cal_rng,
            first_frame=first_frame, half_period=half_period, min_origin=min_origin, dt_train=1, lam_nl=nl_cand, lam_diff=math.inf,
        )
        det = h6_c5._rollout_fine_sde_substeps(
            model=m_chk, s_arr=s_in, u_nom=u_nom, origins=iv6, first_frame=first_frame, half_period=half_period,
            macro_steps=6, mode="dt1", draws_per_block=1, kappa=1.0, record_id="in", fold=0, seed_stream="in", deterministic_only=True,
        )
        mse_c = h6_c4._cycle_equal_mse(tgt_s_val, det["ode_mean"][:, 9:18], ivc6, in_val_rng)
        if best_mse > mse_c:
            best_mse = mse_c
            lam_nl = float(nl_cand)

    table: dict[str, dict[str, Any]] = {}
    for fam, stoch, frozen in FAMILIES:
        table[fam] = {}
        for n_st in N_GRID:
            if n_st == 0 and fam != FAMILIES[0][0]:
                table[fam]["0"] = table[FAMILIES[0][0]]["0"]
                continue
            m_al = fit_dt1_variant(
                s_arr=s_in, u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, cal_cycles=in_cal_rng,
                first_frame=first_frame, half_period=half_period, min_origin=min_origin,
                lam_nl=lam_nl, lam_diff=math.inf, n_align_steps=n_st, stochastic=stoch, freeze_rbf=frozen,
            )
            roll = h6_c5._rollout_fine_sde_substeps(
                model=m_al, s_arr=s_in, u_nom=u_nom, origins=iv6, first_frame=first_frame, half_period=half_period,
                macro_steps=6, mode="dt1", draws_per_block=INNER_DRAWS, kappa=1.0, record_id="in", fold=0,
                seed_stream="in", antithetic=True,
            )
            sto = h6_c4._cycle_equal_mse(tgt_s_val, np.mean(roll["pooled"][:, :, 9:18], axis=1), ivc6, in_val_rng)
            det_mse = h6_c4._cycle_equal_mse(tgt_s_val, roll["ode_mean"][:, 9:18], ivc6, in_val_rng)
            table[fam][str(n_st)] = {"sto_mse": float(sto), "det_ode_mse": float(det_mse)}
            del roll
            gc.collect()
    return {"lam_nl": h6_c4._finite_or_none(lam_nl), "val_origin_count": int(iv6.size), "table": table}


def _pick_best_n(tv: Mapping[str, Any], fam: str) -> int:
    best_n, best_v = 0, float(tv["table"][fam]["0"]["sto_mse"])
    for n_st in N_GRID[1:]:
        v = float(tv["table"][fam][str(n_st)]["sto_mse"])
        if v < best_v - 1e-12:
            best_n, best_v = n_st, v
    return int(best_n)


def select_family(scan_tasks: Mapping[str, Any]) -> dict[str, Any]:
    """Pool scores across provided scan_tasks (caller is responsible for holding out test folds/animals)."""
    scores: dict[str, float] = {}
    for fam, _, _ in FAMILIES:
        per_fold = [min(float(v["sto_mse"]) for v in tv["table"][fam].values()) for tv in scan_tasks.values()]
        scores[fam] = float(np.mean(per_fold))
    best_fam = FAMILIES[0][0]
    for fam, _, _ in FAMILIES[1:]:
        if scores[fam] < scores[best_fam] - TIE_TOL:
            best_fam = fam
    chosen_n = {key: _pick_best_n(tv, best_fam) for key, tv in scan_tasks.items()}
    return {"family_scores": scores, "selected_family": best_fam, "n_align_steps_by_task": chosen_n}


def select_family_loocv(scan_tasks: Mapping[str, Any]) -> dict[str, Any]:
    """Leave-One-Animal-Out universal family selection (zero overlap with the held-out animal's Fold 1 & Fold 2 tests)."""
    animals = sorted({k.split("_fold_")[0] for k in scan_tasks})
    per_animal: dict[str, Any] = {}
    per_task: dict[str, Any] = {}
    for rid in animals:
        train_sub = {k: v for k, v in scan_tasks.items() if k.split("_fold_")[0] != rid}
        sel_r = select_family(train_sub)
        fam_r = sel_r["selected_family"]
        per_animal[rid] = {"selected_family": fam_r, "train_family_scores": sel_r["family_scores"]}
        for k, tv in scan_tasks.items():
            if k.split("_fold_")[0] == rid:
                per_task[k] = {"family": fam_r, "n_align_steps": _pick_best_n(tv, fam_r)}
    return {"per_animal": per_animal, "per_task": per_task}


def select_family_per_task(scan_tasks: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly task-local adaptive selection using only each task's own inner.val (zero cross-fold or cross-animal leakage)."""
    out: dict[str, Any] = {}
    for k, tv in scan_tasks.items():
        fam_scores = {fam: min(float(v["sto_mse"]) for v in tv["table"][fam].values()) for fam, _, _ in FAMILIES}
        best_fam = FAMILIES[0][0]
        for fam, _, _ in FAMILIES[1:]:
            if fam_scores[fam] < fam_scores[best_fam] - TIE_TOL:
                best_fam = fam
        out[k] = {"family": best_fam, "n_align_steps": _pick_best_n(tv, best_fam), "family_scores": fam_scores}
    return out


def run_inner_stage(output_path: Path = DEFAULT_INNER_SCAN) -> dict[str, Any]:
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()
    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C7 inner] {key}", flush=True)
            tasks[key] = scan_inner_task(rec=rec, b1_proto=b1_proto, fold=fold)
        del rec
        gc.collect()
    payload = {
        "schema": "omp.toyoshima.rollout_h6_c7_inner_design_scan.v1",
        "status": "ok",
        "loocv_selection": select_family_loocv(tasks),
        "per_task_adaptive_selection": select_family_per_task(tasks),
        "pooled_selection_legacy": select_family(tasks),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


# --------------------------------------------------------------------------------------
# Unified scoring pipeline (E2 / E3)
# --------------------------------------------------------------------------------------
def _per_origin_mu_cov(pool: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-origin particle mean and covariance (sample or Ledoit-Wolf), exactly as evaluate_particle_windows."""
    n, k, d = pool.shape
    mu = np.empty((n, d), dtype=np.float64)
    cov = np.empty((n, d, d), dtype=np.float64)
    eye = JITTER * np.eye(d, dtype=np.float64)[None, :, :]
    for start in range(0, n, 128):
        end = min(n, start + 128)
        blk = np.asarray(pool[start:end], dtype=np.float64)
        m = blk.mean(axis=1)
        cen = blk - m[:, None, :]
        c = np.einsum("nki,nkj->nij", cen, cen) / max(float(k) - 1.0, 1.0)
        if kind == "lw":
            c = h6_c4._ledoit_wolf_shrink_cov_batch(cen, np.einsum("nki,nkj->nij", cen, cen) / max(float(k), 1.0))
        mu[start:end] = m
        cov[start:end] = 0.5 * (c + np.swapaxes(c, 1, 2)) + eye
    return mu, cov


def _quad_logdet(res: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chol = np.linalg.cholesky(cov)
    if cov.ndim == 2:
        white = np.linalg.solve(chol, res.T).T
        logdet = np.full(res.shape[0], 2.0 * float(np.sum(np.log(np.diag(chol)))))
    else:
        white = np.linalg.solve(chol, res[:, :, None])[..., 0]
        logdet = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)
    return np.sum(white * white, axis=1), logdet


def _nll_cycle_equal(quad: np.ndarray, logdet: np.ndarray, tau: float, d: int, cids: np.ndarray, rng: Sequence[int]) -> float:
    nll = 0.5 * (d * math.log(2.0 * math.pi) + logdet + d * math.log(tau) + quad / tau)
    return float(h6_core.b1_pipeline._cycle_equal_mean(nll, cids, rng))


def _select_tau(quad: np.ndarray, logdet: np.ndarray, d: int, cids: np.ndarray, rng: Sequence[int]) -> tuple[float, float]:
    best: tuple[float, float, float] | None = None
    for temp in h6_c5.FINE_TEMP_GRID:
        sc = _nll_cycle_equal(quad, logdet, float(temp), d, cids, rng)
        cand = (sc, abs(math.log(float(temp))), float(temp))
        if best is None or cand < best:
            best = cand
    assert best is not None
    return float(best[2]), float(best[0])


def _es_cov90(pool: np.ndarray, tgt: np.ndarray, cids: np.ndarray, rng: Sequence[int], scale: float) -> tuple[float, float]:
    """Cycle-equal Energy Score and 90% marginal-interval coverage of particles whose deviations are scaled by sqrt(scale)."""
    n, k, d = pool.shape
    ka = k // 2
    es = np.empty(n, dtype=np.float64)
    cov90 = np.empty(n, dtype=np.float64)
    for start in range(0, n, 128):
        end = min(n, start + 128)
        blk = np.asarray(pool[start:end], dtype=np.float64)
        m = blk.mean(axis=1, keepdims=True)
        blk = m + math.sqrt(scale) * (blk - m)
        da, db = blk[:, :ka], blk[:, ka:]
        g = np.linalg.norm(da - tgt[start:end, None, :], axis=2) - 0.5 * np.linalg.norm(da - db, axis=2)
        es[start:end] = g.mean(axis=1)
        q = np.quantile(blk, [0.05, 0.95], axis=1)
        inside = (tgt[start:end] >= q[0]) & (tgt[start:end] <= q[1])
        cov90[start:end] = inside.astype(np.float64).mean(axis=1)
    return (
        float(h6_core.b1_pipeline._cycle_equal_mean(es, cids, rng)),
        float(h6_core.b1_pipeline._cycle_equal_mean(cov90, cids, rng)),
    )


def estimator_table(
    *,
    cal_pool: np.ndarray,
    cal_tgt: np.ndarray,
    cal_cids: np.ndarray,
    cal_rng: Sequence[int],
    tst_pool: np.ndarray,
    tst_tgt: np.ndarray,
    tst_cids: np.ndarray,
    tst_rng: Sequence[int],
) -> dict[str, Any]:
    """For each estimator: tau chosen on cal under that same estimator, then test NLL / ES / cov90 / S_E (W_46, 9D)."""
    d = int(tst_tgt.shape[1])
    mu_cal_ps, cov_cal_ps = _per_origin_mu_cov(cal_pool, "ps")
    mu_tst_ps, cov_tst_ps = _per_origin_mu_cov(tst_pool, "ps")
    res_cal = cal_tgt - mu_cal_ps
    res_tst = tst_tgt - mu_tst_ps
    se_tst = float(h6_core.b1_pipeline._cycle_equal_mean(np.sum(res_tst ** 2, axis=1), tst_cids, tst_rng))

    out: dict[str, Any] = {"trace_S_E": se_tst}
    # fixed pooled covariance (same family as Arm1_C1 / Arm3_C1)
    sigma_cal = 0.5 * (np.mean(cov_cal_ps, axis=0) + np.mean(cov_cal_ps, axis=0).T)
    q_c, l_c = _quad_logdet(res_cal, sigma_cal)
    tau, nll_cal = _select_tau(q_c, l_c, d, cal_cids, cal_rng)
    q_t, l_t = _quad_logdet(res_tst, sigma_cal)
    es, c90 = _es_cov90(tst_pool, tst_tgt, tst_cids, tst_rng, tau)
    out["fixed"] = {"tau": tau, "cal_nll": nll_cal, "test_nll": _nll_cycle_equal(q_t, l_t, tau, d, tst_cids, tst_rng), "es": es, "cov90": c90}
    for kind, name in (("ps", "ps"), ("lw", "lw")):
        mu_c, cov_c = (mu_cal_ps, cov_cal_ps) if kind == "ps" else _per_origin_mu_cov(cal_pool, "lw")
        mu_t, cov_t = (mu_tst_ps, cov_tst_ps) if kind == "ps" else _per_origin_mu_cov(tst_pool, "lw")
        q_c, l_c = _quad_logdet(cal_tgt - mu_c, cov_c)
        tau, nll_cal = _select_tau(q_c, l_c, d, cal_cids, cal_rng)
        q_t, l_t = _quad_logdet(tst_tgt - mu_t, cov_t)
        es, c90 = _es_cov90(tst_pool, tst_tgt, tst_cids, tst_rng, tau)
        out[name] = {"tau": tau, "cal_nll": nll_cal, "test_nll": _nll_cycle_equal(q_t, l_t, tau, d, tst_cids, tst_rng), "es": es, "cov90": c90}
        # raw (tau = 1) NLL, used by the self-check against evaluate_particle_windows
        out[name]["test_nll_tau1"] = _nll_cycle_equal(q_t, l_t, 1.0, d, tst_cids, tst_rng)
    return out


def horizon_curves(*, pool: np.ndarray, tgt24: np.ndarray, cids: np.ndarray, rng: Sequence[int], tau: float) -> dict[str, Any]:
    """Observed vs predicted second moments per macro horizon h = 1..8 (particle-mean error)."""
    n_steps = tgt24.shape[1] // 3
    cyc_list = list(range(int(rng[0]), int(rng[1])))
    mse, mse_c, tr_pred = [], [], []
    for h in range(n_steps):
        blk = np.asarray(pool[:, :, 3 * h : 3 * (h + 1)], dtype=np.float64)
        pm = blk.mean(axis=1)
        tr_i = blk.var(axis=1, ddof=1).sum(axis=1)
        err = tgt24[:, 3 * h : 3 * (h + 1)] - pm
        mse.append(float(h6_core.b1_pipeline._cycle_equal_mean(np.sum(err ** 2, axis=1), cids, rng)))
        cen = err.copy()
        for c in cyc_list:
            idx = cids == c
            if np.any(idx):
                cen[idx] = err[idx] - err[idx].mean(axis=0)
        mse_c.append(float(h6_core.b1_pipeline._cycle_equal_mean(np.sum(cen ** 2, axis=1), cids, rng)))
        tr_pred.append(float(h6_core.b1_pipeline._cycle_equal_mean(tr_i, cids, rng)))
    hs = np.log(np.arange(1, n_steps + 1, dtype=np.float64))
    mse_a, mse_c_a, tr_a = np.asarray(mse), np.asarray(mse_c), np.asarray(tr_pred)
    r_raw = mse_a / tr_a
    r_c_raw = mse_c_a / tr_a
    r_c_cal = mse_c_a / (float(tau) * tr_a)
    return {
        "mse_h": mse, "mse_centered_h": mse_c, "pred_trace_h": tr_pred,
        "R_h_raw": r_raw.tolist(), "Rc_h_raw": r_c_raw.tolist(), "Rc_h_tau_cal": r_c_cal.tolist(),
        "mean_abs_log_Rc_tau_cal": float(np.mean(np.abs(np.log(r_c_cal)))),
        "growth_exponent_pred_trace": float(np.polyfit(hs, np.log(tr_a), 1)[0]),
        "growth_exponent_obs_centered": float(np.polyfit(hs, np.log(mse_c_a), 1)[0]),
        "tau_used": float(tau),
    }


def simulate_var2_particles(
    *,
    z5: Mapping[str, np.ndarray],
    s_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    steps: int,
    draws_per_block: int,
    record_id: str,
    fold: int,
    model_tag: str,
    seed_stream: str,
    chunk: int = 64,
) -> dict[str, np.ndarray]:
    """VAR(2) at the macro step as particles: s_{k+1} = b + A s_k + B s_{k-1} + G d_k + L eps (L L^T = var_s_Q_1step), kappa = 1."""
    A, B, G, b = (np.asarray(z5[k], dtype=np.float64) for k in ("var_s_A", "var_s_B", "var_s_G", "var_s_b"))
    chol = np.linalg.cholesky(np.asarray(z5["var_s_Q_1step"], dtype=np.float64) + 1e-12 * np.eye(3))
    drv_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, origins + j * H, H, first_frame, half_period) for j in range(steps)], axis=0
    )
    k_tot = 2 * int(draws_per_block)
    n = int(origins.size)
    pooled = np.empty((n, k_tot, steps * 3), dtype=np.float32)
    ode = np.empty((n, steps * 3), dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        orig_c = origins[start:end]
        noises = h6_c4._draw_paired_block_noise(
            steps=steps, orig_c=orig_c, draws_per_block=draws_per_block, d_state=3, record_id=record_id, fold=fold,
            model_tag=model_tag, seed_stream=seed_stream, antithetic=True,
        )
        c_n = end - start
        cur = np.broadcast_to(s_all[orig_c][:, None, :], (c_n, k_tot, 3)).copy()
        prv = np.broadcast_to(s_all[orig_c - H][:, None, :], (c_n, k_tot, 3)).copy()
        cur_o, prv_o = s_all[orig_c].copy(), s_all[orig_c - H].copy()
        for j in range(steps):
            g = drv_steps[j, start:end] @ G.T + b[None, :]
            nxt = cur @ A.T + prv @ B.T + g[:, None, :] + noises[j].astype(np.float64) @ chol.T
            nxt_o = cur_o @ A.T + prv_o @ B.T + g
            pooled[start:end, :, 3 * j : 3 * (j + 1)] = nxt
            ode[start:end, 3 * j : 3 * (j + 1)] = nxt_o
            prv, cur = cur, nxt
            prv_o, cur_o = cur_o, nxt_o
    return {"pooled": pooled, "ode_mean": ode}


# --------------------------------------------------------------------------------------
# Task evaluation (stage `test`)
# --------------------------------------------------------------------------------------
def _split_eval_pool(pooled: np.ndarray, step_cols: slice) -> np.ndarray:
    return pooled[:, :, step_cols]


def evaluate_c7_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c4_task: Mapping[str, Any],
    c5_task: Mapping[str, Any],
    c6_task: Mapping[str, Any],
    fold: int,
    inner: Mapping[str, Any],
    family: str,
    n_align: int,
    models_dir: Path = C7_MODELS_DIR,
) -> dict[str, Any]:
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + H
    stoch, frozen = [(s, f) for (nm, s, f) in FAMILIES if nm == family][0]

    with np.load(h6_core.ROOT / c4_task["operator_archive"]["path"], allow_pickle=False) as z4_f:
        z4 = {k: z4_f[k] for k in z4_f.files}
    with np.load(h6_core.ROOT / c5_task["operator_archive"]["path"], allow_pickle=False) as z5_f:
        z5 = {k: z5_f[k] for k in z5_f.files}
    fs = _fold_spec(b1_proto, fold)
    fin_fit_rng = list(fs["final"]["fit_cycles"])
    fin_cal_rng = list(fs["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    chart_fin = h6_core.b1_core.PCAChart(z5["pca_mean"], z5["pca_scale"], z5["pca_components"], z5["pca_eigenvalues"], int(rec["channels"]))
    x_fin = chart_fin.transform(y)
    fin_fit_slice = slice(int(edges[0]), int(edges[fin_fit_rng[1]]))
    huber_fin = h6_c5.compute_causal_huber_decomposition(x_fin, fin_fit_slice, cycle_frames)
    s_fin, o_fin = huber_fin["s"], huber_fin["o"]

    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * H, min_origin=min_origin)
    orig_cal6, cids_cal6, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    test_origins = z5["common_test_origins"]
    test_cids = z5["common_test_cycle_ids"]

    tgt_x_cal = np.concatenate([x_fin[orig_cal6 + j * H] for j in (4, 5, 6)], axis=1)
    tgt_s_cal = np.concatenate([s_fin[orig_cal6 + j * H] for j in (4, 5, 6)], axis=1)
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    tgt_s_24 = np.concatenate([s_fin[test_origins + (j + 1) * H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    s_targets_by_win = {w: tgt_s_24[:, s0:s1] for w, (s0, s1) in h6_c6.WINDOWS.items()}
    w46 = slice(9, 18)

    _, cov_o18 = h6_c5.fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"], orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_core.MACRO_STEPS,
    )
    _, cov_o24 = h6_c5.fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"], orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_late.STRESS_STEPS,
    )
    c4_op = h6_c6._load_c4_semi_from_npz(z4)
    c5_op = h6_c6._load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29")

    def _pack(cal_pool: np.ndarray, tst_pool: np.ndarray, tgt_cal: np.ndarray, tgt_tst24: np.ndarray) -> dict[str, Any]:
        return estimator_table(
            cal_pool=cal_pool[:, :, w46], cal_tgt=tgt_cal, cal_cids=cids_cal6, cal_rng=fin_cal_rng,
            tst_pool=tst_pool[:, :, w46], tst_tgt=tgt_tst24[:, w46], tst_cids=test_cids, tst_rng=fin_tst_rng,
        )

    # ------------------------------ E2: original-space arms (kappa = 1 particles) ------------------------------
    sde_raw_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
        rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    sde_hub_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c5_op["A"], B_lin=c5_op["B"], G_lin=c5_op["G"], b_lin=c5_op["b"],
        rbf_model=c5_op["rbf"], diff_model=c5_op["diff"], Q_1step=c5_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    alpha_3d = float(c6_task["inner_selection"]["alpha_3d"])
    e2: dict[str, Any] = {}
    self_check: dict[str, float] = {}
    for arm in ("C4_raw_k1", "Gated_SlowFast_k1"):
        if arm == "C4_raw_k1":
            cal = h6_c4.rollout_macro_controlled_sde_particles(
                sde=sde_raw_k1, state_all=x_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period,
                steps=h6_core.MACRO_STEPS, draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_raw",
                seed_stream="cal", eval_dim=3, antithetic=True,
            )
            tst = h6_c4.rollout_macro_controlled_sde_particles(
                sde=sde_raw_k1, state_all=x_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
                steps=h6_late.STRESS_STEPS, draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_raw",
                seed_stream="tst", eval_dim=3, antithetic=True,
            )
        else:
            cal = h6_c6._correlated_blend_rollout(
                sde_raw=sde_raw_k1, x_fin=x_fin, sde_hub=sde_hub_k1, hub_state_arr=s_fin, o0=o_fin[orig_cal6], s0=s_fin[orig_cal6],
                thr=huber_fin["thr"], alpha_hub=huber_fin["alpha"], cov_o_full=cov_o18, kappa_blend=1.0, alpha_blend=alpha_3d,
                u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
                draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_gated", seed_stream="cal", antithetic=True,
            )
            tst = h6_c6._correlated_blend_rollout(
                sde_raw=sde_raw_k1, x_fin=x_fin, sde_hub=sde_hub_k1, hub_state_arr=s_fin, o0=o_fin[test_origins], s0=s_fin[test_origins],
                thr=huber_fin["thr"], alpha_hub=huber_fin["alpha"], cov_o_full=cov_o24, kappa_blend=1.0, alpha_blend=alpha_3d,
                u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
                draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_gated", seed_stream="tst", antithetic=True,
            )
        e2[arm] = _pack(cal["pooled"], tst["pooled"], tgt_x_cal, tgt_x_24)
        if arm == "C4_raw_k1":
            # self-check against evaluate_particle_windows (Ledoit-Wolf, tau = 1) on W_46
            ref = h6_c4.evaluate_particle_windows(
                draws_a=tst["draws_a"], draws_b=tst["draws_b"], ode_mean=tst["ode_mean"],
                targets_by_win={w: tgt_x_24[:, s0:s1] for w, (s0, s1) in h6_c6.WINDOWS.items()},
                origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
            )["W_46"]["cycle_equal_summary"]
            es1, c901 = _es_cov90(tst["pooled"][:, :, w46], tgt_x_24[:, w46], test_cids, fin_tst_rng, 1.0)
            self_check = {
                "nll_lw_tau1_abs_diff": abs(e2[arm]["lw"]["test_nll_tau1"] - float(ref["calibration"]["nll_mean"])),
                "es_abs_diff": abs(es1 - float(ref["es_mean"])),
                "cov90_abs_diff": abs(c901 - float(ref["calibration"]["coverage_90"])),
                "S_E_abs_diff": abs(e2[arm]["trace_S_E"] - float(ref["mean_error"]["trace_S_E"])),
            }
        del cal, tst
        gc.collect()
    baselines: dict[str, Any] = {}
    for nm, key in (("Arm1_C1", "Arm1_state_h"), ("Arm3_C1", "Arm3_rrr_var2")):
        sm = c1_task["arms_C1"][key]["windows"]["W_46"]["cycle_equal_summary"]
        baselines[nm] = {
            "test_nll": float(sm["calibration"]["nll_mean"]), "es": float(sm["es_mean"]),
            "cov90": float(sm["calibration"]["coverage_90"]), "trace_S_E": float(sm["mean_error"]["trace_S_E"]),
        }

    # ------------------------------ E3: consistent-space arms (kappa = 1 particles) ------------------------------
    dt1_diff_lam = c5_task["part_b_models"]["ItoSDE_Fine_dt1"]["config"]["lambda_diff"]
    dt1_diff_val = math.inf if dt1_diff_lam is None else float(dt1_diff_lam)
    dt1_nl = math.inf if inner["lam_nl"] is None else float(inner["lam_nl"])
    fit_kw = dict(
        s_arr=s_fin, u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, cal_cycles=fin_cal_rng,
        first_frame=first_frame, half_period=half_period, min_origin=min_origin, lam_nl=dt1_nl, lam_diff=dt1_diff_val,
    )
    mdl_n0 = fit_dt1_variant(**fit_kw, n_align_steps=0, stochastic=stoch, freeze_rbf=frozen)
    mdl_c7 = fit_dt1_variant(**fit_kw, n_align_steps=int(n_align), stochastic=stoch, freeze_rbf=frozen)

    e3: dict[str, Any] = {}

    def _record_e3(name: str, cal_pool: np.ndarray, tst_pool: np.ndarray) -> None:
        tab = _pack(cal_pool, tst_pool, tgt_s_cal, tgt_s_24)
        tab["curves"] = horizon_curves(pool=tst_pool, tgt24=tgt_s_24, cids=test_cids, rng=fin_tst_rng, tau=tab["fixed"]["tau"])
        e3[name] = tab

    cal_v = simulate_var2_particles(
        z5=z5, s_all=s_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period,
        steps=h6_core.MACRO_STEPS, draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_VAR2", seed_stream="cal",
    )
    tst_v = simulate_var2_particles(
        z5=z5, s_all=s_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
        steps=h6_late.STRESS_STEPS, draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_VAR2", seed_stream="tst",
    )
    _record_e3("VAR2_h29", cal_v["pooled"], tst_v["pooled"])
    del cal_v, tst_v

    cal_h = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_hub_k1, state_all=s_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period,
        steps=h6_core.MACRO_STEPS, draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_h29",
        seed_stream="cal", eval_dim=3, antithetic=True,
    )
    tst_h = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_hub_k1, state_all=s_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
        steps=h6_late.STRESS_STEPS, draws_per_block=MACRO_DRAWS, record_id=record_id, fold=fold, model_tag="C7_h29",
        seed_stream="tst", eval_dim=3, antithetic=True,
    )
    _record_e3("ItoSDE_Macro_h29", cal_h["pooled"], tst_h["pooled"])
    del cal_h, tst_h
    gc.collect()

    cal_pools_dt1: dict[str, np.ndarray] = {}
    for nm, mdl in (("Dt1_n0", mdl_n0), ("Dt1_C7", mdl_c7)):
        cal_d = h6_c5._rollout_fine_sde_substeps(
            model=mdl, s_arr=s_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period,
            macro_steps=h6_core.MACRO_STEPS, mode="dt1", draws_per_block=FINE_DRAWS, kappa=1.0, record_id=record_id, fold=fold,
            seed_stream="cal_k1", antithetic=True,
        )
        tst_d = h6_c5._rollout_fine_sde_substeps(
            model=mdl, s_arr=s_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
            macro_steps=h6_late.STRESS_STEPS, mode="dt1", draws_per_block=FINE_DRAWS, kappa=1.0, record_id=record_id, fold=fold,
            seed_stream="tst_k1", antithetic=True,
        )
        _record_e3(nm, cal_d["pooled"], tst_d["pooled"])
        if nm == "Dt1_C7":
            cal_pools_dt1[nm] = cal_d["pooled"]
        del cal_d, tst_d
        gc.collect()

    # ------------------------------ C6-style kappa-calibrated test of the C7 design (consistent space) ------------------------------
    k_s, _, _ = h6_c5._select_extended_kappa_from_particles(
        cal_targets_w46=tgt_s_cal, cal_pooled_w46=cal_pools_dt1["Dt1_C7"][:, :, w46], cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng,
        label="C7_Dt1_kappa_s",
    )
    tst_k = h6_c5._rollout_fine_sde_substeps(
        model=mdl_c7, s_arr=s_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
        macro_steps=h6_late.STRESS_STEPS, mode="dt1", draws_per_block=FINE_DRAWS, kappa=k_s, record_id=record_id, fold=fold,
        seed_stream="tst_s", antithetic=True,
    )
    win_c7_s = h6_c4.evaluate_particle_windows(
        draws_a=tst_k["draws_a"], draws_b=tst_k["draws_b"], ode_mean=tst_k["ode_mean"], targets_by_win=s_targets_by_win,
        origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
    )
    del tst_k, cal_pools_dt1
    gc.collect()
    cycle_keys = [str(c) for c in range(int(fin_tst_rng[0]), int(fin_tst_rng[1]))]
    c5_var_s = c5_task["part_b_models"]["VAR2_h29"]["consistent_space"]["windows_c1"]
    c5_dt1_s = c5_task["part_b_models"]["ItoSDE_Fine_dt1"]["consistent_space"]["windows_c1"]
    c6_dt1_s = c6_task["consistent_space_arms"]["C6_Aligned_dt1_s"]["windows_c1"]
    contrasts: dict[str, Any] = {}
    for w in ("W_46", "W_68"):
        contrasts[w] = {
            "C7_Aligned_dt1__minus__C5_Fine_dt1": h6_late._paired_diff(win_c7_s[w], c5_dt1_s[w], cycle_keys),
            "C7_Aligned_dt1__minus__C5_VAR2_h29": h6_late._paired_diff(win_c7_s[w], c5_var_s[w], cycle_keys),
            "C7_Aligned_dt1__minus__C6_Aligned_dt1": h6_late._paired_diff(win_c7_s[w], c6_dt1_s[w], cycle_keys),
        }

    models_dir.mkdir(parents=True, exist_ok=True)
    out_npz = models_dir / f"record_{record_id}_fold_{fold}_c7_operators.npz"
    rbf_c = mdl_c7["rbf_model"]
    np.savez_compressed(
        out_npz,
        c7_family=np.array([family]),
        c7_align_steps=np.array([int(n_align)], dtype=np.int64),
        c7_kappa_s=np.array([k_s], dtype=np.float64),
        c7_A_rate=mdl_c7["A_lin_rate"], c7_B_vel_rate=mdl_c7["B_vel_rate"], c7_G_drv_rate=mdl_c7["G_drv_rate"], c7_b_rate=mdl_c7["b_lin_rate"],
        c7_Q_rate_1step=mdl_c7["q_rate_1step"],
        c7_rbf_z_mean=rbf_c["z_mean"], c7_rbf_z_scale=rbf_c["z_scale"], c7_rbf_centers=rbf_c["centers"],
        c7_rbf_ell=np.array([rbf_c["ell"]], dtype=np.float64), c7_rbf_phi_mean=rbf_c["phi_mean"], c7_rbf_w_nl=rbf_c["w_nl"],
        c7_rbf_clip_scale=rbf_c["clip_scale"],
    )
    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "design": {"family": family, "n_align_steps": int(n_align), "lam_nl": inner["lam_nl"], "alpha_3d_from_c6": alpha_3d},
        "operator_archive": {
            "path": out_npz.relative_to(h6_core.ROOT).as_posix() if out_npz.is_relative_to(h6_core.ROOT) else str(out_npz),
            "sha256": h6_core.sha256_file(out_npz),
            "bytes": int(out_npz.stat().st_size),
        },
        "self_check_vs_evaluate_particle_windows": self_check,
        "c6_style_consistent_space": {"kappa_s": float(k_s), "windows_c1": win_c7_s, "contrasts": contrasts},
        "e2_original_space": {"arms": e2, "baselines": baselines},
        "e3_consistent_space": e3,
    }


# --------------------------------------------------------------------------------------
# Cohort aggregation (descriptive only; reporting unit stays per animal / per fold)
# --------------------------------------------------------------------------------------
def _task_diff_summary(diffs: Sequence[float]) -> dict[str, Any]:
    """Descriptive summary across tasks without claiming cross-animal statistical significance."""
    d = np.asarray(diffs, dtype=np.float64)
    return {
        "mean": float(np.mean(d)),
        "n_neg": int(np.sum(d < 0)),
        "n_pos": int(np.sum(d > 0)),
        "n": int(d.size),
    }


def _per_animal_e2_table(tasks: Mapping[str, Any]) -> dict[str, Any]:
    animals = sorted({k.split("_fold_")[0] for k in tasks})
    out: dict[str, Any] = {}
    for rid in animals:
        r_keys = sorted(k for k in tasks if k.split("_fold_")[0] == rid)
        f2 = f"{rid}_fold_2"
        def _diff_row(k: str) -> dict[str, Any]:
            g = tasks[k]["e2_original_space"]["arms"]["Gated_SlowFast_k1"]
            a1 = tasks[k]["e2_original_space"]["baselines"]["Arm1_C1"]
            a3 = tasks[k]["e2_original_space"]["baselines"]["Arm3_C1"]
            return {
                "dSE_vs_Arm1": float(g["trace_S_E"] - a1["trace_S_E"]),
                "dSE_vs_Arm3": float(g["trace_S_E"] - a3["trace_S_E"]),
                "dES_fixed_vs_Arm1": float(g["fixed"]["es"] - a1["es"]),
                "dNLL_fixed_vs_Arm1": float(g["fixed"]["test_nll"] - a1["test_nll"]),
            }
        rows = [_diff_row(k) for k in r_keys]
        out[rid] = {
            "fold_mean": {m: float(np.mean([r[m] for r in rows])) for m in rows[0]},
            "fold_2": _diff_row(f2) if f2 in tasks else None,
        }
    return out


def summarize_c7(tasks: Mapping[str, Any]) -> dict[str, Any]:
    keys = list(tasks.keys())
    out: dict[str, Any] = {"n_tasks": len(keys), "per_animal_e2_vs_baselines": _per_animal_e2_table(tasks)}
    # E2
    e2: dict[str, Any] = {}
    for arm in ("C4_raw_k1", "Gated_SlowFast_k1"):
        for est in ESTIMATORS:
            e2[f"{arm}|{est}"] = {
                m: float(np.mean([tasks[k]["e2_original_space"]["arms"][arm][est][m] for k in keys])) for m in ("test_nll", "es", "cov90", "tau")
            }
        e2[f"{arm}|trace_S_E"] = float(np.mean([tasks[k]["e2_original_space"]["arms"][arm]["trace_S_E"] for k in keys]))
    for bl in ("Arm1_C1", "Arm3_C1"):
        e2[f"{bl}|saved"] = {m: float(np.mean([tasks[k]["e2_original_space"]["baselines"][bl][m] for k in keys])) for m in ("test_nll", "es", "cov90", "trace_S_E")}
    e2_rules: dict[str, Any] = {}
    for arm in ("C4_raw_k1", "Gated_SlowFast_k1"):
        for bl in ("Arm1_C1", "Arm3_C1"):
            for est in ESTIMATORS:
                e2_rules[f"{arm}|{est}__minus__{bl}"] = {
                    "nll": _task_diff_summary([tasks[k]["e2_original_space"]["arms"][arm][est]["test_nll"] - tasks[k]["e2_original_space"]["baselines"][bl]["test_nll"] for k in keys]),
                    "es": _task_diff_summary([tasks[k]["e2_original_space"]["arms"][arm][est]["es"] - tasks[k]["e2_original_space"]["baselines"][bl]["es"] for k in keys]),
                }
    out["e2"] = {"means": e2, "descriptive_vs_baselines": e2_rules}
    # E3
    e3: dict[str, Any] = {}
    arms3 = ("VAR2_h29", "ItoSDE_Macro_h29", "Dt1_n0", "Dt1_C7")
    for arm in arms3:
        e3[arm] = {
            "mean_abs_log_Rc_tau_cal": float(np.mean([tasks[k]["e3_consistent_space"][arm]["curves"]["mean_abs_log_Rc_tau_cal"] for k in keys])),
            "growth_exponent_pred_trace": float(np.mean([tasks[k]["e3_consistent_space"][arm]["curves"]["growth_exponent_pred_trace"] for k in keys])),
            "growth_exponent_obs_centered": float(np.mean([tasks[k]["e3_consistent_space"][arm]["curves"]["growth_exponent_obs_centered"] for k in keys])),
            "Rc_h_tau_cal_mean": np.mean([tasks[k]["e3_consistent_space"][arm]["curves"]["Rc_h_tau_cal"] for k in keys], axis=0).tolist(),
            "Rc_h_raw_mean": np.mean([tasks[k]["e3_consistent_space"][arm]["curves"]["Rc_h_raw"] for k in keys], axis=0).tolist(),
            "estimators": {
                est: {m: float(np.mean([tasks[k]["e3_consistent_space"][arm][est][m] for k in keys])) for m in ("test_nll", "es", "cov90", "tau")}
                for est in ESTIMATORS
            },
            "trace_S_E": float(np.mean([tasks[k]["e3_consistent_space"][arm]["trace_S_E"] for k in keys])),
        }
    e3_rules: dict[str, Any] = {}
    for arm in ("ItoSDE_Macro_h29", "Dt1_n0", "Dt1_C7"):
        wins_nll = sum(
            1 for k in keys if tasks[k]["e3_consistent_space"][arm]["fixed"]["test_nll"] < tasks[k]["e3_consistent_space"]["VAR2_h29"]["fixed"]["test_nll"]
        )
        wins_es = sum(1 for k in keys if tasks[k]["e3_consistent_space"][arm]["fixed"]["es"] < tasks[k]["e3_consistent_space"]["VAR2_h29"]["fixed"]["es"])
        wins_both = sum(
            1 for k in keys
            if tasks[k]["e3_consistent_space"][arm]["fixed"]["test_nll"] < tasks[k]["e3_consistent_space"]["VAR2_h29"]["fixed"]["test_nll"]
            and tasks[k]["e3_consistent_space"][arm]["fixed"]["es"] < tasks[k]["e3_consistent_space"]["VAR2_h29"]["fixed"]["es"]
        )
        crit_i = e3[arm]["mean_abs_log_Rc_tau_cal"] < e3["VAR2_h29"]["mean_abs_log_Rc_tau_cal"]
        crit_ii = wins_both >= 7
        e3_rules[arm] = {
            "criterion_i_shape_better_than_VAR2": bool(crit_i),
            "criterion_ii_tasks_better_nll_and_es": int(wins_both),
            "tasks_better_nll": int(wins_nll),
            "tasks_better_es": int(wins_es),
            "SDE_better_than_VAR2_in_distribution": bool(crit_i and crit_ii),
            "dNLL_fixed": _task_diff_summary([tasks[k]["e3_consistent_space"][arm]["fixed"]["test_nll"] - tasks[k]["e3_consistent_space"]["VAR2_h29"]["fixed"]["test_nll"] for k in keys]),
            "dES_fixed": _task_diff_summary([tasks[k]["e3_consistent_space"][arm]["fixed"]["es"] - tasks[k]["e3_consistent_space"]["VAR2_h29"]["fixed"]["es"] for k in keys]),
            "dSE": _task_diff_summary([tasks[k]["e3_consistent_space"][arm]["trace_S_E"] - tasks[k]["e3_consistent_space"]["VAR2_h29"]["trace_S_E"] for k in keys]),
        }
    out["e3"] = {"means": e3, "rules_vs_VAR2": e3_rules}
    out["self_check_max_abs_diff"] = {
        m: float(max(tasks[k]["self_check_vs_evaluate_particle_windows"][m] for k in keys))
        for m in ("nll_lw_tau1_abs_diff", "es_abs_diff", "cov90_abs_diff", "S_E_abs_diff")
    }
    # C6-style clean-design test
    c6s: dict[str, Any] = {}
    for w in ("W_46", "W_68"):
        for cname in ("C7_Aligned_dt1__minus__C5_Fine_dt1", "C7_Aligned_dt1__minus__C5_VAR2_h29", "C7_Aligned_dt1__minus__C6_Aligned_dt1"):
            c6s[f"{w}|{cname}"] = {
                "dSE": _task_diff_summary([tasks[k]["c6_style_consistent_space"]["contrasts"][w][cname]["cycle_equal_delta_trace_S_E"] for k in keys]),
                "dES": _task_diff_summary([tasks[k]["c6_style_consistent_space"]["contrasts"][w][cname]["cycle_equal_delta_es_mean"] for k in keys]),
                "dNLL": _task_diff_summary([tasks[k]["c6_style_consistent_space"]["contrasts"][w][cname]["cycle_equal_delta_nll_mean"] for k in keys]),
            }
    out["c6_style_clean_design"] = c6s
    return out


def run_test_stage(inner_path: Path = DEFAULT_INNER_SCAN, output_path: Path = DEFAULT_C7_RESULTS) -> dict[str, Any]:
    inner_payload = h6_core.strict_json_load(inner_path)
    loocv_sel = select_family_loocv(inner_payload["tasks"])
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c1_results = h6_core.strict_json_load(h6_c2.DEFAULT_C1_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()
    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            fam_k = loocv_sel["per_task"][key]["family"]
            n_k = int(loocv_sel["per_task"][key]["n_align_steps"])
            print(f"[H6-C7 test] {key} (loocv_family={fam_k}, n={n_k})", flush=True)
            tasks[key] = evaluate_c7_task(
                rec=rec, b1_proto=b1_proto, prev_task=prev_results["tasks"][key], c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key], c5_task=c5_results["tasks"][key], c6_task=c6_results["tasks"][key],
                fold=fold, inner=inner_payload["tasks"][key], family=fam_k, n_align=n_k,
            )
            gc.collect()
        del rec
        gc.collect()
    payload = {
        "schema": "omp.toyoshima.rollout_h6_c7_clean_redesign.v1",
        "status": "ok",
        "design_doc": "C7_DESIGN.zh-CN.md",
        "inner_scan": inner_path.name,
        "loocv_selection": loocv_sel,
        "per_task_adaptive_selection": select_family_per_task(inner_payload["tasks"]),
        "cohort_summaries": {
            "all_10": summarize_c7(tasks),
            "exploratory_replication": summarize_c7({k: v for k, v in tasks.items() if v["cohort_role"] == "exploratory_replication"}),
            "reference_baseline": summarize_c7({k: v for k, v in tasks.items() if v["cohort_role"] == "reference_baseline"}),
        },
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("inner", "test", "all"), default="all")
    args = ap.parse_args()
    if args.stage in ("inner", "all"):
        p = run_inner_stage()
        print("LOOCV_SELECTION:", json.dumps(p["loocv_selection"]["per_animal"], indent=1))
    if args.stage in ("test", "all"):
        p = run_test_stage()
        print("self-check:", p["cohort_summaries"]["all_10"]["self_check_max_abs_diff"])


if __name__ == "__main__":
    main()
