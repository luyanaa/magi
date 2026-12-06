"""Control Card C6: Evaluation Parity (Antithetic + Ledoit-Wolf), Inner-Gated Slow-Fast Ito SDE, & Semigroup-Aligned dt=1 Continuous Generator."""
from __future__ import annotations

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
import h6_c1_multistep_calibration_card as h6_c1
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c5_ito_consistent_state_card as h6_c5
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow

DEFAULT_C6_RESULTS = ROUND_DIR / "c6_gated_multiscale_ito_results.json"
C6_MODELS_DIR = ROUND_DIR / "c6_models"
WINDOWS = h6_late.WINDOWS

MACRO_ANTI_DRAWS = 128  # 64 + 64 antithetic pairs per independent block (256 total draws/origin)
FINE_ANTI_DRAWS = 64    # 32 + 32 antithetic pairs per independent block (128 total draws/origin)
GATE_ALPHA_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)
ALIGN_STEPS_GRID = (0, 30, 60)

ORIGINAL_SPACE_ARMS = (
    "C6_Step1_Raw_Semi_AntiLW",
    "C6_Step1_Macro_Huber_AntiLW",
    "C6_Gated_SlowFast_Ito",
    "C6_Gated_SlowFast_Ito_qhp",
    "C6_Gated_Semigroup_Aligned_dt1",
)


def _load_c4_semi_from_npz(z: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Reconstruct frozen C4_semiparam_ito_3d parameterization from saved c4_models/*.npz."""
    rbf = {
        "z_mean": z["rbf_z_mean"],
        "z_scale": z["rbf_z_scale"],
        "centers": z["rbf_centers"],
        "ell": float(z["rbf_ell"][0]),
        "phi_mean": z["rbf_phi_mean"],
        "w_nl": z["rbf_w_nl"],
        "clip_scale": z["rbf_clip_scale"],
        "lam_nl": float(z["rbf_lambda_nl"][0]),
    }
    diff = {
        "phi_mean": z["diff_phi_mean"],
        "phi_scale": z["diff_phi_scale"],
        "w_diff": z["diff_w"],
        "log_bound": math.log(2.0),
        "log_norm_shift": float(z["diff_log_norm_shift"][0]),
        "lam_diff": float(z["diff_lambda"][0]),
        "state_dim": 3,
    }
    return {
        "A": z["arm1_A"],
        "B": z["arm1_B"],
        "G": z["arm1_G"],
        "b": z["arm1_b"],
        "Q_1step": z["semi_Q_1step"],
        "kappa": float(z["semi_kappa"][0]),
        "rbf": rbf,
        "diff": diff,
    }


def _load_named_macro_sde_from_c5_npz(z: Mapping[str, np.ndarray], name: str) -> dict[str, Any]:
    """Reconstruct macro SDE parameterization (ItoSDE_Macro_h29 or ItoSDE_Macro_h29_with_qhp) from c5_models/*.npz."""
    rbf = {
        "z_mean": z[f"{name}_rbf_z_mean"],
        "z_scale": z[f"{name}_rbf_z_scale"],
        "centers": z[f"{name}_rbf_centers"],
        "ell": float(z[f"{name}_rbf_ell"][0]),
        "phi_mean": z[f"{name}_rbf_phi_mean"],
        "w_nl": z[f"{name}_rbf_w_nl"],
        "clip_scale": z[f"{name}_rbf_clip_scale"],
        "lam_nl": float(z[f"{name}_rbf_lam"][0]),
    }
    diff = {
        "phi_mean": z[f"{name}_diff_phi_mean"],
        "phi_scale": z[f"{name}_diff_phi_scale"],
        "w_diff": z[f"{name}_diff_w"],
        "log_bound": math.log(2.0),
        "log_norm_shift": float(z[f"{name}_diff_log_norm_shift"][0]),
        "lam_diff": float(z[f"{name}_diff_lam"][0]),
        "state_dim": int(z[f"{name}_A"].shape[0]),
    }
    return {
        "A": z[f"{name}_A"],
        "B": z[f"{name}_B"],
        "G": z[f"{name}_G"],
        "b": z[f"{name}_b"],
        "Q_1step": z[f"{name}_Q_1step"],
        "kappa_s": float(z[f"{name}_kappa_s"][0]),
        "kappa_x": float(z[f"{name}_kappa_x"][0]),
        "rbf": rbf,
        "diff": diff,
    }


def fit_semigroup_aligned_dt1_generator(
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
    seed: int = 2026,
) -> dict[str, Any]:
    """Fit dt=1 continuous rate generator initialized at Ridge and aligned via 29-step semigroup loss on guarded fit origins."""
    mdl = h6_c5.fit_fine_step_rate_sde(
        s_arr=s_arr,
        u_nom=u_nom,
        edges=edges,
        fit_cycles=fit_cycles,
        cal_cycles=cal_cycles,
        first_frame=first_frame,
        half_period=half_period,
        min_origin=min_origin,
        dt_train=1,
        lam_nl=float(lam_nl),
        lam_diff=float(lam_diff),
        lam_lin=h6_c5.FINE_LIN_RIDGE,
    )
    if int(n_align_steps) <= 0:
        return {**mdl, "n_align_steps": 0}

    orig_fit1, _, w_fit1 = h6_c2.enumerate_guarded_origins(edges, fit_cycles, future_offset=2 * h6_core.H, min_origin=min_origin)
    max_fit_t = int(np.max(orig_fit1)) + h6_core.H + 1
    edrv_all = torch.as_tensor(
        h6_c5.fine_driver_features(u_nom, np.arange(0, max_fit_t + 1, dtype=np.int64), first_frame, half_period),
        dtype=torch.float32,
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
    t_wnl_f = torch.as_tensor(rbf["w_nl"], dtype=torch.float32)

    s_init = torch.as_tensor(np.stack([s_arr[orig_fit1 - lag] for lag in range(6)], axis=1), dtype=torch.float32)
    orig_t = torch.as_tensor(orig_fit1, dtype=torch.long)
    w_t = torch.as_tensor(w_fit1, dtype=torch.float32)
    tgt15 = torch.as_tensor(s_arr[orig_fit1 + 15], dtype=torch.float32)
    tgt29 = torch.as_tensor(s_arr[orig_fit1 + h6_core.H], dtype=torch.float32)

    A0, B0, G0 = t_A.detach().clone(), t_B.detach().clone(), t_G.detach().clone()
    chol_q = torch.as_tensor(np.linalg.cholesky(mdl["q_rate_1step"]), dtype=torch.float32)
    n_orig = int(s_init.shape[0])
    n_fp = 4  # 2 antithetic pairs per origin for stochastic Fokker-Planck semigroup alignment
    rng_t = torch.Generator().manual_seed(int(seed))
    half_eps = torch.randn((n_orig, 2, h6_core.H, 3), generator=rng_t, dtype=torch.float32)
    eps_fp = torch.cat((half_eps, -half_eps), dim=1) @ chol_q.T
    opt = torch.optim.Adam(params, lr=5e-4)

    for _ in range(int(n_align_steps)):
        opt.zero_grad()
        buf = [s_init[:, lag : lag + 1, :].expand(n_orig, n_fp, 3).reshape(n_orig * n_fp, 3) for lag in range(6)]
        loss = torch.tensor(0.0, dtype=torch.float32)
        for sf in range(h6_core.H):
            cur = buf[0]
            vel = (buf[0] - buf[5]) / 5.0
            drv = edrv_all[orig_t + sf].unsqueeze(1).expand(n_orig, n_fp, 10).reshape(n_orig * n_fp, 10)
            drift = cur @ t_A.T + vel @ t_B.T + drv @ t_G.T + t_b
            if has_nl:
                zs = (torch.cat((cur, vel, drv), dim=-1) - t_zm) / t_zs
                d2 = torch.clamp((zs * zs).sum(-1, keepdim=True) + t_ct_sq - 2.0 * (zs @ t_ct_T), min=0.0)
                psi = torch.exp(-0.5 * d2 / ell2) - t_pm
                drift = drift + t_cl * torch.tanh((psi @ t_wnl_f) / t_cl)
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
        (loss + reg).backward()
        opt.step()

    with torch.no_grad():
        new_rbf = dict(rbf)
        out_mdl = dict(mdl)
        out_mdl["A_lin_rate"] = t_A.cpu().numpy().astype(np.float64)
        out_mdl["B_vel_rate"] = t_B.cpu().numpy().astype(np.float64)
        out_mdl["G_drv_rate"] = t_G.cpu().numpy().astype(np.float64)
        out_mdl["b_lin_rate"] = t_b.cpu().numpy().astype(np.float64)
        out_mdl["rbf_model"] = new_rbf
        out_mdl["n_align_steps"] = int(n_align_steps)

    # Re-estimate 1-step covariance rate & T_1step around aligned drift on fit/cal frames
    t_fit, _, w_fit = h6_c5._balanced_frame_indices_and_weights(edges, fit_cycles, min_frame=min_origin, max_frame_offset=1)
    t_cal, cids_cal, _ = h6_c5._balanced_frame_indices_and_weights(edges, cal_cycles, min_frame=min_origin, max_frame_offset=1)
    v_all = np.zeros_like(s_arr)
    v_all[5:] = (s_arr[5:] - s_arr[:-5]) / 5.0
    z_f = np.column_stack((s_arr[t_fit], v_all[t_fit], h6_c5.fine_driver_features(u_nom, t_fit, first_frame, half_period)))
    mu_f = out_mdl["b_lin_rate"][None, :] + z_f[:, :3] @ out_mdl["A_lin_rate"].T + z_f[:, 3:6] @ out_mdl["B_vel_rate"].T + z_f[:, 6:] @ out_mdl["G_drv_rate"].T + h6_c4.eval_bounded_rbf_np(new_rbf, z_f)
    e_f = (s_arr[t_fit + 1] - s_arr[t_fit]) - mu_f
    q_rate_fit = h6_core.b1_core._require_spd((e_f.T @ (w_fit[:, None] * e_f)) + 1e-6 * np.eye(3), "aligned_dt1_qf")
    diff_model = h6_c4.fit_bounded_heteroskedastic_diff(z_f, w_fit, e_f, q_rate_fit, float(lam_diff), new_rbf, state_dim=3)

    z_c = np.column_stack((s_arr[t_cal], v_all[t_cal], h6_c5.fine_driver_features(u_nom, t_cal, first_frame, half_period)))
    mu_c = out_mdl["b_lin_rate"][None, :] + z_c[:, :3] @ out_mdl["A_lin_rate"].T + z_c[:, 3:6] @ out_mdl["B_vel_rate"].T + z_c[:, 6:] @ out_mdl["G_drv_rate"].T + h6_c4.eval_bounded_rbf_np(new_rbf, z_c)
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
    out_mdl["q_rate_1step"] = h6_core.b1_core._require_spd(float(best_t[2]) * q_rate_fit, "aligned_dt1_q1s")
    return out_mdl


def _select_inner_slowfast_blend_alpha(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    min_origin: int,
    eta_arm1: float,
    eta_arm3: float,
    ds_sel: int,
    lam_sub: float,
    lam_nl_raw: float,
    lam_nl_hub: float,
    lam_nl_qhp: float,
) -> dict[str, Any]:
    """Select convex slow-fast blend weights alpha in [0, 1] strictly on inner.val W_46 MSE (zero outer leakage)."""
    in_sl = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_sl])
    x_in = chart_in.transform(y)
    y_perp_in = h6_slow.compute_orthogonal_complement(y, chart_in)
    hub_in = h6_c5.compute_causal_huber_decomposition(x_in, in_sl, cycle_frames)
    s_in, o_in = hub_in["s"], hub_in["o"]

    io1, _, iw1 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    io6, _, iw6 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    tgt_x_val = np.concatenate([x_in[iv6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_s_val = np.concatenate([s_in[iv6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    drv_i1 = h6_core.b1_pipeline.driver_features(u_nom, io1, h6_core.H, first_frame, half_period)
    drv_val_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, iv6 + j * h6_core.H, h6_core.H, first_frame, half_period) for j in range(h6_core.MACRO_STEPS)],
        axis=0,
    )

    def _macro_ode_roll(state_arr: np.ndarray, A_l: np.ndarray, B_l: np.ndarray, G_l: np.ndarray, b_l: np.ndarray, lam_nl_v: float) -> np.ndarray:
        inp_f = np.column_stack((state_arr[io1], state_arr[io1 - h6_core.H], drv_i1))
        mu_f = b_l[None, :] + state_arr[io1] @ A_l.T + state_arr[io1 - h6_core.H] @ B_l.T + drv_i1 @ G_l.T
        rbf_m = h6_c4.fit_zero_mean_bounded_rbf(inp_f, iw1, state_arr[io1 + h6_core.H] - mu_f, float(lam_nl_v))
        cur, prv = state_arr[iv6].copy(), state_arr[iv6 - h6_core.H].copy()
        out = np.empty((iv6.size, 18), dtype=np.float64)
        for j in range(h6_core.MACRO_STEPS):
            dj = drv_val_steps[j]
            nxt = b_l[None, :] + cur @ A_l.T + prv @ B_l.T + dj @ G_l.T + h6_c4.eval_bounded_rbf_np(rbf_m, np.column_stack((cur, prv, dj)))
            out[:, 3 * j : 3 * (j + 1)] = nxt[:, :3]
            prv, cur = cur, nxt
        return out

    # Inner raw semiparametric mean
    a1_in = h6_c4._fit_inner_arm1_backbone(
        x_in=x_in, u_nom=u_nom, edges=edges, in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng,
        first_frame=first_frame, half_period=half_period, eta_sel=eta_arm1, min_origin=min_origin,
    )
    mu_raw_val = _macro_ode_roll(x_in, a1_in["A"], a1_in["B"], a1_in["G"], a1_in["b"], lam_nl_raw)[:, 9:18]

    # Inner consistent Huber macro mean (3D and qhp)
    m_si = h6_core.b1_core.fit_conditional_gmm(np.column_stack((s_in[io1], s_in[io1 - h6_core.H], drv_i1)), s_in[io1 + h6_core.H], iw1, components=1, eta=eta_arm1)
    As_i, Bs_i, Gs_i, bs_i, _, _ = h6_slow.extract_k1_generic_affine(m_si, 3, 1.0)
    mu_s_val18 = _macro_ode_roll(s_in, As_i, Bs_i, Gs_i, bs_i, lam_nl_hub)
    oh_val18 = h6_c5.predict_coupled_huber_paths(o0=o_in[iv6], s0=s_in[iv6], s_traj=mu_s_val18, thr=hub_in["thr"], alpha=hub_in["alpha"], steps=6)
    mu_hub_val = (mu_s_val18 + oh_val18)[:, 9:18]

    # Inner (s, q_hp) mean
    sc_u = h6_core.b1_core.WeightedScaler.fit(y_perp_in[io6], iw6, "variance")
    u_all_in = sc_u.transform(y_perp_in)
    u_hp_raw = u_all_in - h6_c2.compute_strictly_past_cycle_baseline(u_all_in, cycle_frames)
    u_hp_in = u_hp_raw - (iw6 @ u_hp_raw[io6])[None, :]
    mu_vs_fit = h6_c1._propagate_k_step_x_means(A_d=As_i, B_d=Bs_i, G_d=Gs_i, b_d=bs_i, state_all=s_in, u_nom=u_nom, origins=io6, first_frame=first_frame, half_period=half_period, steps=6)
    tgt_s_fit18 = np.concatenate([s_in[io6 + (j + 1) * h6_core.H] for j in range(6)], axis=1)
    w_hp_r, _, _ = h6_slow._weighted_rrr_projection(u_hp_in[io6], tgt_s_fit18 - mu_vs_fit, iw6, lam_sub, ds_sel)
    w_hp_i = w_hp_r / np.maximum(np.std(u_hp_in[io6] @ w_hp_r, axis=0, ddof=0), 1e-8)[None, :]
    sq_in = np.column_stack((s_in, u_hp_in @ w_hp_i))
    m_sqi = h6_core.b1_core.fit_conditional_gmm(np.column_stack((sq_in[io1], sq_in[io1 - h6_core.H], drv_i1)), sq_in[io1 + h6_core.H], iw1, components=1, eta=eta_arm3)
    Aq_i, Bq_i, Gq_i, bq_i, _, _ = h6_slow.extract_k1_generic_affine(m_sqi, 3 + ds_sel, 1.0)
    mu_q_val18 = _macro_ode_roll(sq_in, Aq_i, Bq_i, Gq_i, bq_i, lam_nl_qhp)
    oq_val18 = h6_c5.predict_coupled_huber_paths(o0=o_in[iv6], s0=s_in[iv6], s_traj=mu_q_val18, thr=hub_in["thr"], alpha=hub_in["alpha"], steps=6)
    mu_qhp_val = (mu_q_val18 + oq_val18)[:, 9:18]

    def _pick_best_alpha(mu_a: np.ndarray, mu_b: np.ndarray) -> tuple[float, float]:
        best = (1e18, 0.0)
        for al in GATE_ALPHA_GRID:
            mv = h6_c4._cycle_equal_mse(tgt_x_val, (1.0 - float(al)) * mu_a + float(al) * mu_b, ivc6, in_val_rng)
            if mv < best[0] - 1e-12:
                best = (mv, float(al))
        return best[1], best[0]

    alpha_3d, val_mse_3d = _pick_best_alpha(mu_raw_val, mu_hub_val)
    alpha_qhp, val_mse_qhp = _pick_best_alpha(mu_raw_val, mu_qhp_val)

    # Inner selection of semigroup alignment steps for dt=1 inside consistent s_in
    best_al_dt1: tuple[float, int, int] = (1e18, 0, 0)
    mdl_c5_dt1_nl = math.inf
    # Quick consistent-space inner scan
    best_dt1_nl = h6_c4.NL_LAMBDA_GRID[1]  # 0.02 default aligned init, check alignment over (0, 30, 60)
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
        if best_al_dt1[0] > mse_c:
            best_al_dt1 = (mse_c, 0, 0)
            mdl_c5_dt1_nl = float(nl_cand)

    best_align_steps = 0
    best_align_mse = 1e18
    dt1_val_paths: dict[int, np.ndarray] = {}
    for n_st in ALIGN_STEPS_GRID:
        m_al = fit_semigroup_aligned_dt1_generator(
            s_arr=s_in, u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, cal_cycles=in_cal_rng,
            first_frame=first_frame, half_period=half_period, min_origin=min_origin,
            lam_nl=mdl_c5_dt1_nl, lam_diff=math.inf, n_align_steps=n_st,
        )
        stoch = h6_c5._rollout_fine_sde_substeps(
            model=m_al, s_arr=s_in, u_nom=u_nom, origins=iv6, first_frame=first_frame, half_period=half_period,
            macro_steps=6, mode="dt1", draws_per_block=8, kappa=1.0, record_id="in", fold=0, seed_stream="in", antithetic=True,
        )
        pm_s = np.mean(stoch["pooled"][:, :, 9:18], axis=1)
        mse_s = h6_c4._cycle_equal_mse(tgt_s_val, pm_s, ivc6, in_val_rng)
        dt1_val_paths[n_st] = np.mean(stoch["pooled"], axis=1)
        if mse_s < best_align_mse - 1e-12:
            best_align_mse = float(mse_s)
            best_align_steps = int(n_st)

    oh_dt1_val = h6_c5.predict_coupled_huber_paths(o0=o_in[iv6], s0=s_in[iv6], s_traj=dt1_val_paths[best_align_steps], thr=hub_in["thr"], alpha=hub_in["alpha"], steps=6)
    mu_dt1_hub_val = (dt1_val_paths[best_align_steps] + oh_dt1_val)[:, 9:18]
    alpha_dt1, val_mse_dt1 = _pick_best_alpha(mu_raw_val, mu_dt1_hub_val)

    return {
        "alpha_3d": float(alpha_3d),
        "val_mse_3d": float(val_mse_3d),
        "alpha_qhp": float(alpha_qhp),
        "val_mse_qhp": float(val_mse_qhp),
        "alpha_dt1": float(alpha_dt1),
        "val_mse_dt1": float(val_mse_dt1),
        "align_steps_dt1": int(best_align_steps),
        "align_nl_dt1": h6_c4._finite_or_none(mdl_c5_dt1_nl),
        "val_s_mse_dt1": float(best_align_mse),
    }


def _correlated_blend_rollout(
    *,
    sde_raw: Any,
    x_fin: np.ndarray,
    sde_hub: Any,
    hub_state_arr: np.ndarray,
    o0: np.ndarray,
    s0: np.ndarray,
    thr: np.ndarray,
    alpha_hub: float,
    cov_o_full: np.ndarray,
    kappa_blend: float,
    alpha_blend: float,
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
    antithetic: bool = True,
) -> dict[str, np.ndarray]:
    """Roll out correlated raw-Itô and Huber-Itô ensembles with shared PCG64 streams and fuse X = (1-alpha)*X_raw + alpha*X_hub."""
    res_raw = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_raw, state_all=x_fin, u_nom=u_nom, origins=origins,
        first_frame=first_frame, half_period=half_period, steps=steps,
        draws_per_block=draws_per_block, record_id=record_id, fold=fold,
        model_tag=model_tag, seed_stream=seed_stream, eval_dim=3, antithetic=antithetic,
    )
    if float(alpha_blend) <= 0.0:
        return res_raw

    res_s = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_hub, state_all=hub_state_arr, u_nom=u_nom, origins=origins,
        first_frame=first_frame, half_period=half_period, steps=steps,
        draws_per_block=draws_per_block, record_id=record_id, fold=fold,
        model_tag=model_tag, seed_stream=seed_stream, eval_dim=3, antithetic=antithetic,
    )
    res_hub = h6_c5._reconstruct_x_from_consistent_particles(
        s_pooled=res_s["pooled"], s_ode_mean=res_s["ode_mean"],
        o0=o0, s0=s0, thr=thr, alpha=alpha_hub, steps=steps, cov_o_full=cov_o_full,
        record_id=record_id, fold=fold, model_tag=model_tag, seed_stream=seed_stream,
        kappa_o_scale=kappa_blend, in_place=True,
    )
    del res_s
    if float(alpha_blend) >= 1.0:
        del res_raw
        return res_hub

    w_h = np.float32(alpha_blend)
    w_r = np.float32(1.0 - float(alpha_blend))
    res_raw["pooled"] *= w_r
    res_hub["pooled"] *= w_h
    res_raw["pooled"] += res_hub["pooled"]
    res_raw["ode_mean"] = (1.0 - float(alpha_blend)) * res_raw["ode_mean"] + float(alpha_blend) * res_hub["ode_mean"]
    del res_hub
    return {
        "draws_a": res_raw["pooled"][:, :draws_per_block, :],
        "draws_b": res_raw["pooled"][:, draws_per_block:, :],
        "pooled": res_raw["pooled"],
        "ode_mean": res_raw["ode_mean"],
    }


def evaluate_c6_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c4_task: Mapping[str, Any],
    c5_task: Mapping[str, Any],
    fold: int,
    models_dir: Path = C6_MODELS_DIR,
) -> dict[str, Any]:
    """Execute C6 Step 1 (antithetic + Ledoit-Wolf parity), Step 2 (gated slow-fast fusion), & Step 3 (semigroup-aligned dt=1) on one task."""
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + h6_core.H

    with np.load(h6_core.ROOT / c4_task["operator_archive"]["path"], allow_pickle=False) as z4_f:
        z4 = {k: z4_f[k] for k in z4_f.files}
    with np.load(h6_core.ROOT / c5_task["operator_archive"]["path"], allow_pickle=False) as z5_f:
        z5 = {k: z5_f[k] for k in z5_f.files}

    fold_spec = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    in_fit_rng = list(fold_spec["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    chart_fin = h6_core.b1_core.PCAChart(
        z5["pca_mean"], z5["pca_scale"], z5["pca_components"], z5["pca_eigenvalues"], int(rec["channels"])
    )
    x_fin = chart_fin.transform(y)
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)
    fin_fit_slice = slice(int(edges[0]), int(edges[fin_fit_rng[1]]))
    huber_fin = h6_c5.compute_causal_huber_decomposition(x_fin, fin_fit_slice, cycle_frames)
    s_fin, o_fin = huber_fin["s"], huber_fin["o"]

    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal1, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal6, cids_cal6, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    test_origins = z5["common_test_origins"]
    test_cids = z5["common_test_cycle_ids"]

    tgt_x_cal_w46 = np.concatenate([x_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_s_cal_w46 = np.concatenate([s_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    tgt_s_24 = np.concatenate([s_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    x_targets_by_win = {w: tgt_x_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}
    s_targets_by_win = {w: tgt_s_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}

    # Coupled Huber anchor cov on orig_fit1
    q_o_coup, cov_o_coup18 = h6_c5.fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_core.MACRO_STEPS,
    )
    _, cov_o_coup24 = h6_c5.fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_late.STRESS_STEPS,
    )

    # Reconstruct sq_fin for qhp arm
    u_all_fin = (y_perp_fin - z5["qhp_scaler_u_mean"][None, :]) / z5["qhp_scaler_u_scale"][None, :]
    u_hp_fin = (u_all_fin - h6_c2.compute_strictly_past_cycle_baseline(u_all_fin, cycle_frames)) - z5["qhp_u_hp_mean"][None, :]
    sq_fin = np.column_stack((s_fin, u_hp_fin @ z5["qhp_W_hp"]))

    # Load frozen C4 and C5 macro operators
    c4_op = _load_c4_semi_from_npz(z4)
    c5_h29_op = _load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29")
    c5_qhp_op = _load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29_with_qhp")

    # Inner selection of slow-fast fusion weights & dt=1 semigroup alignment steps
    arm1_eta = float(prev_task["arms"]["Arm1_state_h"]["config"].get("eta", 1e-2))
    arm3_cfg = prev_task["arms"]["Arm3_rrr_var2"]["config"]
    inner_sel = _select_inner_slowfast_blend_alpha(
        y=y, u_nom=u_nom, edges=edges,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
        eta_arm1=arm1_eta, eta_arm3=float(arm3_cfg["eta"]),
        ds_sel=int(arm3_cfg["ds"]), lam_sub=float(arm3_cfg["lambda_sub"]),
        lam_nl_raw=float(c4_op["rbf"]["lam_nl"]),
        lam_nl_hub=float(c5_h29_op["rbf"]["lam_nl"]),
        lam_nl_qhp=float(c5_qhp_op["rbf"]["lam_nl"]),
    )

    arms_x: dict[str, Any] = {}

    # Arm 1: Step 1 Parity on C4_semiparam_ito_3d (antithetic=True + Ledoit-Wolf)
    sde_raw_c1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
        rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=c4_op["kappa"],
    )
    tst_raw = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_raw_c1, state_all=x_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
        draws_per_block=MACRO_ANTI_DRAWS, record_id=record_id, fold=fold,
        model_tag="C6_Raw_Semi", seed_stream="tst", eval_dim=3, antithetic=True,
    )
    arms_x["C6_Step1_Raw_Semi_AntiLW"] = {
        "config": {"kappa": float(c4_op["kappa"]), "antithetic": True, "cov_estimator": "ledoit_wolf", "draws_per_block": MACRO_ANTI_DRAWS},
        "windows_c1": h6_c4.evaluate_particle_windows(
            draws_a=tst_raw["draws_a"], draws_b=tst_raw["draws_b"], ode_mean=tst_raw["ode_mean"],
            targets_by_win=x_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
        ),
    }
    del tst_raw
    gc.collect()

    # Arm 2: Step 1 Parity on C5_ItoSDE_Macro_h29 (consistent s_t + reconstructed x_t, antithetic + Ledoit-Wolf)
    sde_h29_cs, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c5_h29_op["A"], B_lin=c5_h29_op["B"], G_lin=c5_h29_op["G"], b_lin=c5_h29_op["b"],
        rbf_model=c5_h29_op["rbf"], diff_model=c5_h29_op["diff"], Q_1step=c5_h29_op["Q_1step"], dt=1.0, kappa=c5_h29_op["kappa_s"],
    )
    tst_h29_s = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_h29_cs, state_all=s_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
        draws_per_block=MACRO_ANTI_DRAWS, record_id=record_id, fold=fold,
        model_tag="C6_Macro_Huber", seed_stream="tst_s", eval_dim=3, antithetic=True,
    )
    win_h29_s = h6_c4.evaluate_particle_windows(
        draws_a=tst_h29_s["draws_a"], draws_b=tst_h29_s["draws_b"], ode_mean=tst_h29_s["ode_mean"],
        targets_by_win=s_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
    )
    del tst_h29_s
    gc.collect()

    sde_h29_cx, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c5_h29_op["A"], B_lin=c5_h29_op["B"], G_lin=c5_h29_op["G"], b_lin=c5_h29_op["b"],
        rbf_model=c5_h29_op["rbf"], diff_model=c5_h29_op["diff"], Q_1step=c5_h29_op["Q_1step"], dt=1.0, kappa=c5_h29_op["kappa_x"],
    )
    tst_h29_sx = h6_c4.rollout_macro_controlled_sde_particles(
        sde=sde_h29_cx, state_all=s_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
        draws_per_block=MACRO_ANTI_DRAWS, record_id=record_id, fold=fold,
        model_tag="C6_Macro_Huber", seed_stream="tst_x", eval_dim=3, antithetic=True,
    )
    tst_h29_x = h6_c5._reconstruct_x_from_consistent_particles(
        s_pooled=tst_h29_sx["pooled"], s_ode_mean=tst_h29_sx["ode_mean"],
        o0=o_fin[test_origins], s0=s_fin[test_origins], thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        steps=h6_late.STRESS_STEPS, cov_o_full=cov_o_coup24, record_id=record_id, fold=fold,
        model_tag="C6_Macro_Huber", seed_stream="tst_x", kappa_o_scale=c5_h29_op["kappa_x"], in_place=True,
    )
    del tst_h29_sx
    arms_x["C6_Step1_Macro_Huber_AntiLW"] = {
        "config": {"kappa_s": float(c5_h29_op["kappa_s"]), "kappa_x": float(c5_h29_op["kappa_x"]), "antithetic": True, "cov_estimator": "ledoit_wolf", "draws_per_block": MACRO_ANTI_DRAWS},
        "windows_c1": h6_c4.evaluate_particle_windows(
            draws_a=tst_h29_x["draws_a"], draws_b=tst_h29_x["draws_b"], ode_mean=tst_h29_x["ode_mean"],
            targets_by_win=x_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
        ),
    }
    del tst_h29_x
    gc.collect()

    # Arms 3 & 4: Step 2 Inner-Gated Slow-Fast Fusion (3D & qhp)
    sde_raw_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
        rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    for arm_tag, hub_op, hub_arr, alpha_sel in (
        ("C6_Gated_SlowFast_Ito", c5_h29_op, s_fin, inner_sel["alpha_3d"]),
        ("C6_Gated_SlowFast_Ito_qhp", c5_qhp_op, sq_fin, inner_sel["alpha_qhp"]),
    ):
        sde_hub_k1, _ = h6_c4.build_macro_controlled_sde(
            A_lin=hub_op["A"], B_lin=hub_op["B"], G_lin=hub_op["G"], b_lin=hub_op["b"],
            rbf_model=hub_op["rbf"], diff_model=hub_op["diff"], Q_1step=hub_op["Q_1step"], dt=1.0, kappa=1.0,
        )
        cal_bl = _correlated_blend_rollout(
            sde_raw=sde_raw_k1, x_fin=x_fin, sde_hub=sde_hub_k1, hub_state_arr=hub_arr,
            o0=o_fin[orig_cal6], s0=s_fin[orig_cal6], thr=huber_fin["thr"], alpha_hub=huber_fin["alpha"],
            cov_o_full=cov_o_coup18, kappa_blend=1.0, alpha_blend=alpha_sel,
            u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period,
            steps=h6_core.MACRO_STEPS, draws_per_block=MACRO_ANTI_DRAWS, record_id=record_id, fold=fold,
            model_tag=arm_tag, seed_stream="cal_k1", antithetic=True,
        )
        k_bl, nll_k1_bl, nll_c1_bl = h6_c4.select_c1_kappa_from_particles(
            cal_targets_w46=tgt_x_cal_w46, cal_pooled_w46=cal_bl["pooled"][:, :, 9:18],
            cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label=f"{arm_tag}_kappa",
        )
        del cal_bl
        gc.collect()

        sde_raw_bl, _ = h6_c4.build_macro_controlled_sde(
            A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
            rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=k_bl,
        )
        sde_hub_bl, _ = h6_c4.build_macro_controlled_sde(
            A_lin=hub_op["A"], B_lin=hub_op["B"], G_lin=hub_op["G"], b_lin=hub_op["b"],
            rbf_model=hub_op["rbf"], diff_model=hub_op["diff"], Q_1step=hub_op["Q_1step"], dt=1.0, kappa=k_bl,
        )
        tst_bl = _correlated_blend_rollout(
            sde_raw=sde_raw_bl, x_fin=x_fin, sde_hub=sde_hub_bl, hub_state_arr=hub_arr,
            o0=o_fin[test_origins], s0=s_fin[test_origins], thr=huber_fin["thr"], alpha_hub=huber_fin["alpha"],
            cov_o_full=cov_o_coup24, kappa_blend=k_bl, alpha_blend=alpha_sel,
            u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
            steps=h6_late.STRESS_STEPS, draws_per_block=MACRO_ANTI_DRAWS, record_id=record_id, fold=fold,
            model_tag=arm_tag, seed_stream="tst", antithetic=True,
        )
        arms_x[arm_tag] = {
            "config": {
                "alpha_blend": float(alpha_sel), "kappa": float(k_bl), "cal_nll_k1": float(nll_k1_bl), "cal_nll_c1": float(nll_c1_bl),
                "antithetic": True, "cov_estimator": "ledoit_wolf", "draws_per_block": MACRO_ANTI_DRAWS,
            },
            "windows_c1": h6_c4.evaluate_particle_windows(
                draws_a=tst_bl["draws_a"], draws_b=tst_bl["draws_b"], ode_mean=tst_bl["ode_mean"],
                targets_by_win=x_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
            ),
        }
        del tst_bl
        gc.collect()

    # Arm 5: Step 3 Semigroup-Aligned dt=1 Continuous Itô Generator inside consistent state s_fin
    dt1_nl_val = math.inf if inner_sel["align_nl_dt1"] is None else float(inner_sel["align_nl_dt1"])
    dt1_diff_lam = c5_task["part_b_models"]["ItoSDE_Fine_dt1"]["config"]["lambda_diff"]
    dt1_diff_val = math.inf if dt1_diff_lam is None else float(dt1_diff_lam)
    mdl_dt1_al = fit_semigroup_aligned_dt1_generator(
        s_arr=s_fin, u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, cal_cycles=fin_cal_rng,
        first_frame=first_frame, half_period=half_period, min_origin=min_origin,
        lam_nl=dt1_nl_val, lam_diff=dt1_diff_val, n_align_steps=inner_sel["align_steps_dt1"],
    )

    # Measure aligned dt=1 semigroup discrepancy against C5 macro VAR2_h29 on orig_cal1
    cal_dt1_h29 = h6_c5._rollout_fine_sde_substeps(
        model=mdl_dt1_al, s_arr=s_fin, u_nom=u_nom, origins=orig_cal1,
        first_frame=first_frame, half_period=half_period, macro_steps=1, mode="dt1",
        draws_per_block=1, kappa=1.0, record_id=record_id, fold=fold, seed_stream="sg_chk", deterministic_only=True,
    )["ode_mean"]
    drv_cal1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal1, h6_core.H, first_frame, half_period)
    macro_var_cal1 = z5["var_s_b"][None, :] + s_fin[orig_cal1] @ z5["var_s_A"].T + s_fin[orig_cal1 - h6_core.H] @ z5["var_s_B"].T + drv_cal1 @ z5["var_s_G"].T
    sg_aligned_rms = float(np.sqrt(np.mean(np.sum((cal_dt1_h29 - macro_var_cal1) ** 2, axis=1))))
    sg_aligned_rel = sg_aligned_rms / max(float(np.sqrt(np.mean(np.sum(s_fin[orig_cal1] ** 2, axis=1)))), 1e-8)

    # Calibrate aligned dt=1 in consistent space s_fin & gated original space x_fin
    cal_al = h6_c5._rollout_fine_sde_substeps(
        model=mdl_dt1_al, s_arr=s_fin, u_nom=u_nom, origins=orig_cal6,
        first_frame=first_frame, half_period=half_period, macro_steps=h6_core.MACRO_STEPS, mode="dt1",
        draws_per_block=FINE_ANTI_DRAWS, kappa=1.0, record_id=record_id, fold=fold, seed_stream="cal_k1", antithetic=True,
    )
    k_al_s, nll_al_s_k1, nll_al_s_c1 = h6_c5._select_extended_kappa_from_particles(
        cal_targets_w46=tgt_s_cal_w46, cal_pooled_w46=cal_al["pooled"][:, :, 9:18],
        cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label="C6_AlDt1_kappa_s",
    )
    cal_al_x = h6_c5._reconstruct_x_from_consistent_particles(
        s_pooled=cal_al["pooled"], s_ode_mean=cal_al["ode_mean"],
        o0=o_fin[orig_cal6], s0=s_fin[orig_cal6], thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        steps=h6_core.MACRO_STEPS, cov_o_full=cov_o_coup18, record_id=record_id, fold=fold,
        model_tag="C6_AlDt1", seed_stream="cal_x", in_place=True,
    )
    k_al_xhub, nll_al_x_k1, nll_al_x_c1 = h6_c5._select_extended_kappa_from_particles(
        cal_targets_w46=tgt_x_cal_w46, cal_pooled_w46=cal_al_x["pooled"][:, :, 9:18],
        cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label="C6_AlDt1_kappa_x",
    )
    del cal_al, cal_al_x
    gc.collect()

    tst_al_s = h6_c5._rollout_fine_sde_substeps(
        model=mdl_dt1_al, s_arr=s_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, macro_steps=h6_late.STRESS_STEPS, mode="dt1",
        draws_per_block=FINE_ANTI_DRAWS, kappa=k_al_s, record_id=record_id, fold=fold, seed_stream="tst_s", antithetic=True,
    )
    win_al_dt1_s = h6_c4.evaluate_particle_windows(
        draws_a=tst_al_s["draws_a"], draws_b=tst_al_s["draws_b"], ode_mean=tst_al_s["ode_mean"],
        targets_by_win=s_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
    )
    del tst_al_s
    gc.collect()

    # Rollout aligned dt=1 with kappa_x for coupled & gated original space evaluation
    tst_al_sx = h6_c5._rollout_fine_sde_substeps(
        model=mdl_dt1_al, s_arr=s_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, macro_steps=h6_late.STRESS_STEPS, mode="dt1",
        draws_per_block=FINE_ANTI_DRAWS, kappa=k_al_xhub, record_id=record_id, fold=fold, seed_stream="tst_x", antithetic=True,
    )
    tst_al_x = h6_c5._reconstruct_x_from_consistent_particles(
        s_pooled=tst_al_sx["pooled"], s_ode_mean=tst_al_sx["ode_mean"],
        o0=o_fin[test_origins], s0=s_fin[test_origins], thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        steps=h6_late.STRESS_STEPS, cov_o_full=cov_o_coup24, record_id=record_id, fold=fold,
        model_tag="C6_AlDt1", seed_stream="tst_x", kappa_o_scale=k_al_xhub, in_place=True,
    )
    del tst_al_sx
    al_blend = inner_sel["alpha_dt1"]
    if al_blend < 1.0:
        sde_raw_dt1mix, _ = h6_c4.build_macro_controlled_sde(
            A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
            rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=c4_op["kappa"],
        )
        tst_raw_f = h6_c4.rollout_macro_controlled_sde_particles(
            sde=sde_raw_dt1mix, state_all=x_fin, u_nom=u_nom, origins=test_origins,
            first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
            draws_per_block=FINE_ANTI_DRAWS, record_id=record_id, fold=fold,
            model_tag="C6_AlDt1_raw", seed_stream="tst_x", eval_dim=3, antithetic=True,
        )
        tst_al_x["pooled"] = np.float32(al_blend) * tst_al_x["pooled"] + np.float32(1.0 - al_blend) * tst_raw_f["pooled"]
        tst_al_x["ode_mean"] = al_blend * tst_al_x["ode_mean"] + (1.0 - al_blend) * tst_raw_f["ode_mean"]
        del tst_raw_f
    arms_x["C6_Gated_Semigroup_Aligned_dt1"] = {
        "config": {
            "align_steps": int(inner_sel["align_steps_dt1"]), "lam_nl": inner_sel["align_nl_dt1"],
            "alpha_blend": float(al_blend), "kappa_s": float(k_al_s), "kappa_x": float(k_al_xhub),
            "semigroup_h29_rel_rms": float(sg_aligned_rel), "antithetic": True, "cov_estimator": "ledoit_wolf", "draws_per_block": FINE_ANTI_DRAWS,
        },
        "windows_c1": h6_c4.evaluate_particle_windows(
            draws_a=tst_al_x["pooled"][:, :FINE_ANTI_DRAWS, :], draws_b=tst_al_x["pooled"][:, FINE_ANTI_DRAWS:, :],
            ode_mean=tst_al_x["ode_mean"], targets_by_win=x_targets_by_win, origins=test_origins,
            cycle_ids=test_cids, cycle_range=fin_tst_rng, cov_estimator="ledoit_wolf",
        ),
    }
    del tst_al_x
    gc.collect()

    # Contrasts: consistent space vs C5 VAR2_h29 / C5 ItoSDE_Fine_dt1; original space vs Arm1_C1, Arm3_C1, C4_semi, C5_h29
    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    arm1_c1 = c1_task["arms_C1"]["Arm1_state_h"]["windows"]
    arm3_c1 = c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"]
    c4_semi_c1 = c4_task["arms"]["C4_semiparam_ito_3d"]["windows_c1"]
    c5_var_s = c5_task["part_b_models"]["VAR2_h29"]["consistent_space"]["windows_c1"]
    c5_h29_s = c5_task["part_b_models"]["ItoSDE_Macro_h29"]["consistent_space"]["windows_c1"]
    c5_dt1_s = c5_task["part_b_models"]["ItoSDE_Fine_dt1"]["consistent_space"]["windows_c1"]
    c5_h29_x = c5_task["part_b_models"]["ItoSDE_Macro_h29"]["reconstructed_original_space"]["windows_c1"]

    contrasts_s: dict[str, Any] = {}
    contrasts_x: dict[str, Any] = {}
    for w in ("W_46", "W_68"):
        contrasts_s[w] = {
            "C6_Step1_Macro_Huber_AntiLW__minus__C5_Macro_h29": h6_late._paired_diff(win_h29_s[w], c5_h29_s[w], cycle_keys),
            "C6_Step1_Macro_Huber_AntiLW__minus__C5_VAR2_h29": h6_late._paired_diff(win_h29_s[w], c5_var_s[w], cycle_keys),
            "C6_Aligned_dt1__minus__C5_Fine_dt1": h6_late._paired_diff(win_al_dt1_s[w], c5_dt1_s[w], cycle_keys),
            "C6_Aligned_dt1__minus__C5_VAR2_h29": h6_late._paired_diff(win_al_dt1_s[w], c5_var_s[w], cycle_keys),
        }
        cxw: dict[str, Any] = {}
        for aname in ORIGINAL_SPACE_ARMS:
            aw = arms_x[aname]["windows_c1"][w]
            cxw[f"{aname}__minus__Arm1_C1"] = h6_late._paired_diff(aw, arm1_c1[w], cycle_keys)
            cxw[f"{aname}__minus__Arm3_C1"] = h6_late._paired_diff(aw, arm3_c1[w], cycle_keys)
        cxw["C6_Step1_Raw_Semi_AntiLW__minus__C4_Raw_Semi"] = h6_late._paired_diff(
            arms_x["C6_Step1_Raw_Semi_AntiLW"]["windows_c1"][w], c4_semi_c1[w], cycle_keys
        )
        cxw["C6_Step1_Macro_Huber_AntiLW__minus__C5_Macro_h29_x"] = h6_late._paired_diff(
            arms_x["C6_Step1_Macro_Huber_AntiLW"]["windows_c1"][w], c5_h29_x[w], cycle_keys
        )
        contrasts_x[w] = cxw

    # Archive complete C6 operators
    models_dir.mkdir(parents=True, exist_ok=True)
    out_npz = models_dir / f"record_{record_id}_fold_{fold}_c6_operators.npz"
    rbf_al = mdl_dt1_al["rbf_model"]
    diff_al = mdl_dt1_al["diff_model"]
    np.savez_compressed(
        out_npz,
        pca_mean=np.asarray(z5["pca_mean"], dtype=np.float64),
        pca_scale=np.asarray(z5["pca_scale"], dtype=np.float64),
        pca_components=np.asarray(z5["pca_components"], dtype=np.float64),
        pca_eigenvalues=np.asarray(z5["pca_eigenvalues"], dtype=np.float64),
        gate_alpha_3d=np.array([inner_sel["alpha_3d"]], dtype=np.float64),
        gate_alpha_qhp=np.array([inner_sel["alpha_qhp"]], dtype=np.float64),
        gate_alpha_dt1=np.array([inner_sel["alpha_dt1"]], dtype=np.float64),
        blend_kappa_3d=np.array([arms_x["C6_Gated_SlowFast_Ito"]["config"]["kappa"]], dtype=np.float64),
        blend_kappa_qhp=np.array([arms_x["C6_Gated_SlowFast_Ito_qhp"]["config"]["kappa"]], dtype=np.float64),
        al_dt1_A_rate=mdl_dt1_al["A_lin_rate"],
        al_dt1_B_vel_rate=mdl_dt1_al["B_vel_rate"],
        al_dt1_G_drv_rate=mdl_dt1_al["G_drv_rate"],
        al_dt1_b_rate=mdl_dt1_al["b_lin_rate"],
        al_dt1_Q_rate_1step=mdl_dt1_al["q_rate_1step"],
        al_dt1_rbf_z_mean=rbf_al["z_mean"],
        al_dt1_rbf_z_scale=rbf_al["z_scale"],
        al_dt1_rbf_centers=rbf_al["centers"],
        al_dt1_rbf_ell=np.array([rbf_al["ell"]], dtype=np.float64),
        al_dt1_rbf_phi_mean=rbf_al["phi_mean"],
        al_dt1_rbf_w_nl=rbf_al["w_nl"],
        al_dt1_rbf_clip_scale=rbf_al["clip_scale"],
        al_dt1_rbf_lam=np.array([dt1_nl_val], dtype=np.float64),
        al_dt1_diff_phi_mean=diff_al["phi_mean"],
        al_dt1_diff_phi_scale=diff_al["phi_scale"],
        al_dt1_diff_w=diff_al["w_diff"],
        al_dt1_diff_log_norm_shift=np.array([diff_al["log_norm_shift"]], dtype=np.float64),
        al_dt1_diff_lam=np.array([dt1_diff_val], dtype=np.float64),
        al_dt1_kappa_s=np.array([k_al_s], dtype=np.float64),
        al_dt1_kappa_x=np.array([k_al_xhub], dtype=np.float64),
        al_dt1_align_steps=np.array([inner_sel["align_steps_dt1"]], dtype=np.int64),
        semigroup_old_c5_rel_rms=np.array([c5_task["part_a_consistency_audit"]["robust_huber"]["semigroup_h29_dt1_vs_macro_rel_rms"]], dtype=np.float64),
        semigroup_aligned_rel_rms=np.array([sg_aligned_rel], dtype=np.float64),
        cycle_frames_L_r=np.array([int(cycle_frames)], dtype=np.int64),
        common_test_origins=test_origins,
        common_test_cycle_ids=test_cids,
    )

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": list(fin_tst_rng),
        "common_test_origin_count": int(test_origins.size),
        "operator_archive": {
            "path": out_npz.relative_to(h6_core.ROOT).as_posix() if out_npz.is_relative_to(h6_core.ROOT) else str(out_npz),
            "sha256": h6_core.sha256_file(out_npz),
            "bytes": int(out_npz.stat().st_size),
        },
        "inner_selection": inner_sel,
        "semigroup_alignment_audit": {
            "c5_unaligned_h29_rel_rms": float(c5_task["part_a_consistency_audit"]["robust_huber"]["semigroup_h29_dt1_vs_macro_rel_rms"]),
            "c6_aligned_h29_rel_rms": float(sg_aligned_rel),
            "delta_rel_rms": float(sg_aligned_rel - float(c5_task["part_a_consistency_audit"]["robust_huber"]["semigroup_h29_dt1_vs_macro_rel_rms"])),
        },
        "consistent_space_arms": {
            "C6_Step1_Macro_Huber_AntiLW_s": {"windows_c1": win_h29_s},
            "C6_Aligned_dt1_s": {"windows_c1": win_al_dt1_s},
        },
        "original_space_arms": arms_x,
        "contrasts_consistent_space": contrasts_s,
        "contrasts_original_space": contrasts_x,
    }


def _summarize_c6_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    n_t = len(keys)

    def _agg_contrasts(ckey: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        sample = tasks[keys[0]][ckey]
        for w in ("W_46", "W_68"):
            out[w] = {}
            for cname in sample[w]:
                dse = [float(tasks[k][ckey][w][cname]["cycle_equal_delta_trace_S_E"]) for k in keys]
                des = [float(tasks[k][ckey][w][cname]["cycle_equal_delta_es_mean"]) for k in keys]
                dnll = [float(tasks[k][ckey][w][cname]["cycle_equal_delta_nll_mean"]) for k in keys]
                out[w][cname] = {
                    "se_neg_tasks": int(sum(1 for x in dse if x < 0.0)),
                    "es_neg_tasks": int(sum(1 for x in des if x < 0.0)),
                    "nll_neg_tasks": int(sum(1 for x in dnll if x < 0.0)),
                    "mean_delta_trace_S_E": float(np.mean(dse)),
                    "mean_delta_es": float(np.mean(des)),
                    "mean_delta_nll": float(np.mean(dnll)),
                    "per_task_delta_trace_S_E": {k: float(tasks[k][ckey][w][cname]["cycle_equal_delta_trace_S_E"]) for k in keys},
                    "per_task_delta_es": {k: float(tasks[k][ckey][w][cname]["cycle_equal_delta_es_mean"]) for k in keys},
                }
        return out

    arms_x_sum: dict[str, Any] = {}
    for aname in ORIGINAL_SPACE_ARMS:
        arms_x_sum[aname] = {"windows": {}}
        for w in WINDOWS:
            eqs = [tasks[k]["original_space_arms"][aname]["windows_c1"][w]["cycle_equal_summary"] for k in keys]
            arms_x_sum[aname]["windows"][w] = {
                "mean_trace_S_E": float(np.mean([e["mean_error"]["trace_S_E"] for e in eqs])),
                "mean_trace_D_mean": float(np.mean([e["mean_error"]["trace_D_mean"] for e in eqs])),
                "mean_trace_centered": float(np.mean([e["mean_error"]["trace_centered"] for e in eqs])),
                "mean_es_c1": float(np.mean([e["es_mean"] for e in eqs])),
                "mean_nll_c1": float(np.mean([e["calibration"]["nll_mean"] for e in eqs])),
                "mean_cov90_c1": float(np.mean([e["calibration"]["coverage_90"] for e in eqs])),
            }

    sg_old = [float(tasks[k]["semigroup_alignment_audit"]["c5_unaligned_h29_rel_rms"]) for k in keys]
    sg_new = [float(tasks[k]["semigroup_alignment_audit"]["c6_aligned_h29_rel_rms"]) for k in keys]

    return {
        "task_keys": keys,
        "n_tasks": n_t,
        "semigroup_alignment_summary": {
            "mean_c5_unaligned_rel_rms": float(np.mean(sg_old)),
            "mean_c6_aligned_rel_rms": float(np.mean(sg_new)),
            "mean_delta_rel_rms": float(np.mean(sg_new) - np.mean(sg_old)),
        },
        "original_space_arms": arms_x_sum,
        "contrasts_consistent_space": _agg_contrasts("contrasts_consistent_space"),
        "contrasts_original_space": _agg_contrasts("contrasts_original_space"),
    }


def run_c6_gated_multiscale_ito(
    replication_path: Path = h6_c2.DEFAULT_REPLICATION_RESULTS,
    c1_path: Path = h6_c2.DEFAULT_C1_RESULTS,
    c4_path: Path = h6_c4.DEFAULT_C4_RESULTS,
    c5_path: Path = h6_c5.DEFAULT_C5_RESULTS,
    output_path: Path = DEFAULT_C6_RESULTS,
    models_dir: Path = C6_MODELS_DIR,
) -> dict[str, Any]:
    """Execute C6 control card across all 10 tasks and write c6_gated_multiscale_ito_results.json."""
    prev_results = h6_core.strict_json_load(replication_path)
    c1_results = h6_core.strict_json_load(c1_path)
    c4_results = h6_core.strict_json_load(c4_path)
    c5_results = h6_core.strict_json_load(c5_path)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()
    records_loaded = {rid: h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto) for rid in h6_late.ALL_RECORDS}

    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C6] Running {key}...", flush=True)
            tasks[key] = evaluate_c6_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key],
                c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key],
                c5_task=c5_results["tasks"][key],
                fold=fold,
                models_dir=models_dir,
            )
            gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c6_gated_multiscale_ito.v1",
        "status": "ok",
        "path_role": "C6: Antithetic+LedoitWolf evaluation parity, inner-gated slow-fast Ito fusion, & 29-step semigroup-aligned dt=1 generator",
        "operator_archives_dir": models_dir.relative_to(h6_core.ROOT).as_posix() if models_dir.is_relative_to(h6_core.ROOT) else str(models_dir),
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_c6_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_c6_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    payload = run_c6_gated_multiscale_ito()
    for role in ("exploratory_replication", "reference_baseline"):
        cs = payload["cohort_summaries"][role]
        sg = cs["semigroup_alignment_summary"]
        print(f"=== C6 {role} (n={cs['n_tasks']}) ===")
        print(f"  Semigroup h=29 rel RMS: C5_unaligned={sg['mean_c5_unaligned_rel_rms']:.4f} -> C6_aligned={sg['mean_c6_aligned_rel_rms']:.4f} ({sg['mean_delta_rel_rms']:+.4f})")
        print("  -- Consistent Space Step 1 & Aligned dt=1 --")
        for w in ("W_46", "W_68"):
            for cname, crow in cs["contrasts_consistent_space"][w].items():
                print(f"    [{w}] {cname:46s}: dSE={crow['mean_delta_trace_S_E']:+.4f} ({crow['se_neg_tasks']}/{cs['n_tasks']}), dES={crow['mean_delta_es']:+.4f}, dNLL={crow['mean_delta_nll']:+.4f}")
        print("  -- Original PCA Space (x_t) vs Arm1_C1 & Arm3_C1 --")
        for aname in ORIGINAL_SPACE_ARMS:
            w46 = cs["original_space_arms"][aname]["windows"]["W_46"]
            w68 = cs["original_space_arms"][aname]["windows"]["W_68"]
            c1d = cs["contrasts_original_space"]["W_46"][f"{aname}__minus__Arm1_C1"]
            c3d = cs["contrasts_original_space"]["W_46"][f"{aname}__minus__Arm3_C1"]
            c1d68 = cs["contrasts_original_space"]["W_68"][f"{aname}__minus__Arm1_C1"]
            print(
                f"    {aname:30s}: W46 SE={w46['mean_trace_S_E']:.4f} (ES={w46['mean_es_c1']:.4f}, NLL={w46['mean_nll_c1']:.4f}), "
                f"dA1={c1d['mean_delta_trace_S_E']:+.4f} ({c1d['se_neg_tasks']}/{cs['n_tasks']}), dA3={c3d['mean_delta_trace_S_E']:+.4f} ({c3d['se_neg_tasks']}/{cs['n_tasks']}) | "
                f"W68 SE={w68['mean_trace_S_E']:.4f}, dA1={c1d68['mean_delta_trace_S_E']:+.4f} ({c1d68['se_neg_tasks']}/{cs['n_tasks']}, dES={c1d68['mean_delta_es']:+.4f})"
            )


if __name__ == "__main__":
    main()
