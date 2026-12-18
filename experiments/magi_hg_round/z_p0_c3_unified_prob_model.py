"""Wave-4 Z-P0-C3 model: unified probability model (frozen observation calibration x probabilistic inference law).

Zero-refit: every input (dynamics a_c2/q_c2_opt, geometry c_all_anc/c_held_aug, observation
calibration r_d1/r_a3, ordering task_order, deterministic data transforms) is loaded from the
bit-validated param store ``results/magi_hg/z_p0_c2_param_store_v1/``. RNG streams are pure
functions of protocol seeds + (f_idx, b, origin) and are regenerated in-process exactly as
Z-P0-C1 does; hence execution is cache-free.

Metric mechanics replicate ``z_p0_c1_mismatch_attr_model._eval_arm_subset`` bit-for-bit for the
gaussian_kalman / t5_vb / t1_s3 inference modes so that H0 (C3-0=C1 A0, C3-1=C1 A3, C3-2=C1 A2)
is testable as bitwise equality against the frozen C1 archive.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import z_param_store as zstore
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm
from . import z_robust_t5_model as rt5m
from .z_p0_c1_mismatch_attr_model import run_kalman_general

SLICE_KEYS = ("primary_b180_m16", "sensitivity_b120_m16")

METRIC_KEYS_CORE = (
    "online_r_real",
    "online_r_bayes",
    "online_delta_mismatch",
    "online_recon_rmse",
    "gap30_r_real",
    "gap30_r_bayes",
    "gap30_delta_mismatch",
    "gap30_post_gap_rmse",
    "gap30_j_sync",
)
METRIC_KEYS_DIAG = (
    "omega_diag_excess_mean",
    "omega_diag_excess_max",
    "omega_diag_excess_frac_gt0",
    "omega_offdiag_rms",
    "innov_lag1_diag_abs_mean",
    "innov_lag1_fro_norm",
    "innov_cov_cond_mean",
    "probe_proj_innov_energy",
)
METRIC_KEYS_GUARD = ("spon_joint_nll", "spon_cov90", "spon_cov95")
METRIC_KEYS_GEN = ("log_psd_rmse", "acf_rmse", "spatial_cov_rmse")
METRIC_KEYS_SCALE = (
    "post_scale_mean",
    "post_scale_p90",
    "post_scale_min",
    "post_scale_max",
    "vb_lam_mean",
    "vb_lam_min",
    "vb_lam_p10",
    "rbpf_mean_ess",
    "rbpf_min_ess",
    "rbpf_resample_count",
)


def _slice_arrays(arrays: dict[str, np.ndarray], skey: str) -> dict:
    """Collect the per-slice frozen inputs needed for evaluation."""
    g = lambda k: arrays[f"fit__{skey}__{k}"]
    return {
        "b": int(arrays[f"scalar__{skey}__b"]),
        "r_d1": float(arrays[f"scalar__{skey}__r_d1"]),
        "a_c2": g("a_c2"),
        "q_c2_opt": g("q_c2_opt"),
        "c_all_anc": g("c_all_anc"),
        "c_held_aug": g("c_held_aug"),
        "mu_h": g("mu_h"),
        "obs_anc_spon": g("obs_anc_spon"),
        "r_a3": g("r_a3"),
        "task_order": np.asarray(g("task_order"), dtype=np.int64),
    }


def _regen_rng_streams(protocol: dict, f_idx: int, b: int, n_tot_m: int, n_held: int, spon_origins: np.ndarray) -> dict:
    """Regenerate RNG streams as pure functions of protocol seeds (identical derivation to C1)."""
    gen_cfg = protocol["model"]["generation"]
    prob_cfg = protocol["model"]["probabilistic"]
    ph = int(prob_cfg["path_horizon_s"])
    n_roll = int(gen_cfg["n_rollouts"])
    len_g = int(gen_cfg["length_s"])
    rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
    z0_aug = rng_g.standard_normal((n_roll, n_tot_m))
    eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot_m))
    er_19 = rng_g.standard_normal((n_roll, len_g, n_held))
    prob_normals = {
        int(o_t): np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
            (4, int(prob_cfg["energy_draws"]), ph * n_held)
        )
        for o_t in spon_origins
    }
    return {"z0_aug": z0_aug, "eq_aug": eq_aug, "er_19": er_19, "prob_normals": prob_normals}


def _run_inference_filters(
    inference: str,
    obs_sub: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_sub: np.ndarray,
    r_sub: np.ndarray,
    c_held: np.ndarray,
    bmask: np.ndarray,
    g0: int,
    g1: int,
    s0: int,
    s1: int,
    params_t5: dict,
    protocol: dict,
    f_idx: int,
    b_budget: int,
) -> tuple[dict, dict, np.ndarray, np.ndarray, dict]:
    """Run continuous + blackout-gap filters for one inference mode; mirrors C1 branches bitwise."""
    rcfg = protocol["model"]["robust_params"]
    t5cfg = protocol["model"]["t5"]
    diag: dict = {}

    if inference == "t5_vb":
        a0_5, nu5 = float(params_t5["a0_t5"]), float(params_t5["nu_t5"])
        f_cont = rt5m.run_t5_vb_filter(
            obs_sub, a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5,
            vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
        )
        f_gap = rt5m.run_t5_vb_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5,
            vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
            a_init=float(f_cont["a_t"][g0 - 1]), b_init=float(f_cont["b_t"][g0 - 1]),
        )
        s_var_cont = np.where(f_cont["a_t"] > 1.0, f_cont["b_t"] / np.maximum(f_cont["a_t"] - 1.0, 1e-9), f_cont["s_hat"])
        s_var_gap = np.where(f_gap["a_t"] > 1.0, f_gap["b_t"] / np.maximum(f_gap["a_t"] - 1.0, 1e-9), f_gap["s_hat"])
    elif inference == "t5_rbpf":
        a0_5, nu5 = float(params_t5["a0_t5"]), float(params_t5["nu_t5"])
        m_p = int(t5cfg["rbpf_particles"])
        ess_ratio = float(t5cfg["rbpf_ess_threshold_ratio"])
        seed_cont = int(t5cfg["rbpf_seed"]) + 1000 * int(f_idx) + int(b_budget)
        f_cont = rt5m.run_t5_rbpf_filter(
            obs_sub, a_m, q_m, c_sub, r_sub, nu_obs=nu5, a0=a0_5, use_global_scale=True,
            n_particles=m_p, ess_ratio=ess_ratio, seed=seed_cont, save_steps={g0 - 1},
        )
        f_gap = rt5m.run_t5_rbpf_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, nu_obs=nu5, a0=a0_5, use_global_scale=True,
            n_particles=m_p, ess_ratio=ess_ratio, seed=seed_cont + 99,
            blackout_mask=bmask, particle_state_init=f_cont["save_states"][g0 - 1],
        )
        s_var_cont = np.where(f_cont["a_t"] > 1.0, f_cont["b_t"] / np.maximum(f_cont["a_t"] - 1.0, 1e-9), f_cont["s_hat"])
        s_var_gap = np.where(f_gap["a_t"] > 1.0, f_gap["b_t"] / np.maximum(f_gap["a_t"] - 1.0, 1e-9), f_gap["s_hat"])
    elif inference == "t1_s3":
        s3_c = float(rcfg["s3_c"])
        f_cont = rsm.run_gaussian_or_s3_filter(obs_sub, a_m, q_m, c_sub, r_sub, mode="T1", s3_c=s3_c)
        f_gap = rsm.run_gaussian_or_s3_filter(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, mode="T1", s3_c=s3_c,
            blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
        )
        s_var_cont = np.ones(obs_sub.shape[0], dtype=np.float64)
        s_var_gap = np.ones(len(bmask), dtype=np.float64)
    elif inference == "gaussian_kalman":
        f_cont = run_kalman_general(obs_sub, a_m, q_m, c_sub, r_sub, c_held=c_held, diag_slice=(s0, s1))
        f_gap = run_kalman_general(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, blackout_mask=bmask,
            m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
        )
        s_var_cont = np.ones(obs_sub.shape[0], dtype=np.float64)
        s_var_gap = np.ones(len(bmask), dtype=np.float64)
        diag = f_cont["diag"]
    else:
        raise ValueError(f"unknown inference mode: {inference}")

    return f_cont, f_gap, s_var_cont, s_var_gap, diag


def eval_arm_subset_c3(
    inference: str,
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    r_mat_full: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    z0_aug: np.ndarray,
    eq_aug: np.ndarray,
    er_19: np.ndarray,
    protocol: dict,
    params_t5: dict,
    f_idx: int,
    b_budget: int,
    eval_guardrails: bool,
) -> dict[str, float]:
    """Evaluate a single (C3 arm, S_k) subset; bitwise replica of C1 ``_eval_arm_subset`` per inference mode.

    Extensions beyond C1: ``spon_cov95`` recorded (same CRN draws, zero RNG reordering), T5-law
    path scoring extended to the RBPF arm, scale-layer diagnostics per arm.
    """
    idx = np.asarray(anchor_idx, dtype=np.int64)
    k_cnt = len(idx)
    n_held = c_held.shape[0]
    ch_t = c_held.T
    c_sub = c_obs_full[idx]
    r_sub = r_mat_full[np.ix_(idx, idx)]
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    obs_sub = obs_anc_spon[:, idx]

    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(eval_iv[1])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    bmask = np.zeros(g1 - g0, dtype=bool)
    bmask[: int(gap_iv[1]) - g0] = True

    gen_cfg = protocol["model"]["generation"]
    prob_cfg = protocol["model"]["probabilistic"]

    f_cont, f_gap, s_var_cont, s_var_gap, diag = _run_inference_filters(
        inference, obs_sub, a_m, q_m, c_sub, r_sub, c_held, bmask, g0, g1, s0, s1,
        params_t5, protocol, f_idx, b_budget,
    )

    m_cont = f_cont["m"]
    p_cont = f_cont["p"]
    recon_pred = mu_h[None, :] + m_cont[s0:s1] @ ch_t
    r_real_on = float(np.mean(np.square(st_held[s0:s1] - recon_pred)))
    p_spon_phys = np.tensordot(s_var_cont[s0:s1], p_cont[s0:s1], axes=(0, 0)) / float(s1 - s0)
    r_bayes_on = float(np.trace(c_held @ p_spon_phys @ ch_t) / float(n_held)) + float(np.mean(s_var_cont[s0:s1])) * float(r_d1)
    delta_on = r_real_on - r_bayes_on

    m_gap_ev = f_gap["m"][-ev_len:]
    p_gap_ev = f_gap["p"][-ev_len:]
    sv_gap_ev = s_var_gap[-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    r_real_gap = float(np.mean(np.square(st_held[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred)))
    p_gap_phys = np.tensordot(sv_gap_ev, p_gap_ev, axes=(0, 0)) / float(ev_len)
    r_bayes_gap = float(np.trace(c_held @ p_gap_phys @ ch_t) / float(n_held)) + float(np.mean(sv_gap_ev)) * float(r_d1)
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    out: dict[str, float] = {
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": delta_on,
        "online_recon_rmse": float(math.sqrt(max(r_real_on, 0.0))),
        "gap30_r_real": r_real_gap,
        "gap30_r_bayes": r_bayes_gap,
        "gap30_delta_mismatch": r_real_gap - r_bayes_gap,
        "gap30_post_gap_rmse": float(math.sqrt(max(r_real_gap, 0.0))),
        "gap30_j_sync": j_sync,
    }
    if diag:
        for dk in METRIC_KEYS_DIAG:
            out[dk] = float(diag[dk])

    # Scale-layer diagnostics (audit evidence, not pass/fail): posterior physical scale time series
    sv_spon = s_var_cont[s0:s1]
    out["post_scale_mean"] = float(np.mean(sv_spon))
    out["post_scale_p90"] = float(np.quantile(sv_spon, 0.9))
    out["post_scale_min"] = float(np.min(sv_spon))
    out["post_scale_max"] = float(np.max(sv_spon))
    if inference == "t5_vb":
        lam_spon = np.asarray(f_cont["scale_factor"], dtype=np.float64)[s0:s1]
        out["vb_lam_mean"] = float(np.mean(lam_spon))
        out["vb_lam_min"] = float(np.min(lam_spon))
        out["vb_lam_p10"] = float(np.quantile(lam_spon, 0.1))
    elif inference == "t5_rbpf":
        out["rbpf_mean_ess"] = float(f_cont["mean_ess"])
        out["rbpf_min_ess"] = float(f_cont["min_ess"])
        out["rbpf_resample_count"] = float(f_cont["resample_count"])
        lam_spon = np.asarray(f_cont["scale_factor"], dtype=np.float64)[s0:s1]
        out["vb_lam_mean"] = float(np.mean(lam_spon))
        out["vb_lam_min"] = float(np.min(lam_spon))

    if eval_guardrails:
        _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
        orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
        pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
        n_es = int(prob_cfg["energy_draws"])
        s_mc = int(prob_cfg["path_mc_draws_k38"]) if k_cnt == c_obs_full.shape[0] else int(prob_cfg["path_mc_draws_sub"])
        mc_seed = int(prob_cfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 600
        nlls, cov90s, cov95s = [], [], []
        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
            nrm = prob_normals[o_i]
            if inference in ("t5_vb", "t5_rbpf"):
                sig_init_0 = zrhm.path_cov_init_block(ca_blocks, p_cont[o_i], np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q) + (sig_init_0 + sig_q).T)
                half_nu = 0.5 * float(params_t5["nu_t5"])
                rng_mc = np.random.default_rng([mc_seed, o_i, 5])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc, ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, _, c90_v, c95_v = rt5m._score_t5_path(
                    err_seq, sig_lat, r_held, float(f_cont["s_hat"][o_i]), 2.0 * float(f_cont["a_t"][o_i]),
                    nrm, gam_mc, gam_es, rng_mc,
                )
            else:
                sig_init = zrhm.path_cov_init_block(ca_blocks, p_cont[o_i], r_held, ph)
                sig_p = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
                nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, nrm[:2])
                sd_v = np.sqrt(np.maximum(np.diag(sig_p), 1e-18))
                c95_v = float(np.mean(np.abs(err_seq.ravel()) <= 1.959963984540054 * sd_v))
            nlls.append(nll_v)
            cov90s.append(c90_v)
            cov95s.append(c95_v)
        out["spon_joint_nll"] = float(np.mean(nlls))
        out["spon_cov90"] = float(np.mean(cov90s))
        out["spon_cov95"] = float(np.mean(cov95s))

        if k_cnt == c_obs_full.shape[0]:
            real_spon_held = st_held[s0:s1]
            if inference in ("t5_vb", "t5_rbpf"):
                extra_rng = np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 6])
                s_free = rt5m.generate_t5_crn(
                    a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19, extra_rng,
                    a_post=float(f_cont["a_t"][b_budget - 1]), b_post=float(f_cont["b_t"][b_budget - 1]),
                    nu_obs=float(params_t5["nu_t5"]),
                )
            else:
                s_free = rsm.generate_robust_crn(
                    "gaussian_ssm", a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19,
                    np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 0]),
                )
            g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
            out["log_psd_rmse"] = float(g_free["log_psd_rmse"])
            out["acf_rmse"] = float(g_free["acf_rmse"])
            out["spatial_cov_rmse"] = float(g_free["spatial_cov_rmse"])

    return out


def eval_fish_c3(bundle: dict, protocol: dict, f_idx: int) -> dict:
    """Evaluate all 6 C3 arms x k_grid on one fish from its frozen store bundle."""
    t0 = time.time()
    arrays = bundle["arrays"]
    st_held = arrays["data__fish__st_held"]
    n_anc = int(arrays["scalar__fish__n_anc"])
    n_held = int(arrays["scalar__fish__n_held"])

    clock = protocol["clock"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]
    guard_k = {int(k) for k in protocol["model"]["eval_guardrails_k"]}
    arm_order = list(protocol["arm_order"])
    arm_defs = protocol["arms"]

    spon_orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
    fish_name = str(bundle["meta"]["name"])

    fish_slices: dict[str, dict] = {}
    for skey in SLICE_KEYS:
        sa = _slice_arrays(arrays, skey)
        b = int(sa["b"])
        r_d1 = float(sa["r_d1"])
        task_order = sa["task_order"]
        n_tot_m = int(sa["a_c2"].shape[0])
        rngs = _regen_rng_streams(protocol, f_idx, b, n_tot_m, n_held, spon_orig_p)
        z0_aug, eq_aug, er_19, prob_normals = rngs["z0_aug"], rngs["eq_aug"], rngs["er_19"], rngs["prob_normals"]

        params_t5 = protocol["pinned_inputs"]["t5_params_pinned"][fish_name][skey]
        r_eye = r_d1 * np.eye(n_anc, dtype=np.float64)
        r_a3 = sa["r_a3"]

        arm_out: dict[str, dict] = {a: {} for a in arm_order}
        for arm in arm_order:
            adf = arm_defs[arm]
            r_use = r_a3 if adf["r_source"] == "a3_frozen" else r_eye
            inference = str(adf["inference"])
            for k_cnt in k_grid:
                k_s = str(k_cnt)
                subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
                ev = eval_arm_subset_c3(
                    inference, subset, st_held, sa["mu_h"], sa["obs_anc_spon"], sa["a_c2"], sa["q_c2_opt"],
                    sa["c_all_anc"], r_use, sa["c_held_aug"], r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                    prob_normals, z0_aug, eq_aug, er_19, protocol, params_t5, f_idx, b,
                    eval_guardrails=(k_cnt in guard_k),
                )
                arm_out[arm][k_s] = ev

        fish_slices[skey] = {"arms": arm_out}

    return {
        "name": fish_name,
        "elapsed_s": float(time.time() - t0),
        "slices": fish_slices,
    }


def compare_h0(rows_c3: dict, c1_rows: dict, k_grid: list[int]) -> dict:
    """Bitwise comparison of C3-0/C3-1/C3-2 against C1 archive A0/A3/A2 (H0 invariant)."""
    pairs = (("C3-0", "A0"), ("C3-1", "A3"), ("C3-2", "A2"))
    report: dict[str, dict] = {}
    worst = 0.0
    first_diff = None
    for arm_c3, arm_c1 in pairs:
        arm_rep = {"max_abs_err": 0.0, "n_compared": 0, "n_exact": 0}
        for fname, row in rows_c3.items():
            for skey in SLICE_KEYS:
                ev_c3 = row["slices"][skey]["arms"][arm_c3]
                ev_c1 = c1_rows[fname]["slices"][skey]["arms"][arm_c1]
                for k in k_grid:
                    k_s = str(int(k))
                    for mk, v3 in ev_c3[k_s].items():
                        if mk not in ev_c1[k_s]:
                            continue
                        v1 = float(ev_c1[k_s][mk])
                        v3f = float(v3)
                        arm_rep["n_compared"] += 1
                        d = abs(v1 - v3f)
                        if d == 0.0:
                            arm_rep["n_exact"] += 1
                        else:
                            arm_rep["max_abs_err"] = max(arm_rep["max_abs_err"], d)
                            worst = max(worst, d)
                            if first_diff is None:
                                first_diff = {"arm_c3": arm_c3, "arm_c1": arm_c1, "fish": fname, "slice": skey,
                                              "k": k_s, "metric": mk, "c3": v3f, "c1": v1, "abs_err": d}
        report[arm_c3] = arm_rep
    return {
        "pairs": report,
        "max_abs_err": float(worst),
        "bit_exact": bool(worst == 0.0),
        "first_diff": first_diff,
    }


def run_analysis(
    protocol: dict,
    store_dir,
    c1_rows: dict,
    max_fish: int | None = None,
) -> dict:
    """Zero-refit evaluation of the 6-arm C3 grid across fish, single-process sequential."""
    from pathlib import Path

    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]

    rows: dict[str, dict] = {}
    for f_idx, name in enumerate(fish):
        bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        out = eval_fish_c3(bundle, protocol, f_idx)
        rows[out["name"]] = {"slices": out["slices"], "elapsed_s": out["elapsed_s"]}
        print(f"[Z-P0-C3] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
        del bundle

    h0 = compare_h0(rows, c1_rows, k_grid)
    invariants = {
        "scored_fish": len(rows),
        "complete": len(rows) == len(fish_all),
        "h0_max_abs_err": float(h0["max_abs_err"]),
        "h0_bit_exact": bool(h0["bit_exact"]),
    }
    return {
        "invariants": invariants,
        "h0_comparison": h0,
        "rows": rows,
    }
