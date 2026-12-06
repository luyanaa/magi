"""D4: Bayesian Functional Distillation benchmark across teacher/sim/real-same/real-cross."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
DRIVE_ROOT = REPO_ROOT.parent
GLOWING_REPO = DRIVE_ROOT / "glowing-journey"
GLOWING_RUNS = DRIVE_ROOT / "glowing-journey_runs"
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
SALT_IDS_DIR = DRIVE_ROOT / "data_ladder" / "c_elegans_salt" / "calcium_ids"

for p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    BayesianFunctionalGraphDecoder,
    CausalHuberDecomposer,
    CausalPCAChart,
    CrossProtocolCouplingAdapter,
    DistilledFunctionalEnsemble,
    FunctionalGraphDecoder,
    OrthogonalStatefulDecoder,
    build_graph_controls,
    causal_lag_basis,
    distill_member_from_impulse_responses,
    epistemic_dynamical_observation_anova,
    estimate_positive_self_scale,
    load_anatomical_connectome,
    map_recording_connectome,
    map_recording_distilled_prior,
    orthogonal_residual_std,
)

DEFAULT_TEACHER_ENSEMBLE_PATH = ROUND_DIR / "d4_teacher_ensemble.npz"
DEFAULT_SIM_TEACHER_DATA_PATH = ROUND_DIR / "d4_sim_teacher_data.npz"
DEFAULT_FOLD0_MAP_PATH = ROUND_DIR / "d4_fold0_overlap_map.json"
DEFAULT_SIM_OUT = ROUND_DIR / "d4_sim_results.json"
DEFAULT_REAL_SAME_OUT = ROUND_DIR / "d4_real_same_results.json"
DEFAULT_REAL_CROSS_OUT = ROUND_DIR / "d4_real_cross_results.json"
DEFAULT_OUT_PATH = ROUND_DIR / "d4_results.json"

SEED42_HOFF_TGZ = GLOWING_RUNS / "colab" / "phase8a-fold0-factorial" / "run-J3tJy9" / "selected-arms" / "seed42_heterogeneous_off.tgz"
SEED42_HON_TGZ = GLOWING_RUNS / "colab" / "phase8a-fold0-factorial" / "run-J3tJy9" / "selected-arms" / "seed42_heterogeneous_on.tgz"
SEED43_HOFF_TGZ = GLOWING_RUNS / "colab" / "phase8a-fold0-factorial" / "run-J3tJy9" / "selected-arms" / "seed43_heterogeneous_off.tgz"
FOLD0_DEPLOY_TGZ = GLOWING_RUNS / "colab" / "phase8a-fold0-factorial" / "run-J3tJy9" / "deployment.tgz"
RANDI_CACHE_NPZ = GLOWING_RUNS / "cache" / "randi_causal_f32.npz"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.d4_bayesian_distillation.v1",
        "n_ensemble_members": 8,
        "tau_bins_s": [0.5, 1.5, 3.5, 7.5],
        "tau_ca_canon": 1.0,
        "dt_distill": 0.5,
        "lam_svi_grid": [0.0, 1.0, 5.0, 25.0, 100.0, 500.0, "inf"],
        "controls": ["Intact", "Disjoint", "Shuffled", "SignFlip"],
        "real_same_cohort": "RawRandi_top26_fold2",
        "real_cross_cohorts": ["Toyoshima_Benchmark5", "RawRandi_clean14", "HF_Venkatachalam2024"],
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def _find_tgz_member(tgz_path: Path, suffix: str = "vae_epoch_15.pt") -> str:
    with tarfile.open(tgz_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(suffix):
                return m.name
    raise FileNotFoundError(f"No archive member ending with {suffix!r} in {tgz_path}")


def _draw_posterior_samples(model, n_draws: int, seed: int):
    import pyro
    import torch
    from pyro_svi_c302 import extract_and_expand_posterior_samples

    np.random.seed(seed)
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)

    n = int(model.neuron_dim)
    dec = model.decoder
    pre_n = max(1, int(getattr(dec, "pre_vols", 40)))
    has_ssm = getattr(dec, "latent_ssm", None) is not None
    pre_obs = torch.zeros((1, pre_n, n), dtype=torch.float32) if has_ssm else None
    pre_mask = torch.ones((1, pre_n, n), dtype=torch.bool) if has_ssm else None
    gkw = dict(ExternalInput=torch.zeros((1, 20, n)), mask=None, y=None, noise_scale=torch.full((1, n), 0.15))
    if has_ssm:
        gkw["pre_stim_obs"] = pre_obs
        gkw["pre_stim_mask"] = pre_mask

    raw_samples = []
    with torch.no_grad():
        for _ in range(int(n_draws)):
            gtrace = pyro.poutine.trace(model.guide).get_trace(**gkw)
            # Extract per-draw sample dict (repeat_factor=1)
            raw_samples.append(extract_and_expand_posterior_samples(gtrace, repeat_factor=1))
    return raw_samples


def _expand_ps(ps_1: Mapping[str, Any], repeat_factor: int) -> dict[str, Any]:
    out = {}
    for k, v in ps_1.items():
        if hasattr(v, "shape") and v.ndim >= 1 and v.shape[0] == 1 and int(repeat_factor) > 1:
            out[k] = v.repeat(int(repeat_factor), *([1] * (v.ndim - 1)))
        else:
            out[k] = v
    return out


def _batched_svi_rollout(model, ps_1: Mapping[str, Any], stim_batch: np.ndarray, use_ssm_eps: bool = False, seed: int = 42) -> np.ndarray:
    """Roll out a single frozen theta sample over a batch of stimuli (B, T, N)."""
    import pyro
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)

    B, T, N = stim_batch.shape
    dec = model.decoder
    pre_n = max(1, int(getattr(dec, "pre_vols", 40)))
    has_ssm = getattr(dec, "latent_ssm", None) is not None
    ssm_dim = int(getattr(dec.latent_ssm, "total_z_dim", getattr(dec.latent_ssm, "z_dim", 16))) if has_ssm else 0
    pre_obs = torch.zeros((B, pre_n, N), dtype=torch.float32) if has_ssm else None
    pre_mask = torch.ones((B, pre_n, N), dtype=torch.bool) if has_ssm else None
    eps_t = (
        torch.randn((B, T + 1, ssm_dim), dtype=torch.float32)
        if (has_ssm and use_ssm_eps)
        else (torch.zeros((B, T + 1, ssm_dim), dtype=torch.float32) if has_ssm else None)
    )
    ps_b = _expand_ps(ps_1, B)
    stim_t = torch.from_numpy(np.asarray(stim_batch, dtype=np.float32))
    captured: Dict[str, Any] = {}
    orig = dec._rollout

    def _cap(*a, **kw):
        kw["return_trajectories"] = True
        y_o, v_o, ca_o = orig(*a, **kw)
        captured["y"] = y_o
        return y_o, v_o, ca_o

    dec._rollout = _cap
    try:
        with torch.no_grad(), pyro.poutine.condition(data=ps_b):
            model(ExternalInput=stim_t, pre_stim_obs=pre_obs, pre_stim_mask=pre_mask, sample_obs=False, ssm_eps=eps_t)
    finally:
        dec._rollout = orig
    return captured["y"].cpu().numpy().astype(np.float64)


def run_teacher_track(
    ensemble_path: Path = DEFAULT_TEACHER_ENSEMBLE_PATH,
    sim_data_path: Path = DEFAULT_SIM_TEACHER_DATA_PATH,
    fold0_map_path: Path = DEFAULT_FOLD0_MAP_PATH,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Run exclusively in glowing-journey venv to distill SVI teacher & save compact NPZ artifacts."""
    if str(GLOWING_REPO) not in sys.path:
        sys.path.insert(0, str(GLOWING_REPO))
    import d0_evoked_world as d0e
    import pyro
    import torch
    from tools.audit_5fold_mechanisms import _extract_posterior_median_sample

    t0_all = time.perf_counter()
    connectome = load_anatomical_connectome()
    A_union = connectome.A_union
    A_disjoint = build_graph_controls(A_union, seed=seed)["Disjoint"]
    e_dst, e_src = np.nonzero(A_union)
    d_dst, d_src = np.nonzero(A_disjoint)
    N = len(connectome.neuron_names)
    out_deg = np.sum(A_union, axis=0)
    top_targets = np.argsort(out_deg)[::-1]

    prev_cwd = os.getcwd()
    os.chdir(GLOWING_REPO)
    try:
        hoff42 = d0e._load_model(SEED42_HOFF_TGZ, _find_tgz_member(SEED42_HOFF_TGZ))
        hon42 = d0e._load_model(SEED42_HON_TGZ, _find_tgz_member(SEED42_HON_TGZ))
        hoff43 = d0e._load_model(SEED43_HOFF_TGZ, _find_tgz_member(SEED43_HOFF_TGZ))

        # Verify Pyro conditioning contract on model()
        med42 = _extract_posterior_median_sample(hoff42)
        n_ch = int(hoff42.neuron_dim)
        pre_n = max(1, int(getattr(hoff42.decoder, "pre_vols", 40)))
        has_ssm = getattr(hoff42.decoder, "latent_ssm", None) is not None
        pre_obs_p = torch.zeros((2, pre_n, n_ch)) if has_ssm else None
        pre_mask_p = torch.ones((2, pre_n, n_ch), dtype=torch.bool) if has_ssm else None
        ssm_dim = int(getattr(hoff42.decoder.latent_ssm, "total_z_dim", 16)) if has_ssm else 0
        eps_p = torch.zeros((2, 3, ssm_dim)) if has_ssm else None
        with pyro.poutine.trace() as tr, pyro.poutine.condition(data=_expand_ps(med42, 2)):
            hoff42(
                ExternalInput=torch.zeros((2, 2, n_ch)),
                pre_stim_obs=pre_obs_p,
                pre_stim_mask=pre_mask_p,
                sample_obs=False,
                ssm_eps=eps_p,
            )
        matched = [name for name, node in tr.trace.nodes.items() if node.get("type") == "sample" and name in med42]
        if len(matched) < 5:
            raise RuntimeError(f"Pyro condition verification failed: only {len(matched)} sites matched")

        # 1. Draw M=8 training posterior samples + verify batched repeat_factor broadcasts identically
        M = 8
        train_draws = _draw_posterior_samples(hoff42, n_draws=M, seed=seed)
        probe_zero_10 = np.zeros((10, 12, N), dtype=np.float32)
        y_zchk = _batched_svi_rollout(hoff42, train_draws[0], probe_zero_10, use_ssm_eps=False)
        batch_bcast_std = float(np.max(np.std(y_zchk, axis=0)))
        if batch_bcast_std > 1e-5:
            raise RuntimeError(f"Batch repeat_factor broadcast check failed: max std = {batch_bcast_std}")

        # 2. Functional-only 300-neuron impulse probing across M=8 members + median
        T_win = 24
        dt = 0.5
        u_pulse = np.zeros(T_win, dtype=np.float64)
        u_pulse[2:6] = 2.0
        zero_stim_1 = np.zeros((1, T_win, N), dtype=np.float32)
        batch_sz = 50

        W_self_list, W_edge_list, W_disj_list, G_list, Gd_list = [], [], [], [], []
        all_members = list(train_draws) + [med42]
        print(f"[D4-teacher] Probing 300 neurons x {len(all_members)} H/off teacher draws...", flush=True)
        for m_idx, ps in enumerate(all_members):
            y_zero = _batched_svi_rollout(hoff42, ps, zero_stim_1, use_ssm_eps=False)[0]  # (T_win, N)
            dy_all = np.zeros((N, T_win, N), dtype=np.float64)
            for s0 in range(0, N, batch_sz):
                s1 = min(N, s0 + batch_sz)
                stim_b = np.zeros((s1 - s0, T_win, N), dtype=np.float32)
                for local_k, j in enumerate(range(s0, s1)):
                    stim_b[local_k, 2:6, j] = 2.0
                yb = _batched_svi_rollout(hoff42, ps, stim_b, use_ssm_eps=False)
                dy_all[s0:s1] = yb - y_zero[None, :, :]
            ws, we, wed, g, gd = distill_member_from_impulse_responses(
                dy_all, u_pulse, dt, A_union, A_disjoint, tau_bins_s=(0.5, 1.5, 3.5, 7.5), tau_ca_canon=1.0
            )
            W_self_list.append(ws)
            W_edge_list.append(we)
            W_disj_list.append(wed)
            G_list.append(g)
            Gd_list.append(gd)

        W_self_arr = np.stack(W_self_list[:M], axis=0)
        W_edge_arr = np.stack(W_edge_list[:M], axis=0)
        epi_edge_std = float(np.mean(np.std(W_edge_arr, axis=0)))
        print(f"[D4-teacher] Distilled M={M} members; mean W_edge epistemic std = {epi_edge_std:.6f}", flush=True)
        if epi_edge_std <= 1e-6:
            raise RuntimeError(f"Teacher posterior draws collapsed: mean W_edge std = {epi_edge_std}")

        ensemble = DistilledFunctionalEnsemble(
            neuron_names=connectome.neuron_names,
            tau_bins_s=(0.5, 1.5, 3.5, 7.5),
            dt_distill=dt,
            tau_ca_canon=1.0,
            edge_dst=e_dst,
            edge_src=e_src,
            W_self_members=W_self_arr,
            W_edge_members=W_edge_arr,
            W_self_median=W_self_list[M],
            W_edge_median=W_edge_list[M],
            disjoint_dst=d_dst,
            disjoint_src=d_src,
            W_edge_disjoint_members=np.stack(W_disj_list[:M], axis=0),
            G_coupling_members=np.stack(G_list[:M], axis=0),
            G_coupling_disjoint_members=np.stack(Gd_list[:M], axis=0),
            metadata={
                "source_model": "seed42_heterogeneous_off",
                "seed": seed,
                "matched_pyro_sites": len(matched),
                "batch_bcast_max_std": batch_bcast_std,
                "mean_w_edge_epistemic_std": epi_edge_std,
            },
        )
        ensemble.save_npz(ensemble_path)

        # 3. Held-out teacher rollouts: 8 new seed42 draws + 4 independent seed43 draws
        held42_draws = _draw_posterior_samples(hoff42, n_draws=8, seed=20269001)
        held43_draws = _draw_posterior_samples(hoff43, n_draws=4, seed=20269043)

        # Protocol 1A: scarce repeated-target (ONLY 1 pulse per target in fit!)
        T_rep = 900
        fit_end_r, cal_end_r = 450, 675
        rep_targets = [int(t) for t in top_targets[:16]]
        stim_rep = np.zeros((T_rep, N), dtype=np.float32)
        pulses_rep: list[Tuple[int, int]] = []
        for k, tgt in enumerate(rep_targets):
            t0 = 15 + k * 26
            stim_rep[t0 : t0 + 4, tgt] = 2.0
            pulses_rep.append((tgt, t0))
        for k in range(8):
            t0 = 460 + k * 25
            tgt = rep_targets[(2 * k) % 16]
            stim_rep[t0 : t0 + 4, tgt] = 2.0
            pulses_rep.append((tgt, t0))
        for k in range(8):
            t0 = 685 + k * 25
            tgt = rep_targets[(2 * k + 1) % 16]
            stim_rep[t0 : t0 + 4, tgt] = 2.0
            pulses_rep.append((tgt, t0))

        # Protocol 1B: zero-shot unseen targets + 2-target superposition
        T_uns = 600
        stim_uns = np.zeros((T_uns, N), dtype=np.float32)
        uns_single = [int(t) for t in top_targets[16:26]]
        uns_pairs = [(int(top_targets[26 + 2 * k]), int(top_targets[27 + 2 * k])) for k in range(6)]
        pulses_uns_meta: list[list[int]] = []  # [t0, tgt1, tgt2 (-1 if single)]
        for k, tgt in enumerate(uns_single):
            t0 = 20 + k * 30
            stim_uns[t0 : t0 + 4, tgt] = 2.0
            pulses_uns_meta.append([t0, tgt, -1])
        for k, (ta, tb) in enumerate(uns_pairs):
            t0 = 330 + k * 40
            stim_uns[t0 : t0 + 4, ta] = 2.0
            stim_uns[t0 : t0 + 4, tb] = 2.0
            pulses_uns_meta.append([t0, ta, tb])

        print("[D4-teacher] Rolling out Protocol 1A/1B on held-out seed42 (8) & seed43 (4)...", flush=True)
        y_rep_42, _, _ = d0e._rollout(hoff42, stim_rep, held42_draws, use_ssm_eps=False, seed=seed + 101)
        y_rep_43, _, _ = d0e._rollout(hoff43, stim_rep, held43_draws, use_ssm_eps=False, seed=seed + 102)

        t0_svi = time.perf_counter()
        y_uns_42, _, _ = d0e._rollout(hoff42, stim_uns, held42_draws, use_ssm_eps=False, seed=seed + 201)
        svi_rollout_ms = float((time.perf_counter() - t0_svi) * 1000.0)
        y_uns_43, _, _ = d0e._rollout(hoff43, stim_uns, held43_draws, use_ssm_eps=False, seed=seed + 202)
        y_uns_zero_42, _, _ = d0e._rollout(hoff42, np.zeros_like(stim_uns), held42_draws, use_ssm_eps=False, seed=seed + 203)
        y_uns_zero_43, _, _ = d0e._rollout(hoff43, np.zeros_like(stim_uns), held43_draws, use_ssm_eps=False, seed=seed + 204)

        # Protocol 2: H/on nested 4 x 4 variance separation
        print("[D4-teacher] Rolling out Protocol 2 H/on 4x4 nested variance separation...", flush=True)
        hon_draws = _draw_posterior_samples(hon42, n_draws=4, seed=seed + 301)
        T_hon = 400
        stim_hon = np.zeros((T_hon, N), dtype=np.float32)
        hon_pulses: list[Tuple[int, int]] = []
        for k in range(10):
            t0 = 20 + k * 36
            tgt = int(top_targets[k])
            stim_hon[t0 : t0 + 4, tgt] = 2.0
            hon_pulses.append((tgt, t0))

        y_hon_det, _, _ = d0e._rollout(hon42, stim_hon, hon_draws, use_ssm_eps=False, seed=seed + 310)
        y_hon_nested = np.empty((4, 4, T_hon, N), dtype=np.float64)
        for mi in range(4):
            for ki in range(4):
                yk, _, _ = d0e._rollout(hon42, stim_hon, [hon_draws[mi]], use_ssm_eps=True, seed=seed + 400 + 10 * mi + ki)
                y_hon_nested[mi, ki] = yk[0]

        np.savez_compressed(
            sim_data_path,
            stim_rep=stim_rep.astype(np.float32),
            pulses_rep=np.asarray(pulses_rep, dtype=np.int64),
            fit_end_r=np.asarray([fit_end_r], dtype=np.int64),
            cal_end_r=np.asarray([cal_end_r], dtype=np.int64),
            y_rep_42=y_rep_42.astype(np.float32),
            y_rep_43=y_rep_43.astype(np.float32),
            stim_uns=stim_uns.astype(np.float32),
            pulses_uns=np.asarray(pulses_uns_meta, dtype=np.int64),
            y_uns_42=y_uns_42.astype(np.float32),
            y_uns_43=y_uns_43.astype(np.float32),
            y_uns_zero_42=y_uns_zero_42.astype(np.float32),
            y_uns_zero_43=y_uns_zero_43.astype(np.float32),
            svi_rollout_ms=np.asarray([svi_rollout_ms], dtype=np.float64),
            stim_hon=stim_hon.astype(np.float32),
            hon_pulses=np.asarray(hon_pulses, dtype=np.int64),
            y_hon_det=y_hon_det.astype(np.float32),
            y_hon_nested=y_hon_nested.astype(np.float32),
        )
    finally:
        os.chdir(prev_cwd)

    # Extract conservative Fold-0 train-overlap recording map
    cache = np.load(RANDI_CACHE_NPZ, allow_pickle=False)
    meta = json.loads(str(cache["meta_json"][0]))
    with tarfile.open(FOLD0_DEPLOY_TGZ, "r:gz") as tf:
        f0 = json.loads(tf.extractfile("inputs/fold_0.json").read())
    n_meta = len(meta)
    train_recs = sorted({str(meta[i]["rec_id"]) for i in f0["train"] if int(i) < n_meta})
    val_recs = sorted({str(meta[i]["rec_id"]) for i in f0["val"] if int(i) < n_meta})
    test_recs = sorted({str(meta[i]["rec_id"]) for i in f0["test"] if int(i) < n_meta})
    fold0_map = {
        "caveat": (
            f"Local randi_causal_f32.npz has {n_meta} trials vs remote Colab deployment fold_0.json "
            "built against 3184 trials (0f5a3f72). Overlap stratification uses this conservative mapping."
        ),
        "train_rec_ids": train_recs,
        "val_rec_ids": val_recs,
        "test_rec_ids": test_recs,
    }
    fold0_map_path.write_text(json.dumps(fold0_map, indent=2), encoding="utf-8")

    elapsed = float(time.perf_counter() - t0_all)
    print(f"[D4-teacher] Completed in {elapsed:.1f}s (SVI 8-draw rollout_ms={svi_rollout_ms:.1f}ms)", flush=True)
    return {
        "elapsed_s": elapsed,
        "svi_rollout_ms": svi_rollout_ms,
        "mean_w_edge_epistemic_std": epi_edge_std,
        "n_fold0_train_recs": len(train_recs),
    }


def _gaussian_nll_per_elem(y_true: np.ndarray, mu: np.ndarray, var: np.ndarray, obs_floor: float) -> float:
    v = np.maximum(var, 0.0) + float(obs_floor)
    return float(0.5 * np.mean(np.log(2.0 * np.pi * v) + ((y_true - mu) ** 2) / v))


def _energy_score(samples: np.ndarray, obs: np.ndarray) -> float:
    """Empirical Energy Score over (M, D) samples and (D,) observation."""
    M = samples.shape[0]
    term1 = float(np.mean(np.linalg.norm(samples - obs[None, :], axis=1)))
    if M <= 1:
        return term1
    diff = samples[:, None, :] - samples[None, :, :]
    norms = np.linalg.norm(diff, axis=2)
    term2 = float(np.sum(norms) / (M * (M - 1)))
    return term1 - 0.5 * term2


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def _lag_acf_vec(mat: np.ndarray, max_lag: int = 5) -> np.ndarray:
    """Mean per-channel ACF over lags 1..max_lag for (T, D) window."""
    xc = mat - np.mean(mat, axis=0, keepdims=True)
    denom = np.sum(xc * xc, axis=0)
    active = denom > 1e-12
    out = []
    for lag in range(1, max_lag + 1):
        if mat.shape[0] <= lag or not np.any(active):
            out.append(0.0)
        else:
            cov = np.sum(xc[lag:] * xc[:-lag], axis=0)
            out.append(float(np.mean(cov[active] / denom[active])))
    return np.asarray(out, dtype=np.float64)


def _eval_ensemble_pulse_windows(
    pred_ens: np.ndarray,      # (M_pred, T, C)
    truth_draws: np.ndarray,   # (M_true, T, C)
    pulses: Sequence[Tuple[Sequence[int], int]],  # (list_of_targets, t0)
    A_intact: np.ndarray,
    obs_var_floor: float,
    eval_len: int = 10,
    baseline_len: int = 4,
) -> dict[str, Any]:
    """Evaluate trajectory & epistemic uncertainty metrics on pulse windows."""
    M_pred, T, C = pred_ens.shape
    M_true = truth_draws.shape[0]
    y_mean_true = np.mean(truth_draws, axis=0)
    pred_mean = np.mean(pred_ens, axis=0)
    pred_var = np.var(pred_ens, axis=0)

    dir_mses, hop1_mses, off_mses = [], [], []
    dir_abs, off_abs = [], []
    k_true_h1, k_hat_h1 = [], []
    k_true_dir, k_hat_dir = [], []
    h1_nlls, h1_ess, h1_acfs = [], [], []
    sig_pred_list, err_true_list, cov90_list = [], [], []

    # Pre-stimulus baseline variance for held-out floor check
    for tgts, t0 in pulses:
        if t0 + 1 + eval_len > T or t0 < baseline_len:
            continue
        win = slice(t0 + 1, t0 + 1 + eval_len)
        b_win = slice(t0 - baseline_len, t0)
        tgt_arr = np.asarray(tgts, dtype=bool)
        if tgt_arr.dtype != bool or tgt_arr.shape != (C,):
            m_t = np.zeros(C, dtype=bool)
            for ti in tgts:
                if int(ti) >= 0:
                    m_t[int(ti)] = True
            tgt_arr = m_t

        # Baseline-subtracted kernels per draw
        y_k_draws = truth_draws[:, win, :] - np.mean(truth_draws[:, b_win, :], axis=1, keepdims=True)
        p_k_draws = pred_ens[:, win, :] - np.mean(pred_ens[:, b_win, :], axis=1, keepdims=True)
        y_k_mean = np.mean(y_k_draws, axis=0)
        p_k_mean = np.mean(p_k_draws, axis=0)

        # Direct targets: compare mean predictions against each held-out draw
        dir_mses.append(float(np.mean((pred_mean[win][:, tgt_arr] - truth_draws[:, win][:, :, tgt_arr]) ** 2)))
        dir_abs.append(float(np.mean(np.abs(p_k_mean[:, tgt_arr]))))
        k_true_dir.append(y_k_mean[:, tgt_arr].reshape(-1))
        k_hat_dir.append(p_k_mean[:, tgt_arr].reshape(-1))

        off_mask = ~tgt_arr
        off_mses.append(float(np.mean((pred_mean[win][:, off_mask] - truth_draws[:, win][:, :, off_mask]) ** 2)))
        off_abs.append(float(np.mean(np.abs(p_k_mean[:, off_mask]))))

        # Union of 1-hop anatomical neighbors of stimulated targets (excluding direct targets)
        nbr_mask = np.any(A_intact[:, tgt_arr], axis=1) & (~tgt_arr)
        nbrs = np.flatnonzero(nbr_mask)
        if nbrs.size > 0:
            hop1_mses.append(float(np.mean((pred_mean[win][:, nbrs] - truth_draws[:, win][:, :, nbrs]) ** 2)))
            k_true_h1.append(y_k_mean[:, nbrs].reshape(-1))
            k_hat_h1.append(p_k_mean[:, nbrs].reshape(-1))

            # Probabilistic calibration over ensemble members (per true draw)
            mu_h1 = p_k_mean[:, nbrs]
            var_h1 = np.var(p_k_draws[:, :, nbrs], axis=0)
            q05 = np.percentile(p_k_draws[:, :, nbrs], 5.0, axis=0) - 1.645 * np.sqrt(obs_var_floor)
            q95 = np.percentile(p_k_draws[:, :, nbrs], 95.0, axis=0) + 1.645 * np.sqrt(obs_var_floor)
            for md in range(M_true):
                obs_md = y_k_draws[md, :, nbrs]  # wait: indexing (eval_len, len(nbrs)) cleanly
                obs_md = y_k_draws[md][:, nbrs]
                h1_nlls.append(_gaussian_nll_per_elem(obs_md, mu_h1, var_h1, obs_var_floor))
                h1_ess.append(_energy_score(p_k_draws[:, :, nbrs].reshape(M_pred, -1), obs_md.reshape(-1)))
                cov90_list.append(float(np.mean((obs_md >= q05) & (obs_md <= q95))))
                sig_pred_list.append(np.sqrt(var_h1).reshape(-1))
                err_true_list.append(np.abs(obs_md - mu_h1).reshape(-1))

            acf_true = np.mean([_lag_acf_vec(y_k_draws[md][:, nbrs], max_lag=5) for md in range(M_true)], axis=0)
            acf_pred = np.mean([_lag_acf_vec(p_k_draws[mp][:, nbrs], max_lag=5) for mp in range(M_pred)], axis=0)
            h1_acfs.append(float(np.mean((acf_pred - acf_true) ** 2)))

    def _corr(al, bl):
        if not al:
            return None
        a, b = np.concatenate(al), np.concatenate(bl)
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    true_epi_var = float(np.mean(np.var(truth_draws, axis=0))) if M_true > 1 else 0.0
    pred_epi_var = float(np.mean(pred_var)) if M_pred > 1 else 0.0
    t_over_off = (float(np.mean(dir_abs)) / max(float(np.mean(off_abs)), 1e-12)) if dir_abs else None

    return {
        "n_pulses": len(dir_mses),
        "direct_mse": float(np.mean(dir_mses)) if dir_mses else None,
        "hop1_mse": float(np.mean(hop1_mses)) if hop1_mses else None,
        "offtarget_mse": float(np.mean(off_mses)) if off_mses else None,
        "direct_kernel_corr": _corr(k_true_dir, k_hat_dir),
        "hop1_kernel_corr": _corr(k_true_h1, k_hat_h1),
        "target_over_off": t_over_off,
        "hop1_nll": float(np.mean(h1_nlls)) if h1_nlls else None,
        "hop1_es": float(np.mean(h1_ess)) if h1_ess else None,
        "hop1_acf_mse": float(np.mean(h1_acfs)) if h1_acfs else None,
        "epistemic_var": pred_epi_var,
        "true_epistemic_var": true_epi_var,
        "epistemic_std_ratio": float(np.sqrt(pred_epi_var) / max(np.sqrt(true_epi_var), 1e-12)) if M_true > 1 else None,
        "epistemic_spread_spearman_r": _spearman_corr(np.concatenate(sig_pred_list), np.concatenate(err_true_list)) if sig_pred_list else 0.0,
        "epistemic_90_coverage": float(np.mean(cov90_list)) if cov90_list else None,
    }


def run_sim_track(
    ensemble_path: Path = DEFAULT_TEACHER_ENSEMBLE_PATH,
    sim_data_path: Path = DEFAULT_SIM_TEACHER_DATA_PATH,
    output_path: Path = DEFAULT_SIM_OUT,
    seed: int = 20261206,
) -> dict[str, Any]:
    ens = DistilledFunctionalEnsemble.load_npz(ensemble_path)
    data = np.load(sim_data_path, allow_pickle=False)
    N = ens.n_neurons
    A_intact = np.zeros((N, N), dtype=bool)
    A_intact[ens.edge_dst, ens.edge_src] = True
    np.fill_diagonal(A_intact, False)
    dt = float(ens.dt_distill)
    decay_canon = np.full(N, float(np.exp(-dt / ens.tau_ca_canon)), dtype=np.float64)
    all_ones = np.ones(N, dtype=bool)

    priors = {
        mode: map_recording_distilled_prior(ens.neuron_names, all_ones, ens, control_mode=mode, seed=seed)
        for mode in ("Intact", "Disjoint", "Shuffled", "SignFlip")
    }
    # Median-collapsed prior for D4-A_MeanTeacher
    ens_med = DistilledFunctionalEnsemble(
        neuron_names=ens.neuron_names,
        tau_bins_s=ens.tau_bins_s,
        dt_distill=dt,
        tau_ca_canon=ens.tau_ca_canon,
        edge_dst=ens.edge_dst,
        edge_src=ens.edge_src,
        W_self_members=ens.W_self_median[None, :, :],
        W_edge_members=ens.W_edge_median[None, :, :],
        W_self_median=ens.W_self_median,
        W_edge_median=ens.W_edge_median,
        disjoint_dst=ens.disjoint_dst,
        disjoint_src=ens.disjoint_src,
        W_edge_disjoint_members=ens.W_edge_disjoint_members[:1],
        G_coupling_members=np.mean(ens.G_coupling_members, axis=0, keepdims=True),
        G_coupling_disjoint_members=np.mean(ens.G_coupling_disjoint_members, axis=0, keepdims=True),
    )
    prior_med = map_recording_distilled_prior(ens.neuron_names, all_ones, ens_med, control_mode="Intact", seed=seed)

    # --- 1. Protocol 1B: Zero-shot unseen targets + 2-target superposition ---
    stim_uns = np.asarray(data["stim_uns"], dtype=np.float64)
    pulses_uns_raw = np.asarray(data["pulses_uns"], dtype=np.int64)
    pulses_uns = [([int(r[1])] + ([int(r[2])] if int(r[2]) >= 0 else []), int(r[0])) for r in pulses_uns_raw]
    dy_uns_42 = np.asarray(data["y_uns_42"], dtype=np.float64) - np.asarray(data["y_uns_zero_42"], dtype=np.float64)
    dy_uns_43 = np.asarray(data["y_uns_43"], dtype=np.float64) - np.asarray(data["y_uns_zero_43"], dtype=np.float64)

    u_dum = np.zeros((10, N), dtype=np.float64)
    zero_shot_arms: dict[str, BayesianFunctionalGraphDecoder] = {}
    for arm_name, pr in [
        ("D4-A_MeanTeacher", prior_med),
        ("D4-B_FrozenEnsemble_ZeroShot", priors["Intact"]),
        ("D4-B_Ctrl_Disjoint", priors["Disjoint"]),
        ("D4-B_Ctrl_Shuffled", priors["Shuffled"]),
        ("D4-B_Ctrl_SignFlip", priors["SignFlip"]),
    ]:
        zero_shot_arms[arm_name] = BayesianFunctionalGraphDecoder(
            self_prior_mode="svi_ensemble", lam_svi_grid=(float("inf"),)
        ).fit(u_dum, u_dum, u_dum, u_dum, dt=dt, prior=pr, decay_per_channel=decay_canon, g_scale_override=1.0)

    # Measure student M=8 wall-clock rollout speed on T=600
    t0_stu = time.perf_counter()
    pred_frozen = zero_shot_arms["D4-B_FrozenEnsemble_ZeroShot"].predict_delta_ensemble(
        stim_uns, dt=dt, decay_per_channel=decay_canon
    )
    student_rollout_ms = float((time.perf_counter() - t0_stu) * 1000.0)
    svi_rollout_ms = float(data["svi_rollout_ms"][0])
    speedup_ratio = float(svi_rollout_ms / max(student_rollout_ms, 1e-6))

    pred_zs: dict[str, np.ndarray] = {
        "D4-0_NoOpto": np.zeros_like(pred_frozen[:1]),
        "D4-B_FrozenEnsemble_ZeroShot": pred_frozen,
        "D4-B_Wrong_PerStepResample": zero_shot_arms["D4-B_FrozenEnsemble_ZeroShot"].predict_delta_ensemble(
            stim_uns, dt=dt, decay_per_channel=decay_canon, per_step_resample_rng=np.random.default_rng(seed + 55)
        ),
    }
    for arm_name in ("D4-A_MeanTeacher", "D4-B_Ctrl_Disjoint", "D4-B_Ctrl_Shuffled", "D4-B_Ctrl_SignFlip"):
        pred_zs[arm_name] = zero_shot_arms[arm_name].predict_delta_ensemble(stim_uns, dt=dt, decay_per_channel=decay_canon)

    obs_floor_uns = 1e-4
    unseen_res = {"seed42_heldout": {}, "seed43_cross_seed": {}, "svi_rollout_ms": svi_rollout_ms, "student_rollout_ms": student_rollout_ms, "speedup_ratio": speedup_ratio}
    for arm_name, p_ens in pred_zs.items():
        unseen_res["seed42_heldout"][arm_name] = _eval_ensemble_pulse_windows(p_ens, dy_uns_42, pulses_uns, A_intact, obs_floor_uns)
        unseen_res["seed43_cross_seed"][arm_name] = _eval_ensemble_pulse_windows(p_ens, dy_uns_43, pulses_uns, A_intact, obs_floor_uns)

    # --- 2. Protocol 1A: Scarce repeated-target MAP vs ZeroSVI & negative controls ---
    import d3_functional_graph_decoder as d3b

    stim_rep = np.asarray(data["stim_rep"], dtype=np.float64)
    pulses_rep = [(int(r[0]), int(r[1])) for r in np.asarray(data["pulses_rep"], dtype=np.int64)]
    fit_end_r = int(data["fit_end_r"][0])
    cal_end_r = int(data["cal_end_r"][0])
    T_rep = stim_rep.shape[0]
    test_pulses_rep = [([j], t0 - cal_end_r) for j, t0 in pulses_rep if t0 >= cal_end_r]

    def _run_scarce_on_cohort(y_ens: np.ndarray) -> dict[str, Any]:
        # Evaluate mean-fit across held-out teacher draws (plus shared D4-C probabilistic evaluation)
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        lam_selected = []
        for d_idx in range(y_ens.shape[0]):
            y = y_ens[d_idx]
            chart = CausalPCAChart(dim=3).fit(y[:fit_end_r])
            y_std = chart.standardize(y)
            x = chart.project_std(y_std)
            huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end_r], cycle_frames=10)
            s, o = huber.transform(x)

            dec_a = OrthogonalStatefulDecoder().fit(
                chart,
                y_std[:fit_end_r], x[:fit_end_r], s[:fit_end_r], o[:fit_end_r],
                y_std[fit_end_r:cal_end_r], x[fit_end_r:cal_end_r], s[fit_end_r:cal_end_r], o[fit_end_r:cal_end_r],
                dt=dt,
            )
            base_fit, _ = dec_a.predict_mean_sequence(chart, y_std[:fit_end_r], x[:fit_end_r], s[:fit_end_r], o[:fit_end_r], dt=dt)
            base_cal, _ = dec_a.predict_mean_sequence(
                chart, y_std[fit_end_r:cal_end_r], x[fit_end_r:cal_end_r], s[fit_end_r:cal_end_r], o[fit_end_r:cal_end_r],
                dt=dt, s_prev_init=s[fit_end_r - 1],
            )
            base_full = d3b._open_loop_pulse_base_predictions(
                dec_a, chart, y_std, x, s, o, dt,
                [(j, t0) for j, t0 in pulses_rep if t0 >= cal_end_r],
                test_start=cal_end_r, test_end=T_rep, eval_len=10,
            )
            base_test = base_full[cal_end_r:T_rep]
            res_fit = y_std[:fit_end_r] - base_fit
            res_cal = y_std[fit_end_r:cal_end_r] - base_cal
            decay_ch = dec_a.stateful.decay_per_channel_
            psi_fit = causal_lag_basis(stim_rep[:fit_end_r], dt=dt)
            psi_cal = causal_lag_basis(stim_rep[fit_end_r:cal_end_r], dt=dt, psi0=psi_fit[-1])
            obs_floor = float(np.mean(np.var(res_fit[:14], axis=0))) + 1e-4

            arm_defs = [
                ("D4-0_NoOpto", None, None),
                ("D4-0_ZeroSVI", priors["Intact"], (0.0,)),
                ("D4-A_MeanTeacher", prior_med, (float("inf"),)),
                ("D4-B_FrozenEnsemble_ZeroShot", priors["Intact"], (float("inf"),)),
                ("D4-C_BayesianPrior_MAP", priors["Intact"], (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf"))),
                ("D4-C_Ctrl_Disjoint", priors["Disjoint"], (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf"))),
                ("D4-C_Ctrl_Shuffled", priors["Shuffled"], (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf"))),
                ("D4-C_Ctrl_SignFlip", priors["SignFlip"], (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf"))),
            ]
            for arm_name, pr, lams in arm_defs:
                if pr is None:
                    pred_e = base_test[None, :, :]
                else:
                    dec = BayesianFunctionalGraphDecoder(
                        self_prior_mode="d3_ridge", lam_svi_grid=lams
                    ).fit(
                        stim_rep[:fit_end_r], res_fit,
                        stim_rep[fit_end_r:cal_end_r], res_cal,
                        dt=dt, prior=pr, decay_per_channel=decay_ch, channel_scales=chart.std_,
                    )
                    if arm_name == "D4-C_BayesianPrior_MAP":
                        lam_selected.append(float(dec.lam_svi_) if np.isfinite(dec.lam_svi_) else -1.0)
                    delta_e = dec.predict_delta_ensemble(
                        stim_rep[cal_end_r:T_rep], dt=dt, decay_per_channel=decay_ch, psi0=psi_cal[-1]
                    )
                    pred_e = base_test[None, :, :] + delta_e
                sc = _eval_ensemble_pulse_windows(
                    pred_e, y_std[cal_end_r:T_rep][None, :, :], test_pulses_rep, A_intact, obs_floor
                )
                arm_rows.setdefault(arm_name, []).append(sc)

        summary = {}
        for k, rows in arm_rows.items():
            summary[k] = {
                mk: float(np.mean([r[mk] for r in rows])) if all(r[mk] is not None for r in rows) else None
                for mk in rows[0]
            }
        summary["_selected_lam_svi"] = lam_selected
        return summary

    scarce_res = {
        "seed42_heldout": _run_scarce_on_cohort(np.asarray(data["y_rep_42"], dtype=np.float64)),
        "seed43_cross_seed": _run_scarce_on_cohort(np.asarray(data["y_rep_43"], dtype=np.float64)),
    }

    # --- 3. Protocol 2: H/on 3-way ANOVA variance separation ---
    y_hon_nested = np.asarray(data["y_hon_nested"], dtype=np.float64)
    y_hon_det = np.asarray(data["y_hon_det"], dtype=np.float64)
    stim_hon = np.asarray(data["stim_hon"], dtype=np.float64)
    hon_pulses = [(int(r[0]), int(r[1])) for r in np.asarray(data["hon_pulses"], dtype=np.int64)]

    # Baseline-subtract pre-stim mean on H/on and restrict ANOVA to evoked post-pulse windows
    y_hon_c = y_hon_nested - np.mean(y_hon_nested[:, :, :15, :], axis=2, keepdims=True)
    # Estimate true dynamical AR(1) residual parameters from H/on (stochastic - deterministic mean over 4 seeds)
    dyn_res = y_hon_nested - y_hon_det[:, None, :, :]
    dyn_phi = float(np.clip(np.sum(dyn_res[:, :, 1:, :] * dyn_res[:, :, :-1, :]) / max(float(np.sum(dyn_res[:, :, :-1, :] ** 2)), 1e-12), 0.0, 0.98))
    dyn_innov_std = float(np.std(dyn_res[:, :, 1:, :] - dyn_phi * dyn_res[:, :, :-1, :]))

    # Extract 1-hop windows over hon_pulses for true H/on vs frozen student+dyn vs perstep resample+dyn
    pred_hon_frozen = zero_shot_arms["D4-B_FrozenEnsemble_ZeroShot"].predict_delta_ensemble(
        stim_hon, dt=dt, decay_per_channel=decay_canon
    )[:4]
    pred_hon_resamp = zero_shot_arms["D4-B_FrozenEnsemble_ZeroShot"].predict_delta_ensemble(
        stim_hon, dt=dt, decay_per_channel=decay_canon, per_step_resample_rng=np.random.default_rng(seed + 77)
    )[:4]

    rng_dyn = np.random.default_rng(seed + 88)
    ar1_noise = np.zeros((4, 4, stim_hon.shape[0], N), dtype=np.float64)
    for t in range(1, stim_hon.shape[0]):
        ar1_noise[:, :, t, :] = dyn_phi * ar1_noise[:, :, t - 1, :] + rng_dyn.normal(0.0, dyn_innov_std, size=(4, 4, N))

    stu_frozen_nested = pred_hon_frozen[:, None, :, :] + ar1_noise
    stu_resamp_nested = pred_hon_resamp[:, None, :, :] + ar1_noise

    # Gather pulse-window 1-hop tensors (4, 4, n_p*10, C_avg) using flat channel slice per pulse
    def _gather_hop1_windows(nested_arr: np.ndarray) -> np.ndarray:
        chunks = []
        for tgt, t0 in hon_pulses:
            nbrs = np.flatnonzero(A_intact[:, tgt])
            nbrs = nbrs[nbrs != tgt]
            if nbrs.size > 0 and t0 + 11 <= nested_arr.shape[2]:
                chunks.append(nested_arr[:, :, t0 + 1 : t0 + 11, nbrs].reshape(4, 4, 10, -1))
        # Align channel count to min across pulses for clean tensor
        min_c = min(c.shape[3] for c in chunks)
        return np.concatenate([c[:, :, :, :min_c] for c in chunks], axis=2)

    hon_w = _gather_hop1_windows(y_hon_c)
    frz_w = _gather_hop1_windows(stu_frozen_nested)
    res_w = _gather_hop1_windows(stu_resamp_nested)

    # Also compute true vs student deterministic lag-1 ACF over epistemic residual
    def _mean_lag1_acf_4d(arr: np.ndarray) -> float:
        vals = []
        for m in range(arr.shape[0]):
            for k in range(arr.shape[1]):
                vals.append(float(_lag_acf_vec(arr[m, k], max_lag=1)[0]))
        return float(np.mean(vals))

    anova_true = epistemic_dynamical_observation_anova(hon_w)
    anova_frz = epistemic_dynamical_observation_anova(frz_w)
    anova_res = epistemic_dynamical_observation_anova(res_w)

    hon_res = {
        "true_hon": {**anova_true, "lag1_acf": _mean_lag1_acf_4d(hon_w)},
        "student_frozen": {**anova_frz, "lag1_acf": _mean_lag1_acf_4d(frz_w)},
        "student_perstep_resample": {**anova_res, "lag1_acf": _mean_lag1_acf_4d(res_w)},
    }

    payload = {
        "schema": "magi_d.d4_sim_results.v1",
        "unseen_and_superposition": unseen_res,
        "scarce_repeated": scarce_res,
        "hon_variance_separation": hon_res,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_real_same_track(
    ensemble_path: Path = DEFAULT_TEACHER_ENSEMBLE_PATH,
    fold0_map_path: Path = DEFAULT_FOLD0_MAP_PATH,
    output_path: Path = DEFAULT_REAL_SAME_OUT,
    seed: int = 20261206,
) -> dict[str, Any]:
    import h6_c15_long_cohort_batch1_card as h6_c15
    import d2_orthogonal_coupled_residual as d2
    import d3_functional_graph_decoder as d3b

    ens = DistilledFunctionalEnsemble.load_npz(ensemble_path)
    connectome = load_anatomical_connectome()
    fold0_map = json.loads(fold0_map_path.read_text(encoding="utf-8"))
    fold0_train_set = set(fold0_map["train_rec_ids"])

    cands = h6_c15.list_raw_randi_candidates(stratum="top26")
    records_out: list[dict[str, Any]] = []
    lam_grid = (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf"))

    for idx, entry in enumerate(cands):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="valid_pulse")
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        p = d2._prepare_record(rec, fold_spec)
        fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
        dt = float(p["dt"])
        u_seq, events = d3b._extract_randi_stimulus_matrix(rec, entry)
        lp = Path(entry["gcamp_path"]).with_name(f"{entry['sample_id']}_labels.txt")
        raw_labels = lp.read_text(encoding="utf-8").splitlines() if lp.is_file() else []
        A_gap_r, A_chem_r, A_intact_r, uniq_mask = map_recording_connectome(
            raw_labels, rec["kept_channel_mask"], connectome
        )

        eval_len = min(10, int(rec.get("H_step", 10)))
        test_events = [(j, st) for j, st in events if ts + 4 <= st and st + 1 + eval_len <= te]
        iso_events = [
            (j, st)
            for ie, (j, st) in enumerate(test_events)
            if all(ie == io or abs(st - st_o) >= 12 for io, (_, st_o) in enumerate(test_events))
        ]
        used_events = iso_events if len(iso_events) >= 2 else test_events
        if not used_events:
            continue

        dec_a = OrthogonalStatefulDecoder().fit(
            p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
            p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt,
        )
        base_fit, _ = dec_a.predict_mean_sequence(p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], dt=dt)
        base_cal, _ = dec_a.predict_mean_sequence(
            p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt, s_prev_init=p["s"][cs - 1]
        )
        base_full = d3b._open_loop_pulse_base_predictions(
            dec_a, p["chart"], p["y_std"], p["x"], p["s"], p["o"], dt,
            used_events, test_start=ts, test_end=te, eval_len=eval_len,
        )
        res_fit = p["y_std"][fs:fe] - base_fit
        res_cal = p["y_std"][cs:ce] - base_cal
        decay_ch = dec_a.stateful.decay_per_channel_
        psi_fit = causal_lag_basis(u_seq[fs:fe], dt=dt)
        psi_cal = causal_lag_basis(u_seq[cs:ce], dt=dt, psi0=psi_fit[-1])
        obs_floor = float(np.mean(np.var(res_fit, axis=0))) + 1e-4

        # Build distilled priors (Intact + Disjoint + Shuffled + SignFlip) with ONE shared strictly positive g_scale!
        priors = {
            cm: map_recording_distilled_prior(raw_labels, rec["kept_channel_mask"], ens, control_mode=cm, seed=seed + idx)
            for cm in ("Intact", "Disjoint", "Shuffled", "SignFlip")
        }
        d3_zero = FunctionalGraphDecoder(mode="zero_graph").fit(
            u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt, decay_per_channel=decay_ch
        )
        W_self_real = d3_zero.theta_self_shared_[None, :] + d3_zero.W_self_delta_
        stim_fit_mask = np.any(u_seq[fs:fe] != 0.0, axis=0)
        g_scale_rec = estimate_positive_self_scale(
            W_self_real, np.mean(priors["Intact"].W_self_members, axis=2), stim_fit_mask & uniq_mask
        )

        test_pulses_local = [([j], st - ts) for j, st in used_events]
        test_pulses_d3 = [(j, st - ts) for j, st in used_events]
        arms_res: dict[str, Any] = {}

        # Baseline D3 zero-SVI arms
        for name_d3, mode_d3, mask_d3 in [
            ("D4-0_NoOpto", "no_opto", None),
            ("D4-0_ZeroGraph", "zero_graph", None),
            ("D4-0_SharedGraph_Intact", "shared_graph", A_intact_r),
            ("D4-0_SignedGraph_Intact", "signed_graph", A_intact_r),
        ]:
            fg = FunctionalGraphDecoder(mode=mode_d3).fit(
                u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt,
                decay_per_channel=decay_ch, A_mask=mask_d3, A_gap=A_gap_r, A_chem=A_chem_r,
            )
            dtst = fg.predict_delta(u_seq[ts:te], dt=dt, decay_per_channel=decay_ch, psi0=psi_cal[-1])
            pred_e = (base_full[ts:te] + dtst)[None, :, :]
            arms_res[name_d3] = _eval_ensemble_pulse_windows(
                pred_e, p["y_std"][ts:te][None, :, :], test_pulses_local, A_intact_r, obs_floor, eval_len=eval_len
            )

        # D4 Bayesian distillation arms (all share strictly positive g_scale_rec!)
        d4_specs = [
            ("D4-R1_ZeroShot_SVI_Ensemble", priors["Intact"], (float("inf"),), False),
            ("D4-R2_BayesianPrior_MAP", priors["Intact"], lam_grid, False),
            ("D4-R3_SharedPlusSVIPrior", priors["Intact"], lam_grid, True),
            ("D4-R2_Ctrl_DisjointPrior", priors["Disjoint"], lam_grid, False),
            ("D4-R2_Ctrl_ShuffledPrior", priors["Shuffled"], lam_grid, False),
            ("D4-R2_Ctrl_SignFlipPrior", priors["SignFlip"], lam_grid, False),
        ]
        sel_lam_svi = {}
        for name_d4, pr, lg, inc_sh in d4_specs:
            dec = BayesianFunctionalGraphDecoder(
                self_prior_mode="d3_ridge", lam_svi_grid=lg, include_shared_base=inc_sh
            ).fit(
                u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt, prior=pr,
                decay_per_channel=decay_ch, A_gap=A_gap_r, A_chem=A_chem_r, g_scale_override=g_scale_rec,
            )
            sel_lam_svi[name_d4] = float(dec.lam_svi_) if np.isfinite(dec.lam_svi_) else -1.0
            de = dec.predict_delta_ensemble(u_seq[ts:te], dt=dt, decay_per_channel=decay_ch, psi0=psi_cal[-1])
            arms_res[name_d4] = _eval_ensemble_pulse_windows(
                base_full[ts:te][None, :, :] + de,
                p["y_std"][ts:te][None, :, :],
                test_pulses_local,
                A_intact_r,
                obs_floor,
                eval_len=eval_len,
            )

        # Count hop1 pulses exactly
        n_hop1 = int(
            sum(
                1
                for j, _ in test_pulses_d3
                if np.any(A_intact_r[np.arange(A_intact_r.shape[0]) != j, j])
            )
        )
        sid = str(entry["sample_id"])
        in_fold0_train = sid in fold0_train_set
        records_out.append(
            {
                "record_id": str(rec["record_id"]),
                "sample_id": sid,
                "in_fold0_train": bool(in_fold0_train),
                "n_anatomical_edges": int(np.count_nonzero(A_intact_r)),
                "n_hop1_pulses": n_hop1,
                "g_scale": g_scale_rec,
                "selected_lam_svi": sel_lam_svi,
                "arms": arms_res,
            }
        )
        print(
            f"[D4-real-same] sid={sid:3s} train_ov={str(in_fold0_train):5s} edges={int(np.count_nonzero(A_intact_r)):3d} "
            f"g={g_scale_rec:.3f} lam_R2={sel_lam_svi['D4-R2_BayesianPrior_MAP']} "
            f"h1_D3C1={arms_res['D4-0_SignedGraph_Intact']['hop1_mse']:.4f} "
            f"h1_R2={arms_res['D4-R2_BayesianPrior_MAP']['hop1_mse']:.4f}",
            flush=True,
        )

    def _agg_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_records": 0, "summary": {}, "win_rate_R2_vs_D3C1": None}
        keys = list(sub[0]["arms"].keys())
        out_s = {}
        for k in keys:
            out_s[k] = {}
            for mk in ("direct_mse", "hop1_mse", "offtarget_mse", "direct_kernel_corr", "hop1_kernel_corr", "target_over_off", "hop1_nll", "hop1_es"):
                vals = [r["arms"][k][mk] for r in sub if r["arms"][k][mk] is not None]
                out_s[k][mk] = float(np.mean(vals)) if vals else None
        wins_vs_c1 = sum(
            1
            for r in sub
            if r["arms"]["D4-R2_BayesianPrior_MAP"]["hop1_mse"] <= r["arms"]["D4-0_SignedGraph_Intact"]["hop1_mse"] + 1e-12
        )
        strict_wins = sum(
            1
            for r in sub
            if r["arms"]["D4-R2_BayesianPrior_MAP"]["hop1_mse"] < r["arms"]["D4-0_SignedGraph_Intact"]["hop1_mse"] - 1e-12
        )
        return {
            "n_records": len(sub),
            "summary": out_s,
            "win_or_tie_vs_D3C1": int(wins_vs_c1),
            "strict_win_vs_D3C1": int(strict_wins),
            "win_rate_R2_vs_D3C1": float(wins_vs_c1 / len(sub)),
        }

    unseen_sub = [r for r in records_out if not r["in_fold0_train"]]
    seen_sub = [r for r in records_out if r["in_fold0_train"]]
    payload = {
        "schema": "magi_d.d4_real_same_results.v1",
        "overlap_caveat": fold0_map["caveat"],
        "all_26": _agg_subset(records_out),
        "conservative_unseen_subset": _agg_subset(unseen_sub),
        "potentially_seen_subset": _agg_subset(seen_sub),
        "records": records_out,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_real_cross_track(
    ensemble_path: Path = DEFAULT_TEACHER_ENSEMBLE_PATH,
    output_path: Path = DEFAULT_REAL_CROSS_OUT,
    seed: int = 20261206,
) -> dict[str, Any]:
    import d2_orthogonal_coupled_residual as d2
    import h6_c15_long_cohort_batch1_card as h6_c15

    ens = DistilledFunctionalEnsemble.load_npz(ensemble_path)
    cohort_recs = d2._load_cohort_records()
    randi_c14_map = {str(e["sample_id"]): e for e in h6_c15.list_raw_randi_candidates(stratum="clean14")}

    def _raw_labels_for_record(cohort: str, rec: Mapping[str, Any]) -> Tuple[list[str], np.ndarray]:
        C = int(rec["channels"])
        if cohort == "Toyoshima_Benchmark5":
            rid = str(rec["record_id"])
            lbl_path = SALT_IDS_DIR / f"{rid}.txt"
            lbls = lbl_path.read_text(encoding="utf-8").splitlines() if lbl_path.is_file() else []
            return lbls, np.ones(C, dtype=bool)
        if cohort == "RawRandi_clean14":
            sid = str(rec["record_id"]).replace("randi_", "").split("_")[0]
            # Look up by matching n_channels_kept / record_id in clean14 entries
            entry = randi_c14_map.get(sid)
            if entry is None:
                for e in randi_c14_map.values():
                    if str(e["subject"]).endswith(f"_{sid}") or str(e["sample_id"]) in str(rec["record_id"]):
                        entry = e
                        break
            if entry is not None:
                lp = Path(entry["gcamp_path"]).with_name(f"{entry['sample_id']}_labels.txt")
                if lp.is_file():
                    return lp.read_text(encoding="utf-8").splitlines(), np.asarray(rec["kept_channel_mask"], dtype=bool)
            return [], np.asarray(rec.get("kept_channel_mask", np.ones(C, dtype=bool)), dtype=bool)
        # HF_Venkatachalam2024: explicitly unlabeled -> must receive zero edges!
        return [], np.ones(C, dtype=bool)

    per_cohort: dict[str, Any] = {}
    for cohort_name in ("Toyoshima_Benchmark5", "RawRandi_clean14", "HF_Venkatachalam2024"):
        items = cohort_recs[cohort_name]
        rec_rows = []
        for idx, item in enumerate(items):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
            dt = float(p["dt"])
            raw_labels, kept_mask = _raw_labels_for_record(cohort_name, rec)

            dec_a = OrthogonalStatefulDecoder().fit(
                p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt,
            )
            pred_fit, _ = dec_a.predict_mean_sequence(p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], dt=dt)
            pred_cal, _ = dec_a.predict_mean_sequence(
                p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt, s_prev_init=p["s"][cs - 1]
            )
            pred_test_base, _ = dec_a.predict_mean_sequence(
                p["chart"], p["y_std"][ts:te], p["x"][ts:te], p["s"][ts:te], p["o"][ts:te], dt=dt, s_prev_init=p["s"][ts - 1]
            )
            res_fit = p["y_std"][fs:fe] - pred_fit
            res_cal = p["y_std"][cs:ce] - pred_cal
            res_test = p["y_std"][ts:te] - pred_test_base
            y_test = p["y_std"][ts:te]
            var_y = float(np.mean(np.var(y_test, axis=0)))

            # W_46 6H open-loop base MSE at test origins (mirroring D2 W_46 OU/Persist anchor cleanly)
            H_step = int(rec.get("H_step", min(12, max(1, (te - ts) // 6))))
            z_all = orthogonal_residual_std(p["chart"], p["y_std"])

            priors = {
                cm: map_recording_distilled_prior(raw_labels, kept_mask, ens, control_mode=cm, seed=seed + idx)
                for cm in ("Intact", "Disjoint", "SignFlip")
            }

            arms_spec = [
                ("D4-X0_ZeroSVI", "zero", priors["Intact"]),
                ("D4-X1_Forced_SVI_Intact", "forced", priors["Intact"]),
                ("D4-X1_Ctrl_Disjoint", "forced", priors["Disjoint"]),
                ("D4-X1_Ctrl_SignFlip", "forced", priors["SignFlip"]),
                ("D4-X2_Gated_Bayesian_Transfer", "gated", priors["Intact"]),
            ]
            row_arms = {}
            gated_alpha = 0.0
            for arm_name, mode, pr in arms_spec:
                ad = CrossProtocolCouplingAdapter(mode=mode).fit(res_fit, res_cal, pr)
                if arm_name == "D4-X2_Gated_Bayesian_Transfer":
                    gated_alpha = float(ad.alpha_)
                # Track A: strictly causal 1-step correction
                delta_1step = ad.predict_one_step_delta(res_test)
                pred_1step = pred_test_base + delta_1step
                mse_1 = float(np.mean((y_test - pred_1step) ** 2))
                r2_1 = float(1.0 - mse_1 / max(var_y, 1e-12))

                # Track B: W_46 open-loop rollout across strided origins in [ts..te-H_step]
                r_test_seq, _ = dec_a.stateful.predict_mean_sequence(
                    p["x"][ts:te], p["s"][ts:te], p["o"][ts:te], dt=dt, s_prev_init=p["s"][ts - 1]
                )
                o_seq_test, _ = dec_a.anchor.predict_sequence(z_all[ts:te])
                w_errs = []
                w_vars = []
                for u_rel in range(1, (te - ts) - H_step + 1, max(1, H_step // 2)):
                    u_abs = ts + u_rel
                    o_hold = dec_a.anchor.step(o_seq_test[u_rel - 1], z_all[u_abs - 1])
                    base_w = r_test_seq[u_rel : u_rel + H_step] + o_hold[None, :]
                    d_w = ad.predict_open_loop_rollout_delta(res_test[u_rel - 1], H_step)
                    y_w = y_test[u_rel : u_rel + H_step]
                    w_errs.append(float(np.mean((y_w - (base_w + d_w)) ** 2)))
                    w_vars.append(float(np.mean((y_w - np.mean(y_test, axis=0, keepdims=True)) ** 2)))
                w_mse = float(np.mean(w_errs)) if w_errs else mse_1
                w_r2 = float(1.0 - w_mse / max(float(np.mean(w_vars)) if w_vars else var_y, 1e-12))
                row_arms[arm_name] = {
                    "alpha": float(ad.alpha_),
                    "track_a_mse": mse_1,
                    "track_a_r2": r2_1,
                    "w46_mse": w_mse,
                    "w46_r2": w_r2,
                }
            rec_rows.append(
                {
                    "record_id": str(rec["record_id"]),
                    "channels": int(rec["channels"]),
                    "n_unique_mapped": int(np.sum(priors["Intact"].uniq_mask)),
                    "n_prior_edges": int(priors["Intact"].n_prior_edges),
                    "gated_alpha": gated_alpha,
                    "arms": row_arms,
                }
            )
            if idx == 0 or cohort_name != "HF_Venkatachalam2024":
                print(
                    f"[D4-real-cross] {cohort_name:20s} rec={str(rec['record_id']):12s} "
                    f"uniq={int(np.sum(priors['Intact'].uniq_mask)):2d} edges={int(priors['Intact'].n_prior_edges):3d} "
                    f"X0={row_arms['D4-X0_ZeroSVI']['track_a_mse']:.4f} "
                    f"X1={row_arms['D4-X1_Forced_SVI_Intact']['track_a_mse']:.4f} "
                    f"X2(a={gated_alpha})={row_arms['D4-X2_Gated_Bayesian_Transfer']['track_a_mse']:.4f}",
                    flush=True,
                )

        # Aggregate per cohort
        agg = {}
        for arm_name in rec_rows[0]["arms"]:
            agg[arm_name] = {
                mk: float(np.mean([r["arms"][arm_name][mk] for r in rec_rows]))
                for mk in ("alpha", "track_a_mse", "track_a_r2", "w46_mse", "w46_r2")
            }
        per_cohort[cohort_name] = {
            "n_records": len(rec_rows),
            "mean_unique_mapped": float(np.mean([r["n_unique_mapped"] for r in rec_rows])),
            "mean_prior_edges": float(np.mean([r["n_prior_edges"] for r in rec_rows])),
            "summary": agg,
            "records": rec_rows,
        }

    payload = {"schema": "magi_d.d4_real_cross_results.v1", "cohorts": per_cohort}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def merge_and_gate(
    sim_path: Path = DEFAULT_SIM_OUT,
    real_same_path: Path = DEFAULT_REAL_SAME_OUT,
    real_cross_path: Path = DEFAULT_REAL_CROSS_OUT,
    output_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    proto = frozen_protocol_descriptor()
    sim = json.loads(sim_path.read_text(encoding="utf-8"))
    rs = json.loads(real_same_path.read_text(encoding="utf-8"))
    rc = json.loads(real_cross_path.read_text(encoding="utf-8"))

    # Track 1 gates
    u42 = sim["unseen_and_superposition"]["seed42_heldout"]
    u43 = sim["unseen_and_superposition"]["seed43_cross_seed"]
    s42 = sim["scarce_repeated"]["seed42_heldout"]
    s43 = sim["scarce_repeated"]["seed43_cross_seed"]
    hon = sim["hon_variance_separation"]

    b42 = u42["D4-B_FrozenEnsemble_ZeroShot"]
    b43 = u43["D4-B_FrozenEnsemble_ZeroShot"]
    c42 = s42["D4-C_BayesianPrior_MAP"]
    c43 = s43["D4-C_BayesianPrior_MAP"]
    z42 = s42["D4-0_ZeroSVI"]
    z43 = s43["D4-0_ZeroSVI"]

    # Track 2 gates
    rs_all = rs["all_26"]["summary"]
    rs_unseen = rs["conservative_unseen_subset"]["summary"]
    r2_all = rs_all["D4-R2_BayesianPrior_MAP"]
    c1_all = rs_all["D4-0_SignedGraph_Intact"]

    # Track 3 no-harm gate on labeled cross cohorts
    toyo = rc["cohorts"]["Toyoshima_Benchmark5"]["summary"]
    c14 = rc["cohorts"]["RawRandi_clean14"]["summary"]
    venk = rc["cohorts"]["HF_Venkatachalam2024"]["summary"]

    gates = {
        "sim_zeroshot_1hop_beats_no_opto_and_neg_controls": bool(
            b42["hop1_mse"] < u42["D4-0_NoOpto"]["hop1_mse"]
            and b42["hop1_mse"] < u42["D4-B_Ctrl_Disjoint"]["hop1_mse"]
            and b42["hop1_mse"] < u42["D4-B_Ctrl_Shuffled"]["hop1_mse"]
            and b42["hop1_mse"] < u42["D4-B_Ctrl_SignFlip"]["hop1_mse"]
            and b43["hop1_mse"] < u43["D4-0_NoOpto"]["hop1_mse"]
            and b43["hop1_mse"] < u43["D4-B_Ctrl_Disjoint"]["hop1_mse"]
            and b43["hop1_mse"] < u43["D4-B_Ctrl_Shuffled"]["hop1_mse"]
            and b43["hop1_mse"] < u43["D4-B_Ctrl_SignFlip"]["hop1_mse"]
        ),
        "sim_scarce_MAP_reduces_hop1_mse_ge_15pct_vs_zero_svi": bool(
            c42["hop1_mse"] <= 0.85 * z42["hop1_mse"]
            and c43["hop1_mse"] <= 0.85 * z43["hop1_mse"]
        ),
        "sim_scarce_MAP_beats_all_neg_controls": bool(
            c42["hop1_mse"] < s42["D4-C_Ctrl_Disjoint"]["hop1_mse"]
            and c42["hop1_mse"] < s42["D4-C_Ctrl_Shuffled"]["hop1_mse"]
            and c42["hop1_mse"] < s42["D4-C_Ctrl_SignFlip"]["hop1_mse"]
            and c43["hop1_mse"] < s43["D4-C_Ctrl_Disjoint"]["hop1_mse"]
            and c43["hop1_mse"] < s43["D4-C_Ctrl_Shuffled"]["hop1_mse"]
            and c43["hop1_mse"] < s43["D4-C_Ctrl_SignFlip"]["hop1_mse"]
        ),
        "sim_epistemic_nondegenerate_and_correlated": bool(
            b42["epistemic_var"] > 1e-6 and b42["epistemic_spread_spearman_r"] > 0.10
        ),
        "sim_ensemble_beats_collapsed_mean_prob": bool(
            b42["hop1_nll"] < u42["D4-A_MeanTeacher"]["hop1_nll"]
            and b42["hop1_es"] < u42["D4-A_MeanTeacher"]["hop1_es"]
        ),
        "sim_frozen_beats_perstep_resample_temporal": bool(
            b42["hop1_acf_mse"] < u42["D4-B_Wrong_PerStepResample"]["hop1_acf_mse"]
        ),
        "sim_hon_variance_separation_valid": bool(
            hon["true_hon"]["epistemic_var"] > 0.0
            and hon["true_hon"]["dynamical_var"] > 0.0
            and hon["student_frozen"]["epistemic_var"] > 0.0
            and hon["student_frozen"]["dynamical_var"] > 0.0
            and hon["student_frozen"]["anova_residual_abs"] < 1e-9
            and hon["student_frozen"]["lag1_acf"] > hon["student_perstep_resample"]["lag1_acf"]
        ),
        "sim_speedup_gt_20x": bool(sim["unseen_and_superposition"]["speedup_ratio"] > 20.0),
        "real_same_MAP_beats_D3C1_zero_svi_and_60pct": bool(
            r2_all["hop1_mse"] < c1_all["hop1_mse"]
            and rs["all_26"]["win_rate_R2_vs_D3C1"] >= 0.60
        ),
        "real_same_MAP_beats_all_neg_controls": bool(
            r2_all["hop1_mse"] < rs_all["D4-R2_Ctrl_DisjointPrior"]["hop1_mse"]
            and r2_all["hop1_mse"] < rs_all["D4-R2_Ctrl_ShuffledPrior"]["hop1_mse"]
            and r2_all["hop1_mse"] < rs_all["D4-R2_Ctrl_SignFlipPrior"]["hop1_mse"]
        ),
        "real_same_unseen_subset_no_degradation": bool(
            rs_unseen["D4-R2_BayesianPrior_MAP"]["hop1_mse"] <= rs_unseen["D4-0_SignedGraph_Intact"]["hop1_mse"] + 1e-9
            and rs_unseen["D4-R2_BayesianPrior_MAP"]["hop1_mse"] <= rs_unseen["D4-R2_Ctrl_DisjointPrior"]["hop1_mse"] + 1e-9
        ),
        "real_cross_protocol_no_harm": bool(
            toyo["D4-X2_Gated_Bayesian_Transfer"]["track_a_mse"] <= 1.01 * toyo["D4-X0_ZeroSVI"]["track_a_mse"]
            and toyo["D4-X2_Gated_Bayesian_Transfer"]["w46_mse"] <= 1.01 * toyo["D4-X0_ZeroSVI"]["w46_mse"]
            and c14["D4-X2_Gated_Bayesian_Transfer"]["track_a_mse"] <= 1.01 * c14["D4-X0_ZeroSVI"]["track_a_mse"]
            and c14["D4-X2_Gated_Bayesian_Transfer"]["w46_mse"] <= 1.01 * c14["D4-X0_ZeroSVI"]["w46_mse"]
            and rc["cohorts"]["HF_Venkatachalam2024"]["mean_prior_edges"] == 0.0
            and abs(venk["D4-X2_Gated_Bayesian_Transfer"]["track_a_mse"] - venk["D4-X0_ZeroSVI"]["track_a_mse"]) < 1e-12
        ),
    }

    payload = {
        "schema": "magi_d.d4_results.v1",
        "protocol": proto,
        "sim": sim,
        "real_same": rs,
        "real_cross": rc,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D4 Bayesian functional distillation benchmark.")
    parser.add_argument("--track", choices=("teacher", "sim", "real_same", "real_cross", "merge"), required=True)
    args = parser.parse_args()
    if args.track == "teacher":
        res = run_teacher_track()
        print("D4 teacher summary:", json.dumps(res, indent=1))
    elif args.track == "sim":
        res = run_sim_track()
        print("D4 sim speedup:", res["unseen_and_superposition"]["speedup_ratio"])
    elif args.track == "real_same":
        res = run_real_same_track()
        print("D4 real_same all_26 win_rate:", res["all_26"]["win_rate_R2_vs_D3C1"])
    elif args.track == "real_cross":
        res = run_real_cross_track()
        print("D4 real_cross cohorts:", list(res["cohorts"].keys()))
    else:
        res = merge_and_gate()
        passed = sum(1 for v in res["gates"].values() if v)
        print(f"D4 Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
