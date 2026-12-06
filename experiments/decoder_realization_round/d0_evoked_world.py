"""D0-evoked: SVI biophysical worlds A-D for MAGI-D coarse-graining."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
DRIVE_ROOT = REPO_ROOT.parent
GLOWING_REPO = DRIVE_ROOT / "glowing-journey"
GLOWING_RUNS = DRIVE_ROOT / "glowing-journey_runs"
for p in (REPO_ROOT, ROUND_DIR, GLOWING_REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    IndependentGaussianDecoder,
    StatefulCalciumDecoder,
)
import d1_real_state_decoder_oracle as d1

HOFF_TGZ_PATH = GLOWING_RUNS / "colab" / "phase8a-fold0-factorial" / "run-J3tJy9" / "selected-arms" / "seed42_heterogeneous_off.tgz"
HON_TGZ_PATH = GLOWING_RUNS / "colab" / "phase8a-fold0-factorial" / "run-J3tJy9" / "selected-arms" / "seed42_heterogeneous_on.tgz"
HOFF_MEMBER = "results/seed42_heterogeneous_off/vae_epoch_15.pt"
HON_MEMBER = "results/seed42_heterogeneous_on/vae_epoch_15.pt"

DEFAULT_OUT_PATH = ROUND_DIR / "d0_evoked_results.json"


@contextmanager
def _extracted_checkpoint(tgz_path: Path, member: str):
    with tempfile.TemporaryDirectory() as tmpdir:
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extract(member, path=tmpdir)
        yield Path(tmpdir) / member


def _load_model(tgz_path: Path, member: str):
    import torch
    from tools.audit_5fold_mechanisms import _load_hoff_or_c4_model

    with _extracted_checkpoint(tgz_path, member) as ckpt:
        model, _ = _load_hoff_or_c4_model(str(ckpt), shuffle_seed=None, device=torch.device("cpu"))
    return model


def _posterior_draws(model, n_draws: int, seed: int = 42) -> List[Dict[str, Any]]:
    import pyro
    import torch
    from pyro_svi_c302 import extract_and_expand_posterior_samples

    pyro.set_rng_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_neurons = int(model.neuron_dim)
    dec = model.decoder
    pre_n = max(1, int(getattr(dec, "pre_vols", 40)))
    has_ssm = getattr(dec, "latent_ssm", None) is not None
    pre_obs = torch.zeros((1, pre_n, n_neurons), dtype=torch.float32) if has_ssm else None
    pre_mask = torch.ones((1, pre_n, n_neurons), dtype=torch.bool) if has_ssm else None
    guide_dummy_stim = torch.zeros((1, 20, n_neurons), dtype=torch.float32)
    guide_dummy_noise = torch.full((1, n_neurons), 0.15, dtype=torch.float32)
    guide_kw = dict(ExternalInput=guide_dummy_stim, mask=None, y=None, noise_scale=guide_dummy_noise)
    if has_ssm:
        guide_kw["pre_stim_obs"] = pre_obs
        guide_kw["pre_stim_mask"] = pre_mask
    draws = []
    with torch.no_grad():
        for _ in range(int(n_draws)):
            gtrace = pyro.poutine.trace(model.guide).get_trace(**guide_kw)
            draws.append(extract_and_expand_posterior_samples(gtrace, repeat_factor=1))
    return draws


def _conditional_median(model) -> Dict[str, Any]:
    from tools.audit_5fold_mechanisms import _extract_posterior_median_sample

    return _extract_posterior_median_sample(model)


def _rollout(
    model,
    stim: np.ndarray,
    theta_samples: Sequence[Dict[str, Any]],
    use_ssm_eps: bool,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y, V, Ca) ensembles of shape (M, T, C)."""
    import pyro
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)
    dec = model.decoder
    n_neurons = int(model.neuron_dim)
    pre_n = max(1, int(getattr(dec, "pre_vols", 40)))
    has_ssm = getattr(dec, "latent_ssm", None) is not None
    total_ssm_dim = int(getattr(dec.latent_ssm, "total_z_dim", getattr(dec.latent_ssm, "z_dim", 16))) if has_ssm else 0
    pre_obs = torch.zeros((1, pre_n, n_neurons), dtype=torch.float32) if has_ssm else None
    pre_mask = torch.ones((1, pre_n, n_neurons), dtype=torch.bool) if has_ssm else None
    T_len = int(stim.shape[0])
    stim_t = torch.from_numpy(np.asarray(stim, dtype=np.float32)[None, :, :])
    ys, vs, cas = [], [], []
    orig_rollout = dec._rollout
    with torch.no_grad():
        for ps in theta_samples:
            eps_t = (
                torch.randn((1, T_len + 1, total_ssm_dim), dtype=torch.float32)
                if (has_ssm and use_ssm_eps)
                else (torch.zeros((1, T_len + 1, total_ssm_dim), dtype=torch.float32) if has_ssm else None)
            )
            captured: Dict[str, torch.Tensor] = {}

            def _capturing(*args, **kwargs):
                kwargs["return_trajectories"] = True
                y_o, v_o, ca_o = orig_rollout(*args, **kwargs)
                captured["y"], captured["v"], captured["ca"] = y_o, v_o, ca_o
                return y_o, v_o, ca_o

            dec._rollout = _capturing
            try:
                with pyro.poutine.condition(data=ps):
                    model(
                        ExternalInput=stim_t,
                        pre_stim_obs=pre_obs,
                        pre_stim_mask=pre_mask,
                        sample_obs=False,
                        ssm_eps=eps_t,
                    )
            finally:
                dec._rollout = orig_rollout
            ys.append(captured["y"].squeeze(0).cpu().numpy())
            vs.append(captured["v"].squeeze(0).cpu().numpy())
            cas.append(captured["ca"].squeeze(0).cpu().numpy())
    return np.stack(ys, axis=0), np.stack(vs, axis=0), np.stack(cas, axis=0)


def _single_target_stim(n_neurons: int, T: int, targets: Sequence[int], width: int = 10, spacing: int = 52, amp: float = 2.0) -> np.ndarray:
    stim = np.zeros((T, n_neurons), dtype=np.float32)
    for k, tidx in enumerate(targets):
        t0 = 40 + k * spacing
        if t0 + width <= T:
            stim[t0 : t0 + width, int(tidx)] = amp
    return stim


def _multi_target_stim(n_neurons: int, T: int, targets: Sequence[int], width: int = 10, spacing: int = 52, amp: float = 2.0) -> np.ndarray:
    stim = np.zeros((T, n_neurons), dtype=np.float32)
    n_pulses = max(1, (T - 40 - width) // spacing + 1)
    for k in range(n_pulses):
        t0 = 40 + k * spacing
        if t0 + width <= T:
            idxs = [targets[(3 * k + j) % len(targets)] for j in range(3)]
            for tidx in idxs:
                stim[t0 : t0 + width, int(tidx)] = amp
    return stim


def _response_kernels(
    y: np.ndarray,
    stim: np.ndarray,
    targets: Sequence[int],
    width: int = 10,
    spacing: int = 52,
    n_lags: int = 10,
    baseline: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return kernels (n_pulses, C, n_lags) and target indices for single-target pulses."""
    T, C = y.shape
    kernels = []
    used_targets = []
    for k, tidx in enumerate(targets):
        t0 = 40 + k * spacing
        if t0 + width + n_lags >= T or t0 - baseline < 0:
            continue
        base = np.mean(y[t0 - baseline : t0], axis=0, keepdims=True)
        resp = y[t0 + 1 : t0 + 1 + n_lags] - base
        kernels.append(resp.T)  # (C, n_lags)
        used_targets.append(int(tidx))
    if not kernels:
        return np.zeros((0, C, n_lags)), np.zeros(0, dtype=np.int64)
    return np.stack(kernels, axis=0), np.asarray(used_targets, dtype=np.int64)


def _kernel_corr(k_true: np.ndarray, k_hat: np.ndarray, targets: np.ndarray) -> float:
    a, b = [], []
    for i, tgt in enumerate(targets):
        keep = np.ones(k_true.shape[1], dtype=bool)
        keep[tgt] = False
        a.append(k_true[i, keep].reshape(-1))
        b.append(k_hat[i, keep].reshape(-1))
    a = np.concatenate(a)
    b = np.concatenate(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _evaluate_trajectory(
    y_obs: np.ndarray,
    y_true: np.ndarray,
    chart: CausalPCAChart,
    huber: CausalHuberDecomposer,
    decoders: Mapping[str, Any],
    dt: float,
    test_frac: float = 0.30,
) -> Dict[str, Any]:
    y_std = chart.standardize(y_obs)
    x = chart.project_std(y_std)
    s, o = huber.transform(x)
    T = x.shape[0]
    start = int((1.0 - test_frac) * T)
    y_test = chart.standardize(y_true)[start:]
    out: Dict[str, Any] = {}
    for name, dec in decoders.items():
        mean, _ = dec.predict_mean_sequence(
            x[start:], s[start:], o[start:], dt=dt,
            r0=y_std[start], s_prev_init=s[start - 1],
        )
        metrics = d1._evaluate_whole_brain_arm(
            y_test, mean, dec.distribution(mean), rng=np.random.default_rng(42), num_draws=8, acf_max_lag=10
        )
        out[name] = metrics
    return out


def run_evoked(n_draws: int = 8, T: int = 600, seed: int = 42) -> Dict[str, Any]:
    import torch

    device = torch.device("cpu")
    prev_cwd = os.getcwd()
    os.chdir(GLOWING_REPO)
    try:
        return _run_evoked_inner(n_draws=n_draws, T=T, seed=seed, device=device)
    finally:
        os.chdir(prev_cwd)


def _run_evoked_inner(n_draws: int, T: int, seed: int, device) -> Dict[str, Any]:
    hoff = _load_model(HOFF_TGZ_PATH, HOFF_MEMBER)
    hon = _load_model(HON_TGZ_PATH, HON_MEMBER)
    n_neurons = int(hoff.neuron_dim)
    targets = np.linspace(10, n_neurons - 10, num=10, dtype=int)
    stim_single = _single_target_stim(n_neurons, T, targets)
    stim_multi = _multi_target_stim(n_neurons, T, targets)

    med_off = _conditional_median(hoff)
    med_on = _conditional_median(hon)
    draws_off = _posterior_draws(hoff, n_draws, seed=seed)
    draws_on = _posterior_draws(hon, n_draws, seed=seed + 1)

    # World A: fixed median theta, deterministic, single-target pulses.
    yA, vA, caA = _rollout(hoff, stim_single, [med_off], use_ssm_eps=False, seed=seed)
    # World B: H/on median theta, process-noise draws, matched multi-target pulses.
    yB, vB, caB = _rollout(hon, stim_multi, [med_on] * n_draws, use_ssm_eps=True, seed=seed + 2)
    # World C: posterior theta draws, deterministic, matched multi-target pulses.
    yC, vC, caC = _rollout(hoff, stim_multi, draws_off, use_ssm_eps=False, seed=seed + 3)
    # World D: theta draws + process noise + 20% causal dropout + measurement noise.
    yD, vD, caD = _rollout(hon, stim_multi, draws_on, use_ssm_eps=True, seed=seed + 4)
    rng = np.random.default_rng(seed + 5)
    yD_obs = yD.copy()
    for m in range(yD_obs.shape[0]):
        noise = 0.10 * rng.standard_normal(yD_obs[m].shape)
        mask = rng.random(yD_obs[m].shape) < 0.20
        filled = yD_obs[m].copy()
        for t in range(1, yD_obs.shape[1]):
            filled[t, mask[t]] = filled[t - 1, mask[t]]
        yD_obs[m] = filled + noise

    # Fit chart + decoder family on World A train/cal prefix only.
    yA0 = yA[0]
    fit_end, cal_end = int(0.50 * T), int(0.75 * T)
    chart = CausalPCAChart(dim=3).fit(yA0[:fit_end])
    y_std = chart.standardize(yA0)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=10)
    s, o = huber.transform(x)
    static = IndependentGaussianDecoder()
    stateful = StatefulCalciumDecoder(tau_grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0), rank_grid=(0, 4, 8))
    for dec in (static, stateful):
        dec.fit(
            x[:fit_end], s[:fit_end], o[:fit_end], y_std[:fit_end],
            x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end], y_std[fit_end:cal_end],
            dt=0.5,
        )
    decoders = {"static": static, "stateful": stateful}

    worlds: Dict[str, Any] = {}
    for name, y, y_obs in (
        ("A", yA, yA),
        ("B", yB, yB),
        ("C", yC, yC),
        ("D", yD, yD_obs),
    ):
        per_draw = []
        for m in range(y.shape[0]):
            per_draw.append(
                _evaluate_trajectory(y_obs[m], y[m], chart, huber, decoders, dt=0.5)
            )
        worlds[name] = {
            "n_draws": len(per_draw),
            "static": {k: float(np.mean([r["static"][k] for r in per_draw])) for k in per_draw[0]["static"]},
            "stateful": {k: float(np.mean([r["stateful"][k] for r in per_draw])) for k in per_draw[0]["stateful"]},
            "delta_acf_mse": float(np.mean([r["static"]["acf_mse"] - r["stateful"]["acf_mse"] for r in per_draw])),
            "delta_corr_mse": float(np.mean([r["static"]["corr_mse"] - r["stateful"]["corr_mse"] for r in per_draw])),
        }

    # V/Ca/Y ACF hierarchy and quantitative V->Ca->Y ACF gap coverage on World A test window.
    test_start_eval = int(0.70 * T)
    vA_mean = np.mean(vA[0, :fit_end], axis=0, keepdims=True)
    vA_scale = np.maximum(np.std(vA[0, :fit_end], axis=0, keepdims=True), 1e-6)
    vA_std = (vA[0] - vA_mean) / vA_scale
    v_vs_y_acf_mse = float(np.mean((d1._acf_matrix(vA_std[test_start_eval:], max_lag=10) - d1._acf_matrix(y_std[test_start_eval:], max_lag=10)) ** 2))
    delta_acf_over_vy_gap = float(worlds["A"]["delta_acf_mse"] / max(v_vs_y_acf_mse, 1e-12))
    acf_hierarchy = {
        "V": {f"lag_{lag}": float(np.mean(d1._acf_matrix(vA[0], max_lag=lag)[-1])) for lag in (1, 5, 10, 20)},
        "Ca": {f"lag_{lag}": float(np.mean(d1._acf_matrix(caA[0], max_lag=lag)[-1])) for lag in (1, 5, 10, 20)},
        "Y": {f"lag_{lag}": float(np.mean(d1._acf_matrix(yA[0], max_lag=lag)[-1])) for lag in (1, 5, 10, 20)},
        "v_vs_y_test_acf_mse": v_vs_y_acf_mse,
        "delta_acf_over_vy_gap": delta_acf_over_vy_gap,
    }

    # Epistemic variance convergence across posterior draws in World C and World D (test window).
    ks = [k for k in (2, 4, n_draws) if 2 <= k <= n_draws]
    epistemic_var_conv = {
        "C": {f"k_{k}": float(np.mean(np.var(yC[:k, test_start_eval:, :], axis=0, ddof=1))) for k in ks},
        "D": {f"k_{k}": float(np.mean(np.var(yD[:k, test_start_eval:, :], axis=0, ddof=1))) for k in ks},
    }

    # 1-hop coupling kernels: single-target intact vs shuffled-target control,
    # including ground-truth simulator controls and strictly held-out test pulses.
    yA_pred, _ = stateful.predict_mean_sequence(x, s, o, dt=0.5)
    k_true, used_targets = _response_kernels(y_std, stim_single, targets)
    k_hat, _ = _response_kernels(yA_pred, stim_single, targets)
    intact_corr = _kernel_corr(k_true, k_hat, used_targets) if k_true.size else None

    shuffled_targets = np.roll(np.asarray(targets), 3)
    stim_shuffled = _single_target_stim(n_neurons, T, shuffled_targets)
    yS, _, _ = _rollout(hoff, stim_shuffled, [med_off], use_ssm_eps=False, seed=seed + 6)
    yS_std = chart.standardize(yS[0])
    xS = chart.project_std(yS_std)
    sS, oS = huber.transform(xS)
    yS_pred, _ = stateful.predict_mean_sequence(xS, sS, oS, dt=0.5)
    k_true_shuf, _ = _response_kernels(yS_std, stim_shuffled, shuffled_targets)
    k_shuf, _ = _response_kernels(yS_pred, stim_shuffled, shuffled_targets)
    shuffled_corr = _kernel_corr(k_true, k_shuf, used_targets) if k_true.size else None
    true_shuffled_corr = _kernel_corr(k_true, k_true_shuf, used_targets) if k_true.size else None

    heldout_mask = np.asarray([(40 + k * 52) >= cal_end for k in range(len(used_targets))], dtype=bool)
    test_only_intact_corr = (
        _kernel_corr(k_true[heldout_mask], k_hat[heldout_mask], used_targets[heldout_mask])
        if np.any(heldout_mask)
        else None
    )
    test_only_shuffled_corr = (
        _kernel_corr(k_true[heldout_mask], k_shuf[heldout_mask], used_targets[heldout_mask])
        if np.any(heldout_mask)
        else None
    )

    # Target-channel contrast: check BOTH ground-truth simulator (k_true) and decoder (k_hat).
    target_contrast = None
    if k_true.size and k_hat.size and k_shuf.size:
        peaks, true_target, true_off, intact_target, intact_off, shuf_target, shuf_off = [], [], [], [], [], [], []
        for i, tgt in enumerate(used_targets):
            peak = int(np.argmax(np.abs(k_true[i, tgt, :])))
            off = np.ones(k_true.shape[1], dtype=bool)
            off[tgt] = False
            peaks.append(peak)
            true_target.append(float(np.mean(np.abs(k_true[i, tgt, peak]))))
            true_off.append(float(np.mean(np.abs(k_true[i, off, peak]))))
            intact_target.append(float(np.mean(np.abs(k_hat[i, tgt, peak]))))
            intact_off.append(float(np.mean(np.abs(k_hat[i, off, peak]))))
            shuf_target.append(float(np.mean(np.abs(k_shuf[i, tgt, peak]))))
            shuf_off.append(float(np.mean(np.abs(k_shuf[i, off, peak]))))
        true_ratio = float(np.mean(true_target) / max(np.mean(true_off), 1e-12))
        intact_ratio = float(np.mean(intact_target) / max(np.mean(intact_off), 1e-12))
        shuffled_ratio = float(np.mean(shuf_target) / max(np.mean(shuf_off), 1e-12))
        target_contrast = {
            "peak_lags": peaks,
            "true_target_abs": float(np.mean(true_target)),
            "true_off_abs": float(np.mean(true_off)),
            "true_target_over_off": true_ratio,
            "intact_target_abs": float(np.mean(intact_target)),
            "intact_off_abs": float(np.mean(intact_off)),
            "intact_target_over_off": intact_ratio,
            "shuffled_target_abs": float(np.mean(shuf_target)),
            "shuffled_off_abs": float(np.mean(shuf_off)),
            "shuffled_target_over_off": shuffled_ratio,
            "shuffled_over_intact_target": float(np.mean(shuf_target) / max(np.mean(intact_target), 1e-12)),
        }
        perm = np.roll(np.arange(k_hat.shape[1]), 17)
        channel_perm_corr = _kernel_corr(k_true, k_hat[:, perm, :], used_targets)
    else:
        channel_perm_corr = None

    return {
        "n_neurons": n_neurons,
        "T": int(T),
        "n_draws": int(n_draws),
        "worlds": worlds,
        "acf_hierarchy": acf_hierarchy,
        "epistemic_variance_convergence": epistemic_var_conv,
        "coupling": {
            "intact_kernel_corr": intact_corr,
            "shuffled_target_kernel_corr": shuffled_corr,
            "true_shuffled_target_kernel_corr": true_shuffled_corr,
            "test_only_intact_kernel_corr": test_only_intact_corr,
            "test_only_shuffled_kernel_corr": test_only_shuffled_corr,
            "channel_permuted_kernel_corr": channel_perm_corr,
            "target_contrast": target_contrast,
            "n_pulses": int(k_true.shape[0]) if k_true.size else 0,
            "n_heldout_pulses": int(np.count_nonzero(heldout_mask)),
        },
        "finite": bool(all(np.isfinite(a).all() for a in (yA, yB, yC, yD, vA, caA))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D0-evoked SVI worlds A-D.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--T", type=int, default=600)
    args = parser.parse_args()
    res = run_evoked(n_draws=args.draws, T=args.T)
    args.output.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_neurons", "T", "n_draws", "worlds", "acf_hierarchy", "coupling", "finite")}, indent=1, default=float))


if __name__ == "__main__":
    main()
