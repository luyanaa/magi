"""D0-pre: Spectral stability & long-horizon spontaneous/evoked audit on SVI c4_ep8 / H/off."""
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
from typing import Any, Dict, List

import numpy as np
import pyro
import torch

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
DRIVE_ROOT = REPO_ROOT.parent
GLOWING_REPO = DRIVE_ROOT / "glowing-journey"
GLOWING_RUNS = DRIVE_ROOT / "glowing-journey_runs"

if str(GLOWING_REPO) not in sys.path:
    sys.path.insert(0, str(GLOWING_REPO))

from pyro_svi_c302 import extract_and_expand_posterior_samples
from tools.audit_5fold_mechanisms import _extract_posterior_median_sample, _load_hoff_or_c4_model

DEFAULT_OUT_PATH = ROUND_DIR / "d0_pre_results.json"
PACK_PATH = GLOWING_REPO / "report" / "data" / "phase11" / "functional_connectome_pack.npz"
HOFF_TGZ_PATH = (
    GLOWING_RUNS
    / "colab"
    / "phase8a-fold0-factorial"
    / "run-J3tJy9"
    / "selected-arms"
    / "seed42_heterogeneous_off.tgz"
)
HOFF_MEMBER = "results/seed42_heterogeneous_off/vae_epoch_15.pt"
HON_TGZ_PATH = (
    GLOWING_RUNS
    / "colab"
    / "phase8a-fold0-factorial"
    / "run-J3tJy9"
    / "selected-arms"
    / "seed42_heterogeneous_on.tgz"
)
HON_MEMBER = "results/seed42_heterogeneous_on/vae_epoch_15.pt"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _spectrum_stats(J: np.ndarray, name: str) -> dict[str, Any]:
    eigs = np.linalg.eigvals(np.asarray(J, dtype=np.float64))
    re = eigs.real
    im = eigs.imag
    max_re = float(np.max(re))
    min_re = float(np.min(re))
    n_pos = int(np.sum(re > 0.0))
    n_neg = int(np.sum(re < 0.0))
    # Slowest stable eigenvalue (real part < 0)
    neg_re = re[re < -1e-9]
    slowest_tau_s = float(-1.0 / np.max(neg_re)) if neg_re.size > 0 else float("inf")
    fastest_tau_s = float(-1.0 / np.min(neg_re)) if neg_re.size > 0 else 0.0
    max_im = float(np.max(np.abs(im)))
    n_osc = int(np.sum(np.abs(im) > 1e-6))
    return {
        "matrix": name,
        "shape": list(J.shape),
        "spectral_abscissa_max_real": max_re,
        "min_real": min_re,
        "n_positive_real": n_pos,
        "n_negative_real": n_neg,
        "slowest_stable_tau_s": slowest_tau_s,
        "fastest_stable_tau_s": fastest_tau_s,
        "max_abs_imag_rad_s": max_im,
        "n_oscillatory_modes": n_osc,
    }


def _acf_mean(arr: np.ndarray, lags: tuple[int, ...] = (1, 5, 10, 20)) -> dict[str, float]:
    """Mean per-neuron autocorrelation over active neurons (std > 1e-9)."""
    T, C = arr.shape
    xc = arr - np.mean(arr, axis=0, keepdims=True)
    var = np.sum(xc * xc, axis=0)
    active = var > 1e-12
    out: dict[str, float] = {}
    for lag in lags:
        if T <= lag or not np.any(active):
            out[f"lag_{lag}"] = 0.0
            continue
        cov = np.sum(xc[lag:] * xc[:-lag], axis=0)
        vals = cov[active] / var[active]
        out[f"lag_{lag}"] = float(np.mean(vals))
    return out


def _pca3_and_rslow(arr: np.ndarray, cycle_frames: int = 120) -> dict[str, float]:
    """Compute 3D PCA explained variance ratio and causal Huber slow-anchor ratio."""
    T, C = arr.shape
    std = np.std(arr, axis=0)
    active = std > 1e-9
    if np.count_nonzero(active) < 3:
        return {"active_neurons": int(np.count_nonzero(active)), "pca3_ev": 0.0, "r_slow": 0.0}
    ys = (arr[:, active] - np.mean(arr[:, active], axis=0, keepdims=True)) / std[active][None, :]
    _, svals, vt = np.linalg.svd(ys, full_matrices=False)
    evals = (svals * svals) / float(max(T - 1, 1))
    pca3_ev = float(np.sum(evals[:3]) / max(float(np.sum(evals)), 1e-12))
    x = (ys @ vt[:3].T) / np.sqrt(np.maximum(evals[:3], 1e-8))[None, :]
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med[None, :]), axis=0)
    thr = 1.5 * np.maximum(1.4826 * mad, 1e-4)
    alpha = 2.0 / float(cycle_frames + 1)
    o = np.empty_like(x)
    o[0] = x[0]
    for t in range(1, T):
        o[t] = o[t - 1] + alpha * np.clip(x[t - 1] - o[t - 1], -thr, thr)
    tr_o = float(np.trace(np.cov(o.T))) if T > 2 else 0.0
    tr_x = float(np.trace(np.cov(x.T))) if T > 2 else 1.0
    return {
        "active_neurons": int(np.count_nonzero(active)),
        "pca3_ev": pca3_ev,
        "r_slow": float(tr_o / max(tr_x, 1e-12)),
    }


def _summarize_trajectory_ensemble(
    y_ens: np.ndarray, v_ens: np.ndarray, ca_ens: np.ndarray, dt_obs: float
) -> dict[str, Any]:
    """Summarize (M, T, C) trajectory ensemble across stability, variance decay, and ACF."""
    M, T, C = y_ens.shape
    early_end = min(int(round(60.0 / dt_obs)), T // 3)
    late_start = max(2 * T // 3, early_end + 1)

    def _var_decay(arr: np.ndarray) -> float:
        v_early = float(np.mean(np.var(arr[:, :early_end, :], axis=1)))
        v_late = float(np.mean(np.var(arr[:, late_start:, :], axis=1)))
        return float(v_late / max(v_early, 1e-15))

    y_mean = y_ens[0]
    y_var_t_early = float(np.mean(np.var(y_ens[:, :early_end, :], axis=1)))
    y_var_t_late = float(np.mean(np.var(y_ens[:, late_start:, :], axis=1)))
    epistemic_var_y = float(np.mean(np.var(y_ens, axis=0))) if M > 1 else 0.0
    total_temporal_var_y = float(np.mean(np.var(y_ens, axis=1)))

    return {
        "M": int(M),
        "T": int(T),
        "duration_s": float(T * dt_obs),
        "all_finite": bool(np.isfinite(y_ens).all() and np.isfinite(v_ens).all() and np.isfinite(ca_ens).all()),
        "max_abs_y": float(np.max(np.abs(y_ens))),
        "max_abs_v_V": float(np.max(np.abs(v_ens))),
        "max_abs_ca": float(np.max(np.abs(ca_ens))),
        "y_temporal_var_early_60s": y_var_t_early,
        "y_temporal_var_late_tail": y_var_t_late,
        "y_var_decay_ratio": _var_decay(y_ens),
        "v_var_decay_ratio": _var_decay(v_ens),
        "ca_var_decay_ratio": _var_decay(ca_ens),
        "y_epistemic_var_across_draws": epistemic_var_y,
        "y_total_temporal_var": total_temporal_var_y,
        "y_acf": _acf_mean(y_mean),
        "v_acf": _acf_mean(v_ens[0]),
        "ca_acf": _acf_mean(ca_ens[0]),
        "y_macro_stats": _pca3_and_rslow(y_mean),
    }


def _run_model_probe(
    model: Any,
    label: str,
    device: torch.device,
    dt_obs: float = 0.5,
    n_draws: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)

    n_neurons = int(model.neuron_dim)
    dec = model.decoder
    pre_n = max(1, int(getattr(dec, "pre_vols", 40)))
    has_ssm = getattr(dec, "latent_ssm", None) is not None
    total_ssm_dim = int(getattr(dec.latent_ssm, "total_z_dim", getattr(dec.latent_ssm, "z_dim", 16))) if has_ssm else 0

    pre_obs = torch.zeros((1, pre_n, n_neurons), device=device, dtype=torch.float32) if has_ssm else None
    pre_mask = torch.ones((1, pre_n, n_neurons), device=device, dtype=torch.bool) if has_ssm else None

    med_ps = _extract_posterior_median_sample(model)
    guide_dummy_stim = torch.zeros((1, 20, n_neurons), device=device, dtype=torch.float32)
    guide_dummy_noise = torch.full((1, n_neurons), 0.15, device=device, dtype=torch.float32)
    guide_kw = dict(ExternalInput=guide_dummy_stim, mask=None, y=None, noise_scale=guide_dummy_noise)
    if has_ssm:
        guide_kw["pre_stim_obs"] = pre_obs
        guide_kw["pre_stim_mask"] = pre_mask

    posterior_draws: List[Dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for _ in range(n_draws):
            gtrace = pyro.poutine.trace(model.guide).get_trace(**guide_kw)
            posterior_draws.append(extract_and_expand_posterior_samples(gtrace, repeat_factor=1))

    verified_conditioning = False

    def _run_rollout(stim_np: np.ndarray, ps_list: List[Dict[str, torch.Tensor]], use_ssm_eps: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal verified_conditioning
        T_len = stim_np.shape[0]
        stim_t = torch.from_numpy(stim_np[None, :, :]).to(device=device, dtype=torch.float32)
        ys, vs, cas = [], [], []
        orig_rollout = dec._rollout

        with torch.no_grad():
            for ps in ps_list:
                eps_t = (
                    torch.randn((1, T_len + 1, total_ssm_dim), device=device, dtype=torch.float32)
                    if (has_ssm and use_ssm_eps)
                    else (torch.zeros((1, T_len + 1, total_ssm_dim), device=device, dtype=torch.float32) if has_ssm else None)
                )
                captured: Dict[str, torch.Tensor] = {}

                def _capturing_rollout(*args, **kwargs):
                    kwargs["return_trajectories"] = True
                    y_o, v_o, ca_o = orig_rollout(*args, **kwargs)
                    captured["y"] = y_o
                    captured["v"] = v_o
                    captured["ca"] = ca_o
                    return y_o, v_o, ca_o

                if not verified_conditioning:
                    probe_stim = stim_t[:, :2, :]
                    probe_eps = eps_t[:, :3, :] if eps_t is not None else None
                    with pyro.poutine.trace() as tr, pyro.poutine.condition(data=ps):
                        model(
                            ExternalInput=probe_stim,
                            pre_stim_obs=pre_obs,
                            pre_stim_mask=pre_mask,
                            sample_obs=False,
                            ssm_eps=probe_eps,
                        )
                    matched = [
                        n for n, node in tr.trace.nodes.items()
                        if node.get("type") == "sample" and n in ps
                    ]
                    if len(matched) < 5:
                        raise RuntimeError(
                            f"Too few conditioned sites matched via model(): {len(matched)} ({matched})"
                        )
                    verified_conditioning = True

                dec._rollout = _capturing_rollout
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

    # 1. Spontaneous 300s (T=600) deterministic median + 8-draw fixed-theta ensemble (no process noise) + with ssm_eps
    stim_300 = np.zeros((600, n_neurons), dtype=np.float32)
    med_300 = _summarize_trajectory_ensemble(*_run_rollout(stim_300, [med_ps], False), dt_obs=dt_obs)
    ens_300_det = _summarize_trajectory_ensemble(*_run_rollout(stim_300, posterior_draws, False), dt_obs=dt_obs)
    ens_300_ssm = (
        _summarize_trajectory_ensemble(*_run_rollout(stim_300, posterior_draws, True), dt_obs=dt_obs)
        if has_ssm
        else None
    )

    # 2. Spontaneous 900s (T=1800) median + ssm check
    stim_900 = np.zeros((1800, n_neurons), dtype=np.float32)
    med_900 = _summarize_trajectory_ensemble(*_run_rollout(stim_900, [med_ps], False), dt_obs=dt_obs)
    ens_900_ssm = (
        _summarize_trajectory_ensemble(*_run_rollout(stim_900, posterior_draws[:4], True), dt_obs=dt_obs)
        if has_ssm
        else None
    )

    # 3. Multi-pulse evoked 300s (T=600): 10 single-neuron 5s pulses every 25s across diverse targets
    stim_evoked = np.zeros((600, n_neurons), dtype=np.float32)
    target_indices = np.linspace(10, n_neurons - 10, num=10, dtype=int)
    for k, tidx in enumerate(target_indices):
        t0 = 40 + k * 52
        stim_evoked[t0 : t0 + 10, tidx] = 2.0
    evoked_det = _summarize_trajectory_ensemble(*_run_rollout(stim_evoked, posterior_draws, False), dt_obs=dt_obs)
    evoked_ssm = (
        _summarize_trajectory_ensemble(*_run_rollout(stim_evoked, posterior_draws, True), dt_obs=dt_obs)
        if has_ssm
        else None
    )

    return {
        "label": label,
        "n_neurons": n_neurons,
        "has_latent_ssm": has_ssm,
        "spontaneous_300s_median": med_300,
        "spontaneous_300s_epistemic_only": ens_300_det,
        "spontaneous_300s_epistemic_plus_ssm": ens_300_ssm,
        "spontaneous_900s_median": med_900,
        "spontaneous_900s_epistemic_plus_ssm": ens_900_ssm,
        "evoked_300s_epistemic_only": evoked_det,
        "evoked_300s_epistemic_plus_ssm": evoked_ssm,
    }


def run_d0_pre(output_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cpu")

    # Part A: Spectral stability of 15-model 5-fold c4_ep8 ensemble
    pack = np.load(PACK_PATH, allow_pickle=True)
    j_rest = np.asarray(pack["J_rest_mean"], dtype=np.float64)
    j_high = np.asarray(pack["J_high_mean"], dtype=np.float64)
    k_auc = np.asarray(pack["predicted_kernel_auc_mean"], dtype=np.float64)
    _, k_svals, _ = np.linalg.svd(k_auc, full_matrices=False)
    k_svals_sq = k_svals * k_svals
    eff_rank = float((np.sum(k_svals) ** 2) / max(float(np.sum(k_svals_sq)), 1e-12))

    spectral_audit = {
        "pack_path": str(PACK_PATH),
        "pack_sha256": _sha256_file(PACK_PATH),
        "J_rest_mean": _spectrum_stats(j_rest, "J_rest_mean"),
        "J_high_mean": _spectrum_stats(j_high, "J_high_mean"),
        "predicted_kernel_auc_effective_rank": eff_rank,
        "predicted_kernel_auc_top5_svals": [float(v) for v in k_svals[:5]],
        "V_eq_mean_range": [float(np.min(pack["V_eq_mean"])), float(np.max(pack["V_eq_mean"]))],
    }

    # Part B & C: Live rollouts on local H/off (parent of c4_ep8) + H/on (with latent_ssm)
    probes: dict[str, Any] = {}
    prev_cwd = os.getcwd()
    os.chdir(GLOWING_REPO)
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for key, tgz_path, member in (
                ("hoff_seed42_ep15", HOFF_TGZ_PATH, HOFF_MEMBER),
                ("hon_seed42_ep15", HON_TGZ_PATH, HON_MEMBER),
            ):
                with tarfile.open(tgz_path, "r:gz") as tf:
                    tf.extract(member, path=tmpdir)
                ckpt = Path(tmpdir) / member
                model_obj, _ = _load_hoff_or_c4_model(str(ckpt), shuffle_seed=None, device=device)
                probes[key] = _run_model_probe(
                    model_obj, label=f"{tgz_path.name}:{member}", device=device
                )
                probes[key]["ckpt_sha256"] = _sha256_file(ckpt)
    finally:
        os.chdir(prev_cwd)

    payload = {
        "schema": "magi_d.d0_pre_svi_stability_audit.v1",
        "elapsed_s": float(time.time() - t0),
        "spectral_audit_c4_ep8_pack": spectral_audit,
        "model_probes": probes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D0-pre SVI stability & coarse-graining probe.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    res = run_d0_pre(output_path=args.output)
    print(f"Completed D0-pre in {res['elapsed_s']:.2f}s")
    sa = res["spectral_audit_c4_ep8_pack"]
    for key in ("J_rest_mean", "J_high_mean"):
        s = sa[key]
        print(
            f"  [{key}] max_Re={s['spectral_abscissa_max_real']:.4f} (n_pos={s['n_positive_real']}), "
            f"slowest_tau={s['slowest_stable_tau_s']:.2f}s, n_osc={s['n_oscillatory_modes']}"
        )
    for mname, mp in res["model_probes"].items():
        print(f"\n=== Model Probe: {mname} (has_ssm={mp['has_latent_ssm']}) ===")
        for regime in (
            "spontaneous_300s_median",
            "spontaneous_300s_epistemic_only",
            "spontaneous_300s_epistemic_plus_ssm",
            "spontaneous_900s_median",
            "evoked_300s_epistemic_only",
            "evoked_300s_epistemic_plus_ssm",
        ):
            r = mp.get(regime)
            if r is None:
                continue
            print(
                f"  {regime:34s}: var_early={r['y_temporal_var_early_60s']:.3e} "
                f"decay={r['y_var_decay_ratio']:.3f} epist={r['y_epistemic_var_across_draws']:.3e} "
                f"ACF1(V/Ca/Y)=({r['v_acf']['lag_1']:.3f}/{r['ca_acf']['lag_1']:.3f}/{r['y_acf']['lag_1']:.3f}) "
                f"PCA3_EV={r['y_macro_stats']['pca3_ev']:.3f} R_slow={r['y_macro_stats']['r_slow']:.3f}"
            )


if __name__ == "__main__":
    main()
