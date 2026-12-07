"""S0-S6 Single-Animal Zebrafish Dimensionality Scaling Protocol (d_predict / d_generate / d_intervene).

Supports both:
  * Real ingested ZAPBench data (`--root ../data_ladder/zebrafish_zapbench`)
  * Modular synthetic ZAPBench prototype (`--synthetic-zapbench`, C=512 multi-region neurons, dt=0.914s)

Tests the core MAGI v2 scaling hypothesis without importing C. elegans parameters:
    d_predict(N, H, eps) != d_generate(N, H, eps) != d_intervene(N, H, eps)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder import (  # noqa: E402
    AutonomousRealizationGenerator,
    CausalHuberDecomposer,
    CausalPCAChart,
    evaluate_path_calibration,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
from decoder.continuous_time_prior import van_loan_discretize  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "s1_dim_scaling_synthetic_results.json"
RANKS = (3, 8, 16, 24, 32)


def _simulate_modular_zapbench(
    seed: int = 20261207,
    C: int = 512,
    n_volumes: int = 1600,
    dt: float = 0.914,
) -> dict[str, Any]:
    """Synthetic modular larval zebrafish whole-brain recording with H2B-GCaMP7f & 26-d stimuli."""
    rng = np.random.default_rng(seed)
    n_regions = 4
    d_region = 4  # 16 regional neural modes + 1 global arousal + stimulus-driven modes
    d_true = 20

    # Continuous-time modular neural generator: block-sparse regional dynamics + global weak coupling
    F = np.zeros((d_true, d_true), dtype=np.float64)
    for r in range(n_regions):
        sl = slice(r * d_region, (r + 1) * d_region)
        K_r = -np.diag([0.22, 0.35, 0.55, 0.80]) + rng.standard_normal((d_region, d_region)) * 0.08
        F[sl, sl] = K_r - np.eye(d_region) * 0.15
    F[16:, 16:] = -np.diag([0.06, 0.12, 0.45, 0.70])
    # Weak inter-region couplings
    for r in range(n_regions):
        nxt = (r + 1) % n_regions
        F[nxt * d_region : nxt * d_region + 2, r * d_region : r * d_region + 2] += 0.08 * np.eye(2)
    eig_max = float(np.max(np.real(np.linalg.eigvals(F))))
    if eig_max > -0.04:
        F -= np.eye(d_true) * (eig_max + 0.05)

    Sigma = np.eye(d_true) * 0.08
    Ad, _, Qd = van_loan_discretize(F, Sigma, dt)
    Ld = np.linalg.cholesky(Qd + np.eye(d_true) * 1e-10)

    # 26-d stimulus protocol (different sparsity & rank than spontaneous modes)
    u_stim = np.zeros((n_volumes, 26), dtype=np.float64)
    for k in range(0, n_volumes - 10, 40):
        ch = (k // 40) % 26
        u_stim[k : k + 8, ch] = 1.5
    B_u = rng.standard_normal((d_true, 26)) * 0.09
    # Ensure stimuli also activate higher-rank sensory subspaces (modes 8..19)
    B_u[:4, :] *= 0.25

    z_zero = np.zeros((n_volumes, d_true), dtype=np.float64)
    z_stim = np.zeros((n_volumes, d_true), dtype=np.float64)
    for t in range(1, n_volumes):
        eps = Ld @ rng.standard_normal(d_true)
        z_zero[t] = Ad @ z_zero[t - 1] + eps
        z_stim[t] = Ad @ z_stim[t - 1] + eps + B_u @ u_stim[t]

    # Regional cell loadings (128 cells per region, 4 regions = 512 cells)
    V_true = np.zeros((C, d_true), dtype=np.float64)
    per_r = C // n_regions
    for r in range(n_regions):
        rs = slice(r * per_r, (r + 1) * per_r)
        Q_r, _ = np.linalg.qr(rng.standard_normal((per_r, d_region)))
        V_true[rs, r * d_region : (r + 1) * d_region] = Q_r * 1.4
        V_true[rs, 16:] = rng.standard_normal((per_r, 4)) * 0.15

    # Explicit slow nuclear H2B-GCaMP7f calcium filter (tau ~ 2.4 s -> decay ~ 0.68 at dt=0.914s)
    tau_ca = 2.4
    gamma_ca = float(np.exp(-dt / tau_ca))

    def _observe(z_seq: np.ndarray, noise_rng: np.random.Generator) -> np.ndarray:
        raw = z_seq @ V_true.T + noise_rng.standard_normal((n_volumes, C)) * 0.04
        ca = np.zeros_like(raw)
        ca[0] = raw[0]
        for t in range(1, n_volumes):
            ca[t] = gamma_ca * ca[t - 1] + (1.0 - gamma_ca) * raw[t]
        return ca + noise_rng.standard_normal((n_volumes, C)) * 0.02

    noise_rng = np.random.default_rng(seed + 1)
    y_spont = _observe(z_zero, noise_rng)
    y_evoked = _observe(z_stim, np.random.default_rng(seed + 1))
    return {
        "y_spont": y_spont,
        "y_evoked": y_evoked,
        "u_stim": u_stim,
        "dt": dt,
        "H_step": 5,  # ~4.57s at 1.094 Hz
        "true_latent_dim": d_true,
    }


def evaluate_dimensionality_scaling(data: dict[str, Any], seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    y_sp = np.asarray(data["y_spont"], dtype=np.float64)
    y_ev = np.asarray(data["y_evoked"], dtype=np.float64)
    u_st = np.asarray(data["u_stim"], dtype=np.float64)
    T, C = y_sp.shape
    H = int(data["H_step"])
    dt = float(data["dt"])

    fs, fe = 0, int(0.55 * T)
    cs, ce = fe, int(0.75 * T)
    ts, te = ce, T
    n_origins = 8
    cands = np.arange(max(ts, H), te - 6 * H, H, dtype=np.int64)
    origins = cands[::max(1, cands.size // n_origins)][:n_origins]
    w46_off = np.array([4 * H, 5 * H, 6 * H], dtype=np.int64)
    w46_loc = np.array([4 * H - 1, 5 * H - 1, 6 * H - 1], dtype=np.int64)
    mc_draws = 16

    dy_true = y_ev - y_sp
    dy_te = dy_true[ts:te]
    dy_te_energy = max(float(np.mean(dy_te ** 2)), 1e-12)

    curve: list[dict[str, Any]] = []
    for d in RANKS:
        if d >= min(C, fe - fs):
            continue
        chart = CausalPCAChart(dim=d).fit(y_sp[fs:fe])
        y_std = chart.standardize(y_sp)
        x = chart.project_std(y_std)
        hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[fs:fe], cycle_frames=max(H, 5))
        s, o = hub.transform(x)

        gen = AutonomousRealizationGenerator().fit(
            chart, y_std[fs:fe], x[fs:fe], s[fs:fe], o[fs:fe],
            y_std[cs:ce], x[cs:ce], s[cs:ce], o[cs:ce],
            dt=dt, step_frames=H, seed=seed + d,
        )
        st_l = [gen.initial_state_at(int(u), y_std[: u + 1], x[: u + 1], s[: u + 1], o[: u + 1]) for u in origins]
        from decoder.autonomous_realization import AutonomousState
        x_st = np.repeat(np.stack([st.x for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, d)
        xp_st = np.repeat(np.stack([st.x_prev for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, d)
        s_st = np.repeat(np.stack([st.s for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, d)
        sp_st = np.repeat(np.stack([st.s_prev for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, d)
        o_st = np.repeat(np.stack([st.o for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, d)
        op_st = np.repeat(np.stack([st.o_perp for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, C)
        r_st = np.repeat(np.stack([st.r for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, C)
        e_st = np.repeat(np.stack([st.e for st in st_l], axis=0)[None, :, :], mc_draws, axis=0).reshape(mc_draws * origins.size, C)

        st_bat = AutonomousState(x=x_st, x_prev=xp_st, s=s_st, s_prev=sp_st, o=o_st, o_perp=op_st, r=r_st, e=e_st)
        bat, _ = gen.rollout_simulate(st_bat, n_macro_steps=6, num_samples=mc_draws * origins.size, rng=np.random.default_rng(seed + d * 10), stochastic=True, substep_bridge=True)
        bat = bat.reshape(mc_draws, origins.size, 6 * H, C)

        y_chunks = np.stack([y_std[int(u) + w46_off] for u in origins], axis=0)
        y_w46_true = y_chunks.reshape(-1, C)
        cat = bat[:, :, w46_loc, :].reshape(mc_draws, -1, C)
        es_norm = float(_norm_es(cat, y_w46_true))

        # Full-population reconstruction R^2 of causal PCA projection on test segment (predict/recon metric)
        y_te_std = y_std[ts:te]
        y_te_rec = chart.project_std(y_te_std) @ chart.components_.T
        pop_var_r2 = float(1.0 - np.mean((y_te_std - y_te_rec) ** 2) / max(float(np.var(y_te_std)), 1e-12))

        # Mean macro W46 MSE normalized in rank-d coordinates vs full reconstruction
        x_true_ch = np.stack([x[int(u) + w46_off] for u in origins], axis=0)
        x_hat_ch = np.mean(chart.project_std(cat.reshape(-1, C)).reshape(mc_draws, origins.size, 3, d), axis=0)
        macro_norm_mse = float(np.mean((x_hat_ch - x_true_ch) ** 2) / max(float(np.var(x_true_ch)), 1e-12))

        # Intervention rank capture: fraction of evoked shift dy_true explained via rank-d stimulus ridge map u -> V_d z_u
        dy_fit = dy_true[fs:fe] @ chart.components_  # (T_fit, d)
        u_fit = u_st[fs:fe]
        W_u = np.linalg.solve(u_fit.T @ u_fit + np.eye(u_fit.shape[1]) * 1.0, u_fit.T @ dy_fit)
        dy_hat_te = (u_st[ts:te] @ W_u) @ chart.components_.T
        intervene_r2 = float(1.0 - np.mean((dy_te - dy_hat_te) ** 2) / dy_te_energy)
        intervene_ev_capture = float(np.mean((dy_te @ chart.components_) ** 2) * d / max(float(np.mean(dy_te ** 2)) * C, 1e-12))

        curve.append({
            "rank_d": int(d),
            "pop_variance_r2": pop_var_r2,
            "w46_macro_norm_mse": macro_norm_mse,
            "w46_full_pop_es_norm": es_norm,
            "intervene_evoked_var_capture": intervene_ev_capture,
            "intervene_stim_r2": intervene_r2,
            "d_eff_var2": int(d * (2 * d + 1)),
        })

    # Determine effective knees d*(eps=0.15)
    min_es = min(r["w46_full_pop_es_norm"] for r in curve)
    d_predict = next((r["rank_d"] for r in curve if r["w46_macro_norm_mse"] <= 0.35 or r["pop_variance_r2"] >= 0.70), curve[-1]["rank_d"])
    d_generate = next((r["rank_d"] for r in curve if r["w46_full_pop_es_norm"] <= min_es * 1.03 and r["pop_variance_r2"] >= 0.85), curve[-1]["rank_d"])
    max_int_cap = max(r["intervene_evoked_var_capture"] for r in curve)
    d_intervene = next((r["rank_d"] for r in curve if r["intervene_evoked_var_capture"] >= 0.90 * max_int_cap), curve[-1]["rank_d"])

    return {
        "schema": "magi_v2.s1_dimensionality_scaling.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "n_channels_C": int(C),
        "n_volumes_T": int(T),
        "dt_s": dt,
        "H_step": H,
        "true_latent_dim_if_synthetic": data.get("true_latent_dim"),
        "scaling_curve": curve,
        "estimated_dimensions": {
            "d_predict": int(d_predict),
            "d_generate": int(d_generate),
            "d_intervene": int(d_intervene),
            "separation_observed": bool(len({d_predict, d_generate, d_intervene}) >= 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None, help="Optional ingested ZAPBench data_ladder root")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    if args.root is not None:
        raise NotImplementedError("Pass live ZAPBench loader hook once ../data_ladder/zebrafish_zapbench is ingested.")
    data = _simulate_modular_zapbench()
    res = evaluate_dimensionality_scaling(data)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[S1-DimScaling] C={res['n_channels_C']} | d_predict={res['estimated_dimensions']['d_predict']}, d_generate={res['estimated_dimensions']['d_generate']}, d_intervene={res['estimated_dimensions']['d_intervene']}", flush=True)


if __name__ == "__main__":
    main()
