"""D0-spontaneous: controlled slow-fast + GCaMP synthetic ground-truth world."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
for p in (REPO_ROOT, ROUND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    CausalHuberDecomposer,
    CausalOrthogonalAnchor,
    CausalPCAChart,
    OrthogonalCoupledDecoder,
    SlowFastLinearMacro,
    StatefulCalciumDecoder,
    orthogonal_residual_std,
)
import d1_real_state_decoder_oracle as d1


def _filter_features(F: np.ndarray, decay: float, r0: Optional[np.ndarray] = None) -> np.ndarray:
    T, P = F.shape
    out = np.empty((T, P), dtype=np.float64)
    state = F[0].copy() if r0 is None else np.asarray(r0, dtype=np.float64).copy()
    out[0] = F[0].copy() if r0 is None else decay * state + (1.0 - decay) * F[0]
    for t in range(1, T):
        out[t] = decay * out[t - 1] + (1.0 - decay) * F[t]
    return out


def estimate_reporter_tau(
    chart: CausalPCAChart,
    y_std_fit: np.ndarray,
    x_fit: np.ndarray,
    s_fit: np.ndarray,
    o_fit: np.ndarray,
    y_std_cal: np.ndarray,
    x_cal: np.ndarray,
    s_cal: np.ndarray,
    o_cal: np.ndarray,
    dt: float,
    tau_grid: Sequence[float],
    ridge: float = 1e-4,
    use_anchor: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Per-channel reporter tau by profile NLL with the orthogonal anchor removed.

    For each tau, filter the macro features on fit, append a post-filter intercept,
    fit one multi-output ridge readout, and score cal residuals per channel.
    """
    anchor = CausalOrthogonalAnchor().fit(chart, y_std_fit, y_std_cal, dt=dt)
    if use_anchor:
        z_fit = orthogonal_residual_std(chart, y_std_fit)
        z_cal = orthogonal_residual_std(chart, y_std_cal)
        o_fit_pred, state = anchor.predict_sequence(z_fit)
        o_cal_pred, _ = anchor.predict_sequence(z_cal, o0=state)
        y_res_fit = y_std_fit - o_fit_pred
        y_res_cal = y_std_cal - o_cal_pred
    else:
        y_res_fit = np.asarray(y_std_fit, dtype=np.float64)
        y_res_cal = np.asarray(y_std_cal, dtype=np.float64)

    s_prev_fit = np.vstack([s_fit[:1], s_fit[:-1]])
    s_prev_cal = np.vstack([s_cal[:1], s_cal[:-1]])
    F_fit = np.concatenate([s_fit, s_prev_fit, o_fit], axis=1)
    F_cal = np.concatenate([s_cal, s_prev_cal, o_cal], axis=1)
    C = y_res_fit.shape[1]
    best_nll = np.full(C, np.inf, dtype=np.float64)
    best_tau = np.zeros(C, dtype=np.float64)
    nll_table: Dict[str, list[float]] = {}
    for tau in tau_grid:
        decay = 0.0 if tau <= 0.0 else float(np.exp(-dt / max(float(tau), 1e-9)))
        rF_fit = _filter_features(F_fit, decay)
        rF_cal = _filter_features(F_cal, decay, r0=rF_fit[-1])
        X_fit = np.concatenate([rF_fit, np.ones((rF_fit.shape[0], 1))], axis=1)
        X_cal = np.concatenate([rF_cal, np.ones((rF_cal.shape[0], 1))], axis=1)
        P = X_fit.shape[1]
        reg = np.eye(P) * ridge
        reg[-1, -1] = 0.0
        XtX_inv = np.linalg.inv(X_fit.T @ X_fit + reg)
        nll = np.empty(C, dtype=np.float64)
        for c in range(C):
            Wc = XtX_inv @ (X_fit.T @ y_res_fit[:, c])
            res_fit_c = y_res_fit[:, c] - X_fit @ Wc
            sigma2 = max(float(np.mean(res_fit_c * res_fit_c)), 1e-6)
            res_cal_c = y_res_cal[:, c] - X_cal @ Wc
            nll[c] = 0.5 * (np.log(2.0 * np.pi * sigma2) + float(np.mean(res_cal_c * res_cal_c)) / sigma2)
        improved = nll < best_nll
        best_nll[improved] = nll[improved]
        best_tau[improved] = float(tau)
        nll_table[f"{float(tau):.4g}"] = [float(v) for v in nll]
    return best_tau, best_nll, {"nll_table": nll_table, "anchor_tau_s": float(anchor.tau_ or 0.0)}

DEFAULT_OUT_PATH = ROUND_DIR / "d0_spontaneous_results.json"


@dataclass
class SpontaneousWorldConfig:
    C: int = 48
    d: int = 3
    T: int = 1200
    dt: float = 0.5
    r_perp: int = 4
    r_obs: int = 3
    tau_o_range: Tuple[float, float] = (8.0, 20.0)
    rho_range: Tuple[float, float] = (0.60, 0.90)
    tau_c_range: Tuple[float, float] = (0.5, 3.0)
    macro_step_frames: int = 10


def _orthogonal_matrix(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.standard_normal((d, d))
    q, _ = np.linalg.qr(a)
    return q


def sample_theta(
    rng: np.random.Generator,
    cfg: SpontaneousWorldConfig,
    epistemic_scale: float = 1.0,
    base_seed: int = 20261206,
) -> Dict[str, np.ndarray | float]:
    """Draw one frozen theta^(m); epistemic_scale widens theta around a fixed base."""
    base_rng = np.random.default_rng(base_seed)
    base = {
        "W_s": base_rng.standard_normal((cfg.d, cfg.C)) * 0.5,
        "W_o": base_rng.standard_normal((cfg.d, cfg.C)) * 0.3,
        "b": base_rng.standard_normal(cfg.C) * 0.1,
        "log_tau_c": np.log(np.exp(base_rng.uniform(np.log(cfg.tau_c_range[0]), np.log(cfg.tau_c_range[1]), cfg.C))),
        "B_perp": base_rng.standard_normal((cfg.C, cfg.r_perp)) * 0.5,
        "B_obs": base_rng.standard_normal((cfg.C, cfg.r_obs)) * 0.2,
        "tau_o": base_rng.uniform(*cfg.tau_o_range),
        "rho": base_rng.uniform(*cfg.rho_range),
        "sigma_s": 0.35,
        "sigma_o": 0.18,
        "sigma_perp": 0.004,
        "sigma_obs": 0.15,
        "sigma_spatial": 0.08,
    }
    delta = {
        "W_s": rng.standard_normal((cfg.d, cfg.C)) * 0.5,
        "W_o": rng.standard_normal((cfg.d, cfg.C)) * 0.3,
        "b": rng.standard_normal(cfg.C) * 0.1,
        "log_tau_c": rng.standard_normal(cfg.C) * 0.5,
        "B_perp": rng.standard_normal((cfg.C, cfg.r_perp)) * 0.5,
        "B_obs": rng.standard_normal((cfg.C, cfg.r_obs)) * 0.2,
        "tau_o": rng.standard_normal() * 3.0,
        "rho": rng.standard_normal() * 0.08,
    }
    theta: Dict[str, np.ndarray | float] = {}
    for key in ("W_s", "W_o", "b", "log_tau_c", "B_perp", "B_obs"):
        theta[key] = np.asarray(base[key]) + float(epistemic_scale) * np.asarray(delta[key])
    theta["log_tau_c"] = np.clip(theta["log_tau_c"], np.log(cfg.tau_c_range[0]), np.log(cfg.tau_c_range[1]))
    theta["tau_o"] = float(np.clip(np.asarray(base["tau_o"]) + float(epistemic_scale) * float(delta["tau_o"]), cfg.tau_o_range[0], cfg.tau_o_range[1]))
    theta["rho"] = float(np.clip(np.asarray(base["rho"]) + float(epistemic_scale) * float(delta["rho"]), cfg.rho_range[0], cfg.rho_range[1]))
    theta["sigma_s"] = float(base["sigma_s"])
    theta["sigma_o"] = float(base["sigma_o"])
    theta["sigma_perp"] = float(base["sigma_perp"])
    theta["sigma_obs"] = float(base["sigma_obs"])
    theta["sigma_spatial"] = float(base["sigma_spatial"])
    theta["tau_c"] = np.exp(np.asarray(theta["log_tau_c"]))
    return theta


def _simulate_latent(
    theta: Dict[str, Any],
    cfg: SpontaneousWorldConfig,
    rng: np.random.Generator,
    dyn_scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    T, C, d, R = cfg.T, cfg.C, cfg.d, cfg.r_perp
    dt = cfg.dt
    rot = _orthogonal_matrix(np.random.default_rng(12345), d)
    s = np.zeros((T, d), dtype=np.float64)
    o = np.zeros((T, d), dtype=np.float64)
    perp_f = np.zeros((T, R), dtype=np.float64)
    for t in range(1, T):
        s[t] = float(theta["rho"]) * (rot @ s[t - 1]) + float(theta["sigma_s"]) * np.sqrt(dt) * rng.standard_normal(d) * np.sqrt(dyn_scale)
        o[t] = o[t - 1] + (dt / float(theta["tau_o"])) * (-o[t - 1]) + float(theta["sigma_o"]) * np.sqrt(dt) * rng.standard_normal(d) * np.sqrt(dyn_scale)
        perp_f[t] = perp_f[t - 1] + float(theta["sigma_perp"]) * np.sqrt(dt) * rng.standard_normal(R) * np.sqrt(dyn_scale)
    tau_c = np.asarray(theta["tau_c"], dtype=np.float64)
    decay = np.exp(-dt / np.maximum(tau_c, 1e-6))
    a = s @ np.asarray(theta["W_s"], dtype=np.float64) + o @ np.asarray(theta["W_o"], dtype=np.float64) + np.asarray(theta["b"], dtype=np.float64)[None, :]
    r = np.zeros((T, C), dtype=np.float64)
    r[0] = a[0]
    for t in range(1, T):
        r[t] = decay * r[t - 1] + (1.0 - decay) * a[t]
    o_perp = perp_f @ np.asarray(theta["B_perp"], dtype=np.float64).T
    return {
        "s": s,
        "o": o,
        "a": a,
        "r": r,
        "o_perp": o_perp,
        "latent_mean": r + o_perp,
        "perp_f": perp_f,
    }


def simulate_trajectory(
    theta: Dict[str, Any],
    cfg: SpontaneousWorldConfig,
    process_seed: int,
    obs_rng: Optional[np.random.Generator] = None,
    obs_scale: float = 1.0,
    dyn_scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(process_seed)
    latent = _simulate_latent(theta, cfg, rng, dyn_scale=dyn_scale)
    if obs_rng is None:
        obs_rng = np.random.default_rng(process_seed + 1)
    C = cfg.C
    eps = float(theta["sigma_obs"]) * float(obs_scale) * obs_rng.standard_normal((cfg.T, C))
    spatial = obs_rng.standard_normal((cfg.T, cfg.r_obs)) @ np.asarray(theta["B_obs"], dtype=np.float64).T
    eps = eps + float(theta["sigma_spatial"]) * float(obs_scale) * spatial
    out = dict(latent)
    out["eps"] = eps
    out["y"] = latent["latent_mean"] + eps
    return out


def variance_decomposition_run(
    cfg: SpontaneousWorldConfig,
    obs_scale: float,
    dyn_scale: float,
    epi_scale: float,
    seed: int,
    M: int = 10,
    P: int = 3,
    O: int = 2,
) -> Dict[str, float]:
    """Nested ensemble estimate of observation / dynamical / epistemic variance."""
    rng = np.random.default_rng(seed)
    latents: list[np.ndarray] = []
    y_obs: list[np.ndarray] = []
    for m in range(M):
        theta = sample_theta(rng, cfg, epistemic_scale=epi_scale)
        process_means = []
        for p in range(P):
            latent = None
            obs_reps = []
            for oi in range(O):
                out = simulate_trajectory(
                    theta,
                    cfg,
                    process_seed=seed + 10000 * m + 100 * p + oi,
                    obs_rng=np.random.default_rng(seed + 20000 * m + 100 * p + oi),
                    obs_scale=obs_scale,
                    dyn_scale=dyn_scale,
                )
                if latent is None:
                    latent = out["latent_mean"].copy()
                obs_reps.append(out["y"])
            latents.append(latent)
            y_obs.append(np.stack(obs_reps, axis=0))
            process_means.append(latent)
    # y_obs[m,p] -> (O,T,C)
    obs_var = np.mean([np.var(y, axis=0, ddof=1) for y in y_obs])
    dyn_var = np.mean([np.var(np.stack(process_means, axis=0), axis=0, ddof=1)])
    epi_var = np.mean([np.var(np.stack([np.mean(y, axis=0) for y in y_obs[m * P:(m + 1) * P]], axis=0), axis=0, ddof=1)])
    total = obs_var + dyn_var + epi_var
    return {
        "obs_var": float(obs_var),
        "dyn_var": float(dyn_var),
        "epi_var": float(epi_var),
        "total_var": float(total),
        "obs_frac": float(obs_var / max(total, 1e-12)),
        "dyn_frac": float(dyn_var / max(total, 1e-12)),
        "epi_frac": float(epi_var / max(total, 1e-12)),
    }


def variance_decomposition_sweep(cfg: SpontaneousWorldConfig, seed: int = 20261206) -> Dict[str, Any]:
    levels = (0.5, 1.0, 2.0)
    out: Dict[str, Any] = {}
    for component in ("obs", "dyn", "epi"):
        rows = []
        for level in levels:
            row = variance_decomposition_run(
                cfg,
                obs_scale=level if component == "obs" else 1.0,
                dyn_scale=level if component == "dyn" else 1.0,
                epi_scale=level if component == "epi" else 1.0,
                seed=seed,
            )
            row["level"] = float(level)
            rows.append(row)
        key = f"{component}_var"
        vals = [r[key] for r in rows]
        out[component] = {
            "rows": rows,
            "monotone": bool(vals[0] < vals[1] < vals[2]),
        }
    return out


def tau_recovery(
    cfg: SpontaneousWorldConfig,
    seed: int = 20261206,
    n_seeds: int = 5,
) -> Dict[str, Any]:
    fine_grid = tuple(float(v) for v in np.geomspace(0.2, 5.0, 25))
    rows = []
    for k in range(n_seeds):
        rng = np.random.default_rng(seed + k)
        theta = sample_theta(rng, cfg, epistemic_scale=1.0)
        # Clean observation subworld: isolate the reporter tau from orthogonal drift.
        theta["sigma_perp"] = 0.0
        theta["sigma_obs"] = 0.05
        out = simulate_trajectory(theta, cfg, process_seed=seed + 1000 + k)
        y = out["y"]
        fit_end = int(0.50 * cfg.T)
        cal_end = int(0.75 * cfg.T)
        chart = CausalPCAChart(dim=cfg.d).fit(y[:fit_end])
        y_std = chart.standardize(y)
        x = chart.project_std(y_std)
        huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
        s_fast, o_slow = huber.transform(x)
        tau_true = np.asarray(theta["tau_c"], dtype=np.float64)
        # Use the known true macro states for the clean observation-model recovery.
        s_true, o_true = out["s"], out["o"]
        tau_hat, _, tau_info = estimate_reporter_tau(
            chart,
            y_std[:fit_end], s_true[:fit_end], s_true[:fit_end], o_true[:fit_end],
            y_std[fit_end:cal_end], s_true[fit_end:cal_end], s_true[fit_end:cal_end], o_true[fit_end:cal_end],
            dt=cfg.dt,
            tau_grid=fine_grid,
            use_anchor=False,
        )
        rel = np.abs(tau_hat - tau_true) / np.maximum(tau_true, 1e-6)
        rows.append(
            {
                "seed": int(seed + k),
                "median_rel_error": float(np.median(rel)),
                "q90_rel_error": float(np.quantile(rel, 0.90)),
                "median_tau_true": float(np.median(tau_true)),
                "median_tau_hat": float(np.median(tau_hat)),
            }
        )
    return {
        "rows": rows,
        "median_rel_error": float(np.median([r["median_rel_error"] for r in rows])),
        "q90_rel_error": float(np.median([r["q90_rel_error"] for r in rows])),
        "passes_20pct": bool(np.median([r["median_rel_error"] for r in rows]) < 0.20),
    }


def _interp_macro_steps(prev: np.ndarray, curr: np.ndarray, n_sub: int) -> np.ndarray:
    """Linear interpolation from prev (exclusive) to curr (inclusive) over n_sub frames."""
    frac = np.arange(1, n_sub + 1, dtype=np.float64)[:, None] / float(n_sub)
    return prev[None, :] + frac * (curr - prev)[None, :]


def autonomous_closure(
    cfg: SpontaneousWorldConfig,
    seed: int = 20261206,
    n_origins: int = 20,
    n_macro_steps: int = 12,
) -> Dict[str, Any]:
    """Short-horizon closed-loop rollout with frame-level reporter substepping."""
    rng = np.random.default_rng(seed)
    theta = sample_theta(rng, cfg, epistemic_scale=1.0)
    out = simulate_trajectory(theta, cfg, process_seed=seed + 777)
    y = out["y"]
    fit_end, cal_end = int(0.50 * cfg.T), int(0.75 * cfg.T)
    chart = CausalPCAChart(dim=cfg.d).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
    s_fast, o_slow = huber.transform(x)
    dec = OrthogonalCoupledDecoder(rank_grid=(4, 8), temp_grid=(0.75, 1.0, 1.25))
    dec.fit(
        chart,
        y_std[:fit_end], x[:fit_end], s_fast[:fit_end], o_slow[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s_fast[fit_end:cal_end], o_slow[fit_end:cal_end],
        dt=cfg.dt,
    )
    cal_mean, (r_cal_end, o_cal_end) = dec.predict_mean_sequence(
        chart, y_std[fit_end:cal_end], x[fit_end:cal_end], s_fast[fit_end:cal_end], o_slow[fit_end:cal_end],
        dt=cfg.dt, s_prev_init=s_fast[fit_end - 1],
    )
    macro = SlowFastLinearMacro(step_frames=cfg.macro_step_frames).fit(
        x_full=x, s_full=s_fast, o_full=o_slow,
        fit_end=fit_end, cal_end=cal_end, eval_steps=(1, 2, 4, 6),
    )
    H = cfg.macro_step_frames
    test_start, test_end = cal_end, cfg.T
    origins = np.arange(max(test_start, H), test_end - n_macro_steps * H, H, dtype=np.int64)[:n_origins]
    if origins.size == 0:
        return {"n_origins": 0}
    oracle_preds = []
    roll_preds = []
    truth = []
    from decoder import orthogonal_residual_std

    z_full = orthogonal_residual_std(chart, y_std)
    # Warm the anchor state through observed prefix; use lagged prediction for the mean at u.
    o_pred_prefix, anchor_state = dec.anchor.predict_sequence(z_full[:test_start], o0=None)
    for u in origins:
        # Oracle: observed macro states at every frame, frame-level reporter substepping.
        idx = u + np.arange(1, n_macro_steps + 1) * H
        frame_idx = np.arange(u + 1, u + n_macro_steps * H + 1)
        x_o, s_o, o_o = x[frame_idx], s_fast[frame_idx], o_slow[frame_idx]
        o_perp_o, _ = dec.anchor.predict_sequence(z_full[frame_idx], o0=anchor_state)
        r_o, _ = dec.stateful.predict_mean_sequence(
            x_o, s_o, o_o, dt=cfg.dt, r0=r_cal_end, s_prev_init=s_fast[u]
        )
        oracle_preds.append(r_o[H - 1 :: H] + o_perp_o[H - 1 :: H])
        truth.append(y_std[idx])

        # Rollout: macro states at H steps, then frame-level interpolation for r_t.
        x_roll, s_roll, o_roll = macro.rollout_autonomous(
            x[u], x[u - H], s_fast[u], s_fast[u - H], o_slow[u], n_steps=n_macro_steps
        )
        x_sub, s_sub, o_sub = [], [], []
        prev_x, prev_s, prev_o = x[u], s_fast[u], o_slow[u]
        for k in range(n_macro_steps):
            x_sub.append(_interp_macro_steps(prev_x, x_roll[k], H))
            s_sub.append(_interp_macro_steps(prev_s, s_roll[k], H))
            o_sub.append(_interp_macro_steps(prev_o, o_roll[k], H))
            prev_x, prev_s, prev_o = x_roll[k], s_roll[k], o_roll[k]
        x_sub = np.concatenate(x_sub, axis=0)
        s_sub = np.concatenate(s_sub, axis=0)
        o_sub = np.concatenate(o_sub, axis=0)
        o_perp_roll = dec.anchor.rollout(anchor_state, n_macro_steps * H, rng=None, persist=False)
        r_roll, _ = dec.stateful.predict_mean_sequence(
            x_sub, s_sub, o_sub, dt=cfg.dt, r0=r_cal_end, s_prev_init=s_fast[u]
        )
        roll_preds.append(r_roll[H - 1 :: H] + o_perp_roll[H - 1 :: H])
        _, anchor_state = dec.anchor.predict_sequence(z_full[u + 1 : u + H + 1], o0=anchor_state)

    y_true = np.concatenate(truth, axis=0)
    y_oracle = np.concatenate(oracle_preds, axis=0)
    y_roll = np.concatenate(roll_preds, axis=0)
    return {
        "n_origins": int(origins.size),
        "n_macro_steps": int(n_macro_steps),
        "oracle_mse": float(np.mean((y_oracle - y_true) ** 2)),
        "rollout_mse": float(np.mean((y_roll - y_true) ** 2)),
        "oracle_acf_mse": float(np.mean((d1._acf_matrix(y_oracle) - d1._acf_matrix(y_true)) ** 2)),
        "rollout_acf_mse": float(np.mean((d1._acf_matrix(y_roll) - d1._acf_matrix(y_true)) ** 2)),
        "oracle_corr_mse": float(np.mean((d1._offdiag_corr_matrix(y_oracle) - d1._offdiag_corr_matrix(y_true)) ** 2)),
        "rollout_corr_mse": float(np.mean((d1._offdiag_corr_matrix(y_roll) - d1._offdiag_corr_matrix(y_true)) ** 2)),
        "var_drift_ratio": float(np.var(y_roll[len(y_roll) // 2 :]) / max(np.var(y_roll[: len(y_roll) // 2]), 1e-12)),
    }


def run(cfg: SpontaneousWorldConfig, seed: int = 20261206) -> Dict[str, Any]:
    return {
        "cfg": cfg.__dict__,
        "tau_recovery": tau_recovery(cfg, seed=seed),
        "variance_decomposition": variance_decomposition_sweep(cfg, seed=seed),
        "autonomous_closure": autonomous_closure(cfg, seed=seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D0-spontaneous synthetic benchmark.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    res = run(SpontaneousWorldConfig(), seed=args.seed)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tr = res["tau_recovery"]
    print(f"tau recovery: median={tr['median_rel_error']:.3f} q90={tr['q90_rel_error']:.3f} pass={tr['passes_20pct']}")
    for comp, v in res["variance_decomposition"].items():
        print(f"  {comp}: monotone={v['monotone']} vals={[round(r[comp+'_var'], 5) for r in v['rows']]}")
    print("closure:", res["autonomous_closure"])


if __name__ == "__main__":
    main()
