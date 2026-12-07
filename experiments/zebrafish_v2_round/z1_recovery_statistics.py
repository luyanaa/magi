"""Condition × layout paired sensitivity for an already used single-fish panel."""
from __future__ import annotations

import numpy as np

DRAWS = 20_000
SEED = 20261281
MARGINS = {"early_rmse_relative": 0.03, "full_rmse_relative": 0.03,
           "long_recovery_loss": 0.05, "long_failure": 0.10, "long_p90_relative": 0.05}


def _p90(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[:, order], axis=1)
    return values[order[np.argmax(cumulative >= 0.9 * cumulative[:, -1:] - 1e-12, axis=1)]]


def _relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a / b - 1.0


def _failure(onsets: np.ndarray, early_frames: int) -> np.ndarray:
    return (onsets < 0) | (onsets >= early_frames)


def window_weights(conditions: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """One row per condition, averaging its disjoint windows without reweighting conditions."""
    names, codes, counts = np.unique(conditions, return_inverse=True, return_counts=True)
    weight = (np.arange(len(names))[:, None] == codes) / counts[:, None]
    return names, weight


def summarize(mse: np.ndarray, onsets: np.ndarray, weight: np.ndarray, early_frames: int) -> dict:
    """Inputs have layout, gap, window, and (for MSE) early/full axes."""
    w = weight.mean(axis=0)
    rmse = np.sqrt(np.einsum("w,lgwe->ge", w, mse) / len(mse))
    longest = _failure(onsets[:, -1], early_frames)
    event_weights = np.broadcast_to(w / len(mse), longest.shape).reshape(1, -1)
    return {"early_rmse": float(np.sqrt(np.dot(w, mse[..., 0].mean(axis=(0, 1))))),
            "full_rmse": float(np.sqrt(np.dot(w, mse[..., 1].mean(axis=(0, 1))))),
            "early_rmse_by_gap": rmse[:, 0].tolist(), "full_rmse_by_gap": rmse[:, 1].tolist(),
            "long_recovery_successes": int(np.count_nonzero(~longest)), "long_layout_window_pairs": longest.size,
            "long_failure": float(longest.mean(axis=0) @ w),
            "long_p90": float(_p90(np.sqrt(mse[:, -1, :, 0]).ravel(), event_weights)[0])}


def paired_diagnostics(mse: np.ndarray, onsets: np.ndarray, ref_mse: np.ndarray, ref_onsets: np.ndarray,
                       gaps: tuple[int, ...], conditions: list[str], early_frames: int) -> dict:
    """Identical condition draws for both arms; random layouts resampled as intact columns."""
    names, window_by_condition = window_weights(conditions)
    rng = np.random.default_rng(SEED)
    n_layout = len(ref_mse)
    cw = np.full(len(names), 1 / len(names))
    lw = np.full(n_layout, 1 / n_layout)
    cond_draws = rng.multinomial(len(names), cw, size=DRAWS) / len(names)
    layout_draws = rng.multinomial(n_layout, lw, size=DRAWS) / n_layout
    fail = _failure(onsets[-1], early_frames).astype(float)
    ref_fail = _failure(ref_onsets[:, -1], early_frames).astype(float)
    tail, ref_tail = np.sqrt(mse[-1, :, 0]), np.sqrt(ref_mse[:, -1, :, 0]).ravel()

    def effects(condition_mass: np.ndarray, layout_mass: np.ndarray) -> dict[str, np.ndarray]:
        window_mass = condition_mass @ window_by_condition
        a = np.einsum("bw,gwe->bge", window_mass, mse)
        b = np.einsum("bl,bw,lgwe->bge", layout_mass, window_mass, ref_mse, optimize=True)
        failures = window_mass @ fail
        reference_failures = np.sum((window_mass @ ref_fail.T) * layout_mass, axis=1)
        random_tail_weight = (layout_mass[:, :, None] * window_mass[:, None, :]).reshape(len(window_mass), -1)
        relative = _relative(np.sqrt(a.mean(axis=1)), np.sqrt(b.mean(axis=1)))
        by_gap = _relative(np.sqrt(a), np.sqrt(b))
        return {"early_rmse_relative": relative[:, 0], "full_rmse_relative": relative[:, 1],
                "long_recovery_loss": failures - reference_failures, "long_failure": failures,
                "long_p90_relative": _relative(_p90(tail, window_mass), _p90(ref_tail, random_tail_weight)),
                **{f"{name}_rmse_relative_gap_{g}": by_gap[:, i, j] for i, g in enumerate(gaps)
                   for j, name in enumerate(("early", "full"))}}

    point = effects(cw[None], lw[None])
    boot = {mode: effects(c, l) for mode, c, l in (
        ("conditions_only", cond_draws, np.broadcast_to(lw, layout_draws.shape)),
        ("layouts_only", np.broadcast_to(cw, cond_draws.shape), layout_draws),
        ("crossed", cond_draws, layout_draws),
    )}
    endpoints = {name: {"estimate": float(values[0])} for name, values in point.items()}
    for mode, sampled in boot.items():
        for name, values in sampled.items():
            lo, upper, hi = np.quantile(values, (0.025, 0.95, 0.975))
            endpoints[name][mode] = {"central95": [float(lo), float(hi)], "upper95": float(upper)}
    by_layout = effects(np.broadcast_to(cw, (n_layout, len(cw))), np.eye(n_layout))
    by_condition = effects(np.eye(len(cw)), np.broadcast_to(lw, (len(cw), n_layout)))
    return {"endpoints": endpoints, "draws": DRAWS, "seed": SEED, "margins_for_future_independent_study": MARGINS,
            "development_gate_diagnostics_only": {
                k: endpoints[k]["crossed"]["upper95"] <= margin for k, margin in MARGINS.items()},
            "early_rmse_relative_by_layout": by_layout["early_rmse_relative"].tolist(),
            "early_rmse_relative_by_condition": dict(zip(names.tolist(), by_condition["early_rmse_relative"].tolist(), strict=True))}
